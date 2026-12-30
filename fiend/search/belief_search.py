from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from fiend import (
    Action,
    GameState,
    RolloutBatch,
    WinnerTeam,
    encode_history_raw,
    encode_state_feature,
)
from fiend.bots.heuristic_bot import BaseBot
from fiend.bots.policy_bot import slice_ragged_obs_to_device
from fiend.models.actor import SeatActor
from fiend.models.batched_actor import Batched4SeatActor
from fiend.models.belief import BeliefNet
from fiend.models.critic import OracleCritic
from fiend.models.ragged import segmented_log_softmax, segmented_sample


@dataclass
class BeliefSearchConfig:
    top_k: int = 8                      # Max candidate root moves (when SH disabled)
    top_p: float = 0.98                 # Cumulative policy mass cutoff (keeps >= 2 candidates)
    skip_threshold: float = 0.97        # Skip search if Top-1 policy prob >= skip_threshold
    num_worlds: int = 64                # Worlds per candidate (Stage 2 or uniform search)
    rollout_depth: int = 8              # Lookahead plies (Stage 2 or uniform search)
    prior_weight: float = 0.01          # Mild mid-game log-prior tie-breaker weight
    endgame_prior_weight: float = 0.002 # Pure tie-breaker weight when endgame solver solves >= 80% worlds
    prior_prob_floor: float = 0.02      # Floor for log(p) so low-prior winning moves are never suppressed
    # Two-stage Successive Halving: wide fast sweep (Stage 1) -> deep low-variance finalists (Stage 2)
    use_successive_halving: bool = True
    sh_stage1_top_k: int = 12           # Max root candidates swept in Stage 1
    sh_stage1_worlds: int = 16          # Worlds per candidate in Stage 1
    sh_stage1_depth: int = 4            # Lookahead plies in Stage 1
    sh_stage2_top_k: int = 3            # Finalists promoted to full (num_worlds, rollout_depth)
    sh_margin: float = 0.03             # Promote up to sh_stage2_top_k+1 if within margin of Stage 1 best
    use_endgame_solver: bool = False    # Opt-in C++ Alpha-Beta solver (off by default to avoid Strategy Fusion in imperfect-info play)
    endgame_card_threshold: int = 32    # Trigger endgame solver when total cards across 4 players <= threshold
    endgame_max_nodes: int = 120000     # Per-world node budget for C++ endgame solver
    endgame_max_vol_wild: int = 1       # Voluntary wild cutoff inside endgame solver
    use_actor_aux_belief: bool = True   # Reuse SeatActor's built-in aux_own_head when no external BeliefNet is passed
    use_bomb_clustering: bool = True    # Pass calibrated bomb_probs [3, 13] into C++ RolloutBatch to preserve hidden bombs
    # Optional Scheme-B search risk/tempo preferences over the W sampled worlds (all default to neutral)
    risk_mode: str = "neutral"          # "neutral" | "cvar" (worst-q) | "optimistic" (best-q) | "adaptive" (lead=cvar, behind=opt)
    risk_alpha: float = 0.25            # Tail quantile fraction for cvar / optimistic / adaptive
    risk_weight: float = 0.50           # Blend weight on tail statistic vs mean when risk_mode != "neutral"
    tempo_shed_weight: float = 0.0      # Optional score bonus per 10 cards shed (non-PASS)
    tempo_pass_penalty: float = 0.0     # Optional score penalty on PASS
    history_window: int = 64
    num_threads: int = 12
    use_bf16: bool = True
    use_pinned_memory: bool = True      # Reusable pinned host staging buffers for fast H2D DMA
    use_compile: bool = False           # Optional torch.compile on actors & critic
    seed: int = 2026


@dataclass
class SearchResult:
    best_action_idx: int
    used_search: bool
    used_endgame: bool
    endgame_solved_frac: float
    elapsed_ms: float
    # List of (global_action_idx, policy_prob, search_win_prob, combined_score)
    candidates: List[Tuple[int, float, float, float]] = field(default_factory=list)


class BeliefSearchEngine:
    """Inference-time Belief-Guided Rollout Search + C++ Exact Endgame Solver.

    Combines:
      1. SeatActor policy prior (adaptive skip when Top-1 >= skip_threshold)
      2. BeliefNet posterior -> C++ zero-rejection weighted determinizer (W plausible worlds)
      3. Batched GPU SeatActor lookahead (rollout_depth plies) + OracleCritic leaf evaluation
      4. C++ Alpha-Beta exact endgame solver when total remaining cards <= endgame_card_threshold
    """

    def __init__(
        self,
        actors: List[SeatActor],
        critic: OracleCritic,
        belief_net: Optional[BeliefNet] = None,
        cfg: Optional[BeliefSearchConfig] = None,
        device: str | torch.device = "cuda",
    ) -> None:
        assert len(actors) == 4
        self.actors = [a.eval() for a in actors]
        self.critic = critic.eval()
        self.belief_net = belief_net.eval() if belief_net is not None else None
        self.cfg = cfg or BeliefSearchConfig()
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_bf16 = self.cfg.use_bf16 and (self.device.type == "cuda")
        self.batched_actors = Batched4SeatActor(self.actors).to(
            device=self.device, dtype=(torch.bfloat16 if self.use_bf16 else torch.float32)
        ).eval()
        self.use_pinned = self.cfg.use_pinned_memory and (self.device.type == "cuda")
        self._pinned_cache: Dict[str, torch.Tensor] = {}
        self._rng = np.random.default_rng(self.cfg.seed)

        if self.cfg.use_compile and hasattr(torch, "compile"):
            try:
                self.actors = [torch.compile(a, mode="default") for a in self.actors]
                self.critic = torch.compile(self.critic, mode="default")
            except Exception:
                pass

        # Live profiling counters
        self.total_decisions = 0
        self.searched_decisions = 0
        self.endgame_decisions = 0
        self.total_search_ms = 0.0

    @property
    def belief_source(self) -> str:
        if self.belief_net is not None:
            return "external"
        if self.cfg.use_actor_aux_belief and all(bool(getattr(a, "use_aux_belief", False)) for a in self.actors):
            return "aux"
        return "uniform"

    def _to_device(self, arr: np.ndarray, key: str) -> torch.Tensor:
        """Fast numpy -> GPU transfer via reusable pinned host staging buffer when on CUDA."""
        t_cpu = torch.from_numpy(arr)
        if not self.use_pinned:
            return t_cpu.to(self.device, non_blocking=True)
        buf = self._pinned_cache.get(key)
        if buf is None or buf.dtype != t_cpu.dtype or buf.numel() < t_cpu.numel():
            cap = max(t_cpu.numel(), int(t_cpu.numel() * 1.25))
            buf = torch.empty((cap,), dtype=t_cpu.dtype, pin_memory=True)
            self._pinned_cache[key] = buf
        view = buf[: t_cpu.numel()].view_as(t_cpu)
        view.copy_(t_cpu)
        return view.to(self.device, non_blocking=True)

    def reset_stats(self) -> None:
        self.total_decisions = 0
        self.searched_decisions = 0
        self.endgame_decisions = 0
        self.total_search_ms = 0.0

    def stats_summary(self) -> str:
        trig = 100.0 * self.searched_decisions / max(1, self.total_decisions)
        eg = 100.0 * self.endgame_decisions / max(1, self.total_decisions)
        avg_s = self.total_search_ms / max(1, self.searched_decisions)
        avg_all = self.total_search_ms / max(1, self.total_decisions)
        return (
            f"decisions={self.total_decisions} searched={self.searched_decisions} ({trig:.1f}%) "
            f"endgame={self.endgame_decisions} ({eg:.1f}%) "
            f"avg_search={avg_s:.2f}ms avg_all={avg_all:.2f}ms"
        )

    @torch.no_grad()
    def _evaluate_worlds_batched(
        self,
        root_state: GameState,
        candidate_actions: List[Action],
        ownership_probs: Optional[np.ndarray],
        acting_is_ll: bool,
        max_voluntary_wild: int = 4,
        num_worlds_override: Optional[int] = None,
        rollout_depth_override: Optional[int] = None,
        bomb_probs: Optional[np.ndarray] = None,
        seed_override: Optional[int] = None,
    ) -> Tuple[np.ndarray, bool, float]:
        """Run C++ RolloutBatch + GPU lookahead / EndgameSolver -> win_probs [K]."""
        cfg = self.cfg
        K = len(candidate_actions)
        W = cfg.num_worlds if num_worlds_override is None else int(num_worlds_override)
        D = cfg.rollout_depth if rollout_depth_override is None else int(rollout_depth_override)
        M = K * W
        seed = int(self._rng.integers(1, 2**62)) if seed_override is None else int(seed_override)

        batch_cpp = RolloutBatch(
            root_state=root_state,
            candidate_actions=candidate_actions,
            ownership_probs=ownership_probs,
            num_worlds_per_action=W,
            seed=seed,
            history_window=cfg.history_window,
            max_voluntary_wild=max_voluntary_wild,
            num_threads=cfg.num_threads,
            bomb_probs=(bomb_probs if cfg.use_bomb_clustering else None),
        )

        total_cards_rem = sum(sum(root_state.hands[q]) for q in range(4))
        used_endgame = False
        solved_frac = 0.0
        endgame_outcomes: Optional[np.ndarray] = None

        if cfg.use_endgame_solver and total_cards_rem <= cfg.endgame_card_threshold:
            used_endgame = True
            endgame_outcomes = batch_cpp.solve_endgame_all(
                max_nodes=cfg.endgame_max_nodes,
                max_voluntary_wild=cfg.endgame_max_vol_wild,
            )
            solved_frac = float((endgame_outcomes != 0).mean())

        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

        # If all worlds already solved by endgame solver, skip GPU rollout completely!
        if endgame_outcomes is not None and np.all(endgame_outcomes != 0):
            ll_wins = (endgame_outcomes == 1).astype(np.float32)
            root_probs = ll_wins if acting_is_ll else (1.0 - ll_wins)
            return self._aggregate_world_probs(root_probs.reshape(K, W), candidate_actions), used_endgame, solved_frac

        # Otherwise run batched GPU SeatActor rollout for `D` plies
        # Phase-2 optimization: single contiguous H2D upload per ply, fused 4-seat Batched4SeatActor
        # (zero GPU->CPU syncs inside ply, single bmm across all 4 seats), and 1 D2H sync per ply!
        need_actions_first = D > 0
        obs = batch_cpp.observe(include_actions=need_actions_first, include_oracle=(D == 0))

        for ply in range(D):
            dones_np = obs["dones"]
            active_mask_np = dones_np == 0
            if not np.any(active_mask_np):
                break

            sf_all = self._to_device(obs["state_feats"], "sf")
            hr_all = self._to_device(obs["history_raw"], "hr")
            hl_all = self._to_device(obs["history_lens"], "hl")
            hands_all = self._to_device(obs["hands"], "hands")
            raw_all = self._to_device(obs["raw_actions"], "raw")
            env_ids_all = self._to_device(obs["env_ids"], "env_ids").to(torch.long)
            offsets_all = self._to_device(obs["offsets"], "offsets").to(torch.long)
            gcnt_all = self._to_device(obs["action_group_counts"], "gcnt")

            with amp_ctx:
                logits_all = self.batched_actors.forward_all(
                    state_feats=sf_all,
                    history_raw=hr_all,
                    history_lens=hl_all,
                    hands=hands_all,
                    raw_actions=raw_all,
                    env_ids=env_ids_all,
                    action_group_counts=gcnt_all,
                    rel_seats_np=obs["relative_seats"],
                    active_mask_np=active_mask_np,
                    offsets_np=obs["offsets"],
                    prior_tau=0.0,
                )
                c_loc, _ = segmented_sample(logits_all, env_ids_all, offsets_all, M, greedy=True)

            actions_m = c_loc.to(torch.int32).cpu().numpy()
            is_last_ply = (ply == D - 1)
            obs = batch_cpp.step(
                actions_m,
                include_actions=not is_last_ply,
                include_oracle=is_last_ply,
            )

        # Leaf evaluation: exact terminal / exact endgame outcome / OracleCritic
        root_win_probs = np.zeros(M, dtype=np.float32)
        resolved_mask = np.zeros(M, dtype=bool)

        if endgame_outcomes is not None:
            eg_ok = endgame_outcomes != 0
            if np.any(eg_ok):
                ll_w = (endgame_outcomes[eg_ok] == 1).astype(np.float32)
                root_win_probs[eg_ok] = ll_w if acting_is_ll else (1.0 - ll_w)
                resolved_mask[eg_ok] = True

        done_mask = (obs["dones"] != 0) & (~resolved_mask)
        if np.any(done_mask):
            wt = obs["winner_teams"][done_mask]
            ll_w = (wt == int(WinnerTeam.LANDLORD)).astype(np.float32)
            root_win_probs[done_mask] = ll_w if acting_is_ll else (1.0 - ll_w)
            resolved_mask[done_mask] = True

        leaf_idx = np.flatnonzero(~resolved_mask)
        if len(leaf_idx) > 0:
            if obs["oracle_feats"].shape[0] == 0:
                obs = batch_cpp.observe(include_actions=False, include_oracle=True)
            with amp_ctx:
                o_t = torch.from_numpy(obs["oracle_feats"][leaf_idx]).to(self.device, non_blocking=True)
                h_t = torch.from_numpy(obs["history_raw"][leaf_idx]).to(self.device, non_blocking=True)
                hl_t = torch.from_numpy(obs["history_lens"][leaf_idx]).to(self.device, non_blocking=True)
                p_leaf = self.critic.predict_prob(o_t, h_t, hl_t).cpu().numpy()
            leaf_is_ll = obs["relative_seats"][leaf_idx] == 0
            same_team = leaf_is_ll == acting_is_ll
            root_win_probs[leaf_idx] = np.where(same_team, p_leaf, 1.0 - p_leaf)

        return self._aggregate_world_probs(root_win_probs.reshape(K, W), candidate_actions), used_endgame, solved_frac

    def _aggregate_world_probs(
        self, probs_kw: np.ndarray, candidate_actions: List[Action]
    ) -> np.ndarray:
        """Aggregate [K, W] per-world win probabilities using configured risk/tempo objective."""
        cfg = self.cfg
        means = probs_kw.mean(axis=1).astype(np.float32)
        mode = (cfg.risk_mode or "neutral").lower()
        scores = means.copy()

        if mode != "neutral" and probs_kw.shape[1] >= 2 and cfg.risk_weight > 0.0:
            W = probs_kw.shape[1]
            tail_n = max(1, int(round(W * float(np.clip(cfg.risk_alpha, 0.05, 0.5)))))
            sorted_p = np.sort(probs_kw, axis=1)
            cvar_low = sorted_p[:, :tail_n].mean(axis=1).astype(np.float32)
            top_high = sorted_p[:, -tail_n:].mean(axis=1).astype(np.float32)
            w = float(np.clip(cfg.risk_weight, 0.0, 1.0))

            if mode == "cvar":
                scores = (1.0 - w) * means + w * cvar_low
            elif mode == "optimistic":
                scores = (1.0 - w) * means + w * top_high
            elif mode == "adaptive":
                # Lead -> play safe (CVaR防暗炸); behind -> seek upside (Optimistic搏杀翻盘)
                state_wr = float(means.max())
                if state_wr >= 0.55:
                    eff_w = w * min(1.0, (state_wr - 0.55) / 0.25 + 0.35)
                    scores = (1.0 - eff_w) * means + eff_w * cvar_low
                elif state_wr <= 0.45:
                    eff_w = w * min(1.0, (0.45 - state_wr) / 0.25 + 0.35)
                    scores = (1.0 - eff_w) * means + eff_w * top_high

        if cfg.tempo_shed_weight != 0.0 or cfg.tempo_pass_penalty != 0.0:
            adj = np.zeros_like(scores)
            for k, a in enumerate(candidate_actions):
                if a.logic.is_pass():
                    adj[k] -= float(cfg.tempo_pass_penalty)
                else:
                    adj[k] += float(cfg.tempo_shed_weight) * (float(a.total) / 10.0)
            scores = scores + adj

        return scores

    def _combine_score(self, ev: float, prior_prob: float, solved_frac: float) -> float:
        """Combine search EV with bounded log-prior tie-breaker.

        When the C++ Endgame Solver solves >= 80% of worlds exactly, shrink prior weight to
        a pure tie-breaker so neural prior bias never overrides a higher exact endgame win rate.
        """
        cfg = self.cfg
        w = cfg.endgame_prior_weight if solved_frac >= 0.8 else cfg.prior_weight
        p_clamped = max(float(prior_prob), cfg.prior_prob_floor)
        return float(ev) + w * float(np.log(p_clamped))

    def _select_and_evaluate_candidates(
        self,
        root_state: GameState,
        all_actions: List[Action],
        probs: np.ndarray,
        ownership_probs: Optional[np.ndarray],
        acting_is_ll: bool,
        max_voluntary_wild: int = 4,
        bomb_probs: Optional[np.ndarray] = None,
    ) -> Tuple[int, List[Tuple[int, float, float, float]], bool, float]:
        """Select root candidates and run either uniform or Two-Stage Successive Halving search."""
        cfg = self.cfg
        order = np.argsort(-probs)
        will_run_sh = cfg.use_successive_halving and (cfg.sh_stage1_worlds < cfg.num_worlds)
        max_k = cfg.sh_stage1_top_k if will_run_sh else cfg.top_k

        cand_indices: List[int] = []
        cum_p = 0.0
        for idx_np in order[:max_k]:
            idx = int(idx_np)
            cand_indices.append(idx)
            cum_p += float(probs[idx])
            if len(cand_indices) >= 2 and cum_p >= cfg.top_p:
                break

        # Two-Stage Successive Halving when there are more candidates than Stage 2 budget
        if will_run_sh and len(cand_indices) > cfg.sh_stage2_top_k:
            # Share one seed across Stage 1 & Stage 2 so Stage 2's first W1 worlds form a paired CRN prefix
            sh_seed = int(self._rng.integers(1, 2**62))
            s1_actions = [all_actions[idx] for idx in cand_indices]
            s1_evs, s1_eg, s1_sf = self._evaluate_worlds_batched(
                root_state,
                s1_actions,
                ownership_probs,
                acting_is_ll,
                max_voluntary_wild=max_voluntary_wild,
                num_worlds_override=cfg.sh_stage1_worlds,
                rollout_depth_override=min(cfg.sh_stage1_depth, cfg.rollout_depth),
                bomb_probs=bomb_probs,
                seed_override=sh_seed,
            )
            s1_scored = [
                (
                    idx,
                    float(probs[idx]),
                    float(s1_evs[k]),
                    self._combine_score(float(s1_evs[k]), float(probs[idx]), s1_sf),
                )
                for k, idx in enumerate(cand_indices)
            ]
            s1_scored.sort(key=lambda x: -x[3])

            # Promote top sh_stage2_top_k finalists (plus 1 extra if within sh_margin of leader)
            best_s1 = s1_scored[0][3]
            finalists = [x[0] for x in s1_scored[: cfg.sh_stage2_top_k]]
            if len(s1_scored) > cfg.sh_stage2_top_k and (best_s1 - s1_scored[cfg.sh_stage2_top_k][3]) <= cfg.sh_margin:
                finalists.append(s1_scored[cfg.sh_stage2_top_k][0])

            s2_actions = [all_actions[idx] for idx in finalists]
            s2_evs, s2_eg, s2_sf = self._evaluate_worlds_batched(
                root_state,
                s2_actions,
                ownership_probs,
                acting_is_ll,
                max_voluntary_wild=max_voluntary_wild,
                num_worlds_override=cfg.num_worlds,
                rollout_depth_override=cfg.rollout_depth,
                bomb_probs=bomb_probs,
                seed_override=sh_seed,
            )
            finalist_map = {idx: float(s2_evs[k]) for k, idx in enumerate(finalists)}
            s1_ev_map = {idx: ev1 for (idx, _pr, ev1, _c1) in s1_scored}

            # Mean-shift calibrate eliminated Stage-1 moves onto Stage-2 scale and cap strictly below
            # the last Stage-2 finalist so eliminated moves never outrank or tie finalists in distillation.
            delta_ev = float(np.mean([finalist_map[idx] - s1_ev_map[idx] for idx in finalists]))
            fin_scored: List[Tuple[int, float, float, float]] = []
            for idx in finalists:
                pr = float(probs[idx])
                ev2 = finalist_map[idx]
                comb2 = self._combine_score(ev2, pr, s2_sf)
                fin_scored.append((idx, pr, ev2, comb2))
            fin_scored.sort(key=lambda x: -x[3])
            min_fin_comb = fin_scored[-1][3]
            min_fin_ev = min(x[2] for x in fin_scored)

            elim_scored: List[Tuple[int, float, float, float]] = []
            for idx, pr, ev1, _ in s1_scored:
                if idx in finalist_map:
                    continue
                ev_cal = min(float(np.clip(ev1 + delta_ev, 0.0, 1.0)), min_fin_ev)
                comb_cal = min(self._combine_score(ev_cal, pr, s2_sf), min_fin_comb - 1e-3)
                elim_scored.append((idx, pr, ev_cal, comb_cal))
            elim_scored.sort(key=lambda x: -x[3])

            out_scored = fin_scored + elim_scored
            return out_scored[0][0], out_scored, (s1_eg or s2_eg), max(s1_sf, s2_sf)

        # Direct single-stage search (either SH disabled or <= sh_stage2_top_k plausible candidates)
        cand_actions = [all_actions[idx] for idx in cand_indices]
        search_evs, used_eg, solved_frac = self._evaluate_worlds_batched(
            root_state,
            cand_actions,
            ownership_probs,
            acting_is_ll,
            max_voluntary_wild=max_voluntary_wild,
            bomb_probs=bomb_probs,
        )
        scored_single = [
            (
                idx,
                float(probs[idx]),
                float(search_evs[k]),
                self._combine_score(float(search_evs[k]), float(probs[idx]), solved_frac),
            )
            for k, idx in enumerate(cand_indices)
        ]
        scored_single.sort(key=lambda x: -x[3])
        return scored_single[0][0], scored_single, used_eg, solved_frac

    @torch.no_grad()
    def search_state(self, root_state: GameState, legal_actions: List[Action]) -> SearchResult:
        """Select best action for a single GameState with optional Belief-Guided Search."""
        t0 = time.perf_counter()
        self.total_decisions += 1

        if len(legal_actions) <= 1:
            return SearchResult(0, False, False, 0.0, (time.perf_counter() - t0) * 1000.0)

        p = int(root_state.current_player)
        ll = int(root_state.landlord)
        rel_seat = (p - ll + 4) % 4
        acting_is_ll = (rel_seat == 0)

        s_feat = encode_state_feature(root_state)
        h_raw, h_len = encode_history_raw(root_state, self.cfg.history_window)

        n = len(legal_actions)
        raw_arr = np.zeros((n, 20), dtype=np.uint8)
        gcnts = np.ones(n, dtype=np.int32)
        for i, a in enumerate(legal_actions):
            raw_arr[i, :15] = a.phys
            raw_arr[i, 15] = a.total
            raw_arr[i, 16] = int(a.logic.type)
            raw_arr[i, 17] = a.logic.rank
            raw_arr[i, 18] = a.logic.length
            raw_arr[i, 19] = a.logic.pad
        i = 0
        while i < n:
            j = i + 1
            while j < n and legal_actions[j].logic == legal_actions[i].logic:
                j += 1
            gcnts[i:j] = j - i
            i = j

        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)
        sf_t = torch.from_numpy(s_feat).unsqueeze(0).to(self.device)
        hr_t = torch.from_numpy(h_raw).unsqueeze(0).to(self.device)
        hl_t = torch.tensor([h_len], dtype=torch.int32, device=self.device)
        hand_t = torch.tensor([root_state.hands[p]], dtype=torch.uint8, device=self.device)
        raw_t = torch.from_numpy(raw_arr).to(self.device)
        env_ids_t = torch.zeros((n,), dtype=torch.int64, device=self.device)
        gcnts_t = torch.from_numpy(gcnts).to(self.device)

        actor = self.actors[rel_seat]
        use_aux = (
            self.belief_net is None
            and self.cfg.use_actor_aux_belief
            and bool(getattr(actor, "use_aux_belief", False))
        )
        backbone_h: Optional[torch.Tensor] = None
        with amp_ctx:
            if use_aux:
                logits, backbone_h = actor.forward_with_backbone(
                    sf_t, hr_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t, prior_tau=0.0
                )
            else:
                logits = actor(sf_t, hr_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t, prior_tau=0.0)
            _, probs_t = segmented_log_softmax(logits, env_ids_t, 1)
            probs = probs_t.cpu().numpy()

            # Immediate winning move check (always instant)
            hand_tot = sum(root_state.hands[p])
            for idx, a in enumerate(legal_actions):
                if not a.logic.is_pass() and a.total == hand_tot:
                    return SearchResult(idx, False, False, 0.0, (time.perf_counter() - t0) * 1000.0)

            order = np.argsort(-probs)
            top1_idx = int(order[0])
            top1_prob = float(probs[top1_idx])

            # Adaptive skip when policy is overwhelmingly confident (unless in endgame with solver)
            total_cards_rem = sum(sum(root_state.hands[q]) for q in range(4))
            in_endgame = self.cfg.use_endgame_solver and total_cards_rem <= self.cfg.endgame_card_threshold
            if top1_prob >= self.cfg.skip_threshold and not in_endgame:
                return SearchResult(
                    top1_idx, False, False, 0.0, (time.perf_counter() - t0) * 1000.0,
                    candidates=[(top1_idx, top1_prob, top1_prob, top1_prob)],
                )

            # Query external BeliefNet posterior or reuse SeatActor's built-in aux heads (0 extra backbone cost!)
            own_probs_np: Optional[np.ndarray] = None
            bomb_probs_np: Optional[np.ndarray] = None
            if self.belief_net is not None:
                pred = self.belief_net.predict_full(sf_t, hr_t, hl_t)
                own_probs_np = pred["ownership_probs"].squeeze(0).cpu().numpy().astype(np.float32, copy=False)
                if self.cfg.use_bomb_clustering:
                    bomb_probs_np = pred["bomb_probs"].squeeze(0).cpu().numpy().astype(np.float32, copy=False)
            elif use_aux and backbone_h is not None:
                own_t, bomb_t = actor.predict_aux_belief_full(backbone_h)
                own_probs_np = own_t.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
                if self.cfg.use_bomb_clustering:
                    bomb_probs_np = bomb_t.squeeze(0).cpu().numpy().astype(np.float32, copy=False)

        best_idx, scored, used_eg, solved_frac = self._select_and_evaluate_candidates(
            root_state, legal_actions, probs, own_probs_np, acting_is_ll, max_voluntary_wild=4, bomb_probs=bomb_probs_np
        )

        ms = (time.perf_counter() - t0) * 1000.0
        self.searched_decisions += 1
        if used_eg:
            self.endgame_decisions += 1
        self.total_search_ms += ms

        return SearchResult(
            best_action_idx=best_idx,
            used_search=True,
            used_endgame=used_eg,
            endgame_solved_frac=solved_frac,
            elapsed_ms=ms,
            candidates=scored,
        )


class BeliefSearchBot(BaseBot):
    """Batched BaseBot adapter wrapping BeliefSearchEngine for DuplicateEvaluator benchmarks."""

    def __init__(
        self,
        actors: List[SeatActor],
        critic: OracleCritic,
        belief_net: Optional[BeliefNet] = None,
        cfg: Optional[BeliefSearchConfig] = None,
        device: str | torch.device = "cuda",
        name: str = "BeliefSearchBot",
    ) -> None:
        self.engine = BeliefSearchEngine(actors, critic, belief_net=belief_net, cfg=cfg, device=device)
        self.device = self.engine.device
        self.use_bf16 = self.engine.use_bf16
        self.name = name

    def reset_stats(self) -> None:
        self.engine.reset_stats()

    def stats_summary(self) -> str:
        return self.engine.stats_summary()

    @torch.no_grad()
    def select_actions(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        out = np.zeros(len(env_indices), dtype=np.int32)
        if len(env_indices) == 0:
            return out

        vec_env = obs.get("_vec_env", None)
        rel_seats = obs["relative_seats"][env_indices]
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

        # Fast batched policy forward across all env_indices first; only invoke search on uncertain/endgame envs!
        with amp_ctx:
            for seat in range(4):
                local_mask = rel_seats == seat
                if not np.any(local_mask):
                    continue
                s_envs = env_indices[local_mask]
                local_positions = np.flatnonzero(local_mask)
                sb = slice_ragged_obs_to_device(obs, s_envs, self.device, include_groups=False)
                actor = self.engine.actors[seat]
                use_aux = (
                    self.engine.belief_net is None
                    and self.engine.cfg.use_actor_aux_belief
                    and bool(getattr(actor, "use_aux_belief", False))
                )
                backbone_h: Optional[torch.Tensor] = None
                if use_aux:
                    logits, backbone_h = actor.forward_with_backbone(
                        sb["state_feats"],
                        sb["history_raw"],
                        sb["history_lens"],
                        sb["raw_actions"],
                        sb["hands"],
                        sb["env_ids"],
                        sb["action_group_counts"],
                        prior_tau=0.0,
                    )
                else:
                    logits = actor(
                        sb["state_feats"],
                        sb["history_raw"],
                        sb["history_lens"],
                        sb["raw_actions"],
                        sb["hands"],
                        sb["env_ids"],
                        sb["action_group_counts"],
                        prior_tau=0.0,
                    )
                _, probs_t = segmented_log_softmax(logits, sb["env_ids"], len(s_envs))
                probs_np = probs_t.cpu().numpy()
                offsets_s = sb["offsets"].cpu().numpy()

                # Batch BeliefNet (or zero-extra-backbone SeatActor aux_own_head) for uncertain/endgame envs
                own_probs_batch: Optional[np.ndarray] = None
                need_search_local = []
                for j, env_i_np in enumerate(s_envs):
                    env_i = int(env_i_np)
                    a0, a1 = int(offsets_s[j]), int(offsets_s[j + 1])
                    p_slice = probs_np[a0:a1]
                    top1 = int(np.argmax(p_slice))
                    top1_p = float(p_slice[top1])
                    out[local_positions[j]] = top1
                    self.engine.total_decisions += 1

                    if vec_env is None or (a1 - a0) <= 1:
                        continue

                    # Check immediate 1-move win
                    st_ref = vec_env.state(env_i)
                    hand_tot = int(obs["hands"][env_i].sum())
                    raw_slice = obs["raw_actions"][int(obs["offsets"][env_i]) : int(obs["offsets"][env_i + 1])]
                    win_pos = np.flatnonzero((raw_slice[:, 16] != 0) & (raw_slice[:, 15] == hand_tot))
                    if len(win_pos) > 0:
                        out[local_positions[j]] = int(win_pos[0])
                        continue

                    tot_rem = int(obs["hand_counts"][env_i].sum())
                    in_eg = self.engine.cfg.use_endgame_solver and tot_rem <= self.engine.cfg.endgame_card_threshold
                    if top1_p < self.engine.cfg.skip_threshold or in_eg:
                        need_search_local.append((j, env_i, p_slice))

                if not need_search_local:
                    continue

                own_probs_batch: Optional[np.ndarray] = None
                bomb_probs_batch: Optional[np.ndarray] = None
                if self.engine.belief_net is not None:
                    sub_idx = torch.tensor([item[0] for item in need_search_local], dtype=torch.long, device=self.device)
                    pred = self.engine.belief_net.predict_full(
                        sb["state_feats"][sub_idx],
                        sb["history_raw"][sub_idx],
                        sb["history_lens"][sub_idx],
                    )
                    own_probs_batch = pred["ownership_probs"].cpu().numpy().astype(np.float32, copy=False)
                    if self.engine.cfg.use_bomb_clustering:
                        bomb_probs_batch = pred["bomb_probs"].cpu().numpy().astype(np.float32, copy=False)
                elif use_aux and backbone_h is not None:
                    sub_idx = torch.tensor([item[0] for item in need_search_local], dtype=torch.long, device=self.device)
                    own_t, bomb_t = actor.predict_aux_belief_full(backbone_h[sub_idx])
                    own_probs_batch = own_t.cpu().numpy().astype(np.float32, copy=False)
                    if self.engine.cfg.use_bomb_clustering:
                        bomb_probs_batch = bomb_t.cpu().numpy().astype(np.float32, copy=False)

                max_vw = int(getattr(vec_env, "max_voluntary_wild", 4))
                for b_pos, (j, env_i, p_slice) in enumerate(need_search_local):
                    t0 = time.perf_counter()
                    st_ref = vec_env.state(env_i)
                    all_acts = st_ref.legal_actions(max_vw)
                    own_p = own_probs_batch[b_pos] if own_probs_batch is not None else None
                    bomb_p = bomb_probs_batch[b_pos] if bomb_probs_batch is not None else None
                    acting_is_ll = (seat == 0)
                    best_idx, _, used_eg, _ = self.engine._select_and_evaluate_candidates(
                        st_ref, all_acts, p_slice, own_p, acting_is_ll, max_voluntary_wild=max_vw, bomb_probs=bomb_p
                    )
                    out[local_positions[j]] = best_idx
                    self.engine.searched_decisions += 1
                    if used_eg:
                        self.engine.endgame_decisions += 1
                    self.engine.total_search_ms += (time.perf_counter() - t0) * 1000.0

        return out
