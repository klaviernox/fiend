from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiend import BiddingMode, Phase, VecEnv
from fiend.bots.policy_bot import slice_ragged_obs_to_device
from fiend.eval.bidding_eval import NeuralBidder
from fiend.models.actor import SeatActor
from fiend.models.bidder import BiddingNet
from fiend.models.critic import OracleCritic
from fiend.rl.ppo import SEAT_NAMES
from fiend.rl.ragged import segmented_log_softmax
from fiend.search.belief_search import BeliefSearchConfig, BeliefSearchEngine


@dataclass
class DistillCollectConfig:
    target_samples: int = 25_000
    num_envs: int = 64
    num_threads: int = 12
    history_window: int = 64
    max_voluntary_wild: int = 4
    standard_bid_prob: float = 0.80
    # Deal-level soft filter: keep 100% of close deals [close_lo, close_hi], keep extreme deals with prob extreme_keep_prob
    close_lo: float = 0.20
    close_hi: float = 0.80
    extreme_keep_prob: float = 0.15
    # Step-level high-leverage trigger
    skip_threshold: float = 0.90
    endgame_skip_threshold: float = 0.995
    midgame_lo: float = 0.12
    midgame_hi: float = 0.88
    endgame_card_threshold: int = 32
    shard_size: int = 25_000
    # Teacher search settings (fast & accurate imperfect-info SH; endgame Alpha-Beta opt-in)
    use_endgame_solver: bool = False
    sh_stage1_top_k: int = 12
    sh_stage1_worlds: int = 12
    sh_stage1_depth: int = 4
    sh_stage2_top_k: int = 3
    num_worlds: int = 32
    rollout_depth: int = 6
    # Exploration when stepping teacher trajectory on early plies
    early_stochastic_plies: int = 10
    early_stochastic_prob: float = 0.15
    early_temp: float = 0.04
    seed: int = 5026
    device: str = "cuda"
    use_bf16: bool = True


@dataclass
class DistillTrainConfig:
    epochs: int = 6
    lr: float = 5e-5
    lr_end: float = 5e-6
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    max_steps_per_minibatch: int = 256
    max_actions_per_minibatch: int = 49152
    val_frac: float = 0.08
    # Teacher target construction over searched candidates C (exact AuxSearchV2 _combine_score alignment)
    midgame_temp: float = 0.02
    endgame_temp: float = 0.01
    prior_exponent: float = 0.50
    use_search_comb_target: bool = True
    # Regret weighting: w = min(regret_max_weight, 1.0 + regret_scale * max(0, max_q - q_greedy))
    regret_scale: float = 20.0
    regret_max_weight: float = 6.0
    # Regularizers
    anchor_coef: float = 0.12
    aux_coef: float = 0.25
    seed: int = 5026
    device: str = "cuda"
    use_bf16: bool = True


class _SeatDistillAccumulator:
    """In-memory compact accumulator for one relative seat's searched teacher states."""

    def __init__(self) -> None:
        self.state_feats: List[np.ndarray] = []
        self.oracle_feats: List[np.ndarray] = []
        self.history_raw: List[np.ndarray] = []
        self.history_lens: List[int] = []
        self.hands: List[np.ndarray] = []
        self.raw_actions: List[np.ndarray] = []
        self.action_group_counts: List[np.ndarray] = []
        self.action_counts: List[int] = []
        self.cand_local_idx: List[np.ndarray] = []
        self.cand_ev: List[np.ndarray] = []
        self.cand_prior: List[np.ndarray] = []
        self.cand_comb: List[np.ndarray] = []
        self.cand_counts: List[int] = []
        self.solved_frac: List[float] = []
        self.regret: List[float] = []
        self.greedy_local: List[int] = []
        self.best_local: List[int] = []

    def __len__(self) -> int:
        return len(self.history_lens)

    def add(
        self,
        state_feat: np.ndarray,
        oracle_feat: np.ndarray,
        history_raw: np.ndarray,
        history_len: int,
        hand: np.ndarray,
        raw_actions: np.ndarray,
        action_group_counts: np.ndarray,
        cand_local_idx: np.ndarray,
        cand_ev: np.ndarray,
        cand_prior: np.ndarray,
        cand_comb: np.ndarray,
        solved_frac: float,
        regret: float,
        greedy_local: int,
        best_local: int,
    ) -> None:
        self.state_feats.append(state_feat.astype(np.float16, copy=True))
        self.oracle_feats.append(oracle_feat.astype(np.float16, copy=True))
        self.history_raw.append(history_raw.astype(np.uint8, copy=True))
        self.history_lens.append(int(history_len))
        self.hands.append(hand.astype(np.uint8, copy=True))
        self.raw_actions.append(raw_actions.astype(np.uint8, copy=True))
        self.action_group_counts.append(action_group_counts.astype(np.int32, copy=True))
        self.action_counts.append(int(raw_actions.shape[0]))
        self.cand_local_idx.append(cand_local_idx.astype(np.int32, copy=True))
        self.cand_ev.append(cand_ev.astype(np.float32, copy=True))
        self.cand_prior.append(cand_prior.astype(np.float32, copy=True))
        self.cand_comb.append(cand_comb.astype(np.float32, copy=True))
        self.cand_counts.append(int(cand_local_idx.shape[0]))
        self.solved_frac.append(float(solved_frac))
        self.regret.append(float(regret))
        self.greedy_local.append(int(greedy_local))
        self.best_local.append(int(best_local))

    def pack(self) -> Dict[str, torch.Tensor]:
        n = len(self)
        if n == 0:
            return {
                "num_samples": torch.tensor(0, dtype=torch.int64),
            }
        a_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(self.action_counts, out=a_off[1:])
        c_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(self.cand_counts, out=c_off[1:])

        return {
            "num_samples": torch.tensor(n, dtype=torch.int64),
            "state_feats": torch.from_numpy(np.stack(self.state_feats, axis=0)),
            "oracle_feats": torch.from_numpy(np.stack(self.oracle_feats, axis=0)),
            "history_raw": torch.from_numpy(np.stack(self.history_raw, axis=0)),
            "history_lens": torch.tensor(self.history_lens, dtype=torch.int32),
            "hands": torch.from_numpy(np.stack(self.hands, axis=0)),
            "raw_actions": torch.from_numpy(np.concatenate(self.raw_actions, axis=0)),
            "action_group_counts": torch.from_numpy(np.concatenate(self.action_group_counts, axis=0)),
            "action_offsets": torch.from_numpy(a_off),
            "cand_local_idx": torch.from_numpy(np.concatenate(self.cand_local_idx, axis=0)),
            "cand_ev": torch.from_numpy(np.concatenate(self.cand_ev, axis=0)),
            "cand_prior": torch.from_numpy(np.concatenate(self.cand_prior, axis=0)),
            "cand_comb": torch.from_numpy(np.concatenate(self.cand_comb, axis=0)),
            "cand_offsets": torch.from_numpy(c_off),
            "solved_frac": torch.tensor(self.solved_frac, dtype=torch.float32),
            "regret": torch.tensor(self.regret, dtype=torch.float32),
            "greedy_local": torch.tensor(self.greedy_local, dtype=torch.int32),
            "best_local": torch.tensor(self.best_local, dtype=torch.int32),
        }


@torch.no_grad()
def collect_search_distill_dataset(
    actors: List[SeatActor],
    critic: OracleCritic,
    cfg: DistillCollectConfig,
    bidder: Optional[BiddingNet] = None,
    belief_net: Optional[Any] = None,
    log_every: int = 2000,
    shard_dir: Optional[str | Path] = None,
) -> Tuple[Any, Dict[str, float]]:
    """Collect two-level filtered Search-to-Policy teacher dataset using AuxSearchV2.

    If `shard_dir` is provided, flushes a compact `.pt` shard every `cfg.shard_size` samples
    and returns `(List[Path], stats)` with bounded RAM; otherwise returns `(dataset_dict, stats)`.
    """
    t0 = time.perf_counter()
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = cfg.use_bf16 and (device.type == "cuda")
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)
    rng = np.random.default_rng(cfg.seed)

    scfg = BeliefSearchConfig(
        skip_threshold=cfg.skip_threshold,
        num_worlds=cfg.num_worlds,
        rollout_depth=cfg.rollout_depth,
        use_successive_halving=True,
        sh_stage1_top_k=cfg.sh_stage1_top_k,
        sh_stage1_worlds=cfg.sh_stage1_worlds,
        sh_stage1_depth=cfg.sh_stage1_depth,
        sh_stage2_top_k=cfg.sh_stage2_top_k,
        use_endgame_solver=cfg.use_endgame_solver,
        endgame_card_threshold=cfg.endgame_card_threshold,
        use_actor_aux_belief=True,
        history_window=cfg.history_window,
        num_threads=cfg.num_threads,
        use_bf16=use_bf16,
        seed=cfg.seed,
    )
    engine = BeliefSearchEngine(actors, critic, belief_net=belief_net, cfg=scfg, device=device)

    neural_bidder = (
        NeuralBidder(bidder, device=device, greedy=False, name="DistillBid")
        if bidder is not None
        else None
    )

    init_mode = BiddingMode.STANDARD if cfg.standard_bid_prob > 0.0 else BiddingMode.RANDOM
    venv = VecEnv(
        num_envs=cfg.num_envs,
        num_threads=cfg.num_threads,
        seed=cfg.seed,
        mode=init_mode,
        history_window=cfg.history_window,
        max_voluntary_wild=cfg.max_voluntary_wild,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=True,
    )
    venv.set_standard_bid_prob(cfg.standard_bid_prob)
    obs = venv.reset()

    # Per-env deal filter state
    deal_evaluated = np.zeros(cfg.num_envs, dtype=bool)
    deal_kept = np.zeros(cfg.num_envs, dtype=bool)
    deals_total = 0
    deals_close = 0
    deals_kept_close = 0
    deals_kept_extreme = 0
    step_disagreements = 0
    step_endgames = 0
    regret_sum = 0.0

    accumulators = [_SeatDistillAccumulator() for _ in range(4)]
    total_collected = 0
    in_shard_collected = 0
    shard_paths: List[Path] = []
    shard_dir_path = Path(shard_dir) if shard_dir is not None else None
    if shard_dir_path is not None:
        shard_dir_path.mkdir(parents=True, exist_ok=True)
    next_log = log_every

    def _flush_shard() -> None:
        nonlocal accumulators, in_shard_collected
        if shard_dir_path is None or in_shard_collected == 0:
            return
        sp = shard_dir_path / f"shard_{len(shard_paths):03d}.pt"
        payload = {
            "history_window": cfg.history_window,
            "num_samples": in_shard_collected,
            "seats": [acc.pack() for acc in accumulators],
        }
        torch.save(payload, sp)
        shard_paths.append(sp)
        mb = sp.stat().st_size / (1024 * 1024)
        print(f"  [Shard] Flushed {sp.name} ({in_shard_collected} samples, {mb:.1f} MB)", flush=True)
        accumulators = [_SeatDistillAccumulator() for _ in range(4)]
        in_shard_collected = 0

    while total_collected < cfg.target_samples:
        actions = np.zeros(cfg.num_envs, dtype=np.int32)
        phases = obs["phases"]

        # 1. Handle BIDDING phase envs
        bid_idx = np.flatnonzero(phases == int(Phase.BIDDING))
        if len(bid_idx) > 0:
            deal_evaluated[bid_idx] = False
            deal_kept[bid_idx] = False
            if neural_bidder is not None:
                actions[bid_idx] = neural_bidder.select_bids(obs, bid_idx)
            else:
                # Fallback random legal bid
                masks = obs["legal_bid_masks"][bid_idx]
                for k, ei in enumerate(bid_idx):
                    legal = np.flatnonzero(masks[k])
                    actions[ei] = int(rng.choice(legal))

        # 2. Handle PLAYING phase envs
        play_idx = np.flatnonzero(phases == int(Phase.PLAYING))
        if len(play_idx) > 0:
            # Evaluate Turn-0 deal filter for newly started playing deals
            need_t0 = play_idx[~deal_evaluated[play_idx]]
            if len(need_t0) > 0:
                with amp_ctx:
                    of_t0 = torch.from_numpy(obs["oracle_feats"][need_t0]).to(device, non_blocking=True)
                    hr_t0 = torch.from_numpy(obs["history_raw"][need_t0]).to(device, non_blocking=True)
                    hl_t0 = torch.from_numpy(obs["history_lens"][need_t0]).to(device, non_blocking=True)
                    p_t0 = engine.critic.predict_prob(of_t0, hr_t0, hl_t0).cpu().numpy()
                for k, ei in enumerate(need_t0):
                    p0 = float(p_t0[k])
                    deals_total += 1
                    is_close = (cfg.close_lo <= p0 <= cfg.close_hi)
                    if is_close:
                        deals_close += 1
                        keep = True
                        deals_kept_close += 1
                    else:
                        keep = bool(rng.random() < cfg.extreme_keep_prob)
                        if keep:
                            deals_kept_extreme += 1
                    deal_evaluated[ei] = True
                    deal_kept[ei] = keep

            # Precompute current OracleCritic win prob on kept playing envs (for step-level focus)
            kept_play = play_idx[deal_kept[play_idx]]
            p_cur_map: Dict[int, float] = {}
            if len(kept_play) > 0:
                with amp_ctx:
                    of_k = torch.from_numpy(obs["oracle_feats"][kept_play]).to(device, non_blocking=True)
                    hr_k = torch.from_numpy(obs["history_raw"][kept_play]).to(device, non_blocking=True)
                    hl_k = torch.from_numpy(obs["history_lens"][kept_play]).to(device, non_blocking=True)
                    p_k = engine.critic.predict_prob(of_k, hr_k, hl_k).cpu().numpy()
                for k, ei in enumerate(kept_play):
                    p_cur_map[int(ei)] = float(p_k[k])

            rel_seats_play = obs["relative_seats"][play_idx]
            with amp_ctx:
                for seat in range(4):
                    if total_collected >= cfg.target_samples:
                        break
                    local_mask = rel_seats_play == seat
                    if not np.any(local_mask):
                        continue
                    s_envs = play_idx[local_mask]
                    sb = slice_ragged_obs_to_device(obs, s_envs, device, include_groups=False)
                    actor = engine.actors[seat]
                    use_aux = (
                        engine.belief_net is None
                        and engine.cfg.use_actor_aux_belief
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

                    need_search_local: List[Tuple[int, int, np.ndarray, int]] = []
                    for j, env_i_np in enumerate(s_envs):
                        env_i = int(env_i_np)
                        a0, a1 = int(offsets_s[j]), int(offsets_s[j + 1])
                        p_slice = probs_np[a0:a1]
                        top1 = int(np.argmax(p_slice))
                        top1_p = float(p_slice[top1])
                        actions[env_i] = top1

                        if not deal_kept[env_i] or (a1 - a0) <= 1 or total_collected >= cfg.target_samples:
                            continue

                        # Immediate 1-move win check
                        hand_tot = int(obs["hands"][env_i].sum())
                        g0, g1 = int(obs["offsets"][env_i]), int(obs["offsets"][env_i + 1])
                        raw_slice = obs["raw_actions"][g0:g1]
                        win_pos = np.flatnonzero((raw_slice[:, 16] != 0) & (raw_slice[:, 15] == hand_tot))
                        if len(win_pos) > 0:
                            actions[env_i] = int(win_pos[0])
                            continue

                        tot_rem = int(obs["hand_counts"][env_i].sum())
                        in_eg = (tot_rem <= cfg.endgame_card_threshold) and (top1_p < cfg.endgame_skip_threshold)
                        p_cur = p_cur_map.get(env_i, 0.5)
                        is_live_mid = (top1_p < cfg.skip_threshold) and (cfg.midgame_lo <= p_cur <= cfg.midgame_hi)
                        if in_eg or is_live_mid:
                            need_search_local.append((j, env_i, p_slice, top1))

                    if not need_search_local:
                        continue

                    own_probs_batch: Optional[np.ndarray] = None
                    bomb_probs_batch: Optional[np.ndarray] = None
                    if engine.belief_net is not None:
                        sub_idx = torch.tensor([it[0] for it in need_search_local], dtype=torch.long, device=device)
                        if engine.cfg.use_bomb_clustering:
                            own_t, bomb_t = engine.belief_net.predict_belief_full(
                                sb["state_feats"][sub_idx],
                                sb["history_raw"][sub_idx],
                                sb["history_lens"][sub_idx],
                            )
                            own_probs_batch = own_t.cpu().numpy().astype(np.float32, copy=False)
                            bomb_probs_batch = bomb_t.cpu().numpy().astype(np.float32, copy=False)
                        else:
                            own_probs_batch = (
                                engine.belief_net.predict_ownership_probs(
                                    sb["state_feats"][sub_idx],
                                    sb["history_raw"][sub_idx],
                                    sb["history_lens"][sub_idx],
                                )
                                .cpu()
                                .numpy()
                                .astype(np.float32, copy=False)
                            )
                    elif use_aux and backbone_h is not None:
                        sub_idx = torch.tensor([it[0] for it in need_search_local], dtype=torch.long, device=device)
                        if engine.cfg.use_bomb_clustering:
                            own_t, bomb_t = actor.predict_aux_belief_full(backbone_h[sub_idx])
                            own_probs_batch = own_t.cpu().numpy().astype(np.float32, copy=False)
                            bomb_probs_batch = bomb_t.cpu().numpy().astype(np.float32, copy=False)
                        else:
                            own_probs_batch = (
                                actor.predict_aux_ownership_probs(backbone_h[sub_idx])
                                .cpu()
                                .numpy()
                                .astype(np.float32, copy=False)
                            )

                    for b_pos, (j, env_i, p_slice, greedy_idx) in enumerate(need_search_local):
                        if total_collected >= cfg.target_samples:
                            break
                        st_ref = venv.state(env_i)
                        all_acts = st_ref.legal_actions(cfg.max_voluntary_wild)
                        if len(all_acts) != len(p_slice):
                            continue
                        own_p = own_probs_batch[b_pos] if own_probs_batch is not None else None
                        bomb_p = bomb_probs_batch[b_pos] if bomb_probs_batch is not None else None
                        acting_is_ll = (seat == 0)
                        best_idx, scored, used_eg, solved_frac = engine._select_and_evaluate_candidates(
                            st_ref, all_acts, p_slice, own_p, acting_is_ll,
                            max_voluntary_wild=cfg.max_voluntary_wild,
                            bomb_probs=bomb_p,
                        )

                        cand_idx_arr = np.array([x[0] for x in scored], dtype=np.int32)
                        cand_pr_arr = np.array([x[1] for x in scored], dtype=np.float32)
                        cand_ev_arr = np.array([x[2] for x in scored], dtype=np.float32)
                        # BeliefSearchEngine already mean-shift calibrates eliminated Stage-1 moves
                        # strictly below the last Stage-2 finalist; preserve true gaps directly.
                        cand_comb_arr = np.array([x[3] for x in scored], dtype=np.float32)
                        best_comb = float(cand_comb_arr[0])

                        ev_map = {x[0]: float(x[2]) for x in scored}
                        best_ev = float(scored[0][2])
                        greedy_ev = ev_map.get(greedy_idx, best_ev)
                        regret = max(0.0, best_ev - greedy_ev)

                        g0, g1 = int(obs["offsets"][env_i]), int(obs["offsets"][env_i + 1])
                        accumulators[seat].add(
                            state_feat=obs["state_feats"][env_i],
                            oracle_feat=obs["oracle_feats"][env_i],
                            history_raw=obs["history_raw"][env_i],
                            history_len=int(obs["history_lens"][env_i]),
                            hand=obs["hands"][env_i],
                            raw_actions=obs["raw_actions"][g0:g1],
                            action_group_counts=obs["action_group_counts"][g0:g1],
                            cand_local_idx=cand_idx_arr,
                            cand_ev=cand_ev_arr,
                            cand_prior=cand_pr_arr,
                            cand_comb=cand_comb_arr,
                            solved_frac=solved_frac,
                            regret=regret,
                            greedy_local=greedy_idx,
                            best_local=best_idx,
                        )
                        total_collected += 1
                        in_shard_collected += 1
                        if best_idx != greedy_idx:
                            step_disagreements += 1
                        if used_eg:
                            step_endgames += 1
                        regret_sum += regret

                        # Step trajectory using Search teacher (with mild early stochasticity for state diversity)
                        chosen_step = best_idx
                        if (
                            int(obs["history_lens"][env_i]) < cfg.early_stochastic_plies
                            and rng.random() < cfg.early_stochastic_prob
                            and len(cand_comb_arr) >= 2
                        ):
                            logits_step = (cand_comb_arr - best_comb) / max(1e-3, cfg.early_temp)
                            logits_step = logits_step - np.max(logits_step)
                            ps = np.exp(logits_step)
                            ps = ps / np.sum(ps)
                            chosen_step = int(cand_idx_arr[int(rng.choice(len(cand_idx_arr), p=ps))])
                        actions[env_i] = chosen_step

                        if total_collected >= next_log:
                            el = time.perf_counter() - t0
                            rate = total_collected / max(1e-3, el)
                            eta = (cfg.target_samples - total_collected) / max(1e-3, rate)
                            print(
                                f"[Collect] {total_collected:6d}/{cfg.target_samples} ({rate:5.1f} s/s, ETA {eta/60:.1f}m) | "
                                f"Disagree={step_disagreements/total_collected*100:.1f}% "
                                f"EG={step_endgames/total_collected*100:.1f}% "
                                f"MeanRegret={regret_sum/total_collected:.4f} | "
                                f"Deals kept={deals_kept_close}C+{deals_kept_extreme}E/{deals_total}",
                                flush=True,
                            )
                            next_log += log_every

                        if shard_dir_path is not None and in_shard_collected >= cfg.shard_size:
                            _flush_shard()

        obs = venv.step(actions)
        # Reset deal filter flags for envs that just finished & auto-reset
        done_envs = np.flatnonzero(obs["dones"] != 0)
        if len(done_envs) > 0:
            deal_evaluated[done_envs] = False
            deal_kept[done_envs] = False
        redealed_envs = np.flatnonzero(obs["redealed"] != 0)
        if len(redealed_envs) > 0:
            deal_evaluated[redealed_envs] = False
            deal_kept[redealed_envs] = False

    elapsed = time.perf_counter() - t0
    stats = {
        "total_samples": float(total_collected),
        "elapsed_sec": elapsed,
        "samples_per_sec": total_collected / max(1e-3, elapsed),
        "disagree_rate": step_disagreements / max(1, total_collected),
        "endgame_rate": step_endgames / max(1, total_collected),
        "mean_regret": regret_sum / max(1, total_collected),
        "deals_total": float(deals_total),
        "deals_close": float(deals_close),
        "deals_kept_close": float(deals_kept_close),
        "deals_kept_extreme": float(deals_kept_extreme),
    }
    if shard_dir_path is not None:
        _flush_shard()
        return shard_paths, stats
    dataset = {
        "history_window": cfg.history_window,
        "stats": stats,
        "seats": [acc.pack() for acc in accumulators],
    }
    return dataset, stats


def _slice_seat_minibatch(
    sd: Dict[str, torch.Tensor],
    indices: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    idx_t = torch.from_numpy(indices).to(torch.long)
    B = len(indices)

    a_off = sd["action_offsets"].numpy()
    c_off = sd["cand_offsets"].numpy()
    raw_all = sd["raw_actions"]
    gcnt_all = sd["action_group_counts"]
    cidx_all = sd["cand_local_idx"]
    cev_all = sd["cand_ev"]
    cpr_all = sd["cand_prior"]
    ccomb_all = sd.get("cand_comb", None)

    raw_chunks = []
    gcnt_chunks = []
    env_ids_chunks = []
    a_lens = np.empty(B, dtype=np.int64)

    c_global_chunks = []
    c_env_chunks = []
    cev_chunks = []
    cpr_chunks = []
    ccomb_chunks = []

    running_a = 0
    for b_pos, sample_i in enumerate(indices):
        a0, a1 = int(a_off[sample_i]), int(a_off[sample_i + 1])
        cnt = a1 - a0
        a_lens[b_pos] = cnt
        raw_chunks.append(raw_all[a0:a1])
        gcnt_chunks.append(gcnt_all[a0:a1])
        env_ids_chunks.append(torch.full((cnt,), b_pos, dtype=torch.int64))

        c0, c1 = int(c_off[sample_i]), int(c_off[sample_i + 1])
        ccnt = c1 - c0
        c_global_chunks.append(cidx_all[c0:c1].to(torch.int64) + running_a)
        c_env_chunks.append(torch.full((ccnt,), b_pos, dtype=torch.int64))
        cev_chunks.append(cev_all[c0:c1])
        cpr_chunks.append(cpr_all[c0:c1])
        if ccomb_all is not None:
            ccomb_chunks.append(ccomb_all[c0:c1])
        running_a += cnt

    out_mb = {
        "state_feats": sd["state_feats"][idx_t].to(device, dtype=torch.float32, non_blocking=True),
        "oracle_feats": sd["oracle_feats"][idx_t].to(device, dtype=torch.float32, non_blocking=True),
        "history_raw": sd["history_raw"][idx_t].to(device, non_blocking=True),
        "history_lens": sd["history_lens"][idx_t].to(device, non_blocking=True),
        "hands": sd["hands"][idx_t].to(device, non_blocking=True),
        "raw_actions": torch.cat(raw_chunks, dim=0).to(device, non_blocking=True),
        "action_group_counts": torch.cat(gcnt_chunks, dim=0).to(device, non_blocking=True),
        "env_ids": torch.cat(env_ids_chunks, dim=0).to(device, non_blocking=True),
        "cand_global_idx": torch.cat(c_global_chunks, dim=0).to(device, non_blocking=True),
        "cand_env_ids": torch.cat(c_env_chunks, dim=0).to(device, non_blocking=True),
        "cand_ev": torch.cat(cev_chunks, dim=0).to(device, non_blocking=True),
        "cand_prior": torch.cat(cpr_chunks, dim=0).to(device, non_blocking=True),
        "solved_frac": sd["solved_frac"][idx_t].to(device, non_blocking=True),
        "regret": sd["regret"][idx_t].to(device, non_blocking=True),
        "best_local": sd["best_local"][idx_t].to(device, non_blocking=True),
        "action_starts": torch.tensor(
            np.concatenate([[0], np.cumsum(a_lens[:-1])]) if B > 0 else [],
            dtype=torch.int64,
            device=device,
        ),
    }
    if ccomb_all is not None:
        out_mb["cand_comb"] = torch.cat(ccomb_chunks, dim=0).to(device, non_blocking=True)
    return out_mb


def _iter_action_budget_batches(
    indices: np.ndarray,
    action_offsets: np.ndarray,
    max_steps: int,
    max_actions: int,
) -> List[np.ndarray]:
    batches: List[np.ndarray] = []
    cur: List[int] = []
    cur_acts = 0
    for idx in indices:
        n_a = int(action_offsets[idx + 1] - action_offsets[idx])
        if cur and (len(cur) >= max_steps or cur_acts + n_a > max_actions):
            batches.append(np.asarray(cur, dtype=np.int64))
            cur = []
            cur_acts = 0
        cur.append(int(idx))
        cur_acts += n_a
    if cur:
        batches.append(np.asarray(cur, dtype=np.int64))
    return batches


def _compute_distill_batch_losses(
    actor: SeatActor,
    ref_actor: SeatActor,
    mb: Dict[str, torch.Tensor],
    cfg: DistillTrainConfig,
    amp_ctx: Any,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    B = mb["state_feats"].shape[0]
    with amp_ctx:
        if actor.use_aux_belief:
            logits, backbone_h = actor.forward_with_backbone(
                mb["state_feats"],
                mb["history_raw"],
                mb["history_lens"],
                mb["raw_actions"],
                mb["hands"],
                mb["env_ids"],
                mb["action_group_counts"],
                prior_tau=0.0,
            )
            aux_loss, aux_m = actor.compute_aux_belief_loss(backbone_h, mb["oracle_feats"])
        else:
            logits = actor(
                mb["state_feats"],
                mb["history_raw"],
                mb["history_lens"],
                mb["raw_actions"],
                mb["hands"],
                mb["env_ids"],
                mb["action_group_counts"],
                prior_tau=0.0,
            )
            aux_loss = torch.zeros((), dtype=torch.float32, device=logits.device)
            aux_m = {"aux_nll_gain": 0.0, "aux_bomb_f1": 0.0}

        with torch.no_grad():
            ref_logits = ref_actor(
                mb["state_feats"],
                mb["history_raw"],
                mb["history_lens"],
                mb["raw_actions"],
                mb["hands"],
                mb["env_ids"],
                mb["action_group_counts"],
                prior_tau=0.0,
            )

    # 1. Conditional teacher KL over searched candidate set C (float32 for numerical stability)
    c_env = mb["cand_env_ids"]
    c_logits = logits[mb["cand_global_idx"]].to(torch.float32)
    c_log_p, _ = segmented_log_softmax(c_logits, c_env, B)

    # Build teacher target over C strictly aligned with AuxSearchV2._combine_score
    is_eg_env = mb["solved_frac"] >= 0.8
    temps = torch.where(
        is_eg_env,
        torch.full_like(mb["solved_frac"], cfg.endgame_temp),
        torch.full_like(mb["solved_frac"], cfg.midgame_temp),
    )
    t_per_c = temps[c_env]
    if cfg.use_search_comb_target and "cand_comb" in mb:
        teacher_scores = mb["cand_comb"] / t_per_c
    elif cfg.use_search_comb_target:
        # Fallback for legacy shards without cand_comb: exact _combine_score formula
        pw = torch.where(
            is_eg_env,
            torch.full_like(mb["solved_frac"], 0.002),
            torch.full_like(mb["solved_frac"], 0.01),
        )[c_env]
        comb_est = mb["cand_ev"] + pw * torch.log(mb["cand_prior"].clamp(min=0.02))
        teacher_scores = comb_est / t_per_c
    else:
        teacher_scores = (
            mb["cand_ev"] / t_per_c
            + cfg.prior_exponent * torch.log(mb["cand_prior"].clamp(min=1e-4))
        )
    t_log_p, t_p = segmented_log_softmax(teacher_scores, c_env, B)

    kl_per_cand = t_p * (t_log_p - c_log_p)
    kl_per_env = torch.zeros((B,), dtype=torch.float32, device=logits.device)
    kl_per_env.scatter_add_(0, c_env, kl_per_cand)

    weights = (1.0 + cfg.regret_scale * mb["regret"].clamp(min=0.0)).clamp(max=cfg.regret_max_weight)
    distill_loss = (kl_per_env * weights).sum() / weights.sum().clamp(min=1e-6)

    # 2. Full-action-space anchor KL(pi_ref || pi_theta) to prevent forgetting unsearched moves
    full_log_p, _ = segmented_log_softmax(logits.to(torch.float32), mb["env_ids"], B)
    ref_log_p, ref_p = segmented_log_softmax(ref_logits.to(torch.float32), mb["env_ids"], B)
    anchor_kl_per_env = torch.zeros((B,), dtype=torch.float32, device=logits.device)
    anchor_kl_per_env.scatter_add_(0, mb["env_ids"], ref_p * (ref_log_p - full_log_p))
    anchor_loss = anchor_kl_per_env.mean()

    total_loss = distill_loss + cfg.anchor_coef * anchor_loss + cfg.aux_coef * aux_loss

    with torch.no_grad():
        # Measure Top-1 agreement with Search teacher's best_local + expected Search EV over candidates C
        a_starts = mb["action_starts"]
        neg_inf = torch.full((B,), -1e9, dtype=torch.float32, device=logits.device)
        max_logit = neg_inf.scatter_reduce(0, mb["env_ids"], logits.to(torch.float32), reduce="amax", include_self=True)
        best_global = a_starts + mb["best_local"].to(torch.int64)
        best_logit = logits[best_global].to(torch.float32)
        agree_search = float((best_logit >= max_logit - 1e-6).to(torch.float32).mean().item())

        # Expected EV under student's candidate distribution vs base prior's candidate distribution
        c_p = torch.exp(c_log_p)
        stu_ev = torch.zeros((B,), dtype=torch.float32, device=logits.device)
        stu_ev.scatter_add_(0, c_env, c_p * mb["cand_ev"])
        base_p_norm_den = torch.zeros((B,), dtype=torch.float32, device=logits.device)
        base_p_norm_den.scatter_add_(0, c_env, mb["cand_prior"])
        base_ev = torch.zeros((B,), dtype=torch.float32, device=logits.device)
        base_ev.scatter_add_(0, c_env, (mb["cand_prior"] / base_p_norm_den[c_env].clamp(min=1e-6)) * mb["cand_ev"])
        ev_gain = float((stu_ev - base_ev).mean().item())

    return total_loss, {
        "distill_kl": float(kl_per_env.mean().item()),
        "anchor_kl": float(anchor_loss.item()),
        "aux_nll_gain": float(aux_m["aux_nll_gain"]),
        "aux_bomb_f1": float(aux_m["aux_bomb_f1"]),
        "agree_search": agree_search,
        "ev_gain": ev_gain,
    }


def train_search_distillation(
    actors: List[SeatActor],
    dataset: Dict[str, Any],
    cfg: DistillTrainConfig,
) -> Dict[str, float]:
    """Fine-tune 4 SeatActors via regret-weighted Search-to-Policy KL distillation + anchor + aux belief."""
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = cfg.use_bf16 and (device.type == "cuda")
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)
    rng = np.random.default_rng(cfg.seed)

    ref_actors = [copy.deepcopy(a).to(device).eval() for a in actors]
    for ra in ref_actors:
        for p in ra.parameters():
            p.requires_grad_(False)

    summary_metrics: Dict[str, float] = {}
    t0 = time.perf_counter()

    for seat in range(4):
        sd = dataset["seats"][seat]
        n = int(sd["num_samples"].item())
        if n < 16:
            print(f"[Distill {SEAT_NAMES[seat]}] Skipped (only {n} samples)", flush=True)
            continue

        actor = actors[seat].to(device)
        ref_actor = ref_actors[seat]
        a_off = sd["action_offsets"].numpy()

        perm = rng.permutation(n)
        n_val = max(1, int(round(n * cfg.val_frac)))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=cfg.weight_decay)

        def eval_split(split_idx: np.ndarray) -> Dict[str, float]:
            actor.eval()
            m_sum = {
                "distill_kl": 0.0,
                "anchor_kl": 0.0,
                "aux_nll_gain": 0.0,
                "aux_bomb_f1": 0.0,
                "agree_search": 0.0,
                "ev_gain": 0.0,
            }
            tot = 0
            with torch.no_grad():
                for b_idx in _iter_action_budget_batches(
                    split_idx, a_off, cfg.max_steps_per_minibatch, cfg.max_actions_per_minibatch
                ):
                    mb = _slice_seat_minibatch(sd, b_idx, device)
                    _, bm = _compute_distill_batch_losses(actor, ref_actor, mb, cfg, amp_ctx)
                    bs = len(b_idx)
                    for k in m_sum:
                        m_sum[k] += bm[k] * bs
                    tot += bs
            return {k: v / max(1, tot) for k, v in m_sum.items()}

        val_before = eval_split(val_idx)
        best_val_kl = val_before["distill_kl"]
        best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

        total_steps = max(1, cfg.epochs * len(
            _iter_action_budget_batches(tr_idx, a_off, cfg.max_steps_per_minibatch, cfg.max_actions_per_minibatch)
        ))
        step_i = 0

        for ep in range(1, cfg.epochs + 1):
            actor.train()
            tr_perm = rng.permutation(tr_idx)
            batches = _iter_action_budget_batches(
                tr_perm, a_off, cfg.max_steps_per_minibatch, cfg.max_actions_per_minibatch
            )
            for b_idx in batches:
                prog = step_i / float(max(1, total_steps - 1))
                lr_now = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1.0 + float(np.cos(np.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                mb = _slice_seat_minibatch(sd, b_idx, device)
                opt.zero_grad(set_to_none=True)
                loss, _ = _compute_distill_batch_losses(actor, ref_actor, mb, cfg, amp_ctx)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                opt.step()
                step_i += 1

            val_m = eval_split(val_idx)
            if val_m["distill_kl"] < best_val_kl:
                best_val_kl = val_m["distill_kl"]
                best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            print(
                f"  [{SEAT_NAMES[seat]} ep {ep}/{cfg.epochs} | n_tr={len(tr_idx)} n_val={len(val_idx)}] "
                f"val_KL={val_m['distill_kl']:.4f} (base {val_before['distill_kl']:.4f}) | "
                f"agree={val_m['agree_search']*100:.1f}% (base {val_before['agree_search']*100:.1f}%) | "
                f"ev_gain={val_m['ev_gain']:+.4f} | anchor={val_m['anchor_kl']:.4f} | "
                f"aux(g={val_m['aux_nll_gain']:+.3f}, bF1={val_m['aux_bomb_f1']:.2f})",
                flush=True,
            )

        actor.load_state_dict(best_state)
        actor.eval()
        val_final = eval_split(val_idx)
        summary_metrics[f"{SEAT_NAMES[seat]}/val_kl_before"] = val_before["distill_kl"]
        summary_metrics[f"{SEAT_NAMES[seat]}/val_kl_after"] = val_final["distill_kl"]
        summary_metrics[f"{SEAT_NAMES[seat]}/agree_before"] = val_before["agree_search"]
        summary_metrics[f"{SEAT_NAMES[seat]}/agree_after"] = val_final["agree_search"]
        summary_metrics[f"{SEAT_NAMES[seat]}/ev_gain_after"] = val_final["ev_gain"]

    summary_metrics["elapsed_sec"] = time.perf_counter() - t0
    return summary_metrics


def train_search_distillation_shards(
    actors: List[SeatActor],
    weighted_shards: List[Tuple[str | Path, float]],
    cfg: DistillTrainConfig,
) -> Dict[str, float]:
    """Stream-train 4 SeatActors across multiple sharded `.pt` files with per-shard weights."""
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = cfg.use_bf16 and (device.type == "cuda")
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)
    rng = np.random.default_rng(cfg.seed)

    ref_actors = [copy.deepcopy(a).to(device).eval() for a in actors]
    for ra in ref_actors:
        for p in ra.parameters():
            p.requires_grad_(False)

    shard_entries = [(Path(p), float(w)) for p, w in weighted_shards]
    # Precompute deterministic per-shard train/val index splits & batch count estimate
    split_meta: List[Dict[int, Tuple[np.ndarray, np.ndarray, int]]] = []
    for s_idx, (sp, _) in enumerate(shard_entries):
        d = torch.load(sp, map_location="cpu", weights_only=False)
        s_rng = np.random.default_rng(cfg.seed + 9973 * (s_idx + 1))
        per_seat: Dict[int, Tuple[np.ndarray, np.ndarray, int]] = {}
        for seat in range(4):
            sd = d["seats"][seat]
            n = int(sd["num_samples"].item())
            if n == 0:
                per_seat[seat] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0)
                continue
            perm = s_rng.permutation(n)
            n_val = max(1, int(round(n * cfg.val_frac))) if n >= 20 else 0
            val_idx = perm[:n_val]
            tr_idx = perm[n_val:]
            n_b = len(_iter_action_budget_batches(
                tr_idx, sd["action_offsets"].numpy(), cfg.max_steps_per_minibatch, cfg.max_actions_per_minibatch
            ))
            per_seat[seat] = (tr_idx, val_idx, n_b)
        split_meta.append(per_seat)
        del d

    summary_metrics: Dict[str, float] = {}
    t0 = time.perf_counter()

    for seat in range(4):
        total_tr = sum(len(m[seat][0]) for m in split_meta)
        total_val = sum(len(m[seat][1]) for m in split_meta)
        if total_tr < 16:
            print(f"[Distill {SEAT_NAMES[seat]}] Skipped (only {total_tr} train samples)", flush=True)
            continue

        actor = actors[seat].to(device)
        ref_actor = ref_actors[seat]
        opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=cfg.weight_decay)

        def eval_all_val() -> Dict[str, float]:
            actor.eval()
            m_sum = {
                "distill_kl": 0.0,
                "anchor_kl": 0.0,
                "aux_nll_gain": 0.0,
                "aux_bomb_f1": 0.0,
                "agree_search": 0.0,
                "ev_gain": 0.0,
            }
            tot = 0
            with torch.no_grad():
                for s_idx, (sp, _) in enumerate(shard_entries):
                    val_idx = split_meta[s_idx][seat][1]
                    if len(val_idx) == 0:
                        continue
                    d = torch.load(sp, map_location="cpu", weights_only=False)
                    sd = d["seats"][seat]
                    a_off = sd["action_offsets"].numpy()
                    for b_idx in _iter_action_budget_batches(
                        val_idx, a_off, cfg.max_steps_per_minibatch, cfg.max_actions_per_minibatch
                    ):
                        mb = _slice_seat_minibatch(sd, b_idx, device)
                        _, bm = _compute_distill_batch_losses(actor, ref_actor, mb, cfg, amp_ctx)
                        bs = len(b_idx)
                        for k in m_sum:
                            m_sum[k] += bm[k] * bs
                        tot += bs
                    del d
            return {k: v / max(1, tot) for k, v in m_sum.items()}

        val_before = eval_all_val()
        best_val_kl = val_before["distill_kl"]
        best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

        est_steps = max(1, cfg.epochs * sum(m[seat][2] for m in split_meta))
        step_i = 0

        for ep in range(1, cfg.epochs + 1):
            actor.train()
            shard_order = rng.permutation(len(shard_entries))
            for s_idx_np in shard_order:
                s_idx = int(s_idx_np)
                sp, s_weight = shard_entries[s_idx]
                tr_idx = split_meta[s_idx][seat][0]
                if len(tr_idx) == 0:
                    continue
                d = torch.load(sp, map_location="cpu", weights_only=False)
                sd = d["seats"][seat]
                a_off = sd["action_offsets"].numpy()
                tr_perm = rng.permutation(tr_idx)
                batches = _iter_action_budget_batches(
                    tr_perm, a_off, cfg.max_steps_per_minibatch, cfg.max_actions_per_minibatch
                )
                for b_idx in batches:
                    prog = min(1.0, step_i / float(max(1, est_steps - 1)))
                    lr_now = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1.0 + float(np.cos(np.pi * prog)))
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now * s_weight

                    mb = _slice_seat_minibatch(sd, b_idx, device)
                    opt.zero_grad(set_to_none=True)
                    loss, _ = _compute_distill_batch_losses(actor, ref_actor, mb, cfg, amp_ctx)
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    opt.step()
                    step_i += 1
                del d

            val_m = eval_all_val()
            if val_m["distill_kl"] < best_val_kl:
                best_val_kl = val_m["distill_kl"]
                best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            print(
                f"  [{SEAT_NAMES[seat]} ep {ep}/{cfg.epochs} | n_tr={total_tr} n_val={total_val} shards={len(shard_entries)}] "
                f"val_KL={val_m['distill_kl']:.4f} (base {val_before['distill_kl']:.4f}) | "
                f"agree={val_m['agree_search']*100:.1f}% (base {val_before['agree_search']*100:.1f}%) | "
                f"ev_gain={val_m['ev_gain']:+.4f} | anchor={val_m['anchor_kl']:.4f} | "
                f"aux(g={val_m['aux_nll_gain']:+.3f}, bF1={val_m['aux_bomb_f1']:.2f})",
                flush=True,
            )

        actor.load_state_dict(best_state)
        actor.eval()
        val_final = eval_all_val()
        summary_metrics[f"{SEAT_NAMES[seat]}/val_kl_before"] = val_before["distill_kl"]
        summary_metrics[f"{SEAT_NAMES[seat]}/val_kl_after"] = val_final["distill_kl"]
        summary_metrics[f"{SEAT_NAMES[seat]}/agree_before"] = val_before["agree_search"]
        summary_metrics[f"{SEAT_NAMES[seat]}/agree_after"] = val_final["agree_search"]
        summary_metrics[f"{SEAT_NAMES[seat]}/ev_gain_after"] = val_final["ev_gain"]

    summary_metrics["elapsed_sec"] = time.perf_counter() - t0
    return summary_metrics
