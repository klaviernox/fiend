from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiend import BiddingMode, Phase, VecEnv, WinnerTeam
from fiend.bots.policy_bot import NeuralPolicyBot, slice_ragged_obs_to_device
from fiend.models.actor import SeatActor
from fiend.models.bidder import BiddingNet, HeuristicBidder
from fiend.models.critic import OracleCritic
from fiend.rl.buffer import GlobalEpisodeGAETracker, SeatRolloutBuffer
from fiend.rl.human_pool import HumanStylePool
from fiend.rl.league import HistoricalOpponentPool
from fiend.rl.ragged import (
    normalized_logical_marginal_entropy,
    segmented_log_softmax,
    segmented_sample,
)


SEAT_NAMES = ("seat0_LL", "seat1_Down", "seat2_Across", "seat3_Up")


@dataclass
class PPOConfig:
    # Environment
    num_envs: int = 256
    num_threads: int = 14
    history_window: int = 24
    max_voluntary_wild: int = 4
    standard_bid_prob: float = 0.0
    bidder_ckpt: Optional[str] = None
    bid_greedy: bool = False
    seed: int = 42

    # Rollout & Minibatching
    steps_per_seat: int = 8192
    actor_epochs: int = 3
    critic_epochs: int = 3
    max_steps_per_minibatch: int = 512
    max_actions_per_minibatch: int = 65536
    critic_batch_size: int = 512

    # PPO Hyperparameters
    actor_lr: float = 3e-4
    critic_lr: float = 5e-4
    actor_lr_end: Optional[float] = None
    critic_lr_end: Optional[float] = None
    weight_decay: float = 1e-4
    clip_eps: float = 0.2
    ent_coef: float = 0.015
    ent_coef_end: Optional[float] = None
    schedule_total_updates: int = 0
    schedule_decay_start_frac: float = 0.35
    gae_lambda: float = 0.97
    max_grad_norm: float = 1.0

    # Log-Multiplicity Prior annealing (tau: 1.0 -> 0.0)
    prior_tau_start: float = 1.0
    prior_tau_end: float = 0.0
    prior_tau_anneal_steps: int = 2_000_000

    # Historical Opponent Pool + Optional Mode-3 Stylized Human Mixed Table
    selfplay_ratio: float = 0.80
    human_table_ratio: float = 0.0
    human_table_adv_weight: float = 0.75
    human_pool_v1_ckpt: Optional[str] = None
    human_pool_v1_bid_ckpt: Optional[str] = None
    human_pool_heuristic_prob: float = 0.20
    pool_max_size: int = 20
    pool_add_interval_updates: int = 10

    # Architecture
    hist_dim: int = 128
    backbone_dim: int = 512
    embed_dim: int = 256
    num_res_blocks: int = 3
    history_arch: str = "gru"
    history_layers: int = 1
    history_heads: int = 4
    use_aux_belief: bool = False
    aux_coef: float = 0.25
    aux_ramp_updates: int = 30

    # System
    device: str = "cuda"
    use_bf16: bool = True
    use_compile: bool = False
    checkpoint_dir: str = "checkpoints/play_v1"
    log_dir: str = "runs/play_v1"


class CTDEPPOTrainer:
    """Four-seat asymmetric Split-Encoder CTDE PPO trainer with BCE OracleCritic."""

    def __init__(self, cfg: PPOConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_bf16 = cfg.use_bf16 and (self.device.type == "cuda")
        self.rng = np.random.default_rng(cfg.seed)

        # 4 independent SeatActors + 1 shared OracleCritic
        actor_kw = dict(
            hist_dim=cfg.hist_dim,
            backbone_dim=cfg.backbone_dim,
            embed_dim=cfg.embed_dim,
            num_res_blocks=cfg.num_res_blocks,
            history_arch=cfg.history_arch,
            history_layers=cfg.history_layers,
            history_heads=cfg.history_heads,
            max_history_window=max(64, cfg.history_window),
            use_aux_belief=cfg.use_aux_belief,
        )
        frozen_kw = dict(actor_kw, use_aux_belief=False)
        self.actors: List[SeatActor] = [SeatActor(**actor_kw).to(self.device) for _ in range(4)]
        self.frozen_actors: List[SeatActor] = [SeatActor(**frozen_kw).to(self.device) for _ in range(4)]
        self.frozen_actors_prev: List[SeatActor] = [SeatActor(**frozen_kw).to(self.device) for _ in range(4)]
        for fa in self.frozen_actors + self.frozen_actors_prev:
            fa.eval()
            for p in fa.parameters():
                p.requires_grad_(False)

        self.critic = OracleCritic(
            hist_dim=cfg.hist_dim,
            backbone_dim=cfg.backbone_dim,
            num_res_blocks=cfg.num_res_blocks,
            history_arch=cfg.history_arch,
            history_layers=cfg.history_layers,
            history_heads=cfg.history_heads,
            max_history_window=max(64, cfg.history_window),
        ).to(self.device)

        if cfg.use_compile and hasattr(torch, "compile"):
            try:
                self.actors = [torch.compile(a, mode="default") for a in self.actors]
                self.critic = torch.compile(self.critic, mode="default")
            except Exception:
                pass

        self.actor_opts = [
            torch.optim.AdamW(a.parameters(), lr=cfg.actor_lr, eps=1e-5, weight_decay=cfg.weight_decay)
            for a in self.actors
        ]
        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5, weight_decay=cfg.weight_decay
        )

        # Optional frozen BiddingNet for mixed STANDARD+RANDOM play training
        self.bidder_net: Optional[BiddingNet] = None
        if cfg.bidder_ckpt:
            bp = torch.load(cfg.bidder_ckpt, map_location=self.device, weights_only=True)
            if "bidder" in bp:
                self.bidder_net = BiddingNet().to(self.device).eval()
                self.bidder_net.load_state_dict(bp["bidder"])
                for p in self.bidder_net.parameters():
                    p.requires_grad_(False)
        self.heur_bidder = HeuristicBidder(name="HeuristicBidder")

        # Environment & buffers
        self.vec_env = VecEnv(
            num_envs=cfg.num_envs,
            num_threads=cfg.num_threads,
            seed=cfg.seed,
            mode=BiddingMode.STANDARD if cfg.standard_bid_prob >= 1.0 else BiddingMode.RANDOM,
            history_window=cfg.history_window,
            max_voluntary_wild=cfg.max_voluntary_wild,
            auto_advance_forced=True,
            auto_reset=True,
            include_oracle=True,
        )
        self.vec_env.set_standard_bid_prob(cfg.standard_bid_prob)
        self.buffers = [
            SeatRolloutBuffer(seat_id=k, num_envs=cfg.num_envs, history_window=cfg.history_window)
            for k in range(4)
        ]
        self.gae_tracker = GlobalEpisodeGAETracker(num_envs=cfg.num_envs)
        self.pool = HistoricalOpponentPool(
            max_size=cfg.pool_max_size,
            checkpoint_dir=cfg.checkpoint_dir,
            seed=cfg.seed + 999,
        )
        self.human_pool: Optional[HumanStylePool] = None
        if cfg.human_table_ratio > 0.0:
            self.human_pool = HumanStylePool(
                num_envs=cfg.num_envs,
                base_actors=self.actors,
                base_bidder=self.bidder_net,
                device=self.device,
                use_bf16=self.use_bf16,
                v1_play_ckpt=cfg.human_pool_v1_ckpt,
                v1_bid_ckpt=cfg.human_pool_v1_bid_ckpt,
                heuristic_seat_prob=cfg.human_pool_heuristic_prob,
                seed=cfg.seed + 7777,
            )

        # Match mode per env:
        #   0 = pure self-play
        #   1 = Latest LL vs Frozen Peasants
        #   2 = Frozen LL vs Latest Peasants
        #   3 = Single-Seat Human-Like Mixed Table (1 latest FIEND + 3 stylized/heuristic players)
        # Modes & frozen slots only switch at episode boundaries (zero mid-episode opponent swap!)
        self.env_match_mode = np.zeros(cfg.num_envs, dtype=np.int8)
        self.target_match_mode = np.zeros(cfg.num_envs, dtype=np.int8)
        self.env_frozen_slot = np.zeros(cfg.num_envs, dtype=np.int8)  # 0=frozen_actors, 1=frozen_actors_prev
        self._cur_pool_snap_tau: float = 0.0
        self._prev_pool_snap_tau: float = 0.0
        self._has_cur_pool_snap: bool = False
        self.total_decision_steps = 0
        self.total_raw_steps = 0
        self.update_count = 0
        self.active_prior_tau = self.current_prior_tau()

        self.obs = self.vec_env.reset()

    def current_prior_tau(self) -> float:
        if self.cfg.prior_tau_anneal_steps <= 0:
            return self.cfg.prior_tau_end
        frac = min(1.0, self.total_decision_steps / float(self.cfg.prior_tau_anneal_steps))
        return self.cfg.prior_tau_start + frac * (self.cfg.prior_tau_end - self.cfg.prior_tau_start)

    def _schedule_progress(self) -> float:
        """Cosine annealing factor in [0, 1] after `schedule_decay_start_frac` of `schedule_total_updates`."""
        tot = self.cfg.schedule_total_updates
        if tot <= 0:
            return 0.0
        frac = min(1.0, max(0.0, self.update_count / float(tot)))
        start = min(0.99, max(0.0, self.cfg.schedule_decay_start_frac))
        if frac <= start:
            return 0.0
        sub = (frac - start) / (1.0 - start)
        return 0.5 * (1.0 - float(np.cos(np.pi * sub)))

    def current_lrs_and_ent_coef(self) -> Tuple[float, float, float]:
        prog = self._schedule_progress()
        a_end = self.cfg.actor_lr if self.cfg.actor_lr_end is None else self.cfg.actor_lr_end
        c_end = self.cfg.critic_lr if self.cfg.critic_lr_end is None else self.cfg.critic_lr_end
        e_end = self.cfg.ent_coef if self.cfg.ent_coef_end is None else self.cfg.ent_coef_end
        cur_a_lr = self.cfg.actor_lr + prog * (a_end - self.cfg.actor_lr)
        cur_c_lr = self.cfg.critic_lr + prog * (c_end - self.cfg.critic_lr)
        cur_ent = self.cfg.ent_coef + prog * (e_end - self.cfg.ent_coef)
        return cur_a_lr, cur_c_lr, cur_ent

    def _assign_rollout_match_modes(self) -> Tuple[Optional[int], float]:
        """Prepare self-play / historical pool / mode-3 human-table split without mid-episode brain swaps."""
        B = self.cfg.num_envs
        n_human = int(round(B * self.cfg.human_table_ratio)) if self.human_pool is not None else 0
        n_human = max(0, min(B - 1, n_human))
        n_non_human = B - n_human

        snap_step: Optional[int] = None
        snap_tau: float = 0.0

        has_hist = (len(self.pool) > 0) and (self.cfg.selfplay_ratio + self.cfg.human_table_ratio < 0.999)
        if has_hist:
            # Preserve current frozen snapshot in frozen_actors_prev for carry-over mid-episode mode 1/2 games
            mid_pool = ((self.env_match_mode == 1) | (self.env_match_mode == 2)) & (self.obs["history_lens"] > 0)
            if self._has_cur_pool_snap and np.any(mid_pool):
                for dst, src in zip(self.frozen_actors_prev, self.frozen_actors):
                    dst.load_state_dict(src.state_dict())
                    dst.eval()
                self._prev_pool_snap_tau = self._cur_pool_snap_tau
                self.env_frozen_slot[mid_pool] = 1

            sampled = self.pool.sample_into(self.frozen_actors)
            if sampled is not None:
                snap_step, snap_tau = sampled
                self._cur_pool_snap_tau = snap_tau
                self._has_cur_pool_snap = True
            else:
                has_hist = False

        if has_hist:
            n_selfplay = min(n_non_human, int(round(B * self.cfg.selfplay_ratio)))
            n_pool = n_non_human - n_selfplay
            self.target_match_mode[:n_selfplay] = 0
            if n_pool > 0:
                half = n_pool // 2
                self.target_match_mode[n_selfplay : n_selfplay + half] = 1
                self.target_match_mode[n_selfplay + half : n_non_human] = 2
        else:
            self.target_match_mode[:n_non_human] = 0

        if n_human > 0:
            self.target_match_mode[n_non_human:] = 3

        # Only apply target modes to episodes that haven't started playing yet (history_len == 0)
        idle = self.obs["history_lens"] == 0
        self.env_match_mode[idle] = self.target_match_mode[idle]
        self.env_frozen_slot[idle] = 0
        if self.human_pool is not None:
            idle_m3 = np.flatnonzero(idle & (self.env_match_mode == 3))
            if len(idle_m3) > 0:
                self.human_pool.reset_envs(idle_m3)
        return snap_step, snap_tau

    def _is_env_seat_trainable(
        self, match_modes: np.ndarray, rel_seats: np.ndarray, cur_players: np.ndarray
    ) -> np.ndarray:
        """True if the acting seat in each env is controlled by the latest (trainable) policy."""
        is_ll = rel_seats == 0
        mask = (
            (match_modes == 0)
            | ((match_modes == 1) & is_ll)
            | ((match_modes == 2) & (~is_ll))
        )
        if self.human_pool is not None:
            mask = mask | ((match_modes == 3) & (cur_players == self.human_pool.hero_abs_seat))
        return mask

    @torch.no_grad()
    def collect_rollout(self) -> Tuple[float, Dict[str, float]]:
        """Collect transitions until every seat has >= steps_per_seat trainable steps."""
        t0 = time.perf_counter()
        prior_tau = self.current_prior_tau()
        self.active_prior_tau = prior_tau
        pool_snap_step, pool_snap_tau = self._assign_rollout_match_modes()

        for buf in self.buffers:
            buf.reset()
        self.gae_tracker.reset()
        for a in self.actors:
            a.eval()
        self.critic.eval()

        B = self.cfg.num_envs
        rollout_dec_steps = 0
        rollout_forced_steps = 0
        ep_finished = 0
        ep_ll_wins = 0
        ht_finished = 0
        ht_ll_finished = 0
        ht_ll_wins = 0
        ht_p_finished = 0
        ht_p_wins = 0
        ht_score_sum = 0.0
        max_acts_seen = 0

        # Wildcard diagnostics for W >= 2 free-play trainable turns
        w2_free_count = 0
        w2_free_ent_sum_gpu = torch.zeros((), dtype=torch.float32, device=self.device)
        w2_free_vol_burn = 0
        open_w2_count = 0
        open_w2_wild_used = 0

        # Preallocate step-level GPU output buffers to avoid 9 intra-step CUDA stream syncs
        chosen_gpu = torch.zeros((B,), dtype=torch.int32, device=self.device)
        logp_gpu = torch.zeros((B,), dtype=torch.float32, device=self.device)

        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

        while min(len(b) for b in self.buffers) < self.cfg.steps_per_seat:
            obs = self.obs
            phases = obs["phases"]
            is_playing = phases == int(Phase.PLAYING)
            bid_envs = np.flatnonzero(phases == int(Phase.BIDDING))
            rel_seats = obs["relative_seats"]
            cur_players = obs["current_players"]
            trainable_mask = self._is_env_seat_trainable(self.env_match_mode, rel_seats, cur_players)
            is_selfplay_env = self.env_match_mode == 0

            # Track max actions in any playing env
            if np.any(is_playing):
                env_act_counts = np.diff(obs["offsets"])[is_playing]
                cur_max = int(env_act_counts.max()) if len(env_act_counts) > 0 else 0
                if cur_max > max_acts_seen:
                    max_acts_seen = cur_max

            seat_tr_records: List[Tuple[int, np.ndarray, np.ndarray]] = []

            # Queue Bidding + Critic + all 4 Trainable Actors + all 4 Frozen Actors onto GPU stream
            with amp_ctx:
                if len(bid_envs) > 0:
                    if self.human_pool is not None:
                        m3_nh_mask = (self.env_match_mode[bid_envs] == 3) & (
                            cur_players[bid_envs] != self.human_pool.hero_abs_seat[bid_envs]
                        )
                        m3_nh_bid_envs = bid_envs[m3_nh_mask]
                        std_bid_envs = bid_envs[~m3_nh_mask]
                        if len(m3_nh_bid_envs) > 0:
                            self.human_pool.select_bids_batched(obs, m3_nh_bid_envs, chosen_gpu)
                    else:
                        std_bid_envs = bid_envs

                    if len(std_bid_envs) > 0:
                        if self.bidder_net is not None:
                            bf_t = torch.from_numpy(obs["bid_feats"][std_bid_envs]).to(self.device, non_blocking=True)
                            mk_t = torch.from_numpy(obs["legal_bid_masks"][std_bid_envs]).to(self.device, non_blocking=True)
                            c_bid, _, _ = self.bidder_net.act(bf_t, mk_t, greedy=self.cfg.bid_greedy)
                            bid_envs_t = torch.from_numpy(std_bid_envs).to(self.device, dtype=torch.long, non_blocking=True)
                            chosen_gpu[bid_envs_t] = c_bid.to(torch.int32)
                        else:
                            b_np = self.heur_bidder.select_bids(obs, std_bid_envs)
                            bid_envs_t = torch.from_numpy(std_bid_envs).to(self.device, dtype=torch.long, non_blocking=True)
                            chosen_gpu[bid_envs_t] = torch.from_numpy(b_np).to(self.device, dtype=torch.int32, non_blocking=True)

                oracle_t = torch.from_numpy(obs["oracle_feats"]).to(self.device, non_blocking=True)
                hist_t = torch.from_numpy(obs["history_raw"]).to(self.device, non_blocking=True)
                hlen_t = torch.from_numpy(obs["history_lens"]).to(self.device, non_blocking=True)
                p_hat_gpu = self.critic.predict_prob(oracle_t, hist_t, hlen_t)

                for seat in range(4):
                    seat_mask = is_playing & (rel_seats == seat)

                    # Trainable envs for this seat
                    tr_envs = np.flatnonzero(seat_mask & trainable_mask)
                    if len(tr_envs) > 0:
                        hands_tr = obs["hands"][tr_envs]
                        w_cnt_tr = hands_tr[:, 13].astype(np.int32) + hands_tr[:, 14].astype(np.int32)
                        is_free_tr = obs["last_moves"][tr_envs, 0] == 0
                        w2_free_mask = (w_cnt_tr >= 2) & is_free_tr
                        need_groups = bool(np.any(w2_free_mask))

                        batch = slice_ragged_obs_to_device(obs, tr_envs, self.device, include_groups=need_groups)
                        eff_logits = self.actors[seat](
                            batch["state_feats"],
                            batch["history_raw"],
                            batch["history_lens"],
                            batch["raw_actions"],
                            batch["hands"],
                            batch["env_ids"],
                            batch["action_group_counts"],
                            prior_tau=prior_tau,
                        )
                        lp_all_acts, probs_all_acts = segmented_log_softmax(eff_logits, batch["env_ids"], len(tr_envs))
                        c_loc, c_glob = segmented_sample(
                            eff_logits, batch["env_ids"], batch["offsets"], len(tr_envs), greedy=False
                        )
                        c_lp = lp_all_acts[c_glob]

                        tr_envs_t = torch.from_numpy(tr_envs).to(self.device, dtype=torch.long, non_blocking=True)
                        chosen_gpu[tr_envs_t] = c_loc
                        logp_gpu[tr_envs_t] = c_lp

                        w2_local_idx = np.flatnonzero(w2_free_mask) if need_groups else np.empty((0,), dtype=np.int64)
                        if need_groups:
                            norm_ent_t = normalized_logical_marginal_entropy(
                                probs_all_acts,
                                batch["logic_group_ids"],
                                batch["group_env_ids"],
                                batch["num_logic_groups"],
                            )
                            w2_loc_t = torch.from_numpy(w2_local_idx).to(self.device, dtype=torch.long, non_blocking=True)
                            w2_free_ent_sum_gpu += norm_ent_t[w2_loc_t].sum()

                        seat_tr_records.append((seat, tr_envs, w2_local_idx))

                    # Frozen opponent envs for this seat: split historical pool (mode 1/2) vs mode-3 human pool
                    fr_mask = seat_mask & (~trainable_mask)
                    if self.human_pool is not None:
                        m3_fr_envs = np.flatnonzero(fr_mask & (self.env_match_mode == 3))
                        if len(m3_fr_envs) > 0:
                            self.human_pool.select_plays_batched(obs, seat, m3_fr_envs, chosen_gpu)
                        hist_fr_mask = fr_mask & (self.env_match_mode != 3)
                    else:
                        hist_fr_mask = fr_mask

                    for slot_id, (fr_net, fr_tau) in enumerate(
                        ((self.frozen_actors[seat], pool_snap_tau), (self.frozen_actors_prev[seat], self._prev_pool_snap_tau))
                    ):
                        fr_envs = np.flatnonzero(hist_fr_mask & (self.env_frozen_slot == slot_id))
                        if len(fr_envs) == 0:
                            continue
                        batch = slice_ragged_obs_to_device(obs, fr_envs, self.device, include_groups=False)
                        c_loc, _ = fr_net.act(
                            batch["state_feats"],
                            batch["history_raw"],
                            batch["history_lens"],
                            batch["raw_actions"],
                            batch["hands"],
                            batch["env_ids"],
                            batch["offsets"],
                            batch["action_group_counts"],
                            prior_tau=fr_tau,
                            greedy=False,
                        )
                        fr_envs_t = torch.from_numpy(fr_envs).to(self.device, dtype=torch.long, non_blocking=True)
                        chosen_gpu[fr_envs_t] = c_loc

            # Single CPU-GPU synchronization barrier per step for all 9 model forward passes
            chosen_all = chosen_gpu.cpu().numpy()
            logp_all = logp_gpu.cpu().numpy()
            p_hat_all = p_hat_gpu.cpu().numpy()

            offsets_all = obs["offsets"]
            raw_acts_all = obs["raw_actions"]
            hlens_all = obs["history_lens"]
            step_seat_ids = np.full(B, -1, dtype=np.int32)
            step_buf_idx = np.full(B, -1, dtype=np.int32)
            for seat, tr_envs, w2_local_idx in seat_tr_records:
                c_loc_np = chosen_all[tr_envs]
                c_lp_np = logp_all[tr_envs]
                base_idx = self.buffers[seat].add_batch(
                    obs=obs,
                    env_indices=tr_envs,
                    chosen_local=c_loc_np,
                    old_log_probs=c_lp_np,
                    value_probs=p_hat_all[tr_envs],
                    is_selfplay=is_selfplay_env[tr_envs],
                    match_modes=self.env_match_mode[tr_envs],
                )
                step_seat_ids[tr_envs] = seat
                step_buf_idx[tr_envs] = base_idx + np.arange(len(tr_envs), dtype=np.int32)
                if len(w2_local_idx) > 0:
                    w2_free_count += len(w2_local_idx)
                    for loc_j in w2_local_idx:
                        env_i = int(tr_envs[loc_j])
                        act_row = raw_acts_all[int(offsets_all[env_i]) + int(c_loc_np[loc_j])]
                        if act_row[19] > 0:
                            w2_free_vol_burn += 1
                        if hlens_all[env_i] == 0:
                            open_w2_count += 1
                            if (int(act_row[13]) + int(act_row[14])) > 0:
                                open_w2_wild_used += 1

            # Record EVERY active playing env (both trainable and frozen opponents) into global GAE chain
            play_envs_all = np.flatnonzero(is_playing)
            if len(play_envs_all) > 0:
                bid_mults = np.maximum(1.0, np.rint(obs["state_feats"][play_envs_all, 800] * 3.0))
                self.gae_tracker.record_batch(
                    env_indices=play_envs_all,
                    rel_seats=rel_seats[play_envs_all],
                    value_probs=p_hat_all[play_envs_all],
                    bid_multipliers=bid_mults,
                    trainable_seat_ids=step_seat_ids[play_envs_all],
                    trainable_buf_indices=step_buf_idx[play_envs_all],
                )

            # 3. Step C++ VecEnv
            next_obs = self.vec_env.step(chosen_all)
            rollout_dec_steps += int(is_playing.sum())
            rollout_forced_steps += int(next_obs["forced_steps"].sum())

            # 4. Finalize any completed episodes in global GAE tracker & switch modes on episode boundary
            done_envs = np.flatnonzero(next_obs["dones"] != 0)
            m3_reset: List[int] = []
            for env_i_np in done_envs:
                env_i = int(env_i_np)
                wt = int(next_obs["terminal_winner_teams"][env_i])
                bid = int(next_obs["terminal_bids"][env_i])
                self.gae_tracker.finish_episode(env_i, wt, bid_multiplier=bid)
                cur_m = int(self.env_match_mode[env_i])
                if cur_m == 0:
                    ep_finished += 1
                    if wt == int(WinnerTeam.LANDLORD):
                        ep_ll_wins += 1
                elif cur_m == 3 and self.human_pool is not None:
                    ht_finished += 1
                    hero_abs = int(self.human_pool.hero_abs_seat[env_i])
                    ep_ll = int(obs["landlords"][env_i])
                    ll_won = (wt == int(WinnerTeam.LANDLORD))
                    if hero_abs == ep_ll:
                        ht_ll_finished += 1
                        if ll_won:
                            ht_ll_wins += 1
                            ht_score_sum += 3.0 * bid
                        else:
                            ht_score_sum -= 3.0 * bid
                    else:
                        ht_p_finished += 1
                        if not ll_won:
                            ht_p_wins += 1
                            ht_score_sum += float(bid)
                        else:
                            ht_score_sum -= float(bid)
                self.env_match_mode[env_i] = self.target_match_mode[env_i]
                self.env_frozen_slot[env_i] = 0
                if self.env_match_mode[env_i] == 3:
                    m3_reset.append(env_i)

            redealed_envs = np.flatnonzero(next_obs["redealed"] != 0)
            if len(redealed_envs) > 0:
                self.env_match_mode[redealed_envs] = self.target_match_mode[redealed_envs]
                self.env_frozen_slot[redealed_envs] = 0
                for env_i_np in redealed_envs:
                    if self.env_match_mode[int(env_i_np)] == 3:
                        m3_reset.append(int(env_i_np))
            if m3_reset and self.human_pool is not None:
                self.human_pool.reset_envs(np.asarray(m3_reset, dtype=np.int64))

            self.obs = next_obs

        # Bootstrap unfinished episodes at rollout boundary using Critic on live self.obs
        with amp_ctx:
            oracle_t = torch.from_numpy(self.obs["oracle_feats"]).to(self.device, non_blocking=True)
            hist_t = torch.from_numpy(self.obs["history_raw"]).to(self.device, non_blocking=True)
            hlen_t = torch.from_numpy(self.obs["history_lens"]).to(self.device, non_blocking=True)
            boot_p_next = self.critic.predict_prob(oracle_t, hist_t, hlen_t).cpu().numpy()

        next_rel_seats = self.obs["relative_seats"]
        self.gae_tracker.finalize_buffers(
            self.buffers, boot_p_next, next_rel_seats, gae_lambda=self.cfg.gae_lambda
        )

        rollout_sec = time.perf_counter() - t0
        self.total_decision_steps += rollout_dec_steps
        self.total_raw_steps += rollout_dec_steps + rollout_forced_steps

        metrics: Dict[str, float] = {
            "perf/rollout_sec": rollout_sec,
            "perf/decision_sps": rollout_dec_steps / max(rollout_sec, 1e-6),
            "perf/total_sps": (rollout_dec_steps + rollout_forced_steps) / max(rollout_sec, 1e-6),
            "perf/forced_skip_ratio": rollout_forced_steps / max(1, rollout_dec_steps + rollout_forced_steps),
            "train/prior_tau": prior_tau,
            "train/pool_size": float(len(self.pool)),
            "train/pool_snap_step": float(pool_snap_step) if pool_snap_step is not None else -1.0,
            "diag/max_actions_seen": float(max_acts_seen),
        }
        if ep_finished > 0:
            metrics["train/selfplay_landlord_win_rate"] = ep_ll_wins / ep_finished
            metrics["train/selfplay_episodes_finished"] = float(ep_finished)
        if ht_finished > 0:
            metrics["train/human_table_hero_score"] = ht_score_sum / ht_finished
            metrics["train/human_table_episodes"] = float(ht_finished)
            if ht_ll_finished > 0:
                metrics["train/human_table_ll_wr"] = ht_ll_wins / ht_ll_finished
            if ht_p_finished > 0:
                metrics["train/human_table_p_wr"] = ht_p_wins / ht_p_finished
        if w2_free_count > 0:
            metrics["diag/w_ge2_free_norm_logic_entropy"] = float(w2_free_ent_sum_gpu.item()) / w2_free_count
            metrics["diag/w_ge2_free_voluntary_burn_rate"] = w2_free_vol_burn / w2_free_count
        if pool_snap_step is not None:
            metrics["train/pool_snap_tau"] = pool_snap_tau
        if open_w2_count > 0:
            metrics["diag/opening_w_ge2_wild_used_rate"] = open_w2_wild_used / open_w2_count

        return prior_tau, metrics

    def update(self, prior_tau: float) -> Dict[str, float]:
        """Run PPO updates on all 4 SeatActors (Action-Budgeted) and BCE update on OracleCritic."""
        t0 = time.perf_counter()
        metrics: Dict[str, float] = {}
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

        cur_actor_lr, cur_critic_lr, cur_ent_coef = self.current_lrs_and_ent_coef()
        for opt in self.actor_opts:
            for pg in opt.param_groups:
                pg["lr"] = cur_actor_lr
        for pg in self.critic_opt.param_groups:
            pg["lr"] = cur_critic_lr
        metrics["train/actor_lr"] = cur_actor_lr
        metrics["train/critic_lr"] = cur_critic_lr
        metrics["train/ent_coef"] = cur_ent_coef

        # 1. Update each of the 4 SeatActors independently
        for seat in range(4):
            buf = self.buffers[seat]
            if len(buf) == 0:
                continue

            actor = self.actors[seat]
            opt = self.actor_opts[seat]
            actor.train()

            # Separate advantage normalization across 3 buckets:
            #   0: pure self-play (weight 1.0)
            #   1/2: historical pool (weight 1.0)
            #   3: mode-3 human mixed table (weight cfg.human_table_adv_weight)
            w_adv = buf.advantages * buf.bid_weights
            mm = buf.match_modes
            norm_adv = np.zeros_like(w_adv, dtype=np.float32)
            for b_mask, b_scale in (
                (mm == 0, 1.0),
                ((mm == 1) | (mm == 2), 1.0),
                (mm == 3, float(self.cfg.human_table_adv_weight)),
            ):
                cnt = int(b_mask.sum())
                if cnt >= 2:
                    sub = w_adv[b_mask]
                    norm_adv[b_mask] = ((sub - float(sub.mean())) / (float(sub.std()) + 1e-8)) * b_scale
                elif cnt == 1:
                    norm_adv[b_mask] = 0.0
            buf.advantages = norm_adv

            pi_loss_sum = 0.0
            ent_sum = 0.0
            kl_sum = 0.0
            clip_sum = 0.0
            gnorm_sum = 0.0
            aux_nll_sum = 0.0
            aux_gain_sum = 0.0
            aux_bf1_sum = 0.0
            n_batches = 0

            eff_aux_coef = (
                self.cfg.aux_coef * min(1.0, (self.update_count + 1) / float(max(1, self.cfg.aux_ramp_updates)))
                if self.cfg.use_aux_belief
                else 0.0
            )

            for _epoch in range(self.cfg.actor_epochs):
                for mb in buf.iter_action_budgeted_minibatches(
                    max_steps=self.cfg.max_steps_per_minibatch,
                    max_actions=self.cfg.max_actions_per_minibatch,
                    rng=self.rng,
                    device=self.device,
                ):
                    opt.zero_grad(set_to_none=True)
                    with amp_ctx:
                        if self.cfg.use_aux_belief:
                            new_lp, norm_ent, aux_loss, aux_m = actor.evaluate_actions_with_aux(
                                state_feats=mb.state_feats,
                                oracle_feats=mb.oracle_feats,
                                history_raw=mb.history_raw,
                                history_lens=mb.history_lens,
                                raw_actions=mb.raw_actions,
                                hands=mb.hands,
                                env_ids=mb.env_ids,
                                offsets=mb.offsets,
                                chosen_local=mb.chosen_actions,
                                logic_group_ids=mb.logic_group_ids,
                                action_group_counts=mb.action_group_counts,
                                group_env_ids=mb.group_env_ids,
                                num_logic_groups=mb.num_logic_groups,
                                prior_tau=prior_tau,
                            )
                        else:
                            new_lp, norm_ent = actor.evaluate_actions(
                                state_feats=mb.state_feats,
                                history_raw=mb.history_raw,
                                history_lens=mb.history_lens,
                                raw_actions=mb.raw_actions,
                                hands=mb.hands,
                                env_ids=mb.env_ids,
                                offsets=mb.offsets,
                                chosen_local=mb.chosen_actions,
                                logic_group_ids=mb.logic_group_ids,
                                action_group_counts=mb.action_group_counts,
                                group_env_ids=mb.group_env_ids,
                                num_logic_groups=mb.num_logic_groups,
                                prior_tau=prior_tau,
                            )
                            aux_loss = None
                            aux_m = None

                    log_ratio = (new_lp - mb.old_log_probs).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    adv = mb.advantages

                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
                    policy_loss = -torch.min(surr1, surr2).mean()
                    entropy_loss = norm_ent.mean()
                    loss = policy_loss - cur_ent_coef * entropy_loss
                    if aux_loss is not None and eff_aux_coef > 0.0:
                        loss = loss + eff_aux_coef * aux_loss

                    loss.backward()
                    gnorm = float(nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.max_grad_norm))
                    opt.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_eps).to(torch.float32).mean()

                    pi_loss_sum += float(policy_loss.item())
                    ent_sum += float(entropy_loss.item())
                    kl_sum += float(approx_kl.item())
                    clip_sum += float(clip_frac.item())
                    gnorm_sum += gnorm
                    if aux_m is not None:
                        aux_nll_sum += aux_m["aux_own_nll"]
                        aux_gain_sum += aux_m["aux_nll_gain"]
                        aux_bf1_sum += aux_m["aux_bomb_f1"]
                    n_batches += 1

            if n_batches > 0:
                tag = SEAT_NAMES[seat]
                metrics[f"{tag}/policy_loss"] = pi_loss_sum / n_batches
                metrics[f"{tag}/norm_logic_entropy"] = ent_sum / n_batches
                metrics[f"{tag}/approx_kl"] = kl_sum / n_batches
                metrics[f"{tag}/clip_frac"] = clip_sum / n_batches
                metrics[f"{tag}/grad_norm"] = gnorm_sum / n_batches
                metrics[f"{tag}/minibatches"] = float(n_batches / self.cfg.actor_epochs)
                if self.cfg.use_aux_belief:
                    metrics[f"{tag}/aux_own_nll"] = aux_nll_sum / n_batches
                    metrics[f"{tag}/aux_nll_gain"] = aux_gain_sum / n_batches
                    metrics[f"{tag}/aux_bomb_f1"] = aux_bf1_sum / n_batches
        if self.cfg.use_aux_belief:
            metrics["aux/coef"] = eff_aux_coef
            metrics["aux/nll_gain"] = sum(metrics.get(f"{s}/aux_nll_gain", 0.0) for s in SEAT_NAMES) / 4.0
            metrics["aux/bomb_f1"] = sum(metrics.get(f"{s}/aux_bomb_f1", 0.0) for s in SEAT_NAMES) / 4.0

        # 2. Update shared BCE OracleCritic on pure self-play samples across all 4 seats
        oracle_list, hist_list, hlen_list, ptgt_list, pold_list = [], [], [], [], []
        for seat in range(4):
            buf = self.buffers[seat]
            if len(buf) == 0:
                continue
            sp_mask = buf.is_selfplay
            if not np.any(sp_mask):
                sp_mask = np.ones(len(buf), dtype=bool)
            oracle_list.append(buf.oracle_feats[sp_mask])
            hist_list.append(buf.history_raw[sp_mask])
            hlen_list.append(buf.history_lens[sp_mask])
            ptgt_list.append(buf.p_targets[sp_mask])
            pold_list.append(buf.value_probs[sp_mask])

        if oracle_list:
            all_oracle = np.concatenate(oracle_list, axis=0)
            all_hist = np.concatenate(hist_list, axis=0)
            all_hlen = np.concatenate(hlen_list, axis=0)
            all_ptgt = np.concatenate(ptgt_list, axis=0)
            all_pold = np.concatenate(pold_list, axis=0)

            # Explained variance before critic update
            var_y = float(np.var(all_ptgt))
            ev = 1.0 - float(np.var(all_ptgt - all_pold)) / (var_y + 1e-8)
            brier = float(np.mean((all_ptgt - all_pold) ** 2))

            self.critic.train()
            n_c = len(all_ptgt)
            bce_sum = 0.0
            c_gnorm_sum = 0.0
            c_batches = 0

            for _epoch in range(self.cfg.critic_epochs):
                perm = self.rng.permutation(n_c)
                for start in range(0, n_c, self.cfg.critic_batch_size):
                    idx = perm[start : start + self.cfg.critic_batch_size]
                    self.critic_opt.zero_grad(set_to_none=True)
                    o_t = torch.from_numpy(all_oracle[idx]).to(self.device, non_blocking=True)
                    h_t = torch.from_numpy(all_hist[idx]).to(self.device, non_blocking=True)
                    hl_t = torch.from_numpy(all_hlen[idx]).to(self.device, non_blocking=True)
                    y_t = torch.from_numpy(all_ptgt[idx]).to(self.device, non_blocking=True)

                    with amp_ctx:
                        logits_p = self.critic(o_t, h_t, hl_t)
                    loss_c = F.binary_cross_entropy_with_logits(logits_p.float(), y_t)
                    loss_c.backward()
                    cg = float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm))
                    self.critic_opt.step()

                    bce_sum += float(loss_c.item())
                    c_gnorm_sum += cg
                    c_batches += 1

            metrics["critic/bce_loss"] = bce_sum / max(1, c_batches)
            metrics["critic/explained_variance"] = ev
            metrics["critic/brier_score"] = brier
            metrics["critic/grad_norm"] = c_gnorm_sum / max(1, c_batches)

        self.update_count += 1
        self.active_prior_tau = prior_tau
        if self.update_count % self.cfg.pool_add_interval_updates == 0:
            self.pool.add_snapshot(
                step=self.total_decision_steps,
                actors=self.actors,
                prior_tau=prior_tau,
                critic_state_dict=self.critic.state_dict(),
                save_to_disk=True,
            )

        metrics["perf/update_sec"] = time.perf_counter() - t0
        return metrics

    def make_eval_bot(
        self,
        greedy: bool = True,
        prior_tau: Optional[float] = None,
        name: str = "RLPolicy",
    ) -> NeuralPolicyBot:
        eff_tau = self.active_prior_tau if prior_tau is None else float(prior_tau)
        return NeuralPolicyBot(
            actors=self.actors,
            device=self.device,
            greedy=greedy,
            prior_tau=eff_tau,
            use_bf16=self.use_bf16,
            name=name,
        )

    @staticmethod
    def _raw_mod(m: nn.Module) -> nn.Module:
        return getattr(m, "_orig_mod", m)

    def save_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        raw_actors = [self._raw_mod(a) for a in self.actors]
        raw_critic = self._raw_mod(self.critic)
        payload = {
            "update_count": self.update_count,
            "total_decision_steps": self.total_decision_steps,
            "total_raw_steps": self.total_raw_steps,
            "active_prior_tau": self.active_prior_tau,
            "history_window": self.cfg.history_window,
            "model_config": {
                "actor": getattr(raw_actors[0], "model_config", None),
                "critic": getattr(raw_critic, "model_config", None),
            },
            "actors": [a.state_dict() for a in raw_actors],
            "critic": raw_critic.state_dict(),
            "actor_opts": [o.state_dict() for o in self.actor_opts],
            "critic_opt": self.critic_opt.state_dict(),
        }
        if self.bidder_net is not None:
            payload["bidder"] = self._raw_mod(self.bidder_net).state_dict()
        torch.save(payload, p)

    def warmstart_from_checkpoint(
        self,
        path: str | Path,
        preseed_pool_paths: Optional[List[str | Path]] = None,
    ) -> Dict[str, int]:
        """Load pre-trained actor/critic weights with strict=False (allowing new aux heads) and reset schedule."""
        payload = torch.load(path, map_location=self.device, weights_only=True)
        missing_total = 0
        for a, sd in zip(self.actors, payload["actors"]):
            res = self._raw_mod(a).load_state_dict(sd, strict=False)
            missing_total += len(res.missing_keys)
        if "critic" in payload:
            self._raw_mod(self.critic).load_state_dict(payload["critic"], strict=True)
        if self.bidder_net is None and "bidder" in payload:
            self.bidder_net = BiddingNet().to(self.device).eval()
            self.bidder_net.load_state_dict(payload["bidder"])
            for p_b in self.bidder_net.parameters():
                p_b.requires_grad_(False)
        if self.human_pool is not None:
            self.human_pool.sync_v3_snapshot(self.actors, self.bidder_net)

        self.update_count = 0
        self.total_decision_steps = 0
        self.total_raw_steps = 0
        # Inherit mature checkpoint's calibrated active_prior_tau so warm-start never shocks logits with tau=1.0
        if "active_prior_tau" in payload:
            ckpt_tau = float(payload["active_prior_tau"])
            if ckpt_tau < self.cfg.prior_tau_start:
                self.cfg.prior_tau_start = ckpt_tau
            if ckpt_tau < self.cfg.prior_tau_end:
                self.cfg.prior_tau_end = ckpt_tau
        self.active_prior_tau = self.current_prior_tau()

        seeded = 0
        for pp in (preseed_pool_paths or []):
            if self.pool.add_from_checkpoint_path(pp):
                seeded += 1
        return {"missing_keys": missing_total, "pool_seeded": seeded}

    def warmup_aux_heads(
        self,
        num_rollouts: int = 2,
        epochs: int = 4,
        batch_size: int = 512,
        lr: float = 1e-3,
    ) -> Dict[str, float]:
        """Stage 0: Warm up only the lightweight aux_* linear heads with frozen backbones (zero policy shock)."""
        assert self.cfg.use_aux_belief, "warmup_aux_heads requires use_aux_belief=True"
        t0 = time.perf_counter()
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

        # Collect fresh self-play transitions across all 4 seats
        seat_s = [[] for _ in range(4)]
        seat_o = [[] for _ in range(4)]
        seat_h = [[] for _ in range(4)]
        seat_hl = [[] for _ in range(4)]
        for _ in range(max(1, num_rollouts)):
            self.collect_rollout()
            for s in range(4):
                buf = self.buffers[s]
                if len(buf) > 0:
                    seat_s[s].append(buf.state_feats.copy())
                    seat_o[s].append(buf.oracle_feats.copy())
                    seat_h[s].append(buf.history_raw.copy())
                    seat_hl[s].append(buf.history_lens.copy())
        # Don't count Stage 0 warmup steps against main PPO annealing
        self.total_decision_steps = 0
        self.total_raw_steps = 0

        gains = []
        bf1s = []
        for s in range(4):
            if not seat_s[s]:
                continue
            sf_all = np.concatenate(seat_s[s], axis=0)
            of_all = np.concatenate(seat_o[s], axis=0)
            hr_all = np.concatenate(seat_h[s], axis=0)
            hl_all = np.concatenate(seat_hl[s], axis=0)

            actor = self._raw_mod(self.actors[s])
            actor.eval()
            aux_params = [
                p for name, p in actor.named_parameters()
                if name.startswith("aux_")
            ]
            aux_opt = torch.optim.AdamW(aux_params, lr=lr, weight_decay=1e-4)

            # Precompute frozen backbone features once (super fast!)
            n_tot = len(sf_all)
            bb_chunks = []
            with torch.no_grad(), amp_ctx:
                for st_i in range(0, n_tot, batch_size):
                    sl = slice(st_i, min(n_tot, st_i + batch_size))
                    bb = actor.encode_backbone(
                        torch.from_numpy(sf_all[sl]).to(self.device, non_blocking=True),
                        torch.from_numpy(hr_all[sl]).to(self.device, non_blocking=True),
                        torch.from_numpy(hl_all[sl]).to(self.device, non_blocking=True),
                    )
                    bb_chunks.append(bb.float().cpu())
            bb_all = torch.cat(bb_chunks, dim=0)

            last_m = {"aux_nll_gain": 0.0, "aux_bomb_f1": 0.0}
            for _ep in range(epochs):
                perm = self.rng.permutation(n_tot)
                for st_i in range(0, n_tot, batch_size):
                    idx = perm[st_i : st_i + batch_size]
                    bb_t = bb_all[idx].to(self.device, non_blocking=True)
                    of_t = torch.from_numpy(of_all[idx]).to(self.device, non_blocking=True)
                    aux_opt.zero_grad(set_to_none=True)
                    aux_loss, last_m = actor.compute_aux_belief_loss(bb_t, of_t)
                    aux_loss.backward()
                    nn.utils.clip_grad_norm_(aux_params, 1.0)
                    aux_opt.step()
            gains.append(last_m["aux_nll_gain"])
            bf1s.append(last_m["aux_bomb_f1"])

        return {
            "aux_warmup/sec": time.perf_counter() - t0,
            "aux_warmup/nll_gain": float(np.mean(gains)) if gains else 0.0,
            "aux_warmup/bomb_f1": float(np.mean(bf1s)) if bf1s else 0.0,
        }

    def load_checkpoint(
        self,
        path: str | Path,
        load_optimizers: bool = True,
        reload_pool: bool = True,
    ) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=True)
        for a, sd in zip(self.actors, payload["actors"]):
            self._raw_mod(a).load_state_dict(sd, strict=False)
        self._raw_mod(self.critic).load_state_dict(payload["critic"])
        if load_optimizers and "actor_opts" in payload:
            for o, sd in zip(self.actor_opts, payload["actor_opts"]):
                o.load_state_dict(sd)
            self.critic_opt.load_state_dict(payload["critic_opt"])
        self.update_count = int(payload.get("update_count", 0))
        self.total_decision_steps = int(payload.get("total_decision_steps", 0))
        self.total_raw_steps = int(payload.get("total_raw_steps", 0))
        self.active_prior_tau = float(payload.get("active_prior_tau", self.current_prior_tau()))
        if reload_pool:
            self.pool.reload_from_dir(max_step=self.total_decision_steps)
