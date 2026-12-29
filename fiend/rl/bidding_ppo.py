from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiend import (
    BID_FEAT_DIM,
    HISTORY_ENTRY_BYTES,
    MAX_COUNTS,
    BiddingMode,
    GameState,
    Phase,
    VecEnv,
    WinnerTeam,
    encode_bidding_feature,
    encode_oracle_feature,
)
from fiend.bots.policy_bot import NeuralPolicyBot, slice_ragged_obs_to_device
from fiend.eval.bidding_eval import NeuralBidder
from fiend.models.actor import SeatActor
from fiend.models.bidder import BiddingNet
from fiend.models.critic import OracleCritic
from fiend.rl.buffer import GlobalEpisodeGAETracker, SeatRolloutBuffer
from fiend.rl.ppo import SEAT_NAMES
from fiend.rl.ragged import segmented_log_softmax, segmented_sample


def prewarm_bidding_net(
    bidder: BiddingNet,
    oracle_critic: OracleCritic,
    num_samples: int = 16000,
    mc_completions: int = 6,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 1e-3,
    risk_quad: float = 0.14,
    history_window: int = 24,
    seed: int = 2026,
    device: str | torch.device = "cuda",
    use_bf16: bool = True,
    force_first_bidder_on_passout: bool = True,
) -> Dict[str, float]:
    """Pre-warm BiddingNet using Phase-1 BCE OracleCritic Monte-Carlo expected return differences."""
    t0 = time.perf_counter()
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    amp_enabled = use_bf16 and (dev.type == "cuda")
    rng = np.random.default_rng(seed)

    oracle_critic.eval()
    bidder.to(dev)
    oracle_critic.to(dev)

    max_counts_arr = np.asarray(MAX_COUNTS, dtype=np.int32)
    bid_feats_all = np.zeros((num_samples, BID_FEAT_DIM), dtype=np.float32)
    masks_all = np.zeros((num_samples, 4), dtype=np.uint8)
    target_bids = np.zeros((num_samples,), dtype=np.int64)
    target_vals = np.zeros((num_samples,), dtype=np.float32)

    st = GameState()
    tmp_st = GameState()
    zero_hist = torch.zeros((1, history_window, HISTORY_ENTRY_BYTES), dtype=torch.uint8, device=dev)
    zero_hlen = torch.zeros((1,), dtype=torch.int32, device=dev)

    collected = 0
    game_seed = seed * 1000 + 1
    chunk_size = 128

    while collected < num_samples:
        cur_chunk = min(chunk_size, num_samples - collected)
        oracle_ll_batch = []
        oracle_p_batch = []
        chunk_meta = []

        for _ in range(cur_chunk):
            while True:
                st.reset(game_seed, BiddingMode.STANDARD)
                game_seed += 1
                adv = int(rng.integers(4))
                ok = True
                for _step in range(adv):
                    if st.phase != Phase.BIDDING:
                        ok = False
                        break
                    lb = st.legal_bids()
                    st.step_bid(int(lb[rng.integers(len(lb))]))
                if not ok or st.phase != Phase.BIDDING:
                    continue
                lb = st.legal_bids()
                if len(lb) >= 2:
                    break

            p = int(st.current_player)
            my_hand = np.asarray(st.hands[p], dtype=np.int32)
            bf = encode_bidding_feature(st)
            mask = np.zeros(4, dtype=np.uint8)
            for b in lb:
                mask[int(b)] = 1

            unseen_counts = max_counts_arr - my_hand
            unseen_deck = np.repeat(np.arange(15, dtype=np.uint8), unseen_counts)

            for _k in range(mc_completions):
                rng.shuffle(unseen_deck)
                bottom = np.bincount(unseen_deck[:8], minlength=15).astype(np.uint8)
                h1 = np.bincount(unseen_deck[8:33], minlength=15).astype(np.uint8)
                h2 = np.bincount(unseen_deck[33:58], minlength=15).astype(np.uint8)
                h3 = np.bincount(unseen_deck[58:83], minlength=15).astype(np.uint8)

                ll_hand = (my_hand + bottom).astype(np.uint8)
                tmp_st.setup_custom_playing(
                    [ll_hand.tolist(), h1.tolist(), h2.tolist(), h3.tolist()],
                    bottom.tolist(),
                    landlord=0,
                    current_player=0,
                )
                oracle_ll_batch.append(encode_oracle_feature(tmp_st))

                other_ll = (h1 + bottom).astype(np.uint8)
                tmp_st.setup_custom_playing(
                    [my_hand.tolist(), other_ll.tolist(), h2.tolist(), h3.tolist()],
                    bottom.tolist(),
                    landlord=1,
                    current_player=1,
                )
                oracle_p_batch.append(encode_oracle_feature(tmp_st))

            chunk_meta.append((bf, mask, int(st.highest_bid), int(st.bidding_turns) == 3))

        with torch.no_grad():
            o_ll = torch.from_numpy(np.asarray(oracle_ll_batch, dtype=np.float32)).to(dev)
            o_p = torch.from_numpy(np.asarray(oracle_p_batch, dtype=np.float32)).to(dev)
            n_eval = o_ll.shape[0]
            h_rep = zero_hist.expand(n_eval, -1, -1)
            hl_rep = zero_hlen.expand(n_eval)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                p_ll_wins = oracle_critic.predict_prob(o_ll, h_rep, hl_rep).cpu().numpy()
                p_other_ll_wins = oracle_critic.predict_prob(o_p, h_rep, hl_rep).cpu().numpy()

        p_ll_means = p_ll_wins.reshape(cur_chunk, mc_completions).mean(axis=1)
        p_peasant_means = (1.0 - p_other_ll_wins).reshape(cur_chunk, mc_completions).mean(axis=1)

        for j in range(cur_chunk):
            bf, mask, hbid, is_last_bidder = chunk_meta[j]
            p_ll = float(p_ll_means[j])
            p_peas = float(p_peasant_means[j])
            if is_last_bidder and hbid == 0 and (not force_first_bidder_on_passout):
                # Legacy redeal mode: 4th bidder passing triggers pass-out (流局) -> exact 0.0 return
                ev_pass = 0.0
            else:
                # Web-game rule (force_first_bidder_on_passout=True) or hbid > 0:
                # passing makes us a peasant in a max(1, hbid)-pt game (for last bidder when hbid==0,
                # first_bidder is forced as 1-pt landlord).
                m_pass = max(1, hbid)
                ev_pass = (2.0 * p_peas - 1.0) * m_pass

            best_bid = 0 if mask[0] else int(np.flatnonzero(mask)[0])
            best_ev = ev_pass if best_bid == 0 else -1e9
            for b in (1, 2, 3):
                if mask[b] == 0:
                    continue
                ev_b = (2.0 * p_ll - 1.0) * (3.0 * b) - risk_quad * float(b * b)
                if ev_b > best_ev:
                    best_ev = ev_b
                    best_bid = b

            idx = collected + j
            bid_feats_all[idx] = bf
            masks_all[idx] = mask
            target_bids[idx] = best_bid
            target_vals[idx] = best_ev

        collected += cur_chunk

    bidder.train()
    opt = torch.optim.AdamW(bidder.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss_last = 0.0
    val_loss_last = 0.0

    for _ep in range(epochs):
        perm = rng.permutation(num_samples)
        ce_sum = 0.0
        vl_sum = 0.0
        nb = 0
        for start in range(0, num_samples, batch_size):
            sl = perm[start : start + batch_size]
            bf_t = torch.from_numpy(bid_feats_all[sl]).to(dev)
            mk_t = torch.from_numpy(masks_all[sl]).to(dev)
            yb_t = torch.from_numpy(target_bids[sl]).to(dev)
            yv_t = torch.from_numpy(target_vals[sl]).to(dev)

            opt.zero_grad(set_to_none=True)
            logits, vals = bidder(bf_t, mk_t)
            loss_ce = F.cross_entropy(logits, yb_t)
            loss_v = F.smooth_l1_loss(vals, yv_t)
            loss = loss_ce + 0.25 * loss_v
            loss.backward()
            nn.utils.clip_grad_norm_(bidder.parameters(), 1.0)
            opt.step()

            ce_sum += float(loss_ce.item())
            vl_sum += float(loss_v.item())
            nb += 1
        ce_loss_last = ce_sum / max(1, nb)
        val_loss_last = vl_sum / max(1, nb)

    bid_hist = np.bincount(target_bids, minlength=4) / float(num_samples)
    return {
        "prewarm/ce_loss": ce_loss_last,
        "prewarm/val_loss": val_loss_last,
        "prewarm/sec": time.perf_counter() - t0,
        "prewarm/target_rate_0": float(bid_hist[0]),
        "prewarm/target_rate_1": float(bid_hist[1]),
        "prewarm/target_rate_2": float(bid_hist[2]),
        "prewarm/target_rate_3": float(bid_hist[3]),
    }


@dataclass
class _OpenBidRecord:
    player: int
    bid_feat: np.ndarray
    legal_mask: np.ndarray
    chosen_bid: int
    old_log_prob: float
    old_value: float


class BidRolloutBuffer:
    """Persistent, survivor-bias-free bidding buffer with Rao-Blackwellized Oracle Turn-1 targets.

    Open bids persist cleanly across rollout boundaries (eliminating bias toward short games)
    and accumulate into a resolved queue until `min_bid_samples` is reached.
    """

    def __init__(self, num_envs: int, oracle_blend: float = 0.5) -> None:
        self.num_envs = num_envs
        self.oracle_blend = float(np.clip(oracle_blend, 0.0, 1.0))
        self._open_bids: List[List[_OpenBidRecord]] = [[] for _ in range(self.num_envs)]
        # Optional OracleCritic Turn-1 expected return vector [4] recorded when game enters PLAYING
        self._oracle_turn1_returns: List[Optional[np.ndarray]] = [None for _ in range(self.num_envs)]

        self._res_bf: List[np.ndarray] = []
        self._res_mk: List[np.ndarray] = []
        self._res_cb: List[int] = []
        self._res_lp: List[float] = []
        self._res_val: List[float] = []
        self._res_ret: List[float] = []

    def num_resolved(self) -> int:
        return len(self._res_cb)

    def clear_resolved(self) -> None:
        self._res_bf.clear()
        self._res_mk.clear()
        self._res_cb.clear()
        self._res_lp.clear()
        self._res_val.clear()
        self._res_ret.clear()

    def add_batch(
        self,
        obs: Dict[str, np.ndarray],
        env_indices: np.ndarray,
        chosen_bids: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
    ) -> None:
        for j, env_i_np in enumerate(env_indices):
            env_i = int(env_i_np)
            self._open_bids[env_i].append(
                _OpenBidRecord(
                    player=int(obs["current_players"][env_i]),
                    bid_feat=obs["bid_feats"][env_i].copy(),
                    legal_mask=obs["legal_bid_masks"][env_i].copy(),
                    chosen_bid=int(chosen_bids[j]),
                    old_log_prob=float(log_probs[j]),
                    old_value=float(values[j]),
                )
            )

    def record_oracle_turn1(self, env_i: int, p_ll_turn1: float, landlord: int, bid_val: int) -> None:
        """Record zero-sum OracleCritic expected return right when PLAYING begins (history_len == 0)."""
        if not self._open_bids[env_i] or self._oracle_turn1_returns[env_i] is not None:
            return
        edge = 2.0 * float(p_ll_turn1) - 1.0  # in [-1, +1]
        m = float(max(1, bid_val))
        est = np.full((4,), -edge * m, dtype=np.float32)
        if 0 <= landlord < 4:
            est[landlord] = edge * 3.0 * m
        self._oracle_turn1_returns[env_i] = est

    def resolve_passout(self, env_i: int) -> None:
        """Pass-out redeal (流局): assign exact 0.0 return to aborted deal's bids and clear."""
        for rec in self._open_bids[env_i]:
            self._res_bf.append(rec.bid_feat)
            self._res_mk.append(rec.legal_mask)
            self._res_cb.append(rec.chosen_bid)
            self._res_lp.append(rec.old_log_prob)
            self._res_val.append(rec.old_value)
            self._res_ret.append(0.0)
        self._open_bids[env_i].clear()
        self._oracle_turn1_returns[env_i] = None

    def finish_episode(self, env_i: int, rewards_4: np.ndarray) -> None:
        """Resolve open bids using Rao-Blackwell blended return: (1-w)*R_term + w*R_oracle_turn1."""
        open_list = self._open_bids[env_i]
        if not open_list:
            self._oracle_turn1_returns[env_i] = None
            return
        oracle_est = self._oracle_turn1_returns[env_i]
        w = self.oracle_blend if oracle_est is not None else 0.0
        for rec in open_list:
            r_term = float(rewards_4[rec.player])
            r_blend = (1.0 - w) * r_term + w * float(oracle_est[rec.player]) if oracle_est is not None else r_term
            self._res_bf.append(rec.bid_feat)
            self._res_mk.append(rec.legal_mask)
            self._res_cb.append(rec.chosen_bid)
            self._res_lp.append(rec.old_log_prob)
            self._res_val.append(rec.old_value)
            self._res_ret.append(r_blend)
        open_list.clear()
        self._oracle_turn1_returns[env_i] = None

    def pop_resolved_tensors(self, device: torch.device) -> Optional[Dict[str, torch.Tensor]]:
        if not self._res_cb:
            return None
        bf = np.asarray(self._res_bf, dtype=np.float32)
        mk = np.asarray(self._res_mk, dtype=np.uint8)
        cb = np.asarray(self._res_cb, dtype=np.int64)
        lp = np.asarray(self._res_lp, dtype=np.float32)
        vl = np.asarray(self._res_val, dtype=np.float32)
        rt = np.asarray(self._res_ret, dtype=np.float32)
        adv = rt - vl
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.clear_resolved()

        return {
            "bid_feats": torch.from_numpy(bf).to(device),
            "legal_masks": torch.from_numpy(mk).to(device),
            "chosen_bids": torch.from_numpy(cb).to(device),
            "old_log_probs": torch.from_numpy(lp).to(device),
            "returns": torch.from_numpy(rt).to(device),
            "advantages": torch.from_numpy(adv).to(device),
        }


@dataclass
class JointBidPlayConfig:
    num_envs: int = 512
    num_threads: int = 14
    history_window: int = 24
    max_voluntary_wild: int = 4
    seed: int = 42

    steps_per_seat: int = 4096
    actor_epochs: int = 2
    critic_epochs: int = 2
    bid_epochs: int = 2
    min_bid_samples: int = 2048
    oracle_bid_blend: float = 0.5
    max_steps_per_minibatch: int = 512
    max_actions_per_minibatch: int = 65536
    critic_batch_size: int = 512
    bid_batch_size: int = 256

    bid_lr: float = 1e-4
    bid_lr_end: float = 2e-5
    actor_lr: float = 3e-5
    actor_lr_end: float = 1e-5
    critic_lr: float = 1e-4
    critic_lr_end: float = 3e-5
    clip_eps: float = 0.2
    ent_coef_play: float = 0.003
    ent_coef_bid: float = 0.03
    ent_coef_bid_end: float = 0.005
    gae_lambda: float = 0.97
    max_grad_norm: float = 1.0

    # Two-stage schedule: freeze Play Actors & Critic for first `freeze_play_updates` updates
    # so BiddingNet converges cleanly against elite Phase-1 Play before gentle joint fine-tuning.
    freeze_play_updates: int = 60
    total_updates: int = 200

    std_bid_prob_start: float = 1.0
    std_bid_prob_end: float = 1.0
    std_bid_prob_anneal_updates: int = 0

    hist_dim: int = 128
    backbone_dim: int = 512
    embed_dim: int = 256
    num_res_blocks: int = 3
    history_arch: str = "gru"
    history_layers: int = 1
    history_heads: int = 4
    use_aux_belief: bool = False
    aux_coef: float = 0.25

    device: str = "cuda"
    use_bf16: bool = True


class JointBidPlayTrainer:
    """Milestone 4 two-stage BiddingNet + 4x SeatActor + BCE OracleCritic trainer."""

    def __init__(self, cfg: JointBidPlayConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_bf16 = cfg.use_bf16 and (self.device.type == "cuda")
        self.rng = np.random.default_rng(cfg.seed)

        self.bidder = BiddingNet().to(self.device)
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
        self.actors: List[SeatActor] = [SeatActor(**actor_kw).to(self.device) for _ in range(4)]
        self.critic = OracleCritic(
            hist_dim=cfg.hist_dim,
            backbone_dim=cfg.backbone_dim,
            num_res_blocks=cfg.num_res_blocks,
            history_arch=cfg.history_arch,
            history_layers=cfg.history_layers,
            history_heads=cfg.history_heads,
            max_history_window=max(64, cfg.history_window),
        ).to(self.device)

        self.bid_opt = torch.optim.AdamW(self.bidder.parameters(), lr=cfg.bid_lr, eps=1e-5, weight_decay=1e-4)
        self.actor_opts = [
            torch.optim.AdamW(a.parameters(), lr=cfg.actor_lr, eps=1e-5, weight_decay=1e-4)
            for a in self.actors
        ]
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5, weight_decay=1e-4)

        self.vec_env = VecEnv(
            num_envs=cfg.num_envs,
            num_threads=cfg.num_threads,
            seed=cfg.seed,
            mode=BiddingMode.STANDARD,
            history_window=cfg.history_window,
            max_voluntary_wild=cfg.max_voluntary_wild,
            auto_advance_forced=True,
            auto_reset=True,
            include_oracle=True,
        )
        self.vec_env.set_standard_bid_prob(cfg.std_bid_prob_start)

        self.bid_buffer = BidRolloutBuffer(num_envs=cfg.num_envs, oracle_blend=cfg.oracle_bid_blend)
        self.play_buffers = [
            SeatRolloutBuffer(seat_id=k, num_envs=cfg.num_envs, history_window=cfg.history_window)
            for k in range(4)
        ]
        self.play_gae_tracker = GlobalEpisodeGAETracker(num_envs=cfg.num_envs)

        self.update_count = 0
        self.bid_update_count = 0
        self.total_play_steps = 0
        self.total_bid_steps = 0
        self.obs = self.vec_env.reset()

    def load_phase1_play_checkpoint(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=True)
        for a, sd in zip(self.actors, payload["actors"]):
            res = a.load_state_dict(sd, strict=False)
            if res.missing_keys:
                raise RuntimeError(f"Missing actor keys in {path}: {res.missing_keys}")
        if "critic" in payload:
            self.critic.load_state_dict(payload["critic"])

    def save_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "update_count": self.update_count,
                "bid_update_count": self.bid_update_count,
                "total_play_steps": self.total_play_steps,
                "total_bid_steps": self.total_bid_steps,
                "history_window": self.cfg.history_window,
                "model_config": {
                    "actor": getattr(self.actors[0], "model_config", None),
                    "critic": getattr(self.critic, "model_config", None),
                },
                "bidder": self.bidder.state_dict(),
                "actors": [a.state_dict() for a in self.actors],
                "critic": self.critic.state_dict(),
            },
            p,
        )

    def current_std_bid_prob(self) -> float:
        if self.cfg.std_bid_prob_anneal_updates <= 0:
            return self.cfg.std_bid_prob_end
        frac = min(1.0, self.update_count / float(self.cfg.std_bid_prob_anneal_updates))
        return self.cfg.std_bid_prob_start + frac * (self.cfg.std_bid_prob_end - self.cfg.std_bid_prob_start)

    def _cosine(self, start: float, end: float, progress: float) -> float:
        p = min(1.0, max(0.0, progress))
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * p))

    def _apply_schedules(self) -> Tuple[float, float]:
        prog = self.update_count / float(max(1, self.cfg.total_updates))
        bid_lr = self._cosine(self.cfg.bid_lr, self.cfg.bid_lr_end, prog)
        ent_bid = self._cosine(self.cfg.ent_coef_bid, self.cfg.ent_coef_bid_end, prog)
        for pg in self.bid_opt.param_groups:
            pg["lr"] = bid_lr

        if self.update_count >= self.cfg.freeze_play_updates:
            play_prog = (self.update_count - self.cfg.freeze_play_updates) / float(
                max(1, self.cfg.total_updates - self.cfg.freeze_play_updates)
            )
            a_lr = self._cosine(self.cfg.actor_lr, self.cfg.actor_lr_end, play_prog)
            c_lr = self._cosine(self.cfg.critic_lr, self.cfg.critic_lr_end, play_prog)
            for opt in self.actor_opts:
                for pg in opt.param_groups:
                    pg["lr"] = a_lr
            for pg in self.critic_opt.param_groups:
                pg["lr"] = c_lr
        return bid_lr, ent_bid

    @torch.no_grad()
    def collect_rollout(self, store_play_transitions: bool = True) -> Dict[str, float]:
        t0 = time.perf_counter()
        std_prob = self.current_std_bid_prob()
        self.vec_env.set_standard_bid_prob(std_prob)

        for b in self.play_buffers:
            b.reset()
        self.play_gae_tracker.reset()
        self.bidder.eval()
        for a in self.actors:
            a.eval()
        self.critic.eval()

        B = self.cfg.num_envs
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

        bid_counts = [0, 0, 0, 0]
        ep_finished = 0
        ep_ll_wins = 0
        ep_mult_sum = 0
        rollout_play_steps = 0
        rollout_bid_steps = 0
        seat_step_counts = [0, 0, 0, 0]

        while min(seat_step_counts) < self.cfg.steps_per_seat:
            obs = self.obs
            phases = obs["phases"]
            actions = np.zeros(B, dtype=np.int32)

            # 1. Bidding envs
            bid_envs = np.flatnonzero(phases == int(Phase.BIDDING))
            if len(bid_envs) > 0:
                bf_t = torch.from_numpy(obs["bid_feats"][bid_envs]).to(self.device, non_blocking=True)
                mk_t = torch.from_numpy(obs["legal_bid_masks"][bid_envs]).to(self.device, non_blocking=True)
                c_bid, c_lp, c_val = self.bidder.act(bf_t, mk_t, greedy=False)
                c_bid_np = c_bid.cpu().numpy()
                actions[bid_envs] = c_bid_np
                self.bid_buffer.add_batch(
                    obs, bid_envs, c_bid_np, c_lp.cpu().numpy(), c_val.cpu().numpy()
                )
                rollout_bid_steps += len(bid_envs)
                for b in c_bid_np:
                    if 0 <= int(b) <= 3:
                        bid_counts[int(b)] += 1

            # 2. Playing envs
            play_envs = np.flatnonzero(phases == int(Phase.PLAYING))
            if len(play_envs) > 0:
                # Need Critic on all play_envs if storing play transitions, OR only on Turn-1 (history_len==0)
                # for Rao-Blackwellized bidding targets when play is frozen (huge speedup!).
                need_t1_mask = obs["history_lens"][play_envs] == 0
                if store_play_transitions:
                    with amp_ctx:
                        o_t = torch.from_numpy(obs["oracle_feats"][play_envs]).to(self.device, non_blocking=True)
                        h_t = torch.from_numpy(obs["history_raw"][play_envs]).to(self.device, non_blocking=True)
                        hl_t = torch.from_numpy(obs["history_lens"][play_envs]).to(self.device, non_blocking=True)
                        p_hat_play = self.critic.predict_prob(o_t, h_t, hl_t).cpu().numpy()
                    if np.any(need_t1_mask):
                        for loc_j in np.flatnonzero(need_t1_mask):
                            env_i = int(play_envs[loc_j])
                            ll = int(obs["landlords"][env_i])
                            bid_m = int(round(float(obs["state_feats"][env_i, 800]) * 3.0))
                            p_ll = float(p_hat_play[loc_j]) if int(obs["current_players"][env_i]) == ll else (1.0 - float(p_hat_play[loc_j]))
                            self.bid_buffer.record_oracle_turn1(env_i, p_ll, ll, bid_m)
                elif np.any(need_t1_mask):
                    t1_envs = play_envs[need_t1_mask]
                    with amp_ctx:
                        o_t = torch.from_numpy(obs["oracle_feats"][t1_envs]).to(self.device, non_blocking=True)
                        h_t = torch.from_numpy(obs["history_raw"][t1_envs]).to(self.device, non_blocking=True)
                        hl_t = torch.from_numpy(obs["history_lens"][t1_envs]).to(self.device, non_blocking=True)
                        p_t1 = self.critic.predict_prob(o_t, h_t, hl_t).cpu().numpy()
                    for loc_j, env_i_np in enumerate(t1_envs):
                        env_i = int(env_i_np)
                        ll = int(obs["landlords"][env_i])
                        bid_m = int(round(float(obs["state_feats"][env_i, 800]) * 3.0))
                        p_ll = float(p_t1[loc_j]) if int(obs["current_players"][env_i]) == ll else (1.0 - float(p_t1[loc_j]))
                        self.bid_buffer.record_oracle_turn1(env_i, p_ll, ll, bid_m)

                rel_play = obs["relative_seats"][play_envs]
                step_seat_ids = np.full(len(play_envs), -1, dtype=np.int32)
                step_buf_idx = np.full(len(play_envs), -1, dtype=np.int32)
                with amp_ctx:
                    for seat in range(4):
                        sm = rel_play == seat
                        if not np.any(sm):
                            continue
                        s_envs = play_envs[sm]
                        batch = slice_ragged_obs_to_device(obs, s_envs, self.device, include_groups=False)
                        eff_logits = self.actors[seat](
                            batch["state_feats"],
                            batch["history_raw"],
                            batch["history_lens"],
                            batch["raw_actions"],
                            batch["hands"],
                            batch["env_ids"],
                            batch["action_group_counts"],
                            prior_tau=0.0,
                        )
                        lp_all, _ = segmented_log_softmax(eff_logits, batch["env_ids"], len(s_envs))
                        c_loc, c_glob = segmented_sample(
                            eff_logits,
                            batch["env_ids"],
                            batch["offsets"],
                            len(s_envs),
                            greedy=not store_play_transitions,
                        )
                        c_loc_np = c_loc.cpu().numpy()
                        actions[s_envs] = c_loc_np
                        seat_step_counts[seat] += len(s_envs)
                        if store_play_transitions:
                            c_lp_np = lp_all[c_glob].cpu().numpy()
                            base_idx = self.play_buffers[seat].add_batch(
                                obs=obs,
                                env_indices=s_envs,
                                chosen_local=c_loc_np,
                                old_log_probs=c_lp_np,
                                value_probs=p_hat_play[sm],
                                is_selfplay=np.ones(len(s_envs), dtype=bool),
                            )
                            step_seat_ids[sm] = seat
                            step_buf_idx[sm] = base_idx + np.arange(len(s_envs), dtype=np.int32)
                if store_play_transitions:
                    bid_mults = np.maximum(1.0, np.rint(obs["state_feats"][play_envs, 800] * 3.0))
                    self.play_gae_tracker.record_batch(
                        env_indices=play_envs,
                        rel_seats=rel_play,
                        value_probs=p_hat_play,
                        bid_multipliers=bid_mults,
                        trainable_seat_ids=step_seat_ids,
                        trainable_buf_indices=step_buf_idx,
                    )
                rollout_play_steps += len(play_envs)

            next_obs = self.vec_env.step(actions)

            if len(bid_envs) > 0:
                redealed_mask = next_obs["redealed"]
                for env_i_np in bid_envs:
                    env_i = int(env_i_np)
                    if redealed_mask[env_i] != 0:
                        self.bid_buffer.resolve_passout(env_i)

            done_envs = np.flatnonzero(next_obs["dones"] != 0)
            for env_i_np in done_envs:
                env_i = int(env_i_np)
                wt = int(next_obs["terminal_winner_teams"][env_i])
                bid = int(next_obs["terminal_bids"][env_i])
                self.bid_buffer.finish_episode(env_i, next_obs["rewards"][env_i])
                if store_play_transitions:
                    self.play_gae_tracker.finish_episode(env_i, wt, bid_multiplier=bid)
                ep_finished += 1
                ep_mult_sum += bid
                if wt == int(WinnerTeam.LANDLORD):
                    ep_ll_wins += 1

            self.obs = next_obs

        if store_play_transitions:
            with amp_ctx:
                o_t = torch.from_numpy(self.obs["oracle_feats"]).to(self.device, non_blocking=True)
                h_t = torch.from_numpy(self.obs["history_raw"]).to(self.device, non_blocking=True)
                hl_t = torch.from_numpy(self.obs["history_lens"]).to(self.device, non_blocking=True)
                boot_p = self.critic.predict_prob(o_t, h_t, hl_t).cpu().numpy()
            next_rel = self.obs["relative_seats"]
            self.play_gae_tracker.finalize_buffers(
                self.play_buffers, boot_p, next_rel, gae_lambda=self.cfg.gae_lambda
            )

        self.total_play_steps += rollout_play_steps
        self.total_bid_steps += rollout_bid_steps
        tot_b = max(1, sum(bid_counts))
        metrics = {
            "perf/rollout_sec": time.perf_counter() - t0,
            "joint/std_bid_prob": std_prob,
            "bid/resolved_queue": float(self.bid_buffer.num_resolved()),
            "bid/rate_0": bid_counts[0] / tot_b,
            "bid/rate_1": bid_counts[1] / tot_b,
            "bid/rate_2": bid_counts[2] / tot_b,
            "bid/rate_3": bid_counts[3] / tot_b,
        }
        if ep_finished > 0:
            metrics["joint/landlord_win_rate"] = ep_ll_wins / ep_finished
            metrics["bid/mean_multiplier"] = ep_mult_sum / ep_finished
        return metrics

    def update(self, train_play: Optional[bool] = None, force_bid_update: bool = False) -> Dict[str, float]:
        t0 = time.perf_counter()
        metrics: Dict[str, float] = {}
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

        bid_lr, ent_coef_bid = self._apply_schedules()
        metrics["bid/lr"] = bid_lr
        metrics["bid/ent_coef"] = ent_coef_bid

        do_play = (self.update_count >= self.cfg.freeze_play_updates) if train_play is None else train_play

        # 1. Update BiddingNet ONLY once we have accumulated >= min_bid_samples resolved bids
        if force_bid_update or self.bid_buffer.num_resolved() >= self.cfg.min_bid_samples:
            bid_data = self.bid_buffer.pop_resolved_tensors(self.device)
            if bid_data is not None:
                self.bidder.train()
                n_b = bid_data["chosen_bids"].shape[0]
                b_pi_sum = 0.0
                b_v_sum = 0.0
                b_ent_sum = 0.0
                b_nb = 0
                for _ep in range(self.cfg.bid_epochs):
                    perm = torch.randperm(n_b, device=self.device)
                    for start in range(0, n_b, self.cfg.bid_batch_size):
                        idx = perm[start : start + self.cfg.bid_batch_size]
                        self.bid_opt.zero_grad(set_to_none=True)
                        new_lp, norm_ent, vals = self.bidder.evaluate_bids(
                            bid_data["bid_feats"][idx],
                            bid_data["legal_masks"][idx],
                            bid_data["chosen_bids"][idx],
                        )
                        log_r = (new_lp - bid_data["old_log_probs"][idx]).clamp(-20.0, 20.0)
                        ratio = torch.exp(log_r)
                        adv = bid_data["advantages"][idx]
                        s1 = ratio * adv
                        s2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
                        pi_loss = -torch.min(s1, s2).mean()
                        v_loss = F.smooth_l1_loss(vals, bid_data["returns"][idx])
                        ent_loss = norm_ent.mean()
                        loss = pi_loss + 0.5 * v_loss - ent_coef_bid * ent_loss
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.bidder.parameters(), self.cfg.max_grad_norm)
                        self.bid_opt.step()

                        b_pi_sum += float(pi_loss.item())
                        b_v_sum += float(v_loss.item())
                        b_ent_sum += float(ent_loss.item())
                        b_nb += 1
                self.bid_update_count += 1
                if b_nb > 0:
                    metrics["bid/policy_loss"] = b_pi_sum / b_nb
                    metrics["bid/value_loss"] = b_v_sum / b_nb
                    metrics["bid/norm_entropy"] = b_ent_sum / b_nb
                    metrics["bid/batch_samples"] = float(n_b)

        # 2. Jointly fine-tune 4x SeatActors (with multiplier M bid_weights) & BCE OracleCritic
        if do_play:
            for seat in range(4):
                buf = self.play_buffers[seat]
                if len(buf) == 0:
                    continue
                actor = self.actors[seat]
                opt = self.actor_opts[seat]
                actor.train()

                w_adv = buf.advantages * buf.bid_weights
                buf.advantages = ((w_adv - w_adv.mean()) / (w_adv.std() + 1e-8)).astype(np.float32)

                pi_sum = 0.0
                ent_sum = 0.0
                aux_gain_sum = 0.0
                aux_bf1_sum = 0.0
                nb = 0
                for _ep in range(self.cfg.actor_epochs):
                    for mb in buf.iter_action_budgeted_minibatches(
                        self.cfg.max_steps_per_minibatch,
                        self.cfg.max_actions_per_minibatch,
                        self.rng,
                        self.device,
                    ):
                        opt.zero_grad(set_to_none=True)
                        with amp_ctx:
                            if self.cfg.use_aux_belief:
                                new_lp, norm_ent, aux_loss, aux_m = actor.evaluate_actions_with_aux(
                                    mb.state_feats, mb.oracle_feats, mb.history_raw, mb.history_lens,
                                    mb.raw_actions, mb.hands, mb.env_ids, mb.offsets,
                                    mb.chosen_actions, mb.logic_group_ids, mb.action_group_counts,
                                    mb.group_env_ids, mb.num_logic_groups, prior_tau=0.0,
                                )
                            else:
                                new_lp, norm_ent = actor.evaluate_actions(
                                    mb.state_feats, mb.history_raw, mb.history_lens,
                                    mb.raw_actions, mb.hands, mb.env_ids, mb.offsets,
                                    mb.chosen_actions, mb.logic_group_ids, mb.action_group_counts,
                                    mb.group_env_ids, mb.num_logic_groups, prior_tau=0.0,
                                )
                                aux_loss = None
                                aux_m = None
                        log_r = (new_lp - mb.old_log_probs).clamp(-20.0, 20.0)
                        ratio = torch.exp(log_r)
                        s1 = ratio * mb.advantages
                        s2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb.advantages
                        pi_loss = -torch.min(s1, s2).mean()
                        ent_loss = norm_ent.mean()
                        total_loss = pi_loss - self.cfg.ent_coef_play * ent_loss
                        if aux_loss is not None and self.cfg.aux_coef > 0.0:
                            total_loss = total_loss + self.cfg.aux_coef * aux_loss
                        total_loss.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.max_grad_norm)
                        opt.step()
                        pi_sum += float(pi_loss.item())
                        ent_sum += float(ent_loss.item())
                        if aux_m is not None:
                            aux_gain_sum += aux_m["aux_nll_gain"]
                            aux_bf1_sum += aux_m["aux_bomb_f1"]
                        nb += 1
                if nb > 0:
                    metrics[f"{SEAT_NAMES[seat]}/policy_loss"] = pi_sum / nb
                    metrics[f"{SEAT_NAMES[seat]}/norm_logic_entropy"] = ent_sum / nb
                    if self.cfg.use_aux_belief:
                        metrics[f"{SEAT_NAMES[seat]}/aux_nll_gain"] = aux_gain_sum / nb
                        metrics[f"{SEAT_NAMES[seat]}/aux_bomb_f1"] = aux_bf1_sum / nb

            o_list = [b.oracle_feats for b in self.play_buffers if len(b) > 0]
            h_list = [b.history_raw for b in self.play_buffers if len(b) > 0]
            hl_list = [b.history_lens for b in self.play_buffers if len(b) > 0]
            y_list = [b.p_targets for b in self.play_buffers if len(b) > 0]
            if o_list:
                all_o = np.concatenate(o_list, axis=0)
                all_h = np.concatenate(h_list, axis=0)
                all_hl = np.concatenate(hl_list, axis=0)
                all_y = np.concatenate(y_list, axis=0)
                self.critic.train()
                bce_sum = 0.0
                c_nb = 0
                for _ep in range(self.cfg.critic_epochs):
                    perm = self.rng.permutation(len(all_y))
                    for start in range(0, len(all_y), self.cfg.critic_batch_size):
                        idx = perm[start : start + self.cfg.critic_batch_size]
                        self.critic_opt.zero_grad(set_to_none=True)
                        with amp_ctx:
                            logits_p = self.critic(
                                torch.from_numpy(all_o[idx]).to(self.device),
                                torch.from_numpy(all_h[idx]).to(self.device),
                                torch.from_numpy(all_hl[idx]).to(self.device),
                            )
                        loss_c = F.binary_cross_entropy_with_logits(
                            logits_p.float(),
                            torch.from_numpy(all_y[idx]).to(self.device),
                        )
                        loss_c.backward()
                        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
                        self.critic_opt.step()
                        bce_sum += float(loss_c.item())
                        c_nb += 1
                metrics["critic/bce_loss"] = bce_sum / max(1, c_nb)

        self.update_count += 1
        metrics["perf/update_sec"] = time.perf_counter() - t0
        return metrics

    def make_eval_agents(self, greedy: bool = True, name_prefix: str = "Joint") -> Tuple[NeuralBidder, NeuralPolicyBot]:
        return (
            NeuralBidder(self.bidder, device=self.device, greedy=greedy, name=f"{name_prefix}Bid"),
            NeuralPolicyBot(self.actors, device=self.device, greedy=greedy, prior_tau=0.0, use_bf16=self.use_bf16, name=f"{name_prefix}Play"),
        )
