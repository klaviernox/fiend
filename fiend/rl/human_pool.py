from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from fiend import MoveType
from fiend.bots.heuristic_bot import HeuristicBot
from fiend.bots.policy_bot import slice_ragged_obs_to_device
from fiend.models.actor import SeatActor
from fiend.models.bidder import BiddingNet, HeuristicBidder
from fiend.models.checkpoint import load_checkpoint_bundle
from fiend.rl.ragged import segmented_sample


# Training archetypes ONLY (strictly holding out Gambler, Support, RecklessNoob for unseen evaluation!)
# Columns of weight vector [10]:
#   0: w_bomb_early       (applied when total_rem > 38)
#   1: w_soft_bomb
#   2: w_wild_early       (applied per wild + 0.5*vol_wild when total_rem > 36)
#   3: w_follow_pass      (applied on PASS when following enemy)
#   4: w_beat_teammate    (applied on non-PASS when peasant faces teammate)
#   5: w_pass_teammate    (applied on PASS when peasant faces teammate <= my_cards)
#   6: w_block_ll         (applied on non-PASS when peasant faces landlord)
#   7: w_combo            (TRIPLE_PAIR / PAIR_STRAIGHT / TRIPLE_STRAIGHT / BUTTERFLY)
#   8: w_shed_per_card    (free play * total)
#   9: w_lead_small       (free play SINGLE/PAIR rank <= 6)
_TRAIN_PLAY_ARCHETYPES: Tuple[Tuple[str, np.ndarray, np.ndarray, float, float, float], ...] = (
    # (name, play_w[10], bid_bias[4], base_play_temp, base_bid_temp, prob_v3_tier)
    (
        "Bomber",
        np.array([2.8, 0.5, 0.0, -0.9, 0.3, 0.0, 0.4, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.8, 1.5, 1.0], dtype=np.float32),
        0.15,
        0.30,
        0.60,
    ),
    (
        "Hoarder",
        np.array([-3.0, -0.5, -2.0, 0.9, 0.0, 0.5, -0.3, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, -2.2, -2.2, -2.2], dtype=np.float32),
        0.10,
        0.00,
        0.60,
    ),
    (
        "Selfish",
        np.array([0.4, 0.0, 0.0, -0.3, 2.8, -0.8, 0.0, 0.2, 0.18, 0.0], dtype=np.float32),
        np.array([0.0, 1.2, 1.0, 0.4], dtype=np.float32),
        0.30,
        0.35,
        0.40,
    ),
    (
        "SmallFirst",
        np.array([-0.5, 0.0, -0.5, 1.2, -0.2, 0.4, -0.4, 0.0, 0.0, 1.6], dtype=np.float32),
        np.array([0.0, 0.6, 0.3, -0.5], dtype=np.float32),
        0.35,
        0.35,
        0.40,
    ),
)

_PASS = int(MoveType.PASS)
_SINGLE = int(MoveType.SINGLE)
_PAIR = int(MoveType.PAIR)
_TRIPLE_PAIR = int(MoveType.TRIPLE_PAIR)
_PAIR_STRAIGHT = int(MoveType.PAIR_STRAIGHT)
_TRIPLE_STRAIGHT = int(MoveType.TRIPLE_STRAIGHT)
_BUTTERFLY = int(MoveType.BUTTERFLY)
_BOMB = int(MoveType.BOMB)
_JOKER_BOMB = int(MoveType.JOKER_BOMB)


def _compute_batch_persona_bias_gpu(
    obs: Dict[str, np.ndarray],
    env_indices: np.ndarray,
    raw_actions: torch.Tensor,
    env_ids: torch.Tensor,
    play_weights_np: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure vectorized GPU persona bias + 1-move-win mask over ragged actions [N_acts].

    Returns:
      bias:   float32 [N_acts]
      is_win: bool    [N_acts] (True for any immediate 1-move winning action)
    """
    B_sub = len(env_indices)
    p = obs["current_players"][env_indices].astype(np.int64)
    ll = obs["landlords"][env_indices].astype(np.int64)
    last_p = obs["last_players"][env_indices].astype(np.int64)
    hc = obs["hand_counts"][env_indices].astype(np.int32)  # [B_sub, 4]

    is_ll = (p == ll)
    is_free = (obs["last_moves"][env_indices, 0] == _PASS)
    last_is_tm = (~is_free) & (~is_ll) & (last_p >= 0) & (last_p != ll)
    last_is_enemy = (~is_free) & (last_p >= 0) & ((p == ll) != (last_p == ll))
    last_is_ll = (~is_free) & (~is_ll) & (last_p == ll)

    arange_b = np.arange(B_sub)
    my_cards = hc[arange_b, p]
    ll_cards = hc[arange_b, np.clip(ll, 0, 3)]
    total_rem = hc.sum(axis=1)
    tm_cards = hc[arange_b, np.clip(last_p, 0, 3)]
    tm_le_my = last_is_tm & (tm_cards <= my_cards)

    bomb_phase = (total_rem > 38).astype(np.float32)
    wild_phase = (total_rem > 36).astype(np.float32)
    ll_urgent = np.where(ll_cards <= 15, 1.5, 1.0).astype(np.float32)

    # Transfer compact per-env tensors [B_sub] to GPU once
    pw = torch.from_numpy(play_weights_np).to(device, dtype=torch.float32, non_blocking=True)  # [B_sub, 10]
    my_cards_t = torch.from_numpy(my_cards).to(device, dtype=torch.int32, non_blocking=True)
    is_free_t = torch.from_numpy(is_free).to(device, non_blocking=True)
    last_is_tm_t = torch.from_numpy(last_is_tm).to(device, non_blocking=True)
    last_is_enemy_t = torch.from_numpy(last_is_enemy).to(device, non_blocking=True)
    last_is_ll_t = torch.from_numpy(last_is_ll).to(device, non_blocking=True)
    tm_le_my_t = torch.from_numpy(tm_le_my).to(device, non_blocking=True)
    bomb_phase_t = torch.from_numpy(bomb_phase).to(device, non_blocking=True)
    wild_phase_t = torch.from_numpy(wild_phase).to(device, non_blocking=True)
    ll_urgent_t = torch.from_numpy(ll_urgent).to(device, non_blocking=True)

    # Gather per-action context via env_ids [N_acts]
    w_act = pw[env_ids]  # [N_acts, 10]
    mtype = raw_actions[:, 16].to(torch.int32)
    rank = raw_actions[:, 17].to(torch.int32)
    total = raw_actions[:, 15].to(torch.int32)
    wild_used = raw_actions[:, 13].to(torch.float32) + raw_actions[:, 14].to(torch.float32)
    vol_wild = raw_actions[:, 19].to(torch.float32)

    is_pass = (mtype == _PASS)
    non_pass = ~is_pass
    is_bomb = (mtype == _BOMB) | (mtype == _JOKER_BOMB)
    is_combo = (
        (mtype == _TRIPLE_PAIR)
        | (mtype == _PAIR_STRAIGHT)
        | (mtype == _TRIPLE_STRAIGHT)
        | (mtype == _BUTTERFLY)
    )
    is_small = ((mtype == _SINGLE) | (mtype == _PAIR)) & (rank <= 6)

    bias = torch.zeros((raw_actions.shape[0],), dtype=torch.float32, device=device)

    # PASS biases
    bias = bias + (is_pass & last_is_enemy_t[env_ids]).to(torch.float32) * w_act[:, 3]
    bias = bias + (is_pass & tm_le_my_t[env_ids]).to(torch.float32) * w_act[:, 5]

    # Non-PASS biases
    bias = bias + is_bomb.to(torch.float32) * bomb_phase_t[env_ids] * w_act[:, 0]
    bias = bias + (is_bomb & (wild_used > 0)).to(torch.float32) * w_act[:, 1]
    eff_w = wild_used + 0.5 * vol_wild
    bias = bias + (non_pass & (wild_used > 0)).to(torch.float32) * wild_phase_t[env_ids] * eff_w * w_act[:, 2]
    bias = bias + (non_pass & last_is_tm_t[env_ids]).to(torch.float32) * w_act[:, 4]
    bias = bias + (non_pass & last_is_ll_t[env_ids]).to(torch.float32) * ll_urgent_t[env_ids] * w_act[:, 6]
    bias = bias + is_combo.to(torch.float32) * w_act[:, 7]
    bias = bias + (non_pass & is_free_t[env_ids]).to(torch.float32) * total.to(torch.float32) * w_act[:, 8]
    bias = bias + (is_small & is_free_t[env_ids]).to(torch.float32) * w_act[:, 9]

    # Hard sanity guardrail: immediate 1-move win never suppressed by persona bias
    is_win = non_pass & (total == my_cards_t[env_ids])
    bias = torch.where(is_win, torch.zeros_like(bias), bias)
    return bias, is_win


class HumanStylePool:
    """Fast vectorized multi-style human-like opponent & teammate pool for mode-3 PPO tables.

    For each env in mode 3, assigns:
      - 1 absolute seat `hero_abs_seat[env]` controlled by the trainable FIEND policy;
      - 3 non-hero seats sampled from {HeuristicBot (20%), Bomber, Hoarder, Selfish, SmallFirst}
        with continuous domain randomization scale ~ U[0.6, 1.4] and mixed v3/v1 neural backbones.
    Held-out personas (Gambler, Support, RecklessNoob) are intentionally excluded for leak-free eval.
    """

    def __init__(
        self,
        num_envs: int,
        base_actors: List[SeatActor],
        base_bidder: Optional[BiddingNet],
        device: torch.device,
        use_bf16: bool = True,
        v1_play_ckpt: Optional[str | Path] = None,
        v1_bid_ckpt: Optional[str | Path] = None,
        heuristic_seat_prob: float = 0.20,
        seed: int = 31415,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = device
        self.use_bf16 = use_bf16 and (device.type == "cuda")
        self.heuristic_seat_prob = float(np.clip(heuristic_seat_prob, 0.0, 1.0))
        self.rng = np.random.default_rng(seed)

        # Frozen snapshot of base (v3) actors & bidder (no grad, never mutates during training)
        self.v3_actors: List[SeatActor] = [
            copy.deepcopy(getattr(a, "_orig_mod", a)).to(device).eval() for a in base_actors
        ]
        for a in self.v3_actors:
            for p in a.parameters():
                p.requires_grad_(False)
        self.v3_bidder: Optional[BiddingNet] = (
            copy.deepcopy(base_bidder).to(device).eval() if base_bidder is not None else None
        )
        if self.v3_bidder is not None:
            for p in self.v3_bidder.parameters():
                p.requires_grad_(False)

        # Optional v1 weaker backbone for realistic lobby skill stratification
        self.v1_actors: Optional[List[SeatActor]] = None
        self.v1_bidder: Optional[BiddingNet] = None
        if v1_play_ckpt and Path(v1_play_ckpt).exists():
            b1 = load_checkpoint_bundle(v1_play_ckpt, device=device)
            self.v1_actors = [a.eval() for a in b1.actors]
            for a in self.v1_actors:
                for p in a.parameters():
                    p.requires_grad_(False)
            if b1.bidder is not None:
                self.v1_bidder = b1.bidder.eval()
        if self.v1_bidder is None and v1_bid_ckpt and Path(v1_bid_ckpt).exists():
            b1b = load_checkpoint_bundle(v1_bid_ckpt, device=device)
            if b1b.bidder is not None:
                self.v1_bidder = b1b.bidder.eval()
        if self.v1_bidder is not None:
            for p in self.v1_bidder.parameters():
                p.requires_grad_(False)

        self.heur_bot = HeuristicBot(name="PoolHeuristicBot")
        self.heur_bidder = HeuristicBidder(name="PoolHeuristicBidder")

        # Per-env per-seat tables (only modified on episode boundaries!)
        self.hero_abs_seat = np.zeros(self.num_envs, dtype=np.int8)
        self.seat_kind = np.ones((self.num_envs, 4), dtype=np.int8)  # 0=heur, 1=v3_style, 2=v1_style
        self.seat_play_weights = np.zeros((self.num_envs, 4, 10), dtype=np.float32)
        self.seat_play_temp = np.zeros((self.num_envs, 4), dtype=np.float32)
        self.seat_bid_bias = np.zeros((self.num_envs, 4, 4), dtype=np.float32)
        self.seat_bid_temp = np.zeros((self.num_envs, 4), dtype=np.float32)

        self.reset_envs(np.arange(self.num_envs, dtype=np.int64))

    def sync_v3_snapshot(self, actors: List[SeatActor], bidder: Optional[BiddingNet] = None) -> None:
        """Refresh the frozen v3 anchor weights used by v3-tier human personas (e.g. after warmstart)."""
        for dst, src in zip(self.v3_actors, actors):
            dst.load_state_dict(getattr(src, "_orig_mod", src).state_dict(), strict=False)
            dst.eval()
        if bidder is not None:
            if self.v3_bidder is None:
                self.v3_bidder = copy.deepcopy(bidder).to(self.device).eval()
                for p in self.v3_bidder.parameters():
                    p.requires_grad_(False)
            else:
                self.v3_bidder.load_state_dict(bidder.state_dict())
                self.v3_bidder.eval()

    def reset_envs(self, env_indices: np.ndarray) -> None:
        """Re-sample hero seat and 3 stylized/heuristic human seats at episode boundaries."""
        if len(env_indices) == 0:
            return
        n_arch = len(_TRAIN_PLAY_ARCHETYPES)
        has_v1 = self.v1_actors is not None
        for env_i_np in env_indices:
            e = int(env_i_np)
            hero_s = int(self.rng.integers(0, 4))
            self.hero_abs_seat[e] = hero_s
            for s in range(4):
                if s == hero_s:
                    continue
                if float(self.rng.random()) < self.heuristic_seat_prob:
                    self.seat_kind[e, s] = 0
                    self.seat_play_weights[e, s].fill(0.0)
                    self.seat_play_temp[e, s] = 0.0
                    self.seat_bid_bias[e, s].fill(0.0)
                    self.seat_bid_temp[e, s] = 0.0
                else:
                    _, pw_base, bb_base, pt_base, bt_base, p_v3 = _TRAIN_PLAY_ARCHETYPES[int(self.rng.integers(0, n_arch))]
                    # Continuous domain randomization scale in [0.6, 1.4]
                    scale = float(self.rng.uniform(0.6, 1.4))
                    use_v3 = (not has_v1) or (float(self.rng.random()) < p_v3)
                    self.seat_kind[e, s] = 1 if use_v3 else 2
                    self.seat_play_weights[e, s] = pw_base * scale
                    self.seat_play_temp[e, s] = float(np.clip(pt_base * float(self.rng.uniform(0.5, 1.3)), 0.0, 0.7))
                    self.seat_bid_bias[e, s] = bb_base * scale
                    self.seat_bid_temp[e, s] = bt_base

    @torch.no_grad()
    def select_bids_batched(
        self,
        obs: Dict[str, np.ndarray],
        env_indices: np.ndarray,
        chosen_gpu: torch.Tensor,
    ) -> None:
        """Select bids for non-hero seats in mode-3 environments."""
        if len(env_indices) == 0:
            return
        cur_p = obs["current_players"][env_indices].astype(np.int64)
        kinds = self.seat_kind[env_indices, cur_p]

        # 0: HeuristicBidder
        h_mask = kinds == 0
        if np.any(h_mask):
            h_envs = env_indices[h_mask]
            b_np = self.heur_bidder.select_bids(obs, h_envs)
            h_t = torch.from_numpy(h_envs).to(self.device, dtype=torch.long, non_blocking=True)
            chosen_gpu[h_t] = torch.from_numpy(b_np).to(self.device, dtype=torch.int32, non_blocking=True)

        # 1 / 2: Neural BiddingNet + stylized bid_bias + temperature
        for kind_id, bnet in ((1, self.v3_bidder), (2, self.v1_bidder or self.v3_bidder)):
            k_mask = kinds == kind_id
            if not np.any(k_mask):
                continue
            k_envs = env_indices[k_mask]
            k_p = cur_p[k_mask]
            if bnet is None:
                b_np = self.heur_bidder.select_bids(obs, k_envs)
                k_t = torch.from_numpy(k_envs).to(self.device, dtype=torch.long, non_blocking=True)
                chosen_gpu[k_t] = torch.from_numpy(b_np).to(self.device, dtype=torch.int32, non_blocking=True)
                continue

            bf_t = torch.from_numpy(obs["bid_feats"][k_envs]).to(self.device, non_blocking=True)
            mk_t = torch.from_numpy(obs["legal_bid_masks"][k_envs]).to(self.device, dtype=torch.bool, non_blocking=True)
            bb_t = torch.from_numpy(self.seat_bid_bias[k_envs, k_p]).to(self.device, non_blocking=True)
            bt_t = torch.from_numpy(self.seat_bid_temp[k_envs, k_p]).to(self.device, non_blocking=True)

            logits, _ = bnet(bf_t, mk_t)
            logits = logits.to(torch.float32) + bb_t
            logits = logits.masked_fill(~mk_t, -1e9)

            # Gumbel-max sampling for temp > 0, greedy for temp == 0
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            noisy = logits + gumbel * bt_t.unsqueeze(-1)
            noisy = noisy.masked_fill(~mk_t, -1e9)
            c_bid = noisy.argmax(dim=-1).to(torch.int32)
            k_t = torch.from_numpy(k_envs).to(self.device, dtype=torch.long, non_blocking=True)
            chosen_gpu[k_t] = c_bid

    @torch.no_grad()
    def select_plays_batched(
        self,
        obs: Dict[str, np.ndarray],
        rel_seat: int,
        env_indices: np.ndarray,
        chosen_gpu: torch.Tensor,
    ) -> None:
        """Select plays for non-hero seats in mode-3 environments for a specific relative seat."""
        if len(env_indices) == 0:
            return
        cur_p = obs["current_players"][env_indices].astype(np.int64)
        kinds = self.seat_kind[env_indices, cur_p]

        # 0: HeuristicBot (fast vectorized NumPy)
        h_mask = kinds == 0
        if np.any(h_mask):
            h_envs = env_indices[h_mask]
            a_np = self.heur_bot.select_actions(obs, h_envs)
            h_t = torch.from_numpy(h_envs).to(self.device, dtype=torch.long, non_blocking=True)
            chosen_gpu[h_t] = torch.from_numpy(a_np).to(self.device, dtype=torch.int32, non_blocking=True)

        # 1 (v3 stylized) & 2 (v1 stylized): batched GPU forward + vectorized persona bias
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)
        tier_specs = [(1, self.v3_actors[rel_seat])]
        if self.v1_actors is not None:
            tier_specs.append((2, self.v1_actors[rel_seat]))
        else:
            tier_specs.append((2, self.v3_actors[rel_seat]))

        for kind_id, net in tier_specs:
            k_mask = kinds == kind_id
            if not np.any(k_mask):
                continue
            k_envs = env_indices[k_mask]
            k_p = cur_p[k_mask]
            batch = slice_ragged_obs_to_device(obs, k_envs, self.device, include_groups=False)
            with amp_ctx:
                base_logits = net(
                    batch["state_feats"],
                    batch["history_raw"],
                    batch["history_lens"],
                    batch["raw_actions"],
                    batch["hands"],
                    batch["env_ids"],
                    batch["action_group_counts"],
                    prior_tau=0.0,
                )
            base_logits = base_logits.to(torch.float32)
            bias, is_win = _compute_batch_persona_bias_gpu(
                obs=obs,
                env_indices=k_envs,
                raw_actions=batch["raw_actions"],
                env_ids=batch["env_ids"],
                play_weights_np=self.seat_play_weights[k_envs, k_p],
                device=self.device,
            )
            eff = base_logits + bias
            # Guarantee 1-move win beats every non-winning action even under temperature sampling
            eff = torch.where(is_win, eff + 50.0, eff)

            temps = torch.from_numpy(self.seat_play_temp[k_envs, k_p]).to(self.device, non_blocking=True)
            t_act = temps[batch["env_ids"]]
            # Add scaled Gumbel noise where temp > 0, then exact segmented argmax!
            u = torch.rand_like(eff).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            eff_noisy = eff + gumbel * t_act
            c_loc, _ = segmented_sample(eff_noisy, batch["env_ids"], batch["offsets"], len(k_envs), greedy=True)

            k_t = torch.from_numpy(k_envs).to(self.device, dtype=torch.long, non_blocking=True)
            chosen_gpu[k_t] = c_loc.to(torch.int32)
