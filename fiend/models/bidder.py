from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from fiend import BID_FEAT_DIM
from fiend.models.actor import ResMLPBlock


class BiddingNet(nn.Module):
    """Single-round bidding policy & expected-return value network (Milestone 4).

    Input:  bid_feats [B, 136] (25-card hand thermo + bidding turn order + highest_bid +
                                rotated prior bids + hand strength summary)
            legal_bid_masks [B, 4] (1 for legal bids in {0, 1, 2, 3}, 0 for illegal)
    Output: masked_logits [B, 4], value [B] (expected zero-sum return in [-9, +9])
    """

    def __init__(
        self,
        bid_dim: int = BID_FEAT_DIM,
        hidden_dim: int = 256,
        num_res_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(bid_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res_blocks = nn.ModuleList([ResMLPBlock(hidden_dim) for _ in range(num_res_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, 4)
        self.value_head = nn.Linear(hidden_dim, 1)

        nn.init.orthogonal_(self.policy_head.weight, gain=0.05)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=0.1)
        nn.init.zeros_(self.value_head.bias)

    def forward(
        self,
        bid_feats: torch.Tensor,
        legal_bid_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.in_proj(bid_feats)
        for blk in self.res_blocks:
            x = blk(x)
        h = self.out_norm(x)
        raw_logits = self.policy_head(h).to(torch.float32)
        values = self.value_head(h).squeeze(-1).to(torch.float32)

        mask = legal_bid_masks.to(torch.bool)
        masked_logits = torch.where(mask, raw_logits, torch.full_like(raw_logits, -1e9))
        return masked_logits, values

    @torch.no_grad()
    def act(
        self,
        bid_feats: torch.Tensor,
        legal_bid_masks: torch.Tensor,
        greedy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or greedily pick) legal bids -> (chosen_bid [B], log_prob [B], value [B])."""
        masked_logits, values = self.forward(bid_feats, legal_bid_masks)
        log_probs = torch.log_softmax(masked_logits, dim=-1)
        if greedy:
            chosen = torch.argmax(masked_logits, dim=-1)
        else:
            probs = torch.softmax(masked_logits, dim=-1)
            chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)
        chosen_lp = log_probs.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
        return chosen.to(torch.int32), chosen_lp, values

    def evaluate_bids(
        self,
        bid_feats: torch.Tensor,
        legal_bid_masks: torch.Tensor,
        chosen_bids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (log_prob [B], normalized_entropy [B], value [B]) for PPO update."""
        masked_logits, values = self.forward(bid_feats, legal_bid_masks)
        log_probs = torch.log_softmax(masked_logits, dim=-1)
        probs = torch.softmax(masked_logits, dim=-1)
        chosen_lp = log_probs.gather(1, chosen_bids.to(torch.long).unsqueeze(-1)).squeeze(-1)

        mask = legal_bid_masks.to(torch.bool)
        safe_p = probs.clamp(min=1e-12)
        ent = -(torch.where(mask & (probs > 1e-12), probs * torch.log(safe_p), torch.zeros_like(probs))).sum(dim=-1)
        k = mask.sum(dim=-1).to(torch.float32)
        valid_k = k > 1.0
        denom = torch.where(valid_k, torch.log(k.clamp(min=2.0)), torch.ones_like(k))
        norm_ent = torch.where(valid_k, ent / denom, torch.zeros_like(ent)).clamp(0.0, 1.0)
        return chosen_lp, norm_ent, values


class HeuristicBidder:
    """Fixed-threshold rule-based bidder baseline for Milestone 4 evaluation."""

    def __init__(
        self,
        t1: float = 6.5,
        t2: float = 9.0,
        t3: float = 12.0,
        name: str = "HeuristicBidder",
    ) -> None:
        self.t1 = t1
        self.t2 = t2
        self.t3 = t3
        self.name = name

    def score_hand(self, hand: np.ndarray) -> float:
        """Compute heuristic strength score for a 25-card hand [15]."""
        w = int(hand[13]) + int(hand[14])
        bombs = 0.0
        for r in range(13):
            if hand[r] >= 4:
                bombs += 3.2 + 1.1 * (int(hand[r]) - 4)
        twos = int(hand[12])
        aces = int(hand[11])
        kings = int(hand[10])
        singles = sum(1 for r in range(10) if hand[r] == 1)
        return 3.5 * w + bombs + 1.25 * twos + 0.55 * aces + 0.20 * kings - 0.35 * singles

    def select_bids(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        hands = obs["hands"]
        masks = obs["legal_bid_masks"]
        out = np.zeros(len(env_indices), dtype=np.int32)
        for k, env_i_np in enumerate(env_indices):
            env_i = int(env_i_np)
            mask = masks[env_i]
            legal = np.flatnonzero(mask != 0)
            if len(legal) == 1:
                out[k] = int(legal[0])
                continue
            sc = self.score_hand(hands[env_i])
            if sc >= self.t3:
                want = 3
            elif sc >= self.t2:
                want = 2
            elif sc >= self.t1:
                want = 1
            else:
                want = 0
            if mask[want] != 0:
                out[k] = want
            elif want > 0:
                # If desired bid was already outbid, pass (0) unless close to next tier
                out[k] = 0 if mask[0] != 0 else int(legal[0])
            else:
                out[k] = int(legal[0])
        return out
