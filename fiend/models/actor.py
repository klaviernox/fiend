from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from fiend import ACTION_FEAT_DIM, STATE_FEAT_DIM
from fiend.models.features import HISTORY_FEAT_DIM, ActionFeatureUnpacker, HistoryFeatureUnpacker
from fiend.models.ragged import (
    normalized_logical_marginal_entropy,
    segmented_log_softmax,
    segmented_sample,
)


class ResMLPBlock(nn.Module):
    """Pre-LayerNorm Residual MLP block with SiLU activation."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(self.norm(x))))
        return x + h


class HistoryEncoder(nn.Module):
    """Lightweight GRU aggregating compact 22B right-aligned history window."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.unpacker = HistoryFeatureUnpacker()
        self.proj = nn.Sequential(
            nn.Linear(HISTORY_FEAT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, history_raw: torch.Tensor, history_lens: torch.Tensor) -> torch.Tensor:
        # history_raw: [B, L, 22] uint8; history_lens: [B] int32
        B, L, _ = history_raw.shape
        if L == 0:
            return torch.zeros((B, self.hidden_dim), dtype=self.proj[0].weight.dtype, device=history_raw.device)

        x = self.unpacker(history_raw, dtype=self.proj[0].weight.dtype)
        x = self.proj(x)
        _, h_n = self.gru(x)  # [1, B, H]
        h = h_n.squeeze(0)    # [B, H]
        has_hist = (history_lens > 0).to(h.dtype).unsqueeze(-1)
        return h * has_hist


class SeatActor(nn.Module):
    """Split-Encoder policy network for one relative seat (Landlord / Down / Across / Up).

    Architecture (~2.6M params):
      - StateBackbone (runs once per env): HistoryEncoder(GRU) + ResMLP -> z_s [B, 256]
      - ActionHead (runs over ragged N actions): GPU 20B unpacker -> 2-layer MLP -> z_a [N, 256]
        -> MLP_score(z_s[env_ids] * z_a, z_a) -> raw logit f_theta(s, a)
      - Log-Multiplicity Prior: logit_eff = f_theta(s, a) - tau * ln C_s(a.logic)
    """

    def __init__(
        self,
        state_dim: int = STATE_FEAT_DIM,
        action_dim: int = ACTION_FEAT_DIM,
        hist_dim: int = 128,
        backbone_dim: int = 512,
        embed_dim: int = 256,
        num_res_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.history_encoder = HistoryEncoder(hidden_dim=hist_dim)
        self.state_in = nn.Sequential(
            nn.Linear(state_dim + hist_dim, backbone_dim),
            nn.LayerNorm(backbone_dim),
            nn.SiLU(),
        )
        self.res_blocks = nn.ModuleList([ResMLPBlock(backbone_dim) for _ in range(num_res_blocks)])
        self.state_out = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Linear(backbone_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

        self.action_unpacker = ActionFeatureUnpacker()
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.score_head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, 1),
        )

        # Small init on final logit layer so initial policy respects Log-Multiplicity Prior (~1/K uniform over M_logic)
        nn.init.orthogonal_(self.score_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.score_head[-1].bias)

    def encode_state(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> torch.Tensor:
        h_hist = self.history_encoder(history_raw, history_lens)
        x = torch.cat([state_feats.to(h_hist.dtype), h_hist], dim=-1)
        x = self.state_in(x)
        for blk in self.res_blocks:
            x = blk(x)
        return self.state_out(x)  # [B, embed_dim]

    def score_actions(
        self,
        z_s: torch.Tensor,
        raw_actions: torch.Tensor,
        hands: torch.Tensor,
        env_ids: torch.Tensor,
        action_group_counts: torch.Tensor,
        prior_tau: float = 0.0,
    ) -> torch.Tensor:
        """Return [N] float32 effective logits."""
        if raw_actions.shape[0] == 0:
            return torch.empty((0,), dtype=torch.float32, device=z_s.device)

        unpack_dtype = (
            torch.bfloat16
            if (z_s.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else z_s.dtype
        )
        a_feat = self.action_unpacker(
            raw_actions, hands, env_ids, action_group_counts, dtype=unpack_dtype
        )
        z_a = self.action_proj(a_feat)  # [N, embed_dim]
        z_s_exp = z_s[env_ids.to(torch.long)]
        fused = torch.cat([z_s_exp * z_a, z_a], dim=-1)
        raw_logits = self.score_head(fused).squeeze(-1).to(torch.float32)

        if prior_tau != 0.0:
            log_mult = torch.log(action_group_counts.to(torch.float32).clamp(min=1.0))
            return raw_logits - prior_tau * log_mult
        return raw_logits

    def forward(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
        raw_actions: torch.Tensor,
        hands: torch.Tensor,
        env_ids: torch.Tensor,
        action_group_counts: torch.Tensor,
        prior_tau: float = 0.0,
    ) -> torch.Tensor:
        z_s = self.encode_state(state_feats, history_raw, history_lens)
        return self.score_actions(z_s, raw_actions, hands, env_ids, action_group_counts, prior_tau=prior_tau)

    @torch.no_grad()
    def act(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
        raw_actions: torch.Tensor,
        hands: torch.Tensor,
        env_ids: torch.Tensor,
        offsets: torch.Tensor,
        action_group_counts: torch.Tensor,
        prior_tau: float = 0.0,
        greedy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample (or greedily pick) 1 action per env and return (chosen_local [B], chosen_log_prob [B])."""
        B = state_feats.shape[0]
        eff_logits = self.forward(
            state_feats, history_raw, history_lens, raw_actions, hands, env_ids, action_group_counts, prior_tau
        )
        log_probs, _ = segmented_log_softmax(eff_logits, env_ids, B)
        chosen_local, chosen_global = segmented_sample(eff_logits, env_ids, offsets, B, greedy=greedy)
        chosen_log_prob = torch.where(
            chosen_global >= 0,
            log_probs[chosen_global.clamp(min=0)],
            torch.zeros((B,), dtype=torch.float32, device=state_feats.device),
        )
        return chosen_local, chosen_log_prob

    def evaluate_actions(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
        raw_actions: torch.Tensor,
        hands: torch.Tensor,
        env_ids: torch.Tensor,
        offsets: torch.Tensor,
        chosen_local: torch.Tensor,
        logic_group_ids: torch.Tensor,
        action_group_counts: torch.Tensor,
        group_env_ids: torch.Tensor,
        num_logic_groups: torch.Tensor,
        prior_tau: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (chosen_log_probs [B], norm_logical_entropy [B]) for PPO update."""
        B = state_feats.shape[0]
        eff_logits = self.forward(
            state_feats, history_raw, history_lens, raw_actions, hands, env_ids, action_group_counts, prior_tau
        )
        log_probs, probs = segmented_log_softmax(eff_logits, env_ids, B)
        chosen_global = offsets[:-1].to(torch.long) + chosen_local.to(torch.long)
        chosen_lp = log_probs[chosen_global]
        norm_ent = normalized_logical_marginal_entropy(
            probs, logic_group_ids, group_env_ids, num_logic_groups
        )
        return chosen_lp, norm_ent
