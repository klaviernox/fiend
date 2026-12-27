from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from fiend import ORACLE_FEAT_DIM, THERMO_DIM
from fiend.models.actor import HistoryEncoder, ResMLPBlock

_OPP_HANDS_DIM = 3 * THERMO_DIM  # 324


class OracleCritic(nn.Module):
    """Centralized Oracle Critic predicting acting team's win probability p_hat = sigmoid(logit_p).

    Trained with soft BCEWithLogitsLoss on probability-space GAE targets p_target in [0, 1].
    Supports automatic backward-compatible slicing when v1 (1126d) critics run on v2 (1210d) obs.
    """

    def __init__(
        self,
        oracle_dim: int = ORACLE_FEAT_DIM,
        hist_dim: int = 128,
        backbone_dim: int = 512,
        num_res_blocks: int = 3,
        history_arch: str = "gru",
        history_layers: int = 1,
        history_heads: int = 4,
        max_history_window: int = 64,
        history_slice_window: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.oracle_dim = oracle_dim
        self.state_dim = oracle_dim - _OPP_HANDS_DIM
        self.model_config: Dict[str, Any] = {
            "oracle_dim": oracle_dim,
            "hist_dim": hist_dim,
            "backbone_dim": backbone_dim,
            "num_res_blocks": num_res_blocks,
            "history_arch": history_arch,
            "history_layers": history_layers,
            "history_heads": history_heads,
            "max_history_window": max_history_window,
            "history_slice_window": history_slice_window,
        }

        self.history_encoder = HistoryEncoder(
            hidden_dim=hist_dim,
            arch=history_arch,
            num_layers=history_layers,
            num_heads=history_heads,
            max_history_window=max_history_window,
            slice_window=history_slice_window,
        )
        self.in_proj = nn.Sequential(
            nn.Linear(oracle_dim + hist_dim, backbone_dim),
            nn.LayerNorm(backbone_dim),
            nn.SiLU(),
        )
        self.res_blocks = nn.ModuleList([ResMLPBlock(backbone_dim) for _ in range(num_res_blocks)])
        self.out_head = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Linear(backbone_dim, 1),
        )
        nn.init.orthogonal_(self.out_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.out_head[-1].bias)

    def forward(
        self,
        oracle_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Return [B] float32 win-probability logits."""
        if oracle_feats.shape[-1] > self.oracle_dim:
            oracle_feats = torch.cat(
                [oracle_feats[..., : self.state_dim], oracle_feats[..., -_OPP_HANDS_DIM:]],
                dim=-1,
            )
        h_hist = self.history_encoder(history_raw, history_lens)
        x = torch.cat([oracle_feats.to(h_hist.dtype), h_hist], dim=-1)
        x = self.in_proj(x)
        for blk in self.res_blocks:
            x = blk(x)
        return self.out_head(x).squeeze(-1).to(torch.float32)

    def predict_prob(
        self,
        oracle_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Return [B] float32 win probability in (0, 1)."""
        return torch.sigmoid(self.forward(oracle_feats, history_raw, history_lens))
