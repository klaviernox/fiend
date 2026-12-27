from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fiend import STATE_FEAT_DIM, THERMO_DIM
from fiend.models.actor import HistoryEncoder, ResMLPBlock

_OPP_HANDS_DIM = 3 * THERMO_DIM  # 324


class BeliefNet(nn.Module):
    """Imperfect-information opponent hand posterior network (Stage A).

    Input:
      - state_feats [B, 802] (strictly local public/own-hand observation)
      - history_raw [B, L, 22], history_lens [B]

    Dual Output Heads:
      1. ownership_logits [B, 15, 3]:
         For each rank r in 0..14, multinomial distribution over relative opponents
         (rel = 1: next, rel = 2: across, rel = 3: prev) for unseen cards of rank r.
         Directly drives the C++ Belief-Weighted Determinizer.
      2. count_logits [B, 3, 15, 9]:
         Marginal distribution over exact card counts {0..8} held by each relative
         opponent j in {0,1,2} for each rank r in 0..14 (captures bomb/joker clustering).
    """

    def __init__(
        self,
        state_dim: int = STATE_FEAT_DIM,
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
        self.state_dim = state_dim
        self.model_config: Dict[str, Any] = {
            "state_dim": state_dim,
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
            nn.Linear(state_dim + hist_dim, backbone_dim),
            nn.LayerNorm(backbone_dim),
            nn.SiLU(),
        )
        self.res_blocks = nn.ModuleList([ResMLPBlock(backbone_dim) for _ in range(num_res_blocks)])
        self.out_norm = nn.LayerNorm(backbone_dim)

        self.ownership_head = nn.Linear(backbone_dim, 15 * 3)
        self.count_head = nn.Linear(backbone_dim, 3 * 15 * 9)

        # Precompute legal count masks: natural ranks 0..12 allow 0..8; jokers 13..14 allow 0..2
        cnt_mask = torch.ones((1, 1, 15, 9), dtype=torch.bool)
        cnt_mask[:, :, 13:15, 3:] = False
        self.register_buffer("_joker_cnt_mask", cnt_mask, persistent=False)

    def forward(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if state_feats.shape[-1] > self.state_dim:
            state_feats = state_feats[..., : self.state_dim]
        h_hist = self.history_encoder(history_raw, history_lens)
        x = torch.cat([state_feats.to(h_hist.dtype), h_hist], dim=-1)
        x = self.in_proj(x)
        for blk in self.res_blocks:
            x = blk(x)
        h = self.out_norm(x)

        own_logits = self.ownership_head(h).view(-1, 15, 3).to(torch.float32)
        cnt_logits = self.count_head(h).view(-1, 3, 15, 9).to(torch.float32)
        cnt_logits = torch.where(self._joker_cnt_mask, cnt_logits, torch.full_like(cnt_logits, -1e9))
        return own_logits, cnt_logits

    @torch.no_grad()
    def predict_ownership_probs(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Return [B, 15, 3] float32 ownership probabilities over the 3 relative opponents."""
        own_logits, _ = self.forward(state_feats, history_raw, history_lens)
        return torch.softmax(own_logits, dim=-1)

    @torch.no_grad()
    def predict_full(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Return ownership_probs [B, 15, 3], count_probs [B, 3, 15, 9], expected_counts [B, 3, 15], bomb_probs [B, 3, 13]."""
        own_logits, cnt_logits = self.forward(state_feats, history_raw, history_lens)
        own_probs = torch.softmax(own_logits, dim=-1)
        cnt_probs = torch.softmax(cnt_logits, dim=-1)
        vals = torch.arange(9, dtype=torch.float32, device=cnt_probs.device).view(1, 1, 1, 9)
        exp_counts = (cnt_probs * vals).sum(dim=-1)
        bomb_probs = cnt_probs[:, :, :13, 4:].sum(dim=-1)
        return {
            "ownership_probs": own_probs,
            "count_probs": cnt_probs,
            "expected_counts": exp_counts,
            "bomb_probs": bomb_probs,
        }

    @staticmethod
    def extract_opponent_hands_from_oracle(oracle_feats: torch.Tensor) -> torch.Tensor:
        """Decode exact ground-truth relative opponent card counts [B, 3, 15] (int64) from oracle_feats."""
        # The last 3 * 108 = 324 columns of oracle_feats always store the 3 opponent hands (rel = 1, 2, 3)
        opp_thermo = oracle_feats[:, -_OPP_HANDS_DIM:].view(-1, 3, 108)
        nat = opp_thermo[:, :, :104].view(-1, 3, 13, 8).sum(dim=-1)
        sj = opp_thermo[:, :, 104:106].sum(dim=-1, keepdim=True)
        bj = opp_thermo[:, :, 106:108].sum(dim=-1, keepdim=True)
        return torch.cat([nat, sj, bj], dim=-1).round().to(torch.long)

    def compute_loss(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
        true_opp_hands: torch.Tensor,
        count_loss_weight: float = 0.5,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute joint Multinomial Ownership NLL + Marginal Count Cross-Entropy.

        Args:
            true_opp_hands: [B, 3, 15] int64 ground-truth counts for rel opponents 1, 2, 3.
        """
        own_logits, cnt_logits = self.forward(state_feats, history_raw, history_lens)

        # 1. Card-weighted Multinomial NLL on ownership head:
        #    L_own = - sum_{b, r, j} y[b, j, r] * log_softmax(own_logits[b, r, j]) / sum y
        log_q = F.log_softmax(own_logits, dim=-1)  # [B, 15, 3]
        y_brj = true_opp_hands.permute(0, 2, 1).to(torch.float32)  # [B, 15, 3]
        total_unseen = y_brj.sum().clamp(min=1.0)
        own_nll = -(y_brj * log_q).sum() / total_unseen

        # 2. Marginal count CE (masked to ranks that actually have unseen > 0 so known-zero ranks don't dominate)
        unseen_br = y_brj.sum(dim=-1)  # [B, 15]
        active_mask = (unseen_br > 0).unsqueeze(1).expand(-1, 3, -1)  # [B, 3, 15]
        cnt_ce_all = F.cross_entropy(
            cnt_logits.reshape(-1, 9),
            true_opp_hands.reshape(-1).clamp(0, 8),
            reduction="none",
        ).view_as(true_opp_hands)
        active_f = active_mask.to(torch.float32)
        cnt_ce = (cnt_ce_all * active_f).sum() / active_f.sum().clamp(min=1.0)

        loss = own_nll + count_loss_weight * cnt_ce

        with torch.no_grad():
            # Compare against exact uniform-by-remaining-cards baseline NLL for honest progress tracking!
            rem_bj = true_opp_hands.sum(dim=-1).to(torch.float32)  # [B, 3]
            unif_q = (rem_bj / rem_bj.sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-6)  # [B, 3]
            unif_nll = -(y_brj * torch.log(unif_q).unsqueeze(1)).sum() / total_unseen

            # Expected count MAE per unseen rank per opponent
            q_prob = torch.softmax(own_logits, dim=-1)  # [B, 15, 3]
            pred_exp = (unseen_br.unsqueeze(-1) * q_prob).permute(0, 2, 1)  # [B, 3, 15]
            unif_exp = (unseen_br.unsqueeze(-1) * unif_q.unsqueeze(1)).permute(0, 2, 1)
            mae_model = ((pred_exp - true_opp_hands.float()).abs() * active_f).sum() / active_f.sum().clamp(min=1.0)
            mae_unif = ((unif_exp - true_opp_hands.float()).abs() * active_f).sum() / active_f.sum().clamp(min=1.0)

        metrics = {
            "belief/loss": float(loss.item()),
            "belief/own_nll": float(own_nll.item()),
            "belief/unif_nll": float(unif_nll.item()),
            "belief/nll_gain": float((unif_nll - own_nll).item()),
            "belief/cnt_ce": float(cnt_ce.item()),
            "belief/mae_model": float(mae_model.item()),
            "belief/mae_unif": float(mae_unif.item()),
        }
        return loss, metrics
