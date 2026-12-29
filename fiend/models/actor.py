from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fiend import ACTION_FEAT_DIM, STATE_FEAT_DIM, THERMO_DIM
from fiend.models.features import HISTORY_FEAT_DIM, ActionFeatureUnpacker, HistoryFeatureUnpacker
from fiend.models.ragged import (
    normalized_logical_marginal_entropy,
    segmented_log_softmax,
    segmented_sample,
)

_OPP_HANDS_DIM = 3 * THERMO_DIM  # 324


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


class TransformerHistoryBlock(nn.Module):
    """Pre-LN Transformer block using PyTorch SDPA (100% TensorCore & torch.compile friendly)."""

    def __init__(self, dim: int, num_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * ffn_mult)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim * ffn_mult, dim)

        # Small residual branch init for stable early-stage PPO training
        nn.init.orthogonal_(self.out_proj.weight, gain=0.2)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.2)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], attn_mask: [B, 1, 1, T] bool (True = keep/attend)
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out_proj(attn_out)

        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class HistoryEncoder(nn.Module):
    """Aggregates compact 22B right-aligned history window via GRU or Pre-LN Transformer.

    Supports:
      - arch='gru' (num_layers=1 or 2): 100% state_dict-compatible with v1 checkpoints when num_layers=1.
      - arch='transformer' (num_layers=2, num_heads=4): Parallel SDPA over right-aligned past moves
        with exact relative-recency positional embeddings and [CLS] attention pooling.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        arch: str = "gru",
        num_layers: int = 1,
        num_heads: int = 4,
        max_history_window: int = 64,
        slice_window: Optional[int] = None,
    ) -> None:
        super().__init__()
        if arch not in ("gru", "transformer"):
            raise ValueError(f"Unsupported history arch: {arch!r} (expected 'gru' or 'transformer')")
        self.hidden_dim = hidden_dim
        self.arch = arch
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_history_window = max_history_window
        self.slice_window = slice_window

        self.unpacker = HistoryFeatureUnpacker()
        self.proj = nn.Sequential(
            nn.Linear(HISTORY_FEAT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        if arch == "gru":
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        else:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.pos_emb = nn.Parameter(torch.randn(1, max_history_window, hidden_dim) * 0.02)
            self.blocks = nn.ModuleList(
                [TransformerHistoryBlock(hidden_dim, num_heads=num_heads, ffn_mult=2) for _ in range(num_layers)]
            )
            self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, history_raw: torch.Tensor, history_lens: torch.Tensor) -> torch.Tensor:
        # history_raw: [B, L, 22] uint8 (right-aligned); history_lens: [B] int32
        B, L, _ = history_raw.shape
        out_dtype = self.proj[0].weight.dtype
        if L == 0:
            return torch.zeros((B, self.hidden_dim), dtype=out_dtype, device=history_raw.device)

        # Optional tail slicing for backward compatibility (e.g. v1 L=24 models running inside L=64 VecEnv)
        cap = self.slice_window
        if self.arch == "transformer":
            cap = self.max_history_window if cap is None else min(cap, self.max_history_window)
        if cap is not None and L > cap:
            history_raw = history_raw[:, -cap:, :]
            L = cap

        x = self.unpacker(history_raw, dtype=out_dtype)
        x = self.proj(x)

        if self.arch == "gru":
            _, h_n = self.gru(x)  # [num_layers, B, H]
            h = h_n[-1]           # [B, H]
            has_hist = (history_lens > 0).to(h.dtype).unsqueeze(-1)
            return h * has_hist

        # Transformer: exact recency positional embedding (right-aligned: index L-1 is newest move)
        x = x + self.pos_emb[:, -L:, :].to(x.dtype)
        cls = self.cls_token.to(x.dtype).expand(B, 1, -1)
        seq = torch.cat([cls, x], dim=1)  # [B, L+1, H]

        # Key padding mask: CLS token is always True so softmax never sees an all-False row
        valid_tok = history_raw[..., 0] != 0  # [B, L] bool
        cls_keep = torch.ones((B, 1), dtype=torch.bool, device=history_raw.device)
        attn_mask = torch.cat([cls_keep, valid_tok], dim=1).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L+1]

        for blk in self.blocks:
            seq = blk(seq, attn_mask)
        h = self.out_norm(seq[:, 0, :])  # [B, H]
        has_hist = (history_lens > 0).to(h.dtype).unsqueeze(-1)
        return h * has_hist


class SeatActor(nn.Module):
    """Split-Encoder policy network for one relative seat (Landlord / Down / Across / Up).

    Architecture:
      - StateBackbone (runs once per env): HistoryEncoder(GRU/Transformer) + ResMLP -> z_s [B, embed_dim]
      - ActionHead (runs over ragged N actions): GPU 20B unpacker -> 2-layer MLP -> z_a [N, embed_dim]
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
        history_arch: str = "gru",
        history_layers: int = 1,
        history_heads: int = 4,
        max_history_window: int = 64,
        history_slice_window: Optional[int] = None,
        use_aux_belief: bool = False,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_aux_belief = use_aux_belief
        self.model_config: Dict[str, Any] = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "hist_dim": hist_dim,
            "backbone_dim": backbone_dim,
            "embed_dim": embed_dim,
            "num_res_blocks": num_res_blocks,
            "history_arch": history_arch,
            "history_layers": history_layers,
            "history_heads": history_heads,
            "max_history_window": max_history_window,
            "history_slice_window": history_slice_window,
            "use_aux_belief": use_aux_belief,
        }

        self.history_encoder = HistoryEncoder(
            hidden_dim=hist_dim,
            arch=history_arch,
            num_layers=history_layers,
            num_heads=history_heads,
            max_history_window=max_history_window,
            slice_window=history_slice_window,
        )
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

        # Optional KataGo-style Auxiliary Belief Heads (training-only, 0 ms inference overhead)
        if use_aux_belief:
            self.aux_norm = nn.LayerNorm(backbone_dim)
            self.aux_own_head = nn.Linear(backbone_dim, 15 * 3)
            self.aux_bomb_head = nn.Linear(backbone_dim, 3 * 13)
            nn.init.orthogonal_(self.aux_own_head.weight, gain=0.1)
            nn.init.zeros_(self.aux_own_head.bias)
            nn.init.orthogonal_(self.aux_bomb_head.weight, gain=0.1)
            nn.init.constant_(self.aux_bomb_head.bias, -2.5)  # ~7% initial bomb prior

    def encode_backbone(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> torch.Tensor:
        if state_feats.shape[-1] > self.state_dim:
            state_feats = state_feats[..., : self.state_dim]
        h_hist = self.history_encoder(history_raw, history_lens)
        x = torch.cat([state_feats.to(h_hist.dtype), h_hist], dim=-1)
        x = self.state_in(x)
        for blk in self.res_blocks:
            x = blk(x)
        return x  # [B, backbone_dim]

    def encode_state(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
    ) -> torch.Tensor:
        return self.state_out(self.encode_backbone(state_feats, history_raw, history_lens))  # [B, embed_dim]

    @torch.no_grad()
    def predict_aux_ownership_probs(self, backbone_h: torch.Tensor) -> torch.Tensor:
        """Predict [B, 15, 3] float32 opponent ownership probabilities from precomputed backbone_h."""
        assert self.use_aux_belief, "predict_aux_ownership_probs requires use_aux_belief=True"
        h = self.aux_norm(backbone_h)
        own_logits = self.aux_own_head(h).view(-1, 15, 3).to(torch.float32)
        return F.softmax(own_logits, dim=-1)

    @torch.no_grad()
    def predict_aux_belief_full(
        self,
        backbone_h: torch.Tensor,
        bomb_pos_weight: float = 6.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict (ownership_probs [B, 15, 3], calibrated bomb_probs [B, 3, 13]) from precomputed backbone_h.

        Applies exact Bayes log-odds de-biasing (-ln(pos_weight)) because aux_bomb_head is trained
        with BCEWithLogitsLoss(pos_weight=bomb_pos_weight).
        """
        assert self.use_aux_belief, "predict_aux_belief_full requires use_aux_belief=True"
        h = self.aux_norm(backbone_h)
        own_probs = F.softmax(self.aux_own_head(h).view(-1, 15, 3).to(torch.float32), dim=-1)
        bomb_logits = self.aux_bomb_head(h).view(-1, 3, 13).to(torch.float32)
        if bomb_pos_weight > 1.0:
            bomb_logits = bomb_logits - math.log(float(bomb_pos_weight))
        bomb_probs = torch.sigmoid(bomb_logits)
        return own_probs, bomb_probs

    def forward_with_backbone(
        self,
        state_feats: torch.Tensor,
        history_raw: torch.Tensor,
        history_lens: torch.Tensor,
        raw_actions: torch.Tensor,
        hands: torch.Tensor,
        env_ids: torch.Tensor,
        action_group_counts: torch.Tensor,
        prior_tau: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-pass policy logits + shared backbone hidden state [B, backbone_dim]."""
        backbone_h = self.encode_backbone(state_feats, history_raw, history_lens)
        z_s = self.state_out(backbone_h)
        logits = self.score_actions(z_s, raw_actions, hands, env_ids, action_group_counts, prior_tau=prior_tau)
        return logits, backbone_h

    def compute_aux_belief_loss(
        self,
        backbone_h: torch.Tensor,
        oracle_feats: torch.Tensor,
        bomb_loss_weight: float = 0.5,
        bomb_pos_weight: float = 6.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute KataGo-style auxiliary opponent ownership NLL + bomb BCE directly from backbone_h."""
        assert self.use_aux_belief, "compute_aux_belief_loss requires use_aux_belief=True"
        h = self.aux_norm(backbone_h)
        own_logits = self.aux_own_head(h).view(-1, 15, 3).to(torch.float32)
        bomb_logits = self.aux_bomb_head(h).view(-1, 3, 13).to(torch.float32)

        # Decode ground-truth opponent hands [B, 3, 15] from last 324 columns of oracle_feats
        opp_thermo = oracle_feats[:, -_OPP_HANDS_DIM:].view(-1, 3, 108)
        nat = opp_thermo[:, :, :104].view(-1, 3, 13, 8).sum(dim=-1)
        sj = opp_thermo[:, :, 104:106].sum(dim=-1, keepdim=True)
        bj = opp_thermo[:, :, 106:108].sum(dim=-1, keepdim=True)
        true_opp = torch.cat([nat, sj, bj], dim=-1).round().to(torch.float32)  # [B, 3, 15]

        # 1. Card-weighted Multinomial Ownership NLL
        log_q = F.log_softmax(own_logits, dim=-1)  # [B, 15, 3]
        y_brj = true_opp.permute(0, 2, 1)          # [B, 15, 3]
        total_unseen = y_brj.sum().clamp(min=1.0)
        own_nll = -(y_brj * log_q).sum() / total_unseen

        # 2. Sparse 4+ Bomb Binary Cross-Entropy (pos_weight balances ~3-4% positive rate)
        true_bomb = (true_opp[:, :, :13] >= 4.0).to(torch.float32)
        pw = torch.tensor(bomb_pos_weight, dtype=torch.float32, device=bomb_logits.device)
        bomb_bce = F.binary_cross_entropy_with_logits(bomb_logits, true_bomb, pos_weight=pw)

        aux_loss = own_nll + bomb_loss_weight * bomb_bce

        with torch.no_grad():
            rem_bj = true_opp.sum(dim=-1)  # [B, 3]
            unif_q = (rem_bj / rem_bj.sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-6)
            unif_nll = -(y_brj * torch.log(unif_q).unsqueeze(1)).sum() / total_unseen

            pred_b = torch.sigmoid(bomb_logits) >= 0.5
            true_b = true_bomb >= 0.5
            tp = float((pred_b & true_b).sum().item())
            fp = float((pred_b & (~true_b)).sum().item())
            fn = float(((~pred_b) & true_b).sum().item())
            prec = tp / max(1.0, tp + fp)
            rec = tp / max(1.0, tp + fn)
            f1 = 2.0 * prec * rec / max(1e-8, prec + rec)

        return aux_loss, {
            "aux_own_nll": float(own_nll.item()),
            "aux_nll_gain": float((unif_nll - own_nll).item()),
            "aux_bomb_bce": float(bomb_bce.item()),
            "aux_bomb_f1": f1,
        }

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

    def evaluate_actions_with_aux(
        self,
        state_feats: torch.Tensor,
        oracle_feats: torch.Tensor,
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Single-pass PPO + Auxiliary Belief evaluation sharing `encode_backbone`."""
        B = state_feats.shape[0]
        backbone_h = self.encode_backbone(state_feats, history_raw, history_lens)
        z_s = self.state_out(backbone_h)
        eff_logits = self.score_actions(z_s, raw_actions, hands, env_ids, action_group_counts, prior_tau=prior_tau)
        log_probs, probs = segmented_log_softmax(eff_logits, env_ids, B)
        chosen_global = offsets[:-1].to(torch.long) + chosen_local.to(torch.long)
        chosen_lp = log_probs[chosen_global]
        norm_ent = normalized_logical_marginal_entropy(
            probs, logic_group_ids, group_env_ids, num_logic_groups
        )
        aux_loss, aux_m = self.compute_aux_belief_loss(backbone_h, oracle_feats)
        return chosen_lp, norm_ent, aux_loss, aux_m
