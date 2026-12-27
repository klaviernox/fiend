from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fiend.models.actor import SeatActor
from fiend.models.features import ActionFeatureUnpacker, HistoryFeatureUnpacker


def _b_linear(x: torch.Tensor, w_t: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched 4-seat linear: x [4, K, in] @ w_t [4, in, out] + b [4, 1, out]."""
    return torch.bmm(x, w_t.to(x.dtype)) + b.to(x.dtype).unsqueeze(1)


def _b_ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Batched 4-seat LayerNorm: x [4, K, D], w/b [4, D] (preserves x.dtype for BF16 TensorCore bmm)."""
    y = F.layer_norm(x, (x.shape[-1],), weight=None, bias=None, eps=eps)
    return (y * w.to(y.dtype).unsqueeze(1) + b.to(y.dtype).unsqueeze(1)).to(x.dtype)


class Batched4SeatActor(nn.Module):
    """Fused 4-seat parallel evaluator mathematically identical to running 4 SeatActors sequentially.

    Eliminates per-seat eager Python dispatch & hidden `torch.nonzero` CUDA syncs during multi-world
    search rollouts by:
      1. Unpacking history & action features ONCE across all M worlds / N actions.
      2. Running all 4 seats' StateBackbone and ActionHead in single [4, *, *] cuBLAS bmm calls.
      3. Computing seat bucketing bounds purely from CPU `offsets` / `relative_seats` (zero GPU sync).
    """

    def __init__(self, actors: List[SeatActor]) -> None:
        super().__init__()
        assert len(actors) == 4
        raw_actors = [getattr(a, "_orig_mod", a) for a in actors]
        ref = raw_actors[0]

        self.state_dim = ref.state_dim
        self.action_dim = ref.action_dim
        self.hist_dim = ref.history_encoder.hidden_dim
        self.history_arch = ref.history_encoder.arch
        self.history_layers = ref.history_encoder.num_layers
        self.history_heads = ref.history_encoder.num_heads
        self.max_history_window = ref.history_encoder.max_history_window
        self.history_slice_window = ref.history_encoder.slice_window
        self.num_res_blocks = len(ref.res_blocks)

        self.hist_unpacker = HistoryFeatureUnpacker()
        self.act_unpacker = ActionFeatureUnpacker()

        def stack_lin(mods: List[nn.Linear]):
            # Transpose to [4, in, out] contiguous for direct torch.bmm
            w_t = torch.stack([m.weight.detach().transpose(0, 1).contiguous() for m in mods], dim=0)
            b = torch.stack([m.bias.detach().clone() for m in mods], dim=0)
            return w_t, b

        def stack_ln(mods: List[nn.LayerNorm]):
            w = torch.stack([m.weight.detach().clone() for m in mods], dim=0)
            b = torch.stack([m.bias.detach().clone() for m in mods], dim=0)
            return w, b

        # 1. HistoryEncoder weights
        w, b = stack_lin([a.history_encoder.proj[0] for a in raw_actors])
        self.register_buffer("hp_w", w)
        self.register_buffer("hp_b", b)
        w, b = stack_ln([a.history_encoder.proj[1] for a in raw_actors])
        self.register_buffer("hp_ln_w", w)
        self.register_buffer("hp_ln_b", b)

        if self.history_arch == "gru":
            # Deep-copy the 4 cuDNN GRU modules so dtype casts never mutate the caller's SeatActors
            self.grus = nn.ModuleList([copy.deepcopy(a.history_encoder.gru) for a in raw_actors])
        else:
            self.register_buffer(
                "tf_cls",
                torch.stack([a.history_encoder.cls_token.detach().squeeze(0) for a in raw_actors], dim=0),
            )  # [4, 1, H]
            self.register_buffer(
                "tf_pos",
                torch.stack([a.history_encoder.pos_emb.detach().squeeze(0) for a in raw_actors], dim=0),
            )  # [4, max_L, H]
            w, b = stack_ln([a.history_encoder.out_norm for a in raw_actors])
            self.register_buffer("tf_out_ln_w", w)
            self.register_buffer("tf_out_ln_b", b)

            for li in range(self.history_layers):
                blks = [a.history_encoder.blocks[li] for a in raw_actors]
                for prefix, fn, getter in [
                    ("n1", stack_ln, lambda blk: blk.norm1),
                    ("qkv", stack_lin, lambda blk: blk.qkv),
                    ("out", stack_lin, lambda blk: blk.out_proj),
                    ("n2", stack_ln, lambda blk: blk.norm2),
                    ("fc1", stack_lin, lambda blk: blk.fc1),
                    ("fc2", stack_lin, lambda blk: blk.fc2),
                ]:
                    tw, tb = fn([getter(blk) for blk in blks])
                    self.register_buffer(f"tf_{li}_{prefix}_w", tw)
                    self.register_buffer(f"tf_{li}_{prefix}_b", tb)

        # 2. StateBackbone weights
        w, b = stack_lin([a.state_in[0] for a in raw_actors])
        self.register_buffer("si_w", w)
        self.register_buffer("si_b", b)
        w, b = stack_ln([a.state_in[1] for a in raw_actors])
        self.register_buffer("si_ln_w", w)
        self.register_buffer("si_ln_b", b)

        for bi in range(self.num_res_blocks):
            blks = [a.res_blocks[bi] for a in raw_actors]
            for prefix, fn, getter in [
                ("ln", stack_ln, lambda blk: blk.norm),
                ("fc1", stack_lin, lambda blk: blk.fc1),
                ("fc2", stack_lin, lambda blk: blk.fc2),
            ]:
                tw, tb = fn([getter(blk) for blk in blks])
                self.register_buffer(f"rb_{bi}_{prefix}_w", tw)
                self.register_buffer(f"rb_{bi}_{prefix}_b", tb)

        w, b = stack_ln([a.state_out[0] for a in raw_actors])
        self.register_buffer("so_ln0_w", w)
        self.register_buffer("so_ln0_b", b)
        w, b = stack_lin([a.state_out[1] for a in raw_actors])
        self.register_buffer("so_w", w)
        self.register_buffer("so_b", b)
        w, b = stack_ln([a.state_out[2] for a in raw_actors])
        self.register_buffer("so_ln1_w", w)
        self.register_buffer("so_ln1_b", b)

        # 3. ActionHead weights
        w, b = stack_lin([a.action_proj[0] for a in raw_actors])
        self.register_buffer("ap0_w", w)
        self.register_buffer("ap0_b", b)
        w, b = stack_ln([a.action_proj[1] for a in raw_actors])
        self.register_buffer("ap0_ln_w", w)
        self.register_buffer("ap0_ln_b", b)
        w, b = stack_lin([a.action_proj[3] for a in raw_actors])
        self.register_buffer("ap1_w", w)
        self.register_buffer("ap1_b", b)
        w, b = stack_ln([a.action_proj[4] for a in raw_actors])
        self.register_buffer("ap1_ln_w", w)
        self.register_buffer("ap1_ln_b", b)

        w, b = stack_lin([a.score_head[0] for a in raw_actors])
        self.register_buffer("sh0_w", w)
        self.register_buffer("sh0_b", b)
        w, b = stack_ln([a.score_head[1] for a in raw_actors])
        self.register_buffer("sh0_ln_w", w)
        self.register_buffer("sh0_ln_b", b)
        w, b = stack_lin([a.score_head[3] for a in raw_actors])
        self.register_buffer("sh1_w", w)
        self.register_buffer("sh1_b", b)

    @torch.no_grad()
    def forward_all(
        self,
        state_feats: torch.Tensor,          # [M, D_s]
        history_raw: torch.Tensor,          # [M, L, 22] uint8
        history_lens: torch.Tensor,         # [M] int32
        hands: torch.Tensor,                # [M, 15] uint8
        raw_actions: torch.Tensor,          # [N, 20] uint8
        env_ids: torch.Tensor,              # [N] int64
        action_group_counts: torch.Tensor,  # [N] int32
        rel_seats_np: np.ndarray,           # [M] int8/int64 on CPU
        active_mask_np: np.ndarray,         # [M] bool on CPU
        offsets_np: np.ndarray,             # [M+1] int32/int64 on CPU
        prior_tau: float = 0.0,
    ) -> torch.Tensor:
        """Compute [N] float32 logits for ALL active worlds across all 4 seats in one fused pass."""
        device = state_feats.device
        M = state_feats.shape[0]
        N = raw_actions.shape[0]
        if N == 0:
            return torch.empty((0,), dtype=torch.float32, device=device)

        dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else torch.float32
        )

        # CPU seat bucketing metadata (takes < 0.04 ms, eliminates all GPU->CPU syncs!)
        lens_np = offsets_np[1:] - offsets_np[:-1]
        seat_env_lists = []
        seat_env_counts = [0, 0, 0, 0]
        seat_act_counts = [0, 0, 0, 0]
        for s in range(4):
            idx = np.flatnonzero(active_mask_np & (rel_seats_np == s))
            seat_env_lists.append(idx)
            seat_env_counts[s] = len(idx)
            if len(idx) > 0:
                seat_act_counts[s] = int(lens_np[idx].sum())

        m_max = max(seat_env_counts)
        n_max = max(seat_act_counts)
        if m_max == 0 or n_max == 0:
            return torch.zeros((N,), dtype=torch.float32, device=device)

        # Build [4, m_max] index matrix on CPU (padded with 0) and transfer once
        env_idx_4 = np.zeros((4, m_max), dtype=np.int64)
        for s in range(4):
            c = seat_env_counts[s]
            if c > 0:
                env_idx_4[s, :c] = seat_env_lists[s]
        env_idx_gpu = torch.from_numpy(env_idx_4).to(device, non_blocking=True)  # [4, m_max]

        # 1. History encoding across all 4 seats
        if state_feats.shape[-1] > self.state_dim:
            state_feats = state_feats[..., : self.state_dim]

        L = history_raw.shape[1]
        cap = self.history_slice_window
        if self.history_arch == "transformer":
            cap = self.max_history_window if cap is None else min(cap, self.max_history_window)
        if cap is not None and L > cap:
            history_raw = history_raw[:, -cap:, :]
            L = cap

        if L == 0:
            h_hist_4 = torch.zeros((4, m_max, self.hist_dim), dtype=dtype, device=device)
        else:
            # Unpack all M histories ONCE, gather [4, m_max, L, 128], then batched proj
            h_unp = self.hist_unpacker(history_raw, dtype=dtype)  # [M, L, 128]
            h_4 = h_unp[env_idx_gpu]                              # [4, m_max, L, 128]
            h_flat = h_4.reshape(4, m_max * L, -1)
            h_proj = F.silu(_b_ln(_b_linear(h_flat, self.hp_w, self.hp_b), self.hp_ln_w, self.hp_ln_b))
            h_proj = h_proj.view(4, m_max, L, self.hist_dim)

            if self.history_arch == "gru":
                h_hist_4 = torch.zeros((4, m_max, self.hist_dim), dtype=dtype, device=device)
                for s in range(4):
                    c = seat_env_counts[s]
                    if c > 0:
                        _, hn = self.grus[s](h_proj[s, :c])  # [layers, c, H]
                        h_hist_4[s, :c] = hn[-1].to(dtype)
            else:
                # 100% batched 4-seat Pre-LN Transformer!
                seq = h_proj + self.tf_pos[:, -L:, :].to(dtype).unsqueeze(1)  # [4, m_max, L, H]
                cls = self.tf_cls.to(dtype).unsqueeze(1).expand(4, m_max, 1, self.hist_dim)
                seq = torch.cat([cls, seq], dim=2)  # [4, m_max, T, H], T = L + 1
                T = L + 1

                valid_tok = history_raw[..., 0][env_idx_gpu] != 0  # [4, m_max, L]
                cls_keep = torch.ones((4, m_max, 1), dtype=torch.bool, device=device)
                attn_mask = torch.cat([cls_keep, valid_tok], dim=2).reshape(4 * m_max, 1, 1, T)

                hd = self.hist_dim // self.history_heads
                for li in range(self.history_layers):
                    s_flat = seq.view(4, m_max * T, self.hist_dim)
                    h_n1 = _b_ln(s_flat, getattr(self, f"tf_{li}_n1_w"), getattr(self, f"tf_{li}_n1_b"))
                    qkv = _b_linear(h_n1, getattr(self, f"tf_{li}_qkv_w"), getattr(self, f"tf_{li}_qkv_b"))
                    qkv = qkv.view(4 * m_max, T, 3, self.history_heads, hd)
                    q, k, v = qkv.unbind(dim=2)
                    attn_out = F.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask
                    )
                    attn_out = attn_out.transpose(1, 2).contiguous().view(4, m_max * T, self.hist_dim)
                    s_flat = s_flat + _b_linear(attn_out, getattr(self, f"tf_{li}_out_w"), getattr(self, f"tf_{li}_out_b"))

                    h_n2 = _b_ln(s_flat, getattr(self, f"tf_{li}_n2_w"), getattr(self, f"tf_{li}_n2_b"))
                    ffn = _b_linear(
                        F.silu(_b_linear(h_n2, getattr(self, f"tf_{li}_fc1_w"), getattr(self, f"tf_{li}_fc1_b"))),
                        getattr(self, f"tf_{li}_fc2_w"),
                        getattr(self, f"tf_{li}_fc2_b"),
                    )
                    seq = (s_flat + ffn).view(4, m_max, T, self.hist_dim)

                h_hist_4 = _b_ln(seq[:, :, 0, :], self.tf_out_ln_w, self.tf_out_ln_b)

            has_hist_4 = (history_lens[env_idx_gpu] > 0).to(dtype).unsqueeze(-1)
            h_hist_4 = h_hist_4 * has_hist_4

        # 2. Batched 4-seat StateBackbone -> z_s_all [M, embed_dim]
        sf_4 = state_feats[env_idx_gpu].to(dtype)  # [4, m_max, state_dim]
        x = torch.cat([sf_4, h_hist_4], dim=-1)
        x = F.silu(_b_ln(_b_linear(x, self.si_w, self.si_b), self.si_ln_w, self.si_ln_b))
        for bi in range(self.num_res_blocks):
            h = _b_ln(x, getattr(self, f"rb_{bi}_ln_w"), getattr(self, f"rb_{bi}_ln_b"))
            h = F.silu(_b_linear(h, getattr(self, f"rb_{bi}_fc1_w"), getattr(self, f"rb_{bi}_fc1_b")))
            h = _b_linear(h, getattr(self, f"rb_{bi}_fc2_w"), getattr(self, f"rb_{bi}_fc2_b"))
            x = x + h
        z_s_4 = F.silu(
            _b_ln(
                _b_linear(_b_ln(x, self.so_ln0_w, self.so_ln0_b), self.so_w, self.so_b),
                self.so_ln1_w,
                self.so_ln1_b,
            )
        )  # [4, m_max, embed_dim]

        embed_dim = z_s_4.shape[-1]
        z_s_all = torch.empty((M, embed_dim), dtype=dtype, device=device)
        for s in range(4):
            c = seat_env_counts[s]
            if c > 0:
                z_s_all[env_idx_gpu[s, :c]] = z_s_4[s, :c]

        # 3. Single ActionFeatureUnpacker + Batched 4-seat ActionHead (zero GPU sync!)
        a_feat_all = self.act_unpacker(raw_actions, hands, env_ids, action_group_counts, dtype=dtype)  # [N, 236]
        zs_exp_all = z_s_all[env_ids]  # [N, embed_dim]

        # Fast path: only 1 seat active (common on ply 0 and ply 1!) -> zero sort/pad overhead!
        active_seats = [s for s in range(4) if seat_act_counts[s] > 0]
        if len(active_seats) == 1:
            s0 = active_seats[0]
            a_in = a_feat_all.unsqueeze(0)   # [1, N, 236]
            zs_in = zs_exp_all.unsqueeze(0)  # [1, N, E]
            z_a = F.silu(_b_ln(_b_linear(a_in, self.ap0_w[s0 : s0 + 1], self.ap0_b[s0 : s0 + 1]), self.ap0_ln_w[s0 : s0 + 1], self.ap0_ln_b[s0 : s0 + 1]))
            z_a = F.silu(_b_ln(_b_linear(z_a, self.ap1_w[s0 : s0 + 1], self.ap1_b[s0 : s0 + 1]), self.ap1_ln_w[s0 : s0 + 1], self.ap1_ln_b[s0 : s0 + 1]))
            fused = torch.cat([zs_in * z_a, z_a], dim=-1)
            h_sc = F.silu(_b_ln(_b_linear(fused, self.sh0_w[s0 : s0 + 1], self.sh0_b[s0 : s0 + 1]), self.sh0_ln_w[s0 : s0 + 1], self.sh0_ln_b[s0 : s0 + 1]))
            raw_logits = _b_linear(h_sc, self.sh1_w[s0 : s0 + 1], self.sh1_b[s0 : s0 + 1]).squeeze(0).squeeze(-1).to(torch.float32)
        else:
            # Group actions by seat on GPU via pure radix argsort (zero GPU->CPU sync; bounds known from CPU!)
            rel_seats_gpu = torch.from_numpy(rel_seats_np.astype(np.int64, copy=False)).to(device, non_blocking=True)
            act_seats = rel_seats_gpu[env_ids]  # [N] in 0..3
            order = torch.argsort(act_seats, stable=True)

            a_sorted = a_feat_all[order]
            zs_sorted = zs_exp_all[order]

            a_pad = torch.zeros((4, n_max, self.action_dim), dtype=dtype, device=device)
            zs_pad = torch.zeros((4, n_max, embed_dim), dtype=dtype, device=device)
            cur = 0
            spans = []
            for s in range(4):
                ns = seat_act_counts[s]
                spans.append((cur, cur + ns))
                if ns > 0:
                    a_pad[s, :ns] = a_sorted[cur : cur + ns]
                    zs_pad[s, :ns] = zs_sorted[cur : cur + ns]
                cur += ns

            z_a = F.silu(_b_ln(_b_linear(a_pad, self.ap0_w, self.ap0_b), self.ap0_ln_w, self.ap0_ln_b))
            z_a = F.silu(_b_ln(_b_linear(z_a, self.ap1_w, self.ap1_b), self.ap1_ln_w, self.ap1_ln_b))
            fused = torch.cat([zs_pad * z_a, z_a], dim=-1)
            h_sc = F.silu(_b_ln(_b_linear(fused, self.sh0_w, self.sh0_b), self.sh0_ln_w, self.sh0_ln_b))
            logits_pad = _b_linear(h_sc, self.sh1_w, self.sh1_b).squeeze(-1).to(torch.float32)  # [4, n_max]

            raw_logits = torch.empty((N,), dtype=torch.float32, device=device)
            for s in range(4):
                c0, c1 = spans[s]
                ns = c1 - c0
                if ns > 0:
                    raw_logits[order[c0:c1]] = logits_pad[s, :ns]

        if prior_tau != 0.0:
            log_mult = torch.log(action_group_counts.to(torch.float32).clamp(min=1.0))
            return raw_logits - prior_tau * log_mult
        return raw_logits
