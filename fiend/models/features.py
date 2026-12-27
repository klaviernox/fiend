from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fiend import ACTION_FEAT_DIM, MoveType

HISTORY_FEAT_DIM = 128  # 108 (phys thermo) + 4 (rel seat) + 10 (move type) + 6 (scalars)


class ActionFeatureUnpacker(nn.Module):
    """GPU-native unpacker from compact 20-byte raw_actions to 236-dim action_feats.

    Matches C++ `unpack_action_feature_cpu` exactly in fp32 (and supports bf16 output).
    Byte layout of `raw_actions` [N, 20] (uint8):
      0..14 : phys[0..14] (13 natural ranks + SJ + BJ)
      15    : total card count
      16    : MoveType (0..9)
      17    : rank (0..14)
      18    : length (0..13)
      19    : pad = voluntary_wild e (0..4)
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("_thresh8", torch.arange(8, dtype=torch.uint8).view(1, 1, 8), persistent=False)
        self.register_buffer("_thresh2", torch.arange(2, dtype=torch.uint8).view(1, 1, 2), persistent=False)

    def _cards_to_thermo(self, counts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Convert [..., 15] uint8 card counts to [..., 108] Thermometer tensor."""
        nat = counts[..., :13].unsqueeze(-1) > self._thresh8.view(*([1] * (counts.ndim - 1)), 1, 8)
        jok = counts[..., 13:15].unsqueeze(-1) > self._thresh2.view(*([1] * (counts.ndim - 1)), 1, 2)
        nat_flat = nat.reshape(*counts.shape[:-1], 104)
        jok_flat = jok.reshape(*counts.shape[:-1], 4)
        return torch.cat([nat_flat, jok_flat], dim=-1).to(dtype)

    def forward(
        self,
        raw_actions: torch.Tensor,
        hands: torch.Tensor,
        env_ids: torch.Tensor,
        action_group_counts: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Unpack [N, 20] uint8 raw_actions -> [N, 236] feature tensor."""
        n = raw_actions.shape[0]
        if n == 0:
            return torch.empty((0, ACTION_FEAT_DIM), dtype=dtype, device=raw_actions.device)

        phys = raw_actions[:, :15]  # [N, 15] uint8
        total = raw_actions[:, 15].to(torch.float32)
        mtype = raw_actions[:, 16].to(torch.long)
        rank = raw_actions[:, 17].to(torch.float32)
        length = raw_actions[:, 18].to(torch.float32)
        vol_e = raw_actions[:, 19].to(torch.float32)

        post_hand = hands[env_ids.to(torch.long)] - phys  # [N, 15] uint8 (guaranteed >= 0)

        phys_thermo = self._cards_to_thermo(phys, dtype)
        post_thermo = self._cards_to_thermo(post_hand, dtype)
        type_onehot = F.one_hot(mtype, num_classes=10).to(dtype)

        wild_used = (phys[:, 13] + phys[:, 14]).to(torch.float32)
        is_bomb = mtype == int(MoveType.BOMB)
        is_jb = mtype == int(MoveType.JOKER_BOMB)
        gc = action_group_counts.to(torch.float32).clamp_(min=1.0)

        scalars = torch.stack(
            [
                total / 33.0,
                wild_used / 4.0,
                vol_e / 4.0,
                (vol_e > 0).to(torch.float32),
                rank / 14.0,
                length / 13.0,
                (is_bomb & (wild_used == 0)).to(torch.float32),
                (is_bomb & (wild_used > 0)).to(torch.float32),
                is_jb.to(torch.float32),
                torch.log(gc) / 10.0,
            ],
            dim=-1,
        ).to(dtype)

        return torch.cat([phys_thermo, post_thermo, type_onehot, scalars], dim=-1)


class HistoryFeatureUnpacker(nn.Module):
    """GPU-native unpacker from compact [B, L, 22] uint8 history_raw to [B, L, 128] features.

    Byte layout per step (22 bytes):
      0     : valid (0 or 1)
      1     : rel_player (0..3)
      2..16 : phys[0..14]
      17    : total
      18    : MoveType (0..9)
      19    : rank (0..14)
      20    : length (0..13)
      21    : pad = voluntary_wild e (0..4)
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("_thresh8", torch.arange(8, dtype=torch.uint8).view(1, 1, 1, 8), persistent=False)
        self.register_buffer("_thresh2", torch.arange(2, dtype=torch.uint8).view(1, 1, 1, 2), persistent=False)

    def forward(self, history_raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        valid = history_raw[..., 0:1].to(dtype)  # [B, L, 1]
        rel_player = history_raw[..., 1].to(torch.long)
        phys = history_raw[..., 2:17]  # [B, L, 15]
        total = history_raw[..., 17].to(torch.float32)
        mtype = history_raw[..., 18].to(torch.long)
        rank = history_raw[..., 19].to(torch.float32)
        length = history_raw[..., 20].to(torch.float32)
        vol_e = history_raw[..., 21].to(torch.float32)

        nat = (phys[..., :13].unsqueeze(-1) > self._thresh8).reshape(*phys.shape[:-1], 104)
        jok = (phys[..., 13:15].unsqueeze(-1) > self._thresh2).reshape(*phys.shape[:-1], 4)
        phys_thermo = torch.cat([nat, jok], dim=-1).to(dtype)

        seat_oh = F.one_hot(rel_player, num_classes=4).to(dtype)
        type_oh = F.one_hot(mtype, num_classes=10).to(dtype)

        wild_used = (phys[..., 13] + phys[..., 14]).to(torch.float32)
        scalars = torch.stack(
            [
                valid.squeeze(-1).to(torch.float32),
                total / 33.0,
                wild_used / 4.0,
                vol_e / 4.0,
                rank / 14.0,
                length / 13.0,
            ],
            dim=-1,
        ).to(dtype)

        feats = torch.cat([phys_thermo, seat_oh, type_oh, scalars], dim=-1)
        # Zero out padding steps completely
        return feats * valid
