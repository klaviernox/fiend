from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from fiend.bots.heuristic_bot import BaseBot
from fiend.models.actor import SeatActor


def slice_ragged_obs_to_device(
    obs: Dict[str, np.ndarray],
    env_indices: np.ndarray,
    device: torch.device,
    include_groups: bool = False,
) -> Dict[str, torch.Tensor]:
    """Slice ragged VecEnv observation dict for a subset of env_indices and move to device."""
    m = len(env_indices)
    offsets_all = obs["offsets"]
    raw_all = obs["raw_actions"]
    gcnt_all = obs["action_group_counts"]

    lens = np.empty(m, dtype=np.int64)
    raw_slices = []
    gcnt_slices = []
    for j, env_i_np in enumerate(env_indices):
        env_i = int(env_i_np)
        a0 = int(offsets_all[env_i])
        a1 = int(offsets_all[env_i + 1])
        lens[j] = a1 - a0
        raw_slices.append(raw_all[a0:a1])
        gcnt_slices.append(gcnt_all[a0:a1])

    offsets = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    raw_cat = np.concatenate(raw_slices, axis=0) if raw_slices else np.empty((0, 20), dtype=np.uint8)
    gcnt_cat = np.concatenate(gcnt_slices, axis=0) if gcnt_slices else np.empty((0,), dtype=np.int32)
    env_ids = np.repeat(np.arange(m, dtype=np.int64), lens)

    out: Dict[str, torch.Tensor] = {
        "state_feats": torch.from_numpy(obs["state_feats"][env_indices]).to(device, non_blocking=True),
        "history_raw": torch.from_numpy(obs["history_raw"][env_indices]).to(device, non_blocking=True),
        "history_lens": torch.from_numpy(obs["history_lens"][env_indices]).to(device, non_blocking=True),
        "hands": torch.from_numpy(obs["hands"][env_indices]).to(device, non_blocking=True),
        "raw_actions": torch.from_numpy(raw_cat).to(device, non_blocking=True),
        "env_ids": torch.from_numpy(env_ids).to(device, non_blocking=True),
        "offsets": torch.from_numpy(offsets).to(device, non_blocking=True),
        "action_group_counts": torch.from_numpy(gcnt_cat).to(device, non_blocking=True),
    }

    if include_groups:
        gid_all = obs["logic_group_ids"]
        ngrp = obs["num_logic_groups"][env_indices].astype(np.int64, copy=False)
        g_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(ngrp, out=g_offsets[1:])
        gid_slices = []
        for j, env_i_np in enumerate(env_indices):
            env_i = int(env_i_np)
            a0 = int(offsets_all[env_i])
            a1 = int(offsets_all[env_i + 1])
            base_g = int(gid_all[a0]) if a1 > a0 else 0
            gid_slices.append((gid_all[a0:a1] - base_g) + g_offsets[j])
        gid_cat = np.concatenate(gid_slices, axis=0) if gid_slices else np.empty((0,), dtype=np.int64)
        group_env_ids = np.repeat(np.arange(m, dtype=np.int64), ngrp)
        out["logic_group_ids"] = torch.from_numpy(gid_cat.astype(np.int64, copy=False)).to(device, non_blocking=True)
        out["group_env_ids"] = torch.from_numpy(group_env_ids).to(device, non_blocking=True)
        out["num_logic_groups"] = torch.from_numpy(ngrp.astype(np.int32, copy=False)).to(device, non_blocking=True)

    return out


class NeuralPolicyBot(BaseBot):
    """Wraps 4 SeatActor networks for batched evaluation inside DuplicateEvaluator."""

    def __init__(
        self,
        actors: List[SeatActor],
        device: str | torch.device = "cuda",
        greedy: bool = True,
        prior_tau: float = 0.0,
        use_bf16: bool = True,
        name: str = "NeuralPolicyBot",
    ) -> None:
        assert len(actors) == 4, "NeuralPolicyBot requires exactly 4 SeatActor models"
        self.actors = actors
        self.device = torch.device(device)
        self.greedy = greedy
        self.prior_tau = prior_tau
        self.use_bf16 = use_bf16 and (self.device.type == "cuda")
        self.name = name

    @torch.no_grad()
    def select_actions(self, obs: Dict[str, np.ndarray], env_indices: np.ndarray) -> np.ndarray:
        out = np.zeros(len(env_indices), dtype=np.int32)
        if len(env_indices) == 0:
            return out

        rel_seats = obs["relative_seats"][env_indices]
        prev_modes = [a.training for a in self.actors]
        for a in self.actors:
            a.eval()

        try:
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                for seat in range(4):
                    local_mask = rel_seats == seat
                    if not np.any(local_mask):
                        continue
                    seat_envs = env_indices[local_mask]
                    batch = slice_ragged_obs_to_device(obs, seat_envs, self.device, include_groups=False)
                    chosen_local, _ = self.actors[seat].act(
                        state_feats=batch["state_feats"],
                        history_raw=batch["history_raw"],
                        history_lens=batch["history_lens"],
                        raw_actions=batch["raw_actions"],
                        hands=batch["hands"],
                        env_ids=batch["env_ids"],
                        offsets=batch["offsets"],
                        action_group_counts=batch["action_group_counts"],
                        prior_tau=self.prior_tau,
                        greedy=self.greedy,
                    )
                    out[local_mask] = chosen_local.cpu().numpy()
        finally:
            for a, m in zip(self.actors, prev_modes):
                a.train(m)

        return out
