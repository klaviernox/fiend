from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Deque, Dict, List, Optional

import numpy as np
import torch

if TYPE_CHECKING:
    from fiend.models.actor import SeatActor


@dataclass
class PoolSnapshot:
    step: int
    seat_state_dicts: List[Dict[str, torch.Tensor]]  # length 4 (CPU tensors)
    prior_tau: float = 0.0


class HistoricalOpponentPool:
    """Manages historical 4-seat Actor snapshots for 80% latest / 20% historical self-play."""

    def __init__(
        self,
        max_size: int = 20,
        checkpoint_dir: Optional[str | Path] = None,
        seed: int = 1234,
    ) -> None:
        self.max_size = max_size
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots: Deque[PoolSnapshot] = deque(maxlen=max_size)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.snapshots)

    def add_snapshot(
        self,
        step: int,
        actors: List[SeatActor],
        prior_tau: float = 0.0,
        critic_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        save_to_disk: bool = True,
    ) -> Optional[Path]:
        cpu_dicts = [
            {k: v.detach().cpu().clone() for k, v in getattr(actor, "_orig_mod", actor).state_dict().items()}
            for actor in actors
        ]
        tau_val = float(prior_tau)
        self.snapshots.append(PoolSnapshot(step=step, seat_state_dicts=cpu_dicts, prior_tau=tau_val))

        if save_to_disk and self.checkpoint_dir is not None:
            ckpt_path = self.checkpoint_dir / f"ckpt_step_{step:09d}.pt"
            payload = {
                "step": step,
                "prior_tau": tau_val,
                "actors": cpu_dicts,
            }
            if critic_state_dict is not None:
                payload["critic"] = {k: v.detach().cpu().clone() for k, v in critic_state_dict.items()}
            torch.save(payload, ckpt_path)
            return ckpt_path
        return None

    def sample_into(self, target_actors: List[SeatActor]) -> Optional[tuple[int, float]]:
        """Load a randomly sampled historical snapshot into `target_actors` (in eval mode).

        Returns `(snapshot_step, snapshot_prior_tau)` or `None` if pool is empty.
        """
        if not self.snapshots:
            return None
        idx = int(self.rng.integers(len(self.snapshots)))
        snap = self.snapshots[idx]
        for dst, sd in zip(target_actors, snap.seat_state_dicts):
            getattr(dst, "_orig_mod", dst).load_state_dict(sd, strict=False)
            dst.eval()
        return snap.step, snap.prior_tau

    def add_from_checkpoint_path(self, ckpt_path: str | Path) -> bool:
        """Pre-seed pool in memory from an existing saved checkpoint file (e.g. warm-start anchor)."""
        p = Path(ckpt_path)
        if not p.exists():
            return False
        payload = torch.load(p, map_location="cpu", weights_only=True)
        if "actors" not in payload or len(payload["actors"]) != 4:
            return False
        step = int(payload.get("total_decision_steps", payload.get("step", 0)))
        tau = float(payload.get("active_prior_tau", payload.get("prior_tau", 0.0)))
        cpu_dicts = [{k: v.detach().cpu().clone() for k, v in sd.items()} for sd in payload["actors"]]
        self.snapshots.append(PoolSnapshot(step=step, seat_state_dicts=cpu_dicts, prior_tau=tau))
        return True

    def reload_from_dir(self, max_step: Optional[int] = None) -> int:
        """Reload up to `max_size` historical snapshots (<= max_step) from `checkpoint_dir`."""
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            return 0

        candidates: List[tuple[int, Path]] = []
        for p in sorted(self.checkpoint_dir.glob("ckpt_step_*.pt")):
            stem = p.stem  # e.g. ckpt_step_000170000
            parts = stem.split("_")
            try:
                st_val = int(parts[-1])
            except ValueError:
                continue
            if max_step is not None and st_val > max_step:
                continue
            candidates.append((st_val, p))

        candidates.sort(key=lambda x: x[0])
        if self.max_size > 0:
            candidates = candidates[-self.max_size :]

        self.snapshots.clear()
        for st_val, p in candidates:
            payload = torch.load(p, map_location="cpu", weights_only=True)
            step_loaded = int(payload.get("step", st_val))
            tau_loaded = float(payload.get("prior_tau", 0.0))
            cpu_dicts = [
                {k: v.detach().cpu() for k, v in sd.items()}
                for sd in payload["actors"]
            ]
            self.snapshots.append(
                PoolSnapshot(step=step_loaded, seat_state_dicts=cpu_dicts, prior_tau=tau_loaded)
            )
        return len(self.snapshots)

    @staticmethod
    def load_checkpoint(
        ckpt_path: str | Path,
        actors: List[SeatActor],
        critic: Optional[torch.nn.Module] = None,
        device: str | torch.device = "cpu",
    ) -> int:
        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
        for actor, sd in zip(actors, payload["actors"]):
            actor.load_state_dict(sd)
        if critic is not None and "critic" in payload:
            critic.load_state_dict(payload["critic"])
        return int(payload.get("step", 0))
