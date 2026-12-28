from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from fiend import STATE_FEAT_DIM_V1
from fiend.models.actor import SeatActor
from fiend.models.belief import BeliefNet
from fiend.models.bidder import BiddingNet
from fiend.models.critic import OracleCritic


def _infer_history_kwargs(sd: Dict[str, torch.Tensor], state_dim: int, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Infer HistoryEncoder architecture & dimensions from metadata or state_dict shapes."""
    if meta:
        return {
            "hist_dim": int(meta.get("hist_dim", 128)),
            "history_arch": str(meta.get("history_arch", "gru")),
            "history_layers": int(meta.get("history_layers", 1)),
            "history_heads": int(meta.get("history_heads", 4)),
            "max_history_window": int(meta.get("max_history_window", 64)),
            "history_slice_window": meta.get("history_slice_window", None),
        }

    hist_dim = int(sd["history_encoder.proj.0.weight"].shape[0])
    if "history_encoder.cls_token" in sd:
        arch = "transformer"
        num_layers = sum(1 for k in sd if k.startswith("history_encoder.blocks.") and k.endswith(".qkv.weight"))
        max_w = int(sd["history_encoder.pos_emb"].shape[1])
        return {
            "hist_dim": hist_dim,
            "history_arch": arch,
            "history_layers": max(1, num_layers),
            "history_heads": 4,
            "max_history_window": max_w,
            "history_slice_window": None,
        }

    arch = "gru"
    num_layers = sum(1 for k in sd if k.startswith("history_encoder.gru.weight_ih_l"))
    # Legacy v1 checkpoints (state_dim == 802) were trained with L=24; auto-slice when run in L=64 envs
    slice_w = 24 if state_dim == STATE_FEAT_DIM_V1 else None
    return {
        "hist_dim": hist_dim,
        "history_arch": arch,
        "history_layers": max(1, num_layers),
        "history_heads": 4,
        "max_history_window": 64,
        "history_slice_window": slice_w,
    }


def build_actor_from_state_dict(
    sd: Dict[str, torch.Tensor],
    device: str | torch.device = "cpu",
    meta: Optional[Dict[str, Any]] = None,
) -> SeatActor:
    """Instantiate and load a SeatActor matching exact dimensions of `sd` (supports v1 & v2)."""
    backbone_dim, in_dim = sd["state_in.0.weight"].shape
    embed_dim = int(sd["state_out.1.weight"].shape[0])
    action_dim = int(sd["action_proj.0.weight"].shape[1])
    num_res_blocks = sum(1 for k in sd if k.startswith("res_blocks.") and k.endswith(".fc1.weight"))
    hist_dim = int(sd["history_encoder.proj.0.weight"].shape[0])
    state_dim = int(in_dim) - hist_dim
    hkw = _infer_history_kwargs(sd, state_dim=state_dim, meta=meta)
    use_aux_belief = ("aux_own_head.weight" in sd) or bool(meta.get("use_aux_belief", False) if meta else False)

    actor = SeatActor(
        state_dim=state_dim,
        action_dim=action_dim,
        backbone_dim=int(backbone_dim),
        embed_dim=embed_dim,
        num_res_blocks=num_res_blocks,
        use_aux_belief=use_aux_belief,
        **hkw,
    ).to(device)
    actor.load_state_dict(sd, strict=True)
    return actor.eval()


def build_critic_from_state_dict(
    sd: Dict[str, torch.Tensor],
    device: str | torch.device = "cpu",
    meta: Optional[Dict[str, Any]] = None,
) -> OracleCritic:
    """Instantiate and load an OracleCritic matching exact dimensions of `sd` (supports v1 & v2)."""
    backbone_dim, in_dim = sd["in_proj.0.weight"].shape
    num_res_blocks = sum(1 for k in sd if k.startswith("res_blocks.") and k.endswith(".fc1.weight"))
    hist_dim = int(sd["history_encoder.proj.0.weight"].shape[0])
    oracle_dim = int(in_dim) - hist_dim
    state_dim = oracle_dim - 324
    hkw = _infer_history_kwargs(sd, state_dim=state_dim, meta=meta)

    critic = OracleCritic(
        oracle_dim=oracle_dim,
        backbone_dim=int(backbone_dim),
        num_res_blocks=num_res_blocks,
        **hkw,
    ).to(device)
    critic.load_state_dict(sd, strict=True)
    return critic.eval()


def build_belief_from_state_dict(
    sd: Dict[str, torch.Tensor],
    device: str | torch.device = "cpu",
    meta: Optional[Dict[str, Any]] = None,
) -> BeliefNet:
    """Instantiate and load a BeliefNet matching exact dimensions of `sd` (supports v1 & v2)."""
    backbone_dim, in_dim = sd["in_proj.0.weight"].shape
    num_res_blocks = sum(1 for k in sd if k.startswith("res_blocks.") and k.endswith(".fc1.weight"))
    hist_dim = int(sd["history_encoder.proj.0.weight"].shape[0])
    state_dim = int(in_dim) - hist_dim
    hkw = _infer_history_kwargs(sd, state_dim=state_dim, meta=meta)

    belief = BeliefNet(
        state_dim=state_dim,
        backbone_dim=int(backbone_dim),
        num_res_blocks=num_res_blocks,
        **hkw,
    ).to(device)
    belief.load_state_dict(sd, strict=True)
    return belief.eval()


@dataclass
class CheckpointBundle:
    actors: List[SeatActor]
    critic: Optional[OracleCritic]
    bidder: Optional[BiddingNet]
    belief: Optional[BeliefNet]
    prior_tau: float
    payload: Dict[str, Any]


def load_checkpoint_bundle(
    ckpt_path: str | Path,
    device: str | torch.device = "cuda",
    belief_ckpt: Optional[str | Path] = None,
) -> CheckpointBundle:
    """Auto-load any v1 or v2 FIEND checkpoint bundle (actors, critic, optional bidder & belief)."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    payload = torch.load(ckpt_path, map_location=dev, weights_only=True)
    mcfg = payload.get("model_config", None)

    actors: List[SeatActor] = []
    if "actors" in payload:
        actor_meta = mcfg.get("actor") if isinstance(mcfg, dict) else None
        actors = [build_actor_from_state_dict(sd, device=dev, meta=actor_meta) for sd in payload["actors"]]

    critic: Optional[OracleCritic] = None
    if "critic" in payload:
        critic_meta = mcfg.get("critic") if isinstance(mcfg, dict) else None
        critic = build_critic_from_state_dict(payload["critic"], device=dev, meta=critic_meta)

    bidder: Optional[BiddingNet] = None
    if "bidder" in payload:
        bidder = BiddingNet().to(dev).eval()
        bidder.load_state_dict(payload["bidder"])

    belief: Optional[BeliefNet] = None
    if belief_ckpt:
        bp = torch.load(belief_ckpt, map_location=dev, weights_only=True)
        bsd = bp["belief"] if "belief" in bp else bp
        bmeta = bp.get("model_config", None)
        belief = build_belief_from_state_dict(bsd, device=dev, meta=bmeta)

    prior_tau = float(payload.get("active_prior_tau", payload.get("prior_tau", 0.0)))
    return CheckpointBundle(
        actors=actors,
        critic=critic,
        bidder=bidder,
        belief=belief,
        prior_tau=prior_tau,
        payload=payload,
    )
