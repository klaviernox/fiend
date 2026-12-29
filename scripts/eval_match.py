from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from fiend import BiddingMode
from fiend.bots import HeuristicBot, NeuralPolicyBot, RandomBot
from fiend.eval import BiddingDuplicateEvaluator, DuplicateEvaluator, NeuralBidder
from fiend.models import HeuristicBidder, load_checkpoint_bundle
from fiend.search import BeliefSearchBot, BeliefSearchConfig

# Unified FIEND Elo anchors (HeuristicBot = 1000.0; play_v1 = 1365.4 from 2,000-deal duplicate eval)
DEFAULT_ANCHORS = {
    "heuristic": 1000.0,
    "play_v1": 1365.4,
    "bid_joint_v2": 1365.4,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-generation duplicate evaluator (v1/v2 checkpoints & anchors)")
    p.add_argument("--agent-a", type=str, required=True, help="Checkpoint path or 'heuristic'/'random'")
    p.add_argument("--agent-b", type=str, default=str(_REPO_ROOT / "checkpoints" / "play_v1" / "best_vs_heuristic.pt"))
    p.add_argument("--belief-a", type=str, default="", help="Optional BeliefNet ckpt for Agent A (enables search)")
    p.add_argument("--belief-b", type=str, default="", help="Optional BeliefNet ckpt for Agent B (enables search)")
    p.add_argument("--search-a", action="store_true", help="Enable BeliefSearchBot for Agent A")
    p.add_argument("--search-b", action="store_true", help="Enable BeliefSearchBot for Agent B")
    p.add_argument("--mode", type=str, default="random", choices=["random", "standard"])
    p.add_argument("--num-deals", type=int, default=400)
    p.add_argument("--batch-deals", type=int, default=32)
    p.add_argument("--history-window", type=int, default=64)
    p.add_argument("--base-seed", type=int, default=900000)
    p.add_argument("--anchor-elo-b", type=float, default=1365.4, help="Anchor Elo for Agent B (Heuristic=1000, play_v1=1365.4)")
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--num-worlds", type=int, default=64)
    p.add_argument("--rollout-depth", type=int, default=8)
    p.add_argument("--num-threads", type=int, default=12)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def build_agent(
    spec: str,
    belief_ckpt: str,
    use_search: bool,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    tag: str,
):
    low = spec.lower()
    if low == "heuristic":
        return HeuristicBidder(name="HeuristicBid"), HeuristicBot(name="HeuristicBot")
    if low == "random":
        return HeuristicBidder(name="HeuristicBid"), RandomBot(seed=42, name="RandomBot")

    b_path = belief_ckpt if (belief_ckpt and Path(belief_ckpt).exists()) else None
    bundle = load_checkpoint_bundle(spec, device=device, belief_ckpt=b_path)
    label = f"{Path(spec).parent.name}/{Path(spec).stem}"
    bidder = (
        NeuralBidder(bundle.bidder, device=device, greedy=True, name=f"{label}:Bid")
        if bundle.bidder is not None
        else HeuristicBidder(name="HeuristicBid")
    )

    if use_search or b_path is not None:
        assert bundle.critic is not None, f"Search requires 'critic' in checkpoint: {spec}"
        scfg = BeliefSearchConfig(
            top_k=args.top_k,
            sh_stage1_top_k=args.top_k,
            num_worlds=args.num_worlds,
            rollout_depth=args.rollout_depth,
            history_window=args.history_window,
            num_threads=args.num_threads,
            use_bf16=use_bf16,
        )
        player = BeliefSearchBot(
            bundle.actors, bundle.critic, belief_net=bundle.belief, cfg=scfg, device=device, name=f"{label}+Search"
        )
    else:
        player = NeuralPolicyBot(
            bundle.actors, device=device, greedy=True, prior_tau=0.0, use_bf16=use_bf16, name=label
        )
    return bidder, player


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    bid_a, play_a = build_agent(args.agent_a, args.belief_a, args.search_a, args, device, use_bf16, "A")
    bid_b, play_b = build_agent(args.agent_b, args.belief_b, args.search_b, args, device, use_bf16, "B")

    if args.mode == "random":
        ev = DuplicateEvaluator(
            batch_deals=args.batch_deals,
            num_threads=args.num_threads,
            history_window=args.history_window,
            include_oracle=False,
            mode=BiddingMode.RANDOM,
        )
        res = ev.evaluate(play_a, play_b, num_deals=args.num_deals, base_seed=args.base_seed, anchor_elo_b=args.anchor_elo_b)
        print(res.summary(), flush=True)
    else:
        ev = BiddingDuplicateEvaluator(
            batch_deals=args.batch_deals,
            num_threads=args.num_threads,
            history_window=args.history_window,
        )
        res = ev.evaluate(bid_a, play_a, bid_b, play_b, num_deals=args.num_deals, base_seed=args.base_seed)
        print(res.summary(), flush=True)


if __name__ == "__main__":
    main()
