from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from fiend import BiddingMode
from fiend.bots.policy_bot import NeuralPolicyBot
from fiend.eval import BiddingDuplicateEvaluator, DuplicateEvaluator, NeuralBidder
from fiend.models import BeliefNet, BiddingNet, OracleCritic, SeatActor
from fiend.search import BeliefSearchBot, BeliefSearchConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark Belief-Guided Search + Endgame Solver vs Pure Greedy FIEND")
    p.add_argument(
        "--play-ckpt",
        type=str,
        default=str(_REPO_ROOT / "checkpoints" / "bid_joint_v2" / "best_joint.pt"),
    )
    p.add_argument(
        "--belief-ckpt",
        type=str,
        default=str(_REPO_ROOT / "checkpoints" / "belief_v1" / "best_belief.pt"),
    )
    p.add_argument("--mode", type=str, default="random", choices=["random", "standard"])
    p.add_argument("--num-deals", type=int, default=200)
    p.add_argument("--batch-deals", type=int, default=16)
    p.add_argument("--base-seed", type=int, default=880000)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--top-p", type=float, default=0.98)
    p.add_argument("--skip-threshold", type=float, default=0.92)
    p.add_argument("--num-worlds", type=int, default=64)
    p.add_argument("--rollout-depth", type=int, default=8)
    p.add_argument("--prior-weight", type=float, default=0.02)
    p.add_argument("--endgame-threshold", type=int, default=28)
    p.add_argument("--endgame-max-nodes", type=int, default=80000)
    p.add_argument("--no-endgame", action="store_true")
    p.add_argument("--no-belief", action="store_true", help="Ablation: use uniform determinizer instead of BeliefNet")
    p.add_argument("--num-threads", type=int, default=12)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def load_models(play_ckpt: str, belief_ckpt: str | None, device: torch.device):
    payload = torch.load(play_ckpt, map_location=device, weights_only=True)
    actors = [SeatActor().to(device).eval() for _ in range(4)]
    for a, sd in zip(actors, payload["actors"]):
        a.load_state_dict(sd)
    critic = OracleCritic().to(device).eval()
    critic.load_state_dict(payload["critic"])

    bidder = None
    if "bidder" in payload:
        bidder = BiddingNet().to(device).eval()
        bidder.load_state_dict(payload["bidder"])

    belief = None
    if belief_ckpt and Path(belief_ckpt).exists():
        bp = torch.load(belief_ckpt, map_location=device, weights_only=True)
        belief = BeliefNet().to(device).eval()
        belief.load_state_dict(bp["belief"])

    return actors, critic, bidder, belief


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    belief_path = None if args.no_belief else args.belief_ckpt
    actors, critic, bidder, belief = load_models(args.play_ckpt, belief_path, device)

    cfg = BeliefSearchConfig(
        top_k=args.top_k,
        top_p=args.top_p,
        skip_threshold=args.skip_threshold,
        num_worlds=args.num_worlds,
        rollout_depth=args.rollout_depth,
        prior_weight=args.prior_weight,
        use_endgame_solver=not args.no_endgame,
        endgame_card_threshold=args.endgame_threshold,
        endgame_max_nodes=args.endgame_max_nodes,
        num_threads=args.num_threads,
        use_bf16=use_bf16,
    )

    tag_b = "Belief" if belief is not None else "Uniform"
    tag_e = f"+EG({args.endgame_threshold})" if cfg.use_endgame_solver else ""
    search_name = f"FIEND-Search[{tag_b},K={cfg.top_k},W={cfg.num_worlds},D={cfg.rollout_depth}{tag_e}]"
    greedy_bot = NeuralPolicyBot(actors, device=device, greedy=True, use_bf16=use_bf16, name="FIEND-Greedy")
    search_bot = BeliefSearchBot(actors, critic, belief_net=belief, cfg=cfg, device=device, name=search_name)

    print(f"=== Benchmarking {search_name} vs FIEND-Greedy (mode={args.mode}, deals={args.num_deals}) ===", flush=True)

    if args.mode == "random":
        ev = DuplicateEvaluator(
            batch_deals=args.batch_deals,
            num_threads=args.num_threads,
            history_window=cfg.history_window,
            include_oracle=False,
            mode=BiddingMode.RANDOM,
        )
        res = ev.evaluate(search_bot, greedy_bot, num_deals=args.num_deals, base_seed=args.base_seed, anchor_elo_b=2268.3)
        print(res.summary(), flush=True)
    else:
        assert bidder is not None, "Standard mode benchmark requires a checkpoint containing 'bidder'"
        nb = NeuralBidder(bidder, device=device, greedy=True, name="FIEND-Bid")
        ev = BiddingDuplicateEvaluator(
            batch_deals=args.batch_deals,
            num_threads=args.num_threads,
            history_window=cfg.history_window,
        )
        res = ev.evaluate(
            nb, search_bot, nb, greedy_bot,
            num_deals=args.num_deals,
            base_seed=args.base_seed,
            agent_a_name=search_name,
            agent_b_name="FIEND-Greedy",
        )
        print(res.summary(), flush=True)

    eng = search_bot.engine
    sr_pct = 100.0 * eng.searched_decisions / max(1, eng.total_decisions)
    eg_pct = 100.0 * eng.endgame_decisions / max(1, eng.total_decisions)
    ms_per_search = eng.total_search_ms / max(1, eng.searched_decisions)
    ms_per_move = eng.total_search_ms / max(1, eng.total_decisions)
    print(
        f"  Search Stats: total_moves={eng.total_decisions:,} | searched={eng.searched_decisions:,} ({sr_pct:.1f}%) | "
        f"endgame={eng.endgame_decisions:,} ({eg_pct:.1f}%)\n"
        f"  Latency:      avg {ms_per_search:.2f} ms / searched move | avg {ms_per_move:.2f} ms / all moves",
        flush=True,
    )


if __name__ == "__main__":
    main()
