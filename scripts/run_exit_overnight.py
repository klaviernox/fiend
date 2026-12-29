from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from fiend import BiddingMode
from fiend.bots import NeuralPolicyBot
from fiend.eval import BiddingDuplicateEvaluator, DuplicateEvaluator, NeuralBidder
from fiend.models import load_checkpoint_bundle
from fiend.rl.distill import (
    DistillCollectConfig,
    DistillTrainConfig,
    collect_search_distill_dataset,
    train_search_distillation_shards,
)
from fiend.search import BeliefSearchBot, BeliefSearchConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2-Round Auto-Gated Overnight Expert Iteration (Search-to-Policy)")
    p.add_argument("--run-prefix", type=str, default="fiend_v3_exit")
    p.add_argument("--base-ckpt", type=str, default="checkpoints/fiend_v3_joint/best_joint.pt")
    p.add_argument("--base-anchor-elo", type=float, default=1445.3)
    p.add_argument("--ref-v2-ckpt", type=str, default="checkpoints/fiend_v2/latest.pt")
    p.add_argument("--bidder-ckpt", type=str, default="", help="Fallback bidder ckpt if base-ckpt has no bidder")
    p.add_argument("--iter1-samples", type=int, default=250_000)
    p.add_argument("--iter2-samples", type=int, default=250_000)
    p.add_argument("--shard-size", type=int, default=25_000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-threads", type=int, default=12)
    p.add_argument("--epochs-iter1", type=int, default=4)
    p.add_argument("--epochs-iter2", type=int, default=4)
    p.add_argument("--lr-iter1", type=float, default=3e-5)
    p.add_argument("--lr-iter2", type=float, default=2.5e-5)
    p.add_argument("--anchor-coef", type=float, default=0.12)
    p.add_argument("--aux-coef", type=float, default=0.25)
    p.add_argument("--gate-min-wr", type=float, default=0.505, help="Min 1000-deal RANDOM WR vs base to promote Iter 1 teacher")
    p.add_argument("--resume-iter1", action="store_true", help="Reuse existing Iter 1 shards & checkpoint and jump straight to Iter 2")
    p.add_argument("--iter2-std-bid-prob", type=float, default=0.50, help="STANDARD bidding ratio during Iter 2 collection (0.50 balances RANDOM+STANDARD)")
    p.add_argument("--iter2-eg-skip", type=float, default=1.0, help="Endgame skip threshold in Iter 2 (1.0 searches all >=2-move endgames)")
    p.add_argument("--seed", type=int, default=6026)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def _save_distilled_ckpt(
    out_path: Path,
    base_bundle,
    student_actors,
    hist_win: int,
    metrics: dict,
    bidder_module=None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "update_count": int(base_bundle.payload.get("update_count", 0)),
        "total_decision_steps": int(base_bundle.payload.get("total_decision_steps", 0)),
        "active_prior_tau": 0.0,
        "history_window": hist_win,
        "model_config": base_bundle.payload.get("model_config", {}),
        "actors": [a.state_dict() for a in student_actors],
        "critic": base_bundle.critic.state_dict(),
        "distill_metrics": metrics,
    }
    bm = bidder_module if bidder_module is not None else base_bundle.bidder
    if bm is not None:
        payload["bidder"] = bm.state_dict()
    torch.save(payload, out_path)
    print(f"[Saved] {out_path}", flush=True)


def main() -> None:
    args = parse_args()
    t_all = time.perf_counter()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    base_bundle = load_checkpoint_bundle(args.base_ckpt, device=device)
    assert base_bundle.critic is not None
    hist_win = int(base_bundle.payload.get("history_window", 64))

    ref_v2_bundle = load_checkpoint_bundle(args.ref_v2_ckpt, device=device)
    if args.bidder_ckpt:
        bid_bundle = load_checkpoint_bundle(args.bidder_ckpt, device=device)
    elif base_bundle.bidder is not None:
        bid_bundle = base_bundle
    else:
        bid_bundle = load_checkpoint_bundle("checkpoints/fiend_v2_joint/latest.pt", device=device)
    assert bid_bundle.bidder is not None
    base_name = Path(args.base_ckpt).parent.name

    bot_base = NeuralPolicyBot(base_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name=base_name)
    bot_v2 = NeuralPolicyBot(ref_v2_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name="fiend_v2")
    bot_joint = NeuralPolicyBot(bid_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name=Path(args.bidder_ckpt or args.base_ckpt).parent.name)
    shared_bid = NeuralBidder(bid_bundle.bidder, device=device, greedy=True, name=f"{base_name}:Bid")

    ev_rand = DuplicateEvaluator(batch_deals=64, num_threads=args.num_threads, history_window=hist_win, include_oracle=False, mode=BiddingMode.RANDOM)
    ev_std = BiddingDuplicateEvaluator(batch_deals=64, num_threads=args.num_threads, history_window=hist_win)

    # =========================================================================
    # ITERATION 1
    # =========================================================================
    iter1_dir = _REPO_ROOT / "checkpoints" / f"{args.run_prefix}_iter1"
    iter1_shards_dir = iter1_dir / "shards"
    ckpt1 = iter1_dir / "latest.pt"

    if args.resume_iter1 and iter1_shards_dir.exists() and ckpt1.exists():
        iter1_shards = sorted(iter1_shards_dir.glob("shard_*.pt"))
        print(
            f"[Resume] Reusing {len(iter1_shards)} existing Iter 1 shards from {iter1_shards_dir} "
            f"and checkpoint {ckpt1}",
            flush=True,
        )
        stu1_bundle = load_checkpoint_bundle(ckpt1, device=device)
        bot_iter1 = NeuralPolicyBot(stu1_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name=f"{args.run_prefix}_iter1")
        r1 = ev_rand.evaluate(bot_iter1, bot_base, num_deals=1000, base_seed=955000, anchor_elo_b=args.base_anchor_elo)
        print(r1.summary(), flush=True)
    else:
        ccfg1 = DistillCollectConfig(
            target_samples=args.iter1_samples,
            shard_size=args.shard_size,
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            history_window=hist_win,
            standard_bid_prob=0.80,
            close_lo=0.20,
            close_hi=0.80,
            extreme_keep_prob=0.15,
            skip_threshold=0.90,
            endgame_skip_threshold=0.995,
            num_worlds=32,
            rollout_depth=6,
            seed=args.seed,
            device=str(device),
            use_bf16=use_bf16,
        )
        print(
            f"=============================================================\n"
            f"  EXPERT ITERATION ROUND 1: {args.iter1_samples} samples ({args.run_prefix}_iter1)\n"
            f"  Teacher: {args.base_ckpt} + AuxSearchV2 SH(12x12->3x32, D=6, EG=0)\n"
            f"=============================================================",
            flush=True,
        )
        iter1_shards, stats1 = collect_search_distill_dataset(
            actors=base_bundle.actors,
            critic=base_bundle.critic,
            cfg=ccfg1,
            bidder=bid_bundle.bidder,
            log_every=10_000,
            shard_dir=iter1_shards_dir,
        )
        print(
            f"[Iter 1 Collect Done] {len(iter1_shards)} shards in {stats1['elapsed_sec']/60:.1f}m "
            f"({stats1['samples_per_sec']:.1f} s/s) | Disagree={stats1['disagree_rate']*100:.1f}% "
            f"EG={stats1['endgame_rate']*100:.1f}% MeanRegret={stats1['mean_regret']:.4f}",
            flush=True,
        )

        tcfg1 = DistillTrainConfig(
            epochs=args.epochs_iter1,
            lr=args.lr_iter1,
            lr_end=args.lr_iter1 * 0.1,
            midgame_temp=0.02,
            endgame_temp=0.01,
            use_search_comb_target=True,
            regret_scale=20.0,
            regret_max_weight=6.0,
            anchor_coef=args.anchor_coef,
            aux_coef=args.aux_coef,
            val_frac=0.05,
            seed=args.seed,
            device=str(device),
            use_bf16=use_bf16,
        )
        print("\n--- Iter 1 Distillation Training ---", flush=True)
        stu1_bundle = load_checkpoint_bundle(args.base_ckpt, device=device)
        m1 = train_search_distillation_shards(stu1_bundle.actors, [(p, 1.0) for p in iter1_shards], tcfg1)
        _save_distilled_ckpt(ckpt1, base_bundle, stu1_bundle.actors, hist_win, m1, bidder_module=bid_bundle.bidder)

        bot_iter1 = NeuralPolicyBot(stu1_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name=f"{args.run_prefix}_iter1")
        print(f"\n--- Iter 1 Unseen 1000d RANDOM vs {base_name} ---", flush=True)
        r1 = ev_rand.evaluate(bot_iter1, bot_base, num_deals=1000, base_seed=955000, anchor_elo_b=args.base_anchor_elo)
        print(r1.summary(), flush=True)
        print(f"--- Iter 1 Unseen 500d STANDARD vs {base_name} ---", flush=True)
        s1 = ev_std.evaluate(shared_bid, bot_iter1, shared_bid, bot_base, num_deals=500, base_seed=965000)
        print(s1.summary(), flush=True)

    # Auto-gate for Iter 2 teacher
    promote_iter1 = (r1.net_win_rate_a >= args.gate_min_wr)
    iter2_teacher_ckpt = str(ckpt1) if promote_iter1 else args.base_ckpt
    iter2_teacher_actors = stu1_bundle.actors if promote_iter1 else base_bundle.actors
    print(
        f"\n[Auto-Gate] Iter 1 net_wr={r1.net_win_rate_a*100:.2f}% (threshold={args.gate_min_wr*100:.2f}%) -> "
        f"{'PROMOTED Iter 1 as new Iter 2 teacher!' if promote_iter1 else 'Keeping base teacher to safely scale data to 500K.'}",
        flush=True,
    )

    # =========================================================================
    # ITERATION 2
    # =========================================================================
    iter2_dir = _REPO_ROOT / "checkpoints" / f"{args.run_prefix}_iter2"
    iter2_shards_dir = iter2_dir / "shards"
    ccfg2 = DistillCollectConfig(
        target_samples=args.iter2_samples,
        shard_size=args.shard_size,
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        history_window=hist_win,
        standard_bid_prob=args.iter2_std_bid_prob,
        close_lo=0.20,
        close_hi=0.80,
        extreme_keep_prob=0.15,
        skip_threshold=0.90,
        endgame_skip_threshold=args.iter2_eg_skip,
        num_worlds=32,
        rollout_depth=6,
        seed=args.seed + 10_000,
        device=str(device),
        use_bf16=use_bf16,
    )
    print(
        f"\n=============================================================\n"
        f"  EXPERT ITERATION ROUND 2: {args.iter2_samples} samples ({args.run_prefix}_iter2)\n"
        f"  Teacher: {iter2_teacher_ckpt} + AuxSearchV2 SH(12x12->3x32, D=6, EG=0)\n"
        f"=============================================================",
        flush=True,
    )
    iter2_shards, stats2 = collect_search_distill_dataset(
        actors=iter2_teacher_actors,
        critic=base_bundle.critic,
        cfg=ccfg2,
        bidder=bid_bundle.bidder,
        log_every=10_000,
        shard_dir=iter2_shards_dir,
    )
    print(
        f"[Iter 2 Collect Done] {len(iter2_shards)} shards in {stats2['elapsed_sec']/60:.1f}m "
        f"({stats2['samples_per_sec']:.1f} s/s) | Disagree={stats2['disagree_rate']*100:.1f}% "
        f"EG={stats2['endgame_rate']*100:.1f}% MeanRegret={stats2['mean_regret']:.4f}",
        flush=True,
    )

    w2 = 1.5 if promote_iter1 else 1.0
    all_weighted_shards: List[Tuple[Path, float]] = [(p, 1.0) for p in iter1_shards] + [(p, w2) for p in iter2_shards]
    tcfg2 = DistillTrainConfig(
        epochs=args.epochs_iter2,
        lr=args.lr_iter2,
        lr_end=args.lr_iter2 * 0.1,
        midgame_temp=0.02,
        endgame_temp=0.01,
        use_search_comb_target=True,
        regret_scale=20.0,
        regret_max_weight=6.0,
        anchor_coef=max(0.08, args.anchor_coef * 0.85),
        aux_coef=args.aux_coef,
        val_frac=0.05,
        seed=args.seed + 2,
        device=str(device),
        use_bf16=use_bf16,
    )
    print(
        f"\n--- Iter 2 Distillation Training on ALL {len(all_weighted_shards)} shards "
        f"(500K samples, Iter2 weight={w2:.1f}x) ---",
        flush=True,
    )
    stu2_bundle = load_checkpoint_bundle(args.base_ckpt, device=device)
    m2 = train_search_distillation_shards(stu2_bundle.actors, all_weighted_shards, tcfg2)
    ckpt2 = iter2_dir / "latest.pt"
    _save_distilled_ckpt(ckpt2, base_bundle, stu2_bundle.actors, hist_win, m2, bidder_module=bid_bundle.bidder)

    # =========================================================================
    # FINAL GRAND UNSEEN EVALUATION
    # =========================================================================
    bot_iter2 = NeuralPolicyBot(stu2_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name=f"{args.run_prefix}_iter2")
    print("\n================ FINAL GRAND UNSEEN BENCHMARK ================", flush=True)
    print(f"1) Unseen 1000d RANDOM: iter2 vs {base_name} ({args.base_anchor_elo})", flush=True)
    print(ev_rand.evaluate(bot_iter2, bot_base, num_deals=1000, base_seed=955000, anchor_elo_b=args.base_anchor_elo).summary(), flush=True)

    print("2) Unseen 1000d RANDOM: iter2 vs fiend_v2 (1426.8)", flush=True)
    print(ev_rand.evaluate(bot_iter2, bot_v2, num_deals=1000, base_seed=955000, anchor_elo_b=1426.8).summary(), flush=True)

    print(f"3) Unseen 500d STANDARD (shared bid): iter2 vs {base_name}", flush=True)
    print(ev_std.evaluate(shared_bid, bot_iter2, shared_bid, bot_base, num_deals=500, base_seed=965000).summary(), flush=True)

    print("4) Unseen 200d RANDOM (seed=970000): iter2+AuxSearchV2 vs fiend_v2 (1426.8)", flush=True)
    scfg_eval = BeliefSearchConfig(history_window=hist_win, num_threads=args.num_threads, use_bf16=use_bf16, use_actor_aux_belief=True)
    bot_iter2_search = BeliefSearchBot(
        stu2_bundle.actors, base_bundle.critic, belief_net=None, cfg=scfg_eval, device=device, name=f"{args.run_prefix}_iter2+AuxSearchV2"
    )
    ev_s200 = DuplicateEvaluator(batch_deals=32, num_threads=args.num_threads, history_window=hist_win, include_oracle=False, mode=BiddingMode.RANDOM)
    r_s2 = ev_s200.evaluate(bot_iter2_search, bot_v2, num_deals=200, base_seed=970000, anchor_elo_b=1426.8)
    print(r_s2.summary(), flush=True)
    print(f"   Search stats: {bot_iter2_search.stats_summary()}", flush=True)

    print(f"\n=== ALL DONE in {(time.perf_counter()-t_all)/3600:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
