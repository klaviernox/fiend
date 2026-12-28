from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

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
    train_search_distillation,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Search-to-Policy Expert Iteration Distillation (Two-Level Filtered)")
    p.add_argument("--run-name", type=str, default="fiend_v2_distill_p1")
    p.add_argument("--base-ckpt", type=str, required=True, help="Starting SeatActor+OracleCritic checkpoint")
    p.add_argument("--bidder-ckpt", type=str, default="checkpoints/fiend_v2_joint/latest.pt")
    p.add_argument("--belief-ckpt", type=str, default="", help="Optional external BeliefNet (omit to use actor aux_own_head)")
    p.add_argument("--dataset-path", type=str, default="", help="Save/load path for collected search teacher dataset (.pt)")
    p.add_argument("--skip-collect", action="store_true", help="Skip data collection and load existing --dataset-path")

    # Collection params
    p.add_argument("--target-samples", type=int, default=25000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--num-threads", type=int, default=12)
    p.add_argument("--standard-bid-prob", type=float, default=0.80)
    p.add_argument("--close-lo", type=float, default=0.20)
    p.add_argument("--close-hi", type=float, default=0.80)
    p.add_argument("--extreme-keep-prob", type=float, default=0.15)
    p.add_argument("--num-worlds", type=int, default=32)
    p.add_argument("--rollout-depth", type=int, default=6)
    p.add_argument("--log-every", type=int, default=2000)

    # Distillation training params
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-end", type=float, default=5e-6)
    p.add_argument("--midgame-temp", type=float, default=0.04)
    p.add_argument("--endgame-temp", type=float, default=0.02)
    p.add_argument("--prior-exponent", type=float, default=0.25)
    p.add_argument("--regret-scale", type=float, default=15.0)
    p.add_argument("--anchor-coef", type=float, default=0.25)
    p.add_argument("--aux-coef", type=float, default=0.25)

    # Post-distillation quick eval
    p.add_argument("--eval-deals", type=int, default=1000)
    p.add_argument("--eval-std-deals", type=int, default=500)
    p.add_argument("--seed", type=int, default=5026)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    ckpt_dir = _REPO_ROOT / "checkpoints" / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ds_path = Path(args.dataset_path) if args.dataset_path else (ckpt_dir / "distill_dataset.pt")

    belief_path = args.belief_ckpt if (args.belief_ckpt and Path(args.belief_ckpt).exists()) else None
    base_bundle = load_checkpoint_bundle(args.base_ckpt, device=device, belief_ckpt=belief_path)
    assert base_bundle.critic is not None, f"OracleCritic required in {args.base_ckpt}"
    hist_win = int(base_bundle.payload.get("history_window", 64))

    bidder_net = base_bundle.bidder
    if bidder_net is None and args.bidder_ckpt and Path(args.bidder_ckpt).exists():
        bb = load_checkpoint_bundle(args.bidder_ckpt, device=device)
        bidder_net = bb.bidder

    # 1. Collect or load teacher dataset
    if args.skip_collect and ds_path.exists():
        print(f"[Distill] Loading existing dataset from {ds_path}...", flush=True)
        dataset = torch.load(ds_path, map_location="cpu", weights_only=False)
        print(f"  Loaded stats: {dataset.get('stats', {})}", flush=True)
    else:
        ccfg = DistillCollectConfig(
            target_samples=args.target_samples,
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            history_window=hist_win,
            standard_bid_prob=args.standard_bid_prob,
            close_lo=args.close_lo,
            close_hi=args.close_hi,
            extreme_keep_prob=args.extreme_keep_prob,
            num_worlds=args.num_worlds,
            rollout_depth=args.rollout_depth,
            seed=args.seed,
            device=str(device),
            use_bf16=use_bf16,
        )
        print(
            f"=== Search-to-Policy Data Collection ({args.run_name}) ===\n"
            f"  Base: {args.base_ckpt} (L={hist_win}, aux_belief={getattr(base_bundle.actors[0], 'use_aux_belief', False)})\n"
            f"  Target: {ccfg.target_samples} samples | Deal filter: [{ccfg.close_lo}, {ccfg.close_hi}] + {ccfg.extreme_keep_prob:.0%} extreme\n"
            f"  Teacher: SH({ccfg.sh_stage1_top_k}x{ccfg.sh_stage1_worlds}->3x{ccfg.num_worlds}, D={ccfg.rollout_depth}, EG={ccfg.endgame_card_threshold})",
            flush=True,
        )
        dataset, cstats = collect_search_distill_dataset(
            actors=base_bundle.actors,
            critic=base_bundle.critic,
            cfg=ccfg,
            bidder=bidder_net,
            belief_net=base_bundle.belief,
            log_every=args.log_every,
        )
        torch.save(dataset, ds_path)
        size_mb = ds_path.stat().st_size / (1024 * 1024)
        print(
            f"[Collect Done] Saved {ds_path} ({size_mb:.1f} MB) in {cstats['elapsed_sec']:.1f}s "
            f"({cstats['samples_per_sec']:.1f} samples/s) | "
            f"Disagree={cstats['disagree_rate']*100:.1f}% EG={cstats['endgame_rate']*100:.1f}% "
            f"MeanRegret={cstats['mean_regret']:.4f}",
            flush=True,
        )

    # 2. Distill into SeatActors
    tcfg = DistillTrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        lr_end=args.lr_end,
        midgame_temp=args.midgame_temp,
        endgame_temp=args.endgame_temp,
        prior_exponent=args.prior_exponent,
        regret_scale=args.regret_scale,
        anchor_coef=args.anchor_coef,
        aux_coef=args.aux_coef,
        seed=args.seed,
        device=str(device),
        use_bf16=use_bf16,
    )
    print(f"\n=== Search-to-Policy Distillation Training ({args.run_name}) ===", flush=True)
    # Train on a fresh loaded bundle so we keep base_bundle intact for post-eval
    student_bundle = load_checkpoint_bundle(args.base_ckpt, device=device)
    tmetrics = train_search_distillation(student_bundle.actors, dataset, tcfg)
    print(f"[Distill Done] Elapsed={tmetrics['elapsed_sec']:.1f}s", flush=True)

    # 3. Save distilled checkpoint (fully compatible with load_checkpoint_bundle)
    out_ckpt = ckpt_dir / "latest.pt"
    payload = {
        "update_count": int(base_bundle.payload.get("update_count", 0)),
        "total_decision_steps": int(base_bundle.payload.get("total_decision_steps", 0)),
        "active_prior_tau": 0.0,
        "history_window": hist_win,
        "model_config": base_bundle.payload.get("model_config", {}),
        "actors": [a.state_dict() for a in student_bundle.actors],
        "critic": base_bundle.critic.state_dict(),
        "distill_metrics": tmetrics,
    }
    if bidder_net is not None and "bidder" in base_bundle.payload:
        payload["bidder"] = base_bundle.payload["bidder"]
    torch.save(payload, out_ckpt)
    print(f"[Saved] {out_ckpt}", flush=True)

    # 4. Unseen large-sample evaluation vs base checkpoint
    if args.eval_deals > 0:
        print(f"\n=== Unseen {args.eval_deals}-deal RANDOM: {args.run_name} vs base ===", flush=True)
        bot_stu = NeuralPolicyBot(student_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name=args.run_name)
        bot_base = NeuralPolicyBot(base_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name="base")
        ev_r = DuplicateEvaluator(batch_deals=64, num_threads=args.num_threads, history_window=hist_win, include_oracle=False, mode=BiddingMode.RANDOM)
        r_res = ev_r.evaluate(bot_stu, bot_base, num_deals=args.eval_deals, base_seed=955000, anchor_elo_b=1439.7)
        print(r_res.summary(), flush=True)

    if args.eval_std_deals > 0 and bidder_net is not None:
        print(f"\n=== Unseen {args.eval_std_deals}-deal STANDARD (shared bid): {args.run_name} vs base ===", flush=True)
        bot_stu = NeuralPolicyBot(student_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name=args.run_name)
        bot_base = NeuralPolicyBot(base_bundle.actors, device=device, greedy=True, use_bf16=use_bf16, name="base")
        shared_bid = NeuralBidder(bidder_net, device=device, greedy=True, name="SharedBid")
        ev_s = BiddingDuplicateEvaluator(batch_deals=64, num_threads=args.num_threads, history_window=hist_win)
        s_res = ev_s.evaluate(shared_bid, bot_stu, shared_bid, bot_base, num_deals=args.eval_std_deals, base_seed=965000)
        print(s_res.summary(), flush=True)


if __name__ == "__main__":
    main()
