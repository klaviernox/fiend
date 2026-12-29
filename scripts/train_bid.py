from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.tensorboard import SummaryWriter

from fiend.bots import NeuralPolicyBot
from fiend.eval import BiddingDuplicateEvaluator, NeuralBidder
from fiend.models import HeuristicBidder, load_checkpoint_bundle
from fiend.rl.bidding_ppo import JointBidPlayConfig, JointBidPlayTrainer, prewarm_bidding_net


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Milestone 4 / Phase 3b: Single-Round Bidding Pre-warm & Joint Fine-Tuning")
    p.add_argument("--run-name", type=str, default="fiend_v2_joint")
    p.add_argument("--play-ckpt", type=str, required=True, help="Play checkpoint (v1 or v2, auto-detects arch)")
    p.add_argument("--ref-bidder-ckpt", type=str, default="", help="Optional reference bidder checkpoint to evaluate against (else HeuristicBidder)")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=14)
    p.add_argument("--history-window", type=int, default=0, help="0 = auto-detect from play-ckpt")
    p.add_argument("--steps-per-seat", type=int, default=4096)
    p.add_argument("--prewarm-samples", type=int, default=16000)
    p.add_argument("--prewarm-mc", type=int, default=6)
    p.add_argument("--prewarm-epochs", type=int, default=8)
    p.add_argument("--prewarm-risk-quad", type=float, default=0.14)
    p.add_argument("--freeze-play-updates", type=int, default=60)
    p.add_argument("--total-updates", type=int, default=200)
    p.add_argument("--min-bid-samples", type=int, default=2048)
    p.add_argument("--oracle-bid-blend", type=float, default=0.5)
    p.add_argument("--bid-lr", type=float, default=1e-4)
    p.add_argument("--actor-lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=1e-4)
    p.add_argument("--ent-coef-bid", type=float, default=0.03)
    p.add_argument("--std-bid-prob-start", type=float, default=1.0)
    p.add_argument("--std-bid-prob-end", type=float, default=1.0)
    p.add_argument("--std-bid-prob-anneal-updates", type=int, default=0)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--eval-deals", type=int, default=300)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = _REPO_ROOT / "checkpoints" / args.run_name
    log_dir = _REPO_ROOT / "runs" / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect architecture, aux_belief & history_window from play_ckpt
    meta_payload = torch.load(args.play_ckpt, map_location="cpu", weights_only=True)
    mcfg = meta_payload.get("model_config", {})
    acfg = mcfg.get("actor", {}) if isinstance(mcfg, dict) else {}
    hist_win = args.history_window if args.history_window > 0 else int(meta_payload.get("history_window", 24))
    has_aux = bool(acfg.get("use_aux_belief", False)) or (
        bool(meta_payload.get("actors")) and ("aux_own_head.weight" in meta_payload["actors"][0])
    )

    cfg = JointBidPlayConfig(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        history_window=hist_win,
        steps_per_seat=args.steps_per_seat,
        freeze_play_updates=args.freeze_play_updates,
        total_updates=args.total_updates,
        min_bid_samples=args.min_bid_samples,
        oracle_bid_blend=args.oracle_bid_blend,
        bid_lr=args.bid_lr,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        ent_coef_bid=args.ent_coef_bid,
        std_bid_prob_start=args.std_bid_prob_start,
        std_bid_prob_end=args.std_bid_prob_end,
        std_bid_prob_anneal_updates=args.std_bid_prob_anneal_updates,
        hist_dim=int(acfg.get("hist_dim", 128)),
        backbone_dim=int(acfg.get("backbone_dim", 512)),
        embed_dim=int(acfg.get("embed_dim", 256)),
        num_res_blocks=int(acfg.get("num_res_blocks", 3)),
        history_arch=str(acfg.get("history_arch", "gru")),
        history_layers=int(acfg.get("history_layers", 1)),
        history_heads=int(acfg.get("history_heads", 4)),
        use_aux_belief=has_aux,
        seed=args.seed,
        device=args.device,
        use_bf16=not args.no_bf16,
    )

    torch.manual_seed(cfg.seed)
    trainer = JointBidPlayTrainer(cfg)
    trainer.load_phase1_play_checkpoint(args.play_ckpt)
    print(
        f"[Phase-3b] Loaded Play+Critic from {args.play_ckpt}\n"
        f"  Arch: backbone={cfg.backbone_dim}, blocks={cfg.num_res_blocks}, "
        f"hist={cfg.history_arch}-{cfg.history_layers}L (L={cfg.history_window})\n"
        f"  Two-stage: freeze_play={cfg.freeze_play_updates}, total={cfg.total_updates}, "
        f"min_bid_samples={cfg.min_bid_samples}, oracle_blend={cfg.oracle_bid_blend}",
        flush=True,
    )

    phase1_actors = [copy.deepcopy(a).eval() for a in trainer.actors]
    phase1_play_bot = NeuralPolicyBot(
        phase1_actors, device=trainer.device, greedy=True, prior_tau=0.0, use_bf16=trainer.use_bf16, name="BasePlay"
    )
    if args.ref_bidder_ckpt and Path(args.ref_bidder_ckpt).exists():
        rb = load_checkpoint_bundle(args.ref_bidder_ckpt, device=trainer.device)
        assert rb.bidder is not None, f"No bidder found in {args.ref_bidder_ckpt}"
        ref_bidder = NeuralBidder(rb.bidder, device=trainer.device, greedy=True, name="RefBid")
        ref_label = f"{Path(args.ref_bidder_ckpt).parent.name}Bid+BasePlay"
    else:
        ref_bidder = HeuristicBidder(name="HeuristicBidder")
        ref_label = "HeuristicBid+BasePlay"

    writer = SummaryWriter(log_dir=str(log_dir))

    # Stage 1: Supervised Pre-warm of BiddingNet via Phase-1 OracleCritic MC Expected Return
    if args.prewarm_samples > 0:
        print(f"[Stage 1] Pre-warming BiddingNet ({args.prewarm_samples} states x {args.prewarm_mc} MC deals)...", flush=True)
        pm = prewarm_bidding_net(
            bidder=trainer.bidder,
            oracle_critic=trainer.critic,
            num_samples=args.prewarm_samples,
            mc_completions=args.prewarm_mc,
            epochs=args.prewarm_epochs,
            risk_quad=args.prewarm_risk_quad,
            history_window=cfg.history_window,
            seed=cfg.seed,
            device=trainer.device,
            use_bf16=trainer.use_bf16,
        )
        print(
            f"  Pre-warm done in {pm['prewarm/sec']:.1f}s | CE={pm['prewarm/ce_loss']:.4f} "
            f"ValLoss={pm['prewarm/val_loss']:.4f} | Target Bid Dist(0/1/2/3)="
            f"{pm['prewarm/target_rate_0']*100:.1f}%/{pm['prewarm/target_rate_1']*100:.1f}%/"
            f"{pm['prewarm/target_rate_2']*100:.1f}%/{pm['prewarm/target_rate_3']*100:.1f}%",
            flush=True,
        )
        trainer.save_checkpoint(ckpt_dir / "prewarmed.pt")

    evaluator = BiddingDuplicateEvaluator(
        batch_deals=min(64, args.eval_deals),
        num_threads=min(14, cfg.num_threads),
        history_window=cfg.history_window,
    )
    best_score = -1e9
    t0 = time.perf_counter()

    try:
        while trainer.update_count < args.total_updates:
            train_play_now = trainer.update_count >= args.freeze_play_updates
            rm = trainer.collect_rollout(store_play_transitions=train_play_now)
            um = trainer.update(train_play=train_play_now)
            all_m = {**rm, **um}
            step = trainer.total_play_steps
            for k, v in all_m.items():
                writer.add_scalar(k, v, step)

            stage_tag = "JOINT" if train_play_now else "BID-ONLY"
            bdist = "/".join(f"{all_m.get(f'bid/rate_{b}', 0.0)*100:4.1f}%" for b in range(4))
            bid_upd_str = (
                f"BidUpd#{trainer.bid_update_count}(n={int(all_m['bid/batch_samples'])},ent={all_m['bid/norm_entropy']:.3f})"
                if "bid/batch_samples" in all_m
                else f"q={int(all_m['bid/resolved_queue'])}"
            )
            print(
                f"[{stage_tag:8s} Upd {trainer.update_count:03d} | Play {step/1e6:5.2f}M | "
                f"R {all_m['perf/rollout_sec']:.1f}s U {all_m['perf/update_sec']:.1f}s] "
                f"Bid={bdist} M={all_m.get('bid/mean_multiplier', 0.0):.2f} {bid_upd_str} | "
                f"LL_WR={all_m.get('joint/landlord_win_rate', 0.0)*100:4.1f}%",
                flush=True,
            )

            if args.eval_interval > 0 and (
                trainer.update_count % args.eval_interval == 0 or trainer.update_count == args.total_updates
            ):
                j_bid, j_play = trainer.make_eval_agents(greedy=True, name_prefix=f"Joint_u{trainer.update_count}")
                res = evaluator.evaluate(
                    bidder_a=j_bid,
                    player_a=j_play,
                    bidder_b=ref_bidder,
                    player_b=phase1_play_bot,
                    num_deals=args.eval_deals,
                    base_seed=700000,
                )
                print(f"  [Eval vs {ref_label}] " + res.summary().replace("\n", "\n    "), flush=True)
                writer.add_scalar("eval/joint_mean_score", res.mean_score_a_per_game, step)
                writer.add_scalar("eval/joint_net_deal_wr", res.net_deal_win_rate_a, step)
                trainer.save_checkpoint(ckpt_dir / "latest.pt")
                if res.mean_score_a_per_game > best_score:
                    best_score = res.mean_score_a_per_game
                    trainer.save_checkpoint(ckpt_dir / "best_joint.pt")
                    print(f"  -> Saved new best checkpoint ({best_score:+.3f} pts/game)", flush=True)
                writer.flush()
    except KeyboardInterrupt:
        print("\n[Interrupted] Saving checkpoint...", flush=True)
        trainer.save_checkpoint(ckpt_dir / "interrupted.pt")
    finally:
        writer.close()
        print(f"Finished Joint Bid+Play training in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
