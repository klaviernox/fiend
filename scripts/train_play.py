from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure repo root is on sys.path when invoked directly as `python scripts/train_play.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.tensorboard import SummaryWriter

from fiend.bots import HeuristicBot, NeuralPolicyBot, RandomBot
from fiend.eval import BiddingDuplicateEvaluator, DuplicateEvaluator, NeuralBidder
from fiend.models import HeuristicBidder, load_checkpoint_bundle
from fiend.rl import CTDEPPOTrainer, PPOConfig, SEAT_NAMES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Milestone 3: Ningbo Dou Dizhu Phase-1 CTDE PPO Play Training")
    p.add_argument("--run-name", type=str, default="play_v1")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=14)
    p.add_argument("--history-window", type=int, default=64)
    p.add_argument("--history-arch", type=str, default="transformer", choices=["gru", "transformer"])
    p.add_argument("--history-layers", type=int, default=2)
    p.add_argument("--backbone-dim", type=int, default=512)
    p.add_argument("--num-res-blocks", type=int, default=3)
    p.add_argument("--use-aux-belief", action="store_true", help="Enable KataGo-style Auxiliary Belief Head on SeatActor")
    p.add_argument("--aux-coef", type=float, default=0.25, help="Weight on auxiliary opponent belief + bomb loss")
    p.add_argument("--aux-ramp-updates", type=int, default=30, help="Linearly ramp aux_coef over initial updates")
    p.add_argument("--aux-warmup-rollouts", type=int, default=2, help="Stage-0 frozen-backbone aux head warmup rollouts")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on actors and critic")
    p.add_argument("--max-voluntary-wild", type=int, default=4)
    p.add_argument("--standard-bid-prob", type=float, default=0.0, help="Fraction of STANDARD bidding episodes (0.0=RANDOM, 0.8=80% STANDARD)")
    p.add_argument("--bidder-ckpt", type=str, default="", help="Optional frozen BiddingNet checkpoint for STANDARD episodes")
    p.add_argument("--steps-per-seat", type=int, default=8192)
    p.add_argument("--total-updates", type=int, default=500)
    p.add_argument("--actor-epochs", type=int, default=3)
    p.add_argument("--critic-epochs", type=int, default=3)
    p.add_argument("--max-steps-per-minibatch", type=int, default=512)
    p.add_argument("--max-actions-per-minibatch", type=int, default=65536)
    p.add_argument("--critic-batch-size", type=int, default=512)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--actor-lr-end", type=float, default=5e-5)
    p.add_argument("--critic-lr-end", type=float, default=1e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ent-coef-end", type=float, default=0.003)
    p.add_argument("--decay-start-frac", type=float, default=0.35)
    p.add_argument("--no-schedule", action="store_true", help="Disable late-stage cosine LR/entropy annealing")
    p.add_argument("--gae-lambda", type=float, default=0.97)
    p.add_argument("--prior-tau-start", type=float, default=1.0)
    p.add_argument("--prior-tau-end", type=float, default=0.0)
    p.add_argument("--prior-tau-anneal-steps", type=int, default=2_000_000)
    p.add_argument("--selfplay-ratio", type=float, default=0.80)
    p.add_argument("--human-table-ratio", type=float, default=0.0, help="Fraction of mode-3 single-seat stylized human mixed tables")
    p.add_argument("--human-table-adv-weight", type=float, default=0.75, help="Advantage scale on mode-3 human-table bucket")
    p.add_argument("--human-pool-v1-ckpt", type=str, default="", help="Optional weaker v1 play ckpt for mode-3 human personas")
    p.add_argument("--human-pool-v1-bid-ckpt", type=str, default="", help="Optional weaker v1/v2 bidder ckpt for mode-3 human personas")
    p.add_argument("--human-pool-heuristic-prob", type=float, default=0.20, help="Fraction of mode-3 non-hero seats using HeuristicBot")
    p.add_argument("--pool-max-size", type=int, default=20)
    p.add_argument("--pool-add-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--eval-deals", type=int, default=200)
    p.add_argument("--eval-std-deals", type=int, default=100, help="Deals for 4-seat rotation STANDARD eval (4x games)")
    p.add_argument("--eval-anchor-ckpt", type=str, default="", help="Reference checkpoint for RANDOM mode eval (e.g. play_v1, anchor 1365.4)")
    p.add_argument("--eval-anchor-elo", type=float, default=1365.4)
    p.add_argument("--eval-std-ckpt", type=str, default="", help="Reference checkpoint for STANDARD 4-seat eval (e.g. bid_joint_v2)")
    p.add_argument("--eval-vs-heuristic", action="store_true", help="Also run legacy Duplicate Eval vs HeuristicBot (anchor 1000.0)")
    p.add_argument("--eval-vs-random", action="store_true", help="Also run Duplicate Eval vs RandomBot")
    p.add_argument("--resume", type=str, default="", help="Optional checkpoint path to resume from (keeps optimizer & step)")
    p.add_argument("--warmstart", type=str, default="", help="Optional checkpoint to warm-start weights from (resets LR/step; supports adding aux heads)")
    p.add_argument("--preseed-pool", type=str, default="", help="Comma-separated checkpoint paths to pre-seed HistoricalOpponentPool")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    ckpt_dir = _REPO_ROOT / "checkpoints" / args.run_name
    log_dir = _REPO_ROOT / "runs" / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        history_window=args.history_window,
        max_voluntary_wild=args.max_voluntary_wild,
        standard_bid_prob=args.standard_bid_prob,
        bidder_ckpt=args.bidder_ckpt or None,
        seed=args.seed,
        steps_per_seat=args.steps_per_seat,
        actor_epochs=args.actor_epochs,
        critic_epochs=args.critic_epochs,
        max_steps_per_minibatch=args.max_steps_per_minibatch,
        max_actions_per_minibatch=args.max_actions_per_minibatch,
        critic_batch_size=args.critic_batch_size,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        actor_lr_end=None if args.no_schedule else args.actor_lr_end,
        critic_lr_end=None if args.no_schedule else args.critic_lr_end,
        clip_eps=args.clip_eps,
        ent_coef=args.ent_coef,
        ent_coef_end=None if args.no_schedule else args.ent_coef_end,
        schedule_total_updates=0 if args.no_schedule else args.total_updates,
        schedule_decay_start_frac=args.decay_start_frac,
        gae_lambda=args.gae_lambda,
        prior_tau_start=args.prior_tau_start,
        prior_tau_end=args.prior_tau_end,
        prior_tau_anneal_steps=args.prior_tau_anneal_steps,
        selfplay_ratio=args.selfplay_ratio,
        human_table_ratio=args.human_table_ratio,
        human_table_adv_weight=args.human_table_adv_weight,
        human_pool_v1_ckpt=args.human_pool_v1_ckpt or None,
        human_pool_v1_bid_ckpt=args.human_pool_v1_bid_ckpt or None,
        human_pool_heuristic_prob=args.human_pool_heuristic_prob,
        pool_max_size=args.pool_max_size,
        pool_add_interval_updates=args.pool_add_interval,
        device=args.device,
        use_bf16=not args.no_bf16,
        use_compile=args.compile,
        backbone_dim=args.backbone_dim,
        num_res_blocks=args.num_res_blocks,
        history_arch=args.history_arch,
        history_layers=args.history_layers,
        use_aux_belief=args.use_aux_belief,
        aux_coef=args.aux_coef,
        aux_ramp_updates=args.aux_ramp_updates,
        checkpoint_dir=str(ckpt_dir / "pool"),
        log_dir=str(log_dir),
    )

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    trainer = CTDEPPOTrainer(cfg)
    if args.warmstart:
        preseed_list = [p.strip() for p in args.preseed_pool.split(",") if p.strip()]
        ws_info = trainer.warmstart_from_checkpoint(args.warmstart, preseed_pool_paths=preseed_list)
        print(
            f"[WarmStart] Loaded weights from {args.warmstart} "
            f"(new_keys={ws_info['missing_keys']}, pool_seeded={ws_info['pool_seeded']})",
            flush=True,
        )
        if cfg.use_aux_belief and args.aux_warmup_rollouts > 0:
            wm = trainer.warmup_aux_heads(num_rollouts=args.aux_warmup_rollouts, epochs=4, lr=1e-3)
            print(
                f"[AuxWarmup] Done in {wm['aux_warmup/sec']:.1f}s | "
                f"nll_gain={wm['aux_warmup/nll_gain']:+.4f} | bomb_f1={wm['aux_warmup/bomb_f1']:.3f}",
                flush=True,
            )
    elif args.resume:
        trainer.load_checkpoint(args.resume, load_optimizers=True, reload_pool=True)
        print(
            f"[Resume] Loaded {args.resume} at update={trainer.update_count}, "
            f"decision_steps={trainer.total_decision_steps:,}, "
            f"active_tau={trainer.active_prior_tau:.3f}, pool_loaded={len(trainer.pool)}",
            flush=True,
        )
    elif args.preseed_pool:
        preseed_list = [p.strip() for p in args.preseed_pool.split(",") if p.strip()]
        seeded = sum(1 for p in preseed_list if trainer.pool.add_from_checkpoint_path(p))
        print(f"[PreseedPool] Seeded {seeded} permanent anchor(s) into HistoricalOpponentPool", flush=True)

    actor_params = sum(p.numel() for p in trainer.actors[0].parameters())
    critic_params = sum(p.numel() for p in trainer.critic.parameters())
    print(
        f"=== Fiend Phase-1 CTDE PPO Training ({args.run_name}) ===\n"
        f"  Device: {trainer.device} (BF16={trainer.use_bf16}) | "
        f"Envs: {cfg.num_envs} ({cfg.num_threads} C++ threads) | "
        f"Steps/Seat: {cfg.steps_per_seat}\n"
        f"  Params: 4x SeatActor ({actor_params/1e6:.2f}M each) + OracleCritic ({critic_params/1e6:.2f}M)\n"
        f"  Logs:   {log_dir} | Checkpoints: {ckpt_dir}",
        flush=True,
    )

    writer = SummaryWriter(log_dir=str(log_dir))
    evaluator = DuplicateEvaluator(
        batch_deals=min(64, args.eval_deals),
        num_threads=min(12, cfg.num_threads),
        history_window=cfg.history_window,
        max_voluntary_wild=cfg.max_voluntary_wild,
        include_oracle=False,
    )
    std_evaluator = BiddingDuplicateEvaluator(
        batch_deals=min(32, args.eval_std_deals),
        num_threads=min(12, cfg.num_threads),
        history_window=cfg.history_window,
        max_voluntary_wild=cfg.max_voluntary_wild,
    )

    anchor_bot = None
    anchor_name = "HeuristicBot"
    if args.eval_anchor_ckpt and Path(args.eval_anchor_ckpt).exists():
        ab = load_checkpoint_bundle(args.eval_anchor_ckpt, device=trainer.device)
        anchor_name = f"{Path(args.eval_anchor_ckpt).parent.name}"
        anchor_bot = NeuralPolicyBot(ab.actors, device=trainer.device, greedy=True, use_bf16=trainer.use_bf16, name=anchor_name)

    std_ref_bidder = None
    std_ref_player = None
    std_ref_name = ""
    if args.eval_std_ckpt and Path(args.eval_std_ckpt).exists():
        sb = load_checkpoint_bundle(args.eval_std_ckpt, device=trainer.device)
        std_ref_name = f"{Path(args.eval_std_ckpt).parent.name}"
        std_ref_bidder = (
            NeuralBidder(sb.bidder, device=trainer.device, greedy=True, name=f"{std_ref_name}Bid")
            if sb.bidder is not None
            else HeuristicBidder(name="HeuristicBid")
        )
        std_ref_player = NeuralPolicyBot(sb.actors, device=trainer.device, greedy=True, use_bf16=trainer.use_bf16, name=std_ref_name)

    # Bidder used by current trainer during STANDARD evaluation
    cur_eval_bidder = (
        NeuralBidder(trainer.bidder_net, device=trainer.device, greedy=True, name="CurBid")
        if trainer.bidder_net is not None
        else (std_ref_bidder if std_ref_bidder is not None else HeuristicBidder(name="HeuristicBid"))
    )

    heuristic_bot = HeuristicBot(name="HeuristicBot")
    random_bot = RandomBot(seed=9999, name="RandomBot")

    best_primary_wr = -1.0
    best_std_score = -1e9
    t_start = time.perf_counter()

    try:
        while trainer.update_count < args.total_updates:
            prior_tau, roll_m = trainer.collect_rollout()
            upd_m = trainer.update(prior_tau)
            all_m = {**roll_m, **upd_m}

            step = trainer.total_decision_steps
            for k, v in all_m.items():
                writer.add_scalar(k, v, step)

            # Console summary with elapsed time & ETA
            ent_str = "/".join(f"{all_m.get(f'{s}/norm_logic_entropy', 0.0):.3f}" for s in SEAT_NAMES)
            kl_avg = sum(all_m.get(f"{s}/approx_kl", 0.0) for s in SEAT_NAMES) / 4.0
            total_cycle_sec = all_m["perf/rollout_sec"] + all_m["perf/update_sec"]
            eff_sps = (cfg.steps_per_seat * 4) / max(total_cycle_sec, 1e-6)
            w2_ent = all_m.get("diag/w_ge2_free_norm_logic_entropy", float("nan"))
            w2_burn = all_m.get("diag/w_ge2_free_voluntary_burn_rate", float("nan")) * 100.0
            elap_h = (time.perf_counter() - t_start) / 3600.0
            rem_upd = max(0, args.total_updates - trainer.update_count)
            eta_h = (elap_h / max(1, trainer.update_count)) * rem_upd

            aux_str = (
                f" | Aux(g={all_m.get('aux/nll_gain', 0.0):+.3f},bF1={all_m.get('aux/bomb_f1', 0.0):.2f},w={all_m.get('aux/coef', 0.0):.2f})"
                if cfg.use_aux_belief
                else ""
            )
            ht_str = (
                f" | HT(sc={all_m.get('train/human_table_hero_score', 0.0):+.2f},"
                f"LL={all_m.get('train/human_table_ll_wr', 0.0)*100:4.1f}%,"
                f"P={all_m.get('train/human_table_p_wr', 0.0)*100:4.1f}%)"
                if cfg.human_table_ratio > 0.0 and "train/human_table_hero_score" in all_m
                else ""
            )
            print(
                f"[Upd {trainer.update_count:04d}/{args.total_updates} | {elap_h:4.2f}h (ETA {eta_h:4.2f}h) | "
                f"Steps {step/1e6:6.2f}M | Roll {all_m['perf/rollout_sec']:.1f}s Upd {all_m['perf/update_sec']:.1f}s ({eff_sps/1e3:.1f}k/s)] "
                f"BCE={all_m.get('critic/bce_loss', 0.0):.4f} EV={all_m.get('critic/explained_variance', 0.0):+.3f} | "
                f"LL_WR={all_m.get('train/selfplay_landlord_win_rate', 0.0)*100:4.1f}% | "
                f"Ent={ent_str} KL={kl_avg:.4f} | "
                f"W>=2(ent={w2_ent:.3f}, burn={w2_burn:4.1f}%) | "
                f"maxA={int(all_m.get('diag/max_actions_seen', 0))} tau={prior_tau:.2f}{aux_str}{ht_str}",
                flush=True,
            )

            # Periodic Duplicate Evaluation & checkpointing
            if args.eval_interval > 0 and (
                trainer.update_count % args.eval_interval == 0 or trainer.update_count == args.total_updates
            ):
                eval_bot = trainer.make_eval_bot(greedy=True, name=f"{args.run_name}_u{trainer.update_count}")
                trainer.save_checkpoint(ckpt_dir / "latest.pt")

                # 1) Primary RANDOM-mode evaluation (against play_v1 anchor if provided, else HeuristicBot)
                if anchor_bot is not None:
                    res_a = evaluator.evaluate(
                        agent_a=eval_bot,
                        agent_b=anchor_bot,
                        num_deals=args.eval_deals,
                        base_seed=500000,
                        anchor_elo_b=args.eval_anchor_elo,
                    )
                    print(f"  [Eval vs {anchor_name}] " + res_a.summary().replace("\n", "\n    "), flush=True)
                    writer.add_scalar(f"eval/vs_{anchor_name}_net_wr", res_a.net_win_rate_a, step)
                    writer.add_scalar(f"eval/vs_{anchor_name}_elo", res_a.elo_a, step)
                    if res_a.net_win_rate_a > best_primary_wr:
                        best_primary_wr = res_a.net_win_rate_a
                        trainer.save_checkpoint(ckpt_dir / f"best_vs_{anchor_name}.pt")
                        print(f"  -> Saved new best vs {anchor_name} ({best_primary_wr*100:.2f}%, Elo {res_a.elo_a:.1f})", flush=True)

                # 2) STANDARD 4-seat rotation evaluation against bid_joint_v2 (shared bidder)
                if std_ref_player is not None and std_ref_bidder is not None:
                    res_s = std_evaluator.evaluate(
                        bidder_a=cur_eval_bidder,
                        player_a=eval_bot,
                        bidder_b=std_ref_bidder,
                        player_b=std_ref_player,
                        num_deals=args.eval_std_deals,
                        base_seed=750000,
                        agent_a_name=f"{args.run_name}_u{trainer.update_count}",
                        agent_b_name=std_ref_name,
                    )
                    print(f"  [Std Eval vs {std_ref_name}] " + res_s.summary().replace("\n", "\n    "), flush=True)
                    writer.add_scalar(f"eval/std_vs_{std_ref_name}_score", res_s.mean_score_a_per_game, step)
                    writer.add_scalar(f"eval/std_vs_{std_ref_name}_wr", res_s.net_deal_win_rate_a, step)
                    if res_s.mean_score_a_per_game > best_std_score:
                        best_std_score = res_s.mean_score_a_per_game
                        trainer.save_checkpoint(ckpt_dir / f"best_std_vs_{std_ref_name}.pt")
                        print(f"  -> Saved new best STANDARD vs {std_ref_name} ({best_std_score:+.3f} pts/game)", flush=True)

                # 3) Optional HeuristicBot evaluation (unified anchor 1000.0)
                if anchor_bot is None or args.eval_vs_heuristic:
                    res_h = evaluator.evaluate(
                        agent_a=eval_bot,
                        agent_b=heuristic_bot,
                        num_deals=args.eval_deals,
                        base_seed=500000,
                        anchor_elo_b=1000.0,
                    )
                    print("  [Eval vs Heuristic] " + res_h.summary().replace("\n", "\n    "), flush=True)
                    writer.add_scalar("eval/vs_heuristic_net_wr", res_h.net_win_rate_a, step)
                    writer.add_scalar("eval/vs_heuristic_elo", res_h.elo_a, step)
                    if anchor_bot is None and res_h.net_win_rate_a > best_primary_wr:
                        best_primary_wr = res_h.net_win_rate_a
                        trainer.save_checkpoint(ckpt_dir / "best_vs_heuristic.pt")
                        print(f"  -> Saved new best checkpoint ({best_primary_wr*100:.2f}% vs HeuristicBot)", flush=True)

                if args.eval_vs_random:
                    res_r = evaluator.evaluate(
                        agent_a=eval_bot,
                        agent_b=random_bot,
                        num_deals=args.eval_deals,
                        base_seed=600000,
                        anchor_elo_b=1000.0,
                    )
                    print("  [Eval vs Random]    " + res_r.summary().replace("\n", "\n    "), flush=True)
                    writer.add_scalar("eval/vs_random_net_wr", res_r.net_win_rate_a, step)
                    writer.add_scalar("eval/vs_random_elo", res_r.elo_a, step)

                writer.flush()

    except KeyboardInterrupt:
        print("\n[Interrupted] Saving checkpoint before exit...", flush=True)
        trainer.save_checkpoint(ckpt_dir / "interrupted.pt")
    finally:
        writer.close()
        elapsed = time.perf_counter() - t_start
        print(
            f"Finished at update={trainer.update_count}, decision_steps={trainer.total_decision_steps:,}, "
            f"elapsed={elapsed:.1f}s.",
            flush=True,
        )


if __name__ == "__main__":
    main()
