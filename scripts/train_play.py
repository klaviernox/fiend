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

from fiend.bots import HeuristicBot, RandomBot
from fiend.eval import DuplicateEvaluator
from fiend.rl import CTDEPPOTrainer, PPOConfig, SEAT_NAMES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Milestone 3: Ningbo Dou Dizhu Phase-1 CTDE PPO Play Training")
    p.add_argument("--run-name", type=str, default="play_v1")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=14)
    p.add_argument("--history-window", type=int, default=24)
    p.add_argument("--max-voluntary-wild", type=int, default=4)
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
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--prior-tau-start", type=float, default=1.0)
    p.add_argument("--prior-tau-end", type=float, default=0.0)
    p.add_argument("--prior-tau-anneal-steps", type=int, default=2_000_000)
    p.add_argument("--selfplay-ratio", type=float, default=0.80)
    p.add_argument("--pool-max-size", type=int, default=20)
    p.add_argument("--pool-add-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--eval-deals", type=int, default=200)
    p.add_argument("--eval-vs-random", action="store_true", help="Also run Duplicate Eval vs RandomBot")
    p.add_argument("--resume", type=str, default="", help="Optional checkpoint path to resume from")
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
        pool_max_size=args.pool_max_size,
        pool_add_interval_updates=args.pool_add_interval,
        device=args.device,
        use_bf16=not args.no_bf16,
        checkpoint_dir=str(ckpt_dir / "pool"),
        log_dir=str(log_dir),
    )

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    trainer = CTDEPPOTrainer(cfg)
    if args.resume:
        trainer.load_checkpoint(args.resume, load_optimizers=True, reload_pool=True)
        print(
            f"[Resume] Loaded {args.resume} at update={trainer.update_count}, "
            f"decision_steps={trainer.total_decision_steps:,}, "
            f"active_tau={trainer.active_prior_tau:.3f}, pool_loaded={len(trainer.pool)}",
            flush=True,
        )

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
    heuristic_bot = HeuristicBot(name="HeuristicBot")
    random_bot = RandomBot(seed=9999, name="RandomBot")

    best_vs_heur = -1.0
    t_start = time.perf_counter()

    try:
        while trainer.update_count < args.total_updates:
            prior_tau, roll_m = trainer.collect_rollout()
            upd_m = trainer.update(prior_tau)
            all_m = {**roll_m, **upd_m}

            step = trainer.total_decision_steps
            for k, v in all_m.items():
                writer.add_scalar(k, v, step)

            # Console summary
            ent_str = "/".join(f"{all_m.get(f'{s}/norm_logic_entropy', 0.0):.3f}" for s in SEAT_NAMES)
            kl_avg = sum(all_m.get(f"{s}/approx_kl", 0.0) for s in SEAT_NAMES) / 4.0
            total_cycle_sec = all_m["perf/rollout_sec"] + all_m["perf/update_sec"]
            eff_sps = (cfg.steps_per_seat * 4) / max(total_cycle_sec, 1e-6)
            w2_ent = all_m.get("diag/w_ge2_free_norm_logic_entropy", float("nan"))
            w2_burn = all_m.get("diag/w_ge2_free_voluntary_burn_rate", float("nan")) * 100.0

            print(
                f"[Upd {trainer.update_count:04d} | Steps {step/1e6:6.2f}M | "
                f"Roll {all_m['perf/rollout_sec']:.1f}s Upd {all_m['perf/update_sec']:.1f}s ({eff_sps/1e3:.1f}k/s)] "
                f"BCE={all_m.get('critic/bce_loss', 0.0):.4f} EV={all_m.get('critic/explained_variance', 0.0):+.3f} | "
                f"LL_WR={all_m.get('train/selfplay_landlord_win_rate', 0.0)*100:4.1f}% | "
                f"Ent={ent_str} KL={kl_avg:.4f} | "
                f"W>=2(ent={w2_ent:.3f}, burn={w2_burn:4.1f}%) | "
                f"maxA={int(all_m.get('diag/max_actions_seen', 0))} tau={prior_tau:.2f}",
                flush=True,
            )

            # Periodic Duplicate Evaluation & checkpointing
            if args.eval_interval > 0 and (
                trainer.update_count % args.eval_interval == 0 or trainer.update_count == args.total_updates
            ):
                eval_bot = trainer.make_eval_bot(greedy=True, name=f"RL_upd{trainer.update_count}")
                res_h = evaluator.evaluate(
                    agent_a=eval_bot,
                    agent_b=heuristic_bot,
                    num_deals=args.eval_deals,
                    base_seed=500000,
                    anchor_elo_b=1902.9,  # Anchored to M2 2000-deal HeuristicBot Elo
                )
                print("  [Eval vs Heuristic] " + res_h.summary().replace("\n", "\n    "), flush=True)
                writer.add_scalar("eval/vs_heuristic_net_wr", res_h.net_win_rate_a, step)
                writer.add_scalar("eval/vs_heuristic_elo", res_h.elo_a, step)
                writer.add_scalar("eval/vs_heuristic_ll_wr", res_h.a_landlord_wins / res_h.num_deals, step)
                writer.add_scalar("eval/vs_heuristic_p_wr", res_h.a_peasant_wins / res_h.num_deals, step)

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

                trainer.save_checkpoint(ckpt_dir / "latest.pt")
                if res_h.net_win_rate_a > best_vs_heur:
                    best_vs_heur = res_h.net_win_rate_a
                    trainer.save_checkpoint(ckpt_dir / "best_vs_heuristic.pt")
                    print(f"  -> Saved new best checkpoint ({best_vs_heur*100:.2f}% vs HeuristicBot)", flush=True)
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
