from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from fiend import BiddingMode, Phase, VecEnv
from fiend.bots.policy_bot import slice_ragged_obs_to_device
from fiend.models import BeliefNet, BiddingNet, HeuristicBidder, SeatActor, load_checkpoint_bundle
from fiend.models.ragged import segmented_sample


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BeliefNet via online self-play supervision")
    p.add_argument("--run-name", type=str, default="belief_v1")
    p.add_argument(
        "--play-ckpt",
        type=str,
        default=str(_REPO_ROOT / "checkpoints" / "fiend_v2" / "latest.pt"),
        help="Checkpoint containing 4 SeatActors (and optionally BiddingNet)",
    )
    p.add_argument(
        "--bidder-ckpt",
        type=str,
        default="",
        help="Optional separate checkpoint providing BiddingNet when play-ckpt has no bidder",
    )
    p.add_argument("--mode", type=str, default="standard", choices=["random", "standard"])
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=14)
    p.add_argument("--history-window", type=int, default=64)
    p.add_argument("--history-arch", type=str, default="transformer", choices=["gru", "transformer"])
    p.add_argument("--history-layers", type=int, default=2)
    p.add_argument("--backbone-dim", type=int, default=512)
    p.add_argument("--num-res-blocks", type=int, default=3)
    p.add_argument("--total-steps", type=int, default=2_000_000, help="Total training transitions")
    p.add_argument("--collect-batch-steps", type=int, default=16384, help="Transitions per training round")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--epochs-per-round", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-end", type=float, default=5e-5)
    p.add_argument("--val-samples", type=int, default=16384)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


@torch.no_grad()
def collect_supervised_chunk(
    vec_env: VecEnv,
    obs: dict,
    actors: list[SeatActor],
    bidder_net: BiddingNet | None,
    heur_bidder: HeuristicBidder,
    target_samples: int,
    device: torch.device,
    use_bf16: bool,
    greedy_play: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect `target_samples` imperfect-info playing observations + true opponent hands."""
    states_list, hist_list, hlen_list, opp_list = [], [], [], []
    collected = 0
    B = vec_env.num_envs
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)

    while collected < target_samples:
        phases = obs["phases"]
        actions = np.zeros(B, dtype=np.int32)

        bid_envs = np.flatnonzero(phases == int(Phase.BIDDING))
        if len(bid_envs) > 0:
            if bidder_net is not None:
                bf = torch.from_numpy(obs["bid_feats"][bid_envs]).to(device, non_blocking=True)
                mk = torch.from_numpy(obs["legal_bid_masks"][bid_envs]).to(device, non_blocking=True)
                c_bid, _, _ = bidder_net.act(bf, mk, greedy=False)
                actions[bid_envs] = c_bid.cpu().numpy()
            else:
                actions[bid_envs] = heur_bidder.select_bids(obs, bid_envs)

        play_envs = np.flatnonzero(phases == int(Phase.PLAYING))
        if len(play_envs) > 0:
            # Record supervised belief labels from oracle_feats
            states_list.append(obs["state_feats"][play_envs].copy())
            hist_list.append(obs["history_raw"][play_envs].copy())
            hlen_list.append(obs["history_lens"][play_envs].copy())
            o_t = torch.from_numpy(obs["oracle_feats"][play_envs])
            opp_hands = BeliefNet.extract_opponent_hands_from_oracle(o_t).numpy().astype(np.uint8)
            opp_list.append(opp_hands)
            collected += len(play_envs)

            rel_play = obs["relative_seats"][play_envs]
            with amp_ctx:
                for seat in range(4):
                    sm = rel_play == seat
                    if not np.any(sm):
                        continue
                    s_envs = play_envs[sm]
                    batch = slice_ragged_obs_to_device(obs, s_envs, device, include_groups=False)
                    eff_logits = actors[seat](
                        batch["state_feats"],
                        batch["history_raw"],
                        batch["history_lens"],
                        batch["raw_actions"],
                        batch["hands"],
                        batch["env_ids"],
                        batch["action_group_counts"],
                        prior_tau=0.0,
                    )
                    c_loc, _ = segmented_sample(
                        eff_logits, batch["env_ids"], batch["offsets"], len(s_envs), greedy=greedy_play
                    )
                    actions[s_envs] = c_loc.cpu().numpy()

        obs = vec_env.step(actions)

    return (
        obs,
        np.concatenate(states_list, axis=0)[:target_samples],
        np.concatenate(hist_list, axis=0)[:target_samples],
        np.concatenate(hlen_list, axis=0)[:target_samples],
        np.concatenate(opp_list, axis=0)[:target_samples],
    )


@torch.no_grad()
def evaluate_belief(
    model: BeliefNet,
    val_states: np.ndarray,
    val_hist: np.ndarray,
    val_hlen: np.ndarray,
    val_opp: np.ndarray,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)
    n = len(val_states)
    agg: dict[str, float] = {}
    nb = 0
    # Also compute bomb-detection accuracy & positive recall
    bomb_tp = bomb_fp = bomb_fn = bomb_tn = 0

    for start in range(0, n, batch_size):
        sl = slice(start, min(n, start + batch_size))
        sf = torch.from_numpy(val_states[sl]).to(device, non_blocking=True)
        hr = torch.from_numpy(val_hist[sl]).to(device, non_blocking=True)
        hl = torch.from_numpy(val_hlen[sl]).to(device, non_blocking=True)
        op = torch.from_numpy(val_opp[sl]).to(device, dtype=torch.long, non_blocking=True)
        with amp_ctx:
            _, m = model.compute_loss(sf, hr, hl, op)
            preds = model.predict_full(sf, hr, hl)
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v
        nb += 1

        true_bomb = op[:, :, :13] >= 4
        pred_bomb = preds["bomb_probs"] >= 0.5
        bomb_tp += int((pred_bomb & true_bomb).sum().item())
        bomb_fp += int((pred_bomb & (~true_bomb)).sum().item())
        bomb_fn += int(((~pred_bomb) & true_bomb).sum().item())
        bomb_tn += int(((~pred_bomb) & (~true_bomb)).sum().item())

    out = {f"val/{k.split('/')[-1]}": v / max(1, nb) for k, v in agg.items()}
    prec = bomb_tp / max(1, bomb_tp + bomb_fp)
    rec = bomb_tp / max(1, bomb_tp + bomb_fn)
    out["val/bomb_f1"] = 2.0 * prec * rec / max(1e-8, prec + rec)
    out["val/bomb_prec"] = prec
    out["val/bomb_rec"] = rec
    return out


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ckpt_dir = _REPO_ROOT / "checkpoints" / args.run_name
    log_dir = _REPO_ROOT / "runs" / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Load self-play generator models (supports both v1 802d and v2 886d checkpoints automatically)
    bundle = load_checkpoint_bundle(args.play_ckpt, device=device)
    actors = bundle.actors
    bidder_net = bundle.bidder
    if bidder_net is None and args.bidder_ckpt and Path(args.bidder_ckpt).exists():
        b_bundle = load_checkpoint_bundle(args.bidder_ckpt, device=device)
        bidder_net = b_bundle.bidder
    heur_bidder = HeuristicBidder()

    mode = BiddingMode.STANDARD if args.mode == "standard" else BiddingMode.RANDOM
    train_env = VecEnv(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        seed=args.seed,
        mode=mode,
        history_window=args.history_window,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=True,
    )
    val_env = VecEnv(
        num_envs=128,
        num_threads=min(12, args.num_threads),
        seed=args.seed + 777777,
        mode=mode,
        history_window=args.history_window,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=True,
    )

    print(f"=== Training BeliefNet ({args.run_name}) on {device} (BF16={use_bf16}, mode={args.mode}) ===", flush=True)
    val_obs = val_env.reset()
    _, val_s, val_h, val_hl, val_op = collect_supervised_chunk(
        val_env, val_obs, actors, bidder_net, heur_bidder, args.val_samples, device, use_bf16, greedy_play=True
    )
    print(f"  Collected {len(val_s):,} unseen validation states.", flush=True)

    belief_net = BeliefNet(
        backbone_dim=args.backbone_dim,
        num_res_blocks=args.num_res_blocks,
        history_arch=args.history_arch,
        history_layers=args.history_layers,
        max_history_window=max(64, args.history_window),
    ).to(device)
    n_params = sum(p.numel() for p in belief_net.parameters())
    print(f"  BeliefNet params: {n_params/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(belief_net.parameters(), lr=args.lr, weight_decay=1e-4)
    writer = SummaryWriter(log_dir=str(log_dir))
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)

    obs = train_env.reset()
    total_rounds = max(1, args.total_steps // args.collect_batch_steps)
    best_val_nll = 1e9
    t0 = time.perf_counter()

    for rnd in range(1, total_rounds + 1):
        tr0 = time.perf_counter()
        obs, tr_s, tr_h, tr_hl, tr_op = collect_supervised_chunk(
            train_env, obs, actors, bidder_net, heur_bidder, args.collect_batch_steps, device, use_bf16, greedy_play=False
        )
        t_col = time.perf_counter() - tr0

        # Cosine LR schedule
        prog = (rnd - 1) / float(max(1, total_rounds - 1))
        cur_lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        belief_net.train()
        tu0 = time.perf_counter()
        last_m: dict[str, float] = {}
        n_tr = len(tr_s)
        for _ep in range(args.epochs_per_round):
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, args.batch_size):
                idx = perm[start : start + args.batch_size]
                sf = torch.from_numpy(tr_s[idx]).to(device, non_blocking=True)
                hr = torch.from_numpy(tr_h[idx]).to(device, non_blocking=True)
                hl = torch.from_numpy(tr_hl[idx]).to(device, non_blocking=True)
                op = torch.from_numpy(tr_op[idx]).to(device, dtype=torch.long, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with amp_ctx:
                    loss, m = belief_net.compute_loss(sf, hr, hl, op)
                loss.backward()
                nn.utils.clip_grad_norm_(belief_net.parameters(), 1.0)
                opt.step()
                last_m = m
        t_upd = time.perf_counter() - tu0

        seen = rnd * args.collect_batch_steps
        for k, v in last_m.items():
            writer.add_scalar(k, v, seen)
        writer.add_scalar("belief/lr", cur_lr, seen)

        if rnd % args.eval_interval == 0 or rnd == total_rounds or rnd == 1:
            vm = evaluate_belief(belief_net, val_s, val_h, val_hl, val_op, device, use_bf16)
            for k, v in vm.items():
                writer.add_scalar(k, v, seen)
            print(
                f"[Rnd {rnd:03d}/{total_rounds} | {seen/1e6:4.2f}M | Col {t_col:.1f}s Upd {t_upd:.1f}s] "
                f"Val NLL={vm['val/own_nll']:.4f} (Unif={vm['val/unif_nll']:.4f}, Gain={vm['val/nll_gain']:+.4f}) | "
                f"MAE={vm['val/mae_model']:.3f} (Unif={vm['val/mae_unif']:.3f}) | "
                f"Bomb F1={vm['val/bomb_f1']:.3f} (P={vm['val/bomb_prec']:.2f}, R={vm['val/bomb_rec']:.2f})",
                flush=True,
            )
            save_payload = {
                "step": seen,
                "model_config": belief_net.model_config,
                "belief": belief_net.state_dict(),
                "val_metrics": vm,
            }
            torch.save(save_payload, ckpt_dir / "latest.pt")
            if vm["val/own_nll"] < best_val_nll:
                best_val_nll = vm["val/own_nll"]
                torch.save(save_payload, ckpt_dir / "best_belief.pt")
            writer.flush()

    writer.close()
    print(f"Finished BeliefNet training in {time.perf_counter() - t0:.1f}s (best val NLL={best_val_nll:.4f}).", flush=True)


if __name__ == "__main__":
    main()
