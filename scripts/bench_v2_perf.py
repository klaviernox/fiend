from __future__ import annotations

import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from fiend import BiddingMode, GameState, STATE_FEAT_DIM
from fiend.models import HistoryEncoder, SeatActor, load_checkpoint_bundle
from fiend.search import BeliefSearchConfig, BeliefSearchEngine


def bench_history_encoders(device: torch.device, batch_size: int = 512, seq_len: int = 64, iters: int = 60) -> None:
    print(f"\n=== 1. HistoryEncoder Microbenchmark (B={batch_size}, L={seq_len}, d=128, BF16 on {device}) ===")
    hr = torch.zeros((batch_size, seq_len, 22), dtype=torch.uint8, device=device)
    hr[:, -40:, 0] = 1
    hr[:, -40:, 1] = torch.randint(0, 4, (batch_size, 40), dtype=torch.uint8, device=device)
    hr[:, -40:, 18] = torch.randint(0, 10, (batch_size, 40), dtype=torch.uint8, device=device)
    hl = torch.full((batch_size,), 40, dtype=torch.int32, device=device)

    configs = [
        ("GRU-1L (L=24 v1 baseline)", dict(hidden_dim=128, arch="gru", num_layers=1, slice_window=24)),
        ("GRU-1L (L=64)", dict(hidden_dim=128, arch="gru", num_layers=1)),
        ("GRU-2L (L=64)", dict(hidden_dim=128, arch="gru", num_layers=2)),
        ("PreLN-Transformer-2L (L=64, 4h)", dict(hidden_dim=128, arch="transformer", num_layers=2, num_heads=4, max_history_window=64)),
    ]

    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    for name, kw in configs:
        mod = HistoryEncoder(**kw).to(device)
        n_params = sum(p.numel() for p in mod.parameters())

        # Forward only (inference)
        mod.eval()
        with torch.no_grad(), amp_ctx:
            for _ in range(10):
                _ = mod(hr, hl)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), amp_ctx:
            for _ in range(iters):
                _ = mod(hr, hl)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Forward + Backward (training)
        mod.train()
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-4)
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                out = mod(hr, hl).sum()
            out.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                out = mod(hr, hl).sum()
            out.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        fb_ms = (time.perf_counter() - t0) * 1000.0 / iters

        print(f"  {name:34s} | params={n_params/1e3:6.1f}K | fwd={fwd_ms:5.2f} ms | fwd+bwd={fb_ms:5.2f} ms")


def bench_actor_sizes(device: torch.device, batch_size: int = 512, avg_actions: int = 50, seq_len: int = 64, iters: int = 40) -> None:
    print(f"\n=== 2. Full SeatActor Scaling (B={batch_size}, N={batch_size*avg_actions:,}, L={seq_len}, BF16) ===")
    N = batch_size * avg_actions
    sf = torch.randn((batch_size, STATE_FEAT_DIM), dtype=torch.float32, device=device)
    hr = torch.zeros((batch_size, seq_len, 22), dtype=torch.uint8, device=device)
    hr[:, -40:, 0] = 1
    hl = torch.full((batch_size,), 40, dtype=torch.int32, device=device)
    hands = torch.full((batch_size, 15), 2, dtype=torch.uint8, device=device)
    raw = torch.zeros((N, 20), dtype=torch.uint8, device=device)
    env_ids = torch.arange(batch_size, dtype=torch.int64, device=device).repeat_interleave(avg_actions)
    gcnt = torch.ones((N,), dtype=torch.int32, device=device)

    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    actor_cfgs = [
        ("v1-size (512d, 3blk, GRU-1L)", dict(backbone_dim=512, num_res_blocks=3, history_arch="gru", history_layers=1)),
        ("v2-mid  (512d, 3blk, TF-2L)", dict(backbone_dim=512, num_res_blocks=3, history_arch="transformer", history_layers=2)),
        ("v2-big  (768d, 4blk, GRU-2L)", dict(backbone_dim=768, num_res_blocks=4, history_arch="gru", history_layers=2)),
        ("v2-big  (768d, 4blk, TF-2L)", dict(backbone_dim=768, num_res_blocks=4, history_arch="transformer", history_layers=2)),
    ]

    for name, kw in actor_cfgs:
        actor = SeatActor(**kw).to(device)
        n_params = sum(p.numel() for p in actor.parameters())
        actor.train()
        opt = torch.optim.AdamW(actor.parameters(), lr=3e-4)

        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                loss = actor(sf, hr, hl, raw, hands, env_ids, gcnt).sum()
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                loss = actor(sf, hr, hl, raw, hands, env_ids, gcnt).sum()
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"  {name:30s} | params={n_params/1e6:5.2f}M | train step={step_ms:6.2f} ms ({batch_size/(step_ms/1000.0):,.0f} steps/s)")


def bench_search_latency(device: torch.device) -> None:
    play_ckpt = _REPO_ROOT / "checkpoints" / "bid_joint_v2" / "best_joint.pt"
    belief_ckpt = _REPO_ROOT / "checkpoints" / "belief_v1" / "best_belief.pt"
    if not play_ckpt.exists():
        print("\nSkipping real-checkpoint search latency bench (checkpoints/bid_joint_v2/best_joint.pt not found).")
        return

    print("\n=== 3. Phase-2 Optimized BeliefSearchEngine Latency (GPU Bucketing + Pinned H2D + Static Pool) ===")
    bundle = load_checkpoint_bundle(play_ckpt, device=device, belief_ckpt=belief_ckpt if belief_ckpt.exists() else None)

    # Collect 40 realistic mid-game states (where search triggers)
    states = []
    st = GameState()
    for seed in range(2000, 2060):
        st.reset(seed, BiddingMode.RANDOM)
        for _ in range(12):
            if st.done:
                break
            acts = st.legal_actions()
            st.step_play(acts[0], validate=False)
        if not st.done:
            acts = st.legal_actions()
            if len(acts) >= 6:
                st_copy = GameState()
                st_copy.reset(seed, BiddingMode.RANDOM)
                for _ in range(12):
                    if st_copy.done:
                        break
                    a0 = st_copy.legal_actions()
                    st_copy.step_play(a0[0], validate=False)
                states.append((st_copy, st_copy.legal_actions()))
        if len(states) >= 30:
            break

    for label, K, W, D in [
        ("Fast  (K=6, W=24, D=4)", 6, 24, 4),
        ("Full  (K=8, W=64, D=8)", 8, 64, 8),
    ]:
        cfg = BeliefSearchConfig(
            top_k=K,
            num_worlds=W,
            rollout_depth=D,
            skip_threshold=1.01,  # force every state to search for exact latency timing
            use_endgame_solver=True,
            endgame_card_threshold=28,
            history_window=24,
            num_threads=12,
            use_bf16=True,
            use_pinned_memory=True,
        )
        eng = BeliefSearchEngine(bundle.actors, bundle.critic, belief_net=bundle.belief, cfg=cfg, device=device)
        # Warmup 3 searches
        for s_w, a_w in states[:3]:
            eng.search_state(s_w, a_w)
        eng.reset_stats()

        for s_i, a_i in states[3:]:
            eng.search_state(s_i, a_i)
        avg_ms = eng.total_search_ms / max(1, eng.searched_decisions)
        print(f"  {label:24s} | avg={avg_ms:6.2f} ms / searched move (n={eng.searched_decisions})")

    # Also compare 4-seat search ply throughput on v2-big GRU-2L vs Transformer-2L (L=64)
    print("\n=== 4. 4-Seat Fused Search Ply Throughput (M=512, 4-seat split, L=64, BF16) ===")
    from fiend import RolloutBatch
    from fiend.models.batched_actor import Batched4SeatActor

    s0, a0 = states[0]
    rb = RolloutBatch(s0, a0[:8], None, 64, 42, 64, 4, 12)
    obs = rb.observe(True, False)
    M = rb.total_worlds
    for _ in range(5):
        obs = rb.step(np.zeros(M, dtype=np.int32), True, False)
    rel4 = np.arange(M, dtype=np.int8) % 4
    active = obs["dones"] == 0
    sf = torch.from_numpy(obs["state_feats"]).to(device)
    hr = torch.from_numpy(obs["history_raw"]).to(device)
    hl = torch.from_numpy(obs["history_lens"]).to(device)
    ha = torch.from_numpy(obs["hands"]).to(device)
    ra = torch.from_numpy(obs["raw_actions"]).to(device)
    ei = torch.from_numpy(obs["env_ids"]).to(device, dtype=torch.long)
    gc = torch.from_numpy(obs["action_group_counts"]).to(device)

    for label, kw in [
        ("v1-sz  (512d, 3blk, GRU-1L, L=24)", dict(backbone_dim=512, num_res_blocks=3, history_arch="gru", history_layers=1, history_slice_window=24)),
        ("v2-big (768d, 4blk, GRU-2L, L=64)", dict(backbone_dim=768, num_res_blocks=4, history_arch="gru", history_layers=2)),
        ("v2-big (768d, 4blk, TF-2L,  L=64)", dict(backbone_dim=768, num_res_blocks=4, history_arch="transformer", history_layers=2)),
    ]:
        acts_4 = [SeatActor(**kw).to(device).eval() for _ in range(4)]
        ba = Batched4SeatActor(acts_4).to(device=device, dtype=torch.bfloat16).eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(5):
                _ = ba.forward_all(sf, hr, hl, ha, ra, ei, gc, rel4, active, obs["offsets"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                _ = ba.forward_all(sf, hr, hl, ha, ra, ei, gc, rel4, active, obs["offsets"])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        print(f"  {label:36s} | {(t1 - t0) * 1000.0 / 30:5.2f} ms / 4-seat ply")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"FIEND v2 Performance & Architecture Microbenchmark on {device}")
    bench_history_encoders(device)
    bench_actor_sizes(device)
    bench_search_latency(device)


if __name__ == "__main__":
    main()
