from __future__ import annotations

import torch

from fiend.models.actor import SeatActor
from fiend.models.critic import OracleCritic
from fiend.rl.distill import (
    DistillCollectConfig,
    DistillTrainConfig,
    collect_search_distill_dataset,
    train_search_distillation,
    train_search_distillation_shards,
)


def test_search_distill_collect_and_train_smoke(tmp_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actors = [
        SeatActor(
            hist_dim=32,
            backbone_dim=64,
            embed_dim=32,
            num_res_blocks=1,
            history_arch="transformer",
            history_layers=1,
            history_heads=2,
            max_history_window=16,
            use_aux_belief=True,
        ).to(device).eval()
        for _ in range(4)
    ]
    critic = OracleCritic(
        hist_dim=32,
        backbone_dim=64,
        num_res_blocks=1,
        history_arch="transformer",
        history_layers=1,
        history_heads=2,
        max_history_window=16,
    ).to(device).eval()

    ccfg = DistillCollectConfig(
        target_samples=64,
        shard_size=32,
        num_envs=8,
        num_threads=2,
        history_window=16,
        standard_bid_prob=0.0,
        close_lo=0.0,
        close_hi=1.0,
        skip_threshold=0.999,
        endgame_skip_threshold=1.0,
        midgame_lo=0.0,
        midgame_hi=1.0,
        sh_stage1_top_k=6,
        sh_stage1_worlds=4,
        sh_stage1_depth=2,
        sh_stage2_top_k=2,
        num_worlds=6,
        rollout_depth=2,
        seed=707,
        device=device,
        use_bf16=False,
    )
    shard_paths, cstats = collect_search_distill_dataset(
        actors, critic, ccfg, log_every=1000, shard_dir=tmp_path / "shards"
    )
    assert int(cstats["total_samples"]) == 64
    assert len(shard_paths) == 2

    tcfg = DistillTrainConfig(
        epochs=2,
        lr=1e-3,
        lr_end=1e-4,
        max_steps_per_minibatch=16,
        max_actions_per_minibatch=8192,
        val_frac=0.25,
        seed=707,
        device=device,
        use_bf16=False,
    )
    tmetrics = train_search_distillation_shards(
        actors, [(shard_paths[0], 1.0), (shard_paths[1], 1.5)], tcfg
    )
    assert tmetrics["elapsed_sec"] >= 0.0
    for a in actors:
        for p in a.parameters():
            assert torch.isfinite(p).all()
