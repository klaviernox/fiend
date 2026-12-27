import gc
import os
import tracemalloc

import numpy as np
import pytest
import torch

import fiend
from fiend import (
    ACTION_BYTES,
    ACTION_FEAT_DIM,
    HISTORY_ENTRY_BYTES,
    ORACLE_FEAT_DIM,
    STATE_FEAT_DIM,
    BiddingMode,
    Move,
    MoveType,
    VecEnv,
    generate_legal_actions,
    unpack_action_feature_cpu,
)
from fiend.bots import HeuristicBot, RandomBot
from fiend.eval import DuplicateEvaluator
from fiend.models import HISTORY_FEAT_DIM, ActionFeatureUnpacker, HistoryFeatureUnpacker


def make_hand(**counts: int) -> list[int]:
    name_to_idx = {
        "3": 0, "4": 1, "5": 2, "6": 3, "7": 4, "8": 5, "9": 6,
        "10": 7, "J": 8, "Q": 9, "K": 10, "A": 11, "2": 12,
        "SJ": 13, "BJ": 14,
    }
    hand = [0] * 15
    for k, v in counts.items():
        hand[name_to_idx[k]] = v
    return hand


def test_voluntary_wild_tagging_and_cutoff():
    # Case A: 333 44 + 2SJ -> TRIPLE_PAIR(3, 5) has d_min_logic = 0 (333 44)
    # So playing 333 44 has e=0, while playing 333 + 2SJ has e=2.
    hand = make_hand(**{"3": 3, "4": 2, "SJ": 2})
    acts_full = generate_legal_actions(hand, Move(), max_voluntary_wild=4)
    acts_e0 = generate_legal_actions(hand, Move(), max_voluntary_wild=0)

    tp_full = [a for a in acts_full if a.logic == Move(MoveType.TRIPLE_PAIR, 0, 5)]
    tp_e0 = [a for a in acts_e0 if a.logic == Move(MoveType.TRIPLE_PAIR, 0, 5)]

    by_phys = {tuple(a.phys): a.logic.voluntary_wild for a in tp_full}
    assert by_phys[tuple(make_hand(**{"3": 3, "4": 2}))] == 0
    assert by_phys[tuple(make_hand(**{"3": 3, "4": 1, "SJ": 1}))] == 1
    assert by_phys[tuple(make_hand(**{"3": 3, "SJ": 2}))] == 2
    assert len(tp_e0) == 1
    assert tuple(tp_e0[0].phys) == tuple(make_hand(**{"3": 3, "4": 2}))

    # Case B: 333 + 2SJ (no other natural cards) -> d_min_logic = 2, so 333 + 2SJ has e=0!
    hand_forced = make_hand(**{"3": 3, "SJ": 2})
    acts_forced_e0 = generate_legal_actions(hand_forced, Move(), max_voluntary_wild=0)
    tp_forced = [a for a in acts_forced_e0 if a.logic == Move(MoveType.TRIPLE_PAIR, 0, 5)]
    assert len(tp_forced) == 1
    assert tp_forced[0].logic.voluntary_wild == 0

    # Case C: Butterfly overlap with e=0 vs e>0
    hand_bf = make_hand(**{"3": 3, "4": 3, "5": 2, "6": 2, "SJ": 2})
    bf_full = [a for a in generate_legal_actions(hand_bf, Move(), 4) if a.logic == Move(MoveType.BUTTERFLY, 2, 2)]
    bf_e0 = [a for a in generate_legal_actions(hand_bf, Move(), 0) if a.logic == Move(MoveType.BUTTERFLY, 2, 2)]
    assert len(bf_full) > len(bf_e0) >= 1
    assert all(a.logic.voluntary_wild == 0 for a in bf_e0)


def test_vec_env_shapes_groups_and_forced_advance():
    B = 32
    L = 24
    env = VecEnv(
        num_envs=B,
        num_threads=4,
        seed=2026,
        mode=BiddingMode.RANDOM,
        history_window=L,
        max_voluntary_wild=4,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=True,
    )
    obs = env.reset()
    rng = np.random.default_rng(7)
    total_forced = 0

    for step_idx in range(60):
        assert obs["state_feats"].shape == (B, STATE_FEAT_DIM)
        assert obs["oracle_feats"].shape == (B, ORACLE_FEAT_DIM)
        assert obs["history_raw"].shape == (B, L, HISTORY_ENTRY_BYTES)
        assert obs["history_lens"].shape == (B,)
        assert obs["hands"].shape == (B, 15)
        assert obs["offsets"].shape == (B + 1,)

        n_act = int(obs["offsets"][-1])
        assert obs["raw_actions"].shape == (n_act, ACTION_BYTES)
        assert obs["env_ids"].shape == (n_act,)
        assert obs["logic_group_ids"].shape == (n_act,)
        assert obs["action_group_counts"].shape == (n_act,)

        # Every active env must have >= 2 legal actions (auto_advance_forced=True)
        counts_per_env = np.diff(obs["offsets"])
        assert np.all(counts_per_env >= 2), f"Found forced state at step {step_idx}"

        # Verify contiguous logic grouping and exact group counts
        total_groups = int(obs["num_logic_groups"].sum())
        assert obs["group_env_ids"].shape == (total_groups,)

        for i in range(B):
            a0, a1 = int(obs["offsets"][i]), int(obs["offsets"][i + 1])
            env_acts = obs["raw_actions"][a0:a1]
            gids = obs["logic_group_ids"][a0:a1]
            gcnts = obs["action_group_counts"][a0:a1]

            # Check non-decreasing contiguous group IDs & matching counts
            uniq_g, counts = np.unique(gids, return_counts=True)
            assert len(uniq_g) == int(obs["num_logic_groups"][i])
            assert np.all(np.diff(gids) >= 0)
            # Check distinct M_logic keys count equals num_logic_groups[i]
            logic_keys = {tuple(row[16:19].tolist()) for row in env_acts}
            assert len(logic_keys) == len(uniq_g)
            # Check each action's action_group_counts matches its group's size
            gid_to_cnt = dict(zip(uniq_g.tolist(), counts.tolist()))
            for g, c in zip(gids.tolist(), gcnts.tolist()):
                assert c == gid_to_cnt[g]

            # Check state_feats card conservation: own_hand + unseen + sum(played) == 108
            sf = obs["state_feats"][i]
            own_sum = sf[0:108].sum()
            unseen_sum = sf[216:324].sum()
            played_sum = sf[324:756].sum()
            assert abs((own_sum + unseen_sum + played_sum) - 108.0) < 1e-4

            # Check oracle_feats private hands sum == unseen_sum
            of = obs["oracle_feats"][i]
            assert np.allclose(of[:STATE_FEAT_DIM], sf)
            other_hands_sum = of[STATE_FEAT_DIM:ORACLE_FEAT_DIM].sum()
            assert abs(other_hands_sum - unseen_sum) < 1e-4

        # Pick random actions and step
        chosen = np.array([rng.integers(int(c)) for c in counts_per_env], dtype=np.int32)
        obs = env.step(chosen)
        total_forced += int(obs["forced_steps"].sum())

    # Over 60 steps x 32 envs, forced moves MUST have occurred and been auto-advanced
    assert total_forced > 100


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_gpu_20b_unpacker_exact_alignment(device: str):
    env = VecEnv(
        num_envs=16,
        num_threads=4,
        seed=777,
        mode=BiddingMode.RANDOM,
        history_window=24,
        max_voluntary_wild=4,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=True,
    )
    obs = env.reset()
    rng = np.random.default_rng(99)
    # Step a few times so history_raw is populated too
    for _ in range(15):
        counts = np.diff(obs["offsets"])
        obs = env.step(np.array([rng.integers(int(c)) for c in counts], dtype=np.int32))

    unpacker = ActionFeatureUnpacker().to(device)
    hist_unpacker = HistoryFeatureUnpacker().to(device)

    raw_t = torch.from_numpy(obs["raw_actions"]).to(device)
    hands_t = torch.from_numpy(obs["hands"]).to(device)
    env_ids_t = torch.from_numpy(obs["env_ids"]).to(device)
    gcnts_t = torch.from_numpy(obs["action_group_counts"]).to(device)

    unpacked_fp32 = unpacker(raw_t, hands_t, env_ids_t, gcnts_t, dtype=torch.float32).cpu().numpy()
    assert unpacked_fp32.shape == (len(obs["raw_actions"]), ACTION_FEAT_DIM)

    # Compare against C++ reference unpack_action_feature_cpu on sampled actions across all envs
    sample_indices = np.linspace(0, len(obs["raw_actions"]) - 1, min(200, len(obs["raw_actions"])), dtype=int)
    for idx in sample_indices:
        row = obs["raw_actions"][idx]
        env_i = int(obs["env_ids"][idx])
        hand = obs["hands"][env_i].tolist()
        mv = Move(MoveType(int(row[16])), int(row[17]), int(row[18]), int(row[19]))
        act = fiend.Action(row[:15].tolist(), mv)
        ref = unpack_action_feature_cpu(act, hand, int(obs["action_group_counts"][idx]))
        max_err = float(np.max(np.abs(unpacked_fp32[idx] - ref)))
        assert max_err < 1e-6, f"Mismatch at idx={idx}, max_err={max_err}"

    # Verify BF16 forward produces finite values on device
    unpacked_bf16 = unpacker(raw_t, hands_t, env_ids_t, gcnts_t, dtype=torch.bfloat16)
    assert unpacked_bf16.dtype == torch.bfloat16
    assert torch.isfinite(unpacked_bf16).all()

    # Verify HistoryFeatureUnpacker shapes and padding zeroing
    hist_t = torch.from_numpy(obs["history_raw"]).to(device)
    hist_feats = hist_unpacker(hist_t, dtype=torch.float32)
    assert hist_feats.shape == (16, 24, HISTORY_FEAT_DIM)
    assert torch.isfinite(hist_feats).all()
    # Leading padding slots (valid == 0) must be identically zero
    pad_mask = (hist_t[..., 0] == 0)
    if pad_mask.any():
        assert (hist_feats[pad_mask] == 0).all()


def test_vec_env_no_memory_leak():
    env = VecEnv(
        num_envs=64,
        num_threads=8,
        seed=123,
        mode=BiddingMode.RANDOM,
        history_window=24,
        max_voluntary_wild=4,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=True,
    )
    rng = np.random.default_rng(1)
    obs = env.reset()

    # Warmup
    for _ in range(50):
        counts = np.diff(obs["offsets"])
        obs = env.step(np.array([rng.integers(int(c)) for c in counts], dtype=np.int32))
    gc.collect()
    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()

    for _ in range(500):
        counts = np.diff(obs["offsets"])
        obs = env.step(np.array([rng.integers(int(c)) for c in counts], dtype=np.int32))
    del obs
    gc.collect()
    snap2 = tracemalloc.take_snapshot()
    tracemalloc.stop()

    # Python heap growth should be tiny (< 1 MB) across 500 batched steps
    diff_bytes = sum(stat.size_diff for stat in snap2.compare_to(snap1, "lineno"))
    assert diff_bytes < 1024 * 1024, f"Potential memory leak detected: {diff_bytes} bytes"


def test_duplicate_evaluator_smoke_and_heuristic_dominates_random():
    evaluator = DuplicateEvaluator(batch_deals=32, num_threads=8, include_oracle=False)
    res = evaluator.evaluate(
        agent_a=HeuristicBot(),
        agent_b=RandomBot(seed=42),
        num_deals=100,
        base_seed=50000,
    )
    assert res.num_deals == 100
    assert res.pair_wins_a + res.pair_draws + res.pair_losses_a == 100
    assert res.net_win_rate_a > 0.85, f"HeuristicBot should dominate RandomBot, got {res.summary()}"
