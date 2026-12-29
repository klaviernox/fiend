from __future__ import annotations

import numpy as np
import torch

from fiend import BiddingMode, GameState, MAX_COUNTS, Phase, VecEnv
from fiend.bots import HeuristicBot
from fiend.cli.play import AIInspector, load_endgame_puzzle
from fiend.eval import BiddingDuplicateEvaluator
from fiend.models import OracleCritic, SeatActor, load_checkpoint_bundle
from fiend.rl.bidding_ppo import JointBidPlayConfig, JointBidPlayTrainer, prewarm_bidding_net
from fiend.rl.buffer import SeatRolloutBuffer
from fiend.rl.league import HistoricalOpponentPool
from fiend.rl.ppo import CTDEPPOTrainer, PPOConfig
from fiend.search import BeliefSearchConfig, BeliefSearchEngine


def test_bug1_truncated_rollout_preserves_bid_multiplier():
    """Truncated STANDARD 3-pt episodes must keep bid_weight=3.0, not hardcoded 1.0."""
    venv = VecEnv(8, seed=101, num_threads=2, mode=BiddingMode.STANDARD, history_window=16, include_oracle=True)
    obs = venv.reset()
    # Drive all 8 envs into PLAYING by bidding 3 on the very first bidder
    for _ in range(10):
        bmask = obs["phases"] == int(Phase.BIDDING)
        if not np.any(bmask):
            break
        acts = np.zeros(8, dtype=np.int32)
        acts[bmask] = 3
        obs = venv.step(acts)

    assert np.all(obs["phases"] == int(Phase.PLAYING))
    buf = SeatRolloutBuffer(seat_id=0, num_envs=8, history_window=16)
    ll_envs = np.flatnonzero(obs["relative_seats"] == 0)
    assert len(ll_envs) > 0
    buf.add_batch(
        obs=obs,
        env_indices=ll_envs,
        chosen_local=np.zeros(len(ll_envs), dtype=np.int32),
        old_log_probs=np.full(len(ll_envs), -0.5, dtype=np.float32),
        value_probs=np.full(len(ll_envs), 0.55, dtype=np.float32),
        is_selfplay=np.ones(len(ll_envs), dtype=bool),
    )
    # Finalize WITHOUT calling finish_episode (simulating rollout boundary truncation)
    buf.finalize(
        bootstrap_p_next=np.full(8, 0.60, dtype=np.float32),
        next_rel_seats=obs["relative_seats"],
        gae_lambda=0.95,
    )
    assert np.allclose(buf.bid_weights, 3.0), f"Expected truncated bid_weights=3.0, got {buf.bid_weights}"


class _AlwaysZeroBidder:
    name = "AlwaysZero"

    def select_bids(self, obs, env_indices):
        out = np.zeros(len(env_indices), dtype=np.int32)
        for j, ei in enumerate(env_indices):
            mask = obs["legal_bid_masks"][int(ei)]
            out[j] = 0 if mask[0] else int(np.flatnonzero(mask)[0])
        return out


class _AlwaysOneBidder:
    name = "AlwaysOne"

    def select_bids(self, obs, env_indices):
        out = np.zeros(len(env_indices), dtype=np.int32)
        for j, ei in enumerate(env_indices):
            mask = obs["legal_bid_masks"][int(ei)]
            out[j] = 1 if mask[1] else (0 if mask[0] else int(np.flatnonzero(mask)[0]))
        return out


def test_bug2_bidding_eval_settles_passout_as_zero():
    """All-zero pass-out deals must immediately settle at 0 score without unpaired redeal noise."""
    ev = BiddingDuplicateEvaluator(batch_deals=8, num_threads=2, history_window=16)
    bot = HeuristicBot()
    # Both AlwaysZero: any deal without a forced-3 double-wild hand passes out immediately -> exact 0 score
    res = ev.evaluate(_AlwaysZeroBidder(), bot, _AlwaysZeroBidder(), bot, num_deals=16, base_seed=5500)
    assert res.mean_score_a_per_game == 0.0
    assert res.deal_wins_a == 0 and res.deal_losses_a == 0
    # Asymmetric bidders: verify evaluator finishes cleanly and never hangs on pass-outs
    res_asym = ev.evaluate(_AlwaysOneBidder(), bot, _AlwaysZeroBidder(), bot, num_deals=12, base_seed=5500)
    assert res_asym.num_deals == 12


def test_bug3_pool_anchors_never_evicted_and_reservoir_works(tmp_path):
    """Pre-seeded anchors must never be evicted even after adding many snapshots."""
    actors = [SeatActor(hist_dim=16, backbone_dim=32, embed_dim=16, num_res_blocks=1) for _ in range(4)]
    anchor_paths = []
    for k in range(3):
        p = tmp_path / f"anchor_{k}.pt"
        torch.save({"step": k + 1, "active_prior_tau": 0.0, "actors": [a.state_dict() for a in actors]}, p)
        anchor_paths.append(p)

    pool = HistoricalOpponentPool(max_size=6, checkpoint_dir=tmp_path / "pool", seed=42, anchor_sample_prob=0.5)
    for p in anchor_paths:
        assert pool.add_from_checkpoint_path(p)
    assert len(pool.anchors) == 3

    for step in range(100, 3500, 100):
        pool.add_snapshot(step=step, actors=actors, prior_tau=0.0, save_to_disk=False)

    assert len(pool.anchors) == 3, "Permanent anchors must never be evicted!"
    assert len(pool.snapshots) == 3
    assert len(pool.reservoir) == 3
    assert len(pool) == 9

    seen_anchor = False
    seen_dyn = False
    for _ in range(40):
        res = pool.sample_into(actors)
        assert res is not None
        if res[0] in (1, 2, 3):
            seen_anchor = True
        else:
            seen_dyn = True
    assert seen_anchor and seen_dyn


def test_bug3_and_7_ppo_no_mid_episode_swap_and_warmstart_tau(tmp_path):
    """Verify (1) no mid-episode match-mode swap, (2) warm-start inherits mature tau=0.0."""
    cfg = PPOConfig(
        num_envs=16,
        num_threads=2,
        history_window=16,
        steps_per_seat=32,
        hist_dim=16,
        backbone_dim=32,
        embed_dim=16,
        num_res_blocks=1,
        prior_tau_start=1.0,
        prior_tau_end=0.0,
        selfplay_ratio=0.5,
        device="cpu",
        use_bf16=False,
        checkpoint_dir=str(tmp_path / "pool"),
        log_dir=str(tmp_path / "runs"),
    )
    trainer = CTDEPPOTrainer(cfg)
    # Save a mature checkpoint with active_prior_tau=0.0
    ckpt = tmp_path / "mature.pt"
    trainer.active_prior_tau = 0.0
    trainer.save_checkpoint(ckpt)

    # Warm-start a fresh trainer with default prior_tau_start=1.0 -> must inherit 0.0!
    trainer2 = CTDEPPOTrainer(cfg)
    assert trainer2.active_prior_tau == 1.0
    res = trainer2.warmstart_from_checkpoint(ckpt, preseed_pool_paths=[ckpt])
    assert res["pool_seeded"] == 1
    assert trainer2.active_prior_tau == 0.0
    assert trainer2.cfg.prior_tau_start == 0.0

    # Advance 2 steps so envs are mid-episode (history_lens > 0), then call _assign_rollout_match_modes
    trainer2.env_match_mode.fill(0)
    trainer2.collect_rollout()
    mid_envs = np.flatnonzero(trainer2.obs["history_lens"] > 0)
    if len(mid_envs) > 0:
        modes_before = trainer2.env_match_mode[mid_envs].copy()
        trainer2._assign_rollout_match_modes()
        # Modes of in-flight episodes must NOT change mid-episode!
        assert np.array_equal(trainer2.env_match_mode[mid_envs], modes_before)


def test_bug4_joint_bid_trainer_preserves_aux_belief(tmp_path):
    """JointBidPlayTrainer with use_aux_belief=True must load, train, and save aux heads intact."""
    actors = [
        SeatActor(hist_dim=16, backbone_dim=32, embed_dim=16, num_res_blocks=1, use_aux_belief=True)
        for _ in range(4)
    ]
    critic = OracleCritic(hist_dim=16, backbone_dim=32, num_res_blocks=1)
    play_ckpt = tmp_path / "play_aux.pt"
    torch.save(
        {
            "history_window": 16,
            "model_config": {"actor": actors[0].model_config, "critic": critic.model_config},
            "actors": [a.state_dict() for a in actors],
            "critic": critic.state_dict(),
        },
        play_ckpt,
    )

    cfg = JointBidPlayConfig(
        num_envs=16,
        num_threads=2,
        history_window=16,
        steps_per_seat=32,
        freeze_play_updates=0,
        total_updates=2,
        min_bid_samples=16,
        hist_dim=16,
        backbone_dim=32,
        embed_dim=16,
        num_res_blocks=1,
        use_aux_belief=True,
        aux_coef=0.25,
        device="cpu",
        use_bf16=False,
    )
    trainer = JointBidPlayTrainer(cfg)
    trainer.load_phase1_play_checkpoint(play_ckpt)
    trainer.collect_rollout(store_play_transitions=True)
    m = trainer.update(train_play=True, force_bid_update=True)
    assert any("aux_nll_gain" in k for k in m)

    out_ckpt = tmp_path / "joint_aux.pt"
    trainer.save_checkpoint(out_ckpt)
    bundle = load_checkpoint_bundle(out_ckpt, device="cpu")
    assert all(a.use_aux_belief for a in bundle.actors)
    assert bundle.bidder is not None


def test_bug5_setup_custom_playing_distributes_played_cards_and_protects_bottom():
    """setup_custom_playing must not dump all 73 played cards onto landlord and must preserve bottom constraints."""
    st = GameState()
    load_endgame_puzzle(st, "examples/endgame_puzzle.json")
    assert st.check_card_conservation()

    ll = int(st.landlord)
    for p in range(4):
        expected_init = 33 if p == ll else 25
        tot = sum(st.hands[p]) + sum(st.played_cards[p])
        assert tot == expected_init, f"Seat {p}: hand+played={tot} != {expected_init}"

    # Verify bottom cards still held by landlord are not falsely marked as played by landlord
    for r in range(15):
        if st.bottom_cards[r] > 0 and st.hands[ll][r] >= st.bottom_cards[r]:
            rem_bottom = int(st.bottom_cards[r]) - int(st.played_cards[ll][r])
            assert rem_bottom > 0, f"Bottom card rank {r} still held by LL was falsely marked played!"


def test_bug7_search_top_k_and_cli_aux_inspector(tmp_path):
    """Verify (1) single-stage fallback uses cfg.top_k, (2) CLI inspector detects & uses built-in aux head."""
    actors = [
        SeatActor(hist_dim=16, backbone_dim=32, embed_dim=16, num_res_blocks=1, use_aux_belief=True).eval()
        for _ in range(4)
    ]
    critic = OracleCritic(hist_dim=16, backbone_dim=32, num_res_blocks=1).eval()

    # When num_worlds <= sh_stage1_worlds, fallback single-stage must cap candidates by top_k=3 (not sh_stage1_top_k=12)
    scfg = BeliefSearchConfig(
        top_k=3,
        sh_stage1_top_k=12,
        sh_stage1_worlds=16,
        num_worlds=8,
        rollout_depth=1,
        skip_threshold=0.9999,
        use_endgame_solver=False,
        history_window=16,
        num_threads=2,
        use_bf16=False,
    )
    eng = BeliefSearchEngine(actors, critic, belief_net=None, cfg=scfg, device="cpu")
    assert eng.belief_source == "aux"
    st = GameState()
    st.reset(77, BiddingMode.RANDOM)
    res = eng.search_state(st, st.legal_actions())
    assert res.used_search
    assert len(res.candidates) <= 3

    # CLI AIInspector with aux-belief ckpt and belief_ckpt=None must show 内置Aux & return belief lines
    ckpt = tmp_path / "aux_cli.pt"
    torch.save(
        {
            "history_window": 16,
            "model_config": {"actor": actors[0].model_config, "critic": critic.model_config},
            "actors": [a.state_dict() for a in actors],
            "critic": critic.state_dict(),
        },
        ckpt,
    )
    insp = AIInspector(ckpt_path=ckpt, device="cpu", belief_ckpt=None, use_search=True, search_cfg=scfg)
    assert insp.has_aux_belief
    assert insp.belief_label == "内置Aux"
    lines = insp.inspect_belief(st)
    assert lines is not None and len(lines) == 3


def test_bug7_prewarm_bidding_smoke():
    from fiend.models import BiddingNet
    bidder = BiddingNet()
    critic = OracleCritic(hist_dim=16, backbone_dim=32, num_res_blocks=1).eval()
    m = prewarm_bidding_net(
        bidder, critic, num_samples=64, mc_completions=2, epochs=2, history_window=16, seed=7, device="cpu", use_bf16=False
    )
    assert np.isfinite(m["prewarm/val_loss"])
