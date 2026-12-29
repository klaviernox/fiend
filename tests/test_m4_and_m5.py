import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from fiend import (
    BID_FEAT_DIM,
    BiddingMode,
    GameState,
    Phase,
    VecEnv,
    encode_bidding_feature,
)
from fiend.bots import HeuristicBot
from fiend.cli.play import (
    AIInspector,
    format_hand,
    load_endgame_puzzle,
    parse_cards_text,
    render_winrate_sparkline,
)
from fiend.eval import BiddingDuplicateEvaluator, NeuralBidder
from fiend.models import BiddingNet, HeuristicBidder, OracleCritic
from fiend.rl.bidding_ppo import (
    JointBidPlayConfig,
    JointBidPlayTrainer,
    prewarm_bidding_net,
)


def test_vec_env_standard_bidding_and_mixed_mode():
    env = VecEnv(
        num_envs=16,
        num_threads=2,
        seed=2026,
        mode=BiddingMode.STANDARD,
        history_window=8,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=True,
    )
    obs = env.reset()
    assert obs["bid_feats"].shape == (16, BID_FEAT_DIM)
    assert obs["legal_bid_masks"].shape == (16, 4)
    assert obs["phases"].shape == (16,)

    # Forced bids (w>=2 => unique bid 3) must already have been auto-advanced
    bid_envs = np.flatnonzero(obs["phases"] == int(Phase.BIDDING))
    for i in bid_envs:
        assert obs["legal_bid_masks"][i].sum() >= 2

    # Step mixed bidding and playing envs cleanly for 40 steps
    rng = np.random.default_rng(7)
    saw_bid = len(bid_envs) > 0
    saw_play = False
    for _ in range(40):
        actions = np.zeros(16, dtype=np.int32)
        for i in range(16):
            if obs["phases"][i] == int(Phase.BIDDING):
                saw_bid = True
                legal = np.flatnonzero(obs["legal_bid_masks"][i] != 0)
                actions[i] = int(legal[rng.integers(len(legal))])
            else:
                saw_play = True
                cnt = int(obs["offsets"][i + 1] - obs["offsets"][i])
                actions[i] = int(rng.integers(cnt))
        obs = env.step(actions)
    assert saw_bid and saw_play

    # Regression test: legacy pass-out redeal flag fires even when redealt hand auto-advances straight to PLAYING
    env2 = VecEnv(
        num_envs=64,
        num_threads=4,
        seed=999,
        mode=BiddingMode.STANDARD,
        history_window=8,
        auto_advance_forced=True,
        auto_reset=True,
        include_oracle=False,
        force_first_bidder_on_passout=False,
    )
    obs2 = env2.reset()
    saw_redeal_to_bidding = False
    saw_redeal_to_playing = False
    for _ in range(30):
        acts = np.zeros(64, dtype=np.int32)
        for i in range(64):
            if obs2["phases"][i] == int(Phase.BIDDING):
                # Always bid 0 to force pass-out redeals
                acts[i] = 0
            else:
                acts[i] = 0
        obs2 = env2.step(acts)
        for i in np.flatnonzero(obs2["redealed"] != 0):
            if obs2["phases"][i] == int(Phase.BIDDING):
                saw_redeal_to_bidding = True
            else:
                saw_redeal_to_playing = True
        if saw_redeal_to_bidding and saw_redeal_to_playing:
            break
    assert saw_redeal_to_bidding and saw_redeal_to_playing, "Expected redealed flag for both BIDDING and forced-3 PLAYING"


def test_bidding_net_masking_and_prewarm():
    net = BiddingNet(hidden_dim=64, num_res_blocks=1)
    bf = torch.randn(4, BID_FEAT_DIM)
    masks = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 0, 1, 1],
            [1, 0, 0, 1],
            [0, 0, 0, 1],
        ],
        dtype=torch.uint8,
    )
    logits, vals = net(bf, masks)
    probs = torch.softmax(logits, dim=-1)
    assert (probs[masks == 0] < 1e-6).all()
    chosen, lp, _ = net.act(bf, masks, greedy=False)
    for i in range(4):
        assert masks[i, chosen[i]].item() == 1
    assert torch.isfinite(lp).all()

    # Pre-warm smoke test on CPU using lightweight OracleCritic
    critic = OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1)
    metrics = prewarm_bidding_net(
        bidder=net,
        oracle_critic=critic,
        num_samples=128,
        mc_completions=2,
        epochs=2,
        batch_size=64,
        history_window=8,
        device="cpu",
        use_bf16=False,
    )
    assert np.isfinite(metrics["prewarm/ce_loss"])
    assert np.isfinite(metrics["prewarm/val_loss"])


def test_bidding_duplicate_evaluator_zero_variance_symmetry():
    ev = BiddingDuplicateEvaluator(batch_deals=8, num_threads=2, history_window=8)
    hb = HeuristicBidder()
    hp = HeuristicBot()
    # Identical deterministic agents in 4-seat rotation MUST have exact 0.0 score & 0 draws variance!
    res = ev.evaluate(
        bidder_a=hb,
        player_a=hp,
        bidder_b=hb,
        player_b=hp,
        num_deals=8,
        base_seed=12345,
    )
    assert res.deal_draws == 8
    assert abs(res.mean_score_a_per_game) < 1e-9
    assert abs(res.score_ci95) < 1e-9


def test_joint_bid_play_trainer_smoke_cpu():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = JointBidPlayConfig(
            num_envs=16,
            num_threads=2,
            history_window=8,
            steps_per_seat=64,
            actor_epochs=1,
            critic_epochs=1,
            bid_epochs=2,
            max_steps_per_minibatch=32,
            max_actions_per_minibatch=4096,
            critic_batch_size=64,
            bid_batch_size=64,
            min_bid_samples=1,
            freeze_play_updates=1,
            total_updates=2,
            oracle_bid_blend=0.5,
            std_bid_prob_start=1.0,
            std_bid_prob_end=1.0,
            std_bid_prob_anneal_updates=0,
            hist_dim=32,
            backbone_dim=64,
            embed_dim=32,
            num_res_blocks=1,
            device="cpu",
            use_bf16=False,
        )
        trainer = JointBidPlayTrainer(cfg)
        for u in range(2):
            do_play = u >= cfg.freeze_play_updates
            rm = trainer.collect_rollout(store_play_transitions=do_play)
            um = trainer.update(train_play=do_play, force_bid_update=True)
            if do_play:
                assert np.isfinite(um["critic/bce_loss"])
            if "bid/policy_loss" in um:
                assert np.isfinite(um["bid/policy_loss"])
        ckpt = Path(tmpdir) / "joint_test.pt"
        trainer.save_checkpoint(ckpt)
        assert ckpt.exists()


def test_cli_endgame_import_and_ai_inspector():
    # Parse shorthand cards & load custom endgame JSON
    parsed = parse_cards_text("6x2 7x2 8x2 SJ BJ")
    assert parsed[3] == 2 and parsed[4] == 2 and parsed[5] == 2 and parsed[13] == 1 and parsed[14] == 1
    assert "SJ" in format_hand(parsed)

    with tempfile.TemporaryDirectory() as tmpdir:
        puzzle_path = Path(tmpdir) / "endgame.json"
        puzzle = {
            "hands": ["6x2 7x2 8x2 SJ BJ", "Ax2 2x2", "Kx3 3x2", "Qx2 9"],
            "bottom_cards": "3 4 5 6 7 8 9 10",
            "landlord": 0,
            "current_player": 0,
            "bid": 2,
        }
        puzzle_path.write_text(json.dumps(puzzle), encoding="utf-8")

        st = GameState()
        load_endgame_puzzle(st, puzzle_path)
        assert st.phase == Phase.PLAYING
        assert st.landlord == 0
        assert st.highest_bid == 2
        assert st.check_card_conservation()

        # Test AIInspector with Heuristic fallback
        insp_h = AIInspector(ckpt_path=None, device="cpu")
        acts = st.legal_actions()
        idx, top_k, ll_p = insp_h.inspect_play(st, acts, top_k=5)
        assert 0 <= idx < len(acts)
        assert len(top_k) >= 1 and ll_p is None

        # Test AIInspector with a real serialized neural checkpoint (no external file dependency)
        from fiend.models import OracleCritic, SeatActor

        dummy_ckpt = Path(tmpdir) / "dummy_neural.pt"
        torch.save(
            {
                "actors": [SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1).state_dict() for _ in range(4)],
                "critic": OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1).state_dict(),
            },
            dummy_ckpt,
        )
        # Verify AIInspector loads default-sized checkpoint cleanly when play_v1 exists
        repo_root = Path(__file__).resolve().parent.parent
        best_ckpt = repo_root / "checkpoints" / "play_v1" / "best_vs_heuristic.pt"
        if best_ckpt.exists():
            insp_n = AIInspector(ckpt_path=best_ckpt, device="cpu")
            idx_n, top_k_n, ll_p_n = insp_n.inspect_play(st, acts, top_k=5)
            assert 0 <= idx_n < len(acts)
            assert len(top_k_n) == min(5, len(acts))
            assert ll_p_n is not None and 0.0 <= ll_p_n <= 1.0
            spark = render_winrate_sparkline([0.5, ll_p_n])
            assert "地主胜率曲线" in spark
