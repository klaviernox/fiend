import tempfile

import numpy as np
import pytest
import torch

from fiend import ORACLE_FEAT_DIM, STATE_FEAT_DIM
from fiend.bots import RandomBot
from fiend.eval import DuplicateEvaluator
from fiend.models import OracleCritic, SeatActor
from fiend.rl import (
    CTDEPPOTrainer,
    PPOConfig,
    SeatRolloutBuffer,
    normalized_logical_marginal_entropy,
    segmented_log_softmax,
    segmented_sample,
)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_segmented_log_softmax_and_gradients(device: str):
    torch.manual_seed(0)
    lens = [2, 17, 5, 1, 100]
    B = len(lens)
    N = sum(lens)
    env_ids = torch.repeat_interleave(torch.arange(B, device=device), torch.tensor(lens, device=device))

    logits = torch.randn(N, device=device, dtype=torch.float32, requires_grad=True)
    # Add large shift to verify overflow stability
    logits_shifted = logits + 500.0
    lp, probs = segmented_log_softmax(logits_shifted, env_ids, B)

    # Compare per-segment against standard PyTorch log_softmax
    off = 0
    for b, ln in enumerate(lens):
        ref_lp = torch.log_softmax(logits[off : off + ln], dim=0)
        ref_p = torch.softmax(logits[off : off + ln], dim=0)
        assert torch.allclose(lp[off : off + ln], ref_lp, atol=1e-5)
        assert torch.allclose(probs[off : off + ln], ref_p, atol=1e-5)
        off += ln

    # Verify exact gradient match
    w = torch.randn(N, device=device)
    loss_seg = (lp * w).sum()
    grad_seg = torch.autograd.grad(loss_seg, logits, retain_graph=True)[0]

    ref_lps = []
    off = 0
    for ln in lens:
        ref_lps.append(torch.log_softmax(logits[off : off + ln], dim=0))
        off += ln
    loss_ref = (torch.cat(ref_lps) * w).sum()
    grad_ref = torch.autograd.grad(loss_ref, logits)[0]
    assert torch.allclose(grad_seg, grad_ref, atol=1e-5)


def test_segmented_sample_empirical_and_greedy():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    # 3 actions with known probs in 1 segment, replicated 4000 times in parallel
    base_logits = torch.tensor([0.0, 1.0, -0.5], device=device)
    target_probs = torch.softmax(base_logits, dim=0).cpu().numpy()

    B = 4000
    logits = base_logits.repeat(B)
    env_ids = torch.repeat_interleave(torch.arange(B, device=device), 3)
    offsets = torch.arange(0, 3 * (B + 1), 3, device=device)

    loc, _ = segmented_sample(logits, env_ids, offsets, B, greedy=False)
    emp = np.bincount(loc.cpu().numpy(), minlength=3) / float(B)
    assert np.allclose(emp, target_probs, atol=0.025), f"Empirical {emp} vs target {target_probs}"

    loc_g, _ = segmented_sample(logits, env_ids, offsets, B, greedy=True)
    assert (loc_g == 1).all()


def test_log_multiplicity_prior_and_logical_marginal_entropy():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Env 0: K=3 logical groups with wildly unequal variant counts [1, 5, 500]
    # Env 1: K=1 logical group with 100 variants (entropy MUST be 0!)
    # Env 2: K=2 logical groups with variant counts [1, 1]
    group_sizes = [1, 5, 500, 100, 1, 1]
    group_env_ids = torch.tensor([0, 0, 0, 1, 2, 2], dtype=torch.long, device=device)
    num_logic_groups = torch.tensor([3, 1, 2], dtype=torch.int32, device=device)

    logic_group_ids = torch.repeat_interleave(
        torch.arange(len(group_sizes), device=device),
        torch.tensor(group_sizes, device=device),
    )
    action_group_counts = torch.tensor(group_sizes, dtype=torch.int32, device=device)[logic_group_ids]
    env_ids = group_env_ids[logic_group_ids]
    N = len(logic_group_ids)

    # 1. With raw logits = 0 and tau = 1.0, each unique M_logic must have exact 1/K marginal prob -> norm_ent == 1.0!
    raw_logits = torch.zeros(N, device=device, requires_grad=True)
    eff_logits = raw_logits - 1.0 * torch.log(action_group_counts.float())
    _, probs = segmented_log_softmax(eff_logits, env_ids, 3)

    # Check exact 1/3 marginal prob for all 3 groups of Env 0
    g_probs = torch.zeros(len(group_sizes), device=device)
    g_probs.scatter_add_(0, logic_group_ids, probs)
    assert torch.allclose(g_probs[:3], torch.full((3,), 1.0 / 3.0, device=device), atol=1e-5)

    norm_ent = normalized_logical_marginal_entropy(probs, logic_group_ids, group_env_ids, num_logic_groups)
    assert torch.allclose(norm_ent, torch.tensor([1.0, 0.0, 1.0], device=device), atol=1e-5)

    # 2. Concentrating all mass of Env 0 into group 2 (500 variants) spread uniformly across all 500 variants ->
    #    Physical entropy is ln(500) = 6.21, but Logical Marginal Entropy MUST be 0.0!
    logits_cheat = torch.full((N,), -50.0, device=device)
    logits_cheat[logic_group_ids == 2] = 0.0
    logits_cheat.requires_grad_(True)
    _, probs_cheat = segmented_log_softmax(logits_cheat, env_ids, 3)
    ent_cheat = normalized_logical_marginal_entropy(probs_cheat, logic_group_ids, group_env_ids, num_logic_groups)
    assert ent_cheat[0].item() < 1e-5

    # 3. Verify gradient wrt physical split inside a single logical group is 0!
    logits_grad = torch.randn(N, device=device, requires_grad=True)
    _, probs_g = segmented_log_softmax(logits_grad, env_ids, 3)
    ent_g = normalized_logical_marginal_entropy(probs_g, logic_group_ids, group_env_ids, num_logic_groups)
    g = torch.autograd.grad(ent_g.sum(), logits_grad)[0]
    assert torch.isfinite(g).all()
    # Env 1 has K=1 -> gradient must be identically 0
    assert (g[env_ids == 1] == 0).all()


def test_probability_space_gae_and_action_budgeted_batching():
    # Manually check 3-step trajectory with p = [0.4, 0.6, 0.5], terminal z = 1.0, lambda = 0.9
    buf = SeatRolloutBuffer(seat_id=0, num_envs=2, history_window=4)
    # Build dummy obs dict for 2 envs
    def make_dummy_obs(lens):
        offsets = np.zeros(3, dtype=np.int32)
        np.cumsum(lens, out=offsets[1:])
        n = int(offsets[-1])
        return {
            "state_feats": np.zeros((2, STATE_FEAT_DIM), dtype=np.float32),
            "oracle_feats": np.zeros((2, ORACLE_FEAT_DIM), dtype=np.float32),
            "history_raw": np.zeros((2, 4, 22), dtype=np.uint8),
            "history_lens": np.zeros(2, dtype=np.int32),
            "hands": np.ones((2, 15), dtype=np.uint8),
            "offsets": offsets,
            "raw_actions": np.zeros((n, 20), dtype=np.uint8),
            "logic_group_ids": np.arange(n, dtype=np.int32),
            "action_group_counts": np.ones(n, dtype=np.int32),
            "num_logic_groups": np.asarray(lens, dtype=np.int32),
        }

    # Env 0: 3-step completed episode (win z=1.0); Env 1: 1-step truncated episode
    for p_val, ln in [(0.4, 10), (0.6, 5000), (0.5, 20)]:
        obs = make_dummy_obs([ln, 5])
        buf.add_batch(
            obs,
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int32),
            np.array([-1.0], dtype=np.float32),
            np.array([p_val], dtype=np.float32),
            np.array([True]),
        )
    buf.finish_episode(0, winner_team=1, bid_multiplier=1)  # LANDLORD win -> z = 1.0

    # Env 1: 1 step with p=0.3, truncated when next acting seat is Peasant (seat 1) with p_next=0.8
    # -> Seat 0 (Landlord) bootstrap must be 1.0 - 0.8 = 0.2!
    obs1 = make_dummy_obs([5, 30])
    buf.add_batch(
        obs1,
        np.array([1], dtype=np.int64),
        np.array([0], dtype=np.int32),
        np.array([-1.0], dtype=np.float32),
        np.array([0.3], dtype=np.float32),
        np.array([True]),
    )

    buf.finalize(
        bootstrap_p_next=np.array([0.5, 0.8], dtype=np.float32),
        next_rel_seats=np.array([0, 1], dtype=np.int8),
        gae_lambda=0.9,
    )

    # Analytical GAE check for Env 0:
    # t=2: d2 = 1.0 - 0.5 = 0.5 -> A2 = 0.5, target2 = 1.0
    # t=1: d1 = 0.5 - 0.6 = -0.1 -> A1 = -0.1 + 0.9*0.5 = 0.35, target1 = 0.95
    # t=0: d0 = 0.6 - 0.4 = 0.2 -> A0 = 0.2 + 0.9*0.35 = 0.515, target0 = 0.915
    assert np.allclose(buf.advantages[:3], [0.515, 0.35, 0.5], atol=1e-5)
    assert np.allclose(buf.p_targets[:3], [0.915, 0.95, 1.0], atol=1e-5)
    # Env 1 truncated: bootstrap = 1 - 0.8 = 0.2 -> A = 0.2 - 0.3 = -0.1, target = 0.2
    assert np.isclose(buf.advantages[3], -0.1, atol=1e-5)
    assert np.isclose(buf.p_targets[3], 0.2, atol=1e-5)
    assert np.all((buf.p_targets >= 0.0) & (buf.p_targets <= 1.0))

    # Action-Budgeted Minibatch check: max_actions=100 must isolate the 5000-action step into its own solo batch!
    rng = np.random.default_rng(0)
    seen_steps = 0
    saw_solo_5000 = False
    for mb in buf.iter_action_budgeted_minibatches(max_steps=10, max_actions=100, rng=rng, device=torch.device("cpu")):
        m = mb.state_feats.shape[0]
        n_act = mb.raw_actions.shape[0]
        seen_steps += m
        if n_act > 100:
            assert m == 1 and n_act == 5000
            saw_solo_5000 = True
    assert seen_steps == 4 and saw_solo_5000


def test_end_to_end_ctde_ppo_and_pool_smoke():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = PPOConfig(
            num_envs=32,
            num_threads=4,
            history_window=16,
            steps_per_seat=128,
            actor_epochs=2,
            critic_epochs=2,
            max_steps_per_minibatch=64,
            max_actions_per_minibatch=8192,
            critic_batch_size=128,
            pool_add_interval_updates=1,
            selfplay_ratio=0.75,
            prior_tau_start=1.0,
            prior_tau_end=0.0,
            prior_tau_anneal_steps=10000,
            backbone_dim=128,
            embed_dim=64,
            hist_dim=64,
            num_res_blocks=1,
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/runs",
        )
        trainer = CTDEPPOTrainer(cfg)

        # Update 1: 100% self-play (pool empty) -> adds snapshot 1
        tau1, m_roll1 = trainer.collect_rollout()
        # Before optimizer step, verify rollout old_log_probs == evaluate_actions new_log_probs (exact consistency!)
        b0 = trainer.buffers[0]
        rng = np.random.default_rng(0)
        mb0 = next(b0.iter_action_budgeted_minibatches(64, 8192, rng, trainer.device))
        trainer.actors[0].eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type=trainer.device.type, dtype=torch.bfloat16, enabled=trainer.use_bf16):
                new_lp, norm_ent = trainer.actors[0].evaluate_actions(
                    mb0.state_feats, mb0.history_raw, mb0.history_lens,
                    mb0.raw_actions, mb0.hands, mb0.env_ids, mb0.offsets,
                    mb0.chosen_actions, mb0.logic_group_ids, mb0.action_group_counts,
                    mb0.group_env_ids, mb0.num_logic_groups, prior_tau=tau1,
                )
        max_lp_diff = float((new_lp - mb0.old_log_probs).abs().max().item())
        assert max_lp_diff < 1e-2, f"Rollout vs Eval log_prob mismatch: {max_lp_diff}"
        assert torch.all((norm_ent >= 0.0) & (norm_ent <= 1.0))

        m_upd1 = trainer.update(tau1)
        assert len(trainer.pool) == 1
        assert trainer.pool.snapshots[0].prior_tau == pytest.approx(tau1)
        assert np.isfinite(m_upd1["critic/bce_loss"])
        for seat in range(4):
            assert np.isfinite(m_upd1[f"seat{seat}_{['LL','Down','Across','Up'][seat]}/policy_loss"])

        # Eval bot must inherit the exact calibrated active_prior_tau (not 0.0!)
        eval_bot1 = trainer.make_eval_bot(greedy=True)
        assert eval_bot1.prior_tau == pytest.approx(tau1)

        # Update 2: 75% self-play + 25% historical snapshot pool (evaluated at snapshot's tau1)
        tau2, m_roll2 = trainer.collect_rollout()
        assert m_roll2["train/pool_snap_step"] >= 0
        assert m_roll2["train/pool_snap_tau"] == pytest.approx(tau1)
        m_upd2 = trainer.update(tau2)
        assert len(trainer.pool) == 2

        # Save & reload checkpoint into a brand-new trainer -> verify pool & active_prior_tau reload from disk!
        ckpt_file = f"{tmpdir}/latest.pt"
        trainer.save_checkpoint(ckpt_file)

        resumed_trainer = CTDEPPOTrainer(cfg)
        assert len(resumed_trainer.pool) == 0
        resumed_trainer.load_checkpoint(ckpt_file, load_optimizers=True, reload_pool=True)
        assert resumed_trainer.update_count == 2
        assert resumed_trainer.active_prior_tau == pytest.approx(tau2)
        assert len(resumed_trainer.pool) == 2
        assert resumed_trainer.pool.snapshots[0].prior_tau == pytest.approx(tau1)
        assert resumed_trainer.pool.snapshots[1].prior_tau == pytest.approx(tau2)

        # Verify NeuralPolicyBot works seamlessly inside DuplicateEvaluator
        ev = DuplicateEvaluator(batch_deals=8, num_threads=4, history_window=16, include_oracle=False)
        res = ev.evaluate(resumed_trainer.make_eval_bot(greedy=True), RandomBot(seed=9), num_deals=8, base_seed=3000)
        assert res.num_deals == 8


def test_cosine_lr_and_entropy_schedule():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = PPOConfig(
            num_envs=8,
            num_threads=2,
            steps_per_seat=16,
            actor_lr=3e-4,
            actor_lr_end=5e-5,
            critic_lr=5e-4,
            critic_lr_end=1e-4,
            ent_coef=0.015,
            ent_coef_end=0.003,
            schedule_total_updates=100,
            schedule_decay_start_frac=0.40,
            backbone_dim=64,
            embed_dim=32,
            hist_dim=32,
            num_res_blocks=1,
            checkpoint_dir=f"{tmpdir}/ckpts",
            log_dir=f"{tmpdir}/runs",
        )
        trainer = CTDEPPOTrainer(cfg)
        # Before decay_start_frac (update 20 <= 40): constant initial values
        trainer.update_count = 20
        alr, clr, ent = trainer.current_lrs_and_ent_coef()
        assert alr == pytest.approx(3e-4)
        assert clr == pytest.approx(5e-4)
        assert ent == pytest.approx(0.015)

        # Mid-decay (update 70 -> halfway between 40 and 100 -> cosine midpoint = 0.5)
        trainer.update_count = 70
        alr_mid, clr_mid, ent_mid = trainer.current_lrs_and_ent_coef()
        assert alr_mid == pytest.approx(0.5 * (3e-4 + 5e-5))
        assert clr_mid == pytest.approx(0.5 * (5e-4 + 1e-4))
        assert ent_mid == pytest.approx(0.5 * (0.015 + 0.003))

        # End of schedule (update 100)
        trainer.update_count = 100
        alr_end, clr_end, ent_end = trainer.current_lrs_and_ent_coef()
        assert alr_end == pytest.approx(5e-5)
        assert clr_end == pytest.approx(1e-4)
        assert ent_end == pytest.approx(0.003)


def test_mode3_human_style_mixed_table_ppo():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = PPOConfig(
            num_envs=16,
            num_threads=4,
            history_window=24,
            standard_bid_prob=0.80,
            steps_per_seat=128,
            actor_epochs=1,
            critic_epochs=1,
            max_steps_per_minibatch=64,
            max_actions_per_minibatch=8192,
            critic_batch_size=64,
            selfplay_ratio=0.50,
            human_table_ratio=0.25,
            human_table_adv_weight=0.75,
            human_pool_heuristic_prob=0.25,
            pool_add_interval_updates=1,
            hist_dim=32,
            backbone_dim=64,
            embed_dim=32,
            num_res_blocks=1,
            use_aux_belief=True,
            aux_coef=0.25,
            device=device,
            use_bf16=(device == "cuda"),
            checkpoint_dir=f"{tmpdir}/pool",
            log_dir=f"{tmpdir}/runs",
        )
        trainer = CTDEPPOTrainer(cfg)
        assert trainer.human_pool is not None

        # Run 2 updates so both mode 0 (selfplay), mode 1/2 (hist pool), and mode 3 (human table) execute
        tau1, rm1 = trainer.collect_rollout()
        # Mode 3 envs must be present and recorded in match_modes == 3 while is_selfplay == False
        has_m3 = any(bool(np.any(b.match_modes == 3)) for b in trainer.buffers)
        assert has_m3, "Expected mode-3 human-table transitions in buffers"
        for b in trainer.buffers:
            if len(b) > 0:
                assert np.all(b.is_selfplay == (b.match_modes == 0))
        um1 = trainer.update(tau1)
        assert np.isfinite(um1["critic/bce_loss"])
        assert np.isfinite(um1["aux/nll_gain"])

        tau2, rm2 = trainer.collect_rollout()
        um2 = trainer.update(tau2)
        assert np.isfinite(um2["critic/bce_loss"])
        assert "train/human_table_episodes" in rm2 or "train/human_table_episodes" in rm1
