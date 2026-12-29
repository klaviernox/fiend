import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from fiend import (
    ORACLE_FEAT_DIM,
    STATE_FEAT_DIM,
    STATE_FEAT_DIM_V1,
    BiddingMode,
    GameState,
    MoveType,
    Phase,
    VecEnv,
    encode_oracle_feature,
    encode_state_feature,
)
from fiend.bots import NeuralPolicyBot
from fiend.eval import DuplicateEvaluator
from fiend.models import (
    BeliefNet,
    HistoryEncoder,
    OracleCritic,
    SeatActor,
    load_checkpoint_bundle,
)
from fiend.search import BeliefSearchBot, BeliefSearchConfig


def test_v2_state_feat_dimensions_bidding_and_pass_negative_info():
    assert STATE_FEAT_DIM_V1 == 802
    assert STATE_FEAT_DIM == 886
    assert ORACLE_FEAT_DIM == 1210

    # 1. Verify RANDOM mode keeps bidding history [802..822) all zeros
    st_rand = GameState()
    st_rand.reset(123, BiddingMode.RANDOM)
    sf_rand = encode_state_feature(st_rand)
    assert sf_rand.shape == (STATE_FEAT_DIM,)
    assert np.all(sf_rand[802:822] == 0.0)
    assert np.all(sf_rand[822:886] == 0.0)

    # 2. Verify STANDARD mode encodes exact 4-seat relative bidding history [802..822)
    st_std = GameState()
    for seed in range(1, 100):
        st_std.reset(seed, BiddingMode.STANDARD)
        if st_std.phase == Phase.BIDDING:
            break
    # Play out a deterministic bidding sequence until PLAYING
    bids_taken = []
    while st_std.phase == Phase.BIDDING:
        lb = list(st_std.legal_bids())
        b = lb[-1] if len(bids_taken) == 2 else lb[0]
        bids_taken.append((int(st_std.current_player), b))
        st_std.step_bid(b)

    sf_std = encode_state_feature(st_std)
    p = int(st_std.current_player)
    for rel in range(4):
        q = (p + rel) % 4
        bid_q = int(st_std.bids[q])
        slot = sf_std[802 + rel * 5 : 802 + (rel + 1) * 5]
        if bid_q >= 0:
            assert slot[0] == 1.0
            assert slot[1 + bid_q] == 1.0
            assert slot.sum() == 2.0
        else:
            assert np.all(slot == 0.0)

    # 3. Verify pass negative-info [822..886) updates when a player passes on a SINGLE
    acts = st_std.legal_actions()
    single_act = next(a for a in acts if a.logic.type == MoveType.SINGLE)
    played_rank = int(single_act.logic.rank)
    st_std.step_play(single_act, validate=False)
    passer = int(st_std.current_player)
    p_acts = st_std.legal_actions()
    assert p_acts[0].logic.is_pass()
    st_std.step_play(p_acts[0], validate=False)

    # From next player's perspective, find `passer`'s relative index and check SINGLE (cat=0)
    cur = int(st_std.current_player)
    rel_passer = (passer - cur + 4) % 4
    sf_after = encode_state_feature(st_std)
    base = 822 + rel_passer * 16 + 0 * 2  # cat=0 -> SINGLE
    expected_weakness = (14.0 + 1.0 - played_rank) / 15.0
    assert np.isclose(sf_after[base], expected_weakness, atol=1e-5)
    assert np.isclose(sf_after[base + 1], 1.0 / 8.0, atol=1e-5)

    # 4. Verify oracle_feats last 324 columns still extract exact opponent hands
    of_after = encode_oracle_feature(st_std)
    assert of_after.shape == (ORACLE_FEAT_DIM,)
    opp = BeliefNet.extract_opponent_hands_from_oracle(torch.from_numpy(of_after).unsqueeze(0)).numpy()[0]
    for rel in range(1, 4):
        q = (cur + rel) % 4
        assert list(opp[rel - 1]) == list(st_std.hands[q])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("arch,layers", [("gru", 2), ("transformer", 2)])
def test_history_encoder_architectures_and_zero_length_stability(device: str, arch: str, layers: int):
    enc = HistoryEncoder(hidden_dim=64, arch=arch, num_layers=layers, num_heads=4, max_history_window=64).to(device)
    B, L = 8, 64
    hr = torch.zeros((B, L, 22), dtype=torch.uint8, device=device)
    hl = torch.tensor([0, 1, 5, 24, 64, 0, 12, 33], dtype=torch.int32, device=device)
    for b in range(B):
        ln = int(hl[b].item())
        if ln > 0:
            hr[b, -ln:, 0] = 1
            hr[b, -ln:, 1] = b % 4
            hr[b, -ln:, 18] = 1

    use_bf16 = device == "cuda"
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
        out = enc(hr, hl)
    assert out.shape == (B, 64)
    assert torch.isfinite(out).all()
    # Zero-history rows must output exact zero vector
    assert (out[hl == 0] == 0).all()

    loss = out.float().pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in enc.parameters() if p.grad is not None)

    # Also test L=0 and L=16 (< max_history_window)
    out0 = enc(torch.zeros((B, 0, 22), dtype=torch.uint8, device=device), torch.zeros((B,), dtype=torch.int32, device=device))
    assert out0.shape == (B, 64) and (out0 == 0).all()
    out16 = enc(hr[:, -16:, :], hl.clamp(max=16))
    assert out16.shape == (B, 64) and torch.isfinite(out16).all()


def test_cross_generation_v1_vs_v2_auto_load_and_duplicate_match():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build a synthetic v1 checkpoint (802d state, 1126d oracle, 1-layer GRU, no model_config key)
    v1_actors = [SeatActor(state_dim=STATE_FEAT_DIM_V1, hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1, history_arch="gru", history_layers=1).eval() for _ in range(4)]
    v1_critic = OracleCritic(oracle_dim=STATE_FEAT_DIM_V1 + 324, hist_dim=32, backbone_dim=64, num_res_blocks=1, history_arch="gru", history_layers=1).eval()
    v1_belief = BeliefNet(state_dim=STATE_FEAT_DIM_V1, hist_dim=32, backbone_dim=64, num_res_blocks=1, history_arch="gru", history_layers=1).eval()

    # Build a v2 model (886d state, 1210d oracle, 2-layer Pre-LN Transformer, L=64)
    v2_actors = [SeatActor(state_dim=STATE_FEAT_DIM, hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=2, history_arch="transformer", history_layers=2).to(device).eval() for _ in range(4)]
    v2_critic = OracleCritic(oracle_dim=ORACLE_FEAT_DIM, hist_dim=32, backbone_dim=64, num_res_blocks=2, history_arch="transformer", history_layers=2).to(device).eval()

    with tempfile.TemporaryDirectory() as td:
        v1_path = Path(td) / "v1.pt"
        v1_bpath = Path(td) / "v1_belief.pt"
        torch.save({"actors": [a.state_dict() for a in v1_actors], "critic": v1_critic.state_dict()}, v1_path)
        torch.save({"belief": v1_belief.state_dict()}, v1_bpath)

        # Auto-infer v1 dims & slice_window=24
        bundle = load_checkpoint_bundle(v1_path, device=device, belief_ckpt=v1_bpath)
        assert bundle.actors[0].state_dim == STATE_FEAT_DIM_V1
        assert bundle.actors[0].history_encoder.slice_window == 24
        assert bundle.critic is not None and bundle.critic.oracle_dim == STATE_FEAT_DIM_V1 + 324
        assert bundle.belief is not None and bundle.belief.state_dim == STATE_FEAT_DIM_V1

        # Pit v2 (886d, L=64, Transformer) directly against v1 (802d, L=24, GRU) inside ONE L=64 VecEnv!
        bot_v2 = NeuralPolicyBot(v2_actors, device=device, greedy=True, use_bf16=False, name="V2-Transformer")
        scfg = BeliefSearchConfig(
            top_k=3, num_worlds=4, rollout_depth=2, skip_threshold=0.99,
            use_endgame_solver=False, history_window=64, num_threads=2, use_bf16=False,
        )
        bot_v1_search = BeliefSearchBot(bundle.actors, bundle.critic, belief_net=bundle.belief, cfg=scfg, device=device, name="V1-Search")

        ev = DuplicateEvaluator(batch_deals=2, num_threads=2, history_window=64, include_oracle=False)
        res = ev.evaluate(bot_v2, bot_v1_search, num_deals=2, base_seed=777, anchor_elo_b=1365.4)
        assert res.num_deals == 2
        assert bot_v1_search.engine.searched_decisions > 0


@pytest.mark.parametrize("arch,layers", [("gru", 2), ("transformer", 2)])
def test_batched_4seat_actor_exact_equivalence(arch: str, layers: int):
    from fiend.models.batched_actor import Batched4SeatActor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    actors = [
        SeatActor(
            state_dim=STATE_FEAT_DIM,
            hist_dim=32,
            backbone_dim=64,
            embed_dim=32,
            num_res_blocks=2,
            history_arch=arch,
            history_layers=layers,
            max_history_window=64,
        ).to(device).eval()
        for _ in range(4)
    ]
    batched = Batched4SeatActor(actors).to(device).eval()

    env = VecEnv(num_envs=16, num_threads=2, seed=42, mode=BiddingMode.RANDOM, history_window=32, include_oracle=False)
    obs = env.reset()
    # Advance a few steps so relative_seats spans all 4 seats and history_lens > 0
    for _ in range(6):
        obs = env.step(np.zeros(16, dtype=np.int32))

    rel = obs["relative_seats"]
    active = obs["dones"] == 0
    sf = torch.from_numpy(obs["state_feats"]).to(device)
    hr = torch.from_numpy(obs["history_raw"]).to(device)
    hl = torch.from_numpy(obs["history_lens"]).to(device)
    ha = torch.from_numpy(obs["hands"]).to(device)
    ra = torch.from_numpy(obs["raw_actions"]).to(device)
    ei = torch.from_numpy(obs["env_ids"]).to(device, dtype=torch.long)
    gc = torch.from_numpy(obs["action_group_counts"]).to(device)

    with torch.no_grad():
        got = batched.forward_all(
            sf, hr, hl, ha, ra, ei, gc,
            rel_seats_np=rel, active_mask_np=active, offsets_np=obs["offsets"], prior_tau=0.25,
        )
        # Reference: run each SeatActor individually
        ref = torch.zeros_like(got)
        offsets = obs["offsets"]
        for i in range(16):
            if not active[i]:
                continue
            a0, a1 = int(offsets[i]), int(offsets[i + 1])
            if a1 <= a0:
                continue
            s = int(rel[i])
            ref[a0:a1] = actors[s](
                sf[i : i + 1],
                hr[i : i + 1],
                hl[i : i + 1],
                ra[a0:a1],
                ha[i : i + 1],
                torch.zeros((a1 - a0,), dtype=torch.long, device=device),
                gc[a0:a1],
                prior_tau=0.25,
            )

    max_diff = float((got - ref).abs().max().item())
    assert max_diff < 1e-4, f"Batched4SeatActor ({arch}) max diff {max_diff} >= 1e-4"

    # Also verify CUDA BF16 autocast path runs cleanly without dtype mismatch
    if device.type == "cuda":
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            got_bf16 = batched.forward_all(
                sf, hr, hl, ha, ra, ei, gc,
                rel_seats_np=rel, active_mask_np=active, offsets_np=obs["offsets"], prior_tau=0.0,
            )
        assert torch.isfinite(got_bf16).all()


def test_ctde_ppo_mixed_standard_bidding_and_transformer_smoke():
    from fiend.rl import CTDEPPOTrainer, PPOConfig

    with tempfile.TemporaryDirectory() as td:
        cfg = PPOConfig(
            num_envs=8,
            num_threads=2,
            history_window=32,
            standard_bid_prob=0.8,
            steps_per_seat=32,
            actor_epochs=1,
            critic_epochs=1,
            hist_dim=32,
            backbone_dim=64,
            embed_dim=32,
            num_res_blocks=1,
            history_arch="transformer",
            history_layers=2,
            device="cuda" if torch.cuda.is_available() else "cpu",
            use_bf16=torch.cuda.is_available(),
            checkpoint_dir=str(Path(td) / "pool"),
            log_dir=str(Path(td) / "runs"),
        )
        trainer = CTDEPPOTrainer(cfg)
        tau, rm = trainer.collect_rollout()
        um = trainer.update(tau)
        assert np.isfinite(um["critic/bce_loss"])
        ckpt_p = Path(td) / "v2_smoke.pt"
        trainer.save_checkpoint(ckpt_p)
        bundle = load_checkpoint_bundle(ckpt_p, device=cfg.device)
        assert bundle.actors[0].history_encoder.arch == "transformer"
        assert bundle.actors[0].state_dim == STATE_FEAT_DIM


def test_seat_actor_aux_belief_warmstart_and_batched_compat():
    from fiend.models.batched_actor import Batched4SeatActor
    from fiend.rl import CTDEPPOTrainer, PPOConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as td:
        # 1. Create a base non-aux checkpoint (like fiend_v2/latest.pt)
        base_cfg = PPOConfig(
            num_envs=8, num_threads=2, history_window=32, standard_bid_prob=0.8,
            steps_per_seat=32, actor_epochs=1, critic_epochs=1,
            hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1,
            history_arch="transformer", history_layers=2, use_aux_belief=False,
            device=device, use_bf16=(device == "cuda"),
            checkpoint_dir=str(Path(td) / "pool_base"), log_dir=str(Path(td) / "runs_base"),
        )
        base_tr = CTDEPPOTrainer(base_cfg)
        base_ckpt = Path(td) / "base.pt"
        base_tr.save_checkpoint(base_ckpt)

        # 2. Warm-start an aux-belief trainer from base_ckpt + pre-seed pool + Stage-0 warmup + PPO update
        aux_cfg = PPOConfig(
            num_envs=8, num_threads=2, history_window=32, standard_bid_prob=0.8,
            steps_per_seat=32, actor_epochs=1, critic_epochs=1,
            hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1,
            history_arch="transformer", history_layers=2,
            use_aux_belief=True, aux_coef=0.25, aux_ramp_updates=5,
            prior_tau_start=0.0, prior_tau_end=0.0,
            device=device, use_bf16=(device == "cuda"),
            checkpoint_dir=str(Path(td) / "pool_aux"), log_dir=str(Path(td) / "runs_aux"),
        )
        aux_tr = CTDEPPOTrainer(aux_cfg)
        ws = aux_tr.warmstart_from_checkpoint(base_ckpt, preseed_pool_paths=[base_ckpt])
        assert ws["missing_keys"] > 0 and ws["pool_seeded"] == 1

        wm = aux_tr.warmup_aux_heads(num_rollouts=1, epochs=2, batch_size=32, lr=1e-3)
        assert np.isfinite(wm["aux_warmup/nll_gain"])

        tau, _ = aux_tr.collect_rollout()
        um = aux_tr.update(tau)
        assert np.isfinite(um["aux/nll_gain"]) and np.isfinite(um["critic/bce_loss"])

        # 3. Verify saving, auto-reloading, and Batched4SeatActor compatibility
        aux_ckpt = Path(td) / "aux.pt"
        aux_tr.save_checkpoint(aux_ckpt)
        bundle = load_checkpoint_bundle(aux_ckpt, device=device)
        assert bundle.actors[0].use_aux_belief is True
        ba = Batched4SeatActor(bundle.actors).to(device).eval()
        assert ba.state_dim == STATE_FEAT_DIM


def test_bug6_pass_negative_info_enemy_card_count_and_varlen():
    from fiend import Action, Move

    # 1. Peasant passing on a teammate peasant's SINGLE must NOT record negative info
    st = GameState()
    hands = [[0] * 15 for _ in range(4)]
    hands[0][0] = 2  # LL (seat 0): 3, 3
    hands[1][1] = 2  # Peasant 1: 4, 4
    hands[2][2] = 2  # Peasant 2: 5, 5
    hands[3][3] = 2  # Peasant 3: 6, 6
    bottom = [0] * 15
    st.setup_custom_playing(hands, bottom, landlord=0, current_player=1)

    # Peasant 1 leads SINGLE 4 (rank=1)
    p1_single = next(a for a in st.legal_actions() if a.logic.type == MoveType.SINGLE)
    assert st.step_play(p1_single, validate=True)
    # Peasant 2 (teammate!) passes
    p2_pass = st.legal_actions()[0]
    assert p2_pass.logic.is_pass()
    assert st.step_play(p2_pass, validate=True)
    # Check Peasant 2's SINGLE negative info from current player (seat 3)'s perspective: must remain 0
    sf = encode_state_feature(st)
    rel_p2 = (2 - 3 + 4) % 4  # 3
    assert sf[822 + rel_p2 * 16 + 0] == 0.0
    assert sf[822 + rel_p2 * 16 + 1] == 0.0

    # 2. Variable-length PAIR_STRAIGHT: passing on 6-pair straight (12 cards, rank=0)
    #    - Peasant 1 has only 8 cards (< 12) -> must NOT record negative info
    #    - Peasant 2 has 14 cards (>= 12) -> records length-penalized eff_strength = min(14, 0 + 4*(6-3)) = 12
    st2 = GameState()
    h2 = [[0] * 15 for _ in range(4)]
    # LL holds AA2233445566 (rank indices 11,12,0,1,2,3 -> 2 each = 12 cards) + one extra 7 (rank 4)
    for r in (11, 12, 0, 1, 2, 3):
        h2[0][r] = 2
    h2[0][4] = 1
    # Peasant 1 holds only 8 cards (< 12)
    h2[1][5] = 4
    h2[1][6] = 4
    # Peasant 2 holds 14 cards (>= 12)
    h2[2][7] = 6
    h2[2][8] = 4
    h2[2][9] = 4
    # Peasant 3 holds 4 cards
    h2[3][10] = 4
    st2.setup_custom_playing(h2, [0] * 15, landlord=0, current_player=0)

    ps6 = next(
        a for a in st2.legal_actions()
        if a.logic.type == MoveType.PAIR_STRAIGHT and a.logic.length == 6 and a.logic.rank == 0
    )
    assert st2.step_play(ps6, validate=True)
    # Peasant 1 (8 cards < 12) passes
    assert st2.step_play(st2.legal_actions()[0], validate=True)
    # Peasant 2 (14 cards >= 12) passes
    assert st2.step_play(st2.legal_actions()[0], validate=True)

    # Inspect from Peasant 3 (seat 3) perspective; PAIR_STRAIGHT is MoveType=5 -> cat=4
    sf2 = encode_state_feature(st2)
    rel_p1 = (1 - 3 + 4) % 4  # 2
    rel_p2 = (2 - 3 + 4) % 4  # 3
    # Peasant 1 had < 12 cards -> untouched (0.0)
    assert sf2[822 + rel_p1 * 16 + 4 * 2 + 0] == 0.0
    assert sf2[822 + rel_p1 * 16 + 4 * 2 + 1] == 0.0
    # Peasant 2 had >= 12 cards -> eff_strength = min(14, 0 + 4*(6-3)) = 12 -> weakness = (15 - 12) / 15 = 0.2
    assert np.isclose(sf2[822 + rel_p2 * 16 + 4 * 2 + 0], (15.0 - 12.0) / 15.0, atol=1e-5)
    assert np.isclose(sf2[822 + rel_p2 * 16 + 4 * 2 + 1], 1.0 / 8.0, atol=1e-5)
