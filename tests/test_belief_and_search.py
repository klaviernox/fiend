import numpy as np
import pytest
import torch

from fiend import (
    BiddingMode,
    GameState,
    Phase,
    RolloutBatch,
    VecEnv,
    sample_belief_worlds,
    solve_endgame_state,
)
from fiend.bots import RandomBot
from fiend.cli.play import parse_cards_text
from fiend.eval import DuplicateEvaluator
from fiend.models import BeliefNet, OracleCritic, SeatActor
from fiend.search import BeliefSearchBot, BeliefSearchConfig, BeliefSearchEngine


def test_belief_net_oracle_extraction_and_loss():
    env = VecEnv(num_envs=8, num_threads=2, seed=42, mode=BiddingMode.RANDOM, include_oracle=True)
    obs = env.reset()
    o_t = torch.from_numpy(obs["oracle_feats"])
    extracted = BeliefNet.extract_opponent_hands_from_oracle(o_t).numpy()

    # Verify extracted opponent hands match exact GameState private hands
    for i in range(8):
        st = env.state(i)
        p = int(st.current_player)
        for rel in range(1, 4):
            q = (p + rel) % 4
            assert list(extracted[i, rel - 1]) == list(st.hands[q])

    net = BeliefNet(hist_dim=32, backbone_dim=64, num_res_blocks=1)
    sf = torch.from_numpy(obs["state_feats"])
    hr = torch.from_numpy(obs["history_raw"])
    hl = torch.from_numpy(obs["history_lens"])
    opp = torch.from_numpy(extracted).to(torch.long)

    own_l, cnt_l = net(sf, hr, hl)
    assert own_l.shape == (8, 15, 3)
    assert cnt_l.shape == (8, 3, 15, 9)
    # Jokers (13, 14) must have zero prob on counts 3..8
    cnt_p = torch.softmax(cnt_l, dim=-1)
    assert (cnt_p[:, :, 13:15, 3:] < 1e-6).all()

    loss, metrics = net.compute_loss(sf, hr, hl, opp)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert np.isfinite(metrics["belief/own_nll"])


def test_sample_belief_worlds_conservation_and_bias():
    # Unseen pool: 20 cards total (incl. 2 BJ, 6x3, 6x4, 6x5)
    unseen = [6, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]
    opp_counts = [6, 7, 7]

    # Strongly bias BJ (rank 14) to opp 0, and rank 0 ('3') to opp 2
    probs = np.full((15, 3), 1.0 / 3.0, dtype=np.float32)
    probs[14] = [0.94, 0.03, 0.03]
    probs[0] = [0.03, 0.03, 0.94]

    worlds = sample_belief_worlds(unseen, opp_counts, probs, num_worlds=200, seed=123)
    assert worlds.shape == (200, 3, 15)

    for w in range(200):
        # Exact card conservation per rank
        assert worlds[w].sum(axis=0).tolist() == unseen
        # Exact hand count conservation per opponent
        assert worlds[w].sum(axis=1).tolist() == opp_counts

    # Check posterior bias worked strongly
    bj_in_opp0 = worlds[:, 0, 14].sum() / (200.0 * 2.0)
    r0_in_opp2 = worlds[:, 2, 0].sum() / (200.0 * 6.0)
    assert bj_in_opp0 > 0.70, f"Expected BJ concentrated in opp 0, got {bj_in_opp0:.2f}"
    assert r0_in_opp2 > 0.70, f"Expected rank-0 concentrated in opp 2, got {r0_in_opp2:.2f}"

    # Uniform fallback (ownership_probs=None) also strictly conserves counts
    worlds_u = sample_belief_worlds(unseen, opp_counts, None, num_worlds=32, seed=456)
    assert worlds_u.shape == (32, 3, 15)
    for w in range(32):
        assert worlds_u[w].sum(axis=0).tolist() == unseen
        assert worlds_u[w].sum(axis=1).tolist() == opp_counts


def test_cpp_endgame_exact_solver():
    # Puzzle 1: Guaranteed Landlord win (Landlord holds 6x2 7x2 8x2 + soft 4-bomb 2x2 SJ BJ, opponents have no bombs)
    st1 = GameState()
    st1.setup_custom_playing(
        hands=[
            parse_cards_text("6x2 7x2 8x2 2x2 SJ BJ"),
            parse_cards_text("Ax2 Kx2 9x3"),
            parse_cards_text("Qx3 Jx2 10x2"),
            parse_cards_text("8x3 7 6 3x2"),
        ],
        bottom_cards=parse_cards_text("3 4 5 6 7 8 9 10"),
        landlord=0,
        current_player=0,
        bid_val=2,
    )
    res1 = solve_endgame_state(st1, max_nodes=50000, max_voluntary_wild=1)
    assert res1.outcome == 1, f"Expected guaranteed Landlord win (+1), got {res1.outcome}"
    assert res1.has_best_action

    # Puzzle 2: Guaranteed Peasant win (Landlord has weak singles 3, 4; Down has 2, A -> cannot stop Down)
    st2 = GameState()
    st2.setup_custom_playing(
        hands=[
            parse_cards_text("3 4"),
            parse_cards_text("A 2"),
            parse_cards_text("5 6"),
            parse_cards_text("7 8"),
        ],
        bottom_cards=parse_cards_text("9 10 J Q K A 2 SJ"),
        landlord=0,
        current_player=0,
        bid_val=1,
    )
    res2 = solve_endgame_state(st2, max_nodes=50000, max_voluntary_wild=1)
    assert res2.outcome == -1, f"Expected guaranteed Peasant win (-1), got {res2.outcome}"


def test_rollout_batch_and_belief_search_bot_smoke():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actors = [SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1).to(device).eval() for _ in range(4)]
    critic = OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1).to(device).eval()
    belief = BeliefNet(hist_dim=32, backbone_dim=64, num_res_blocks=1).to(device).eval()

    cfg = BeliefSearchConfig(
        top_k=4,
        skip_threshold=0.99,  # force search to trigger
        num_worlds=4,
        rollout_depth=2,
        use_endgame_solver=True,
        endgame_card_threshold=24,
        endgame_max_nodes=5000,
        history_window=16,
        num_threads=2,
        use_bf16=False,
    )
    engine = BeliefSearchEngine(actors, critic, belief_net=belief, cfg=cfg, device=device)

    st = GameState()
    st.reset(101, BiddingMode.RANDOM)
    acts = st.legal_actions()
    res = engine.search_state(st, acts)
    assert 0 <= res.best_action_idx < len(acts)
    assert res.used_search
    assert len(res.candidates) >= 2

    # Endgame search smoke test on small puzzle
    st_eg = GameState()
    st_eg.setup_custom_playing(
        hands=[
            parse_cards_text("6x2 7x2 8x2 2x2 SJ BJ"),
            parse_cards_text("Ax2 Kx2"),
            parse_cards_text("Qx2 Jx2"),
            parse_cards_text("9x2 3x2"),
        ],
        bottom_cards=parse_cards_text("3 4 5 6 7 8 9 10"),
        landlord=0,
        current_player=0,
    )
    res_eg = engine.search_state(st_eg, st_eg.legal_actions())
    assert res_eg.used_search and res_eg.used_endgame
    assert res_eg.endgame_solved_frac > 0.5

    # Verify BeliefSearchBot runs cleanly inside DuplicateEvaluator (including max_voluntary_wild=1 passthrough)
    bot = BeliefSearchBot(actors, critic, belief_net=belief, cfg=cfg, device=device, name="SearchSmoke")
    ev = DuplicateEvaluator(batch_deals=4, num_threads=2, history_window=16, max_voluntary_wild=1, include_oracle=False)
    eval_res = ev.evaluate(bot, RandomBot(seed=1), num_deals=4, base_seed=500)
    assert eval_res.num_deals == 4
    assert bot.engine.searched_decisions > 0


def test_rollout_batch_bottom_card_hard_constraint():
    # Deal a real game and advance to a peasant's turn (before Landlord plays bottom cards)
    st = GameState()
    found_seed = None
    for seed in range(1, 200):
        st.reset(seed, BiddingMode.RANDOM)
        ll = int(st.landlord)
        # Find a deal where bottom_cards contains at least one BJ (rank 14) or SJ (rank 13)
        if st.bottom_cards[14] > 0:
            # Let landlord play a single non-BJ card so it becomes peasant (ll+1)%4's turn
            acts = st.legal_actions()
            chosen = next((a for a in acts if (not a.logic.is_pass()) and a.phys[14] == 0 and a.total <= 2), None)
            if chosen is not None:
                st.step_play(chosen, validate=False)
                if not st.done and int(st.current_player) != ll:
                    found_seed = seed
                    break
    assert found_seed is not None

    p = int(st.current_player)
    ll = int(st.landlord)
    ll_rel = (ll - p + 4) % 4
    known_ll = [max(0, int(st.bottom_cards[r]) - int(st.played_cards[ll][r])) for r in range(15)]
    assert known_ll[14] >= 1

    # Adversarially set ownership_probs to push BJ (rank 14) AWAY from landlord to test hard constraint!
    adv_probs = np.full((15, 3), 1.0 / 3.0, dtype=np.float32)
    adv_probs[14] = [0.499, 0.499, 0.499]
    adv_probs[14, ll_rel - 1] = 0.0001

    acts = st.legal_actions()
    # Pick PASS (idx 0) so no cards leave landlord's hand during step_play(candidate)
    assert acts[0].logic.is_pass()
    batch = RolloutBatch(
        root_state=st,
        candidate_actions=[acts[0]],
        ownership_probs=adv_probs,
        num_worlds_per_action=64,
        seed=999,
        history_window=16,
        max_voluntary_wild=4,
        num_threads=4,
    )
    for w in range(64):
        wst = batch.state(w)
        # Every sampled world must still satisfy card conservation and keep all unplayed bottom cards
        # (Wait: prepare_world may auto-advance forced moves if any; check hands[ll] + played_cards[ll] >= bottom_cards)
        assert wst.check_card_conservation()
        for r in range(15):
            assert int(wst.hands[ll][r]) + int(wst.played_cards[ll][r]) >= int(st.bottom_cards[r]), (
                f"World {w} violated bottom-card hard constraint on rank {r}"
            )


def test_successive_halving_search_smoke():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actors = [SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1).to(device).eval() for _ in range(4)]
    critic = OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1).to(device).eval()
    belief = BeliefNet(hist_dim=32, backbone_dim=64, num_res_blocks=1).to(device).eval()

    cfg = BeliefSearchConfig(
        use_successive_halving=True,
        sh_stage1_top_k=8,
        sh_stage1_worlds=4,
        sh_stage1_depth=2,
        sh_stage2_top_k=2,
        num_worlds=8,
        rollout_depth=3,
        skip_threshold=0.999,
        use_endgame_solver=False,
        history_window=16,
        num_threads=2,
        use_bf16=False,
    )
    engine = BeliefSearchEngine(actors, critic, belief_net=belief, cfg=cfg, device=device)
    st = GameState()
    st.reset(303, BiddingMode.RANDOM)
    acts = st.legal_actions()
    res = engine.search_state(st, acts)
    assert res.used_search
    assert 0 <= res.best_action_idx < len(acts)
    assert len(res.candidates) >= 3


def test_endgame_prior_never_overrides_higher_exact_win_rate():
    actors = [SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1).eval() for _ in range(4)]
    critic = OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1).eval()
    eng = BeliefSearchEngine(actors, critic, cfg=BeliefSearchConfig(use_bf16=False), device="cpu")

    # Exact endgame (solved_frac=1.0): low-prior move (p=1e-4) with +9.4% higher EV MUST beat high-prior move (p=0.999)
    s_high_prior = eng._combine_score(ev=0.734, prior_prob=0.999, solved_frac=1.0)
    s_better_ev = eng._combine_score(ev=0.828, prior_prob=1e-4, solved_frac=1.0)
    assert s_better_ev > s_high_prior, f"Expected {s_better_ev:.4f} > {s_high_prior:.4f}"

    # Exact tie in endgame still breaks cleanly toward higher prior
    assert eng._combine_score(0.95, 0.90, 1.0) > eng._combine_score(0.95, 0.05, 1.0)

    # Mid-game (solved_frac=0.0): +5% EV dark-horse move (p=1e-4) beats overconfident prior (p=0.999)
    assert eng._combine_score(0.65, 1e-4, 0.0) > eng._combine_score(0.60, 0.999, 0.0)


def test_search_reuses_actor_aux_belief_head():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actors = [
        SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1, use_aux_belief=True).to(device).eval()
        for _ in range(4)
    ]
    critic = OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1).to(device).eval()

    cfg = BeliefSearchConfig(
        use_successive_halving=False,
        top_k=4,
        num_worlds=4,
        rollout_depth=2,
        skip_threshold=0.999,
        use_endgame_solver=False,
        use_actor_aux_belief=True,
        history_window=16,
        num_threads=2,
        use_bf16=False,
    )
    bot = BeliefSearchBot(actors, critic, belief_net=None, cfg=cfg, device=device, name="AuxSearch")
    st = GameState()
    st.reset(404, BiddingMode.RANDOM)
    acts = st.legal_actions()
    res = bot.engine.search_state(st, acts)
    assert res.used_search
    assert 0 <= res.best_action_idx < len(acts)

    # Also test batched BeliefSearchBot.select_actions path
    from fiend import VecEnv
    venv = VecEnv(4, seed=405, num_threads=2, history_window=16, include_oracle=False, mode=BiddingMode.RANDOM)
    obs = venv.reset()
    obs["_vec_env"] = venv
    chosen = bot.select_actions(obs, np.arange(4, dtype=np.int64))
    assert chosen.shape == (4,)
    assert "avg_search=" in bot.stats_summary()


def test_rollout_batch_bottom_card_no_double_counting():
    """Verify RolloutBatch converts total ownership_probs into residual probs after locking known_ll.

    Example: 1 BJ is in bottom_cards (still unplayed by LL), U_BJ=2, k_BJ=1, all 3 opponents have equal
    remaining hand sizes. True total expectation for LL is 1 + 1/3 = 4/3 -> q_LL = 2/3, q_P1 = q_P2 = 1/6.
    After locking k_BJ=1 to LL, the remaining 1 BJ must be assigned to LL with ~33.3% prob (NOT 66.7%).
    """
    st = GameState()
    # Equal non-bottom remaining counts (6 each) + 1 locked BJ on LL (total 7 for LL, 6 each for P2/P3)
    # Acting player is P1 (peasant), LL is P0 (rel=3 -> opp_slot=2), P2 (slot 0), P3 (slot 1).
    # Unseen cards: 2 BJs (1 locked to LL + 1 free), plus 18 non-BJ cards -> total 19 unseen = 7+6+6.
    # Actually let's use simple valid hands: P1 has 6 cards; P0(LL)=7 cards (incl 1 BJ), P2=6, P3=6 -> 19 unseen.
    # Bottom cards has 1 BJ (rank 14). P0 has not played BJ yet -> known_ll[14]=1, sample_opp_counts=[6,6,6]!
    hands = [[0] * 15 for _ in range(4)]
    hands[0][14] = 1; hands[0][3] = 6        # LL: 7 cards (1 BJ + 6x6)
    hands[1][4] = 6                          # P1 (acting peasant): 6 cards (no BJ)
    hands[2][14] = 1; hands[2][5] = 5        # P2: 6 cards (1 BJ + 5x8)
    hands[3][6] = 6                          # P3: 6 cards
    bottom = [0] * 15
    bottom[14] = 1                           # 1 BJ in bottom_cards
    st.setup_custom_playing(hands, bottom, landlord=0, current_player=1, bid_val=1)
    assert st.check_card_conservation()
    # Confirm bottom BJ is still locked to LL (played_cards[0][14] == 0)
    assert st.played_cards[0][14] == 0

    # Total marginal posterior for U_14=2, k_14=1, equal sample_opp_counts=[6,6,6]:
    # LL is rel=(0-1+4)%4=3 -> slot 2!
    probs = np.full((15, 3), 1.0 / 3.0, dtype=np.float32)
    probs[14] = [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]

    acts = st.legal_actions()
    # Pick a simple single non-BJ move (rank 4) so BJ counts in opponents' hands are untouched
    act0 = next(a for a in acts if (not a.logic.is_pass()) and a.total == 1)
    W = 2000
    batch = RolloutBatch(
        root_state=st,
        candidate_actions=[act0],
        ownership_probs=probs,
        num_worlds_per_action=W,
        seed=12345,
        history_window=16,
        max_voluntary_wild=4,
        num_threads=4,
    )
    ll_two_bj = sum(1 for w in range(W) if int(batch.state(w).hands[0][14]) == 2)
    rate_two_bj = ll_two_bj / float(W)
    # Without fix this was ~0.667; with residual conditional fix it must be ~0.333 (+/- 0.04)
    assert 0.28 <= rate_two_bj <= 0.39, f"Expected ~0.333 double-BJ rate, got {rate_two_bj:.4f}"


def test_rollout_batch_standard_bid_wild_cap_hard_constraint():
    """In STANDARD mode, any opponent who spoke and bid 0/1/2 strictly has <= 1 initial wild."""
    st = GameState()
    # Find a deal where all 4 players have <2 jokers so all 4 speak and bid 0 -> P0 forced 1-pt landlord
    found = False
    for seed in range(1, 500):
        st.reset(seed, BiddingMode.STANDARD, 0)
        if all((int(st.hands[q][13]) + int(st.hands[q][14])) < 2 for q in range(4)):
            for _ in range(4):
                assert st.step_bid(0)
            # Default web-game rule: P0 is forced 1-pt landlord, all 4 players have bids[q]==0
            assert st.phase == Phase.PLAYING and st.landlord == 0 and st.highest_bid == 1
            # Make sure acting player P0 plays 1 non-joker card so it's P1's turn, or test from P0's turn
            # From P0's turn: opponents P1, P2, P3 all bid 0 -> each strictly has <= 1 wild!
            unseen_w = sum(int(st.hands[q][13]) + int(st.hands[q][14]) for q in (1, 2, 3))
            if unseen_w >= 2:
                found = True
                break
    assert found

    # Adversarially push 99.9% of both SJ and BJ onto opponent slot 0 (P1)
    adv_probs = np.full((15, 3), 1.0 / 3.0, dtype=np.float32)
    adv_probs[13] = [0.998, 0.001, 0.001]
    adv_probs[14] = [0.998, 0.001, 0.001]

    acts = st.legal_actions()
    act0 = next(a for a in acts if (not a.logic.is_pass()) and a.phys[13] == 0 and a.phys[14] == 0 and a.total <= 2)
    batch = RolloutBatch(
        root_state=st,
        candidate_actions=[act0],
        ownership_probs=adv_probs,
        num_worlds_per_action=256,
        seed=999,
        history_window=16,
        max_voluntary_wild=4,
        num_threads=4,
    )
    for w in range(256):
        wst = batch.state(w)
        assert wst.check_card_conservation()
        for opp in (1, 2, 3):
            w_cnt = int(wst.hands[opp][13]) + int(wst.hands[opp][14])
            assert w_cnt <= 1, f"World {w} violated bid<=2 wild cap for seat {opp}: {w_cnt} wilds"


def test_sample_belief_worlds_bomb_clustering_preserves_hidden_bombs():
    """Calibrated bomb_probs must preserve hidden 4+ bombs instead of splitting into 2-2-2."""
    unseen = [0] * 15
    unseen[5] = 6   # 6 unseen '8's
    unseen[0] = 8
    unseen[1] = 8
    unseen[2] = 8   # total 30 unseen = 10 + 10 + 10
    opp_counts = [10, 10, 10]
    own_probs = np.full((15, 3), 1.0 / 3.0, dtype=np.float32)
    bomb_probs = np.zeros((3, 13), dtype=np.float32)
    bomb_probs[0, 5] = 0.70  # strong hidden bomb threat on opponent 0 for rank 5

    worlds = sample_belief_worlds(
        unseen, opp_counts, ownership_probs=own_probs, num_worlds=2000, seed=777, bomb_probs=bomb_probs
    )
    assert worlds.shape == (2000, 3, 15)
    # Exact card conservation & hand size check across all 2,000 worlds
    assert np.all(worlds.sum(axis=1) == np.asarray(unseen))
    assert np.all(worlds.sum(axis=2) == np.asarray(opp_counts))

    # Empirical bomb rate for opp 0 on rank 5 should match ~0.70 (vs ~0.10 independent baseline)
    emp_bomb_rate = float(np.mean(worlds[:, 0, 5] >= 4))
    assert 0.62 <= emp_bomb_rate <= 0.78, f"Expected ~0.70 clustered bomb rate, got {emp_bomb_rate:.4f}"


def test_web_game_passout_rule_default_and_legacy_switch():
    """Default rule forces first_bidder as 1-pt landlord on all-zero pass-out; False enables legacy redeal."""
    st = GameState()
    assert st.force_first_bidder_on_passout is True
    good_seed = None
    for seed in range(1, 500):
        st.reset(seed, BiddingMode.STANDARD, 2)
        if all((int(st.hands[q][13]) + int(st.hands[q][14])) < 2 for q in range(4)):
            good_seed = seed
            break
    assert good_seed is not None

    # Default web-game rule: first_bidder (2) becomes 1-pt landlord
    st.reset(good_seed, BiddingMode.STANDARD, 2)
    for _ in range(4):
        assert st.step_bid(0)
    assert st.phase == Phase.PLAYING and st.landlord == 2 and st.highest_bid == 1 and st.redeal_count == 0

    # Legacy switch: redeals instead
    st.force_first_bidder_on_passout = False
    st.reset(good_seed, BiddingMode.STANDARD, 2)
    for _ in range(4):
        assert st.step_bid(0)
    assert st.phase == Phase.BIDDING and st.redeal_count == 1


def test_successive_halving_calibrates_eliminated_below_last_finalist():
    """SH must share seed across stages, mean-shift calibrate eliminated moves, and cap below last finalist."""
    actors = [SeatActor(hist_dim=16, backbone_dim=32, embed_dim=16, num_res_blocks=1).eval() for _ in range(4)]
    critic = OracleCritic(hist_dim=16, backbone_dim=32, num_res_blocks=1).eval()
    cfg = BeliefSearchConfig(
        use_successive_halving=True,
        sh_stage1_top_k=6,
        sh_stage1_worlds=12,
        sh_stage2_top_k=3,
        sh_margin=0.0,
        num_worlds=32,
        rollout_depth=6,
        top_p=1.0,
        use_endgame_solver=False,
        use_bf16=False,
    )
    eng = BeliefSearchEngine(actors, critic, cfg=cfg, device="cpu")

    seen_seeds = []
    call_no = {"n": 0}

    def fake_eval(
        root_state, candidate_actions, ownership_probs, acting_is_ll,
        max_voluntary_wild=4, num_worlds_override=None, rollout_depth_override=None,
        bomb_probs=None, seed_override=None,
    ):
        seen_seeds.append(seed_override)
        call_no["n"] += 1
        if call_no["n"] == 1:
            # Favorable Stage-1 sample: finalists 0,1,2 get 0.70,0.68,0.67; eliminated 3,4,5 get 0.66,0.64,0.60
            return np.array([0.70, 0.68, 0.67, 0.66, 0.64, 0.60], dtype=np.float32), False, 0.0
        # Unfavorable Stage-2 sample: finalists 0,1,2 drop to 0.52,0.50,0.48
        return np.array([0.52, 0.50, 0.48], dtype=np.float32), False, 0.0

    eng._evaluate_worlds_batched = fake_eval  # type: ignore[method-assign]
    st = GameState()
    st.reset(55, BiddingMode.RANDOM)
    acts = st.legal_actions()[:6]
    probs = np.full(6, 1.0 / 6.0, dtype=np.float32)

    best_idx, scored, _, _ = eng._select_and_evaluate_candidates(st, acts, probs, None, True)
    assert best_idx == 0
    # 1) Same seed passed to Stage 1 and Stage 2
    assert len(seen_seeds) == 2 and seen_seeds[0] is not None and seen_seeds[0] == seen_seeds[1]
    # 2) Finalists keep exact Stage-2 EVs: 0.52, 0.50, 0.48
    assert [x[0] for x in scored[:3]] == [0, 1, 2]
    assert np.allclose([x[2] for x in scored[:3]], [0.52, 0.50, 0.48], atol=1e-5)
    # 3) Eliminated moves are shifted (~0.477, 0.457, 0.417) and STRICTLY below last Stage-2 finalist (not best_comb - 1e-5!)
    last_fin_comb = scored[2][3]
    for elim in scored[3:]:
        assert elim[3] <= last_fin_comb - 1e-3 + 1e-6, f"Eliminated move {elim} not below last finalist {last_fin_comb}"
    # 4) Relative gaps among eliminated moves preserved (not piled onto one value)
    assert scored[3][3] > scored[4][3] > scored[5][3]


def test_default_endgame_solver_disabled():
    from fiend.rl.distill import DistillCollectConfig
    assert BeliefSearchConfig().use_endgame_solver is False
    assert DistillCollectConfig().use_endgame_solver is False


def test_scheme_b_risk_and_tempo_world_aggregation():
    from fiend import Action, Move, MoveType

    actors = [SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1) for _ in range(4)]
    critic = OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1)

    # Candidate 0: high-variance risky move (mean=0.60, worst 25%=0.10, best 25%=0.95)
    # Candidate 1: steady safe move        (mean=0.58, worst 25%=0.52, best 25%=0.64)
    w_risky = np.array([0.10, 0.10, 0.65, 0.65, 0.70, 0.70, 0.95, 0.95], dtype=np.float32)  # mean=0.60
    w_safe  = np.array([0.52, 0.52, 0.58, 0.58, 0.58, 0.58, 0.64, 0.64], dtype=np.float32)  # mean=0.58
    probs_lead = np.stack([w_risky, w_safe], axis=0)

    # Behind scenario (means <= 0.45): risky move has higher upside (best 25%=0.80 vs 0.44)
    b_risky = np.array([0.00, 0.00, 0.30, 0.30, 0.40, 0.40, 0.80, 0.80], dtype=np.float32)  # mean=0.375
    b_safe  = np.array([0.34, 0.34, 0.39, 0.39, 0.39, 0.39, 0.44, 0.44], dtype=np.float32)  # mean=0.390
    probs_behind = np.stack([b_risky, b_safe], axis=0)

    st = GameState()
    st.reset(7, BiddingMode.RANDOM)
    acts = st.legal_actions()[:2]

    eng_n = BeliefSearchEngine(actors, critic, cfg=BeliefSearchConfig(risk_mode="neutral", use_bf16=False), device="cpu")
    eng_c = BeliefSearchEngine(actors, critic, cfg=BeliefSearchConfig(risk_mode="cvar", risk_alpha=0.25, risk_weight=0.55, use_bf16=False), device="cpu")
    eng_o = BeliefSearchEngine(actors, critic, cfg=BeliefSearchConfig(risk_mode="optimistic", risk_alpha=0.25, risk_weight=0.55, use_bf16=False), device="cpu")
    eng_a = BeliefSearchEngine(actors, critic, cfg=BeliefSearchConfig(risk_mode="adaptive", risk_alpha=0.25, risk_weight=0.55, use_bf16=False), device="cpu")

    # Neutral picks higher mean (0 on lead, 1 on behind)
    assert int(np.argmax(eng_n._aggregate_world_probs(probs_lead, acts))) == 0
    assert int(np.argmax(eng_n._aggregate_world_probs(probs_behind, acts))) == 1
    # CVaR picks steady safe move (1) on lead
    assert int(np.argmax(eng_c._aggregate_world_probs(probs_lead, acts))) == 1
    # Optimistic picks high-upside move (0) on behind
    assert int(np.argmax(eng_o._aggregate_world_probs(probs_behind, acts))) == 0
    # Adaptive switches automatically: safe (1) when leading, risky (0) when behind!
    assert int(np.argmax(eng_a._aggregate_world_probs(probs_lead, acts))) == 1
    assert int(np.argmax(eng_a._aggregate_world_probs(probs_behind, acts))) == 0

    # Tempo mode prefers shedding more cards over PASS when world means tie
    eng_t = BeliefSearchEngine(
        actors, critic,
        cfg=BeliefSearchConfig(risk_mode="neutral", tempo_shed_weight=0.04, tempo_pass_penalty=0.02, use_bf16=False),
        device="cpu",
    )
    st.step_play(acts[0], validate=False)
    follow_acts = st.legal_actions()
    if len(follow_acts) >= 2 and follow_acts[0].logic.is_pass():
        tied = np.full((2, 8), 0.50, dtype=np.float32)
        sc_t = eng_t._aggregate_world_probs(tied, follow_acts[:2])
        assert sc_t[1] > sc_t[0]


def test_scheme_a_stylized_persona_biases_and_guardrail():
    from fiend import MoveType
    from fiend.bots import BUILTIN_PERSONAS, HeuristicTableAgent, StylizedTableAgent, compute_persona_logit_bias

    # 1. Verify Bomber vs Hoarder bias signs on an early-game hand with a 4-bomb
    st = GameState()
    st.reset(101, BiddingMode.RANDOM)
    # Force a bomb into current player's hand via custom playing state with >40 total cards
    h = [[0] * 15 for _ in range(4)]
    h[0][0] = 4   # 4x 3 (bomb)
    h[0][1] = 2   # pair 4
    h[0][2] = 6
    h[1][3] = 8
    h[1][4] = 4
    h[2][5] = 8
    h[2][6] = 4
    h[3][7] = 8
    h[3][8] = 4
    st.setup_custom_playing(h, [0] * 15, landlord=0, current_player=0)
    acts = st.legal_actions()
    bomb_idx = next(i for i, a in enumerate(acts) if a.logic.type == MoveType.BOMB)
    b_bomber = compute_persona_logit_bias(st, acts, BUILTIN_PERSONAS["Bomber"])
    b_hoarder = compute_persona_logit_bias(st, acts, BUILTIN_PERSONAS["Hoarder"])
    assert b_bomber[bomb_idx] > 1.5
    assert b_hoarder[bomb_idx] < -1.5

    # 2. Verify 1-move-win guardrail: even Hoarder with heavy negative bomb bias wins immediately with 4-bomb!
    actors = [SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1) for _ in range(4)]
    hoarder_ag = StylizedTableAgent(actors, None, BUILTIN_PERSONAS["Hoarder"], history_window=64, device="cpu", use_bf16=False)
    st_win = GameState()
    hw = [[0] * 15 for _ in range(4)]
    hw[0][5] = 4  # only 4x 8 left -> 1-move win!
    hw[1][1] = 4
    hw[2][2] = 4
    hw[3][3] = 4
    st_win.setup_custom_playing(hw, [0] * 15, landlord=0, current_player=0)
    win_acts = st_win.legal_actions()
    rng = np.random.default_rng(0)
    chosen, _ = hoarder_ag.select_play(st_win, win_acts, rng)
    assert win_acts[chosen].total == 4

    # 3. End-to-end 4-seat mixed table smoke test (1 StylizedTableAgent + 3 HeuristicTableAgents)
    agents = [hoarder_ag, HeuristicTableAgent(), HeuristicTableAgent(), HeuristicTableAgent()]
    st_g = GameState()
    st_g.reset(2026, BiddingMode.STANDARD)
    while st_g.phase == Phase.BIDDING:
        b = agents[int(st_g.current_player)].select_bid(st_g, rng)
        assert st_g.step_bid(b)
    while not st_g.done:
        la = st_g.legal_actions(4)
        idx, _ = agents[int(st_g.current_player)].select_play(st_g, la, rng)
        assert st_g.step_play(la[idx], validate=True)
    assert st_g.check_card_conservation() and sum(st_g.rewards()) == 0
