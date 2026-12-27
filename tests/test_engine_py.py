import random
import pytest

import fiend
from fiend import (
    Action,
    BiddingMode,
    GameState,
    Move,
    MoveType,
    Phase,
    WinnerTeam,
    beats,
    generate_legal_actions,
    is_legal_action,
)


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


def test_constants():
    assert fiend.NUM_PLAYERS == 4
    assert fiend.NUM_RANKS == 15
    assert fiend.DECK_SIZE == 108
    assert sum(fiend.MAX_COUNTS) == 108
    assert len(fiend.SEQ_TO_RANK) == 14


def test_sanity_1_pure_joker_restriction():
    hand = make_hand(SJ=1, BJ=1)
    acts = generate_legal_actions(hand)
    assert len(acts) == 2
    assert {a.logic.type for a in acts} == {MoveType.SINGLE}
    assert {a.logic.rank for a in acts} == {fiend.RANK_SJ, fiend.RANK_BJ}


def test_sanity_2_sequence_extremes():
    aa2233 = Move(MoveType.PAIR_STRAIGHT, 0, 3)
    m223344 = Move(MoveType.PAIR_STRAIGHT, 1, 3)
    assert beats(m223344, aa2233)
    assert not beats(aa2233, m223344)

    acts_qka = generate_legal_actions(make_hand(Q=2, K=2, A=2))
    assert any(a.logic == Move(MoveType.PAIR_STRAIGHT, 11, 3) for a in acts_qka)

    acts_ka2 = generate_legal_actions(make_hand(K=2, A=2, **{"2": 2}))
    assert not any(a.logic.type == MoveType.PAIR_STRAIGHT for a in acts_ka2)

    hand_all = [2] * 13 + [0, 0]
    hand_all[11] = 4  # 4 Aces
    acts_all = generate_legal_actions(hand_all)
    max_len = max(a.logic.length for a in acts_all if a.logic.type == MoveType.PAIR_STRAIGHT)
    assert max_len == 13


def test_sanity_3_butterfly_overlaps():
    half = make_hand(**{"3": 3, "4": 5, "5": 2})
    assert any(
        list(a.phys) == half and a.logic == Move(MoveType.BUTTERFLY, 2, 2)
        for a in generate_legal_actions(half)
    )

    full = make_hand(**{"3": 5, "4": 5})
    assert any(
        list(a.phys) == full and a.logic == Move(MoveType.BUTTERFLY, 2, 2)
        for a in generate_legal_actions(full)
    )

    scattered = make_hand(**{"3": 3, "4": 3, "7": 2, "9": 2})
    assert not any(a.logic.type == MoveType.BUTTERFLY for a in generate_legal_actions(scattered))


def test_sanity_4_super_bomb_and_joker_bomb():
    hand = make_hand(**{"5": 8, "SJ": 2, "BJ": 2})
    acts = generate_legal_actions(hand)
    assert any(list(a.phys) == hand and a.logic == Move(MoveType.BOMB, 2, 12) for a in acts)
    assert any(a.logic == Move(MoveType.JOKER_BOMB, 0, 4) for a in acts)
    assert beats(Move(MoveType.JOKER_BOMB, 0, 4), Move(MoveType.BOMB, 12, 12))


def test_sanity_5_soft_vs_hard_bomb():
    hand = make_hand(**{"5": 3, "SJ": 1})
    acts = generate_legal_actions(hand, Move(MoveType.BOMB, 2, 4))
    assert len(acts) == 1 and acts[0].logic.is_pass()


def test_sanity_6_ambiguity_and_dedup():
    hand_amb = make_hand(**{"3": 2, "4": 2, "SJ": 2})
    acts_amb = generate_legal_actions(hand_amb)
    logics_for_full = {
        (a.logic.type, a.logic.rank, a.logic.length)
        for a in acts_amb
        if list(a.phys) == hand_amb
    }
    assert (MoveType.PAIR_STRAIGHT, 2, 3) in logics_for_full  # 334455
    assert (MoveType.PAIR_STRAIGHT, 1, 3) in logics_for_full  # 223344
    assert (MoveType.TRIPLE_STRAIGHT, 2, 2) in logics_for_full  # 333444

    hand_dedup = make_hand(**{"3": 3, "SJ": 2})
    acts_dedup = generate_legal_actions(hand_dedup)
    tp_matches = [a for a in acts_dedup if a.logic == Move(MoveType.TRIPLE_PAIR, 0, 5)]
    assert len(tp_matches) == 1


def test_sanity_7_keep_natural_substitute_joker():
    hand = make_hand(**{"6": 2, "7": 2, "8": 2, "SJ": 1, "BJ": 1})
    last = Move(MoveType.PAIR_STRAIGHT, 2, 3)  # 334455
    target_logic = Move(MoveType.PAIR_STRAIGHT, 5, 3)  # 667788
    acts = generate_legal_actions(hand, last)
    phys_set = {tuple(a.phys) for a in acts if a.logic == target_logic}
    assert tuple(make_hand(**{"6": 2, "7": 2, "8": 2})) in phys_set
    assert tuple(make_hand(**{"6": 2, "7": 2, "8": 1, "SJ": 1})) in phys_set
    assert tuple(make_hand(**{"6": 2, "7": 2, "8": 1, "BJ": 1})) in phys_set
    assert tuple(make_hand(**{"6": 2, "7": 2, "SJ": 1, "BJ": 1})) in phys_set


def test_sanity_8_free_vs_follow_pass():
    hand = make_hand(**{"3": 1})
    assert not any(a.logic.is_pass() for a in generate_legal_actions(hand))
    assert any(a.logic.is_pass() for a in generate_legal_actions(hand, Move(MoveType.SINGLE, 5, 1)))


def test_full_game_lifecycle_random_and_standard():
    rng = random.Random(2026)
    st = GameState()

    for seed in range(1, 51):
        mode = BiddingMode.STANDARD if seed % 2 == 0 else BiddingMode.RANDOM
        st.reset(seed, mode)
        assert st.check_card_conservation()

        while st.phase == Phase.BIDDING:
            bids = st.legal_bids()
            assert len(bids) >= 1
            chosen = rng.choice(bids)
            assert st.step_bid(chosen)
            assert st.check_card_conservation()

        assert st.phase == Phase.PLAYING
        assert 0 <= st.landlord < 4
        assert sum(st.hands[st.landlord]) == 33

        steps = 0
        while not st.done:
            acts = st.legal_actions()
            assert len(acts) >= 1
            a = rng.choice(acts)
            assert is_legal_action(st.hands[st.current_player], st.last_move, a)
            assert st.step_play(a, validate=True)
            steps += 1
            assert steps < 5000

        assert st.check_card_conservation()
        rews = st.rewards()
        assert sum(rews) == 0
        assert st.winner_team in (WinnerTeam.LANDLORD, WinnerTeam.PEASANTS)
        if st.winner_team == WinnerTeam.LANDLORD:
            assert rews[st.landlord] == 3 * st.highest_bid
        else:
            assert rews[st.landlord] == -3 * st.highest_bid
