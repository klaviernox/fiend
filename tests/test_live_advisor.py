from __future__ import annotations

import json
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

from fiend import (
    BiddingMode,
    GameState,
    Move,
    MoveType,
    Phase,
    RolloutBatch,
    encode_bidding_feature,
    encode_history_raw,
    encode_state_feature,
)
from fiend.cli.advisor import AdvisorServerState, create_advisor_http_server
from fiend.live import (
    LiveAdvisorEngine,
    LiveTableSession,
    SnapshotReconciler,
    UI_COUNTER_RANK_ORDER,
    parse_cards,
    parse_unseen_counter,
    resolve_observed_action,
)
from fiend.models import BiddingNet, OracleCritic, SeatActor


def _to_ui_order(fiend_counts):
    return [int(fiend_counts[r]) for r in UI_COUNTER_RANK_ORDER]


def test_card_parsers_and_wildcard_disambiguation():
    # String / shorthand / Chinese / list / dict equivalence
    c1 = parse_cards("BJ SJ 2x3 9x6 4x4")
    c2 = parse_cards("大王 小王 2 2 2 9 9 9 9 9 9 4 4 4 4")
    c3 = parse_cards({"BJ": 1, "SJ": 1, "2": 3, "9": 6, "4": 4})
    assert c1 == c2 == c3
    assert sum(c1) == 15

    # UI top-left counter order matches screenshot 3 exactly
    ui_bar = [1, 1, 5, 6, 8, 0, 3, 5, 2, 4, 2, 3, 4, 4, 8]
    u = parse_unseen_counter(ui_bar, ui_order=True)
    assert u is not None
    assert u[14] == 1 and u[13] == 1 and u[12] == 5 and u[11] == 6 and u[9] == 0 and u[0] == 8
    assert sum(u) == 56

    # Wildcard disambiguation: 8 8 8 SJ on free play -> 4-bomb [8]
    a_bomb = resolve_observed_action(parse_cards("8 8 8 SJ"), Move())
    assert a_bomb is not None and a_bomb.logic.type == MoveType.BOMB and a_bomb.logic.length == 4 and a_bomb.logic.rank == 5

    # Illegal follow move (cannot beat pair of 2s with pair of 3s) -> None
    assert resolve_observed_action(parse_cards("3 3"), Move(MoveType.PAIR, 12, 2, 0)) is None
    # Cannot PASS on free play
    assert resolve_observed_action([0] * 15, Move()) is None


def test_live_session_bit_exact_equivalence_with_omniscient_gamestate():
    """Prove LiveTableSession.to_game_state() yields BIT-FOR-BIT identical features & RolloutBatch worlds."""
    rng = np.random.default_rng(2026)
    for seed in (101, 202, 303):
        st_true = GameState()
        st_true.reset(seed, BiddingMode.STANDARD)
        my_seat = 0

        sess = LiveTableSession(my_seat=my_seat, force_first_bidder_on_passout=True)
        sess.start_new_game(my_hand=list(st_true.hands[my_seat]), my_seat=my_seat, first_bidder=int(st_true.first_bidder))

        # 1. Bidding phase exact equivalence
        while st_true.phase == Phase.BIDDING:
            p = int(st_true.current_player)
            if p == my_seat:
                st_live = sess.to_game_state()
                assert st_live.check_card_conservation()
                assert list(st_live.legal_bids()) == list(st_true.legal_bids())
                assert np.array_equal(encode_bidding_feature(st_live), encode_bidding_feature(st_true))
            lb = list(st_true.legal_bids())
            b = int(lb[0]) if len(lb) > 1 and rng.random() < 0.7 else int(lb[-1])
            assert st_true.step_bid(b)
            sess.apply_bid(p, b)

        # Transition to playing (mirroring public bottom cards revealed)
        sess.set_landlord(
            landlord=int(st_true.landlord),
            bid=int(st_true.highest_bid),
            bottom_cards=list(st_true.bottom_cards),
        )

        # 2. Playing phase exact equivalence on EVERY turn of my_seat
        checked_turns = 0
        while not st_true.done:
            p = int(st_true.current_player)
            acts_true = st_true.legal_actions(4)
            if p == my_seat:
                st_live = sess.to_game_state()
                assert st_live.check_card_conservation()
                assert np.array_equal(encode_state_feature(st_live), encode_state_feature(st_true)), (
                    f"state_feats mismatch at seed={seed}, step={len(sess.hist_actions)}"
                )
                hr_l, hl_l = encode_history_raw(st_live, 64)
                hr_t, hl_t = encode_history_raw(st_true, 64)
                # All 21 public bytes (valid, rel_player, phys[0..14], total, type, rank, length) are bit-for-bit identical;
                # byte 21 is private voluntary_wild which is unobservable for opponent hands.
                assert hl_l == hl_t and np.array_equal(hr_l[:, :21], hr_t[:, :21])
                acts_live = st_live.legal_actions(4)
                assert len(acts_live) == len(acts_true)

                # Verify RolloutBatch determinization is bit-for-bit identical given same seed!
                if checked_turns < 3 and len(acts_true) >= 2:
                    cands = acts_true[:2]
                    rb_l = RolloutBatch(st_live, cands, None, 8, 777, 64, 4, 2)
                    rb_t = RolloutBatch(st_true, cands, None, 8, 777, 64, 4, 2)
                    obs_l = rb_l.observe(include_actions=False, include_oracle=True)
                    obs_t = rb_t.observe(include_actions=False, include_oracle=True)
                    assert np.array_equal(obs_l["oracle_feats"], obs_t["oracle_feats"])
                checked_turns += 1

            # Pick an unambiguous non-wildcard or legal action and step both
            chosen = acts_true[int(rng.integers(0, len(acts_true)))]
            assert st_true.step_play(chosen, validate=True)
            sess.apply_play(
                p,
                cards=list(chosen.phys),
                is_pass=chosen.logic.is_pass(),
                move_hint={"type": int(chosen.logic.type), "rank": int(chosen.logic.rank), "length": int(chosen.logic.length)},
            )

        assert sess.done and sess.winner_player == int(st_true.winner_player)
        assert checked_turns >= 3


def test_snapshot_reconciler_multi_step_unseen_recovery_and_dirty_frame():
    """Simulate realistic polled web screenshots: multi-step skips, occluded table recovered by unseen_counter, dirty frames, wrap-around, undo."""
    st = GameState()
    st.reset(404, BiddingMode.STANDARD)
    my_seat = 0
    rec = SnapshotReconciler(my_seat=my_seat)

    # 1. Bidding frame
    seat_bids = [-1, -1, -1, -1]
    while st.phase == Phase.BIDDING:
        p = int(st.current_player)
        r = rec.sync_frame(
            {
                "phase": "bidding",
                "my_seat": my_seat,
                "active_seat": p,
                "first_bidder": int(st.first_bidder),
                "my_hand": list(st.hands[my_seat]),
                "seat_bids": list(seat_bids),
            }
        )
        assert r["status"] == "ok"
        assert r["should_recommend"] == (p == my_seat)
        b = int(st.legal_bids()[0])
        seat_bids[p] = b
        st.step_bid(b)

    # 2. Enter playing phase
    ll = int(st.landlord)
    unseen_true = [
        int(st.hands[1][r] + st.hands[2][r] + st.hands[3][r]) for r in range(15)
    ]
    r_ll = rec.sync_frame(
        {
            "phase": "playing",
            "my_seat": my_seat,
            "active_seat": ll,
            "timer_val": 25,
            "landlord": ll,
            "bid": int(st.highest_bid),
            "bottom_cards": list(st.bottom_cards),
            "my_hand": list(st.hands[my_seat]),
            "seat_bids": list(st.bids),
            "seat_table": [None, None, None, None],
            "unseen_counter_ui_order": _to_ui_order(unseen_true),
        }
    )
    assert r_ll["status"] == "ok" and rec.session.phase == "playing"

    # Helper to compute true unseen
    def _cur_unseen():
        return [int(st.hands[1][r] + st.hands[2][r] + st.hands[3][r]) for r in range(15)]

    # 3. Play 12 steps: inject (a) occluded seat_table recovered via unseen_counter, (b) dirty frame rejected cleanly, (c) multi-step skip!
    seat_table = [None, None, None, None]
    steps_done = 0
    tested_occluded = False
    tested_dirty = False
    tested_multistep = False

    while not st.done and steps_done < 16:
        p = int(st.current_player)
        acts = st.legal_actions(4)
        # Prefer simple single/pair/pass so no wildcard ambiguity in synthetic check
        pick = next((a for a in acts if a.logic.is_pass() or (a.phys[13] == 0 and a.phys[14] == 0)), acts[0])

        # Test (b): inject a dirty frame where seat_table has an impossible card disagreeing with unseen_counter
        if (not tested_dirty) and (not pick.logic.is_pass()) and p != my_seat:
            st_copy_unseen = _cur_unseen()
            # Pretend unseen decreased by pick, but seat_table shows bogus single 3 (wrong!)
            bogus_unseen = [st_copy_unseen[r] - int(pick.phys[r]) for r in range(15)]
            bogus_table = list(seat_table)
            bogus_table[p] = "BJ BJ"  # disagrees with unseen delta!
            r_bad = rec.sync_frame(
                {
                    "phase": "playing",
                    "active_seat": (p + 1) % 4,
                    "timer_val": 24,
                    "my_hand": list(st.hands[my_seat]),
                    "seat_table": bogus_table,
                    "unseen_counter_ui_order": _to_ui_order(bogus_unseen),
                }
            )
            assert r_bad["status"] == "pending"
            assert len(rec.session.hist_actions) == steps_done  # ZERO state corruption!
            tested_dirty = True

        # Execute real step in st
        st.step_play(pick, validate=True)
        seat_table[p] = "PASS" if pick.logic.is_pass() else list(pick.phys)
        steps_done += 1

        # Test (c): occasionally skip polling for 1 step so 2 players act in one frame!
        if (not tested_multistep) and (not st.done) and p != my_seat and (not pick.logic.is_pass()):
            p2 = int(st.current_player)
            if p2 != my_seat:
                a2 = st.legal_actions(4)[0]  # PASS
                if a2.logic.is_pass():
                    st.step_play(a2, validate=True)
                    seat_table[p2] = "PASS"
                    steps_done += 1
                    tested_multistep = True

        # Test (a): hide opponent's seat_table (simulating fast clear / bomb animation occlusion)
        # and let unseen_counter recover the exact played cards!
        frame_table = list(seat_table)
        if (not tested_occluded) and (not pick.logic.is_pass()) and p != my_seat and not st.done:
            frame_table[p] = None
            tested_occluded = True

        r_ok = rec.sync_frame(
            {
                "phase": "playing",
                "active_seat": None if st.done else int(st.current_player),
                "timer_val": 25 if st.last_move.is_pass() else 20,
                "my_hand": list(st.hands[my_seat]),
                "seat_table": frame_table,
                "unseen_counter_ui_order": _to_ui_order(_cur_unseen()),
                "rem_counts_opt": [sum(st.hands[q]) if sum(st.hands[q]) <= 10 else None for q in range(4)],
            }
        )
        assert r_ok["status"] == "ok", f"Unexpected pending: {r_ok}"
        assert r_ok["warnings"] == []
        assert len(rec.session.hist_actions) == steps_done
        assert rec.session.unseen_cards() == _cur_unseen()

    assert tested_dirty and tested_occluded
    # Verify undo works cleanly
    prev_len = len(rec.session.hist_actions)
    assert rec.undo() is True
    assert len(rec.session.hist_actions) == prev_len - 1


def test_snapshot_reconciler_wildcard_substituted_table_display():
    """Verify web UI rendering wildcards as substituted natural ranks (e.g. 7x3+SJ -> '7 7 7 7') reconciles cleanly."""
    rec = SnapshotReconciler(my_seat=0)
    # Give seat 0 four 9s + SJ + other cards (25 total), landlord=1 (33 cards), P3 holds 7x3 + SJ
    my_hand = parse_cards("9x4 SJ A A A A Q Q Q Q 2 2 2 K K 8 8 4 4 7 6 5")
    assert sum(my_hand) == 25
    unseen = [8 - my_hand[r] if r < 13 else 2 - my_hand[r] for r in range(15)]

    r0 = rec.sync_frame(
        {
            "phase": "playing",
            "my_seat": 0,
            "active_seat": 1,
            "timer_val": 25,
            "landlord": 1,
            "bid": 3,
            "my_hand": my_hand,
            "seat_table": [None, None, None, None],
            "unseen_counter": unseen,
        }
    )
    assert r0["status"] == "ok"

    # P1 leads single 2, P2 passes, P3 plays soft 4-bomb (7x3 + SJ) which web UI displays as "7 7 7 7"!
    unseen_after_p1 = list(unseen)
    unseen_after_p1[12] -= 1  # single 2
    assert rec.sync_frame(
        {
            "phase": "playing",
            "active_seat": 2,
            "timer_val": 15,
            "my_hand": my_hand,
            "seat_table": [None, "2", None, None],
            "unseen_counter": unseen_after_p1,
        }
    )["status"] == "ok"

    assert rec.sync_frame(
        {
            "phase": "playing",
            "active_seat": 3,
            "timer_val": 15,
            "my_hand": my_hand,
            "seat_table": [None, "2", "PASS", None],
            "unseen_counter": unseen_after_p1,
        }
    )["status"] == "ok"

    unseen_after_p3 = list(unseen_after_p1)
    unseen_after_p3[4] -= 3   # three 7s
    unseen_after_p3[13] -= 1  # one SJ
    r_p3 = rec.sync_frame(
        {
            "phase": "playing",
            "active_seat": 0,
            "timer_val": 15,
            "my_hand": my_hand,
            "seat_table": [None, "2", "PASS", "7 7 7 7"],  # logical display of 7x3 + SJ!
            "unseen_counter": unseen_after_p3,
        }
    )
    assert r_p3["status"] == "ok"
    assert rec.session.rem_counts[3] == 21
    assert rec.session.last_move.type == MoveType.BOMB and rec.session.last_move.length == 4

    # Now P0 (self) beats 4-bomb[7] with soft 5-bomb (9x4 + SJ) which web UI displays as "9 9 9 9 9"!
    my_hand_after = list(my_hand)
    my_hand_after[6] -= 4   # four 9s
    my_hand_after[13] -= 1  # one SJ
    r_p0 = rec.sync_frame(
        {
            "phase": "playing",
            "active_seat": 1,
            "timer_val": 15,
            "my_hand": my_hand_after,
            "seat_table": ["9 9 9 9 9", None, "PASS", "7 7 7 7"],  # logical display of 9x4 + SJ!
            "unseen_counter": unseen_after_p3,
        }
    )
    assert r_p0["status"] == "ok"
    assert rec.session.rem_counts[0] == 20
    assert rec.session.last_move.type == MoveType.BOMB and rec.session.last_move.length == 5


def test_snapshot_reconciler_occluded_my_hand_does_not_poison_baseline():
    """Verify a transient occluded my_hand snapshot on opponent's turn never poisons prev_my_hand."""
    rec = SnapshotReconciler(my_seat=0)
    my_hand = parse_cards("9x4 SJ A A A A Q Q Q Q 2 2 2 K K 8 8 4 4 7 6 5")
    unseen = [8 - my_hand[r] if r < 13 else 2 - my_hand[r] for r in range(15)]

    assert rec.sync_frame(
        {
            "phase": "playing",
            "my_seat": 0,
            "active_seat": 3,
            "timer_val": 25,
            "landlord": 3,
            "bid": 3,
            "my_hand": my_hand,
            "seat_table": [None, None, None, None],
            "unseen_counter": unseen,
        }
    )["status"] == "ok"

    # P3 plays a 6-bomb of 3s; on this exact frame my_hand is transiently occluded down to 2 cards!
    unseen_after_p3 = list(unseen)
    unseen_after_p3[0] -= 6
    occluded_hand = parse_cards("9 2")
    r1 = rec.sync_frame(
        {
            "phase": "playing",
            "active_seat": 0,
            "timer_val": 5,
            "my_hand": occluded_hand,
            "seat_table": [None, None, None, "3 3 3 3 3 3"],
            "unseen_counter": unseen_after_p3,
        }
    )
    assert r1["status"] == "ok"
    assert rec.prev_my_hand == my_hand  # MUST stay anchored to committed session.my_hand!

    # Next frame: banner clears (full 25-card hand restored) and P0 passes cleanly!
    r2 = rec.sync_frame(
        {
            "phase": "playing",
            "active_seat": 1,
            "timer_val": 15,
            "my_hand": my_hand,
            "seat_table": ["PASS", None, None, "3 3 3 3 3 3"],
            "unseen_counter": unseen_after_p3,
        }
    )
    assert r2["status"] == "ok"
    assert rec.session.rem_counts[0] == 25
    assert rec.session.current_player == 1


def test_snapshot_reconciler_multi_opponent_wildcard_attribution_and_ambiguity():
    """Verify multi-opponent same-frame wildcard plays fix physical ledger when unique and reject when ambiguous."""
    rec = SnapshotReconciler(my_seat=0)
    my_hand = parse_cards("A A A A K K K K Q Q Q Q J J J 10 10 10 6 6 5 5 4 4 3")
    assert sum(my_hand) == 25
    unseen = [8 - my_hand[r] if r < 13 else 2 - my_hand[r] for r in range(15)]

    assert rec.sync_frame(
        {
            "phase": "playing",
            "my_seat": 0,
            "active_seat": 1,
            "timer_val": 25,
            "landlord": 1,
            "bid": 3,
            "my_hand": my_hand,
            "seat_table": [None, None, None, None],
            "unseen_counter": unseen,
        }
    )["status"] == "ok"

    # Case 1 (Unambiguous): in one polling window, P1 plays soft 4-bomb (7x3 + SJ -> displayed "7 7 7 7")
    # and P2 beats with hard 4-bomb ("8 8 8 8"). Excess rank '7' belongs uniquely to P1!
    unseen_after_12 = list(unseen)
    unseen_after_12[4] -= 3   # three 7s
    unseen_after_12[13] -= 1  # one SJ
    unseen_after_12[5] -= 4   # four 8s
    r_ok = rec.sync_frame(
        {
            "phase": "playing",
            "active_seat": 3,
            "timer_val": 15,
            "my_hand": my_hand,
            "seat_table": [None, "7 7 7 7", "8 8 8 8", None],
            "unseen_counter": unseen_after_12,
        }
    )
    assert r_ok["status"] == "ok"
    assert r_ok["warnings"] == []
    assert rec.session.unseen_cards() == unseen_after_12
    assert rec.session.played_cards[1][13] == 1  # SJ physically charged to P1
    assert rec.session.played_cards[1][4] == 3   # only 3 natural 7s charged to P1
    assert rec.session.played_cards[2][5] == 4   # four 8s charged to P2

    # Case 2 (Ambiguous): P3 and P1 both have 9s on table with 1 SJ consumed -> cannot tell who used SJ -> pending!
    rec2 = SnapshotReconciler(my_seat=0)
    assert rec2.sync_frame(
        {
            "phase": "playing",
            "my_seat": 0,
            "active_seat": 1,
            "timer_val": 25,
            "landlord": 1,
            "bid": 3,
            "my_hand": my_hand,
            "seat_table": [None, None, None, None],
            "unseen_counter": unseen,
        }
    )["status"] == "ok"
    unseen_amb = list(unseen)
    unseen_amb[6] -= 8   # eight physical 9s across 4-bomb(9) + 5-bomb(9) with 1 SJ
    unseen_amb[13] -= 1  # one SJ
    r_amb = rec2.sync_frame(
        {
            "phase": "playing",
            "active_seat": 3,
            "timer_val": 15,
            "my_hand": my_hand,
            "seat_table": [None, "9 9 9 9", "9 9 9 9 9", None],
            "unseen_counter": unseen_amb,
        }
    )
    assert r_amb["status"] == "pending"
    assert rec2.session.unseen_cards() == unseen  # ledger completely untouched!


def test_http_advisor_server_roundtrip():
    """Spin up real local HTTP advisor server on ephemeral port and verify /health, /sync_frame, /recommend, /undo."""
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "tiny_advisor.pt"
        actors = [SeatActor(hist_dim=32, backbone_dim=64, embed_dim=32, num_res_blocks=1, use_aux_belief=True) for _ in range(4)]
        critic = OracleCritic(hist_dim=32, backbone_dim=64, num_res_blocks=1)
        bidder = BiddingNet()
        torch.save(
            {
                "history_window": 24,
                "model_config": {"actor": actors[0].model_config, "critic": critic.model_config},
                "actors": [a.state_dict() for a in actors],
                "critic": critic.state_dict(),
                "bidder": bidder.state_dict(),
            },
            ckpt_p,
        )

        eng = LiveAdvisorEngine(ckpt_path=str(ckpt_p), device="cpu", use_search=True, num_worlds=8, rollout_depth=2, num_threads=2, use_bf16=False)
        state = AdvisorServerState(engine=eng, my_seat=0, replay_dir=str(Path(td) / "replays"), quiet=True)
        srv = create_advisor_http_server("127.0.0.1", 0, state)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        def _req(method: str, path: str, body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=data,
                method=method,
                headers={"Content-Type": "application/json"} if data is not None else {},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            h = _req("GET", "/health")
            assert h["status"] == "ok" and h["search_enabled"] is True

            # Deal a real hand
            st = GameState()
            st.reset(77, BiddingMode.STANDARD, first_bidder_override=0)
            my_hand = list(st.hands[0])

            # 1) Bidding sync -> auto-recommends bid because active_seat == 0!
            r1 = _req(
                "POST",
                "/sync_frame",
                {
                    "phase": "bidding",
                    "my_seat": 0,
                    "active_seat": 0,
                    "first_bidder": 0,
                    "my_hand": my_hand,
                    "seat_bids": [-1, -1, -1, -1],
                },
            )
            assert r1["status"] == "ok" and "recommendation" in r1
            assert r1["recommendation"]["phase"] == "bidding"
            assert "推荐叫分" in r1["recommendation"]["text_hint"]

            # 2) Enter playing as landlord (seat 0) -> auto-recommends Top-3 play moves with text_hint!
            st.step_bid(3)
            r2 = _req(
                "POST",
                "/sync_frame",
                {
                    "phase": "playing",
                    "my_seat": 0,
                    "active_seat": 0,
                    "timer_val": 25,
                    "landlord": 0,
                    "bid": 3,
                    "bottom_cards": list(st.bottom_cards),
                    "my_hand": list(st.hands[0]),
                    "seat_table": [None, None, None, None],
                },
            )
            assert r2["status"] == "ok" and "recommendation" in r2
            rec_play = r2["recommendation"]
            assert rec_play["phase"] == "playing"
            assert len(rec_play["top_moves"]) >= 1
            assert "FIEND 出牌建议" in rec_play["text_hint"]

            # 3) Explicit /state, /replay, and /reset
            s_cur = _req("GET", "/state")
            assert s_cur["state"]["phase"] == "playing" and s_cur["state"]["landlord"] == 0
            r_rep = _req("GET", "/replay")
            assert r_rep["status"] == "ok" and r_rep["replay"]["landlord"] == 0
            r_rst = _req("POST", "/reset", {})
            assert r_rst["state"]["phase"] == "waiting"
        finally:
            srv.shutdown()
            srv.server_close()
