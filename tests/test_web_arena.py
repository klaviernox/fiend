"""Tests for FIEND 4-AI Web Spectator Arena (engine, visual suits, timeline scrubbing, HTTP API, real checkpoint)."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from fiend import BiddingMode
from fiend.cli.play import AIInspector
from fiend.web.arena import InspectorSeatController, SpectatorArena
from fiend.web.server import ArenaServerState, create_arena_http_server

REPO_ROOT = Path(__file__).resolve().parent.parent
ROBUST_CKPT = REPO_ROOT / "checkpoints" / "fiend_v3_robust" / "latest.pt"


def _make_heuristic_arena(seed: int = 42) -> SpectatorArena:
    insp = AIInspector(ckpt_path=None, device="cpu")
    ctrls = [InspectorSeatController(insp, name="HeuristicBot", style="heuristic") for _ in range(4)]
    return SpectatorArena(ctrls, seed=seed, ckpt_label="HeuristicBot")


def test_spectator_arena_full_game_conservation_and_timeline() -> None:
    arena = _make_heuristic_arena(seed=12345)
    s0 = arena.get_view_state()
    assert s0["phase"] == "bidding"
    assert s0["view_step"] == 0
    assert s0["total_steps"] == 0
    assert sum(s["rem_count"] for s in s0["seats"]) == 100
    assert len(s0["bottom_cards"]) == 8
    assert sum(s0["remaining_ui"]) == 108

    # Play an entire game to completion and check card counts at every step
    steps = 0
    while not arena.st.done and steps < 260:
        st = arena.step_live()
        steps += 1
        for seat in range(4):
            assert st["seats"][seat]["rem_count"] == sum(arena.st.hands[seat])
        if st["phase"] == "playing":
            assert st["bottom_revealed"] is True
            assert st["landlord"] >= 0
            assert sum(st["remaining_ui"]) == sum(s["rem_count"] for s in st["seats"])

    end = arena.get_view_state()
    assert end["done"] is True
    assert end["winner_player"] in (0, 1, 2, 3)
    assert end["winner_team"] in ("landlord", "peasants")
    assert end["seats"][end["winner_player"]]["rem_count"] == 0
    assert end["total_steps"] == steps

    # Verify timeline scrubbing backward and forward
    prev = arena.step_prev()
    assert prev["view_step"] == steps - 1
    assert prev["at_live_head"] is False
    start = arena.seek(0)
    assert start["view_step"] == 0
    assert start["phase"] == "bidding"
    nxt = arena.step_next()
    assert nxt["view_step"] == 1

    rep = arena.export_replay()
    assert rep["format"] == "fiend_arena_replay_v1"
    assert len(rep["timeline"]) == steps + 1


def test_web_arena_http_endpoints() -> None:
    arena = _make_heuristic_arena(seed=99)
    srv_state = ArenaServerState(arena, auto_play=False, interval_ms=500)
    srv = create_arena_http_server("127.0.0.1", 0, srv_state)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    def _get(path: str):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
            return r.status, r.read()

    def _post(path: str, body: dict):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    try:
        code, html = _get("/")
        assert code == 200 and b"FIEND Arena" in html

        code, health_b = _get("/api/health")
        assert code == 200 and json.loads(health_b)["status"] == "ok"

        code, st0 = _post("/api/control", {"action": "step_next"})
        assert code == 200 and st0["view_step"] == 1

        code, st_prev = _post("/api/control", {"action": "step_prev"})
        assert code == 200 and st_prev["view_step"] == 0

        code, st_new = _post("/api/new_game", {"seed": 777, "auto_play": False})
        assert code == 200 and st_new["seed"] == 777 and st_new["view_step"] == 0

        code, exp_b = _get("/api/export")
        assert code == 200 and json.loads(exp_b)["seed"] == 777

        # Invalid parameters should return HTTP 400 rather than 500
        for path, bad_body in [
            ("/api/new_game", {"seed": "not-an-int"}),
            ("/api/new_game", {"seed": True}),
            ("/api/control", {"action": "seek", "step": "bad"}),
            ("/api/control", {"interval_ms": "fast"}),
        ]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(bad_body).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400
    finally:
        srv_state.stop()
        srv.shutdown()
        srv.server_close()


def test_random_bidding_mode_preserves_bottom_cards_and_search_insight() -> None:
    insp = AIInspector(ckpt_path=None, device="cpu")
    ctrls = [InspectorSeatController(insp, name="HeuristicBot", style="heuristic") for _ in range(4)]
    arena = SpectatorArena(ctrls, seed=31415, bidding_mode=BiddingMode.RANDOM, ckpt_label="HeuristicBot")
    s0 = arena.get_view_state()
    assert s0["phase"] == "playing"
    assert s0["bottom_revealed"] is True
    assert len(s0["bottom_cards"]) == 8
    ll = s0["landlord"]
    assert ll in (0, 1, 2, 3)
    assert s0["seats"][ll]["rem_count"] == 33
    assert sum(1 for c in s0["seats"][ll]["hand"] if c["is_bottom"]) == 8
    assert sum(s["rem_count"] for s in s0["seats"]) == 108

    # Verify search_ev metadata is exposed distinctly from policy prior when BeliefSearch runs
    actions = list(arena.st.legal_actions(4))
    assert len(actions) >= 2

    class _FakeSearchInspector:
        def __init__(self) -> None:
            self.last_search_result = SimpleNamespace(
                used_search=True,
                candidates=[(0, 0.35, 0.64, 0.63), (1, 0.25, 0.58, 0.57)],
            )

        def inspect_play(self, st, acts, top_k=4):
            return 0, [(0, acts[0], 0.64), (1, acts[1], 0.58)], 0.64

    ctrl = InspectorSeatController(_FakeSearchInspector(), name="SearchBot")  # type: ignore[arg-type]
    chosen, ins = ctrl.choose_play(arena.st, actions)
    assert chosen == 0
    assert ins.used_search is True
    assert ins.metric == "search_ev"
    assert ins.candidates[0]["prob"] == 0.35
    assert ins.candidates[0]["search_ev"] == 0.64


def test_server_state_pause_new_game_no_race_and_sse_shutdown() -> None:
    arena = _make_heuristic_arena(seed=101)
    srv_state = ArenaServerState(arena, auto_play=True, interval_ms=150)
    srv_state.start()
    try:
        # Let auto-play advance at least 1 step, then immediately reset paused on a fixed seed
        time.sleep(0.25)
        snap = srv_state.handle_new_game(seed=5555, auto_play=False)
        assert snap["seed"] == 5555
        assert snap["view_step"] == 0
        # Worker must NOT sneak in an extra step on the newly paused game
        time.sleep(0.30)
        after = srv_state.snapshot_payload()
        assert after["seed"] == 5555
        assert after["view_step"] == 0
        assert after["playback"]["playing"] is False

        # Subscribed SSE queue must receive None sentinel immediately on stop()
        q = srv_state.subscribe()
        srv_state.stop()
        assert q.get(timeout=1.0) is None
    finally:
        srv_state.stop()


def test_real_v3_robust_checkpoint_spectator_match() -> None:
    if not ROBUST_CKPT.exists():
        pytest.skip(f"Checkpoint not present at {ROBUST_CKPT}")
    insp = AIInspector(ckpt_path=ROBUST_CKPT, device="cpu")
    assert insp.has_neural_play is True
    assert insp.has_neural_critic is True
    ctrls = [InspectorSeatController(insp, name="FIEND (fiend_v3_robust)", style="fiend_v3_robust") for _ in range(4)]
    arena = SpectatorArena(ctrls, seed=2026, ckpt_label="fiend_v3_robust/latest.pt")

    # Step through bidding + first 12 plays with real neural policy & critic
    for _ in range(16):
        if arena.st.done:
            break
        arena.step_live()

    snap = arena.get_view_state()
    assert snap["phase"] in ("playing", "done")
    assert snap["landlord"] in (0, 1, 2, 3)
    assert len(snap["ll_win_curve"]) >= 1
    assert snap["last_insight"] is not None
    assert len(snap["last_insight"]["candidates"]) >= 1
