from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fiend.live import LiveAdvisorEngine, SnapshotReconciler


class AdvisorServerState:
    """Thread-safe container holding the resident LiveAdvisorEngine & SnapshotReconciler."""

    def __init__(
        self,
        engine: LiveAdvisorEngine,
        my_seat: int = 0,
        replay_dir: Optional[str] = None,
        quiet: bool = False,
    ) -> None:
        self.engine = engine
        self.reconciler = SnapshotReconciler(my_seat=my_seat, force_first_bidder_on_passout=True)
        self.replay_dir = Path(replay_dir) if replay_dir else None
        if self.replay_dir is not None:
            self.replay_dir.mkdir(parents=True, exist_ok=True)
        self.quiet = quiet
        self.lock = threading.Lock()
        self._saved_done_game = False

    def _maybe_save_replay(self) -> Optional[str]:
        if self.replay_dir is None or not self.reconciler.session.done or self._saved_done_game:
            return None
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_p = self.replay_dir / f"live_game_{ts}.json"
        out_p.write_text(json.dumps(self.reconciler.session.export_replay(), ensure_ascii=False, indent=2), encoding="utf-8")
        self._saved_done_game = True
        return str(out_p)

    def handle_post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self.reconciler.session
            if path == "/reset":
                self.reconciler.reset(my_seat=body.get("my_seat"))
                self._saved_done_game = False
                return {"status": "ok", "state": sess.summary_dict()}

            if path == "/undo":
                ok = self.reconciler.undo()
                return {"status": "ok" if ok else "empty", "state": sess.summary_dict()}

            if path == "/new_game":
                sess.start_new_game(
                    my_hand=body["my_hand"],
                    my_seat=int(body.get("my_seat", sess.my_seat)),
                    first_bidder=int(body.get("first_bidder", 0)),
                )
                self.reconciler.prev_my_hand = list(sess.my_hand)
                self.reconciler.prev_active_seat = sess.current_player
                self.reconciler.prev_unseen = None
                self._saved_done_game = False
                out: Dict[str, Any] = {"status": "ok", "state": sess.summary_dict()}
                if body.get("auto_recommend", True) and sess.current_player == sess.my_seat:
                    out["recommendation"] = self.engine.recommend(sess)
                    if not self.quiet:
                        print("\n" + out["recommendation"]["text_hint"], flush=True)
                return out

            if path == "/bid":
                res = sess.apply_bid(seat=int(body["seat"]), bid=int(body["bid"]))
                out = {"status": "ok", "bid_result": res, "state": sess.summary_dict()}
                if body.get("auto_recommend", True) and sess.phase == "bidding" and sess.current_player == sess.my_seat:
                    out["recommendation"] = self.engine.recommend(sess)
                    if not self.quiet:
                        print("\n" + out["recommendation"]["text_hint"], flush=True)
                return out

            if path == "/set_landlord":
                sess.set_landlord(
                    landlord=int(body["landlord"]),
                    bid=int(body.get("bid", max(1, sess.highest_bid))),
                    bottom_cards=body.get("bottom_cards"),
                    my_hand=body.get("my_hand"),
                    seat_bids=body.get("seat_bids"),
                    my_seat=body.get("my_seat"),
                )
                self.reconciler.prev_my_hand = list(sess.my_hand)
                self.reconciler.prev_unseen = sess.unseen_cards()
                self.reconciler.prev_active_seat = sess.current_player
                self._saved_done_game = False
                out = {"status": "ok", "state": sess.summary_dict()}
                if body.get("auto_recommend", True) and sess.current_player == sess.my_seat:
                    out["recommendation"] = self.engine.recommend(sess)
                    if not self.quiet:
                        print("\n" + out["recommendation"]["text_hint"], flush=True)
                return out

            if path == "/play":
                act = sess.apply_play(
                    seat=int(body["seat"]),
                    cards=body.get("cards"),
                    is_pass=bool(body.get("pass", False)),
                    move_hint=body.get("move_hint"),
                )
                self.reconciler.prev_my_hand = list(sess.my_hand)
                self.reconciler.prev_unseen = sess.unseen_cards()
                self.reconciler.prev_active_seat = sess.current_player
                out = {"status": "ok", "action": repr(act), "state": sess.summary_dict()}
                saved = self._maybe_save_replay()
                if saved:
                    out["replay_saved"] = saved
                if body.get("auto_recommend", True) and (not sess.done) and sess.current_player == sess.my_seat:
                    out["recommendation"] = self.engine.recommend(
                        sess,
                        top_n=int(body.get("top_n", 3)),
                        use_search=body.get("search"),
                        risk_mode=body.get("risk_mode"),
                    )
                    if not self.quiet:
                        print("\n" + out["recommendation"]["text_hint"], flush=True)
                return out

            if path == "/recommend":
                rec = self.engine.recommend(
                    sess,
                    top_n=int(body.get("top_n", 3)),
                    use_search=body.get("search"),
                    risk_mode=body.get("risk_mode"),
                )
                if not self.quiet:
                    print("\n" + rec["text_hint"], flush=True)
                return {"status": "ok", "recommendation": rec, "state": sess.summary_dict()}

            if path == "/sync_frame":
                res = self.reconciler.sync_frame(body)
                if res.get("status") == "ok" and res.get("events") and not self.quiet:
                    print(f"[Sync] {' | '.join(res['events'])}", flush=True)
                if res.get("warnings") and not self.quiet:
                    print(f"[Warn] {' ; '.join(res['warnings'])}", flush=True)
                if res.get("status") == "ok" and res.get("should_recommend") and body.get("auto_recommend", True):
                    rec = self.engine.recommend(
                        sess,
                        top_n=int(body.get("top_n", 3)),
                        use_search=body.get("search"),
                        risk_mode=body.get("risk_mode"),
                    )
                    res["recommendation"] = rec
                    if not self.quiet:
                        print("\n" + rec["text_hint"], flush=True)
                saved = self._maybe_save_replay()
                if saved:
                    res["replay_saved"] = saved
                return res

            raise KeyError(f"Unknown endpoint: {path}")


def create_advisor_http_server(
    host: str,
    port: int,
    server_state: AdvisorServerState,
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal clean for live text hints
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "ckpt": server_state.engine.ckpt_path,
                        "device": str(server_state.engine.device),
                        "search_enabled": server_state.engine.use_search,
                    },
                )
            elif self.path == "/state":
                with server_state.lock:
                    self._send_json(200, {"status": "ok", "state": server_state.reconciler.session.summary_dict()})
            elif self.path == "/replay":
                with server_state.lock:
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "replay": server_state.reconciler.session.export_replay(),
                            "state": server_state.reconciler.session.summary_dict(),
                        },
                    )
            else:
                self._send_json(404, {"status": "error", "error": f"Not found: {self.path}"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                resp = server_state.handle_post(self.path, body)
                self._send_json(200, resp)
            except KeyError as exc:
                self._send_json(404, {"status": "error", "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"status": "error", "error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FIEND Local Live Advisor Server (Text-Hint Only, Read-Only Assist)")
    p.add_argument("--ckpt", type=str, default=str(_REPO_ROOT / "checkpoints" / "fiend_v3_robust" / "latest.pt"))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--my-seat", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-search", action="store_true", help="Disable AuxSearchV2 (use 2ms bare policy)")
    p.add_argument("--risk-mode", type=str, default="neutral", choices=["neutral", "cvar", "optimistic", "adaptive"])
    p.add_argument("--num-worlds", type=int, default=64)
    p.add_argument("--rollout-depth", type=int, default=8)
    p.add_argument("--num-threads", type=int, default=12)
    p.add_argument("--replay-dir", type=str, default="", help="Optional directory to auto-save finished live games")
    p.add_argument("--quiet", action="store_true", help="Do not print live hints to server terminal")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    engine = LiveAdvisorEngine(
        ckpt_path=args.ckpt,
        device=args.device,
        use_search=not args.no_search,
        risk_mode=args.risk_mode,
        num_worlds=args.num_worlds,
        rollout_depth=args.rollout_depth,
        num_threads=args.num_threads,
    )
    state = AdvisorServerState(engine=engine, my_seat=args.my_seat, replay_dir=args.replay_dir or None, quiet=args.quiet)
    srv = create_advisor_http_server(args.host, args.port, state)
    print(
        f"=== FIEND Live Advisor Server Ready ===\n"
        f"  URL:    http://{args.host}:{args.port}\n"
        f"  Model:  {args.ckpt} ({engine.device}, Search={'ON' if engine.use_search else 'OFF'}, Risk={args.risk_mode})\n"
        f"  Routes: GET /health, GET /state, GET /replay, POST /sync_frame, /new_game, /bid, /set_landlord, /play, /recommend, /undo, /reset\n"
        f"  Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[FIEND Advisor] Stopped.", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
