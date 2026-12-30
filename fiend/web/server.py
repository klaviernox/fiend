"""Lightweight stdlib HTTP + SSE web server for FIEND Spectator Arena."""
from __future__ import annotations

import json
import queue
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from fiend.web.arena import SpectatorArena

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ArenaServerState:
    """Owns the SpectatorArena, auto-playback timer thread, and SSE subscriber fanout."""

    def __init__(
        self,
        arena: SpectatorArena,
        *,
        auto_play: bool = True,
        interval_ms: int = 1200,
        auto_next_game: bool = False,
    ) -> None:
        self.arena = arena
        self.playing: bool = bool(auto_play)
        self.interval_ms: int = max(150, min(5000, int(interval_ms)))
        self.auto_next_game: bool = bool(auto_next_game)

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop_evt = threading.Event()
        self._epoch: int = 0
        self._subscribers: List[queue.Queue[Optional[str]]] = []
        self._done_since: Optional[float] = None
        self._worker: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_evt.clear()
        self._worker = threading.Thread(target=self._run_loop, name="fiend-arena-loop", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        with self._lock:
            self._stop_evt.set()
            self._epoch += 1
            self._cond.notify_all()
            subs = list(self._subscribers)
        # Wake any blocked SSE handlers immediately so connections close cleanly
        for q in subs:
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put_nowait(None)
            except Exception:
                pass
        if self._worker is not None:
            self._worker.join(timeout=2.0)

    def snapshot_payload(self) -> Dict[str, Any]:
        with self._lock:
            state = self.arena.get_view_state()
            state["playback"] = {
                "playing": self.playing,
                "interval_ms": self.interval_ms,
                "auto_next_game": self.auto_next_game,
            }
            return state

    def subscribe(self) -> queue.Queue[Optional[str]]:
        q: queue.Queue[Optional[str]] = queue.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[Optional[str]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def broadcast(self) -> None:
        payload = json.dumps(self.snapshot_payload(), ensure_ascii=False)
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put_nowait(payload)
            except Exception:
                pass

    def handle_new_game(self, seed: Optional[int] = None, auto_play: Optional[bool] = None) -> Dict[str, Any]:
        with self._lock:
            self._epoch += 1
            self._done_since = None
            self.arena.new_game(seed=seed)
            if auto_play is not None:
                self.playing = bool(auto_play)
            self._cond.notify_all()
            snap = self.snapshot_payload()
        self.broadcast()
        return snap

    def handle_control(self, body: Dict[str, Any]) -> Dict[str, Any]:
        action = str(body.get("action", "")).strip().lower()
        with self._lock:
            self._epoch += 1
            if "interval_ms" in body and body["interval_ms"] is not None:
                self.interval_ms = max(150, min(5000, int(body["interval_ms"])))
            if "auto_next_game" in body and body["auto_next_game"] is not None:
                self.auto_next_game = bool(body["auto_next_game"])

            if action == "play":
                self.playing = True
            elif action == "pause":
                self.playing = False
            elif action == "toggle":
                self.playing = not self.playing
            elif action == "step_next":
                self.playing = False
                self.arena.step_next()
            elif action == "step_prev":
                self.playing = False
                self.arena.step_prev()
            elif action == "seek":
                self.playing = False
                self.arena.seek(int(body.get("step", 0)))
            elif action == "seek_start":
                self.playing = False
                self.arena.seek(0)
            elif action == "seek_end":
                self.playing = False
                self.arena.seek(10**9)

            self._cond.notify_all()
            snap = self.snapshot_payload()
        self.broadcast()
        return snap

    def _run_loop(self) -> None:
        while not self._stop_evt.is_set():
            did_broadcast = False
            sleep_sec: Optional[float] = None
            step_epoch = 0

            with self._lock:
                if self._stop_evt.is_set():
                    break
                if not self.playing:
                    self._cond.wait(timeout=0.5)
                    continue

                wait_sec = self.interval_ms / 1000.0
                st_view = self.arena.get_view_state()
                at_head = st_view["at_live_head"]
                game_done = st_view["game_done"]

                if game_done and at_head:
                    if self.auto_next_game:
                        now = time.monotonic()
                        if self._done_since is None:
                            self._done_since = now
                        delay_rem = max(2.8, wait_sec * 2.0) - (now - self._done_since)
                        if delay_rem <= 0.0:
                            self._done_since = None
                            self.arena.new_game(seed=None)
                            step_epoch = self._epoch
                            did_broadcast = True
                        else:
                            self._cond.wait(timeout=min(0.35, delay_rem))
                            continue
                    else:
                        # Pause cleanly when the game ends
                        self.playing = False
                        step_epoch = self._epoch
                        did_broadcast = True
                else:
                    self._done_since = None
                    t0 = time.monotonic()
                    # Advance 1 step atomically under self._lock so concurrent pause/new_game/seek never race
                    self.arena.step_next()
                    step_epoch = self._epoch
                    did_broadcast = True
                    elapsed = time.monotonic() - t0
                    sleep_sec = max(0.05, wait_sec - elapsed)

            if did_broadcast:
                self.broadcast()

            if sleep_sec is not None and sleep_sec > 0.0:
                with self._lock:
                    if not self._stop_evt.is_set() and self.playing and self._epoch == step_epoch:
                        self._cond.wait(timeout=sleep_sec)


def create_arena_http_server(host: str, port: int, state: ArenaServerState) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the spectator arena UI, JSON APIs, and SSE stream."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep console output clean

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(data, "application/json; charset=utf-8", status=status)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html_path = STATIC_DIR / "index.html"
                if not html_path.exists():
                    self._send_bytes(b"index.html not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json({"status": "ok", "ckpt": state.arena.ckpt_label})
                return

            if path == "/api/state":
                self._send_json(state.snapshot_payload())
                return

            if path == "/api/export":
                rep = state.arena.export_replay()
                data = json.dumps(rep, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="fiend_arena_seed_{rep["seed"]}.json"',
                )
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                q = state.subscribe()
                try:
                    init_msg = json.dumps(state.snapshot_payload(), ensure_ascii=False)
                    self.wfile.write(f"data: {init_msg}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while not state._stop_evt.is_set():
                        try:
                            msg = q.get(timeout=15.0)
                            if msg is None or state._stop_evt.is_set():
                                break
                            self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            if state._stop_evt.is_set():
                                break
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    state.unsubscribe(q)
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"invalid json: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/new_game":
                try:
                    seed_val = body.get("seed")
                    if seed_val in (None, ""):
                        seed_int = None
                    elif isinstance(seed_val, bool):
                        raise ValueError("seed must be an integer")
                    else:
                        seed_int = int(seed_val)
                    auto_play = body.get("auto_play")
                    res = state.handle_new_game(seed=seed_int, auto_play=auto_play)
                except (TypeError, ValueError) as exc:
                    self._send_json({"error": f"invalid parameter: {exc}"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(res)
                return

            if path == "/api/control":
                try:
                    res = state.handle_control(body)
                except (TypeError, ValueError) as exc:
                    self._send_json({"error": f"invalid parameter: {exc}"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(res)
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    class _ReusableThreadingServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _ReusableThreadingServer((host, port), _Handler)
