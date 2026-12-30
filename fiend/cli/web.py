"""CLI entrypoint to launch the FIEND 4-AI Spectator Web Arena."""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fiend import BiddingMode
from fiend.cli.play import AIInspector
from fiend.search import BeliefSearchConfig
from fiend.web.arena import InspectorSeatController, SpectatorArena
from fiend.web.server import ArenaServerState, create_arena_http_server

DEFAULT_CKPT = _REPO_ROOT / "checkpoints" / "fiend_v3_robust" / "latest.pt"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FIEND Web Spectator Arena (4-AI Ningbo Doudizhu Broadcast Table)")
    p.add_argument(
        "--ckpt",
        type=str,
        default=str(DEFAULT_CKPT),
        help="Path to FIEND checkpoint (default: checkpoints/fiend_v3_robust/latest.pt; pass '' for HeuristicBot)",
    )
    p.add_argument("--belief-ckpt", type=str, default="", help="Optional external BeliefNet checkpoint")
    p.add_argument("--device", type=str, default="cpu", help="Torch device (default: cpu)")
    p.add_argument("--search", action="store_true", help="Enable BeliefSearch lookahead for AI decisions")
    p.add_argument("--search-worlds", type=int, default=16, help="Monte Carlo worlds when --search is enabled")
    p.add_argument("--seed", type=int, default=None, help="Initial deal seed (random if omitted)")
    p.add_argument("--host", type=str, default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8790, help="HTTP bind port (default: 8790)")
    p.add_argument("--interval-ms", type=int, default=1200, help="Auto-play step delay in ms (default: 1200)")
    p.add_argument("--paused", action="store_true", help="Start paused instead of auto-playing immediately")
    p.add_argument("--auto-next", action="store_true", help="Automatically deal a new game after each finish")
    p.add_argument("--open", action="store_true", help="Open browser automatically on startup")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    ckpt_path = args.ckpt.strip()
    if ckpt_path and not Path(ckpt_path).exists():
        print(f"[fiend-web] Warning: checkpoint not found at {ckpt_path}; falling back to HeuristicBot")
        ckpt_path = ""

    search_cfg = BeliefSearchConfig(num_worlds=args.search_worlds) if args.search else None
    print(f"[fiend-web] Loading AI from: {ckpt_path or 'HeuristicBot'} (device={args.device}, search={args.search}) ...")
    inspector = AIInspector(
        ckpt_path=ckpt_path or None,
        device=args.device,
        belief_ckpt=args.belief_ckpt or None,
        use_search=args.search,
        search_cfg=search_cfg,
    )

    if ckpt_path:
        p = Path(ckpt_path)
        style_tag = p.parent.name if p.parent.name else p.stem
        ai_name = f"FIEND ({style_tag})"
        ckpt_label = f"{p.parent.name}/{p.name}"
    else:
        style_tag = "heuristic"
        ai_name = "HeuristicBot"
        ckpt_label = "HeuristicBot"

    controllers = [InspectorSeatController(inspector, name=ai_name, style=style_tag) for _ in range(4)]
    arena = SpectatorArena(
        controllers,
        seed=args.seed,
        bidding_mode=BiddingMode.STANDARD,
        ckpt_label=ckpt_label,
    )
    state = ArenaServerState(
        arena,
        auto_play=not args.paused,
        interval_ms=args.interval_ms,
        auto_next_game=args.auto_next,
    )
    srv = create_arena_http_server(args.host, args.port, state)
    state.start()

    url = f"http://{args.host}:{args.port}"
    print(f"[fiend-web] Spectator Arena live at {url}  (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[fiend-web] Shutting down...")
    finally:
        state.stop()
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
