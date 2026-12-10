"""Command line: ``python -m conveyor run`` or ``python -m conveyor calibrate``."""
from __future__ import annotations

import argparse
import sys

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["calibrate"]:
        from . import calibrate

        return calibrate.main(argv[1:])

    parser = argparse.ArgumentParser(prog="conveyor", description="Real-time conveyor belt counter")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="start the live dashboard")
    run.add_argument("--config", default="configs/demo.yaml")
    run.add_argument("--source", help="video file, webcam index or RTSP/HTTP address (default: from the config)")
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8000)
    sub.add_parser("calibrate", help="mark the belt on a new camera")
    args = parser.parse_args(argv)

    from .server import serve

    cfg = load_config(args.config)
    serve(cfg, args.source or cfg.source, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
