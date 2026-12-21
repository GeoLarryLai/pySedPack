# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""pySedPack local browser app (FastAPI + uvicorn + Three.js WebGL)."""

from __future__ import annotations

import argparse
import socket
import threading
import webbrowser
from pathlib import Path

from fastapi import FastAPI

from .jobs import JobRunner
from .routes import register_routes
from .state import AppState

HOST = "127.0.0.1"


def _free_port(preferred: int = 8772) -> int:
    for port in (preferred, 0):
        with socket.socket() as sock:
            try:
                sock.bind((HOST, port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    raise OSError("No free local port available")


def create_app(workdir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="pySedPack", docs_url=None, redoc_url=None)
    state = AppState(workdir=workdir)
    runner = JobRunner()
    app.state.sedpack_state = state
    app.state.sedpack_runner = runner
    register_routes(app, state, runner)
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pysedpack-app",
        description="pySedPack interactive local browser app",
    )
    parser.add_argument("--port", type=int, default=None, help="Local TCP port (default: 8772 or next free)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    parser.add_argument("--workdir", type=str, default=None, help="Working directory for temporary runs and exports")
    args = parser.parse_args(argv)

    import uvicorn

    app = create_app(workdir=args.workdir)
    port = _free_port(args.port or 8772)
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=port, log_level="warning"))
    app.state.server = server
    url = f"http://{HOST}:{port}/"
    print(f"pySedPack app: {url}  (local only; Ctrl+C or Quit to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    print("pySedPack app stopped.", flush=True)
    return 0
