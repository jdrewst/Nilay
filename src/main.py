"""Desktop entrypoint for Nilay.

Starts the local FastAPI server strictly on 127.0.0.1:<free_port> and launches
a native pywebview window pointing at the local dashboard.
"""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import uvicorn

from src.api.app import create_app
from src.config import NilayConfig, enforce_offline_env


def find_free_loopback_port() -> int:
    """Bind an ephemeral TCP port strictly on 127.0.0.1 and return it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    health_url = f"{base_url}/api/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch Nilay — 100% offline TagLish journal auditor."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Local TCP port on 127.0.0.1 (0 picks a free ephemeral port).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run the local 127.0.0.1 FastAPI server without opening a pywebview window.",
    )
    parser.add_argument(
        "--mock-nlp",
        action="store_true",
        help="Enable NILAY_MOCK_NLP=1 for lightweight testing without ONNX weights.",
    )
    return parser.parse_args()


def main() -> None:
    enforce_offline_env()
    args = parse_args()

    if args.mock_nlp:
        os.environ["NILAY_MOCK_NLP"] = "1"

    config = NilayConfig.from_env()
    host = "127.0.0.1"  # Hard-enforced loopback only
    port = args.port if args.port > 0 else find_free_loopback_port()
    base_url = f"http://{host}:{port}"

    app = create_app(config=config)

    if args.headless:
        print(f"[Nilay] Offline local server running at {base_url} (engine={app.state.analyzer.engine_mode})")
        uvicorn.run(app, host=host, port=port, log_level="info")
        return

    server_config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(server_config)
    server_thread = threading.Thread(target=server.run, name="nilay-api", daemon=True)
    server_thread.start()

    if not _wait_for_server(base_url):
        server.should_exit = True
        raise RuntimeError(f"Nilay local server failed to start on {base_url}")

    try:
        import webview

        webview.create_window(
            title="Nilay — Offline Journal Auditor",
            url=base_url,
            width=1280,
            height=840,
            min_size=(960, 640),
            text_select=True,
        )
        webview.start()
    finally:
        server.should_exit = True
        server_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
