"""Open the 3D lesson in a browser. Needs only Python: no numpy, no internet."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LESSON = Path(__file__).parent / "lesson"


class Handler(SimpleHTTPRequestHandler):
    # Windows can map .js to text/plain in its registry, and browsers then refuse to run modules.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".css": "text/css", ".json": "application/json", ".mp3": "audio/mpeg"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def make_server(port: int = 0) -> ThreadingHTTPServer:
    """Listens on this computer only. Port 0 picks a free one."""
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(LESSON)))


def run(port: int = 0, open_browser: bool = True) -> int:
    try:
        server = make_server(port)
    except OSError as e:
        print(f"weightrecon: cannot use port {port}: {e}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"The lesson is at {url}\nPress Ctrl+C here to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_options(cli)
    options = cli.parse_args()
    sys.exit(run(options.port, not options.no_browser))
