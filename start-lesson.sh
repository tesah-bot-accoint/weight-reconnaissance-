#!/bin/sh
# Opens the 3D lesson on macOS or Linux. Needs Python 3.10 or newer.
cd "$(dirname "$0")" && exec python3 -m weightrecon.learn
