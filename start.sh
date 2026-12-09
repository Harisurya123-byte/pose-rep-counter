#!/bin/sh
# Pose Rep Counter launcher (macOS / Linux).
# Creates a venv and installs dependencies on first run.
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    python3.12 -m venv .venv 2>/dev/null || python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python rep_counter.py "$@"
