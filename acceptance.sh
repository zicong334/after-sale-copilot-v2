#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
    echo "Project .venv is missing. See README.md for setup." >&2
    exit 1
fi

exec "$PY" -m app.eval.acceptance "$@"
