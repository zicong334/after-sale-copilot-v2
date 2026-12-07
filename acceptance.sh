#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

export APP_ENV="${APP_ENV:-test}"
exec "$PY" -m app.eval.acceptance "$@"
