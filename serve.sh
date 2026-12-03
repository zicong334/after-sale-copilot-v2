#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

mkdir -p .tmp
export APP_ENV="${APP_ENV:-test}"
if [ "$APP_ENV" = "test" ] && [ -z "${DATABASE_URL:-}" ]; then
  export DATABASE_URL="sqlite+pysqlite:///./.tmp/demo.db"
fi

echo "[serve] APP_ENV=$APP_ENV"
"$PY" -m alembic upgrade head
"$PY" -m app.seed
echo "[serve] Buyer UI : http://127.0.0.1:8000/"
echo "[serve] Agent UI : http://127.0.0.1:8000/agent.html"
exec "$PY" -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 60
