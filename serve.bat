@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

if not exist ".tmp" mkdir ".tmp"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"

if "%APP_ENV%"=="" set "APP_ENV=test"
if "%APP_ENV%"=="test" (
  if "%DATABASE_URL%"=="" set "DATABASE_URL=sqlite+pysqlite:///./.tmp/demo.db"
)

echo [serve] APP_ENV=%APP_ENV%
echo [serve] Running Alembic migrations...
"%PY%" -m alembic upgrade head
if errorlevel 1 exit /b 1

echo [serve] Seeding idempotent demo orders...
"%PY%" -m app.seed
if errorlevel 1 exit /b 1

echo [serve] Starting After-Sale Copilot v2 at http://127.0.0.1:8000 ...
echo [serve] Buyer UI : http://127.0.0.1:8000/
echo [serve] Agent UI : http://127.0.0.1:8000/agent.html
"%PY%" -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 60
