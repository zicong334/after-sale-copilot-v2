@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Project .venv is missing. See README.md for setup.
    exit /b 1
)

"%PY%" -m app.eval.acceptance %*
