@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%APP_ENV%"=="" set "APP_ENV=test"

"%PY%" -m app.eval.acceptance %*
