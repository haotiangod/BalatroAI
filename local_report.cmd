@echo off
setlocal
cd /d "%~dp0"
set "PY=..\work\Forkei-BalatroAI\engine-py\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing Python environment. See README.md.
  pause
  exit /b 1
)
"%PY%" -X utf8 -S skip_report.py --show
if errorlevel 1 (
  pause
  exit /b 1
)
