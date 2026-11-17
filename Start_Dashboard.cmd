@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run Setup.cmd to install the project dependencies.
  pause
  exit /b 1
)
if not defined VDUI_SOURCE set "VDUI_SOURCE=cloud/source"
if not defined VDUI_CACHE set "VDUI_CACHE=cloud/cache"
echo FraudLens is starting at http://127.0.0.1:8765
echo Leave this window open. Press Ctrl+C to stop.
.venv\Scripts\python.exe launch.py
pause
