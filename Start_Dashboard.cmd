@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run Setup.cmd to install the project dependencies.
  pause
  exit /b 1
)
if not exist "cache\metadata.json" (
  .venv\Scripts\python.exe prepare.py
  if errorlevel 1 (pause & exit /b 1)
)
echo FraudLens is starting at http://127.0.0.1:8765
echo Leave this window open. Press Ctrl+C to stop.
.venv\Scripts\python.exe launch.py
pause
