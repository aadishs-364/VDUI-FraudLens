@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 (pause & exit /b 1)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
.venv\Scripts\python.exe prepare.py
if errorlevel 1 (pause & exit /b 1)
.venv\Scripts\python.exe experiments.py
pause
