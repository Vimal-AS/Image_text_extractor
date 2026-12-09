@echo off
cd /d "%~dp0"
echo Starting TamilOCR Batch web app at http://127.0.0.1:5000 ...
"%~dp0.venv\Scripts\python.exe" run.py
pause
