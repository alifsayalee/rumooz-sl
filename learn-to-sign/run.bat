@echo off
rem Starts the learn-to-sign app on this computer only (http://127.0.0.1:8765). Close this window to stop it.
cd /d "%~dp0"
start "" http://127.0.0.1:8765
.venv\Scripts\python -m uvicorn server.app:app --app-dir backend --host 127.0.0.1 --port 8765
