@echo off
rem Starts the whole Rumooz app on this computer and opens the dashboard (http://127.0.0.1:8765).
rem Two windows open: "main app" (dashboard, sign to text, learn to sign) and "text to sign" (the avatar, port 5173).
rem Close both windows to stop.
cd /d "%~dp0"
if not exist learn-to-sign\.venv\Scripts\python.exe (
  echo Run setup_rumooz.bat first.
  pause
  exit /b 1
)
if exist text-to-sign\frontend\node_modules (
  start "Rumooz - text to sign (5173)" /d "%~dp0text-to-sign\frontend" cmd /k npm run dev -- --port 5173 --strictPort
) else (
  echo Text to sign is not set up, so its card will say "Not running". Run setup_rumooz.bat.
)
start "Rumooz - main app (8765)" /d "%~dp0learn-to-sign" cmd /k .venv\Scripts\python -m uvicorn server.app:app --app-dir backend --host 127.0.0.1 --port 8765
timeout /t 8 /nobreak >nul
start "" http://127.0.0.1:8765
