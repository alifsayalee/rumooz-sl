@echo off
rem One-time set-up of the whole Rumooz app on Windows (all three modules). Double-click it.
rem Needs: Python 3.12 or 3.13 ("py" launcher), Node.js 20+, this repository, and the team data zips
rem (text-to-sign\README.md, "Data"). Downloads about 1 GB the first time.
cd /d "%~dp0"
set RUMOOZ_ALL=1

echo === 1/3  Sign to text + Learn to sign (word model, checks, web page) ===
rem (each module script moves into its own folder, so come back to this one after it)
call "%~dp0learn-to-sign\setup.bat" || goto :error
cd /d "%~dp0"
call "%~dp0learn-to-sign\setup_model.bat" || goto :error
cd /d "%~dp0"

echo === 2/3  Text to sign (Waleed's avatar page) ===
pushd text-to-sign\frontend
call npm install --no-audit --no-fund || (popd & goto :error)
popd

echo === 3/3  Checks ===
if not exist text-to-sign\data\clips_v4\clips_index.json echo   ! Avatar clips missing: unzip clips_v4.zip (and the others) into text-to-sign\data\ as text-to-sign\README.md says.
if not exist text-to-sign\frontend\.env.local echo   ! No text-to-sign\frontend\.env.local: speech and photo input need a Groq key there (ask Waleed). Typing still works.
echo.
echo Done. Start everything with start_rumooz.bat.
pause
exit /b 0

:error
echo.
echo Set-up stopped at the step above.
pause
exit /b 1
