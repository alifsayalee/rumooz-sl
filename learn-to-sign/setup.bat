@echo off
rem One-time set-up of the learn-to-sign module on Windows. Double-click, or run from any folder.
rem Needs: Python 3.12 or 3.13 (the "py" launcher), Node.js, git checkout of rumooz-sl. Downloads about 350 MB.
cd /d "%~dp0"

echo [1/5] Python environment (.venv)
if not exist .venv\Scripts\python.exe (py -3.12 -m venv .venv 2>nul || py -3.13 -m venv .venv || goto :error)
.venv\Scripts\python -m pip install -q -r backend\requirements.txt || goto :error

echo [2/5] MediaPipe model (the file the training points were made with)
set TASK=..\sign-to-text\models\mediapipe\holistic_landmarker.task
if not exist "%TASK%" (
  mkdir ..\sign-to-text\models\mediapipe 2>nul
  curl -L -o "%TASK%" https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task || goto :error
)
certutil -hashfile "%TASK%" SHA256 | findstr /i "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8" >nul || (
  echo The MediaPipe model is not the one the training used. Delete %TASK% and ask Ali for his copy.
  goto :error
)

echo [3/5] HFAD reference videos (330 MB, CC BY 4.0)
pushd ..\text-to-sign
..\learn-to-sign\.venv\Scripts\python backend\hfad\prepare_hfad.py || (popd & goto :error)
popd

echo [4/5] Web page
pushd frontend
call npm install --no-audit --no-fund || (popd & goto :error)
call npm run build || (popd & goto :error)
popd

echo [5/5] Tests
.venv\Scripts\python -m pytest backend\tests -q || goto :error

echo.
echo Done. Start the app with run.bat.
if not "%RUMOOZ_ALL%"=="1" pause
exit /b 0

:error
echo.
echo Set-up stopped at the step above.
pause
exit /b 1
