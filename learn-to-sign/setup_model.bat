@echo off
rem Only needed once Ali's model file is here: learn-to-sign\models\model.pt.
rem Makes a second small environment with CPU torch (about 200 MB), which runs the word model.
cd /d "%~dp0"
if not exist models\model.pt (
  echo Put the model file at learn-to-sign\models\model.pt first.
  pause
  exit /b 1
)
if not exist .venv-model\Scripts\python.exe (py -3.12 -m venv .venv-model 2>nul || py -3.13 -m venv .venv-model || goto :error)
.venv-model\Scripts\python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || goto :error
.venv-model\Scripts\python -m pip install -q numpy || goto :error
.venv\Scripts\python -m pytest backend\tests\test_real_predictor.py -q || goto :error
echo Done. Restart run.bat: the status line should no longer say the word model is missing.
if not "%RUMOOZ_ALL%"=="1" pause
exit /b 0
:error
echo Stopped at the step above.
pause
exit /b 1
