@echo off
rem Runs the learn-to-sign tests and writes results\SUMMARY.md.
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  set PY=.venv\Scripts\python.exe
) else if exist .venv-model\Scripts\python.exe (
  set PY=.venv-model\Scripts\python.exe
) else (
  set PY=py -3
)
if not exist results mkdir results
echo === Python tests ===
%PY% -m pytest backend\tests -q --junitxml=results\pytest_junit.xml
echo === Web tests ===
pushd frontend
node --test --experimental-strip-types --test-reporter=junit --test-reporter-destination=../results/web_junit.xml src/lib/*.test.ts
popd
%PY% backend\tests\make_report.py
