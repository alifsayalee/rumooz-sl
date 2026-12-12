@echo off
rem Runs every text-to-sign test and writes tests\results\SUMMARY.md.
rem   run_tests.bat            unit + integration + quality measurements (a few minutes)
rem   run_tests.bat --system   also the browser system tests (needs: cd tests\system ^&^& npm install ^&^& npx playwright install chromium)
cd /d %~dp0
if not exist tests\results mkdir tests\results
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -m pip install -q -r backend\requirements-dev.txt

echo === Frontend unit + integration tests (node --test) ===
pushd frontend
node --no-warnings --import ./tests/register.mjs --test --test-reporter=spec --test-reporter-destination=stdout --test-reporter=junit --test-reporter-destination=../tests/results/frontend_junit.xml "tests/unit/*.test.ts" "tests/integration/*.test.ts"
popd

echo === Backend unit + integration tests (pytest) ===
python -m pytest backend\tests -q -p no:cacheprovider --junitxml=tests\results\backend_junit.xml

echo === Quality measurements on the whole sign library ===
python backend\tests\library_metrics.py
python backend\tests\library_metrics.py --clips data\clips_v4_miko --rest shared\rest_pose_miko.json --hand-scale 1.36

if "%1"=="--system" (
  echo === System tests in the browser ===
  pushd tests\system
  node system_test.mjs
  popd
)
python tests\make_report.py
