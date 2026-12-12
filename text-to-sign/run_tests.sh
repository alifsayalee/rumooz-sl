#!/usr/bin/env bash
# Mac/Linux version of run_tests.bat.   ./run_tests.sh [--system]
set -u
cd "$(dirname "$0")"
mkdir -p tests/results
[ -f .venv/bin/activate ] && source .venv/bin/activate
PY=${PYTHON:-python3}
$PY -m pip install -q -r backend/requirements-dev.txt
echo "=== Frontend unit + integration tests (node --test) ==="
(cd frontend && node --no-warnings --import ./tests/register.mjs --test \
  --test-reporter=spec --test-reporter-destination=stdout --test-reporter=junit \
  --test-reporter-destination=../tests/results/frontend_junit.xml "tests/unit/*.test.ts" "tests/integration/*.test.ts")
echo "=== Backend unit + integration tests (pytest) ==="
$PY -m pytest backend/tests -q -p no:cacheprovider --junitxml=tests/results/backend_junit.xml
echo "=== Quality measurements on the whole sign library ==="
$PY backend/tests/library_metrics.py
$PY backend/tests/library_metrics.py --clips data/clips_v4_miko --rest shared/rest_pose_miko.json --hand-scale 1.36
if [ "${1:-}" = "--system" ]; then echo "=== System tests in the browser ==="; (cd tests/system && node system_test.mjs); fi
$PY tests/make_report.py
