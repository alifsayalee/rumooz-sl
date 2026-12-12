# Tests — text-to-sign

The full test plan, requirement list, coverage matrix and defect log are in the FYP test document.
This folder holds what runs.

## Run everything

```bat
run_tests.bat            :: unit + integration + quality measurements (a few minutes)
run_tests.bat --system   :: also the browser system tests
```
Mac/Linux: `./run_tests.sh [--system]`. Results: `tests/results/SUMMARY.md` (every test ID with PASS/FAIL,
and every measured value against its threshold).

One-time setup for the system tests: `cd tests/system && npm install && npx playwright install chromium`.
Needs Node 22+ (the TypeScript sources are compiled on the fly with Vite's transform) and the `data/` folder (README step 4);
tests that need `data/` are skipped without it.

## Where the tests are

| Level | IDs | Files | Runs with |
|---|---|---|---|
| Unit (frontend) | UT-01..UT-80 | `frontend/tests/unit/*.test.ts` | `cd frontend && npm test` |
| Unit (backend pipeline) | UT-70..UT-76 | `backend/tests/test_pipeline_unit.py` | `python -m pytest backend/tests` |
| Integration (real sign library) | IT-01..IT-05, IT-10..IT-13 | `backend/tests/test_library_integration.py`, `frontend/tests/integration/` | same as above |
| System (real app in a browser) | ST-01..ST-15 | `tests/system/system_test.mjs` | `node tests/system/system_test.mjs` |
| Quality / performance | QT-01..QT-07 | `backend/tests/library_metrics.py` (every clip), coverage from IT-10..IT-12, timing from ST-06 | `run_tests.bat` |

Test names start with their ID, so a failing test points straight at its row in the coverage matrix.

## Files

* `frontend/tests/fixtures.ts`: small hand-made sign index, so unit-test answers can be checked by hand.
* `frontend/tests/register.mjs` + `resolve-ts.mjs`: let Node import the app's `.ts` files without a build step.
* `frontend/tests/data/everyday_paragraphs.txt`, `frontend/scripts/gloss_sentences.txt`: everyday test texts.
* `tests/system/fixtures/`: test documents (made by `make_fixtures.py`).
* `tests/make_report.py`: collects all results into `tests/results/SUMMARY.md` and `summary.json`.
* `tests/results/before_fixes/`: system-test results on the code before defects D-10 and D-11 were fixed.
* `backend/tools/fix_active_range.py`: one-off data fix for defect D-09 (clips built before the fix).
