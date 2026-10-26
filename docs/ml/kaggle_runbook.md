# Kaggle runbook: upload the data and run the M3 pipeline

Why it looks like this: the Kaggle upload tool in the browser accepts **at most 10 MB per file**. So the 145 MB of OpenHands
checkpoints are not uploaded at all (the notebook downloads them), the 85 MB of landmarks are uploaded as 10 zips of under 9 MB,
and the code is one 0.2 MB zip.

## 1. Build the upload files (on the PC)

```
cd D:\rumooz
.venv\Scripts\python scripts\package_for_kaggle.py --user alifsayali
```

This rewrites, under `D:\rumooz\kaggle_upload\zips\` (git-ignored):

| File | Size | Goes into dataset |
|---|---|---|
| `rumooz-code.zip` | 0.2 MB | `rumooz-code` |
| `landmarks_parts\rumooz-psl-landmarks.part01.zip` ... `part10.zip` | 6.9 to 8.7 MB each | `rumooz-psl-landmarks` |

Every landmark part has the same root (`psl_dictionary/`, `hfad/`, `manifests/`, `extract_log.csv`) with the files split across parts.
Part 01 also contains `parts_manifest.json`: every file with its part number, size and sha256. The script refuses to write a part of 1.9 MB or more (the browser upload bridge only handles ~2 MB reliably). Packaged npz files have the face rows (75-542) set to NaN (training reads only the first 75 points); use `--keep-face` to keep them. `data/landmarks/` is never modified.
Re-run it after every code change, then upload a new version of `rumooz-code`.

## 2. Create the two private datasets (kaggle.com -> Datasets -> New Dataset)

1. **`rumooz-code`**: drag in `rumooz-code.zip`. Title exactly `rumooz-code` (slug `rumooz-code`). Visibility **Private**. Create.
2. **`rumooz-psl-landmarks`**: select **all** the files `rumooz-psl-landmarks.part01.zip` to `part10.zip` (the number of parts is printed by
   the build script; check the file list shows all of them before you click Create). Title exactly `rumooz-psl-landmarks`. Visibility **Private**. Create.

There is no third dataset: do **not** create `openhands-checkpoints`. (If one is attached anyway, it is used only when a download fails.)

Kaggle may unpack each uploaded zip into a folder named after it, unpack all of them into one folder, or leave them as zip files.
The notebook handles all of these: it searches the whole `/kaggle/input`, unpacks any part that is still a zip, merges everything into
`/kaggle/tmp/landmarks`, and checks the result against `parts_manifest.json` (file count and sha256). If a part is missing or damaged the run stops
before any training, e.g. `landmarks check against parts_manifest.json FAILED: 21 of 204 files are missing: part(s) 05 not found`.
Fix: add the named part to the dataset (new version) and run again.

## 3. Create the notebook

1. Notebooks -> New Notebook -> File -> Import Notebook -> `D:\rumooz\notebooks\kaggle_train.ipynb`.
2. Add Input -> Your Datasets -> add `rumooz-code` and `rumooz-psl-landmarks`.
3. Settings (right panel):
   - Accelerator: **GPU T4 x1** or **GPU P100** (the training code uses one GPU).
   - Internet: **ON** (checkpoint download from GitHub; OpenHands' `st_gcn.py` imports `omegaconf`, installed from pip only if missing).
   - Persistence: **No persistence** (nothing under `/kaggle/tmp` or `/kaggle/working` is carried between sessions; results are kept as the notebook's saved output).
4. Run the cells once interactively to check the setup: cell 3 with `--dry-small` added to the `!python` line runs 1 epoch, 1 seed, 2 conditions, 10 words
   (about 30 s on this PC's CPU after the setup; not yet timed on Kaggle).

What cell 3 does (all in `scripts/kaggle_train.py` / `rumooz_ml/kaggle_setup.py`):

- downloads `include_stgcn`, `include_slgcn`, `include_dpc`, `raw_dpc`, `include_metadata` from
  `https://github.com/AI4Bharat/OpenHands/releases/download/checkpoints_v1/<name>.zip`, verifies each sha256 against `configs/openhands_checkpoints.json`
  (the same file `scripts/setup_env.ps1` uses), and unzips them to `/kaggle/tmp/models/openhands/<name>/`, the same layout as the local `models\openhands\`;
- merges and verifies the landmarks into `/kaggle/tmp/landmarks` and sets `paths.landmarks_root` there;
- copies the code to `/kaggle/tmp/rumooz_code` and runs the pipeline. Models, merged landmarks and the code copy are outside `/kaggle/working`, so the notebook output holds only results.

## 4. STAGE and BUDGETS (cell 3)

```python
STAGE = "pilot"            # "pilot" | "grid" | "all"
BUDGETS = [30, 100, 200]   # pilot epoch budgets, ignored when STAGE = "grid"
```

- `STAGE = "pilot"` (session 1): 1-shot pilot on the held-out dictionary take (never HFAD) at each budget in `BUDGETS`, then picks per condition the smallest budget
  within 1.0 percentage point of its best mean and writes `m3_selection.json`.
- `STAGE = "grid"` (session 2): reads that selection and runs the HFAD grid at each condition's chosen budget, then merges the tables. `BUDGETS` is ignored (the budgets come from the selection file).
- `STAGE = "all"`: both in one session; only if the whole thing fits in 12 h.
- Fewer or other budgets: `BUDGETS = [30, 100]`. Any extra option of `kaggle_pipeline.py` can be appended to the `!python` line in cell 3
  (`--conditions include_stgcn --seeds 0 1`, `--dry-small`, ...).

Run with **Save Version -> Save & Run All (Commit)**, so the run is unattended (12 h limit) and the output is kept.

## 5. From the pilot output to the grid stage

After the pilot version finishes, its output holds `results/m3_selection.json`, `results/m3_pilot/`, `results/m3_pilot_summary.md` and `m3_results_pilot.zip`.
Pick one of these (the grid stage searches `/kaggle/input/**/m3_selection.json`, so any of them works):

1. **New dataset from the output (recommended)**: open the saved pilot version -> Output tab -> **New Dataset**, title `rumooz-pilot-results`, Private. Then in the grid notebook
   (a copy of the same notebook, or the same one with `STAGE = "grid"`) Add Input -> `rumooz-pilot-results`.
2. **Attach the notebook output directly**: Add Input -> Notebook Output Files -> choose the pilot notebook. It appears under `/kaggle/input/<notebook-slug>/results/m3_selection.json`.
3. **Only the selection**: upload the tiny `m3_selection.json` as its own dataset (the grid stage then lacks the pilot per-run files, which only affects the pilot columns' run count in `m3_summary.md`).
4. **Explicit path**: add `--selection /kaggle/input/<dataset>/results/m3_selection.json` to the `!python` line.

If two attached datasets both contain an `m3_selection.json`, the first by path is used and a WARNING lists all of them: attach only the one you want or pass `--selection`.

Then set `STAGE = "grid"` and Save & Run All. Outputs: `results/m3_final_aggregate.csv` / `.md`, `results/m3_summary.md`, `results/m3_grid/`, `m3_results_grid.zip`.

Resuming a stage that died: copy the earlier output into `/kaggle/working/results/` (for example `!cp -r /kaggle/input/<output dataset>/results /kaggle/working/`) and run again; finished runs are skipped.

## 6. Test the whole thing locally first (no Kaggle needed)

`scripts/kaggle_simulate.py` builds a fake `/kaggle/input` in a temp folder from the real zips, in either layout (`unpacked` = a folder per zip, `zipped` = zips kept, plus `mixed` and `flat`),
sets `RUMOOZ_KAGGLE_INPUT`, `RUMOOZ_KAGGLE_TMP`, `RUMOOZ_KAGGLE_WORKING` to point into it, and runs `kaggle_train.py` from the unpacked code dataset:

```
.venv\Scripts\python scripts\kaggle_simulate.py --layout both --grid
```

The checkpoints come from the local `models\openhands\*.zip` through `file://` URLs by default (sha256 check and unzip still run); add
`--checkpoint-url https://github.com/AI4Bharat/OpenHands/releases/download/checkpoints_v1` for a real 145 MB download.
The unit tests (`tests\test_kaggle_setup.py`) cover the same code paths on synthetic data: both layouts, a missing part, a damaged file, a stray file, checksum mismatch of a checkpoint,
the attached-dataset fallback.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `RUMOOZ_KAGGLE_INPUT` | `/kaggle/input` | input root searched for the code, landmark parts and `m3_selection.json` (also `--input-root`) |
| `RUMOOZ_KAGGLE_WORKING` | `/kaggle/working` | results go to `<it>/results` (also `--out`) |
| `RUMOOZ_KAGGLE_TMP` | `/kaggle/tmp` on Kaggle, else a temp folder | models, merged landmarks, code copy (also `--scratch`) |
| `RUMOOZ_CHECKPOINT_URL` | the AI4Bharat release URL | base URL of the checkpoint zips; `file://` works (also `--checkpoint-url`) |

## M5 (accuracy without new data): kernels from the CLI

All M5 changes are opt-in (`configs/experiments/m5_*.yaml`); m3 / m4 configs run exactly as before (tests/test_m5.py
compares against the code of commit a54b093). Kernel folders: `.venv\Scripts\python scripts\m5_kaggle_kernels.py`.

```
.venv\Scripts\kaggle.exe kernels push -p D:\rumooz\kaggle_upload\kernel_m5_pilot          # pilot -> m5_selection.json
.venv\Scripts\python scripts\kaggle_wait.py alifsayali/rumooz-m5-pilot
.venv\Scripts\kaggle.exe kernels push -p D:\rumooz\kaggle_upload\kernel_m5_grid           # include_dpc_* + stgcn_scratch_*
.venv\Scripts\kaggle.exe kernels push -p D:\rumooz\kaggle_upload\kernel_m5_grid_slgcn     # include_slgcn_* (after the first)
```

- `--workers auto` runs 4 train_grid worker processes on Kaggle's T4 x2 (2 per GPU; runs are claimed through
  `<run>.claim` files, longest first); every run is seeded on its own (checked on CPU: bit-identical to a 1-worker run with the same torch thread count;
  a different CPU thread count changes float summation order slightly).
- The second dictionary videos of 6 words are in the landmark dataset under `psl_dictionary/_variants/`
  (inside an existing top-level folder, so the M3 / M4 merge and manifest check are unchanged).
- After the grid: `scripts/m5_ensemble.py`, `scripts/m5_lesson_eval.py`, `scripts/m5_stats.py` -> `results/analysis_m5/`.
