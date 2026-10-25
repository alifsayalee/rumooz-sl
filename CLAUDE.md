# Rumooz ML repo: working rules

Repo root is `D:\rumooz` (GitHub: `alifsayalee/rumooz-sl`, private). The app (FastAPI `backend/`, Flutter `frontend/`) lives in a separate repo (`prot2`).
Keep everything on D: (venvs, pip cache, Playwright browsers, data, models); C: is nearly full. Environment setup: `scripts/setup_env.ps1`.

Context: `docs/ml/PROJECT_CONTEXT.md`. Plan: `docs/ml/HANDOFF_BRIEF.md`. Data format: `docs/ml/specs/data_format.md`.
@docs/ml/PROJECT_CONTEXT.md

## Code
- Package `rumooz_ml/` = tested reference code (landmark layout, augmentation, splitter, stitching, decoders, metrics, splits, manifest). Extend it; keep `.venv\Scripts\python -m pytest tests -q` green.
- Landmark layout is fixed: (T, 543, 3), pose | left hand | right hand | face, missing = NaN (never 0). Normalise with `landmarks.normalize` at load time.
- Augment on the fly in the data loader (`augment.random_augment`); never write augmented copies to disk.
- One npz per source video; clips are frame ranges in the manifest.

## Data rules
- Raw videos and model files never go in git (`data/`, `models/` are gitignored).
- Every clip has a manifest row with source, signer_id, provenance, mediapipe version.
- Crawlers: ~1 request/second, cache pages, resumable, custom User-Agent.
- Ask before: downloading more than ~1 GB, downloading third-party creator videos (YouTube/TikTok), deleting anything, or touching backend/frontend.

## Evaluation rules
- Headline numbers are signer-independent only (`splits.held_out_test` or `leave_one_signer_out`).
- `is_test_only == "1"` clips never enter training, validation or threshold tuning.
- Synthetic data (stitched, avatar) is training-only.
- Repetition splits (`splits.repetition_split`) are only for reproducing Hamza & Wali, always labelled "same signer, same video".
- Log every experiment: date, git commit, data version (manifest hash), config, metrics.

## Writing
- Plain English in reports and READMEs. Say "to our knowledge", never "first" or "state of the art".
