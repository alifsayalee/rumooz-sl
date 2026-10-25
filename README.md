# Rumooz ML: Pakistan Sign Language recognition toolkit

Final-year project (BSCS, NUST SEECS). Recognise PSL words by fine-tuning a pretrained
Indian Sign Language pose model (OpenHands, AI4Bharat) on PSL dictionary videos from
https://psl.org.pk (used with written permission from FESF).

Started from the claude.ai handover (25 Oct 2026, `docs/ml/handover/`); this repo
(`D:\rumooz`) holds the former `ml/` folder at its root.

```
rumooz_ml/
  landmarks.py        (T, 543, 3) layout, save/load .npz, shoulder normalisation, OPENHANDS_27
  augment.py          rotate/scale/shear/translate/jitter/mirror/limb-length/time-warp/crop/drop-hands
  splitter.py         split a dictionary video into its 2 repetitions (rest pose; fallbacks)
  stitch.py           fake sentences (Rastgoo 2026) + Zuo 2024 window crops & background
  postprocess.py      Zuo Algorithm 2 voting decoder, Rastgoo threshold decoder, open-set "unknown"
  metrics.py          WER with S/D/I breakdown, top-k accuracy
  splits.py           signer-independent splits (enforced), Hamza & Wali repetition split
  manifest.py         clips.csv schema
  crawl.py            psl.org.pk word pages -> video URL (Playwright), download, index CSV   [M1]
  openhands_compat.py build/load OpenHands ST-GCN / SL-GCN without installing OpenHands   [M1]
scripts/
  setup_env.ps1        exact environment setup (both venvs, torch CPU, Playwright, OpenHands)
  crawl_dictionary.py  crawl word pages -> data/raw/psl_dictionary + data/manifests/psl_dictionary_index.csv
  extract_landmarks.py MediaPipe Holistic (legacy, model_complexity=2) -> .npz   (.venv-extract)
  qc_landmarks.py      contact sheets, motion plots, OpenHands-27 check -> data/qc/
  openhands_smoke.py   load INCLUDE checkpoints, forward pass on dummy / real data
configs/               hw2023_vocab.txt, hw2025_vocab.txt (the two 80-word baseline sets)
tests/                 python -m pytest tests -q
docs/ml/               plan (HANDOFF_BRIEF.md), context, specs/data_format.md, research, papers, M1_report.md
data/                  raw/ and landmarks/ are gitignored; manifests/ and qc/ are committed
models/                checkpoints (gitignored)
third_party/OpenHands  git clone of AI4Bharat/OpenHands (gitignored, not modified)
```

## Setup (Windows, everything on D:)
See `scripts/setup_env.ps1`. In short:
```
$env:PIP_CACHE_DIR = "D:\rumooz\.cache\pip"; $env:PLAYWRIGHT_BROWSERS_PATH = "D:\rumooz\.playwright"
py -3.11 -m venv .venv-extract; .venv-extract\Scripts\pip install -r requirements-extract.txt
py -3.12 -m venv .venv;         .venv\Scripts\pip install -r requirements-core.txt pytest
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements-train.txt; .venv\Scripts\python -m playwright install chromium
.venv\Scripts\python -m pytest tests -q
```

## Data path (M1 smoke test)
```
.venv\Scripts\python scripts\crawl_dictionary.py --urls https://psl.org.pk/dictionary/24-classroom/1306-pen ...
.venv-extract\Scripts\python scripts\extract_landmarks.py --videos data\raw\psl_dictionary --out data\landmarks\psl_dictionary
.venv\Scripts\python scripts\qc_landmarks.py --npz data\landmarks\psl_dictionary --out data\qc\m1
.venv\Scripts\python scripts\openhands_smoke.py --npz data\landmarks\psl_dictionary\24-classroom\1306-pen.npz
```
