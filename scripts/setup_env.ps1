# Rumooz ML environment setup (Windows PowerShell). Records the exact M1 steps.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File D:\rumooz\scripts\setup_env.ps1
# Everything stays on D: (C: is nearly full): venvs, pip cache, temp files, Playwright browsers.
#
# Two environments:
#   .venv-extract  Python 3.11  mediapipe 0.10.21 (last wheels with the legacy mp.solutions.holistic API,
#                               which is what OpenHands used: Holistic(model_complexity=2)). Landmark extraction only.
#   .venv          Python 3.12  core toolkit + pytest, CPU PyTorch, Playwright (crawler), matplotlib (QC plots).
# Versions installed on 25 Oct 2026 (M1): see docs/ml/env_versions.md (pip freeze of both venvs).

$ErrorActionPreference = "Stop"
$Root = "D:\rumooz"
Set-Location $Root

$env:PIP_CACHE_DIR = "$Root\.cache\pip"
$env:TMP = "$Root\.cache\tmp"
$env:TEMP = "$Root\.cache\tmp"
$env:PLAYWRIGHT_BROWSERS_PATH = "$Root\.playwright"
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR, $env:TMP | Out-Null
New-Item -ItemType Directory -Force data\raw, data\landmarks, data\manifests, data\qc, models | Out-Null

# ---- 1. extraction env (Python 3.11) ----
if (-not (Test-Path .venv-extract)) { py -3.11 -m venv .venv-extract }
.\.venv-extract\Scripts\python.exe -m pip install --upgrade pip
.\.venv-extract\Scripts\python.exe -m pip install -r requirements-extract.txt
# check the legacy Holistic API exists
.\.venv-extract\Scripts\python.exe -c "import mediapipe as mp; print(mp.__version__, mp.solutions.holistic.Holistic)"

# ---- 2. core env (Python 3.12) ----
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt pytest
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m playwright install chromium   # goes to $env:PLAYWRIGHT_BROWSERS_PATH

# ---- 3. tests ----
.\.venv\Scripts\python.exe -m pytest tests -q

# ---- 4. OpenHands code + checkpoints (not in git) ----
if (-not (Test-Path third_party\OpenHands)) {
    git clone https://github.com/AI4Bharat/OpenHands third_party\OpenHands
}
New-Item -ItemType Directory -Force models\openhands | Out-Null
$base = "https://github.com/AI4Bharat/OpenHands/releases/download/checkpoints_v1"
foreach ($n in "include_stgcn", "include_slgcn", "include_dpc", "raw_dpc", "include_metadata") {
    $zip = "models\openhands\$n.zip"
    if (-not (Test-Path $zip)) { Invoke-WebRequest "$base/$n.zip" -OutFile $zip }
    Expand-Archive -Force $zip "models\openhands\$n"
}
# Playwright browsers need PLAYWRIGHT_BROWSERS_PATH set at run time too; the crawler sets it itself
# if it is unset (rumooz_ml/crawl.py).
