# Rumooz ML environment setup (Windows PowerShell). Records the exact M1 steps.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File D:\rumooz\scripts\setup_env.ps1
# Everything stays on D: (C: is nearly full): venvs, pip cache, temp files, Playwright browsers.
#
# Two environments:
#   .venv-extract  Python 3.11  mediapipe 0.10.21 (last wheels with the legacy mp.solutions.holistic API,
#                               which is what OpenHands used: Holistic(model_complexity=2)). Landmark extraction only.
#   .venv          Python 3.12  core toolkit + pytest, CPU PyTorch, Playwright (crawler), matplotlib (QC plots).
# Versions installed on 25 Oct 2026 (M1): docs/ml/env_versions.md. Exact pins of the current venvs:
# requirements-lock-core.txt (.venv) and requirements-lock-extract.txt (.venv-extract), rewritten at the end
# of every run (`pip freeze`). To reproduce exactly: pip install -r requirements-lock-extract.txt, and
# pip install -r requirements-lock-core.txt --extra-index-url https://download.pytorch.org/whl/cpu (torch is +cpu).
#
# Every native command is followed by a $LASTEXITCODE check ($ErrorActionPreference does not cover exes).

$ErrorActionPreference = "Stop"
$Root = "D:\rumooz"
Set-Location $Root

$OpenHandsCommit = "b9ccf9eaf2a71301fc4601a64a6af06fdef04c9b"   # b9ccf9e, the commit M1 was checked against
# sha256 of the checkpoints_v1 release zips (computed from models\openhands\*.zip on 25 Oct 2026)
$CheckpointSha256 = @{
    "include_stgcn"    = "bf79d52c168c5db98ad6c403846abd8712241eae7f5f1d40233eb3eae8c9346e"
    "include_slgcn"    = "0aa8eb27091dff71e5ae721a648a7410abb827c495731d3da43c55f195757a52"
    "include_dpc"      = "f93ba2e31369bcdf8580abdbcfec354ded5a8fab17eab6154ca787dd1ac99e24"
    "raw_dpc"          = "9cee49383343e85c387f84dff5aee07132796acbbeaf6c0e3fbbd739403d53d4"
    "include_metadata" = "f4d229aaf56cc85266feb9d8526407513382113294dbe75fc3772f881d0fc6e3"
}

function Assert-Exit([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

$env:PIP_CACHE_DIR = "$Root\.cache\pip"
$env:TMP = "$Root\.cache\tmp"
$env:TEMP = "$Root\.cache\tmp"
$env:PLAYWRIGHT_BROWSERS_PATH = "$Root\.playwright"
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR, $env:TMP | Out-Null
New-Item -ItemType Directory -Force data\raw, data\landmarks, data\manifests, data\qc, models | Out-Null

# ---- 1. extraction env (Python 3.11) ----
$PyX = ".\.venv-extract\Scripts\python.exe"
if (-not (Test-Path .venv-extract)) { py -3.11 -m venv .venv-extract; Assert-Exit "create .venv-extract" }
& $PyX -m pip install --upgrade pip;                     Assert-Exit "pip upgrade (.venv-extract)"
& $PyX -m pip install -r requirements-extract.txt;       Assert-Exit "pip install requirements-extract.txt"
# check the legacy Holistic API exists
& $PyX -c "import mediapipe as mp; print(mp.__version__, mp.solutions.holistic.Holistic)"; Assert-Exit "mediapipe check"

# ---- 2. core env (Python 3.12) ----
$Py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv; Assert-Exit "create .venv" }
& $Py -m pip install --upgrade pip;                      Assert-Exit "pip upgrade (.venv)"
& $Py -m pip install -r requirements-core.txt pytest;   Assert-Exit "pip install requirements-core.txt"
& $Py -m pip install torch --index-url https://download.pytorch.org/whl/cpu; Assert-Exit "pip install torch (CPU)"
& $Py -m pip install -r requirements-train.txt;          Assert-Exit "pip install requirements-train.txt"
& $Py -m playwright install chromium;                    Assert-Exit "playwright install chromium"   # -> $env:PLAYWRIGHT_BROWSERS_PATH

# ---- 3. OpenHands code (pinned) + checkpoints (not in git) ----
if (-not (Test-Path third_party\OpenHands)) {
    git clone https://github.com/AI4Bharat/OpenHands third_party\OpenHands; Assert-Exit "git clone OpenHands"
}
$head = (git -C third_party\OpenHands rev-parse HEAD); Assert-Exit "git rev-parse (OpenHands)"
if ($head -ne $OpenHandsCommit) {
    git -C third_party\OpenHands fetch origin;                       Assert-Exit "git fetch (OpenHands)"
    git -C third_party\OpenHands checkout --detach $OpenHandsCommit; Assert-Exit "git checkout $OpenHandsCommit"
}
Write-Host "OpenHands at $(git -C third_party\OpenHands rev-parse --short HEAD)"

New-Item -ItemType Directory -Force models\openhands | Out-Null
$base = "https://github.com/AI4Bharat/OpenHands/releases/download/checkpoints_v1"
foreach ($n in $CheckpointSha256.Keys) {
    $zip = "models\openhands\$n.zip"
    if (-not (Test-Path $zip)) { Invoke-WebRequest "$base/$n.zip" -OutFile $zip }
    $got = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
    if ($got -ne $CheckpointSha256[$n]) {
        throw "sha256 mismatch for $zip`n  expected $($CheckpointSha256[$n])`n  got      $got`nDelete the file and re-run (or investigate a changed release)."
    }
    Expand-Archive -Force $zip "models\openhands\$n"
}

# ---- 4. tests (after the clone, so the OpenHands shim tests run instead of skipping) ----
& $Py -m pytest tests -q; Assert-Exit "pytest"

# ---- 5. lock files: exact versions of both venvs ----
& $Py -m pip freeze --exclude-editable | Set-Content -Encoding ascii requirements-lock-core.txt;    Assert-Exit "pip freeze (.venv)"
& $PyX -m pip freeze --exclude-editable | Set-Content -Encoding ascii requirements-lock-extract.txt; Assert-Exit "pip freeze (.venv-extract)"
Write-Host "setup done: requirements-lock-core.txt, requirements-lock-extract.txt written"

# Playwright browsers need PLAYWRIGHT_BROWSERS_PATH set at run time too; the crawler sets it itself
# if it is unset (rumooz_ml/crawl.py).
