"""rumooz-psl-sent-l: stage L of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 29.4, five ideas from the papers on PakSign) on
ONE Kaggle GPU session (two GPUs: two runs at a time, one shared queue, the order of l_data.all_runs).

STAGE "grid":          the 57 runs at 3,000 steps, batch 32 (l_run_grid.py --all), then l_score_runs.py beside the runs
                       (on Kaggle the stage-K results and the K0 base-line score files are not attached, so its L1 to L4
                       readings are withheld there; the real scoring is done on the laptop from the downloaded folders).
                       Stage-L runs keep no model.pt (settings.json, loss_curve.csv, decoded.jsonl with all one-sign
                       scores, inputs.json, done.json).
STAGE "cpu_rehearsal": no GPU. REHEARSAL_STEPS steps, batch REHEARSAL_BATCH, of ONE run of every kind (L1 K0, L1 K1, L2,
                       L3 K0, L3 K1, L4 G1, L4 seed, L5a, L5b), then the scorer as far as it can go (it names the missing
                       runs and withholds the readings). Never scored.
A run is never retried once its done.json exists; a run that stops with exit code 3 before is retried (RETRIES).
Every missing input stops the session before anything starts.

Inputs under /kaggle/input:
  K_DATASET (alifsayali/rumooz-psl-sent-k-data, unchanged): psl_sent_k_code*.bin (the frozen stage-K code archive, with
            configs/psl_sent/k_splits.json), psl_sent_k_points_v1.npz, the stage-D model of D1_ALL_seed0_8N (found by its
            SHA-256)
  L_DATASET (alifsayali/rumooz-psl-sent-l-code): psl_sent_l_code*.bin (only the stage-L files l_*.py; laid over the
            stage-K code, refusing if the stage-K archive holds other versions of them)
Outputs: /kaggle/working/psl_sent_l_runs (rehearsal: /kaggle/working/psl_sent_l_rehearsal).
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "grid"                              # "grid" or "cpu_rehearsal"
K_DATASET = "rumooz-psl-sent-k-data"
L_DATASET = "rumooz-psl-sent-l-code"
K_CODE_GLOB = "psl_sent_k_code*.bin"
L_CODE_GLOB = "psl_sent_l_code*.bin"
PACK_NAME = "psl_sent_k_points_v1.npz"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"   # D1_ALL_seed0_8N/model.pt
SPLITS = "configs/psl_sent/k_splits.json"
STEPS, BATCH, MAX_LEN, WORKERS, RETRIES = 3000, 32, 600, 2, 2
REHEARSAL = STAGE == "cpu_rehearsal"
REHEARSAL_STEPS, REHEARSAL_BATCH = 3, 8
REHEARSAL_RUNS = ["L1:K0:S:P1", "L1:K1:S:P1", "L2:K0:S:P1", "L3:K0:S:P1", "L3:K1:S:P1", "L4G1:K0:S:P1",
                  "L4S100:K0:S:P1", "L5a:K1:R:0", "L5b:K1:R:0"]
N_RUNS = 57

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def stop(msg):
    say("STOP: " + msg)
    sys.exit(3)


def find_all(pattern, prefer):
    hits = sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True))
    return [h for h in hits if f"/{prefer}/" in h] + [h for h in hits if f"/{prefer}/" not in h]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


import torch  # noqa: E402

say(f"stage {STAGE}; python {sys.version.split()[0]}, torch {torch.__version__}, cuda {torch.cuda.is_available()}, "
    f"gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if STAGE not in ("grid", "cpu_rehearsal"):
    stop(f"unknown STAGE {STAGE!r}")
if not REHEARSAL and not torch.cuda.is_available():
    stop("NO GPU in this session (STAGE grid needs one; turn the GPU accelerator on, or set STAGE = 'cpu_rehearsal')")
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"NOTE: {torch.cuda.device_count()} GPU in this session; the runs go one after another on it")

# ---- inputs
kz = find_all(K_CODE_GLOB, K_DATASET)
lz = find_all(L_CODE_GLOB, L_DATASET)
points = (find_all(PACK_NAME, K_DATASET) or [None])[0]
d_model = None
for p in find_all("*.pt", K_DATASET):
    if sha256(p) == D_MODEL_SHA256:
        d_model = p
        break
say(f"inputs: stage-K code {kz[:1]}; stage-L code {lz[:1]}; points {points}; stage-D model {d_model}")
if not kz or not lz or not points or not d_model:
    stop(f"an input is missing (see the line above; the stage-D model is found by SHA-256 {D_MODEL_SHA256[:12]}...)")

code = os.path.join(W, "code")
zipfile.ZipFile(kz[0]).extractall(code)
with zipfile.ZipFile(lz[0]) as zf:                      # only the stage-L files over the stage-K code
    mine = [n for n in zf.namelist() if os.path.basename(n).startswith("l_") and n.endswith(".py")]
    clash = [n for n in mine if os.path.exists(os.path.join(code, n))
             and open(os.path.join(code, n), "rb").read() != zf.read(n)]
    if clash:
        stop(f"the stage-K code archive holds OTHER versions of stage-L files (refusing to choose): {clash}")
    for n in mine:
        zf.extract(n, code)
need = [SPLITS, "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
        "rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/model.py", "rumooz_ml/psl_sent/d_compose.py",
        "rumooz_ml/psl_sent/l_data.py", "scripts/psl_sent/l_train_run.py", "scripts/psl_sent/l_run_grid.py",
        "scripts/psl_sent/l_score_runs.py"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archives: {missing}")
say(f"code {kz[0]} + {len(mine)} stage-L files of {lz[0]} -> {code}: {sorted(mine)}")

sys.path.insert(0, code)
from rumooz_ml.psl_sent.l_data import all_runs  # noqa: E402

if len(all_runs(STEPS)) != N_RUNS:
    stop(f"l_data.all_runs gives {len(all_runs(STEPS))} runs, expected {N_RUNS}")

py = sys.executable
out = os.path.join(W, "psl_sent_l_rehearsal" if REHEARSAL else "psl_sent_l_runs")
os.makedirs(out, exist_ok=True)
steps = REHEARSAL_STEPS if REHEARSAL else STEPS
cmd = [py, "-I", os.path.join(code, "scripts", "psl_sent", "l_run_grid.py"),
       "--batch", str(REHEARSAL_BATCH if REHEARSAL else BATCH), "--max-len", str(MAX_LEN), "--points", points,
       "--splits", os.path.join(code, SPLITS), "--init-model", d_model, "--workers-per-run", str(WORKERS),
       "--retries", str(RETRIES), "--out", out]
if REHEARSAL:
    cmd += ["--gpus", "0", "--log-every", "1"] + [f"{r}:{steps}" for r in REHEARSAL_RUNS]
else:
    cmd += ["--all", "--steps", str(steps)]
say("GRID: " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")

# ---- scores beside the runs (repeated on the laptop with the stage-K results and the base-line score files)
rc2 = subprocess.call([py, "-I", os.path.join(code, "scripts", "psl_sent", "l_score_runs.py"), "--runs", out,
                       "--steps", str(steps)], cwd=code)
say(f"all done: grid rc={rc}, scoring rc={rc2}, {(time.time() - T0) / 3600:.2f} h")
for m in glob.glob(os.path.join(out, "*", "model.pt")):    # none expected (stage-L runs do not save one)
    os.remove(m)
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
