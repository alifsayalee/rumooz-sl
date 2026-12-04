"""rumooz-psl-sent-k: stage K of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 20.2, the PakSign baseline) on a Kaggle
GPU session (two GPUs: two runs at a time, one shared queue).

STAGE "grid":          phase 1 = the 6 pilot runs (K0 and K1 at 1,500, 3,000 and 6,000 steps on protocol V); then
                       per arm the length with the best validation top-1 (a tie: the shorter) is chosen and written
                       to chosen_steps.json; phase 2 = the 20 runs (2 arms x 5 R seeds + 2 arms x 5 S signers) at
                       the chosen lengths. Then k_score_runs.py writes RESULTS.md / results.json beside the runs
                       (scoring is repeated on the laptop from the downloaded folders).
STAGE "cpu_rehearsal": no GPU. The same two phases with tiny lengths (REHEARSAL_PILOT_STEPS) and phase 2 cut to one
                       run of each arm and protocol (R seed 0, S P1), only to prove that the session, the files and the
                       scripts work before a GPU session is spent. Its outputs are never scored; models are dropped.
This file is only the driver: every rule lives in the code of the attached dataset.

Inputs (one Kaggle dataset, DATASET below): the code archive psl_sent_k_code*.bin (a zip under another name:
Kaggle unpacks .zip files; k_pack.py --code-archive makes it; it holds configs/psl_sent/k_splits.json), the pack
psl_sent_k_points_v1.npz, and the stage-D model file of D1_ALL_seed0_8N (any name ending in .pt; found by its
SHA-256). Outputs: /kaggle/working/psl_sent_k_runs (rehearsal: /kaggle/working/psl_sent_k_rehearsal).
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

STAGE = "grid"                         # "grid" or "cpu_rehearsal"
DATASET = "rumooz-psl-sent-k-data"     # the Kaggle dataset's name (slug); inputs are searched there first
CODE_GLOB = "psl_sent_k_code*.bin"
PACK_NAME = "psl_sent_k_points_v1.npz"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"   # D1_ALL_seed0_8N/model.pt
SPLITS = "configs/psl_sent/k_splits.json"
PILOT_STEPS = (1500, 3000, 6000)
R_SEEDS = ("0", "1", "2", "3", "4")
S_SIGNERS = ("P1", "P2", "P3", "P4", "P5")
BATCH, MAX_LEN, WORKERS = 32, 600, 2
REHEARSAL = STAGE == "cpu_rehearsal"
REHEARSAL_PILOT_STEPS = (2, 3, 4)

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def find_all(pattern):
    """Every match under /kaggle/input, the ones inside a folder named DATASET first."""
    hits = sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True))
    return [h for h in hits if f"/{DATASET}/" in h] + [h for h in hits if f"/{DATASET}/" not in h]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stop(msg):
    say("STOP: " + msg)
    sys.exit(3)


import torch  # noqa: E402

say(f"stage {STAGE}; dataset {DATASET}; python {sys.version.split()[0]}, torch {torch.__version__}, "
    f"cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if STAGE not in ("grid", "cpu_rehearsal"):
    stop(f"unknown STAGE {STAGE!r}")
if not REHEARSAL and not torch.cuda.is_available():
    stop("NO GPU in this session (STAGE grid needs one; turn the GPU accelerator on, or set STAGE = 'cpu_rehearsal')")
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"NOTE: {torch.cuda.device_count()} GPU in this session; the runs go one after another on it")

code = os.path.join(W, "code")
zs = find_all(CODE_GLOB)
if not zs:
    stop(f"the code archive {CODE_GLOB} is not under /kaggle/input")
zipfile.ZipFile(zs[0]).extractall(code)
packs = find_all(PACK_NAME)
points = packs[0] if packs else None
d_model = None
for p in find_all("*.pt"):
    if sha256(p) == D_MODEL_SHA256:
        d_model = p
        break
say(f"code {zs[0]} -> {code}; points {points}; stage-D model {d_model}")
need = [SPLITS, "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/k_run_grid.py", "scripts/psl_sent/k_score_runs.py",
        "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py", "rumooz_ml/psl_sent/k_data.py",
        "rumooz_ml/psl_sent/model.py", "rumooz_ml/psl_sent/d_compose.py"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if not points or not d_model or missing:
    stop(f"an input is missing: points {points}; stage-D model with SHA-256 {D_MODEL_SHA256[:12]}... {d_model}; "
         f"files {missing}")

sys.path.insert(0, os.path.join(code, "scripts", "psl_sent"))
import k_score_runs as KS  # noqa: E402

py = sys.executable
out = os.path.join(W, "psl_sent_k_rehearsal" if REHEARSAL else "psl_sent_k_runs")
os.makedirs(out, exist_ok=True)
pilot_steps = REHEARSAL_PILOT_STEPS if REHEARSAL else PILOT_STEPS


def grid(items, phase):
    cmd = [py, "-I", os.path.join(code, "scripts", "psl_sent", "k_run_grid.py"), *items, "--batch", str(BATCH),
           "--max-len", str(MAX_LEN), "--points", points, "--splits", os.path.join(code, SPLITS),
           "--init-model", d_model, "--workers-per-run", str(WORKERS), "--out", out]
    if REHEARSAL:
        cmd += ["--gpus", "0", "--log-every", "1"]
    say(f"PHASE {phase}: " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"phase {phase} finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
    return rc


# ---- phase 1: the pilot runs (longest first, so two GPUs finish together)
pilots = [f"{arm}:V:0:{st}" for st in sorted(pilot_steps, reverse=True) for arm in ("K0", "K1")]
rc = grid(pilots, 1)
table, chosen, problems = KS.pilot_choice(KS.find_runs(Path(out)), pilot_steps)
if rc != 0 or problems or set(chosen) != {"K0", "K1"}:
    stop(f"phase 1 incomplete (rc {rc}): {problems}; nothing chosen, phase 2 not started")
rec = {"rule": "best validation top-1 (protocol V), a tie goes to the shorter (Addendum 20.2)",
       "pilot_steps": list(pilot_steps), "chosen": chosen,
       "validation": {arm: {st: (a["top1"] if a else None) for st, a in t.items()} for arm, t in table.items()},
       "validation_top1_correct": {arm: {st: (a["top1_correct"] if a else None) for st, a in t.items()}
                                   for arm, t in table.items()},
       "written": time.strftime("%Y-%m-%d %H:%M:%S")}
with open(os.path.join(out, "chosen_steps.json"), "w", encoding="utf-8") as f:
    f.write(json.dumps(rec, indent=1))
say(f"chosen lengths {chosen}; validation top-1 {rec['validation']}")

# ---- phase 2: the 20 runs at the chosen lengths (the longer arm first)
r_seeds, s_signers = (R_SEEDS[:1], S_SIGNERS[:1]) if REHEARSAL else (R_SEEDS, S_SIGNERS)
items = []
for arm in sorted(("K0", "K1"), key=lambda x: -chosen[x]):
    items += [f"{arm}:R:{s}:{chosen[arm]}" for s in r_seeds] + [f"{arm}:S:{p}:{chosen[arm]}" for p in s_signers]
rc2 = grid(items, 2)

# ---- scores beside the runs (repeated on the laptop)
rc3 = subprocess.call([py, "-I", os.path.join(code, "scripts", "psl_sent", "k_score_runs.py"), "--runs", out], cwd=code)
say(f"all done: phase 2 rc={rc2}, scoring rc={rc3}, {(time.time() - T0) / 3600:.2f} h")
if REHEARSAL:                          # keep the logs and the small files, drop the models
    for m in glob.glob(os.path.join(out, "*", "model.pt")):
        os.remove(m)
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc2)
