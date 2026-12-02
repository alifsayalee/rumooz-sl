"""rumooz-psl-sent-b: stage B of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 7) on a Kaggle GPU.

STAGE "timing": arm B1 on set R1 for 40 GPU-minutes, no test loader; prints the TIMING line.
STAGE "grid":   the 6 runs with the fixed step count N_STEPS. Models and raw outputs are kept; scoring is done
                on the laptop with the frozen scorer.
STAGE "both":   the timing run, then the 6 runs with N = the steps the timing run completed, in ONE session
                (plan Addendum 9: on 2 Dec 2026 GPU sessions waited more than an hour in Kaggle's queue, so two
                sessions would wait twice). N is taken by this script from timing.json; nobody chooses it.
This file is only the driver: every rule lives in the frozen code of the attached dataset.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "both"        # "timing", "grid" or "both"
N_STEPS = 0           # "grid": set by hand from an earlier timing run; "both": set below from timing.json
MIN_STEPS = 2000      # "both": a timing run with fewer steps than this means the GPU session is broken: stop
BATCH, MAX_LEN, WORKERS, MINUTES = 32, 600, 2, 40

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def find(name):
    hits = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True))
    return hits[0] if hits else None


import torch  # noqa: E402

say(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if not torch.cuda.is_available():
    say("STOP: NO GPU in this session")
    sys.exit(3)

code = os.path.join(W, "code")
z = find("psl_sent_b_code*.zip")
if z:
    zipfile.ZipFile(z).extractall(code)
else:
    tr = find("b_train_run.py")
    if tr is None:
        say("STOP: code not found under /kaggle/input")
        sys.exit(3)
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(tr))), code)
points = find("psl_sent_b_points_v1.npz")
say(f"code {code}; points {points}")
if not points or not os.path.isfile(os.path.join(code, "configs", "psl_sent", "b_vocab.json")):
    say("STOP: an input is missing")
    sys.exit(3)

py = sys.executable
common = ["--batch", str(BATCH), "--max-len", str(MAX_LEN), "--points", points]
if STAGE in ("timing", "both"):
    tdir = os.path.join(W, "psl_sent_b_timing")
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "b_train_run.py"), "--timing", "--minutes", str(MINUTES),
           "--workers", str(WORKERS), "--out", tdir, *common]
    say("RUN " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"timing finished rc={rc} after {(time.time() - T0) / 60:.1f} min")
    if STAGE == "timing" or rc != 0:
        shutil.rmtree(code, ignore_errors=True)
        sys.exit(rc)
    with open(os.path.join(tdir, "timing.json"), encoding="utf-8") as f:
        N_STEPS = int(json.load(f)["steps_done"])
    say(f"N = {N_STEPS} steps (from timing.json)")
    if N_STEPS < MIN_STEPS:
        say(f"STOP: the timing run completed only {N_STEPS} steps (fewer than {MIN_STEPS})")
        shutil.rmtree(code, ignore_errors=True)
        sys.exit(3)

if STAGE in ("grid", "both"):
    if N_STEPS <= 0:
        say("STOP: N_STEPS is not set")
        sys.exit(3)
    runs = os.path.join(W, "psl_sent_b_runs")
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "b_run_grid.py"), "--steps", str(N_STEPS),
           "--workers-per-run", str(WORKERS), "--out", runs, *common]
    say("RUN " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
    shutil.rmtree(code, ignore_errors=True)
    sys.exit(rc)

say(f"STOP: unknown STAGE {STAGE!r}")
sys.exit(3)
