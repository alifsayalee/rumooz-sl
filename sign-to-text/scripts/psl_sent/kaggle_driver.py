"""rumooz-psl-sent: stage A of docs/ml/PSL_SENTENCE_PLAN.md on a Kaggle GPU.

STAGE "timing": the loader-free timing run of the plan (arm S, fold 1, 20 GPU-minutes); prints the TIMING line.
STAGE "grid":   the 13 runs with the fixed step count N_STEPS, then the frozen scorer.
This file is only the driver: every rule lives in the frozen code of the dataset `rumooz-psl-sent-v1`.
"""
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "A2"          # "timing", "grid" or "A2"
N_STEPS = 8863        # set from the timing run before the grid (freeze addendum 2)
BATCH, MAX_LEN, WORKERS, MINUTES = 32, 600, 2, 20

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def find(name):
    hits = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True))
    return hits[0] if hits else None


import torch  # noqa: E402

say(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}")
if not torch.cuda.is_available():
    say("STOP: NO GPU in this session")
    sys.exit(3)
for i in range(torch.cuda.device_count()):
    say(f"gpu {i}: {torch.cuda.get_device_name(i)}")
say(f"cpus {os.cpu_count()}")

code = os.path.join(W, "code")
z = find("psl_sent_code*.zip")
if z:
    zipfile.ZipFile(z).extractall(code)
else:
    tr = find("train_run.py")
    if tr is None:
        say("STOP: code not found under /kaggle/input")
        sys.exit(3)
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(tr))), code)
points = find("psl_sent_points_v1.npz")
sents = find("psl_sentences_hfad_v0.jsonl")
folds = os.path.join(code, "configs", "psl_sent", "folds")
say(f"code {code}; points {points}; sentences {sents}; folds {os.path.isdir(folds)}")
if not (points and sents and os.path.isdir(folds)):
    say("STOP: an input is missing")
    sys.exit(3)

common = ["--batch", str(BATCH), "--max-len", str(MAX_LEN), "--points", points, "--sentences", sents,
          "--folds-dir", folds]
py = sys.executable
if STAGE == "timing":
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "train_run.py"), "--timing", "--minutes", str(MINUTES),
           "--workers", str(WORKERS), *common]
    say("RUN " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"timing finished rc={rc} after {(time.time() - T0) / 60:.1f} min")
    sys.exit(rc)

if STAGE == "grid":
    if N_STEPS <= 0:
        say("STOP: N_STEPS is not set")
        sys.exit(3)
    runs = os.path.join(W, "psl_sent_runs")
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "run_grid.py"), "--steps", str(N_STEPS),
           "--workers-per-run", str(WORKERS), "--out", runs, *common]
    say("RUN " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "score_runs.py"), "--runs", runs]
    say("RUN " + " ".join(cmd))
    rc2 = subprocess.call(cmd, cwd=code)
    say(f"scorer finished rc={rc2}")
    shutil.rmtree(code, ignore_errors=True)
    sys.exit(rc or rc2)

if STAGE == "A2":
    # Stage A2 (plan Addendum 4): the 7 runs S2 / S2M. Scoring needs the stage A outputs (--also), so it is done
    # on the laptop with the same frozen scorer, not here.
    if N_STEPS <= 0:
        say("STOP: N_STEPS is not set")
        sys.exit(3)
    runs = os.path.join(W, "psl_sent_runs_a2")
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "run_grid.py"), "--stage", "A2", "--steps", str(N_STEPS),
           "--workers-per-run", str(WORKERS), "--out", runs, *common]
    say("RUN " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"A2 grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
    shutil.rmtree(code, ignore_errors=True)
    sys.exit(rc)

say(f"STOP: unknown STAGE {STAGE!r}")
sys.exit(3)
