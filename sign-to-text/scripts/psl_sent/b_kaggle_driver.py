"""rumooz-psl-sent-b: stage B of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 7) on a Kaggle GPU.

STAGE "timing": arm B1 on set R1 for 40 GPU-minutes, no test loader; prints the TIMING line.
STAGE "grid":   the 6 runs with the fixed step count N_STEPS. Models and raw outputs are kept; scoring is done
                on the laptop with the frozen scorer.
STAGE "both":   the timing run, then the 6 runs with N = the steps the timing run completed, in ONE session
                (plan Addendum 9: on 2 Dec 2026 GPU sessions waited more than an hour in Kaggle's queue, so two
                sessions would wait twice). N is taken by this script from timing.json; nobody chooses it.
STAGE "cpu_rehearsal": no GPU. The same path with a tiny model and a few steps (timing for 1 minute, then two
                runs of 20 steps), only to prove that the session, the files and the scripts work on Kaggle
                before a GPU session is spent (plan Addendum 10). Its outputs are never scored.
This file is only the driver: every rule lives in the frozen code of the attached dataset.

The code archive is uploaded as psl_sent_b_code.bin (a zip under another name): Kaggle unpacks every .zip AND the
.gz files inside it, which renamed the sentence pools and stopped the first GPU session after 30 seconds.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "both"        # "timing", "grid", "both" or "cpu_rehearsal"
N_STEPS = 0           # "grid": set by hand from an earlier timing run; "both": set below from timing.json
MIN_STEPS = 2000      # "both": a timing run with fewer steps than this means the GPU session is broken: stop
BATCH, MAX_LEN, WORKERS, MINUTES = 32, 600, 2, 40
REHEARSAL = STAGE == "cpu_rehearsal"
REHEARSAL_RUNS, REHEARSAL_STEPS = "B1_R1_seed0,B0_seed0", 20

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def find(name):
    hits = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True))
    return hits[0] if hits else None


import torch  # noqa: E402

say(f"stage {STAGE}; python {sys.version.split()[0]}, torch {torch.__version__}, cuda {torch.cuda.is_available()}, "
    f"gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if not torch.cuda.is_available() and not REHEARSAL:
    say("STOP: NO GPU in this session")
    sys.exit(3)

code = os.path.join(W, "code")
z = find("psl_sent_b_code*.bin") or find("psl_sent_b_code*.zip")
if not z:
    say("STOP: the code archive psl_sent_b_code*.bin is not under /kaggle/input")
    sys.exit(3)
zipfile.ZipFile(z).extractall(code)
points = find("psl_sent_b_points_v1.npz")
say(f"code {z} -> {code}; points {points}")
need = ["configs/psl_sent/b_vocab.json", "configs/psl_sent/b_pools/b_pool_seed0.json.gz",
        "configs/psl_sent/b_pools/b_pool_seed1.json.gz", "configs/psl_sent/b_folds/b_sets.json",
        "configs/psl_sent/cslr_glosses.csv", "data/manifests/psl_word_table.csv",
        "data/raw/slt_parallel_texts/pk-sentence-mapping.json", "scripts/psl_sent/b_train_run.py",
        "scripts/psl_sent/b_run_grid.py"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if not points or missing:
    say(f"STOP: an input is missing: points {points}; files {missing}")
    sys.exit(3)

py = sys.executable
common = ["--batch", str(BATCH), "--max-len", str(MAX_LEN), "--points", points]
if STAGE in ("timing", "both", "cpu_rehearsal"):
    tdir = os.path.join(W, "psl_sent_b_timing")
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "b_train_run.py"), "--timing",
           "--minutes", "1" if REHEARSAL else str(MINUTES), "--workers", str(WORKERS), "--out", tdir, *common]
    if REHEARSAL:
        cmd += ["--smoke-model", "--device", "cpu"]
    say("RUN " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"timing finished rc={rc} after {(time.time() - T0) / 60:.1f} min")
    if STAGE == "timing" or rc != 0:
        shutil.rmtree(code, ignore_errors=True)
        sys.exit(rc)
    with open(os.path.join(tdir, "timing.json"), encoding="utf-8") as f:
        N_STEPS = int(json.load(f)["steps_done"])
    say(f"N = {N_STEPS} steps (from timing.json)")
    if REHEARSAL:
        N_STEPS = REHEARSAL_STEPS
        say(f"rehearsal: the two runs use {N_STEPS} steps")
    elif N_STEPS < MIN_STEPS:
        say(f"STOP: the timing run completed only {N_STEPS} steps (fewer than {MIN_STEPS})")
        shutil.rmtree(code, ignore_errors=True)
        sys.exit(3)

if STAGE in ("grid", "both", "cpu_rehearsal"):
    if N_STEPS <= 0:
        say("STOP: N_STEPS is not set")
        sys.exit(3)
    runs = os.path.join(W, "psl_sent_b_rehearsal" if REHEARSAL else "psl_sent_b_runs")
    cmd = [py, os.path.join(code, "scripts", "psl_sent", "b_run_grid.py"), "--steps", str(N_STEPS),
           "--workers-per-run", str(WORKERS), "--out", runs, *common]
    if REHEARSAL:
        cmd += ["--gpus", "0", "--only", REHEARSAL_RUNS]
    say("RUN " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=code)
    say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
    if REHEARSAL:                          # keep the logs and the small files, drop the models
        for m in glob.glob(os.path.join(runs, "*", "model.pt")):
            os.remove(m)
    shutil.rmtree(code, ignore_errors=True)
    sys.exit(rc)

say(f"STOP: unknown STAGE {STAGE!r}")
sys.exit(3)
