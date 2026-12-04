"""rumooz-psl-sent-s: stage S of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 21) on a Kaggle GPU session. A thin copy of
d_kaggle_driver.py.

STAGE "grid":          the two runs of RUNS (S0 control, S1 with real T sentences), both from the demo model
                       D1_ALL_seed0_8N, one per GPU (s_run_grid.py: the first run on GPU 0, the second on GPU 1).
                       Stops when the session has fewer than two GPUs. Models and raw outputs are kept in
                       /kaggle/working/psl_sent_s_runs; scoring is done on the laptop (s_score_runs.py).
STAGE "cpu_rehearsal": no GPU. The same path with the REAL model from the same init file (the init weights only fit
                       the full model): REHEARSAL_STEPS steps of S0 and of S1 with batch REHEARSAL_BATCH, every test
                       decoded, only to prove that the session, the files and the scripts work. Never scored.
This file is only the driver: every rule lives in the code of the attached dataset.

Inputs under /kaggle/input: the code archive psl_sent_b_code*.bin (a zip under another name: Kaggle unpacks .zip
and .gz), the two point packs, and the init model INIT_NAME (uploaded under a .bin name, because a torch .pt file
is itself a zip archive). The init model's SHA-256 must be INIT_SHA256 (the laptop's D1_ALL_seed0_8N/model.pt).
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "grid"        # "grid" or "cpu_rehearsal"
N = 13829
RUNS = [f"S0:ALL:0:{2 * N}:2N", f"S1:ALL:0:{2 * N}:2N"]
INIT_NAME = "D1_ALL_seed0_8N_model.bin"      # = results/kaggle_alifsayali_rumooz-psl-sent-d/psl_sent_d_runs/D1_ALL_seed0_8N/model.pt
INIT_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"
POOL_DIR = "configs/psl_sent/c_pools"
D_POOL_DIR = "configs/psl_sent/d_pools"
POOL_FILES = [f"{POOL_DIR}/b_pool_seed0.json.gz"] + [f"{D_POOL_DIR}/b_pool_seed{s}.json.gz" for s in (2, 3, 4)]
N_SENTENCES = 500000          # per list; four lists = 2,000,000 written sentences (as stage D)
PIECES = "data/manifests/psl_c_pieces.csv"
BATCH, MAX_LEN, WORKERS = 32, 600, 2
REHEARSAL = STAGE == "cpu_rehearsal"
REHEARSAL_STEPS, REHEARSAL_BATCH = 20, 8
REHEARSAL_RUNS = [f"S0:ALL:0:{REHEARSAL_STEPS}:rehearsal", f"S1:ALL:0:{REHEARSAL_STEPS}:rehearsal"]

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def find(name):
    hits = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True))
    return hits[0] if hits else None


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
    say(f"STOP: unknown STAGE {STAGE!r}")
    sys.exit(3)
if not torch.cuda.is_available() and not REHEARSAL:
    say("STOP: NO GPU in this session")
    sys.exit(3)
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"STOP: {torch.cuda.device_count()} GPU in this session; the plan's session needs two (S.2: one run per GPU)")
    sys.exit(3)

code = os.path.join(W, "code")
z = find("psl_sent_b_code*.bin") or find("psl_sent_b_code*.zip")
if not z:
    say("STOP: the code archive psl_sent_b_code*.bin is not under /kaggle/input")
    sys.exit(3)
zipfile.ZipFile(z).extractall(code)
points = find("psl_sent_b_points_v1.npz")
extra = find("psl_sent_d_extra_v1.npz")
init = find(INIT_NAME)
say(f"code {z} -> {code}; points {points}; extra {extra}; init {init}")
if not init:
    say(f"STOP: the init model {INIT_NAME} is not under /kaggle/input")
    sys.exit(3)
got = sha256(init)
if got != INIT_SHA256:
    say(f"STOP: the init model has SHA-256 {got}, expected {INIT_SHA256} (D1_ALL_seed0_8N)")
    sys.exit(3)
runs_list = REHEARSAL_RUNS if REHEARSAL else RUNS
need = ["configs/psl_sent/b_vocab.json", "configs/psl_sent/d_vocab.json", "configs/psl_sent/d_words.csv",
        "configs/psl_sent/d_signers.json", "configs/psl_sent/s_split.json", "configs/psl_sent/fesf_cslr_twins.csv",
        "data/manifests/fesf_sentence_gloss_draft_v1.tsv", "configs/psl_sent/b_folds/b_sets.json",
        "configs/psl_sent/b_folds/b_test2.json", "configs/psl_sent/b_folds/b_test5.json",
        "configs/psl_sent/cslr_glosses.csv", "data/manifests/psl_word_table.csv",
        "data/raw/slt_parallel_texts/pk-sentence-mapping.json", PIECES, "scripts/psl_sent/s_train_run.py",
        "scripts/psl_sent/s_run_grid.py", "scripts/psl_sent/d_train_run.py", "scripts/psl_sent/d_run_grid.py",
        "scripts/psl_sent/c_train_run.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
        "scripts/psl_sent/b_sentence_pool.py", "rumooz_ml/psl_sent/c_compose.py", "rumooz_ml/psl_sent/d_compose.py",
        "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/s_compose.py", "rumooz_ml/psl_sent/s_data.py"] + POOL_FILES
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if not points or not extra or missing:
    say(f"STOP: an input is missing: points {points}; extra {extra}; files {missing}")
    sys.exit(3)

py = sys.executable
out = os.path.join(W, "psl_sent_s_rehearsal" if REHEARSAL else "psl_sent_s_runs")
cmd = [py, os.path.join(code, "scripts", "psl_sent", "s_run_grid.py"), *runs_list, "--init", init,
       "--batch", str(REHEARSAL_BATCH if REHEARSAL else BATCH), "--max-len", str(MAX_LEN), "--points", points,
       "--extra", extra, "--pool-dir", os.path.join(code, POOL_DIR), "--d-pool-dir", os.path.join(code, D_POOL_DIR),
       "--n-sentences", str(N_SENTENCES), "--pieces", os.path.join(code, PIECES),
       "--workers-per-run", str(WORKERS), "--out", out]
if REHEARSAL:
    cmd += ["--gpus", "0"]
say("RUN " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
if REHEARSAL:                          # keep the logs and the small files, drop the models
    for m in glob.glob(os.path.join(out, "*", "model.pt")):
        os.remove(m)
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
