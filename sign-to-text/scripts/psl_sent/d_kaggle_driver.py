"""rumooz-psl-sent-d: stage D of docs/ml/PSL_SENTENCE_PLAN.md (Addenda 15 and 16) on a Kaggle GPU session.

STAGE "grid":          the runs of RUNS (ARM:SET:SEED:STEPS:TAG, in this order). With two GPUs the first run
                       (D1, 8 N) has GPU 0 to itself and the other four run one after another on GPU 1 (d_run_grid.py).
                       Models and raw outputs are kept; scoring is done on the laptop (d_score_runs.py).
STAGE "cpu_rehearsal": no GPU. The same path with the 2-layer test model: REHEARSAL_STEPS steps of D0, of D1 and of
                       D2, every test decoded, only to prove that the session, the files and the scripts work before a
                       GPU session is spent. Its outputs are never scored.
This file is only the driver: every rule lives in the code of the attached dataset.

The code archive is uploaded as psl_sent_b_code*.bin (a zip under another name): Kaggle unpacks every .zip AND the
.gz files inside it (plan Addendum 10). The driver unpacks it itself and checks its inputs before anything starts.
The two point packs (psl_sent_b_points_v1.npz, psl_sent_d_extra_v1.npz) are separate files of the dataset.
"""
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "grid"        # "grid" or "cpu_rehearsal"
N = 13829
RUNS = [f"D1:ALL:0:{8 * N}:8N", f"D0:ALL:0:{2 * N}:2N", f"D1:ALL:0:{2 * N}:2N", f"D2:ALL:0:{2 * N}:2N",
        f"D0:ALL:0:{4 * N}:4N"]
POOL_DIR = "configs/psl_sent/c_pools"
D_POOL_DIR = "configs/psl_sent/d_pools"
POOL_FILES = [f"{POOL_DIR}/b_pool_seed0.json.gz"] + [f"{D_POOL_DIR}/b_pool_seed{s}.json.gz" for s in (2, 3, 4)]
N_SENTENCES = 500000          # per list; four lists = 2,000,000 written sentences (plan D.4)
PIECES = "data/manifests/psl_c_pieces.csv"
BATCH, MAX_LEN, WORKERS = 32, 600, 2
REHEARSAL = STAGE == "cpu_rehearsal"
REHEARSAL_STEPS = 20
REHEARSAL_RUNS = [f"D0:ALL:0:{REHEARSAL_STEPS}:rehearsal", f"D1:ALL:0:{REHEARSAL_STEPS}:rehearsal",
                  f"D2:ALL:0:{REHEARSAL_STEPS}:rehearsal"]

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
if STAGE not in ("grid", "cpu_rehearsal"):
    say(f"STOP: unknown STAGE {STAGE!r}")
    sys.exit(3)
if not torch.cuda.is_available() and not REHEARSAL:
    say("STOP: NO GPU in this session")
    sys.exit(3)
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"STOP: {torch.cuda.device_count()} GPU in this session; the plan's session needs two (Addendum 17)")
    sys.exit(3)

code = os.path.join(W, "code")
z = find("psl_sent_b_code*.bin") or find("psl_sent_b_code*.zip")
if not z:
    say("STOP: the code archive psl_sent_b_code*.bin is not under /kaggle/input")
    sys.exit(3)
zipfile.ZipFile(z).extractall(code)
points = find("psl_sent_b_points_v1.npz")
extra = find("psl_sent_d_extra_v1.npz")
say(f"code {z} -> {code}; points {points}; extra {extra}")
runs_list = REHEARSAL_RUNS if REHEARSAL else RUNS
need = ["configs/psl_sent/b_vocab.json", "configs/psl_sent/d_vocab.json", "configs/psl_sent/d_words.csv",
        "configs/psl_sent/d_signers.json", "configs/psl_sent/b_folds/b_sets.json", "configs/psl_sent/b_folds/b_test2.json",
        "configs/psl_sent/b_folds/b_test5.json", "configs/psl_sent/cslr_glosses.csv", "data/manifests/psl_word_table.csv",
        "data/raw/slt_parallel_texts/pk-sentence-mapping.json", PIECES, "scripts/psl_sent/d_train_run.py",
        "scripts/psl_sent/d_run_grid.py", "scripts/psl_sent/c_train_run.py", "scripts/psl_sent/b_train_run.py",
        "scripts/psl_sent/b_run_grid.py", "scripts/psl_sent/b_sentence_pool.py", "rumooz_ml/psl_sent/c_compose.py",
        "rumooz_ml/psl_sent/d_compose.py", "rumooz_ml/psl_sent/d_data.py"] + POOL_FILES
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if not points or not extra or missing:
    say(f"STOP: an input is missing: points {points}; extra {extra}; files {missing}")
    sys.exit(3)

py = sys.executable
out = os.path.join(W, "psl_sent_d_rehearsal" if REHEARSAL else "psl_sent_d_runs")
cmd = [py, os.path.join(code, "scripts", "psl_sent", "d_run_grid.py"), *runs_list, "--batch", str(BATCH),
       "--max-len", str(MAX_LEN), "--points", points, "--extra", extra,
       "--pool-dir", os.path.join(code, POOL_DIR), "--d-pool-dir", os.path.join(code, D_POOL_DIR),
       "--n-sentences", str(N_SENTENCES), "--pieces", os.path.join(code, PIECES),
       "--workers-per-run", str(WORKERS), "--out", out]
if REHEARSAL:
    cmd += ["--gpus", "0", "--smoke-model"]
say("RUN " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
if REHEARSAL:                          # keep the logs and the small files, drop the models
    for m in glob.glob(os.path.join(out, "*", "model.pt")):
        os.remove(m)
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
