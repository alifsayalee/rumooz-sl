"""rumooz-psl-sent-v: stage V of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 35: gap filling and voting on the word model of
stage W and on PakSign from the PSL model) on ONE Kaggle session (two GPUs: two runs at a time, one shared queue, the
order of v_data.all_runs).

REHEARSAL = False:  the 77 runs at 3,000 steps, batch 32 (v_run_grid.py --all), then v_score_runs.py beside the runs (on
                    Kaggle the base-line folders of stages W, K and L are not attached, so every reading is withheld
                    there; the real scoring is done on the laptop from the downloaded folders). The 11 w34 runs with
                    n = 26 keep their model.pt (Kaggle private output); no other run writes one.
REHEARSAL = True:   no GPU. REHEARSAL_STEPS steps, batch REHEARSAL_BATCH, of REHEARSAL_RUNS (a w34 n = 26 run that saves
                    its model, a w34 n = 8 group run, a PakSign filled-group run, a PakSign seed run: every code path),
                    then the scorer as far as it can go (it names the missing runs and withholds the readings). Never
                    scored. The rehearsal's model.pt files are listed and then deleted.
A run is never retried once its done.json exists; a run that stops with exit code 3 before is retried (RETRIES).
Every missing input stops the session before anything starts.

Inputs under /kaggle/input:
  B_DATASET (alifsayali/rumooz-psl-sent-b-data): psl_sent_d_extra_v1.npz (W34, checked by SHA-256) and the model of
            D1_ALL_seed0_8N (D1_ALL_seed0_8N_model.bin, found by its SHA-256)
  K_DATASET (alifsayali/rumooz-psl-sent-k-data): the PakSign pack psl_sent_k_points_v1.npz (checked against the splits
            file by k_train_run.check_inputs in every run)
  W_DATASET (alifsayali/rumooz-psl-sent-w-data): the model of C1_ALL_seed0 (C1_ALL_seed0_model.bin, found by its SHA-256)
  V_DATASET (alifsayali/rumooz-psl-sent-v-code): psl_sent_v_code*.bin, the stage-V code archive. It holds every file
            the runs need (the frozen stage-K, -L and -W files too, byte for byte as in their own archives; v_pack.py
            checks that) and v_manifest.json with the SHA-256 of every file, checked here after unpacking.
Outputs: /kaggle/working/psl_sent_v_runs (rehearsal: /kaggle/working/psl_sent_v_rehearsal).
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

REHEARSAL = False                           # True: the short CPU rehearsal; False: the 77 runs on GPU
B_DATASET = "rumooz-psl-sent-b-data"
K_DATASET = "rumooz-psl-sent-k-data"
W_DATASET = "rumooz-psl-sent-w-data"
V_DATASET = "rumooz-psl-sent-v-code"
V_CODE_GLOB = "psl_sent_v_code*.bin"
MANIFEST = "v_manifest.json"
K_PACK = "psl_sent_k_points_v1.npz"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"    # D1_ALL_seed0_8N/model.pt
C1_MODEL_SHA256 = "121521d18f7dd1257ae983a8c18dfe491b4f7f940348f583d26b9fa72a35c855"   # C1_ALL_seed0/model.pt
SPLITS = "configs/psl_sent/k_splits.json"
STEPS, BATCH, MAX_LEN, WORKERS, RETRIES = 3000, 32, 600, 2, 2
REHEARSAL_STEPS, REHEARSAL_BATCH = 20, 8
REHEARSAL_RUNS = ["w34:B:26:0", "w34:G2:8:1", "paksign:FG1:S:P1", "paksign:S200:S:P2"]
N_RUNS = 77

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


def by_sha(want, prefer):
    for pat in ("*.pt", "*.bin"):
        for p in find_all(pat, prefer):
            if os.path.getsize(p) > 1_000_000 and sha256(p) == want:
                return p
    return None


import torch  # noqa: E402

say(f"REHEARSAL {REHEARSAL}; python {sys.version.split()[0]}, torch {torch.__version__}, "
    f"cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if not REHEARSAL and not torch.cuda.is_available():
    stop("NO GPU in this session (the grid needs one; turn the GPU accelerator on, or set REHEARSAL = True)")
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"NOTE: {torch.cuda.device_count()} GPU in this session; the runs go one after another on it (about twice "
        "as long)")

# ---- inputs
vz = find_all(V_CODE_GLOB, V_DATASET)
k_points = (find_all(K_PACK, K_DATASET) or [None])[0]
extra = (find_all(E_PACK, B_DATASET) or [None])[0]
d_model = by_sha(D_MODEL_SHA256, B_DATASET)
c1_model = by_sha(C1_MODEL_SHA256, W_DATASET)
say(f"inputs: stage-V code {vz[:1]}; PakSign pack {k_points}; extra pack {extra}; D1_ALL_seed0_8N model {d_model}; "
    f"C1_ALL_seed0 model {c1_model}")
if not (vz and k_points and extra and d_model and c1_model):
    stop("an input is missing (see the line above; the models are found by SHA-256: D1 "
         f"{D_MODEL_SHA256[:12]}..., C1 {C1_MODEL_SHA256[:12]}...)")
if len(vz) > 1:
    stop(f"more than one stage-V code archive found (refusing to choose): {vz}")
got = sha256(extra)
if got != E_PACK_SHA256:
    stop(f"{extra} has SHA-256 {got}, expected {E_PACK_SHA256}")

code = os.path.join(W, "code")
if os.path.exists(code):
    shutil.rmtree(code)
with zipfile.ZipFile(vz[0]) as zf:
    zf.extractall(code)
    names = sorted(n for n in zf.namelist() if not n.endswith("/"))
man_path = os.path.join(code, MANIFEST)
if not os.path.isfile(man_path):
    stop(f"{MANIFEST} missing in {vz[0]}")
man = json.load(open(man_path, encoding="utf-8"))
bad = [p for p, h in man["files"].items() if not os.path.isfile(os.path.join(code, p))
       or sha256(os.path.join(code, p)) != h]
extra_files = sorted(set(names) - set(man["files"]) - {MANIFEST})
if bad or extra_files:
    stop(f"the code archive does not match its manifest: wrong or missing {bad}; not listed {extra_files}")
need = [SPLITS, "scripts/psl_sent/v_train_run.py", "scripts/psl_sent/v_run_grid.py", "scripts/psl_sent/v_score_runs.py",
        "rumooz_ml/psl_sent/v_data.py", "scripts/psl_sent/w_train_run.py", "scripts/psl_sent/l_train_run.py",
        "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
        "rumooz_ml/psl_sent/w_data.py", "rumooz_ml/psl_sent/l_data.py", "rumooz_ml/psl_sent/k_data.py",
        "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/model.py", "configs/psl_sent/w_curve.json",
        "configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archive: {missing}")
say(f"unpacked {len(names)} files of {vz[0]} -> {code}; manifest checked ({len(man['files'])} files)")

sys.path.insert(0, code)
from rumooz_ml.psl_sent.v_data import all_runs  # noqa: E402

if len(all_runs(STEPS)) != N_RUNS:
    stop(f"v_data.all_runs gives {len(all_runs(STEPS))} runs, expected {N_RUNS}")

py = sys.executable
out = os.path.join(W, "psl_sent_v_rehearsal" if REHEARSAL else "psl_sent_v_runs")
os.makedirs(out, exist_ok=True)
steps = REHEARSAL_STEPS if REHEARSAL else STEPS
cfg = os.path.join(code, "configs", "psl_sent")
cmd = [py, "-I", os.path.join(code, "scripts", "psl_sent", "v_run_grid.py"),
       "--batch", str(REHEARSAL_BATCH if REHEARSAL else BATCH), "--max-len", str(MAX_LEN),
       "--extra", extra, "--k-points", k_points, "--k-splits", os.path.join(code, SPLITS),
       "--signers", os.path.join(cfg, "d_signers.json"), "--words", os.path.join(cfg, "d_words.csv"),
       "--curve-config", os.path.join(cfg, "w_curve.json"), "--c1-model", c1_model, "--d-model", d_model,
       "--workers-per-run", str(WORKERS), "--retries", str(RETRIES), "--out", out]
if REHEARSAL:
    cmd += ["--gpus", "0", "--log-every", "1"] + [f"{r}:{steps}" for r in REHEARSAL_RUNS]
else:
    cmd += ["--all", "--steps", str(steps)]
say("GRID: " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")

# ---- scores beside the runs (repeated on the laptop with the base-line folders of stages W, K and L)
rc2 = subprocess.call([py, "-I", os.path.join(code, "scripts", "psl_sent", "v_score_runs.py"), "--runs", out,
                       "--out", out, "--steps", str(steps)], cwd=code)
saved = sorted(glob.glob(os.path.join(out, "*", "model.pt")))
say(f"model files: {[(os.path.basename(os.path.dirname(m)), os.path.getsize(m)) for m in saved]}")
if REHEARSAL:
    for m in saved:
        os.remove(m)
say(f"all done: grid rc={rc}, scoring rc={rc2}, {(time.time() - T0) / 3600:.2f} h")
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
