"""rumooz-psl-sent-w: stage W of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 31: the signer curve W.1 and PakSign with the
rest of our word data W.2) on ONE Kaggle GPU session (two GPUs: two runs at a time, one shared queue, the order of
w_data.all_runs).

STAGE "grid":          the 33 runs at 3,000 steps, batch 32 (w_run_grid.py --all), then w_score_runs.py beside the runs
                       (on Kaggle the stage-K results are not attached, so the W.2 comparison with K1 is withheld there;
                       the real scoring is done on the laptop from the downloaded folders). No model.pt is kept
                       (settings.json, loss_curve.csv, decoded.jsonl with all one-sign scores, inputs.json, done.json).
STAGE "cpu_rehearsal": no GPU. REHEARSAL_STEPS steps, batch REHEARSAL_BATCH, of one curve run per arm at n = 1 and at
                       n = 26 (order seed 0) and of the paksign_plus fold P1, then the scorer as far as it can go (it
                       names the missing runs and withholds the readings). Never scored.
A run is never retried once its done.json exists; a run that stops with exit code 3 before is retried (RETRIES).
Every missing input stops the session before anything starts.

Inputs under /kaggle/input:
  B_DATASET (alifsayali/rumooz-psl-sent-b-data): psl_sent_b_points_v1.npz (dict / hfad clips) and psl_sent_d_extra_v1.npz
            (W34), both checked by SHA-256
  K_DATASET (alifsayali/rumooz-psl-sent-k-data): psl_sent_k_code*.bin (the frozen stage-K code archive), the PakSign pack
            psl_sent_k_points_v1.npz, the model of D1_ALL_seed0_8N (found by its SHA-256)
  L_DATASET (alifsayali/rumooz-psl-sent-l-code): psl_sent_l_code*.bin (only its l_*.py files are laid over, as the
            stage-L driver does)
  W_DATASET (alifsayali/rumooz-psl-sent-w-data): psl_sent_w_code*.bin (every file laid over) and the model of
            C1_ALL_seed0 (C1_ALL_seed0_model.bin, found by its SHA-256)
An archive file that an earlier archive holds in another version stops the session.
Outputs: /kaggle/working/psl_sent_w_runs (rehearsal: /kaggle/working/psl_sent_w_rehearsal).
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
B_DATASET = "rumooz-psl-sent-b-data"
K_DATASET = "rumooz-psl-sent-k-data"
L_DATASET = "rumooz-psl-sent-l-code"
W_DATASET = "rumooz-psl-sent-w-data"
K_CODE_GLOB = "psl_sent_k_code*.bin"
L_CODE_GLOB = "psl_sent_l_code*.bin"
W_CODE_GLOB = "psl_sent_w_code*.bin"
K_PACK = "psl_sent_k_points_v1.npz"
B_PACK, B_PACK_SHA256 = "psl_sent_b_points_v1.npz", "3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"    # D1_ALL_seed0_8N/model.pt
C1_MODEL_SHA256 = "121521d18f7dd1257ae983a8c18dfe491b4f7f940348f583d26b9fa72a35c855"   # C1_ALL_seed0/model.pt
SPLITS = "configs/psl_sent/k_splits.json"
STEPS, BATCH, MAX_LEN, WORKERS, RETRIES = 3000, 32, 600, 2, 2
REHEARSAL = STAGE == "cpu_rehearsal"
REHEARSAL_STEPS, REHEARSAL_BATCH = 3, 8
REHEARSAL_RUNS = ["curve:scratch:1:0", "curve:scratch:26:0", "curve:c1:1:0", "curve:c1:26:0", "paksign_plus:K1:S:P1"]
N_RUNS = 33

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

say(f"stage {STAGE}; python {sys.version.split()[0]}, torch {torch.__version__}, cuda {torch.cuda.is_available()}, "
    f"gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if STAGE not in ("grid", "cpu_rehearsal"):
    stop(f"unknown STAGE {STAGE!r}")
if not REHEARSAL and not torch.cuda.is_available():
    stop("NO GPU in this session (STAGE grid needs one; turn the GPU accelerator on, or set STAGE = 'cpu_rehearsal')")
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"NOTE: {torch.cuda.device_count()} GPU in this session; the runs go one after another on it (about twice "
        "as long)")

# ---- inputs
kz = find_all(K_CODE_GLOB, K_DATASET)
lz = find_all(L_CODE_GLOB, L_DATASET)
wz = find_all(W_CODE_GLOB, W_DATASET)
k_points = (find_all(K_PACK, K_DATASET) or [None])[0]
b_points = (find_all(B_PACK, B_DATASET) or [None])[0]
extra = (find_all(E_PACK, B_DATASET) or [None])[0]
d_model = by_sha(D_MODEL_SHA256, K_DATASET)
c1_model = by_sha(C1_MODEL_SHA256, W_DATASET)
say(f"inputs: stage-K code {kz[:1]}; stage-L code {lz[:1]}; stage-W code {wz[:1]}; PakSign pack {k_points}; "
    f"stage-B pack {b_points}; extra pack {extra}; D1_ALL_seed0_8N model {d_model}; C1_ALL_seed0 model {c1_model}")
if not (kz and lz and wz and k_points and b_points and extra and d_model and c1_model):
    stop("an input is missing (see the line above; the models are found by SHA-256: D1 "
         f"{D_MODEL_SHA256[:12]}..., C1 {C1_MODEL_SHA256[:12]}...)")
for p, want in ((b_points, B_PACK_SHA256), (extra, E_PACK_SHA256)):
    got = sha256(p)
    if got != want:
        stop(f"{p} has SHA-256 {got}, expected {want}")

code = os.path.join(W, "code")
zipfile.ZipFile(kz[0]).extractall(code)
laid = {}
for arch, pick in ((lz[0], lambda n: os.path.basename(n).startswith("l_") and n.endswith(".py")),
                   (wz[0], lambda n: not n.endswith("/"))):
    with zipfile.ZipFile(arch) as zf:
        mine = [n for n in zf.namelist() if pick(n)]
        clash = [n for n in mine if os.path.exists(os.path.join(code, n))
                 and open(os.path.join(code, n), "rb").read() != zf.read(n)]
        if clash:
            stop(f"an earlier code archive holds OTHER versions of files of {arch} (refusing to choose): {clash}")
        for n in mine:
            zf.extract(n, code)
        laid[arch] = sorted(mine)
need = [SPLITS, "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
        "scripts/psl_sent/l_train_run.py", "rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/l_data.py",
        "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/d_compose.py", "rumooz_ml/psl_sent/model.py",
        "rumooz_ml/psl_sent/w_data.py", "scripts/psl_sent/w_train_run.py", "scripts/psl_sent/w_run_grid.py",
        "scripts/psl_sent/w_score_runs.py", "configs/psl_sent/w_curve.json", "configs/psl_sent/w_paksign_plus.json",
        "configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archives: {missing}")
for arch, files in laid.items():
    say(f"laid {len(files)} files of {arch} over {kz[0]} -> {code}: {files}")

sys.path.insert(0, code)
from rumooz_ml.psl_sent.w_data import all_runs  # noqa: E402

if len(all_runs(STEPS)) != N_RUNS:
    stop(f"w_data.all_runs gives {len(all_runs(STEPS))} runs, expected {N_RUNS}")

py = sys.executable
out = os.path.join(W, "psl_sent_w_rehearsal" if REHEARSAL else "psl_sent_w_runs")
os.makedirs(out, exist_ok=True)
steps = REHEARSAL_STEPS if REHEARSAL else STEPS
cfg = os.path.join(code, "configs", "psl_sent")
cmd = [py, "-I", os.path.join(code, "scripts", "psl_sent", "w_run_grid.py"),
       "--batch", str(REHEARSAL_BATCH if REHEARSAL else BATCH), "--max-len", str(MAX_LEN), "--points", b_points,
       "--extra", extra, "--k-points", k_points, "--k-splits", os.path.join(code, SPLITS),
       "--signers", os.path.join(cfg, "d_signers.json"), "--words", os.path.join(cfg, "d_words.csv"),
       "--curve-config", os.path.join(cfg, "w_curve.json"), "--plus-config", os.path.join(cfg, "w_paksign_plus.json"),
       "--c1-model", c1_model, "--d-model", d_model, "--workers-per-run", str(WORKERS), "--retries", str(RETRIES),
       "--out", out]
if REHEARSAL:
    cmd += ["--gpus", "0", "--log-every", "1"] + [f"{r}:{steps}" for r in REHEARSAL_RUNS]
else:
    cmd += ["--all", "--steps", str(steps)]
say("GRID: " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")

# ---- scores beside the runs (repeated on the laptop with the stage-K results)
rc2 = subprocess.call([py, "-I", os.path.join(code, "scripts", "psl_sent", "w_score_runs.py"), "--runs", out,
                       "--steps", str(steps)], cwd=code)
say(f"all done: grid rc={rc}, scoring rc={rc2}, {(time.time() - T0) / 3600:.2f} h")
for m in glob.glob(os.path.join(out, "*", "model.pt")):    # none expected (stage-W runs do not save one)
    os.remove(m)
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
