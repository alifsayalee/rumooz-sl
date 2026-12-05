"""rumooz-psl-sent-x: stage X of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 37: how many words can a new person get right?)
on ONE Kaggle session (two GPUs: two runs at a time, one shared queue, the order of x_data.all_runs or of RUNS).

REHEARSAL = False:  the runs of RUNS (None = all 18: the 10 X.2 runs of 3,000 steps, then the 8 X.1 runs of 27,658
                    steps, ALL first), batch 32 (x_run_grid.py), then x_score_runs.py beside the runs (missing runs are
                    named and their readings withheld; the real scoring is done on the laptop from the downloaded
                    folders). X.1's ALL run keeps its model.pt (Kaggle private output); no other run writes one.
REHEARSAL = True:   no GPU. REHEARSAL_STEPS steps, batch REHEARSAL_BATCH, --max-test-clips REHEARSAL_TEST_CLIPS, of
                    REHEARSAL_RUNS (an X.1 p0 run with a held-out signer, the X.1 ALL run that saves its model, an X.2
                    run: every code path, with ALL the training data loaded), then the scorer as far as it can go.
                    Never scored. The rehearsal's model.pt files are listed and then deleted.
RUNS: None = all 18; or a list of 'PART:A:B' items (steps added here: x1 27,658, x2 3,000) to split the work over
sessions, e.g. ["x1:p0:ALL", "x1:p0:hfad_m1", "x1:scratch:hfad_m1"]. A run with done.json in the output folder is
skipped; a run that stops with exit code 3 before is retried (RETRIES). Every missing input stops the session before
anything starts.

Inputs under /kaggle/input:
  B_DATASET (alifsayali/rumooz-psl-sent-b-data): psl_sent_b_points_v1.npz and psl_sent_d_extra_v1.npz (both checked by
            SHA-256) and the model of D1_ALL_seed0_8N (D1_ALL_seed0_8N_model.bin, found by its SHA-256)
  K_DATASET (alifsayali/rumooz-psl-sent-k-data): the PakSign pack psl_sent_k_points_v1.npz (checked against the splits
            file by k_train_run.check_inputs in every run)
  X_DATASET (alifsayali/rumooz-psl-sent-x-data): psl_sent_x_code*.bin, the stage-X code archive (every file the runs
            need, the frozen files byte for byte as in their own archives, x_manifest.json with the SHA-256 of every
            file, checked here after unpacking) and P0_pre's model (P0_pre_model.bin, found by its SHA-256)
Outputs: /kaggle/working/psl_sent_x_runs (rehearsal: /kaggle/working/psl_sent_x_rehearsal).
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

REHEARSAL = False                           # True: the short CPU rehearsal; False: the runs of RUNS on GPU
RUNS = None                                 # None = all 18 runs; or a list of "PART:A:B" items
B_DATASET = "rumooz-psl-sent-b-data"
K_DATASET = "rumooz-psl-sent-k-data"
X_DATASET = "rumooz-psl-sent-x-data"
X_CODE_GLOB = "psl_sent_x_code*.bin"
MANIFEST = "x_manifest.json"
K_PACK = "psl_sent_k_points_v1.npz"
B_PACK, B_PACK_SHA256 = "psl_sent_b_points_v1.npz", "3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"    # D1_ALL_seed0_8N/model.pt
P0_MODEL_SHA256 = "66b83df6d73d9f8db877c9ece9e5cece6a4f0353db760ed84ee5d298115ab9f2"   # P0_pre/model.pt
STEPS = {"x1": 27658, "x2": 3000}
BATCH, MAX_LEN, WORKERS, RETRIES = 32, 600, 2, 2
REHEARSAL_STEPS, REHEARSAL_BATCH, REHEARSAL_TEST_CLIPS = 20, 8, 40
REHEARSAL_RUNS = ["x1:p0:person255", "x1:p0:HFAD3", "x1:p0:ALL", "x2:P1:A"]
N_RUNS = 18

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

say(f"REHEARSAL {REHEARSAL}; RUNS {RUNS}; python {sys.version.split()[0]}, torch {torch.__version__}, "
    f"cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if not REHEARSAL and not torch.cuda.is_available():
    stop("NO GPU in this session (the grid needs one; turn the GPU accelerator on, or set REHEARSAL = True)")
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"NOTE: {torch.cuda.device_count()} GPU in this session; the runs go one after another on it (about twice "
        "as long)")

# ---- inputs
xz = [p for p in find_all(X_CODE_GLOB, X_DATASET)]
k_points = (find_all(K_PACK, K_DATASET) or [None])[0]
b_points = (find_all(B_PACK, B_DATASET) or [None])[0]
extra = (find_all(E_PACK, B_DATASET) or [None])[0]
d_model = by_sha(D_MODEL_SHA256, B_DATASET)
p0_model = by_sha(P0_MODEL_SHA256, X_DATASET)
say(f"inputs: stage-X code {xz[:1]}; stage-B pack {b_points}; extra pack {extra}; PakSign pack {k_points}; "
    f"D1_ALL_seed0_8N model {d_model}; P0_pre model {p0_model}")
if not (xz and k_points and b_points and extra and d_model and p0_model):
    stop("an input is missing (see the line above; the models are found by SHA-256: D1 "
         f"{D_MODEL_SHA256[:12]}..., P0_pre {P0_MODEL_SHA256[:12]}...)")
if len(xz) > 1:
    stop(f"more than one stage-X code archive found (refusing to choose): {xz}")
for p, want in ((b_points, B_PACK_SHA256), (extra, E_PACK_SHA256)):
    got = sha256(p)
    if got != want:
        stop(f"{p} has SHA-256 {got}, expected {want}")

code = os.path.join(W, "code")
if os.path.exists(code):
    shutil.rmtree(code)
with zipfile.ZipFile(xz[0]) as zf:
    zf.extractall(code)
    names = sorted(n for n in zf.namelist() if not n.endswith("/"))
man_path = os.path.join(code, MANIFEST)
if not os.path.isfile(man_path):
    stop(f"{MANIFEST} missing in {xz[0]}")
man = json.load(open(man_path, encoding="utf-8"))
bad = [p for p, h in man["files"].items() if not os.path.isfile(os.path.join(code, p))
       or sha256(os.path.join(code, p)) != h]
extra_files = sorted(set(names) - set(man["files"]) - {MANIFEST})
if bad or extra_files:
    stop(f"the code archive does not match its manifest: wrong or missing {bad}; not listed {extra_files}")
CFG_FILES = ["configs/psl_sent/k_splits.json", "configs/psl_sent/b_vocab.json", "configs/psl_sent/d_vocab.json",
             "configs/psl_sent/d_words.csv", "configs/psl_sent/d_signers.json", "configs/psl_sent/x_halves.json",
             "configs/psl_sent/cslr_glosses.csv", "configs/psl_sent/b_folds/b_sets.json",
             "configs/psl_sent/b_folds/b_test2.json", "configs/psl_sent/b_folds/b_test5.json"]
need = CFG_FILES + ["scripts/psl_sent/x_train_run.py", "scripts/psl_sent/x_run_grid.py",
                    "scripts/psl_sent/x_score_runs.py", "rumooz_ml/psl_sent/x_data.py", "scripts/psl_sent/k_train_run.py",
                    "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py", "rumooz_ml/psl_sent/w_data.py",
                    "rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/b_data.py",
                    "rumooz_ml/psl_sent/c_compose.py", "rumooz_ml/psl_sent/model.py"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archive: {missing}")
say(f"unpacked {len(names)} files of {xz[0]} -> {code}; manifest checked ({len(man['files'])} files)")

sys.path.insert(0, code)
from rumooz_ml.psl_sent.x_data import all_runs, check_spec  # noqa: E402

if len(all_runs()) != N_RUNS:
    stop(f"x_data.all_runs gives {len(all_runs())} runs, expected {N_RUNS}")


def items_with_steps(items, steps_of):
    out = []
    for it in items:
        part, x, y = it.split(":")
        try:
            check_spec(part, x, y)
        except ValueError as e:
            stop(f"run {it!r}: {e}")
        out.append(f"{part}:{x}:{y}:{steps_of(part)}")
    return out


py = sys.executable
out = os.path.join(W, "psl_sent_x_rehearsal" if REHEARSAL else "psl_sent_x_runs")
os.makedirs(out, exist_ok=True)
cfg = os.path.join(code, "configs", "psl_sent")
cmd = [py, "-I", os.path.join(code, "scripts", "psl_sent", "x_run_grid.py"),
       "--batch", str(REHEARSAL_BATCH if REHEARSAL else BATCH), "--max-len", str(MAX_LEN),
       "--points", b_points, "--extra", extra, "--k-points", k_points, "--k-splits", os.path.join(cfg, "k_splits.json"),
       "--vocab", os.path.join(cfg, "b_vocab.json"), "--d-vocab", os.path.join(cfg, "d_vocab.json"),
       "--words", os.path.join(cfg, "d_words.csv"), "--signers", os.path.join(cfg, "d_signers.json"),
       "--folds-dir", os.path.join(cfg, "b_folds"), "--halves-config", os.path.join(cfg, "x_halves.json"),
       "--p0-model", p0_model, "--d-model", d_model, "--workers-per-run", str(WORKERS), "--retries", str(RETRIES),
       "--out", out]
if REHEARSAL:
    cmd += ["--gpus", "0", "--log-every", "1", "--max-test-clips", str(REHEARSAL_TEST_CLIPS)]
    cmd += items_with_steps(REHEARSAL_RUNS, lambda part: REHEARSAL_STEPS)
elif RUNS is None:
    cmd += ["--all", "--x1-steps", str(STEPS["x1"]), "--x2-steps", str(STEPS["x2"])]
else:
    cmd += items_with_steps(RUNS, lambda part: STEPS[part])
say("GRID: " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")

# ---- scores beside the runs (repeated on the laptop from the downloaded folders)
sargs = ["--x1-steps", str(REHEARSAL_STEPS), "--x2-steps", str(REHEARSAL_STEPS)] if REHEARSAL else []
rc2 = subprocess.call([py, "-I", os.path.join(code, "scripts", "psl_sent", "x_score_runs.py"), "--runs", out,
                       "--out", out] + sargs, cwd=code)
saved = sorted(glob.glob(os.path.join(out, "*", "model.pt")))
say(f"model files: {[(os.path.basename(os.path.dirname(m)), os.path.getsize(m)) for m in saved]}")
if REHEARSAL:
    for m in saved:
        os.remove(m)
say(f"all done: grid rc={rc}, scoring rc={rc2}, {(time.time() - T0) / 3600:.2f} h")
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
