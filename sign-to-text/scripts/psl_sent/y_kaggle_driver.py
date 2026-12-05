"""rumooz-psl-sent-y: stage Y of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 41: can made-up signers stand in for real
ones?) on ONE Kaggle session (two GPUs: two runs at a time, one shared queue, the order of y_data.all_runs or of RUNS).

REHEARSAL = False:  the runs of RUNS (None = all 48: 8 arms x 2 cuts x 3 seeds, 3,000 steps each), batch 32
                    (y_run_grid.py), then y_score_runs.py beside the runs (missing runs are named and every mean that
                    needs them is withheld; the real scoring is done on the laptop from the downloaded folders). No run
                    writes a model.pt.
REHEARSAL = True:   no GPU. REHEARSAL_STEPS steps, batch REHEARSAL_BATCH, --max-test-clips REHEARSAL_TEST_CLIPS (per kind:
                    poor, rich), of REHEARSAL_RUNS (one run of every arm, both cuts and all three seeds among them: every
                    code path, with ALL the run's training data loaded and its statistics computed), then the scorer as
                    far as it can go. Never scored.
RUNS: None = all 48; or a list of 'ARM:CUT:SEED' items (3,000 steps added here) to split the work over sessions, e.g.
["base:A:0", "path:A:0", "real2:A:0"]. A run with done.json in the output folder is skipped; a run that stops with exit
code 3 is retried (RETRIES). Every missing input stops the session before anything starts.

Inputs under /kaggle/input:
  B_DATASET (alifsayali/rumooz-psl-sent-b-data): psl_sent_d_extra_v1.npz (the W34 clips; checked by SHA-256)
  W_DATASET (alifsayali/rumooz-psl-sent-w-data): the model of C1_ALL_seed0 (C1_ALL_seed0_model.bin, found by its SHA-256)
  Y_DATASET (alifsayali/rumooz-psl-sent-y-data): psl_sent_y_code*.bin, the stage-Y code archive (every file the runs
            need, the frozen files byte for byte as in the stage-K and stage-W archives, y_manifest.json with the
            SHA-256 of every file, checked here after unpacking)
  (rumooz-psl-sent-k-data and rumooz-psl-sent-l-code are attached as for stage W but not read.)
Outputs: /kaggle/working/psl_sent_y_runs (rehearsal: /kaggle/working/psl_sent_y_rehearsal).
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
RUNS = None                                 # None = all 48 runs; or a list of "ARM:CUT:SEED" items
B_DATASET = "rumooz-psl-sent-b-data"
W_DATASET = "rumooz-psl-sent-w-data"
Y_DATASET = "rumooz-psl-sent-y-data"
Y_CODE_GLOB = "psl_sent_y_code*.bin"
MANIFEST = "y_manifest.json"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
C1_MODEL_SHA256 = "121521d18f7dd1257ae983a8c18dfe491b4f7f940348f583d26b9fa72a35c855"   # C1_ALL_seed0/model.pt
STEPS, BATCH, MAX_LEN, WORKERS, RETRIES = 3000, 32, 600, 2, 2
REHEARSAL_STEPS, REHEARSAL_BATCH, REHEARSAL_TEST_CLIPS = 20, 8, 10
REHEARSAL_RUNS = ["base:A:0", "offset:B:1", "shift:A:2", "path:B:0", "warp:A:1", "all:B:2", "noise:A:0", "real2:B:1"]
N_RUNS = 48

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
yz = find_all(Y_CODE_GLOB, Y_DATASET)
extra = (find_all(E_PACK, B_DATASET) or [None])[0]
c1_model = by_sha(C1_MODEL_SHA256, W_DATASET)
say(f"inputs: stage-Y code {yz[:1]}; extra pack {extra}; C1_ALL_seed0 model {c1_model}")
if not (yz and extra and c1_model):
    stop(f"an input is missing (see the line above; the model is found by SHA-256: C1 {C1_MODEL_SHA256[:12]}...)")
if len(yz) > 1:
    stop(f"more than one stage-Y code archive found (refusing to choose): {yz}")
got = sha256(extra)
if got != E_PACK_SHA256:
    stop(f"{extra} has SHA-256 {got}, expected {E_PACK_SHA256}")

code = os.path.join(W, "code")
if os.path.exists(code):
    shutil.rmtree(code)
with zipfile.ZipFile(yz[0]) as zf:
    zf.extractall(code)
    names = sorted(n for n in zf.namelist() if not n.endswith("/"))
man_path = os.path.join(code, MANIFEST)
if not os.path.isfile(man_path):
    stop(f"{MANIFEST} missing in {yz[0]}")
man = json.load(open(man_path, encoding="utf-8"))
bad = [p for p, h in man["files"].items() if not os.path.isfile(os.path.join(code, p))
       or sha256(os.path.join(code, p)) != h]
extra_files = sorted(set(names) - set(man["files"]) - {MANIFEST})
if bad or extra_files:
    stop(f"the code archive does not match its manifest: wrong or missing {bad}; not listed {extra_files}")
need = ["configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv", "configs/psl_sent/y_cut.json",
        "scripts/psl_sent/y_train_run.py", "scripts/psl_sent/y_run_grid.py", "scripts/psl_sent/y_score_runs.py",
        "rumooz_ml/psl_sent/y_data.py", "rumooz_ml/psl_sent/w_data.py", "scripts/psl_sent/k_train_run.py",
        "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py", "rumooz_ml/psl_sent/k_data.py",
        "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/b_data.py", "rumooz_ml/psl_sent/model.py"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archive: {missing}")
say(f"unpacked {len(names)} files of {yz[0]} -> {code}; manifest checked ({len(man['files'])} files)")

sys.path.insert(0, code)
from rumooz_ml.psl_sent.y_data import all_runs, check_spec  # noqa: E402

if len(all_runs()) != N_RUNS:
    stop(f"y_data.all_runs gives {len(all_runs())} runs, expected {N_RUNS}")


def items_with_steps(items, steps):
    out = []
    for it in items:
        arm, cut, seed = it.split(":")
        try:
            check_spec(arm, cut, seed)
        except ValueError as e:
            stop(f"run {it!r}: {e}")
        out.append(f"{arm}:{cut}:{seed}:{steps}")
    return out


py = sys.executable
out = os.path.join(W, "psl_sent_y_rehearsal" if REHEARSAL else "psl_sent_y_runs")
os.makedirs(out, exist_ok=True)
cfg = os.path.join(code, "configs", "psl_sent")
cmd = [py, "-I", os.path.join(code, "scripts", "psl_sent", "y_run_grid.py"),
       "--batch", str(REHEARSAL_BATCH if REHEARSAL else BATCH), "--max-len", str(MAX_LEN), "--extra", extra,
       "--signers", os.path.join(cfg, "d_signers.json"), "--words", os.path.join(cfg, "d_words.csv"),
       "--cut-config", os.path.join(cfg, "y_cut.json"), "--c1-model", c1_model,
       "--workers-per-run", str(WORKERS), "--retries", str(RETRIES), "--out", out]
if REHEARSAL:
    cmd += ["--gpus", "0", "--log-every", "1", "--max-test-clips", str(REHEARSAL_TEST_CLIPS)]
    cmd += items_with_steps(REHEARSAL_RUNS, REHEARSAL_STEPS)
elif RUNS is None:
    cmd += ["--all", "--steps", str(STEPS)]
else:
    cmd += items_with_steps(RUNS, STEPS)
say("GRID: " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"grid finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")

# ---- scores beside the runs (repeated on the laptop from the downloaded folders)
rc2 = subprocess.call([py, "-I", os.path.join(code, "scripts", "psl_sent", "y_score_runs.py"), "--runs", out,
                       "--out", out, "--steps", str(REHEARSAL_STEPS if REHEARSAL else STEPS)], cwd=code)
saved = sorted(glob.glob(os.path.join(out, "*", "model.pt")))
say(f"model files (none expected): {[(os.path.basename(os.path.dirname(m)), os.path.getsize(m)) for m in saved]}")
for m in saved:
    os.remove(m)
say(f"all done: grid rc={rc}, scoring rc={rc2}, {(time.time() - T0) / 3600:.2f} h")
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
