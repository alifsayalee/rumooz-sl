"""rumooz-psl-sent-y2: stage Y2 of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 49: the second round of made-up signers) on ONE
Kaggle session (two GPUs: two runs at a time, one shared queue, the order of y2_data.all_runs or of RUNS).

REHEARSAL = False:  the runs of PART ('y21': the 36 Y2.1 runs of 3,000 steps; 'y22': the 2 Y2.2 runs of 27,658 steps;
                    None: both) or of RUNS, batch 32 (y2_run_grid.py), then y2_score_runs.py beside the runs (base lines
                    from round 1 and stage X are not here, so their readings are named missing and withheld; the real
                    scoring is done on the laptop from the downloaded folders). No run writes a model.pt.
REHEARSAL = True:   no GPU. REHEARSAL_STEPS steps, batch REHEARSAL_BATCH, of REHEARSAL_RUNS (one run of every Y2.1 arm, both
                    cuts and all three seeds among them, --max-test-clips REHEARSAL_TEST_CLIPS_Y21 per kind; and both Y2.2
                    runs with ALL their training data loaded and their statistics computed, --max-test-clips
                    REHEARSAL_TEST_CLIPS_Y22 per test set), then the scorer as far as it can go. Never scored.
RUNS: None = the runs of PART; or a list of 'y21:ARM:CUT:SEED' / 'y22:ARM' items (steps added here) to split the work over
sessions. A run with done.json in the output folder is skipped; a run that stops with exit code 3 is retried (RETRIES).
Every missing input, or an input with the wrong SHA-256, stops the session before anything starts.

Inputs under /kaggle/input (only those that the session's runs need are looked for):
  B_DATASET  (alifsayali/rumooz-psl-sent-b-data): psl_sent_d_extra_v1.npz (always) and psl_sent_b_points_v1.npz (Y2.2);
             both checked by SHA-256
  K_DATASET  (alifsayali/rumooz-psl-sent-k-data): psl_sent_k_points_v1.npz (Y2.2; checked against the splits file by
             k_train_run.check_inputs in every Y2.2 run)
  W_DATASET  (alifsayali/rumooz-psl-sent-w-data): C1_ALL_seed0's model (Y2.1; found by its SHA-256)
  X_DATASET  (alifsayali/rumooz-psl-sent-x-data): P0_pre's model (Y2.2; P0_pre_model.bin, found by its SHA-256)
  Y2_DATASET (alifsayali/rumooz-psl-sent-y2-data): psl_sent_y2_code*.bin, the stage-Y2 code archive (every file the
             runs need, the frozen stage-Y and stage-X files byte for byte, y2_manifest.json with the SHA-256 of every
             file, checked here after unpacking)
Outputs: /kaggle/working/psl_sent_y2_runs (rehearsal: /kaggle/working/psl_sent_y2_rehearsal).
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

REHEARSAL = False                           # True: the short CPU rehearsal; False: the runs of PART on GPU
PART = None                                 # 'y21' or 'y22' (GPU kernels); None = both
RUNS = None                                 # None = the runs of PART; or a list of "y21:ARM:CUT:SEED" / "y22:ARM" items
B_DATASET = "rumooz-psl-sent-b-data"
K_DATASET = "rumooz-psl-sent-k-data"
W_DATASET = "rumooz-psl-sent-w-data"
X_DATASET = "rumooz-psl-sent-x-data"
Y2_DATASET = "rumooz-psl-sent-y2-data"
Y2_CODE_GLOB = "psl_sent_y2_code*.bin"
MANIFEST = "y2_manifest.json"
K_PACK = "psl_sent_k_points_v1.npz"
B_PACK, B_PACK_SHA256 = "psl_sent_b_points_v1.npz", "3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5"
E_PACK, E_PACK_SHA256 = "psl_sent_d_extra_v1.npz", "c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba"
C1_MODEL_SHA256 = "121521d18f7dd1257ae983a8c18dfe491b4f7f940348f583d26b9fa72a35c855"   # C1_ALL_seed0/model.pt
P0_MODEL_SHA256 = "66b83df6d73d9f8db877c9ece9e5cece6a4f0353db760ed84ee5d298115ab9f2"   # P0_pre/model.pt
STEPS = {"y21": 3000, "y22": 27658}
BATCH, MAX_LEN, WORKERS, RETRIES = 32, 600, 2, 2
REHEARSAL_STEPS, REHEARSAL_BATCH, REHEARSAL_TEST_CLIPS_Y21, REHEARSAL_TEST_CLIPS_Y22 = 20, 8, 10, 40
REHEARSAL_RUNS = ["y21:path_s05:A:0", "y21:path_s20:B:1", "y21:path_q25:A:2", "y21:path_q75:B:0", "y21:mix:A:1",
                  "y21:path_noise:B:2", "y22:path", "y22:noise"]
N_RUNS = {"y21": 36, "y22": 2}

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


if PART not in (None, "y21", "y22"):
    stop(f"PART {PART!r} is not 'y21', 'y22' or None")

import torch  # noqa: E402

say(f"REHEARSAL {REHEARSAL}; PART {PART}; RUNS {RUNS}; python {sys.version.split()[0]}, torch {torch.__version__}, "
    f"cuda {torch.cuda.is_available()}, gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if not REHEARSAL and not torch.cuda.is_available():
    stop("NO GPU in this session (the grid needs one; turn the GPU accelerator on, or set REHEARSAL = True)")
if not REHEARSAL and torch.cuda.device_count() < 2:
    say(f"NOTE: {torch.cuda.device_count()} GPU in this session; the runs go one after another on it (about twice "
        "as long)")

# ---- which parts this session runs
if REHEARSAL:
    items = list(REHEARSAL_RUNS)
elif RUNS is not None:
    items = list(RUNS)
else:
    items = None
parts = sorted({it.split(":")[0] for it in items}) if items is not None else ([PART] if PART else ["y21", "y22"])
if any(p not in ("y21", "y22") for p in parts):
    stop(f"a run of an unknown part in {items}")
if PART and any(p != PART for p in parts):
    stop(f"RUNS {items} hold runs of another part than PART {PART}")
need21, need22 = "y21" in parts, "y22" in parts

# ---- inputs
yz = find_all(Y2_CODE_GLOB, Y2_DATASET)
extra = (find_all(E_PACK, B_DATASET) or [None])[0]
c1_model = by_sha(C1_MODEL_SHA256, W_DATASET) if need21 else "-"
b_points = (find_all(B_PACK, B_DATASET) or [None])[0] if need22 else "-"
k_points = (find_all(K_PACK, K_DATASET) or [None])[0] if need22 else "-"
p0_model = by_sha(P0_MODEL_SHA256, X_DATASET) if need22 else "-"
say(f"inputs (parts {parts}): stage-Y2 code {yz[:1]}; extra pack {extra}; C1_ALL_seed0 model {c1_model}; stage-B pack "
    f"{b_points}; PakSign pack {k_points}; P0_pre model {p0_model}")
if not (yz and extra and c1_model and b_points and k_points and p0_model):
    stop("an input is missing (see the line above; the models are found by SHA-256: C1 "
         f"{C1_MODEL_SHA256[:12]}..., P0_pre {P0_MODEL_SHA256[:12]}...)")
if len(yz) > 1:
    stop(f"more than one stage-Y2 code archive found (refusing to choose): {yz}")
for p, want in ((extra, E_PACK_SHA256), (b_points, B_PACK_SHA256)):
    if p == "-":
        continue
    got = sha256(p)
    if got != want:
        stop(f"{p} has SHA-256 {got}, expected {want}")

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
CFG_FILES = ["configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv", "configs/psl_sent/y_cut.json",
             "configs/psl_sent/k_splits.json", "configs/psl_sent/b_vocab.json", "configs/psl_sent/d_vocab.json",
             "configs/psl_sent/cslr_glosses.csv", "configs/psl_sent/b_folds/b_sets.json",
             "configs/psl_sent/b_folds/b_test2.json", "configs/psl_sent/b_folds/b_test5.json"]
need = CFG_FILES + ["scripts/psl_sent/y2_train_run.py", "scripts/psl_sent/y2_run_grid.py",
                    "scripts/psl_sent/y2_score_runs.py", "rumooz_ml/psl_sent/y2_data.py", "rumooz_ml/psl_sent/y_data.py",
                    "rumooz_ml/psl_sent/x_data.py", "scripts/psl_sent/y_train_run.py", "scripts/psl_sent/x_train_run.py",
                    "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
                    "rumooz_ml/psl_sent/w_data.py", "rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/d_data.py",
                    "rumooz_ml/psl_sent/b_data.py", "rumooz_ml/psl_sent/c_compose.py", "rumooz_ml/psl_sent/model.py"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archive: {missing}")
say(f"unpacked {len(names)} files of {yz[0]} -> {code}; manifest checked ({len(man['files'])} files)")

sys.path.insert(0, code)
from rumooz_ml.psl_sent.y2_data import all_runs, check_spec  # noqa: E402

for p_, n_ in N_RUNS.items():
    if len(all_runs(part=p_)) != n_:
        stop(f"y2_data.all_runs gives {len(all_runs(part=p_))} {p_} runs, expected {n_}")


def items_with_steps(its, steps_of):
    out_ = []
    for it in its:
        f = it.split(":")
        try:
            if f[0] == "y21" and len(f) == 4:
                check_spec("y21", f[1], f[2], f[3])
            elif f[0] == "y22" and len(f) == 2:
                check_spec("y22", f[1])
            else:
                raise ValueError("expected y21:ARM:CUT:SEED or y22:ARM")
        except ValueError as e:
            stop(f"run {it!r}: {e}")
        out_.append(f"{it}:{steps_of(f[0])}")
    return out_


py = sys.executable
out = os.path.join(W, "psl_sent_y2_rehearsal" if REHEARSAL else "psl_sent_y2_runs")
os.makedirs(out, exist_ok=True)
cfg = os.path.join(code, "configs", "psl_sent")
base_cmd = [py, "-I", os.path.join(code, "scripts", "psl_sent", "y2_run_grid.py"),
            "--batch", str(REHEARSAL_BATCH if REHEARSAL else BATCH), "--max-len", str(MAX_LEN), "--extra", extra,
            "--signers", os.path.join(cfg, "d_signers.json"), "--words", os.path.join(cfg, "d_words.csv"),
            "--cut-config", os.path.join(cfg, "y_cut.json"), "--k-splits", os.path.join(cfg, "k_splits.json"),
            "--vocab", os.path.join(cfg, "b_vocab.json"), "--d-vocab", os.path.join(cfg, "d_vocab.json"),
            "--folds-dir", os.path.join(cfg, "b_folds"), "--workers-per-run", str(WORKERS),
            "--retries", str(RETRIES), "--out", out]
if need21:
    base_cmd += ["--c1-model", c1_model]
if need22:
    base_cmd += ["--points", b_points, "--k-points", k_points, "--p0-model", p0_model]
rcs = []
if REHEARSAL:
    # the two parts have different test-clip limits: one grid call per part
    for p_, ntest in (("y21", REHEARSAL_TEST_CLIPS_Y21), ("y22", REHEARSAL_TEST_CLIPS_Y22)):
        its = [it for it in REHEARSAL_RUNS if it.startswith(p_ + ":")]
        cmd = base_cmd + ["--gpus", "0", "--log-every", "1", "--max-test-clips", str(ntest)]
        cmd += items_with_steps(its, lambda part: REHEARSAL_STEPS)
        say("GRID: " + " ".join(cmd))
        rcs.append(subprocess.call(cmd, cwd=code))
elif RUNS is None:
    cmd = base_cmd + (["--part", PART] if PART else ["--all"])
    cmd += ["--y21-steps", str(STEPS["y21"]), "--y22-steps", str(STEPS["y22"])]
    say("GRID: " + " ".join(cmd))
    rcs.append(subprocess.call(cmd, cwd=code))
else:
    cmd = base_cmd + items_with_steps(RUNS, lambda part: STEPS[part])
    say("GRID: " + " ".join(cmd))
    rcs.append(subprocess.call(cmd, cwd=code))
rc = max(rcs) if rcs else 2
say(f"grid finished rc={rc} ({rcs}) after {(time.time() - T0) / 3600:.2f} h")

# ---- scores beside the runs (repeated on the laptop from the downloaded folders, with the base lines)
sargs = ["--steps", str(REHEARSAL_STEPS), "--big-steps", str(REHEARSAL_STEPS)] if REHEARSAL else []
rc2 = subprocess.call([py, "-I", os.path.join(code, "scripts", "psl_sent", "y2_score_runs.py"), "--runs", out,
                       "--big-runs", out, "--out", out] + sargs, cwd=code)
saved = sorted(glob.glob(os.path.join(out, "*", "model.pt")))
say(f"model files (none expected): {[(os.path.basename(os.path.dirname(m)), os.path.getsize(m)) for m in saved]}")
for m in saved:
    os.remove(m)
say(f"all done: grid rc={rc}, scoring rc={rc2}, {(time.time() - T0) / 3600:.2f} h")
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc)
