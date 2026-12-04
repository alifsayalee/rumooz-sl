"""rumooz-psl-sent-p: stage P of docs/ml/PSL_SENTENCE_PLAN.md (Addendum 23) on ONE Kaggle GPU session: P0_pre (ASL + ISL
single signs from scratch), then P1_ALL_seed0_2N (arm D1 exactly as D1_ALL_seed0_2N, encoder from P0_pre), one after
the other on GPU 0 (a second GPU, if there is one, is not used).

STAGE "grid":          the two runs at 27,658 steps each, batch 32. Models and raw outputs are kept; scoring is done
                       on the laptop (d_score_runs.py reads P1 unchanged; p_score_runs.py applies the reading of P.3).
STAGE "cpu_rehearsal": no GPU. The same path with the 2-layer test model and REHEARSAL_STEPS steps of both runs, every
                       test decoded, with whatever GISLR / INCLUDE clips are attached (the GISLR probe pack is
                       enough), only to prove that the session, the files and the scripts work. Never scored; models
                       are dropped at the end.
A run is never retried once its model.pt exists; a run that stops before (exit code 3) is retried once. Every missing
input stops the session before anything starts.

Inputs under /kaggle/input:
  B_DATASET   (alifsayali/rumooz-psl-sent-b-data, as the stage-D driver takes it): psl_sent_b_code*.bin (code,
              lists, sentence lists, sign lists), psl_sent_b_points_v1.npz, psl_sent_d_extra_v1.npz
  P_DATASET   (alifsayali/rumooz-psl-sent-p-data): psl_sent_p_code*.bin (the stage-P files; only its p_* files and
              configs/psl_sent/p_outputs.json are laid over the B/D code) and psl_sent_p_include_v1.npz
  PREP_KERNEL (alifsayali/rumooz-psl-sent-p-gislr-prep, attached as a KERNEL source): its output
              psl_sent_p_gislr/psl_sent_p_gislr_v1.npz (cpu_rehearsal also accepts the probe output
              psl_sent_p_gislr_probe/psl_sent_p_gislr_v1.npz)
Outputs: /kaggle/working/psl_sent_p_runs/{P0_pre, P1_ALL_seed0_2N, logs/, grid_status.json}
         (rehearsal: /kaggle/working/psl_sent_p_rehearsal).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "grid"                                # "grid" or "cpu_rehearsal"
B_DATASET = "rumooz-psl-sent-b-data"
P_DATASET = "rumooz-psl-sent-p-data"
PREP_KERNEL = "rumooz-psl-sent-p-gislr-prep"
INCLUDE_PACK = "psl_sent_p_include_v1.npz"
GISLR_PACK = "psl_sent_p_gislr_v1.npz"
N = 13829
STEPS = 2 * N                                 # 27,658 for both runs (P.2)
POOL_DIR = "configs/psl_sent/c_pools"
D_POOL_DIR = "configs/psl_sent/d_pools"
POOL_FILES = [f"{POOL_DIR}/b_pool_seed0.json.gz"] + [f"{D_POOL_DIR}/b_pool_seed{s}.json.gz" for s in (2, 3, 4)]
N_SENTENCES = 500000
PIECES = "data/manifests/psl_c_pieces.csv"
BATCH, MAX_LEN, WORKERS = 32, 600, 2
REHEARSAL = STAGE == "cpu_rehearsal"
REHEARSAL_STEPS = 10
RETRIES = 1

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


import torch  # noqa: E402

say(f"stage {STAGE}; python {sys.version.split()[0]}, torch {torch.__version__}, cuda {torch.cuda.is_available()}, "
    f"gpus {torch.cuda.device_count()}, cpus {os.cpu_count()}")
if STAGE not in ("grid", "cpu_rehearsal"):
    stop(f"unknown STAGE {STAGE!r}")
if not REHEARSAL and not torch.cuda.is_available():
    stop("NO GPU in this session (STAGE grid needs one; turn the GPU on, or set STAGE = 'cpu_rehearsal')")
if not REHEARSAL and torch.cuda.device_count() > 1:
    say(f"NOTE: {torch.cuda.device_count()} GPUs; both runs go one after the other on GPU 0")

# ---- inputs
bz = find_all("psl_sent_b_code*.bin", B_DATASET)
pz = find_all("psl_sent_p_code*.bin", P_DATASET)
points = (find_all("psl_sent_b_points_v1.npz", B_DATASET) or [None])[0]
extra = (find_all("psl_sent_d_extra_v1.npz", B_DATASET) or [None])[0]
include = (find_all(INCLUDE_PACK, P_DATASET) or [None])[0]
gislr_all = find_all(GISLR_PACK, PREP_KERNEL)
gislr_full = [g for g in gislr_all if "/psl_sent_p_gislr/" in g]
gislr = (gislr_full or (gislr_all if REHEARSAL else []) or [None])[0]
say(f"inputs: B/D code {bz[:1]}; P code {pz[:1]}; points {points}; extra {extra}; INCLUDE {include}; GISLR {gislr} "
    f"(all GISLR packs found: {gislr_all})")
if not bz or not pz or not points or not extra or not include:
    stop("an input is missing (see the line above)")
if not gislr and not REHEARSAL:
    stop(f"the GISLR pack {GISLR_PACK} (output folder psl_sent_p_gislr of kernel {PREP_KERNEL}) is not attached")
if not gislr:
    say("NOTE: rehearsal without GISLR clips (INCLUDE only)")

code = os.path.join(W, "code")
zipfile.ZipFile(bz[0]).extractall(code)
with zipfile.ZipFile(pz[0]) as zf:                     # only the stage-P files over the B/D code
    mine = [n for n in zf.namelist() if os.path.basename(n).startswith("p_")]
    clash = [n for n in mine if os.path.exists(os.path.join(code, n))
             and open(os.path.join(code, n), "rb").read() != zf.read(n)]
    if clash:
        stop(f"the B/D code archive holds OTHER versions of stage-P files (refusing to choose): {clash}")
    for n in mine:
        zf.extract(n, code)
need = ["configs/psl_sent/b_vocab.json", "configs/psl_sent/d_vocab.json", "configs/psl_sent/d_words.csv",
        "configs/psl_sent/d_signers.json", "configs/psl_sent/b_folds/b_sets.json", "configs/psl_sent/b_folds/b_test2.json",
        "configs/psl_sent/b_folds/b_test5.json", "configs/psl_sent/cslr_glosses.csv", "data/manifests/psl_word_table.csv",
        "data/raw/slt_parallel_texts/pk-sentence-mapping.json", PIECES, "scripts/psl_sent/d_train_run.py",
        "scripts/psl_sent/c_train_run.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/k_train_run.py",
        "scripts/psl_sent/b_sentence_pool.py", "rumooz_ml/psl_sent/d_compose.py", "rumooz_ml/psl_sent/k_data.py",
        "scripts/psl_sent/p_train_run.py", "rumooz_ml/psl_sent/p_data.py", "configs/psl_sent/p_outputs.json"] + POOL_FILES
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archives: {missing}")
say(f"code {bz[0]} + {len(mine)} stage-P files of {pz[0]} -> {code}")

py = sys.executable
out = os.path.join(W, "psl_sent_p_rehearsal" if REHEARSAL else "psl_sent_p_runs")
os.makedirs(os.path.join(out, "logs"), exist_ok=True)
steps = REHEARSAL_STEPS if REHEARSAL else STEPS
dev = ["--device", "cpu"] if REHEARSAL else ["--device", "cuda"]
env = dict(os.environ)
if not REHEARSAL:
    env["CUDA_VISIBLE_DEVICES"] = "0"
status_path = os.path.join(out, "grid_status.json")
status = json.load(open(status_path, encoding="utf-8")) if os.path.exists(status_path) else {}
script = os.path.join(code, "scripts", "psl_sent", "p_train_run.py")
pre_dir, psl_dir = os.path.join(out, "P0_pre"), os.path.join(out, "P1_ALL_seed0_2N")
packs = [p for p in (gislr, include) if p]

pre_cmd = [py, "-I", "-u", script, "--run", "pre", "--packs", *packs, "--steps", str(steps), "--batch", str(BATCH),
           "--max-len", str(MAX_LEN), "--workers", str(WORKERS), *dev,
           "--outputs", os.path.join(code, "configs", "psl_sent", "p_outputs.json"), "--out", pre_dir]
psl_cmd = [py, "-I", "-u", script, "--run", "psl", "--init", os.path.join(pre_dir, "model.pt"), "--steps", str(steps),
           "--name", "P1_ALL_seed0_2N", "--out", psl_dir,
           "--batch", str(BATCH), "--max-len", str(MAX_LEN), "--workers", str(WORKERS), *dev, "--points", points,
           "--extra", extra, "--pool-dir", os.path.join(code, POOL_DIR), "--d-pool-dir", os.path.join(code, D_POOL_DIR),
           "--n-sentences", str(N_SENTENCES), "--pieces", os.path.join(code, PIECES)]
if REHEARSAL:
    pre_cmd += ["--smoke-model", "--allow-missing-outputs", "--log-every", "1"]
    psl_cmd += ["--smoke-model", "--log-every", "1"]


def run(name, cmd, rdir):
    if os.path.exists(os.path.join(rdir, "done.json")):
        say(f"{name}: done.json found, skipped")
        status[name] = {"state": "done (skipped, found done.json)"}
        return 0
    attempts = []
    for k in range(1 + RETRIES):
        t0 = time.time()
        say(f"RUN {name} attempt {k + 1}: " + " ".join(cmd))
        with open(os.path.join(out, "logs", f"{name}.log"), "a", encoding="utf-8") as log:
            log.write(f"\n==== attempt {k + 1} {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
            log.flush()
            rc = subprocess.run(cmd, env=env, cwd=code, stdout=log, stderr=subprocess.STDOUT).returncode
        attempts.append({"rc": rc, "seconds": round(time.time() - t0, 1)})
        say(f"[end] {name} attempt {k + 1}: exit code {rc} after {(time.time() - t0) / 60:.1f} min")
        if rc in (0, 2, 4):
            break
        if os.path.exists(os.path.join(rdir, "model.pt")):
            say(f"[keep] {name}: failed after training, model.pt kept, no retry")
            break
    status[name] = {"state": "done" if os.path.exists(os.path.join(rdir, "done.json")) else
                    {4: "guard stop", 2: "REFUSED"}.get(attempts[-1]["rc"], "FAILED"), "attempts": attempts}
    with open(status_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(status, indent=1))
    return attempts[-1]["rc"]


rc_pre = run("P0_pre", pre_cmd, pre_dir)
for line in open(os.path.join(out, "logs", "P0_pre.log"), encoding="utf-8").read().splitlines()[-4:]:
    say("  P0_pre | " + line)
if not os.path.exists(os.path.join(pre_dir, "model.pt")):
    stop(f"P0_pre left no model.pt (exit code {rc_pre}); P1 not started")
if rc_pre != 0:
    say(f"NOTE: P0_pre exit code {rc_pre} AFTER its model was saved (the pre-check failed); P1 starts from model.pt")
rc_psl = run("P1_ALL_seed0_2N", psl_cmd, psl_dir)
for line in open(os.path.join(out, "logs", "P1_ALL_seed0_2N.log"), encoding="utf-8").read().splitlines()[-3:]:
    say("  P1 | " + line)
say(f"all done: P0_pre rc={rc_pre}, P1_ALL_seed0_2N rc={rc_psl}, {(time.time() - T0) / 3600:.2f} h")
if REHEARSAL:                                  # keep the logs and the small files, drop the models
    for m in glob.glob(os.path.join(out, "*", "model.pt")):
        os.remove(m)
shutil.rmtree(code, ignore_errors=True)
sys.exit(rc_psl)
