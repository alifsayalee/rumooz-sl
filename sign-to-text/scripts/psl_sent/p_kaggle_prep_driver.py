"""rumooz-psl-sent-p-gislr-prep: the GISLR part of stage P (docs/ml/PSL_SENTENCE_PLAN.md, Addendum 23) on a Kaggle CPU
session (script kernel, NO internet, NO GPU; numpy and pyarrow only).

STAGE "probe": about 1 % of train.csv (every 100th row) -> /kaggle/working/psl_sent_p_gislr_probe: speed (clips a
               second in one process and with WORKERS processes), counts, and the projected time and size of the
               whole set. The probe pack is a real (small) pack and can feed the GPU driver's cpu_rehearsal.
STAGE "all":   every row of train.csv (94,477) -> /kaggle/working/psl_sent_p_gislr/psl_sent_p_gislr_v1.npz
               (+ _manifest.json, .sha256). Chunks of CHUNK rows; a stopped session resumes from the chunks of an
               earlier version of this kernel when that version's output is attached (any folder named
               psl_sent_p_gislr/chunks under /kaggle/input).
This file is only the driver: every rule lives in scripts/psl_sent/p_pack_gislr.py of the code archive.

Inputs under /kaggle/input:
  GISLR       the public mirror GISLR_DATASET (carolineyyy/merged-islr-data: asl-signs/train.csv +
              train_landmark_files/; its merged_train.csv is NOT used) or the competition asl-signs; the folder
              holding train.csv and train_landmark_files/ is searched, the one inside GISLR_DATASET first.
  code        psl_sent_p_code*.bin of the private dataset P_DATASET (a zip under another name; Kaggle unpacks .zip).
"""
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile

STAGE = "probe"                          # "probe" or "all"
GISLR_DATASET = "merged-islr-data"       # carolineyyy/merged-islr-data (mirror of the asl-signs competition)
P_DATASET = "rumooz-psl-sent-p-data"     # alifsayali/rumooz-psl-sent-p-data: psl_sent_p_code.bin + the INCLUDE pack
CODE_GLOB = "psl_sent_p_code*.bin"
WORKERS = 4
CHUNK = 5000
PROBE_EVERY = 100
BUDGET_H = 8.5

T0 = time.time()
W = "/kaggle/working"
os.environ["PYTHONUNBUFFERED"] = "1"


def say(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def stop(msg):
    say("STOP: " + msg)
    sys.exit(3)


def first(hits, prefer):
    hits = sorted(hits)
    return ([h for h in hits if f"/{prefer}/" in h] + [h for h in hits if f"/{prefer}/" not in h] or [None])[0]


say(f"stage {STAGE}; python {sys.version.split()[0]}; cpus {os.cpu_count()}; workers {WORKERS}")
if STAGE not in ("probe", "all"):
    stop(f"unknown STAGE {STAGE!r}")

csvs = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)
        if os.path.isdir(os.path.join(os.path.dirname(p), "train_landmark_files"))]
gislr_csv = first(csvs, GISLR_DATASET)
z = first(glob.glob("/kaggle/input/**/" + CODE_GLOB, recursive=True), P_DATASET)
if not gislr_csv or not z:
    stop(f"an input is missing: GISLR train.csv + train_landmark_files {gislr_csv}; code archive {CODE_GLOB} {z}")
gislr_root = os.path.dirname(gislr_csv)
code = os.path.join(W, "code")
zipfile.ZipFile(z).extractall(code)
need = ["scripts/psl_sent/p_pack_gislr.py", "rumooz_ml/psl_sent/p_data.py", "rumooz_ml/psl_sent/b_packing.py",
        "rumooz_ml/asl_data.py", "configs/psl_sent/p_outputs.json"]
missing = [p for p in need if not os.path.isfile(os.path.join(code, p))]
if missing:
    stop(f"files missing in the code archive {z}: {missing}")
with open(gislr_csv, encoding="utf-8") as f:
    n_rows = sum(1 for _ in f) - 1
say(f"GISLR {gislr_root} ({n_rows} rows in train.csv); code {z} -> {code}")

probe = STAGE == "probe"
out = os.path.join(W, "psl_sent_p_gislr_probe" if probe else "psl_sent_p_gislr")
reuse = [] if probe else sorted(d for d in glob.glob("/kaggle/input/**/psl_sent_p_gislr/chunks", recursive=True)
                                if os.path.isdir(d))
cmd = [sys.executable, "-I", "-u", os.path.join(code, "scripts", "psl_sent", "p_pack_gislr.py"), "--data-root",
       gislr_root, "--out", out, "--workers", str(WORKERS), "--chunk-size", str(CHUNK), "--budget-h", str(BUDGET_H),
       "--outputs", os.path.join(code, "configs", "psl_sent", "p_outputs.json")]
if probe:
    cmd += ["--probe-every", str(PROBE_EVERY), "--chunk-size", "500"]
if reuse:
    cmd += ["--reuse", *reuse]
say("RUN " + " ".join(cmd))
rc = subprocess.call(cmd, cwd=code)
say(f"p_pack_gislr finished rc={rc} after {(time.time() - T0) / 3600:.2f} h")
for p in sorted(glob.glob(os.path.join(out, "*"))):
    say(f"  output {p} ({os.path.getsize(p) / 1e6:.1f} MB)" if os.path.isfile(p) else f"  output {p}/")
shutil.rmtree(code, ignore_errors=True)
if rc != 0:
    say("STOP: the preparation did not finish (rc above); finished chunks stay in the output for a later version")
sys.exit(rc)
