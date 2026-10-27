"""M7 on Kaggle: set up landmarks / checkpoints like scripts/kaggle_train.py, add the M7 data, run the M7 grid.

    python -u scripts/m7_kaggle_run.py [--config configs/experiments/m7_grid.yaml] [--workers 4]

Inputs (attached to the kernel, found under /kaggle/input at any depth):
  rumooz-psl-landmarks           dictionary + HFAD landmarks (merged and checked as kaggle_train.py does)
  rumooz-m7-data                 m7_include45.npz (scripts/m7_include_prep.py) and Hassan's clip landmarks (*.npz, flat)
  rumooz-m4-asl-pretrain output  asl_stgcn.ckpt (the M4 ASL-pretrained ST-GCN; installed as asl_stgcn/asl_stgcn.ckpt)
The OpenHands include_stgcn config / checkpoints are downloaded (internet on), as in every earlier kernel.

Hassan's npz files are copied into <merged landmarks>/hassan/ (the path configs/hassan_test_pairs.csv uses), the
INCLUDE file path is passed to the two INCLUDE conditions with --set. Output: /kaggle/working/results/m7_grid/.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rumooz_ml import kaggle_setup as ks  # noqa: E402

INCLUDE_FILE = "m7_include45.npz"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/m7_grid.yaml", help="relative to the code root")
    ap.add_argument("--workers", default="4")
    ap.add_argument("--input-root")
    ap.add_argument("--scratch")
    ap.add_argument("--out", help="results folder (default /kaggle/working/results)")
    ap.add_argument("--hard-stop-h", type=float, help="(informational) time the wrapper gives this step")
    a, rest = ap.parse_known_args(argv)
    t0 = time.time()
    input_root = ks.kaggle_input_root(a.input_root)
    scratch = ks.scratch_root(a.scratch)
    out = Path(a.out) if a.out else ks.kaggle_working_root(None) / "results"
    code_src = HERE.parent
    print(f"input {input_root} | scratch {scratch} | out {out} | code {code_src} | step budget {a.hard_stop_h} h",
          flush=True)
    try:
        lm_root = ks.prepare_landmarks(input_root, scratch / "landmarks")
        ck_root = ks.prepare_checkpoints(scratch / "models" / "openhands", names=["include_stgcn"],
                                         attached_roots=ks.find_attached_checkpoints(input_root))
        if ks.install_own_checkpoint(input_root, ck_root, "asl_stgcn") is None:
            raise ks.SetupError("asl_stgcn.ckpt not found: attach the rumooz-m4-asl-pretrain kernel output")
    except ks.SetupError as e:
        sys.exit(f"ERROR: {e}")
    hits = ks.find_files(input_root, INCLUDE_FILE)
    if not hits:
        sys.exit(f"ERROR: {INCLUDE_FILE} not found under {input_root}: attach the rumooz-m7-data dataset")
    m7 = hits[0].parent
    # Hassan clips -> <landmarks>/hassan/ (configs/hassan_test_pairs.csv: data/landmarks/hassan/<clip>.npz)
    with open(code_src / "configs" / "hassan_test_pairs.csv", newline="", encoding="utf-8") as f:
        names = [Path(r["npz_path"]).name for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]
    (lm_root / "hassan").mkdir(exist_ok=True)
    missing = []
    for n in names:
        src = m7 / n
        if not src.is_file():
            missing.append(n)
            continue
        shutil.copy2(src, lm_root / "hassan" / n)
    if missing:
        sys.exit(f"ERROR: {len(missing)} Hassan npz missing in {m7}: {missing[:5]}")
    print(f"m7 data {m7}: {INCLUDE_FILE} + {len(names)} Hassan clips -> {lm_root / 'hassan'}", flush=True)

    # /kaggle/input is read-only: work on a copy (OpenHands is imported from third_party/ in it), as kaggle_train.py
    code = scratch / "rumooz_code" / "rumooz"
    shutil.copytree(code_src, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    inc = str(m7 / INCLUDE_FILE)
    cmd = [sys.executable, "-u", str(code / "scripts" / "train_grid.py"), str(code / a.config), "--root", str(code),
           "--set", f"paths.landmarks_root={lm_root}", "--set", f"paths.models_root={ck_root}",
           "--set", f"paths.out_dir={out / Path(a.config).stem}",
           "--set", f"conditions.m7_inc_all.extra_train.path={inc}",
           "--set", f"conditions.m7_inc_run1.extra_train.path={inc}",
           "--workers", str(a.workers), *rest]
    print(f"setup {time.time() - t0:.0f} s\n" + " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    sys.exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
