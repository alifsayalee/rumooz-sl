"""FDMSE plan fine-tuning on Kaggle (docs/ml/FDMSE_PRETRAIN_PLAN.md §4): set up landmarks and the pretrained
checkpoints like scripts/paksign_kaggle_run.py, add the PakSign and Hassan clips, run configs/experiments/fdmse/fdmse_grid.yaml.

    python -u scripts/fdmse_kaggle_run.py [--config configs/experiments/fdmse/fdmse_grid.yaml] [--workers 4]

Inputs (attached to the kernel, found under /kaggle/input at any depth):
  rumooz-psl-landmarks        dictionary + HFAD landmarks (merged and checked as kaggle_train.py does)
  rumooz-paksign-data         flat: the 273 PakSign test clips, Hassan's 41 clip npz and the marker csv
  checkpoints                 one <name>.ckpt for each name in CHECKPOINTS (kernel outputs or a private dataset);
                              kaggle_setup.install_own_checkpoint refuses two different files with one name
Output: /kaggle/working/results/fdmse_grid/.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rumooz_ml import kaggle_setup as ks  # noqa: E402
from scripts.paksign_kaggle_run import MARKER, copy_listed  # noqa: E402

CHECKPOINTS = ("joint_stgcn", "j_s1_stgcn", "j2_stgcn", "j2_s1_stgcn", "a120_stgcn", "asl_stgcn", "joint_noaug_stgcn")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/fdmse/fdmse_grid.yaml", help="relative to the code root")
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
        missing = [n for n in CHECKPOINTS if ks.install_own_checkpoint(input_root, ck_root, n) is None]
        if missing:
            raise ks.SetupError(f"checkpoints not found under {input_root}: {missing}")
    except ks.SetupError as e:
        sys.exit(f"ERROR: {e}")
    hits = ks.find_files(input_root, MARKER)
    if len(hits) != 1:
        sys.exit(f"ERROR: {len(hits)} {MARKER} under {input_root}: attach exactly one rumooz-paksign-data dataset")
    data = hits[0].parent

    def names(pairs_csv: str) -> list[str]:
        import csv

        with open(code_src / pairs_csv, newline="", encoding="utf-8") as f:
            return [Path(r["npz_path"]).name for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]

    copy_listed(data, lm_root / "paksign", names("configs/paksign_test.csv"), "PakSign")
    copy_listed(data, lm_root / "hassan", names("configs/hassan_test_pairs.csv"), "Hassan")

    # /kaggle/input is read-only: work on a copy (OpenHands is imported from third_party/ in it), as kaggle_train.py
    code = scratch / "rumooz_code" / "rumooz"
    shutil.copytree(code_src, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    cmd = [sys.executable, "-u", str(code / "scripts" / "train_grid.py"), str(code / a.config), "--root", str(code),
           "--set", f"paths.landmarks_root={lm_root}", "--set", f"paths.models_root={ck_root}",
           "--set", f"paths.out_dir={out / Path(a.config).stem}",
           "--workers", str(a.workers), *rest]
    print(f"setup {time.time() - t0:.0f} s\n" + " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    sys.exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
