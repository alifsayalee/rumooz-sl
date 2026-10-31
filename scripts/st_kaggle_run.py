"""Spreadthesign plan fine-tuning on Kaggle (docs/ml/SPREADTHESIGN_FT_PLAN.md §4, §7.5): set up landmarks and the
product checkpoint like scripts/fdmse_kaggle_run.py, add the PakSign and Hassan test clips and the 97 used
Spreadthesign clips, run configs/experiments/st/st_grid.yaml.

    python -u scripts/st_kaggle_run.py [--config configs/experiments/st/st_grid.yaml] [--workers 4]

Inputs (attached to the kernel, found under /kaggle/input at any depth):
  rumooz-psl-landmarks        dictionary + HFAD landmarks (merged and checked as kaggle_train.py does)
  rumooz-paksign-data         flat: the 273 PakSign test clips, Hassan's 41 clip npz and the marker csv
  rumooz-st-data              flat: the 97 used Spreadthesign clip npz (points only) + st_clips_used.csv (marker:
                              one row per clip with its sha256), built by scripts/st_kaggle_kernels.py; private
  checkpoint                  <name>.ckpt of the grid's checkpoint (joint_stgcn = J, or j2_stgcn = J2), a kernel
                              output or a private dataset; kaggle_setup.install_own_checkpoint refuses two different files
The ST clips are placed under <landmarks_root>/spreadthesign/clips/ (the lists' npz_path); the run stops if one is
missing or differs from the marker's sha256 (and extra_train.py stops on any missing list clip).
Output: /kaggle/working/results/st_grid/.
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
from scripts.paksign_kaggle_run import MARKER, copy_listed  # noqa: E402

ST_MARKER = "st_clips_used.csv"   # word_id, english_label, npz, sha256, ... next to the ST npz files in the data dataset
ST_DIR = "spreadthesign/clips"


def grid_checkpoint(config: Path) -> str:
    """The one checkpoint name (<name>/<name>.ckpt) every condition of the grid uses."""
    import yaml

    g = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    ck = {c["ckpt"] for c in g["conditions"].values()}
    if len(ck) != 1:
        raise ks.SetupError(f"{config}: conditions use {len(ck)} checkpoints {sorted(ck)}, expected one")
    name = Path(next(iter(ck))).stem
    if next(iter(ck)) != f"{name}/{name}.ckpt":
        raise ks.SetupError(f"{config}: checkpoint {next(iter(ck))} is not <name>/<name>.ckpt")
    return name


def place_st_clips(input_root: Path, lm_root: Path, code_src: Path) -> int:
    """Copy the ST clips the lists use from the attached rumooz-st-data dataset to <lm_root>/spreadthesign/clips/,
    checking each against the marker's sha256. Returns the number of clips."""
    hits = ks.find_files(input_root, ST_MARKER)
    if len(hits) != 1:
        raise ks.SetupError(f"{len(hits)} {ST_MARKER} under {input_root}: attach exactly one rumooz-st-data dataset")
    src = hits[0].parent
    with open(hits[0], newline="", encoding="utf-8") as f:
        marker = {r["npz"]: r["sha256"] for r in csv.DictReader(f)}
    need = set()
    for lst in ("configs/st_train.csv", "configs/st_mix.csv"):
        with open(code_src / lst, newline="", encoding="utf-8") as f:
            need |= {Path(r["npz_path"]).name for r in csv.DictReader(f) if r["npz_path"].startswith(ST_DIR + "/")}
    if need - set(marker):
        raise ks.SetupError(f"{len(need - set(marker))} ST clips of the lists are not in {ST_MARKER}: "
                            f"{sorted(need - set(marker))[:5]}")
    names = sorted(need)
    copy_listed(src, lm_root / ST_DIR, names, "Spreadthesign")
    bad = [n for n in names if ks.sha256_file(lm_root / ST_DIR / n) != marker[n]]
    if bad:
        raise ks.SetupError(f"{len(bad)} ST clips differ from {ST_MARKER}'s sha256: {bad[:5]}")
    return len(names)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/st/st_grid.yaml", help="relative to the code root")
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
        ckpt = grid_checkpoint(code_src / a.config)
        lm_root = ks.prepare_landmarks(input_root, scratch / "landmarks")
        ck_root = ks.prepare_checkpoints(scratch / "models" / "openhands", names=["include_stgcn"],
                                         attached_roots=ks.find_attached_checkpoints(input_root))
        if ks.install_own_checkpoint(input_root, ck_root, ckpt) is None:
            raise ks.SetupError(f"checkpoint {ckpt}.ckpt not found under {input_root}")
        hits = ks.find_files(input_root, MARKER)
        if len(hits) != 1:
            raise ks.SetupError(f"{len(hits)} {MARKER} under {input_root}: attach exactly one rumooz-paksign-data dataset")
        n_st = place_st_clips(input_root, lm_root, code_src)
    except ks.SetupError as e:
        sys.exit(f"ERROR: {e}")
    data = hits[0].parent

    def names(pairs_csv: str) -> list[str]:
        with open(code_src / pairs_csv, newline="", encoding="utf-8") as f:
            return [Path(r["npz_path"]).name for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]

    copy_listed(data, lm_root / "paksign", names("configs/paksign_test.csv"), "PakSign")
    copy_listed(data, lm_root / "hassan", names("configs/hassan_test_pairs.csv"), "Hassan")
    print(f"checkpoint {ckpt}; {n_st} Spreadthesign clips", flush=True)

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
