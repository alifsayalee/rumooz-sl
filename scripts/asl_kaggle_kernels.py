"""Write the two M4 Kaggle kernel folders (notebook + kernel-metadata.json) under kaggle_upload/ (git-ignored):

    kaggle_upload/kernel_m4_asl_pretrain/   rumooz-m4-asl-pretrain: GISLR + rumooz-code -> scripts/asl_pretrain.py
    kaggle_upload/kernel_m4_grid/           rumooz-m4-grid: pilot + grid (STAGE "all") for asl_stgcn and stgcn_scratch,
                                            with the pretrain kernel's output attached (kernel_sources)

    .venv\\Scripts\\python scripts\\asl_kaggle_kernels.py [--user alifsayali] [--gislr carolineyyy/merged-islr-data]
    .venv\\Scripts\\kaggle.exe kernels push -p D:\\rumooz\\kaggle_upload\\kernel_m4_asl_pretrain
    .venv\\Scripts\\kaggle.exe kernels push -p D:\\rumooz\\kaggle_upload\\kernel_m4_grid      (after the pretrain run)

Both kernels are private, GPU, Internet ON (omegaconf from pip; the grid kernel downloads the OpenHands
checkpoints, the pretrain kernel only include_stgcn for its config.yaml).
GISLR source: the competition `asl-signs` needs its rules accepted by the account owner; until then the
faithful public mirror `carolineyyy/merged-islr-data` is used (its asl-signs/ folder holds the original
train.csv, byte-identical in size, and train_landmark_files/; extra non-GISLR files there are never read,
because only the rows of train.csv are loaded). With the rules accepted, pass --competition instead.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload"

FIND_CODE = '''import glob, os, zipfile
# no recursive glob over /kaggle/input: the GISLR input has more than 100k files
LEVELS = ("", "*/", "*/*/", "*/*/*/")
hits = sorted(h for d in LEVELS for e in ("", "*/")
              for h in glob.glob(f"/kaggle/input/{{d}}rumooz-code/{{e}}scripts/{script}"))
if not hits:   # Kaggle kept the code dataset as a zip: unpack it
    zips = sorted(z for d in LEVELS for z in glob.glob(f"/kaggle/input/{{d}}rumooz-code*/*.zip")
                  + glob.glob(f"/kaggle/input/{{d}}rumooz-code*.zip"))
    assert zips, "attach the rumooz-code dataset"
    zipfile.ZipFile(zips[0]).extractall("/kaggle/tmp/code_unzipped")
    hits = ["/kaggle/tmp/code_unzipped/scripts/{script}"]
SCRIPT = hits[0]
print("script", SCRIPT)
'''

SETUP = '''import importlib.util, subprocess, sys
need = [pkg for mod, pkg in {"omegaconf": "omegaconf", "yaml": "pyyaml", "pyarrow": "pyarrow"}.items()
        if importlib.util.find_spec(mod) is None]
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
import torch
print("pip installed", need or "nothing", "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
'''


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def notebook(cells: list[dict]) -> dict:
    return {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4, "cells": cells}


def write(folder: Path, meta: dict, nb: dict, code_file: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / code_file).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", folder)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="alifsayali")
    ap.add_argument("--gislr", default="carolineyyy/merged-islr-data", help="GISLR mirror dataset (owner/slug)")
    ap.add_argument("--competition", action="store_true", help="attach the asl-signs competition instead of the mirror")
    ap.add_argument("--pretrain-args", default="--max-missing 500", help="extra flags for asl_pretrain.py")
    ap.add_argument("--split-prep", action="store_true",
                    help="two kernels: a CPU kernel rumooz-m4-asl-prep reads the parquets (no GPU quota) and saves "
                         "asl_prepared.npz; the GPU pretrain kernel attaches its output and trains from it")
    a = ap.parse_args()
    u = a.user
    gislr_sources = dict(dataset_sources=[] if a.competition else [a.gislr],
                         competition_sources=["asl-signs"] if a.competition else [])

    prep_slug = "rumooz-m4-asl-prep"
    if a.split_prep:
        nb = notebook([
            cell("# Rumooz M4 (d): GISLR parquets -> prepared ST-GCN input (CPU only)\n\n"
                 "Reads every train.csv sequence once (scripts/asl_pretrain.py --prep-only) and saves "
                 "`/kaggle/working/asl_prepared.npz` for the GPU kernel rumooz-m4-asl-pretrain.", "markdown"),
            cell(SETUP),
            cell(FIND_CODE.format(script="asl_pretrain.py") +
                 f'!python -u {{SCRIPT}} --out /kaggle/working/asl_prep --prep-only '
                 f'--save-prepared /kaggle/working/asl_prepared.npz {a.pretrain_args}\n'),
        ])
        meta = {"id": f"{u}/{prep_slug}", "title": prep_slug, "code_file": "asl_prep.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [f"{u}/rumooz-code"] + gislr_sources["dataset_sources"],
                "competition_sources": gislr_sources["competition_sources"], "kernel_sources": []}
        write(OUT / "kernel_m4_asl_prep", meta, nb, "asl_prep.ipynb")

    pre_slug = "rumooz-m4-asl-pretrain"
    nb = notebook([
        cell("# Rumooz M4 (d): ST-GCN pretrained on ASL (GISLR)\n\n"
             "OpenHands ST-GCN (include_stgcn architecture) trained from scratch on Google's Isolated Sign Language "
             "Recognition data (asl-signs, 250 signs, 21 signers, CC BY 4.0), signer-independent validation. "
             "Output: `/kaggle/working/asl_pretrain/asl_stgcn/asl_stgcn.ckpt` (+ config.yaml), history, curves, "
             "summary. See scripts/asl_pretrain.py and docs/ml/M4_asl_pretraining.md.", "markdown"),
        cell(SETUP),
        cell(FIND_CODE.format(script="asl_pretrain.py") +
             f'!python -u {{SCRIPT}} --out /kaggle/working/asl_pretrain '
             f'{"--prepared auto" if a.split_prep else a.pretrain_args}\n'),
        cell('import os\np = "/kaggle/working/asl_pretrain/summary.md"\n'
             'print(open(p).read() if os.path.exists(p) else "no summary: see the log above")\n'
             '!ls -la /kaggle/working/asl_pretrain /kaggle/working/asl_pretrain/asl_stgcn\n'),
    ])
    meta = {"id": f"{u}/{pre_slug}", "title": pre_slug, "code_file": "asl_pretrain.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{u}/rumooz-code"] + ([] if a.split_prep else gislr_sources["dataset_sources"]),
            "competition_sources": [] if a.split_prep else gislr_sources["competition_sources"],
            "kernel_sources": [f"{u}/{prep_slug}"] if a.split_prep else []}
    write(OUT / "kernel_m4_asl_pretrain", meta, nb, "asl_pretrain.ipynb")

    grid_slug = "rumooz-m4-grid"
    nb = notebook([
        cell("# Rumooz M4 (d): asl_stgcn fine-tuning, pilot -> epoch selection -> HFAD grid (one session)\n\n"
             "Same protocol as M3 (configs/experiments/m4_pilot.yaml / m4_grid.yaml = m3 settings with only "
             "`asl_stgcn` and the in-run reference `stgcn_scratch`). The ASL checkpoint comes from the attached "
             f"`{pre_slug}` output and is installed as `<models>/asl_stgcn/asl_stgcn.ckpt` by kaggle_train.py.",
             "markdown"),
        cell(SETUP),
        cell('STAGE = "all"\nBUDGETS = [30, 100, 200]\n' + FIND_CODE.format(script="kaggle_train.py") +
             'BUDGET_ARGS = " ".join(map(str, BUDGETS))\n'
             '!python -u {SCRIPT} --stage {STAGE} --budgets {BUDGET_ARGS} --own-checkpoint asl_stgcn --tag m4 '
             '--pilot-config configs/experiments/m4_pilot.yaml --grid-config configs/experiments/m4_grid.yaml\n'),
        cell('import os\nout = "/kaggle/working/results"\nfor name in ("m4_summary.md", "m4_pilot_summary.md"):\n'
             '    p = os.path.join(out, name)\n    if os.path.exists(p):\n        print(open(p, encoding="utf-8").read())\n'
             '        break\nelse:\n    print("no summary: see the log above")\n!ls -la /kaggle/working /kaggle/working/results\n'),
    ])
    meta = {"id": f"{u}/{grid_slug}", "title": grid_slug, "code_file": "kaggle_train.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{u}/rumooz-code", f"{u}/rumooz-psl-landmarks"], "competition_sources": [],
            "kernel_sources": [f"{u}/{pre_slug}"]}
    write(OUT / "kernel_m4_grid", meta, nb, "kaggle_train.ipynb")


if __name__ == "__main__":
    main()
