"""Write the M5 Kaggle kernel folders (notebook + kernel-metadata.json) under kaggle_upload/ (git-ignored):

    kaggle_upload/kernel_m5_pilot/        rumooz-m5-pilot: m5_pilot.yaml at budgets 200/400/600, seeds 0-1 (-> m5_selection.json)
    kaggle_upload/kernel_m5_grid/         rumooz-m5-grid: HFAD grid for include_dpc_{A,B,C} + stgcn_scratch_{A,B}
    kaggle_upload/kernel_m5_grid_slgcn/   rumooz-m5-grid-slgcn: HFAD grid for include_slgcn_{A,B,C}
                                          (both grid kernels read the pilot's output through kernel_sources)

    .venv\\Scripts\\python scripts\\m5_kaggle_kernels.py [--user alifsayali] [--grid-split dpc_scratch,slgcn | all]
    .venv\\Scripts\\kaggle.exe kernels push -p D:\\rumooz\\kaggle_upload\\kernel_m5_pilot
    .venv\\Scripts\\kaggle.exe kernels push -p D:\\rumooz\\kaggle_upload\\kernel_m5_grid          (after the pilot)
    .venv\\Scripts\\kaggle.exe kernels push -p D:\\rumooz\\kaggle_upload\\kernel_m5_grid_slgcn    (after that one)

All private, GPU (T4 x2: --workers auto = 4 worker processes, 2 per GPU), Internet ON (checkpoint download, omegaconf).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload"

FIND_CODE = '''import glob, os, zipfile
LEVELS = ("", "*/", "*/*/", "*/*/*/")
hits = sorted(h for d in LEVELS for e in ("", "*/")
              for h in glob.glob(f"/kaggle/input/{d}rumooz-code/{e}scripts/kaggle_train.py"))
if not hits:   # Kaggle kept the code dataset as a zip: unpack it
    zips = sorted(z for d in LEVELS for z in glob.glob(f"/kaggle/input/{d}rumooz-code*/*.zip")
                  + glob.glob(f"/kaggle/input/{d}rumooz-code*.zip"))
    assert zips, "attach the rumooz-code dataset"
    zipfile.ZipFile(zips[0]).extractall("/kaggle/tmp/code_unzipped")
    hits = ["/kaggle/tmp/code_unzipped/scripts/kaggle_train.py"]
SCRIPT = hits[0]
print("script", SCRIPT, "| code commit", open(os.path.join(os.path.dirname(os.path.dirname(SCRIPT)), "GIT_COMMIT")).read().strip()
      if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(SCRIPT)), "GIT_COMMIT")) else "")
'''

SETUP = '''import importlib.util, os, subprocess, sys
need = [pkg for mod, pkg in {"omegaconf": "omegaconf", "yaml": "pyyaml"}.items() if importlib.util.find_spec(mod) is None]
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
import torch
print("pip installed", need or "nothing", "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| GPUs", torch.cuda.device_count(), "| CPUs", os.cpu_count())
'''

SUMMARY = '''import os
out = "/kaggle/working/results"
for name in ("m5_summary.md", "m5_pilot_summary.md"):
    p = os.path.join(out, name)
    if os.path.exists(p):
        print(open(p, encoding="utf-8").read())
        break
else:
    print("no summary: see the log above")
!ls -la /kaggle/working /kaggle/working/results
'''

# Extra ablation after the main dpc grid (review request): include_dpc rung B with a bottom-crop range taken from
# the PSL training videos only (configs/experiments/m5_ablation_crop.yaml), 2-shot, seeds 0-2, at the pilot's budget
# for include_dpc_B -> /kaggle/working/results/m5_ablation_crop/
CROP_ABLATION = '''import glob, json
sel = sorted(glob.glob("/kaggle/working/results/m5_selection.json")) or \\
    sorted(glob.glob("/kaggle/input/**/m5_selection.json", recursive=True))
EPOCHS = json.load(open(sel[0]))["chosen_epochs"]["include_dpc_B"]
print("selection", sel[0], "-> include_dpc_Bgen epochs", EPOCHS)
!python -u {SCRIPT} --grid-only --config configs/experiments/m5_ablation_crop.yaml --workers WORKERS --set conditions.include_dpc_Bgen.train.epochs={EPOCHS}
!ls /kaggle/working/results/m5_ablation_crop | head -40
'''

CONFIGS = "--tag m5 --pilot-config configs/experiments/m5_pilot.yaml --grid-config configs/experiments/m5_grid.yaml"
GROUPS = {
    "dpc_scratch": ["include_dpc_A", "include_dpc_B", "include_dpc_C", "stgcn_scratch_A", "stgcn_scratch_B"],
    "slgcn": ["include_slgcn_A", "include_slgcn_B", "include_slgcn_C"],
}


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def notebook(cells: list[dict]) -> dict:
    return {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4, "cells": cells}


def write(folder: Path, meta: dict, nb: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / meta["code_file"]).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", folder)


def meta(user: str, slug: str, kernel_sources: list[str]) -> dict:
    return {"id": f"{user}/{slug}", "title": slug, "code_file": "kaggle_train.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/rumooz-code", f"{user}/rumooz-psl-landmarks"], "competition_sources": [],
            "kernel_sources": kernel_sources}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="alifsayali")
    ap.add_argument("--budgets", default="200 400 600")
    ap.add_argument("--pilot-seeds", default="0 1")
    ap.add_argument("--workers", default="auto")
    ap.add_argument("--grid-split", default="dpc_scratch,slgcn",
                    help="'dpc_scratch,slgcn' = two grid kernels; 'all' = one kernel with every condition")
    ap.add_argument("--dpc-conditions", default=",".join(GROUPS["dpc_scratch"]),
                    help="conditions of the rumooz-m5-grid kernel (comma-separated)")
    ap.add_argument("--dpc-shots", default="", help="shots of the rumooz-m5-grid kernel, e.g. '2' or '1 2' "
                    "(default: the config's: 1, 2, and 'all' for the C rungs)")
    ap.add_argument("--no-crop-ablation", action="store_true",
                    help="leave out the extra include_dpc_Bgen run (PSL-only crop range) after the dpc grid")
    a = ap.parse_args()
    u = a.user
    pilot = "rumooz-m5-pilot"
    nb = notebook([
        cell("# Rumooz M5 pilot: epoch budget per model x ladder rung (held-out dictionary take, never HFAD)\n\n"
             "configs/experiments/m5_pilot.yaml: include_dpc / include_slgcn rungs A (M3 + data fixes), B (+ augmentation), "
             "C (+ two-stage fine-tuning), stgcn_scratch A / B; 1-shot, budgets "
             f"{a.budgets}, seeds {a.pilot_seeds}. Output: results/m5_selection.json for the grid kernels.", "markdown"),
        cell(SETUP),
        cell(FIND_CODE + f'!python -u {{SCRIPT}} --stage pilot --budgets {a.budgets} --seeds {a.pilot_seeds} '
             f'--workers {a.workers} {CONFIGS}\n'),
        cell(SUMMARY),
    ])
    write(OUT / "kernel_m5_pilot", meta(u, pilot, []), nb)

    GROUPS["dpc_scratch"] = [c for c in a.dpc_conditions.split(",") if c]
    groups = {"all": GROUPS["dpc_scratch"] + GROUPS["slgcn"]} if a.grid_split == "all" else \
        {g: GROUPS[g] for g in a.grid_split.split(",")}
    for g, conds in groups.items():
        slug = "rumooz-m5-grid" if g in ("all", "dpc_scratch") else f"rumooz-m5-grid-{g}"
        folder = OUT / ("kernel_m5_grid" if slug == "rumooz-m5-grid" else f"kernel_m5_grid_{g}")
        nb = notebook([
            cell(f"# Rumooz M5 grid ({', '.join(conds)})\n\nHFAD test pairs, shots 1 / 2 (+ 'all' for the C rungs), "
                 "seeds 0-2, at the epoch budgets chosen by the rumooz-m5-pilot kernel (attached as kernel output; "
                 "kaggle_pipeline.py finds m5_selection.json under /kaggle/input).", "markdown"),
            cell(SETUP),
            cell(FIND_CODE + f'!python -u {{SCRIPT}} --stage grid --workers {a.workers} {CONFIGS} '
                 f'--conditions {" ".join(conds)}'
                 + (f' --grid-shots {a.dpc_shots}' if a.dpc_shots and g == "dpc_scratch" else "") + '\n'),
            cell(SUMMARY),
        ] +([cell(CROP_ABLATION.replace("WORKERS", "4" if a.workers == "auto" else str(a.workers)))]
             if "include_dpc_B" in conds and not a.no_crop_ablation else []))
        write(folder, meta(u, slug, [f"{u}/{pilot}"]), nb)


if __name__ == "__main__":
    main()
