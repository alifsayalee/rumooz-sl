"""Run the whole M3 pipeline on Kaggle (pilot -> epoch selection -> HFAD grid -> merge) in one session.
Also works as a Kaggle "script". Steps: pip-install only what is missing, copy the code from the read-only
input to a writable folder, print GPU info, run scripts/kaggle_pipeline.py.

Expects three private Kaggle datasets attached to the notebook (built by scripts/package_for_kaggle.py):
    /kaggle/input/rumooz-code/              repo code (rumooz_ml, scripts, configs, third_party/OpenHands)
    /kaggle/input/rumooz-psl-landmarks/     landmarks npz (psl_dictionary/, hfad/) + manifests
    /kaggle/input/openhands-checkpoints/    include_stgcn/, include_slgcn/, include_dpc/, raw_dpc/
Kaggle sometimes nests an extra folder level when it unpacks an upload, so each root is searched.

    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py                         # full pipeline (about 12 h budget)
    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --dry-small             # 1 epoch, 1 seed, 2 conditions, 10 words
    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --budgets 30 100 --conditions include_stgcn --seeds 0
    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --grid-only --conditions include_stgcn --seeds 0 --set train.epochs=50

STAGE / BUDGETS (top of this file, or --stage / --budgets) split the work over two sessions: run STAGE = "pilot",
attach its output as a dataset (e.g. rumooz-pilot-results), then run STAGE = "grid" (the selection is searched under
/kaggle/input/**/m3_selection.json, or pass --selection PATH).
Unknown flags go to kaggle_pipeline.py (or to train_grid.py with --grid-only, the old single-grid mode).
Results go to /kaggle/working/results/ (m3_selection.json, m3_grid/, m3_pilot/, m3_final_aggregate.csv/.md,
m3_summary.md) plus /kaggle/working/m3_results.zip. Resumable: re-running skips finished runs found in the
output folder (copy a previous session's output back into /kaggle/working/results/ first).
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

# ---- edit these two when running this file as a Kaggle "script" (the notebook has the same variables) ----
STAGE = "all"                    # "pilot": pilot runs + epoch selection (writes m3_selection.json, zips the output)
                                 # "grid":  HFAD grid + merge, reading m3_selection.json from an attached dataset
                                 # "all":   both in one session (needs the whole 12 h)
BUDGETS = [30, 100, 200]         # pilot epoch budgets (ignored by STAGE = "grid")

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def find_dir(base: Path, marker: str, max_depth: int = 3) -> Path:
    """First directory under `base` (depth <= max_depth) that contains `marker`. If `base` does not
    exist (Kaggle has changed its mount layout before, e.g. /kaggle/input/<owner>/<slug>), search
    all of /kaggle/input one level deeper instead."""
    if not base.exists() and INPUT.exists():
        print(f"{base} not found: searching {INPUT} for {marker!r}", flush=True)
        base, max_depth = INPUT, max_depth + 2
    if (base / marker).exists():
        return base
    frontier = [base]
    for _ in range(max_depth):
        nxt = []
        for d in frontier:
            for c in sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []:
                if (c / marker).exists():
                    return c
                nxt.append(c)
        frontier = nxt
    raise FileNotFoundError(f"no folder containing {marker!r} under {base}")


def pip_install_missing(mods: dict[str, str]) -> None:
    missing = [pkg for mod, pkg in mods.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("pip install", missing, flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "pilot", "grid"], default=STAGE)
    ap.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    ap.add_argument("--grid-only", action="store_true",
                    help="old mode: run only one train_grid config (--config), no pilot / selection / merge")
    ap.add_argument("--config", default="configs/experiments/m3_grid.yaml",
                    help="with --grid-only: config relative to the code root")
    ap.add_argument("--code", default=str(INPUT / "rumooz-code"))
    ap.add_argument("--landmarks", default=str(INPUT / "rumooz-psl-landmarks"))
    ap.add_argument("--checkpoints", default=str(INPUT / "openhands-checkpoints"))
    ap.add_argument("--work", default="/tmp/rumooz_code",
                    help="writable folder for the code copy (outside /kaggle/working, so the notebook "
                         "output holds only results)")
    ap.add_argument("--out", default=str(WORK / "results"))
    a, rest = ap.parse_known_args()

    pip_install_missing({"omegaconf": "omegaconf", "yaml": "pyyaml"})
    code_src = find_dir(Path(a.code).resolve(), "rumooz_ml")
    lm_root = find_dir(Path(a.landmarks).resolve(), "psl_dictionary")
    ck_root = find_dir(Path(a.checkpoints).resolve(), "include_stgcn")
    # /kaggle/input is read-only: work on a copy (OpenHands is imported from third_party/ in it)
    code = Path(a.work) / "rumooz"
    # always refresh, so a new version of the code dataset is never shadowed by an old copy
    shutil.copytree(code_src, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    import torch

    print(f"code {code_src} -> {code}\nlandmarks {lm_root}\ncheckpoints {ck_root}\n"
          f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB, {torch.cuda.device_count()} device(s)", flush=True)
        subprocess.call(["nvidia-smi", "-L"])
    else:
        print("WARNING: no GPU: the full pipeline needs one (Settings -> Accelerator -> GPU)", flush=True)
    if a.grid_only:
        name = Path(a.config).stem
        cmd = [sys.executable, "-u", str(code / "scripts" / "train_grid.py"), str(code / a.config),
               "--root", str(code), "--set", f"paths.landmarks_root={lm_root}",
               "--set", f"paths.models_root={ck_root}", "--set", f"paths.out_dir={Path(a.out) / name}", *rest]
    else:
        cmd = [sys.executable, "-u", str(code / "scripts" / "kaggle_pipeline.py"), "--landmarks", str(lm_root),
               "--checkpoints", str(ck_root), "--out", str(a.out), "--stage", a.stage,
               "--budgets", *map(str, a.budgets), *rest]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
