"""Run the whole M3 pipeline on Kaggle (pilot -> epoch selection -> HFAD grid -> merge). Also works as a Kaggle
"script". Steps: pip-install only what is missing, set up the inputs, copy the code to a writable folder, print GPU
info, run scripts/kaggle_pipeline.py.

Kaggle limits uploads to 10 MB per file, so the inputs are:
    /kaggle/input/.../rumooz-code               rumooz-code.zip (0.2 MB; Kaggle unpacks it into a folder)
    /kaggle/input/.../rumooz-psl-landmarks      rumooz-psl-landmarks.part01.zip ... partNN.zip (each < 9 MB)
and NO checkpoint dataset: this script downloads the OpenHands checkpoints (Internet ON) from the AI4Bharat
release, checks their sha256 (configs/openhands_checkpoints.json) and unzips them to <scratch>/models/openhands,
with the same layout as the local models/openhands/. An attached `openhands-checkpoints` dataset is used only
as a fallback when a download fails.
The landmark parts are searched under the whole input root (folders Kaggle unpacked from each zip, or the
zips themselves), merged into <scratch>/landmarks and checked against parts_manifest.json (file count and
sha256); the run stops with a clear message if a part is missing or corrupt.
<scratch> = /kaggle/tmp on Kaggle ($RUMOOZ_KAGGLE_TMP or --scratch), deliberately not under /kaggle/working so the
notebook output holds only results.

    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --stage pilot --budgets 30 100 200
    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --stage grid
    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --dry-small             # 1 epoch, 1 seed, 2 conditions, 10 words
    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --budgets 30 100 --conditions include_stgcn --seeds 0
    !python /kaggle/input/rumooz-code/scripts/kaggle_train.py --grid-only --conditions include_stgcn --seeds 0 --set train.epochs=50

STAGE / BUDGETS (top of this file, or --stage / --budgets) split the work over two sessions: run STAGE = "pilot",
save its output as a dataset (e.g. rumooz-pilot-results), attach it, then run STAGE = "grid" (the selection is
searched under <input root>/**/m3_selection.json, or pass --selection PATH).
Unknown flags go to kaggle_pipeline.py (or to train_grid.py with --grid-only, the old single-grid mode).
Results go to /kaggle/working/results/ (m3_selection.json, m3_grid/, m3_pilot/, m3_final_aggregate.csv/.md,
m3_summary.md) plus /kaggle/working/m3_results_<stage>.zip. Resumable: re-running skips finished runs found in the
output folder (copy a previous session's output back into /kaggle/working/results/ first).

Local test that mimics Kaggle: RUMOOZ_KAGGLE_INPUT / --input-root point at a fake input folder
(scripts/kaggle_simulate.py builds one in a temp dir and runs this script on it).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rumooz_ml import kaggle_setup as ks  # noqa: E402  (the code dataset contains rumooz_ml/ next to scripts/)

# ---- edit these two when running this file as a Kaggle "script" (the notebook has the same variables) ----
STAGE = "all"                    # "pilot": pilot runs + epoch selection (writes m3_selection.json, zips the output)
                                 # "grid":  HFAD grid + merge, reading m3_selection.json from an attached dataset
                                 # "all":   both in one session (needs the whole 12 h)
BUDGETS = [30, 100, 200]         # pilot epoch budgets (ignored by STAGE = "grid")


def pip_install_missing(mods: dict[str, str]) -> None:
    missing = [pkg for mod, pkg in mods.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("pip install", missing, flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage", choices=["all", "pilot", "grid"], default=STAGE)
    ap.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    ap.add_argument("--grid-only", action="store_true",
                    help="old mode: run only one train_grid config (--config), no pilot / selection / merge")
    ap.add_argument("--config", default="configs/experiments/m3_grid.yaml",
                    help="with --grid-only: config relative to the code root")
    ap.add_argument("--input-root", help="Kaggle input folder (default $RUMOOZ_KAGGLE_INPUT, else /kaggle/input)")
    ap.add_argument("--code", help="code root holding rumooz_ml/ (default: the folder this script is in)")
    ap.add_argument("--landmarks", help="extra folder or zip with landmark files, added to the search of the input root")
    ap.add_argument("--checkpoints", help="attached openhands-checkpoints folder, used only if a download fails "
                                          "(default: searched under the input root)")
    ap.add_argument("--checkpoint-url", help="base URL of the checkpoint zips (default $RUMOOZ_CHECKPOINT_URL, "
                                             "else the AI4Bharat release; file:// URLs work)")
    ap.add_argument("--scratch", help="writable scratch folder (default $RUMOOZ_KAGGLE_TMP, else /kaggle/tmp)")
    ap.add_argument("--models-dir", help="where the checkpoints are unzipped (default <scratch>/models/openhands)")
    ap.add_argument("--landmarks-dir", help="where the landmark parts are merged (default <scratch>/landmarks)")
    ap.add_argument("--work", help="writable folder for the code copy (default <scratch>/rumooz_code)")
    ap.add_argument("--out", help="results folder (default <working root>/results, /kaggle/working/results)")
    ap.add_argument("--own-checkpoint", action="append", default=[], metavar="NAME[=PATH]",
                    help="install one of our own checkpoints as <models>/NAME/NAME.ckpt (e.g. asl_stgcn, from an "
                         "attached kernel output found by file name, or =PATH); default: asl_stgcn if attached")
    ap.add_argument("--working-root", help="Kaggle working folder (default $RUMOOZ_KAGGLE_WORKING, else /kaggle/working)")
    a, rest = ap.parse_known_args(argv)

    input_root = ks.kaggle_input_root(a.input_root)
    scratch = ks.scratch_root(a.scratch)
    out = Path(a.out) if a.out else ks.kaggle_working_root(a.working_root) / "results"
    models_dir = Path(a.models_dir) if a.models_dir else scratch / "models" / "openhands"
    lm_dir = Path(a.landmarks_dir) if a.landmarks_dir else scratch / "landmarks"
    # the pipeline (a subprocess) searches the same input root for m3_selection.json
    os.environ["RUMOOZ_KAGGLE_INPUT"] = str(input_root)
    t0 = time.time()
    print(f"input root {input_root}\nscratch {scratch}\nout {out}", flush=True)

    pip_install_missing({"omegaconf": "omegaconf", "yaml": "pyyaml"})
    try:
        code_src = Path(a.code).resolve() if a.code else HERE.parent
        if not (code_src / "rumooz_ml").is_dir():
            code_src = ks.find_code_root(input_root, scratch)
        # grid-only / grid stages need no checkpoints beyond the conditions' own, but the list is small: get all
        print("-- landmarks", flush=True)
        lm_root = ks.prepare_landmarks(input_root, lm_dir, extra_sources=[Path(a.landmarks)] if a.landmarks else [])
        print("-- checkpoints", flush=True)
        attached = ks.find_attached_checkpoints(input_root)
        if a.checkpoints:
            attached = [Path(a.checkpoints)] + attached
        ck_root = ks.prepare_checkpoints(models_dir, base_url=a.checkpoint_url, attached_roots=attached)
        for spec in a.own_checkpoint or ["asl_stgcn"]:  # M4: ASL-pretrained ST-GCN (rumooz-m4-asl-pretrain output)
            name, _, path = spec.partition("=")
            got = ks.install_own_checkpoint(input_root, ck_root, name, Path(path) if path else None)
            if got is None and a.own_checkpoint:
                raise ks.SetupError(f"--own-checkpoint {name}: no {name}.ckpt under {input_root}")
    except ks.SetupError as e:
        sys.exit(f"\nERROR: {e}")
    print(f"setup done in {time.time() - t0:.0f} s", flush=True)

    # /kaggle/input is read-only: work on a copy (OpenHands is imported from third_party/ in it)
    code = (Path(a.work) if a.work else scratch / "rumooz_code") / "rumooz"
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
               "--set", f"paths.models_root={ck_root}", "--set", f"paths.out_dir={out / name}", *rest]
    else:
        cmd = [sys.executable, "-u", str(code / "scripts" / "kaggle_pipeline.py"), "--landmarks", str(lm_root),
               "--checkpoints", str(ck_root), "--out", str(out), "--stage", a.stage,
               "--budgets", *map(str, a.budgets), *rest]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
