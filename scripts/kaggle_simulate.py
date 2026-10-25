"""Mimic Kaggle locally: build a fake /kaggle/input from the real upload zips, then run scripts/kaggle_train.py on it
end to end (setup + a small pilot), the same way the notebook does.

    .venv\\Scripts\\python scripts\\kaggle_simulate.py                       # both layouts, pilot --dry-small
    .venv\\Scripts\\python scripts\\kaggle_simulate.py --layout zipped       # parts kept as .zip files
    .venv\\Scripts\\python scripts\\kaggle_simulate.py --layout unpacked --grid   # also run the grid stage from the pilot output

Layouts of the landmark parts (Kaggle does either, depending on how the dataset was created):
    unpacked   input/rumooz-psl-landmarks/rumooz-psl-landmarks.part01/<psl_dictionary, hfad, ...>   one folder per zip
    zipped     input/rumooz-psl-landmarks/rumooz-psl-landmarks.part01.zip                           zips as uploaded
    mixed      some parts unpacked, some kept as zips
    flat       input/rumooz-psl-landmarks/<psl_dictionary, hfad, ...>                               all parts merged in one folder
The code dataset is always unpacked (the notebook runs scripts/kaggle_train.py from it); in the zipped layout the
code zip is also left next to it, like an extra attached zip.
Checkpoints: nothing is attached; they come through RUMOOZ_CHECKPOINT_URL. Default is the local
models/openhands/*.zip as file:// URLs (the sha256 check and unzip still run on the real 145 MB; no network).
Use --checkpoint-url https://github.com/AI4Bharat/OpenHands/releases/download/checkpoints_v1 for a real download.

Environment of the child: RUMOOZ_KAGGLE_INPUT, RUMOOZ_KAGGLE_TMP, RUMOOZ_KAGGLE_WORKING point into --workdir,
so /kaggle is never touched.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "kaggle_upload" / "zips"
LM_SLUG = "rumooz-psl-landmarks"


def unpack(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    return dest


def build_input(root: Path, layout: str, parts_dir: Path, code_zip: Path) -> Path:
    """Fake /kaggle/input under `root`. layout: 'unpacked' | 'zipped' | 'mixed' (odd parts unpacked, even kept)
    | 'flat' (all parts unpacked into one folder, as if Kaggle merged them)."""
    if root.exists():
        shutil.rmtree(root)
    lm = root / LM_SLUG
    lm.mkdir(parents=True)
    parts = sorted(parts_dir.glob(f"{LM_SLUG}.part*.zip"))
    assert parts, f"no parts in {parts_dir}: run scripts/package_for_kaggle.py"
    for i, p in enumerate(parts, 1):
        if layout == "flat":
            unpack(p, lm)
        elif layout == "unpacked" or (layout == "mixed" and i % 2):
            unpack(p, lm / p.stem)
        else:
            shutil.copy2(p, lm / p.name)
    unpack(code_zip, root / "rumooz-code")
    if layout != "unpacked":
        shutil.copy2(code_zip, root / "rumooz-code" / code_zip.name)   # a stray zip next to the code
    return root


def run_train(workdir: Path, input_root: Path, args: list[str], checkpoint_url: str) -> int:
    env = dict(os.environ, RUMOOZ_KAGGLE_INPUT=str(input_root), RUMOOZ_KAGGLE_TMP=str(workdir / "tmp"),
               RUMOOZ_KAGGLE_WORKING=str(workdir / "working"), RUMOOZ_CHECKPOINT_URL=checkpoint_url,
               PYTHONIOENCODING="utf-8")
    script = input_root / "rumooz-code" / "scripts" / "kaggle_train.py"
    cmd = [sys.executable, "-u", str(script), *args]
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", choices=["unpacked", "zipped", "mixed", "flat", "both"], default="both")
    ap.add_argument("--parts-dir", default=str(ZIPS / "landmarks_parts"))
    ap.add_argument("--code-zip", default=str(ZIPS / "rumooz-code.zip"))
    ap.add_argument("--checkpoint-url", default=(ROOT / "models" / "openhands").as_uri())
    ap.add_argument("--workdir", help="default: a new temp folder (kept)")
    ap.add_argument("--grid", action="store_true", help="after the pilot, attach its output as a dataset and run STAGE=grid")
    ap.add_argument("train_args", nargs="*", help="extra args for kaggle_train.py (default: --stage pilot --budgets 1 --dry-small)")
    a = ap.parse_args()
    work = Path(a.workdir) if a.workdir else Path(tempfile.mkdtemp(prefix="rumooz_kaggle_sim_"))
    layouts = ["unpacked", "zipped"] if a.layout == "both" else [a.layout]
    train_args = a.train_args or ["--stage", "pilot", "--budgets", "1", "--dry-small"]
    rc_all = 0
    for layout in layouts:
        w = work / layout
        t0 = time.time()
        print(f"\n===== layout {layout}: {w} =====", flush=True)
        inp = build_input(w / "input", layout, Path(a.parts_dir), Path(a.code_zip))
        rc = run_train(w, inp, train_args, a.checkpoint_url)
        res = w / "working" / "results" / "dry_small"
        ok = rc == 0 and (res / "m3_selection.json").exists() if "--dry-small" in train_args else rc == 0
        print(f"===== {layout} pilot: exit {rc}, {'OK' if ok else 'FAILED'}, {time.time() - t0:.0f} s =====", flush=True)
        rc_all |= 0 if ok else 1
        if ok and a.grid:
            # the pilot output becomes a dataset attached to the next session; fresh scratch + working dirs
            shutil.copytree(w / "working", inp / "rumooz-pilot-results")
            w2 = work / f"{layout}_grid"
            if w2.exists():
                shutil.rmtree(w2)
            w2.mkdir(parents=True)
            t1 = time.time()
            rc = run_train(w2, inp, ["--stage", "grid", "--dry-small"], a.checkpoint_url)
            done = (w2 / "working" / "results" / "dry_small" / "m3_summary.md").exists()
            print(f"===== {layout} grid: exit {rc}, {'OK' if rc == 0 and done else 'FAILED'}, "
                  f"{time.time() - t1:.0f} s =====", flush=True)
            rc_all |= 0 if rc == 0 and done else 1
    print(f"\nworkdir (kept): {work}")
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
