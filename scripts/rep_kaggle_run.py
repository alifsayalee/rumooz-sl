"""person205 experiment on Kaggle (docs/ml/HFAD_REP_PLAN.md §5, §7): set up landmarks and checkpoint J as
scripts/st_kaggle_run.py does, add the PakSign and Hassan test clips and the person205 / Tasks files, refuse to start
unless every file the run needs is there with its frozen SHA-256 and every test set has exactly its clips, then run
configs/experiments/rep/rep_grid.yaml (42 runs, resumable).

    python -u scripts/rep_kaggle_run.py [--config configs/experiments/rep/rep_grid.yaml] [--workers 4]

Inputs (attached to the kernel, found under /kaggle/input at any depth):
  rumooz-psl-landmarks   dictionary + HFAD landmarks (face-stripped; merged and checked against its parts manifest)
  rumooz-paksign-data    flat: the 273 PakSign test clips, Hassan's 41 clip npz and paksign_manifest_used.csv
  rumooz-rep-data        flat: person205 + Tasks npz under flat names ('/' -> '__') + rep_data_manifest.csv
                         (scripts/rep_kaggle_kernels.py)
  checkpoint             joint_stgcn.ckpt (J), a private dataset or a kernel output
Output: /kaggle/working/results/rep_grid/ (an earlier output attached with --resume-kernel is copied back first by the
wrapper, and train_grid skips finished runs).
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
sys.path.insert(0, str(HERE))

import rep_common as rc  # noqa: E402
from rumooz_ml import kaggle_setup as ks  # noqa: E402
from scripts.paksign_kaggle_run import MARKER, copy_listed  # noqa: E402
from scripts.st_kaggle_run import grid_checkpoint  # noqa: E402

MANIFEST = "rep_data_manifest.csv"


def read_manifest(input_root: Path) -> tuple[Path, list[dict]]:
    hits = ks.find_files(input_root, MANIFEST)
    if len(hits) != 1:
        raise ks.SetupError(f"{len(hits)} {MANIFEST} under {input_root}: attach exactly one rumooz-rep-data dataset")
    with open(hits[0], newline="", encoding="utf-8") as f:
        return hits[0].parent, list(csv.DictReader(f))


def place_rep_data(src: Path, rows: list[dict], lm_root: Path) -> int:
    """Copy every role-'data' file from the flat dataset to <lm_root>/<rel_path> (never by bare name)."""
    n = 0
    for r in rows:
        if r["role"] != "data":
            continue
        if not (src / r["flat"]).is_file():
            raise ks.SetupError(f"{r['flat']} (for {r['rel_path']}) missing in {src}")
        dst = lm_root / r["rel_path"]
        if dst.exists():
            raise ks.SetupError(f"{r['rel_path']} already exists under {lm_root}: refusing to overwrite")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / r["flat"], dst)
        n += 1
    return n


def verify_all(rows: list[dict], lm_root: Path, code_src: Path) -> dict[str, int]:
    """Every manifest row's file is at <lm_root>/<rel_path> with its SHA-256; the manifest covers every list and test
    file; every test set has exactly rep_common.EXPECTED_N clips present. -> clips per test set."""
    bad = [r["rel_path"] for r in rows if not (lm_root / r["rel_path"]).is_file()
           or ks.sha256_file(lm_root / r["rel_path"]) != r["sha256"]]
    if bad:
        raise ks.SetupError(f"{len(bad)} files missing or not as frozen (SHA-256): {bad[:5]}")
    listed = {r["rel_path"] for r in rows}
    need = set(rc.data_files_used()) | {p for ps in rc.test_paths().values() for p in ps}
    for arm in rc.ARMS:
        need |= set(rc.list_paths(arm))
    if need - listed:
        raise ks.SetupError(f"{len(need - listed)} list / test files are not in {MANIFEST}: {sorted(need - listed)[:5]}")
    counts = {}
    for t, ps in rc.test_paths().items():
        counts[t] = sum((lm_root / p).is_file() for p in ps)
        if counts[t] != rc.EXPECTED_N[t] or len(ps) != rc.EXPECTED_N[t]:
            raise ks.SetupError(f"test set {t}: {counts[t]} of {len(ps)} clips present, the plan says {rc.EXPECTED_N[t]}")
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/rep/rep_grid.yaml", help="relative to the code root")
    ap.add_argument("--workers", default="4")
    ap.add_argument("--input-root")
    ap.add_argument("--scratch")
    ap.add_argument("--out", help="results folder (default /kaggle/working/results)")
    ap.add_argument("--hard-stop-h", type=float, help="(informational) time the wrapper gives this step")
    ap.add_argument("--setup-only", action="store_true", help="prepare and verify the data, do not train")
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
        data = hits[0].parent
        copy_listed(data, lm_root / "paksign", [Path(p).name for p in rc.test_paths()["paksign"]], "PakSign")
        copy_listed(data, lm_root / "hassan", [Path(p).name for p in rc.test_paths()["hassan"]], "Hassan")
        src, rows = read_manifest(input_root)
        n = place_rep_data(src, rows, lm_root)
        counts = verify_all(rows, lm_root, code_src)
    except ks.SetupError as e:
        sys.exit(f"ERROR: {e}")
    print(f"checkpoint {ckpt}; {n} person205 / Tasks files placed; {len(rows)} files verified by SHA-256; "
          f"test clips {counts}", flush=True)
    if a.setup_only:
        return
    code = scratch / "rumooz_code" / "rumooz"
    shutil.copytree(code_src, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    cmd = [sys.executable, "-u", str(code / "scripts" / "train_grid.py"), str(code / a.config), "--root", str(code),
           "--set", f"paths.landmarks_root={lm_root}", "--set", f"paths.models_root={ck_root}",
           "--set", f"paths.out_dir={out / Path(a.config).stem}", "--workers", str(a.workers), *rest]
    print(f"setup {time.time() - t0:.0f} s\n" + " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd, env=dict(os.environ, PYTHONUNBUFFERED="1")))


if __name__ == "__main__":
    main()
