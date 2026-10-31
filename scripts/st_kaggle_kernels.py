r"""Write the Spreadthesign-plan Kaggle kernel folder and the staging folder of its private ST data dataset under
kaggle_upload/st/ (git-ignored). Plan: docs/ml/SPREADTHESIGN_FT_PLAN.md §7.5. Wrapper = scripts/m6_kaggle_kernels.py's
(heartbeat every 2 min, m6_progress.json, fail fast without GPU / internet, hard stop). Builds folders only: nothing
is uploaded or pushed.

    .venv\Scripts\python scripts\st_kaggle_kernels.py --user alifsayali --ckpt-source dataset:alifsayali/<J checkpoint>
    kaggle datasets create -p D:\rumooz\kaggle_upload\st\rumooz-st-data            (private by default; never --public)
    kaggle kernels push -p D:\rumooz\kaggle_upload\st\<user>\rumooz-st-ft --accelerator NvidiaTeslaT4

Kernel rumooz-st-ft: scripts/st_kaggle_run.py on configs/experiments/st/st_grid.yaml (5 conditions x seeds 0-5, 30
runs, ~4 h on a T4). Datasets: <user>/rumooz-code-st (code, from a clean commit), <user>/rumooz-psl-landmarks,
<user>/rumooz-paksign-data, <user>/rumooz-st-data, plus the checkpoint the grid names (--ckpt-source: a kernel output
OWNER/SLUG, or dataset:OWNER/SLUG; J2 = the alifsayali/rumooz-fdmse-j2 output).
rumooz-st-data (flat): the 97 used Spreadthesign clip npz, copied unchanged from data/landmarks/spreadthesign/clips/
(extracted points only: lm, vis, t_ms, luma, meta; no video; the scorer's extra_train_hash check needs the sizes
unchanged) + st_clips_used.csv (marker: one row per clip with its sha256). Spreadthesign's terms: research use with
the team's written permission; the dataset stays private (plan §2).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload" / "st"
LM = ROOT / "data" / "landmarks"
SELECT = ROOT / "configs" / "spreadthesign_select.csv"
GRID = "configs/experiments/st/st_grid.yaml"
ST_MARKER = "st_clips_used.csv"         # = scripts/st_kaggle_run.py's ST_MARKER
NPZ_KEYS = {"lm", "meta", "vis", "t_ms", "luma"}   # landmark file v2 (rumooz_ml.landmarks_io): points + per-frame scalars

_spec = importlib.util.spec_from_file_location("m6_kaggle_kernels", ROOT / "scripts" / "m6_kaggle_kernels.py")
m6k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m6k)


def sha256_file(p: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def used_clips() -> list[dict]:
    with open(SELECT, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["use"] == "yes"]
    assert len(rows) == 97 and all(r["npz_path"].startswith("spreadthesign/clips/") for r in rows), len(rows)
    return rows


def build_st_data(user: str, dest: Path, lm_root: Path = LM) -> Path:
    """Staging folder of the private rumooz-st-data dataset: the used ST npz (unchanged), the marker, metadata."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    marker = []
    for r in used_clips():
        src = lm_root / r["npz_path"]
        with np.load(src, allow_pickle=False) as z:   # points only: refuse anything but the landmark file's arrays
            extra = set(z.files) - NPZ_KEYS
            if extra or "lm" not in z.files:
                raise SystemExit(f"{src}: unexpected arrays {sorted(extra)} (points only)")
        shutil.copy2(src, dest / src.name)
        marker.append({"word_id": r["word_id"], "english_label": r["english_label"], "npz": src.name,
                       "sha256": sha256_file(dest / src.name), "start_frame": r["start_frame"],
                       "end_frame": r["end_frame"], "signer": r["signer"], "sign_check": r["sign_check"]})
    with open(dest / ST_MARKER, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(marker[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(marker)
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": "rumooz-st-data", "id": f"{user}/rumooz-st-data", "licenses": [{"name": "other"}]}, indent=1),
        encoding="utf-8")
    files = sorted(p.name for p in dest.iterdir())
    assert all(n.endswith(".npz") for n in files if n not in (ST_MARKER, "dataset-metadata.json")), files
    print(f"wrote {dest} ({len(marker)} npz + {ST_MARKER})")
    return dest


def ft_steps(workers: int) -> list[dict]:
    return [{"name": "grid_st", "script": "scripts/st_kaggle_run.py", "min_h": 0.5,
             "args": ["--config", GRID, "--workers", str(workers), "--hard-stop-h", "{HS}"]}]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="alifsayali", help="account that owns / runs the kernel and its datasets")
    ap.add_argument("--code-dataset", default="rumooz-code-st", help="code dataset slug (owned by --user)")
    ap.add_argument("--st-dataset", default="rumooz-st-data")
    ap.add_argument("--ckpt-source", action="append", default=[], required=True,
                    help="the grid's checkpoint: a kernel output (OWNER/SLUG) or a dataset (dataset:OWNER/SLUG)")
    ap.add_argument("--resume-kernel", help="OWNER/SLUG of an earlier rumooz-st-ft output to continue from")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hard-stop-h", type=float, default=6.0,
                    help="wall-time hard stop (default 6 h: the grid needs ~4 h; protects the weekly GPU quota)")
    ap.add_argument("--out", help="folder for the kernel and staging folders (default kaggle_upload/st)")
    a = ap.parse_args(argv)
    u = a.user
    out = Path(a.out) if a.out else OUT
    build_st_data(u, out / a.st_dataset)
    ck_data = [s.split(":", 1)[1] for s in a.ckpt_source if s.startswith("dataset:")]
    ck_kern = [s for s in a.ckpt_source if not s.startswith("dataset:")]
    slug = "rumooz-st-ft"
    meta = {"id": f"{u}/{slug}", "title": slug, "code_file": f"{slug.replace('-', '_')}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{u}/{a.code_dataset}", f"{u}/rumooz-psl-landmarks", f"{u}/rumooz-paksign-data",
                                f"{u}/{a.st_dataset}", *ck_data],
            "competition_sources": [],
            "kernel_sources": ck_kern + ([a.resume_kernel] if a.resume_kernel else [])}
    m6k.write_kernel(out / u / slug, meta, ft_steps(a.workers), ["/kaggle/working/results/st_grid/aggregate.md"],
                     a.code_dataset, gpu=True, hard_stop_h=a.hard_stop_h)


if __name__ == "__main__":
    main()
