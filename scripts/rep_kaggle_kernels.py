r"""Write the kernel folder and the data-dataset staging folder of the person205 experiment under kaggle_upload/rep/
(git-ignored). Plan: docs/ml/HFAD_REP_PLAN.md §5, §7. Wrapper = scripts/m6_kaggle_kernels.py's (live
console log, heartbeat every 2 min, m6_progress.json, fail fast without GPU / internet, hard stop, resume from an
earlier output with --resume-kernel). Builds folders only: NOTHING is uploaded, created or pushed.

    .venv\Scripts\python -I scripts\rep_kaggle_kernels.py [--user alifsayali] [--code]
    (after the freeze, by hand:)
    kaggle datasets create -p D:\rumooz\kaggle_upload\rep\rumooz-rep-data            (private by default)
    kaggle datasets create -p D:\rumooz\kaggle_upload\rep\code_<user>                 (rumooz-code-rep, from the freeze commit)
    kaggle kernels push -p D:\rumooz\kaggle_upload\rep\<user>\rumooz-rep-ft --accelerator NvidiaTeslaT4

Kernel rumooz-rep-ft (T4, private, 4 runs side by side, hard stop 7 h): scripts/rep_kaggle_run.py on
configs/experiments/rep/rep_grid.yaml (7 arms x seeds 0-5 = 42 runs). Datasets: <user>/rumooz-code-rep (code),
the Spreadthesign kernel's own <user>/rumooz-psl-landmarks (dictionary + HFAD, face-stripped), <user>/rumooz-paksign-data
(PakSign + Hassan test clips) and <user>/rumooz-fdmse-ckpts (J), plus the new <user>/rumooz-rep-data.

rumooz-rep-data is FLAT: every person205 and Tasks file the lists and test sets use, copied unchanged (points only),
under a flat name that encodes its relative path ('/' -> '__'), so person205 files and HFAD-old's Tasks twins (equal
file names) can never overwrite each other; plus rep_data_manifest.csv: one row per file the run needs, with its
relative path under the landmarks root, size and SHA-256. Rows with role "data" are in this dataset; rows with role
"verify" come from the other datasets (HFAD-old and the legacy dictionary takes from rumooz-psl-landmarks, with the
face-stripped SHA-256 of its parts_manifest.json; PakSign and Hassan from rumooz-paksign-data, unchanged files). The run
places every "data" file by its relative path and refuses to start unless every row's file is there with that SHA-256
and every test set has exactly its stated number of clips.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rep_common as rc  # noqa: E402

OUT = ROOT / "kaggle_upload" / "rep"
GRID = rc.GRID_YAML.relative_to(ROOT).as_posix()
MANIFEST = "rep_data_manifest.csv"        # = scripts/rep_kaggle_run.py's MANIFEST
NPZ_KEYS = {"lm", "meta", "vis", "t_ms", "luma"}
SLUG = "rumooz-rep-ft"
DEFAULT_CKPT = "dataset:{user}/rumooz-fdmse-ckpts"     # the J checkpoint dataset the Spreadthesign kernel used

_spec = importlib.util.spec_from_file_location("m6_kaggle_kernels", ROOT / "scripts" / "m6_kaggle_kernels.py")
m6k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m6k)


def flat_name(rel: str) -> str:
    return rel.replace("/", "__")


def verify_rows(lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> list[dict]:
    """Files the run gets from the other datasets, with the SHA-256 they have there."""
    kag = {f["path"]: f for f in json.loads(Path(kaggle_manifest).read_text(encoding="utf-8"))["files"]}
    need = set(rc.test_paths()["hfad"])
    for arm in ("dup", "pair"):
        need |= set(rc.list_paths(arm))
    for r in [x for x in rc.read_rows("configs/st_pair.csv")]:
        need.add(rc.rel_npz(r["npz_path"]))
    rows = []
    for p in sorted(need):
        if p not in kag:
            raise SystemExit(f"{p} is not in {kaggle_manifest}")
        rows.append({"flat": "", "rel_path": p, "size": kag[p]["size"], "sha256": kag[p]["sha256"], "role": "verify",
                     "source": "rumooz-psl-landmarks"})
    for t in ("hassan", "paksign"):
        for p in rc.test_paths()[t]:
            rows.append({"flat": "", "rel_path": p, "size": (lm_root / p).stat().st_size,
                         "sha256": rc.file_sha256(lm_root / p), "role": "verify", "source": "rumooz-paksign-data"})
    return rows


def build_rep_data(user: str, dest: Path, lm_root: Path = rc.LANDMARKS,
                   kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> Path:
    """Staging folder of the private rumooz-rep-data dataset: the used person205 + Tasks npz (unchanged, flat names),
    the manifest, metadata."""
    used = rc.data_files_used()
    missing = [p for p in used if not (lm_root / p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} person205 / Tasks files missing (first {missing[0]}): run rep_make_sets.py "
                         f"after the Tasks re-extraction")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    rows = []
    for p in used:
        src = lm_root / p
        with np.load(src, allow_pickle=False) as z:   # points only: refuse anything but the landmark file's arrays
            extra = set(z.files) - NPZ_KEYS
            if extra or "lm" not in z.files:
                raise SystemExit(f"{src}: unexpected arrays {sorted(extra)} (points only)")
        shutil.copy2(src, dest / flat_name(p))
        rows.append({"flat": flat_name(p), "rel_path": p, "size": src.stat().st_size,
                     "sha256": rc.file_sha256(dest / flat_name(p)), "role": "data", "source": "rumooz-rep-data"})
    assert len({r["flat"] for r in rows}) == len(rows)
    rows += verify_rows(lm_root, kaggle_manifest)
    with open(dest / MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": "rumooz-rep-data", "id": f"{user}/rumooz-rep-data", "licenses": [{"name": "other"}]}, indent=1),
        encoding="utf-8")
    n = sum(r["role"] == "data" for r in rows)
    print(f"wrote {dest} ({n} npz + {MANIFEST} with {len(rows) - n} verify rows)")
    return dest


def build_code(user: str, dest: Path, allow_dirty: bool = False) -> Path:
    """kaggle_upload/rep/code_<user>/: rumooz-code-rep.zip (as scripts/package_for_kaggle.build_code: rumooz_ml/,
    scripts/, configs/, requirements, OpenHands) + dataset-metadata.json. Refuses a dirty tree unless allow_dirty
    (the real upload must come from the freeze commit)."""
    every = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    frozen = set(rc.SCRIPTS) | {rc.GRID_YAML.relative_to(ROOT).as_posix(), "tests/test_rep.py", "configs/rep_select.csv"}
    loose = [ln for ln in every.splitlines() if ln[3:].strip().replace("\\", "/") in frozen
             or ln[3:].strip().replace("\\", "/").startswith(("configs/rep_", "configs/experiments/rep"))]
    if (loose or tracked.strip()) and not allow_dirty:
        raise SystemExit(f"refusing to package code from a dirty tree ({len(loose)} experiment files not committed, "
                         f"{len(tracked.splitlines())} tracked files changed)")
    # '-dirty' exactly as rumooz_ml.train.git_commit marks it (tracked files only), which the runs record
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    commit += "-dirty" if (tracked.strip() or loose) else ""
    if dest.exists():
        shutil.rmtree(dest)
    stage = dest / "rumooz-code-rep"
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".ipynb_checkpoints")
    for d in ("rumooz_ml", "scripts", "configs"):
        shutil.copytree(ROOT / d, stage / d, ignore=ign)
    for f in ("requirements-core.txt", "requirements-train.txt", "README.md", "CLAUDE.md"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, stage / f)
    oh, oh_dst = ROOT / "third_party" / "OpenHands", stage / "third_party" / "OpenHands"
    shutil.copytree(oh / "openhands", oh_dst / "openhands", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "assets"))
    for sub in ("examples/ssl", "examples/configs/include"):
        shutil.copytree(oh / sub, oh_dst / sub, ignore=ign)
    if (oh / "LICENSE").exists():
        shutil.copy2(oh / "LICENSE", oh_dst / "LICENSE")
    (stage / "GIT_COMMIT").write_text(commit + "\n", encoding="utf-8")
    with zipfile.ZipFile(dest / "rumooz-code-rep.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage).as_posix())
    shutil.rmtree(stage)
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": "rumooz-code-rep", "id": f"{user}/rumooz-code-rep", "licenses": [{"name": "other"}]}, indent=1),
        encoding="utf-8")
    print(f"wrote {dest} (commit {commit})")
    return dest


def ft_steps(workers: int) -> list[dict]:
    return [{"name": "grid_rep", "script": "scripts/rep_kaggle_run.py", "min_h": 0.5,
             "args": ["--config", GRID, "--workers", str(workers), "--hard-stop-h", "{HS}"]}]


def kernel_meta(user: str, code_dataset: str, rep_dataset: str, ckpt_sources: list[str],
                resume_kernel: str | None = None) -> dict:
    ck_data = [s.split(":", 1)[1] for s in ckpt_sources if s.startswith("dataset:")]
    ck_kern = [s for s in ckpt_sources if not s.startswith("dataset:")]
    return {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": f"{SLUG.replace('-', '_')}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{code_dataset}", f"{user}/rumooz-psl-landmarks", f"{user}/rumooz-paksign-data",
                                f"{user}/{rep_dataset}", *ck_data],
            "competition_sources": [], "kernel_sources": ck_kern + ([resume_kernel] if resume_kernel else [])}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="alifsayali", help="account that owns / runs the kernel and its datasets")
    ap.add_argument("--code-dataset", default="rumooz-code-rep")
    ap.add_argument("--rep-dataset", default="rumooz-rep-data")
    ap.add_argument("--ckpt-source", action="append", default=[],
                    help="the J checkpoint: dataset:OWNER/SLUG or a kernel output OWNER/SLUG "
                         "(default dataset:<user>/rumooz-fdmse-ckpts, as the Spreadthesign kernel)")
    ap.add_argument("--resume-kernel", help="OWNER/SLUG of an earlier rumooz-rep-ft output to continue from")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hard-stop-h", type=float, default=7.0, help="wall-time hard stop (plan §5: 7 h)")
    ap.add_argument("--code", action="store_true", help="also build the code dataset zip (needs a clean tree)")
    ap.add_argument("--allow-dirty", action="store_true", help="(testing only) package a dirty tree")
    ap.add_argument("--no-data", action="store_true", help="(testing only) skip the data staging folder")
    ap.add_argument("--out", help="folder for the kernel and staging folders (default kaggle_upload/rep)")
    a = ap.parse_args(argv)
    u = a.user
    out = Path(a.out) if a.out else OUT
    if not a.no_data:
        build_rep_data(u, out / a.rep_dataset)
    if a.code:
        build_code(u, out / f"code_{u}", a.allow_dirty)
    meta = kernel_meta(u, a.code_dataset, a.rep_dataset, a.ckpt_source or [DEFAULT_CKPT.format(user=u)], a.resume_kernel)
    m6k.write_kernel(out / u / SLUG, meta, ft_steps(a.workers), ["/kaggle/working/results/rep_grid/aggregate.md"],
                     a.code_dataset, gpu=True, hard_stop_h=a.hard_stop_h)


if __name__ == "__main__":
    main()
