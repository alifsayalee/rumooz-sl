"""Build the three folders to upload as PRIVATE Kaggle datasets, under D:\\rumooz\\kaggle_upload\\:

    rumooz-code/             rumooz_ml/, scripts/, configs/, notebooks/, requirements*, GIT_COMMIT,
                             third_party/OpenHands/{openhands/, examples/ssl/, examples/configs/include/, LICENSE}
                             (no venvs, no data, no caches)
    rumooz-psl-landmarks/    data/landmarks/**.npz (+ extraction reports) and data/manifests/*.csv; NO videos
    openhands-checkpoints/   models/openhands/<model>/ folders (extracted .ckpt + config.yaml), no zips

Each folder gets a dataset-metadata.json for the Kaggle CLI:
    kaggle datasets create -p kaggle_upload/rumooz-code --dir-mode zip      (first time)
    kaggle datasets version -p kaggle_upload/rumooz-code --dir-mode zip -m "update"
(or drag the folder into kaggle.com -> Datasets -> New dataset, visibility Private).
Also writes kaggle_upload/zips/<folder>.zip (the folder's CONTENTS at the zip root, dataset-metadata.json
included, no extra top-level folder) for uploading through the Kaggle web page; --no-zip skips that.
`kaggle_upload/` is ignored by git through its own .gitignore (written here).

    .venv\\Scripts\\python scripts\\package_for_kaggle.py [--user KAGGLE_USERNAME] [--only code landmarks checkpoints]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".ipynb_checkpoints")


def metadata(folder: Path, slug: str, title: str, user: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")


def fresh(folder: Path) -> Path:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def size_mb(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def zip_contents(folder: Path) -> Path:
    """kaggle_upload/zips/<folder name>.zip with the folder's contents at the zip root."""
    zdir = OUT / "zips"
    zdir.mkdir(exist_ok=True)
    target = zdir / f"{folder.name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(folder).as_posix())
    return target


def build_code(user: str) -> Path:
    dst = fresh(OUT / "rumooz-code")
    for d in ["rumooz_ml", "scripts", "configs", "notebooks"]:
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, dst / d, ignore=IGNORE)
    for f in ["requirements-core.txt", "requirements-train.txt", "README.md", "CLAUDE.md"]:
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, dst / f)
    oh_src, oh_dst = ROOT / "third_party" / "OpenHands", dst / "third_party" / "OpenHands"
    # openhands/datasets/assets (58 MB of gloss lists for other datasets) is not needed
    shutil.copytree(oh_src / "openhands", oh_dst / "openhands",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "assets"))
    for sub in ["examples/ssl", "examples/configs/include"]:
        shutil.copytree(oh_src / sub, oh_dst / sub, ignore=IGNORE)
    if (oh_src / "LICENSE").exists():
        shutil.copy2(oh_src / "LICENSE", oh_dst / "LICENSE")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
        commit += "-dirty" if dirty.strip() else ""
    except Exception:
        commit = "unknown"
    (dst / "GIT_COMMIT").write_text(commit + "\n", encoding="utf-8")
    metadata(dst, "rumooz-code", "rumooz-code", user)
    return dst


def build_landmarks(user: str) -> Path:
    dst = fresh(OUT / "rumooz-psl-landmarks")
    src = ROOT / "data" / "landmarks"
    n = 0
    for f in src.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".npz", ".jsonl", ".csv", ".json"}:
            t = dst / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            n += f.suffix == ".npz"
    (dst / "manifests").mkdir(exist_ok=True)
    for f in (ROOT / "data" / "manifests").glob("*.csv"):
        shutil.copy2(f, dst / "manifests" / f.name)
    bad = [f for f in dst.rglob("*") if f.suffix.lower() in {".mp4", ".mov", ".webm", ".avi"}]
    assert not bad, f"videos must not be uploaded: {bad[:3]}"
    metadata(dst, "rumooz-psl-landmarks", "rumooz-psl-landmarks", user)
    print(f"  {n} npz files")
    return dst


def build_checkpoints(user: str) -> Path:
    dst = fresh(OUT / "openhands-checkpoints")
    src = ROOT / "models" / "openhands"
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        shutil.copytree(d, dst / d.name, ignore=shutil.ignore_patterns("*.zip", "__pycache__"))
    metadata(dst, "openhands-checkpoints", "openhands-checkpoints", user)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="KAGGLE_USERNAME", help="Kaggle username for dataset-metadata.json")
    ap.add_argument("--only", nargs="*", default=["code", "landmarks", "checkpoints"])
    ap.add_argument("--no-zip", action="store_true", help="do not write kaggle_upload/zips/*.zip")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / ".gitignore").write_text("*\n", encoding="utf-8")  # never commit the upload folders
    builders = {"code": build_code, "landmarks": build_landmarks, "checkpoints": build_checkpoints}
    for k in a.only:
        print(f"building {k} ...", flush=True)
        d = builders[k](a.user)
        print(f"  -> {d} ({size_mb(d):.1f} MB)")
        if not a.no_zip:
            z = zip_contents(d)
            print(f"  -> {z} ({z.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
