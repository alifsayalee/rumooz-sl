"""Build the two folders to upload as PRIVATE Kaggle datasets, under D:\\rumooz\\kaggle_upload\\, and the zips for
the Kaggle web uploader (the browser bridge reliably handles only ~2 MB per file):

    rumooz-code/             rumooz_ml/, scripts/, configs/, notebooks/, requirements*, GIT_COMMIT,
                             third_party/OpenHands/{openhands/, examples/ssl/, examples/configs/include/, LICENSE}
                             (no venvs, no data, no caches)  ->  zips/rumooz-code.zip (one file, asserted < 9 MB)
    rumooz-psl-landmarks/    data/landmarks/**.npz (+ extraction reports), data/manifests/*.csv, parts_manifest.json;
                             NO videos  ->  zips/landmarks_parts/rumooz-psl-landmarks.partNN.zip, each < 1.9 MB
                             Packaged npz files have the face rows (75..542) set to NaN (training reads only the
                             first 75 points; see strip_face_npz). Local data/landmarks/ is never modified.

The landmark parts all have the same root (psl_dictionary/, hfad/, manifests/, extract_log.csv) with the files split
across parts; part 01 also holds parts_manifest.json (every file: part, size, sha256). On Kaggle,
scripts/kaggle_train.py finds all attached parts, merges them, checks the manifest and uses the result.
There is no checkpoint dataset: the notebook downloads the OpenHands checkpoints itself (rumooz_ml/kaggle_setup.py).

Each folder gets a dataset-metadata.json for the Kaggle CLI (the folders are not size-limited there):
    kaggle datasets create -p kaggle_upload/rumooz-code --dir-mode zip      (first time)
    kaggle datasets version -p kaggle_upload/rumooz-code --dir-mode zip -m "update"
`kaggle_upload/` is ignored by git through its own .gitignore (written here).

    .venv\\Scripts\\python scripts\\package_for_kaggle.py [--user KAGGLE_USERNAME] [--only code landmarks] [--no-zip]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.kaggle_setup import LANDMARKS_SLUG, MANIFEST_NAME  # noqa: E402

OUT = ROOT / "kaggle_upload"
PARTS_DIR = OUT / "zips" / "landmarks_parts"
PART_LIMIT = 1_900_000            # hard limit per landmark part (the upload bridge handles ~2 MB reliably)
PART_TARGET = 1_800_000           # packing target (estimated zipped size); leaves slack for zip overhead
CODE_ZIP_LIMIT = 9_000_000        # rumooz-code.zip is a single file for the Kaggle web uploader (10 MB)
BODY_AND_HANDS = 75               # rows kept: pose 33 | left hand 21 | right hand 21; face = rows 75..542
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
    """kaggle_upload/zips/<folder name>.zip with the folder's contents at the zip root. Must stay < CODE_ZIP_LIMIT."""
    zdir = OUT / "zips"
    zdir.mkdir(exist_ok=True)
    target = zdir / f"{folder.name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(folder).as_posix())
    size = target.stat().st_size
    assert size < CODE_ZIP_LIMIT, f"{target} is {size} bytes: over the {CODE_ZIP_LIMIT}-byte limit of one upload file"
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


# ---------------------------------------------------------------------------------------------
# landmarks in parts
# ---------------------------------------------------------------------------------------------

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def deflated_size(p: Path, rel: str) -> int:
    """Estimated size of `p` inside a zip (raw deflate level 6 + local and central header)."""
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    n = 0
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            n += len(c.compress(b))
    return n + len(c.flush()) + 76 + 2 * len(rel.encode("utf-8"))


def plan_parts(sizes: dict[str, int], target: int, first_reserve: int = 0) -> list[list[str]]:
    """First-fit decreasing: split files (relative path -> estimated zipped size) into parts whose estimated
    size is <= target; part 01 has `first_reserve` bytes set aside (for parts_manifest.json). Deterministic."""
    free: list[int] = [target - first_reserve]
    parts: list[list[str]] = [[]]
    for rel in sorted(sizes, key=lambda r: (-sizes[r], r)):
        if sizes[rel] > target:
            raise ValueError(f"{rel} alone ({sizes[rel]} bytes) does not fit a {target}-byte part")
        for i, f in enumerate(free):
            if sizes[rel] <= f:
                break
        else:
            free.append(target)
            parts.append([])
            i = len(free) - 1
        parts[i].append(rel)
        free[i] -= sizes[rel]
    return [sorted(p) for p in parts if p]


def landmark_files(folder: Path) -> list[str]:
    """The dataset files of a built landmarks folder, as posix paths relative to it."""
    return sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*")
                  if f.is_file() and f.name not in {"dataset-metadata.json", MANIFEST_NAME})


def write_parts(folder: Path, out_dir: Path, limit: int = PART_LIMIT, target: int = PART_TARGET,
                slug: str = LANDMARKS_SLUG) -> list[Path]:
    """Zip the landmarks folder into `<slug>.partNN.zip` files in out_dir, each < limit bytes, all with the folder's
    root structure. Part 01 contains parts_manifest.json (every file with its part, size, sha256); the same
    manifest is also written into `folder`, so a merged folder verifies the same way. Returns the part paths."""
    files = landmark_files(folder)
    sizes = {r: deflated_size(folder / r, r) for r in files}
    shas = {r: sha256_file(folder / r) for r in files}
    est_manifest = 260 * len(files) + 400
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{slug}.part*.zip"):
        old.unlink()
    while True:
        plan = plan_parts(sizes, target, first_reserve=est_manifest)
        where = {r: i + 1 for i, p in enumerate(plan) for r in p}
        manifest = {"dataset": slug, "format": 1, "n_files": len(files), "n_parts": len(plan),
                    "parts": {f"{i + 1:02d}": {"file": f"{slug}.part{i + 1:02d}.zip", "n_files": len(p)}
                              for i, p in enumerate(plan)},
                    "files": [{"path": r, "part": where[r], "size": (folder / r).stat().st_size, "sha256": shas[r]}
                              for r in files]}
        (folder / MANIFEST_NAME).write_text(json.dumps(manifest, indent=0), encoding="utf-8")
        paths = []
        for i, p in enumerate(plan):
            path = out_dir / f"{slug}.part{i + 1:02d}.zip"
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                if i == 0:
                    z.write(folder / MANIFEST_NAME, MANIFEST_NAME)
                for r in p:
                    z.write(folder / r, r)
            paths.append(path)
        if max(q.stat().st_size for q in paths) < limit:
            return paths
        for q in paths:
            q.unlink()
        target = int(target * 0.97)   # the estimate was too optimistic: pack tighter and retry


def strip_face_npz(src: Path, dst: Path) -> None:
    """Write a copy of the landmark file `src` at `dst` with the face rows (75..542) of `lm` set to NaN.
    Same shape (T, 543, 3), same float16 dtype, every other key unchanged; saved with np.savez_compressed.
    The NaN rows compress to almost nothing. `src` is not modified."""
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    lm = arrays["lm"].copy()
    lm[:, BODY_AND_HANDS:, :] = np.nan
    arrays["lm"] = lm
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **arrays)


def build_landmarks(user: str, strip_face: bool = True) -> Path:
    dst = fresh(OUT / LANDMARKS_SLUG)
    src = ROOT / "data" / "landmarks"
    n = 0
    for f in src.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".npz", ".jsonl", ".csv", ".json"}:
            t = dst / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            if strip_face and f.suffix.lower() == ".npz":
                strip_face_npz(f, t)
            else:
                shutil.copy2(f, t)
            n += f.suffix == ".npz"
    (dst / "manifests").mkdir(exist_ok=True)
    for f in (ROOT / "data" / "manifests").glob("*.csv"):
        shutil.copy2(f, dst / "manifests" / f.name)
    bad = [f for f in dst.rglob("*") if f.suffix.lower() in {".mp4", ".mov", ".webm", ".avi"}]
    assert not bad, f"videos must not be uploaded: {bad[:3]}"
    metadata(dst, LANDMARKS_SLUG, LANDMARKS_SLUG, user)
    print(f"  {n} npz files")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="KAGGLE_USERNAME", help="Kaggle username for dataset-metadata.json")
    ap.add_argument("--only", nargs="*", choices=["code", "landmarks"], default=["code", "landmarks"])
    ap.add_argument("--keep-face", action="store_true",
                    help="keep the 468 face-mesh rows in the packaged landmarks (default: set them to NaN; training "
                         "never reads them and the parts stay under ~2 MB)")
    ap.add_argument("--no-zip", action="store_true", help="do not write the zips under kaggle_upload/zips/")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / ".gitignore").write_text("*\n", encoding="utf-8")  # never commit the upload folders
    builders = {"code": build_code, "landmarks": lambda user: build_landmarks(user, strip_face=not a.keep_face)}
    for k in a.only:
        print(f"building {k} ...", flush=True)
        d = builders[k](a.user)
        print(f"  -> {d} ({size_mb(d):.1f} MB)")
        if a.no_zip:
            continue
        if k == "landmarks":
            parts = write_parts(d, PARTS_DIR)
            for z in parts:
                print(f"  -> {z} ({z.stat().st_size / 1e6:.2f} MB)")
            print(f"  {len(parts)} parts, largest {max(z.stat().st_size for z in parts) / 1e6:.2f} MB "
                  f"(limit {PART_LIMIT / 1e6:.2f} MB), {sum(z.stat().st_size for z in parts) / 1e6:.1f} MB in total")
        else:
            z = zip_contents(d)
            print(f"  -> {z} ({z.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
