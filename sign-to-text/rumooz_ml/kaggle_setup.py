"""Runtime setup for Kaggle: where the inputs are, the OpenHands checkpoints (downloaded and verified),
and the landmarks (several small zips merged back into one folder and verified).

Why: the Kaggle web uploader accepts at most 10 MB per file, so
  * the OpenHands checkpoints (145 MB) are NOT a dataset: they are downloaded from the AI4Bharat release at
    run time (Internet ON) and checked against the sha256 in configs/openhands_checkpoints.json;
  * the landmarks (85 MB) are uploaded as rumooz-psl-landmarks.partNN.zip (each < 9 MB, built by
    scripts/package_for_kaggle.py). Part 01 holds parts_manifest.json (every file, its part, size and sha256);
    prepare_landmarks() finds all attached parts, merges them and checks the result against that manifest.

Everything takes explicit paths, so it is tested locally against a simulated /kaggle/input
(tests/test_kaggle_setup.py, scripts/kaggle_simulate.py). Environment overrides:
  RUMOOZ_KAGGLE_INPUT    the input root (default /kaggle/input)
  RUMOOZ_KAGGLE_WORKING  the output root (default /kaggle/working)
  RUMOOZ_KAGGLE_TMP      scratch for models / merged landmarks / code copy (default /kaggle/tmp on Kaggle,
                         else <system temp>/rumooz): NOT under /kaggle/working, so it never bloats the outputs
  RUMOOZ_CHECKPOINT_URL  base URL of the checkpoint zips (default: the AI4Bharat release; file:// works)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

REPO = Path(__file__).resolve().parents[1]
CHECKPOINT_CFG = REPO / "configs" / "openhands_checkpoints.json"

MANIFEST_NAME = "parts_manifest.json"
LANDMARKS_SLUG = "rumooz-psl-landmarks"
# top-level entries of the landmarks dataset (the same root in every part)
PART_DIRS = ("psl_dictionary", "hfad", "manifests")
PART_FILES = ("extract_log.csv", MANIFEST_NAME)
PART_ENTRIES = PART_DIRS + PART_FILES
VERIFIED_MARK = ".rumooz_verified"


class SetupError(RuntimeError):
    """A clear, user-facing failure (missing data, bad checksum); kaggle_train.py prints it and stops."""


# ---------------------------------------------------------------------------------------------
# locations
# ---------------------------------------------------------------------------------------------

def kaggle_input_root(override: str | os.PathLike | None = None) -> Path:
    return Path(override or os.environ.get("RUMOOZ_KAGGLE_INPUT") or "/kaggle/input")


def kaggle_working_root(override: str | os.PathLike | None = None) -> Path:
    return Path(override or os.environ.get("RUMOOZ_KAGGLE_WORKING") or "/kaggle/working")


def scratch_root(override: str | os.PathLike | None = None) -> Path:
    """Writable scratch outside /kaggle/working. /kaggle/tmp on Kaggle, else a folder in the system temp."""
    if override or os.environ.get("RUMOOZ_KAGGLE_TMP"):
        p = Path(override or os.environ["RUMOOZ_KAGGLE_TMP"])
    elif Path("/kaggle").exists():
        p = Path("/kaggle/tmp")
    else:
        p = Path(tempfile.gettempdir()) / "rumooz"
    try:
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".write_test"
        probe.write_text("x")
        probe.unlink()
    except OSError:
        p = Path(tempfile.gettempdir()) / "rumooz"
        p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------------------------

def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_extract(zf: zipfile.ZipFile, dest: Path, only_top: Iterable[str] | None = None,
                 skip_existing: bool = False) -> int:
    """Extract `zf` into `dest`, refusing members that would leave it (zip-slip). With `only_top`, only members
    whose first path component is in the set. Returns the number of files written."""
    dest = Path(dest).resolve()
    keep = set(only_top) if only_top is not None else None
    n = 0
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        parts = [p for p in name.split("/") if p not in ("", ".")]
        if not parts:
            continue
        if ".." in parts or name.startswith("/") or (len(parts[0]) == 2 and parts[0][1] == ":"):
            raise SetupError(f"unsafe path in zip: {info.filename!r}")
        if keep is not None and parts[0] not in keep:
            continue
        target = dest.joinpath(*parts)
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if skip_existing and target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
        n += 1
    return n


# ---------------------------------------------------------------------------------------------
# OpenHands checkpoints: download + verify + unzip
# ---------------------------------------------------------------------------------------------

def load_checkpoint_cfg(path: Path | None = None) -> dict:
    """{"base_url": ..., "sha256": {name: hex}}: the one list of release zips, shared with setup_env.ps1."""
    return json.loads(Path(path or CHECKPOINT_CFG).read_text(encoding="utf-8"))


def download_verified(url: str, dest: Path, expected_sha256: str, retries: int = 3, backoff_s: float = 3.0,
                      log: Callable[[str], None] = print) -> Path:
    """Stream `url` (http(s):// or file://) to `dest`, checking sha256. Retries on any error or mismatch."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last = ""
    for attempt in range(1, retries + 1):
        try:
            h = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": "rumooz-kaggle-setup/1"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
                    f.write(b)
            got = h.hexdigest()
            if got != expected_sha256.lower():
                raise SetupError(f"sha256 mismatch: expected {expected_sha256}, got {got}")
            tmp.replace(dest)
            log(f"  downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s), sha256 ok")
            return dest
        except Exception as e:  # noqa: BLE001  (URLError, HTTPError, timeouts, mismatch: all retried)
            last = f"{type(e).__name__}: {e}"
            log(f"  download attempt {attempt}/{retries} of {url} failed: {last}")
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(backoff_s * attempt)
    raise SetupError(f"could not download {url} ({last})")


def _verified_mark(models_dir: Path, name: str) -> Path:
    return models_dir / ".verified" / name


def prepare_checkpoints(models_dir: Path, names: Iterable[str] | None = None, base_url: str | None = None,
                        sha256: dict[str, str] | None = None, attached_roots: Iterable[Path] = (),
                        zip_dir: Path | None = None, retries: int = 3, backoff_s: float = 3.0,
                        log: Callable[[str], None] = print) -> Path:
    """Make models_dir/<name>/... exist for every name, with the SAME layout as the local models/openhands/
    (each release zip unzipped into a folder named after it). Per name: already done (marker with the same
    sha256) -> skip; else download <base_url>/<name>.zip, verify sha256, unzip; if the download fails, fall
    back to an attached `openhands-checkpoints` folder (attached_roots) when it has <name>/; else SetupError."""
    cfg = load_checkpoint_cfg()
    sha256 = sha256 or cfg["sha256"]
    base_url = (base_url or os.environ.get("RUMOOZ_CHECKPOINT_URL") or cfg["base_url"]).rstrip("/")
    names = list(names or sha256)
    unknown = [n for n in names if n not in sha256]
    if unknown:
        raise SetupError(f"no sha256 known for checkpoints {unknown} (configs/openhands_checkpoints.json)")
    models_dir = Path(models_dir)
    zip_dir = Path(zip_dir) if zip_dir else models_dir.parent / "checkpoint_zips"
    models_dir.mkdir(parents=True, exist_ok=True)
    attached = [Path(r) for r in attached_roots]
    for name in names:
        final, mark = models_dir / name, _verified_mark(models_dir, name)
        if final.is_dir() and mark.exists() and mark.read_text().strip() == sha256[name]:
            log(f"checkpoint {name}: already prepared")
            continue
        url = f"{base_url}/{name}.zip"
        try:
            log(f"checkpoint {name}: downloading {url}")
            z = download_verified(url, zip_dir / f"{name}.zip", sha256[name], retries, backoff_s, log)
        except SetupError as e:
            src = next((r / name for r in attached if (r / name).is_dir()), None)
            if src is None:
                raise SetupError(
                    f"checkpoint {name!r} could not be downloaded ({e}) and no attached `openhands-checkpoints` "
                    f"dataset has it. Turn Internet ON in the notebook settings, or attach that dataset.") from e
            log(f"checkpoint {name}: download failed, using the attached copy {src} (NOT sha256-verified)")
            if final.exists():
                shutil.rmtree(final)
            shutil.copytree(src, final)
            mark.parent.mkdir(exist_ok=True)
            mark.unlink(missing_ok=True)  # an attached copy is never marked verified
            continue
        tmp = models_dir / f".{name}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        with zipfile.ZipFile(z) as zf:
            safe_extract(zf, tmp)
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
        mark.parent.mkdir(exist_ok=True)
        mark.write_text(sha256[name] + "\n")
        z.unlink(missing_ok=True)
        log(f"checkpoint {name}: unzipped to {final}")
    return models_dir


def find_attached_checkpoints(input_root: Path, marker: str = "include_stgcn", max_depth: int = 4) -> list[Path]:
    """Folders under input_root that contain `marker` (an attached openhands-checkpoints dataset)."""
    roots: list[Path] = []
    frontier = [Path(input_root)]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / marker).is_dir():
                roots.append(d)
                continue
            nxt += sorted(c for c in d.iterdir() if c.is_dir() and not c.name.startswith("."))
        frontier = nxt
    return roots


# ---------------------------------------------------------------------------------------------
# landmarks: find the parts, merge, verify
# ---------------------------------------------------------------------------------------------

def _zip_is_landmark_part(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            tops = {n.replace("\\", "/").split("/")[0] for n in z.namelist()}
    except (zipfile.BadZipFile, OSError):
        return False
    return bool(tops & set(PART_ENTRIES))


def _dir_is_landmark_root(d: Path) -> bool:
    return (any((d / n).is_dir() for n in PART_DIRS) or any((d / n).is_file() for n in PART_FILES))


def find_landmark_sources(input_root: Path, max_depth: int = 5) -> list[Path]:
    """Every folder or .zip under input_root that holds landmark files: a folder is a part root when it has
    psl_dictionary/, hfad/, manifests/, extract_log.csv or parts_manifest.json directly inside; a .zip when its
    top level has one of these. Kaggle may unpack each uploaded zip into a folder named after it, possibly
    inside another folder, or keep the zip: both are found. Code folders (rumooz_ml/) are not searched."""
    found: list[Path] = []
    frontier = [Path(input_root)]
    for _ in range(max_depth + 1):
        nxt: list[Path] = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / "rumooz_ml").is_dir():
                continue
            if _dir_is_landmark_root(d):
                found.append(d)
                continue
            for c in sorted(d.iterdir()):
                if c.name.startswith("."):
                    continue
                if c.is_dir():
                    nxt.append(c)
                elif c.suffix.lower() == ".zip" and _zip_is_landmark_part(c):
                    found.append(c)
        frontier = nxt
    return found


def read_manifest(root: Path) -> dict:
    p = Path(root) / MANIFEST_NAME
    if not p.exists():
        raise SetupError(
            f"{MANIFEST_NAME} not found in the merged landmarks: part 01 (rumooz-psl-landmarks.part01.zip) is not "
            f"attached to the notebook or was not found under the input folder")
    return json.loads(p.read_text(encoding="utf-8"))


def verify_landmarks(root: Path) -> list[str]:
    """Check the merged folder against parts_manifest.json: every file present with the right size and
    sha256, and no other landmark file. Returns problems (empty = OK)."""
    root = Path(root)
    man = read_manifest(root)
    problems: list[str] = []
    expected = {f["path"]: f for f in man["files"]}
    if len(expected) != man.get("n_files", len(expected)):
        problems.append(f"manifest is inconsistent: n_files={man.get('n_files')} but lists {len(expected)}")
    missing_by_part: dict[int, int] = defaultdict(int)
    bad: list[str] = []
    for rel, f in expected.items():
        p = root / rel
        if not p.is_file():
            missing_by_part[int(f["part"])] += 1
            continue
        if p.stat().st_size != f["size"] or sha256_file(p) != f["sha256"]:
            bad.append(rel)
    if missing_by_part:
        n_miss = sum(missing_by_part.values())
        names = ", ".join(f"{k:02d}" for k in sorted(missing_by_part))
        problems.append(f"{n_miss} of {len(expected)} files are missing: part(s) {names} not found "
                        f"(attach rumooz-psl-landmarks.part{{NN}}.zip for those numbers; "
                        f"{man.get('n_parts', '?')} parts in total)")
    if bad:
        problems.append(f"{len(bad)} file(s) with a wrong size or sha256 (corrupt upload?): {bad[:5]}")
    present = {p.relative_to(root).as_posix() for n in PART_DIRS for p in (root / n).rglob("*") if p.is_file()}
    present |= {n for n in PART_FILES if n != MANIFEST_NAME and (root / n).is_file()}
    extra = sorted(present - set(expected))
    if extra:
        problems.append(f"{len(extra)} file(s) not in the manifest (a different export?): {extra[:5]}")
    return problems


def merge_landmark_sources(sources: Iterable[Path], dest: Path, log: Callable[[str], None] = print) -> int:
    """Copy/unzip only the dataset's own top-level entries from each source into dest (first copy of a path
    wins; the manifest check decides whether the result is right). Returns files written."""
    dest = Path(dest)
    n = 0
    for s in sources:
        s = Path(s)
        before = n
        if s.is_file():
            with zipfile.ZipFile(s) as zf:
                n += safe_extract(zf, dest, only_top=PART_ENTRIES, skip_existing=True)
        else:
            for name in PART_ENTRIES:
                src = s / name
                if src.is_file():
                    if not (dest / name).exists():
                        shutil.copy2(src, dest / name)
                        n += 1
                elif src.is_dir():
                    for f in src.rglob("*"):
                        if f.is_file():
                            t = dest / f.relative_to(s)
                            if not t.exists():
                                t.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(f, t)
                                n += 1
        log(f"  {s}: {n - before} file(s)")
    return n


def prepare_landmarks(input_root: Path, dest: Path, extra_sources: Iterable[Path] = (),
                      log: Callable[[str], None] = print) -> Path:
    """Find all attached landmark parts under input_root (+ extra_sources), merge them into `dest` (a fresh
    working folder, e.g. /kaggle/tmp/landmarks) and verify against parts_manifest.json. Raises SetupError
    with a clear message when parts are missing or corrupt. Returns dest (use it as paths.landmarks_root)."""
    dest = Path(dest)
    if (dest / VERIFIED_MARK).exists() and not verify_landmarks(dest):
        log(f"landmarks: {dest} already merged and verified")
        return dest
    sources = list(extra_sources) + [s for s in find_landmark_sources(input_root) if s not in set(extra_sources)]
    if not sources:
        raise SetupError(f"no landmark files found under {input_root}: attach the rumooz-psl-landmarks dataset "
                         f"(all of its .partNN.zip files)")
    log(f"landmarks: {len(sources)} source(s) under {input_root}")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    merge_landmark_sources(sources, dest, log)
    problems = verify_landmarks(dest)
    if problems:
        raise SetupError("landmarks check against parts_manifest.json FAILED:\n  - " + "\n  - ".join(problems))
    man = read_manifest(dest)
    (dest / VERIFIED_MARK).write_text(f"{man['n_files']} files\n")
    log(f"landmarks: merged {man['n_files']} files from {man.get('n_parts', '?')} part(s) into {dest}, "
        f"manifest check OK (count + sha256)")
    return dest


# ---------------------------------------------------------------------------------------------
# code dataset (normally unpacked by Kaggle; handled if it was kept as a zip)
# ---------------------------------------------------------------------------------------------

def find_code_root(input_root: Path, scratch: Path, max_depth: int = 4) -> Path:
    """Folder containing rumooz_ml/ under input_root; else a .zip with rumooz_ml/ at its root is unzipped into
    scratch/code_unzipped and that folder returned."""
    frontier = [Path(input_root)]
    zips: list[Path] = []
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / "rumooz_ml").is_dir():
                return d
            for c in sorted(d.iterdir()):
                if c.is_dir() and not c.name.startswith("."):
                    nxt.append(c)
                elif c.suffix.lower() == ".zip":
                    zips.append(c)
        frontier = nxt
    for z in zips:
        try:
            with zipfile.ZipFile(z) as zf:
                if not any(n.replace("\\", "/").startswith("rumooz_ml/") for n in zf.namelist()):
                    continue
                dest = Path(scratch) / "code_unzipped"
                if dest.exists():
                    shutil.rmtree(dest)
                dest.mkdir(parents=True)
                safe_extract(zf, dest)
                return dest
        except zipfile.BadZipFile:
            continue
    raise SetupError(f"no rumooz_ml/ found under {input_root}: attach the rumooz-code dataset")


# ---------------------------------------------------------------------------------------------
# our own pretrained checkpoints (M4: ASL-pretrained ST-GCN from the rumooz-m4-asl-pretrain kernel output)
# ---------------------------------------------------------------------------------------------

OWN_CHECKPOINTS = frozenset({"asl_stgcn",   # models_dir/<name>/<name>.ckpt, see install_own_checkpoint
                             "isl_stgcn", "asl_small_stgcn", "joint_stgcn", "joint_noaug_stgcn",  # M6 (asl_pretrain.py --ckpt-name)
                             "j_s1_stgcn", "j2_stgcn", "j2_s1_stgcn", "a120_stgcn"})  # FDMSE plan (docs/ml/FDMSE_PRETRAIN_PLAN.md)


def find_files(input_root: Path, filename: str, max_depth: int = 6,
               skip_dirs: Iterable[str] = ("train_landmark_files", "psl_dictionary", "hfad")) -> list[Path]:
    """Every `filename` under input_root (breadth-first, at most max_depth folders deep, never entering
    the big data folders in skip_dirs)."""
    skip = set(skip_dirs)
    hits: list[Path] = []
    frontier = [Path(input_root)]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / filename).is_file():
                hits.append(d / filename)
            nxt += sorted(c for c in d.iterdir() if c.is_dir() and not c.name.startswith(".") and c.name not in skip)
        frontier = nxt
    return hits


def install_own_checkpoint(input_root: Path, models_dir: Path, name: str = "asl_stgcn",
                           explicit: Path | None = None, log: Callable[[str], None] = print) -> Path | None:
    """Copy <name>.ckpt (an attached kernel output, or `explicit`) to models_dir/<name>/<name>.ckpt, the path the
    m4 configs use (ckpt: asl_stgcn/asl_stgcn.ckpt). A config.yaml next to it is copied too. Returns the
    installed path, or None if there is none (conditions that need it then fail at load time)."""
    src = Path(explicit) if explicit else None
    if src is None:
        hits = find_files(Path(input_root), f"{name}.ckpt")
        if not hits:
            return None
        if len(hits) > 1:
            if len({sha256_file(h) for h in hits}) > 1:   # FDMSE plan review H2: two different runs, never guess
                raise SetupError(f"{len(hits)} different {name}.ckpt under {input_root}: {[str(h) for h in hits]}")
            log(f"WARNING: {len(hits)} identical {name}.ckpt under {input_root}; using {hits[0]}")
        src = hits[0]
    if not src.is_file():
        raise SetupError(f"checkpoint {src} not found")
    dest = Path(models_dir) / name / f"{name}.ckpt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    if (src.parent / "config.yaml").is_file():
        shutil.copy2(src.parent / "config.yaml", dest.parent / "config.yaml")
    log(f"checkpoint {name}: {src} -> {dest} (sha256 {sha256_file(dest)[:16]}...)")
    return dest
