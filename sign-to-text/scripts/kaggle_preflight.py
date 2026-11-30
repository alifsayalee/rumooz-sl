r"""Pre-flight check of a Kaggle code bundle BEFORE it is uploaded: will the run record the reference run's data_hash?

Why (project log §34d, 23 Nov 2026): a 3.6 h Kaggle run could not be scored because configs/split_overrides.csv went
into the code bundle with LF line endings while the reference run's bundle had CRLF. The content was the same, but
scripts/train_grid.py::data_hash hashes the raw BYTES of three files, so the run recorded 57a32170c679 instead of the
reference 8f9ea3ffc3cc and the frozen scorer stopped at its reproduction gate.

What it does (reads files only; no torch, no network, nothing written):
  1. Reads the grid YAML from INSIDE the zip (the copy the run will use) and rebuilds the data_hash exactly as
     scripts/train_grid.py does on Kaggle:
       sha1 over "<npz name>:<size>;" for every dictionary / HFAD npz of the pairs CSV (psl_path, then hfad_path, in CSV
       order; then the psl npz of the extra variants when data.extra_variants is not "off"), then the raw bytes of the
       pairs CSV, the subsets JSON and the split-overrides CSV (all three read from the zip), cut to 12 hex digits;
       then sha1(that + json.dumps(selection switches, sort_keys=True))[:12] when any switch is on.
     npz sizes come from the Kaggle landmark manifest (kaggle_upload/rumooz-psl-landmarks/parts_manifest.json: the
     dictionary npz are face-stripped on Kaggle, so their sizes differ from the local files), as
     scripts/rep_stats.py::data_hash_candidates does for its "Kaggle sizes" variants. A path missing from the
     manifest falls back to the local file's size; if neither exists the check refuses.
  2. Compares it with the data_hash recorded in a reference run JSON (or --expect). On a mismatch it tries the 8
     LF / CRLF combinations of the three files and names every file whose line endings in the zip differ from the
     combination that reproduces the reference. If no combination does, it says the difference is not line endings.
  3. Checks the zip's GIT_COMMIT: not empty, not "-dirty", a commit that exists in the repository, and every file in
     the zip that git tracks at that commit has the commit's content (compared after CRLF -> LF, so a Windows
     checkout passes). Files in the zip that the commit does not track are listed as a warning
     (--strict-extras makes them an error).

Exit code 0 = ready to upload; 1 = a check failed (the message names the file); 2 = an input is missing or broken.

    .venv\Scripts\python -I scripts\kaggle_preflight.py ^
        --zip kaggle_upload\rep\code_alifsayali\rumooz-code-rep.zip ^
        --grid configs/experiments/rep/rep_grid.yaml ^
        --reference results\kaggle_alifsayali_rumooz-st-ft\results\st_grid\ctrl__shots-2__seed-0.json

Not covered: `--set data.*` overrides given to train_grid on the command line (the rep runner sets only paths.*), and
the test-set / extra-list hashes (rep_stats.py checks those after the run).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "kaggle_upload" / "rumooz-psl-landmarks" / "parts_manifest.json"
DEFAULT_LANDMARKS = ROOT / "data" / "landmarks"
VARIANT_OFF = "off"
OWN_DIRS = ("rumooz_ml/", "scripts/", "configs/")   # the project's own code in the bundle (third_party/ is vendored)


class InputError(Exception):
    """An input is missing or unreadable (exit 2)."""


# ------------------------------------------------------------------------------------------- small helpers

def raw_to_rel(p: str) -> str:
    """'data/raw/hfad/x.mp4' -> 'hfad/x.npz' (as rumooz_ml.dataset.raw_to_npz, relative to the landmarks root)."""
    p = re.sub(r"^(data/)?raw/", "", str(p).replace("\\", "/"))
    return p.rsplit(".", 1)[0] + ".npz"


def rel_npz(p: str) -> str:
    """'data/landmarks/x/y.npz' / 'landmarks/x/y.npz' / 'x/y.npz' -> 'x/y.npz'."""
    return re.sub(r"^(data/)?landmarks/", "", str(p).replace("\\", "/"))


def eol_state(b: bytes) -> str:
    """'CRLF' (every newline is CRLF), 'LF' (no CR before any newline), 'mixed', or 'none' (no newline)."""
    n_lf = b.count(b"\n")
    n_crlf = b.count(b"\r\n")
    if n_lf == 0:
        return "none"
    if n_crlf == n_lf:
        return "CRLF"
    if n_crlf == 0:
        return "LF"
    return "mixed"


def with_eol(b: bytes, crlf: bool) -> bytes:
    b = b.replace(b"\r\n", b"\n")
    return b.replace(b"\n", b"\r\n") if crlf else b


def zip_read(z: zipfile.ZipFile, rel: str) -> bytes:
    rel = rel.replace("\\", "/")
    try:
        return z.read(rel)
    except KeyError:
        raise InputError(f"{rel} is not in the code zip (the run would not find it)") from None


def csv_rows(b: bytes) -> list[dict]:
    """csv.DictReader over the bytes, as the readers in rumooz_ml.dataset (newline='' and utf-8)."""
    return list(csv.DictReader(io.StringIO(b.decode("utf-8"), newline="")))


def kaggle_sizes(manifest: Path) -> dict[str, int]:
    if not Path(manifest).is_file():
        raise InputError(f"Kaggle landmark manifest {manifest} not found")
    man = json.loads(Path(manifest).read_text(encoding="utf-8"))
    return {f["path"]: int(f["size"]) for f in man.get("files", []) if "size" in f}


# ------------------------------------------------------------------------------------------- the data hash

def grid_inputs(z: zipfile.ZipFile, grid_rel: str) -> dict:
    """What train_grid.py's data_hash depends on, read from the zip's copy of the grid YAML."""
    import yaml

    g = yaml.safe_load(zip_read(z, grid_rel).decode("utf-8"))
    paths, data = g.get("paths") or {}, g.get("data") or {}
    if data.get("dictionary_only"):
        raise InputError("data.dictionary_only is set: this pre-flight only rebuilds the pairs-CSV data hash")
    pairs_csv, subsets_json, overrides = paths.get("pairs_csv"), paths.get("subsets_json"), data.get("split_overrides")
    if not pairs_csv:
        raise InputError("paths.pairs_csv is not set in the grid: train_grid would fall back to slug matching")
    variant_mode = str(data.get("extra_variants") or VARIANT_OFF)
    variants_csv = data.get("extra_variants_csv", "configs/extra_variants.csv") if variant_mode != VARIANT_OFF else None
    select = {}
    if data.get("dedupe_duplicate_takes"):
        select["dedupe_duplicate_takes"] = True
    if variant_mode != VARIANT_OFF:
        select["extra_variants"] = variant_mode
    hashed = [p for p in (pairs_csv, subsets_json) if p] + ([overrides] if overrides else [])
    return {"pairs_csv": pairs_csv, "variants_csv": variants_csv, "hashed_files": hashed, "select": select,
            "word_ids": data.get("word_ids")}


def npz_list(z: zipfile.ZipFile, gi: dict) -> list[str]:
    """Relative npz paths in train_grid's data_hash order: per pairs row psl then hfad, then the variants' psl."""
    rows = csv_rows(zip_read(z, gi["pairs_csv"]))
    if gi["word_ids"]:
        keep = {str(w) for w in gi["word_ids"]}
        rows = [r for r in rows if str(r["word_id"]) in keep]
    out = []
    for r in rows:
        out.append(raw_to_rel(r["psl_path"]))
        if r.get("hfad_path"):
            out.append(raw_to_rel(r["hfad_path"]))
    if gi["variants_csv"]:
        out += [rel_npz(r["npz_path"]) for r in csv_rows(zip_read(z, gi["variants_csv"]))]
    return out


def size_lookup(npz: list[str], manifest: Path, landmarks: Path) -> dict[str, int]:
    kag = kaggle_sizes(manifest)
    out, missing = {}, []
    for p in npz:
        if p in kag:
            out[p] = kag[p]
        elif (Path(landmarks) / p).is_file():
            out[p] = (Path(landmarks) / p).stat().st_size
        else:
            missing.append(p)
    if missing:
        raise InputError(f"{len(missing)} npz have no size in {manifest} nor under {landmarks} (first {missing[0]})")
    return out


def data_hash(npz: list[str], sizes: dict[str, int], file_bytes: list[bytes], select: dict) -> str:
    """= scripts/train_grid.py::data_hash + its selection-switch step (lines 305-310 there)."""
    h = hashlib.sha1()
    for p in npz:
        h.update(f"{Path(p).name}:{sizes[p]};".encode())
    for b in file_bytes:
        h.update(b)
    dh = h.hexdigest()[:12]
    if select:
        dh = hashlib.sha1((dh + json.dumps(select, sort_keys=True)).encode()).hexdigest()[:12]
    return dh


def zip_data_hash(zip_path: Path, grid_rel: str, manifest: Path = DEFAULT_MANIFEST,
                  landmarks: Path = DEFAULT_LANDMARKS) -> dict:
    """{'hash', 'files': {rel: eol state in the zip}, and what is needed to try other line endings}."""
    with zipfile.ZipFile(zip_path) as z:
        gi = grid_inputs(z, grid_rel)
        npz = npz_list(z, gi)
        raw = {f: zip_read(z, f) for f in gi["hashed_files"]}
    sizes = size_lookup(npz, manifest, landmarks)
    return {"hash": data_hash(npz, sizes, [raw[f] for f in gi["hashed_files"]], gi["select"]),
            "files": {f: eol_state(raw[f]) for f in gi["hashed_files"]},
            "npz": npz, "sizes": sizes, "raw": raw, "select": gi["select"], "n_npz": len(npz)}


def explain_mismatch(info: dict, expected: str) -> str:
    """Which file's line endings make the difference (the 8 LF / CRLF combinations of the hashed files)."""
    files = list(info["files"])
    for combo in itertools.product((False, True), repeat=len(files)):
        b = [with_eol(info["raw"][f], c) for f, c in zip(files, combo)]
        if data_hash(info["npz"], info["sizes"], b, info["select"]) == expected:
            need = {f: ("CRLF" if c else "LF") for f, c in zip(files, combo)}
            bad = [f for f in files if info["files"][f] != need[f]]
            lines = [f"  {f}: the zip has {info['files'][f]} line endings, the reference run had {need[f]}" for f in bad]
            return ("the data are the same; only line endings differ. Fix the line endings of the file(s) below in "
                    "the working tree (or build the bundle from git), rebuild the zip and run this check again:\n"
                    + "\n".join(lines))
    return ("no LF / CRLF combination of " + ", ".join(files) + " reproduces the reference: the difference is NOT "
            "line endings (file content, npz sizes / Kaggle manifest, the pairs list or the selection switches differ)")


# ------------------------------------------------------------------------------------------- the commit

def _git(repo: Path, *args: str, inp: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=repo, input=inp, capture_output=True, check=True).stdout


def commit_check(zip_path: Path, repo: Path, strict_extras: bool = False) -> tuple[str, list[str], list[str]]:
    """(commit, problems, warnings). Problems: no / dirty / unknown commit, a tracked file whose content differs."""
    with zipfile.ZipFile(zip_path) as z:
        try:
            commit = z.read("GIT_COMMIT").decode("utf-8").strip()
        except KeyError:
            return "", ["the zip has no GIT_COMMIT file"], []
        names = [n for n in z.namelist() if not n.endswith("/") and n != "GIT_COMMIT"]
        problems, warnings = [], []
        if not commit or commit == "?":
            return commit, ["GIT_COMMIT is empty"], []
        if commit.endswith("-dirty"):
            problems.append(f"GIT_COMMIT is {commit!r}: the bundle was built from a working tree with uncommitted changes")
            commit = commit[: -len("-dirty")]
        try:
            full = _git(repo, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}").decode().strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return commit, problems + [f"GIT_COMMIT {commit!r} is not a commit of the repository at {repo}"], warnings
        tree = {}
        for ln in _git(repo, "ls-tree", "-r", "-z", full).split(b"\0"):
            if ln:
                meta, path = ln.split(b"\t", 1)
                tree[path.decode("utf-8")] = meta.split()[2].decode()
        in_tree = [n for n in names if n in tree]
        extras = [n for n in names if n not in tree]
        if in_tree:
            out = _git(repo, "cat-file", "--batch", inp=("\n".join(tree[n] for n in in_tree) + "\n").encode())
            pos = 0
            for n in in_tree:
                head_end = out.index(b"\n", pos)
                size = int(out[pos:head_end].split()[2])
                blob = out[head_end + 1: head_end + 1 + size]
                pos = head_end + 1 + size + 1
                if z.read(n).replace(b"\r\n", b"\n") != blob.replace(b"\r\n", b"\n"):
                    problems.append(f"{n}: content in the zip differs from commit {commit} (not only line endings)")
        own = [n for n in extras if n.startswith(OWN_DIRS)]
        vendored = [n for n in extras if not n.startswith(OWN_DIRS)]
        if own:
            msg = (f"{len(own)} project file(s) in the zip are not tracked at commit {commit} (copied from the "
                   f"working tree): " + ", ".join(own[:10]) + (" ..." if len(own) > 10 else ""))
            (problems if strict_extras else warnings).append(msg)
        if vendored:
            warnings.append(f"{len(vendored)} other file(s) not tracked at {commit} (e.g. vendored third_party/): "
                            + ", ".join(vendored[:3]) + (" ..." if len(vendored) > 3 else ""))
    return commit, problems, warnings


# ------------------------------------------------------------------------------------------- main

def run(zip_path: Path, grid: str, reference: Path | None, expect: str | None, manifest: Path, landmarks: Path,
        repo: Path, check_git: bool = True, strict_extras: bool = False, out=print) -> int:
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise InputError(f"code zip {zip_path} not found")
    grid_rel = Path(grid).as_posix()
    if Path(grid).is_absolute():
        try:
            grid_rel = Path(grid).resolve().relative_to(Path(repo).resolve()).as_posix()
        except ValueError:
            raise InputError(f"--grid {grid} is not under the repository {repo}") from None
    if expect is None:
        if reference is None or not Path(reference).is_file():
            raise InputError(f"reference run JSON {reference} not found (or give --expect)")
        expect = json.loads(Path(reference).read_text(encoding="utf-8")).get("data_hash")
        if not expect:
            raise InputError(f"{reference} records no data_hash")
    info = zip_data_hash(zip_path, grid_rel, manifest, landmarks)
    failed = False
    out(f"zip            {zip_path}")
    out(f"grid (in zip)  {grid_rel}")
    out(f"npz in hash    {info['n_npz']} (sizes: Kaggle manifest {Path(manifest).name}, local fallback)")
    for f, s in info["files"].items():
        out(f"hashed file    {f}: {s} line endings, {len(info['raw'][f])} bytes")
    out(f"data_hash      {info['hash']} (the run will record this)")
    out(f"reference      {expect}")
    if info["hash"] == expect:
        out("DATA HASH OK: the run will record the reference data_hash")
    else:
        failed = True
        out("DATA HASH MISMATCH: " + explain_mismatch(info, expect))
    if check_git:
        commit, problems, warnings = commit_check(zip_path, repo, strict_extras)
        for w in warnings:
            out("WARNING        " + w)
        if problems:
            failed = True
            for p in problems:
                out("COMMIT PROBLEM " + p)
        else:
            out(f"COMMIT OK      {commit}: clean, exists in the repository, tracked files match it")
    out("PRE-FLIGHT FAILED: do not upload this bundle" if failed else "PRE-FLIGHT PASSED")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path, help="the built code zip, e.g. "
                    "kaggle_upload/rep/code_alifsayali/rumooz-code-rep.zip")
    ap.add_argument("--grid", required=True, help="grid YAML path relative to the repo (read from INSIDE the zip)")
    ap.add_argument("--reference", type=Path, help="a reference run JSON whose data_hash must be reproduced")
    ap.add_argument("--expect", help="the expected data_hash (instead of --reference)")
    ap.add_argument("--kaggle-manifest", type=Path, default=DEFAULT_MANIFEST,
                    help="Kaggle landmark sizes manifest (default: kaggle_upload/rumooz-psl-landmarks/parts_manifest.json)")
    ap.add_argument("--landmarks", type=Path, default=DEFAULT_LANDMARKS, help="local landmarks root (size fallback)")
    ap.add_argument("--repo", type=Path, default=ROOT, help="git repository for the GIT_COMMIT check")
    ap.add_argument("--no-git", action="store_true", help="skip the GIT_COMMIT check")
    ap.add_argument("--strict-extras", action="store_true", help="files in the zip that git does not track fail")
    a = ap.parse_args(argv)
    try:
        return run(a.zip, a.grid, a.reference, a.expect, a.kaggle_manifest, a.landmarks, a.repo,
                   check_git=not a.no_git, strict_extras=a.strict_extras)
    except InputError as e:
        print(f"PRE-FLIGHT CANNOT RUN: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
