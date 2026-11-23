r"""Write the kernel folder, the data-dataset staging folder and the code bundle of the HFAD replication plan under
kaggle_upload/rep12/ (git-ignored). Plan: docs/ml/HFAD_REP12_PLAN.md §8, §10, §11. Wrapper = scripts/m6_kaggle_kernels.py's
(live console log, heartbeat, progress file, fail fast without GPU / internet, hard stop, resume). Builds folders only:
NOTHING is uploaded, created or pushed.

    .venv\Scripts\python -I scripts\rep12_kaggle_kernels.py --commit <freeze commit> [--mode look|stage1] [--user alifsayali]
    (after the freeze, by hand, from inside each folder; a relative -p once failed, project log §34c)
    kaggle datasets create -p .        (in kaggle_upload\rep12\rumooz-rep12-data; private by default)
    kaggle datasets create -p .        (in kaggle_upload\rep12\code_<user>: rumooz-code-rep12)
    kaggle kernels push -p D:\rumooz\kaggle_upload\rep12\<user>\rumooz-rep12-ft --accelerator NvidiaTeslaT4

Code bundle (plan §11, log §34d lesson): built from `git archive <commit>` (rumooz_ml/, scripts/, configs/, the
requirements, README.md, CLAUDE.md; git applies core.autocrlf and the root .gitattributes, which pins the three hashed
config files to CRLF), plus the vendored third_party/OpenHands (not in git; copied from the working tree, as every
earlier bundle) and GIT_COMMIT. Then scripts/kaggle_preflight.py must exit 0 on it, against the person205 grid's ctrl
run (data hash 8f9ea3ffc3cc) and the commit; otherwise this script stops ("do not upload"). The pre-flight output goes
into the look's Addendum.

rumooz-rep12-data is FLAT: every repaired replication file (data/landmarks/hfad_rep_fixed/...) the lists and the new
test sets use, under a flat name ('/' -> '__'), plus rep12_data_manifest.csv: one row per file the run needs, with its
relative path under the landmarks root, size and SHA-256. Role "data" = in this dataset; role "verify" = from the other
datasets (dictionary takes and HFAD-old from rumooz-psl-landmarks with the SHA-256 of its parts manifest; PakSign and
Hassan from rumooz-paksign-data; person205's 100 frozen test files from rumooz-rep-data). The run places every file by
its relative path and refuses to start unless every row's file is there with that SHA-256 and every test set has
exactly its stated number of clips.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rep12_common as rc  # noqa: E402

OUT = ROOT / "kaggle_upload" / "rep12"
MANIFEST = "rep12_data_manifest.csv"        # = scripts/rep12_kaggle_run.py's MANIFEST
NPZ_KEYS = {"lm", "meta", "vis", "t_ms", "luma"}
SLUG = {"look": "rumooz-rep12-ft", "stage1": "rumooz-rep12-stage1"}
CODE_SLUG = "rumooz-code-rep12"
DATA_SLUG = "rumooz-rep12-data"
DEFAULT_CKPT = "dataset:{user}/rumooz-fdmse-ckpts"
PREFLIGHT_REF = rc.REF_GRID / "ctrl__shots-2__seed-0.json"     # its data_hash is the reference 8f9ea3ffc3cc
ARCHIVE_PATHS = ("rumooz_ml", "scripts", "configs", "requirements-core.txt", "requirements-train.txt", "README.md",
                 "CLAUDE.md")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flat_name(rel: str) -> str:
    return rel.replace("/", "__")


def grid_rel(d: dict) -> str:
    return rc.GRID_YAML[d["mode"]].relative_to(rc.ROOT).as_posix()


# ------------------------------------------------------------------------------------------- data staging

def data_rows(d: dict) -> list[str]:
    """Repaired replication files the lists and the new test sets use (relative to the landmarks root)."""
    used = set()
    for a in d["arms"].values():
        if a["list"]:          # dictionary rows (dup_K) come from rumooz-psl-landmarks: verify rows, not data rows
            used |= {rc.rel_npz(r["npz_path"]) for r in rc.list_rows(a["list"])
                     if not rc.rel_npz(r["npz_path"]).startswith("psl_dictionary/")}
    for t in d["test_sets"]:
        if t.startswith("rep12_"):
            used |= {r["npz_path"] for r in rc.test_rows_of(d, t)}
    bad = sorted(p for p in used if not p.startswith(rc.FIXED_DIR + "/"))
    if bad:
        raise SystemExit(f"not repaired copies: {bad[:3]}")
    return sorted(used)


def verify_rows(d: dict, lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> list[dict]:
    """Files the run gets from the other datasets, with the SHA-256 they have there."""
    kag = {f["path"]: f for f in json.loads(Path(kaggle_manifest).read_text(encoding="utf-8"))["files"]}
    need = {r["npz_path"] for r in rc.test_rows_of(d, "hfad")} | {rc.rel_npz(r["npz_path"]) for r in rc.dictionary_takes()}
    for a in d["arms"].values():
        if a["list"]:
            need |= {rc.rel_npz(r["npz_path"]) for r in rc.list_rows(a["list"]) if
                     rc.rel_npz(r["npz_path"]).startswith("psl_dictionary/")}
    rows = []
    for p in sorted(need):
        if p not in kag:
            raise SystemExit(f"{p} is not in {kaggle_manifest}")
        rows.append({"flat": "", "rel_path": p, "size": kag[p]["size"], "sha256": kag[p]["sha256"], "role": "verify",
                     "source": "rumooz-psl-landmarks"})
    for t, src in (("hassan", "rumooz-paksign-data"), ("paksign", "rumooz-paksign-data"), ("p205", "rumooz-rep-data")):
        if t not in d["test_sets"]:
            continue
        for r in rc.test_rows_of(d, t):
            p = r["npz_path"]
            rows.append({"flat": "", "rel_path": p, "size": (lm_root / p).stat().st_size,
                         "sha256": rc.file_sha256(lm_root / p), "role": "verify", "source": src})
    return rows


def build_data(user: str, dest: Path, d: dict, lm_root: Path = rc.LANDMARKS,
               kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> Path:
    """Staging folder of the private rumooz-rep12-data dataset: the repaired npz (flat names), the manifest, metadata.
    Refuses to change an existing manifest (after the freeze the staged data must not change)."""
    used = data_rows(d)
    missing = [p for p in used if not (lm_root / p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} repaired files missing (first {missing[0]}): run scripts/rep12_fix_glitches.py")
    old = (dest / MANIFEST).read_bytes() if (dest / MANIFEST).is_file() else None
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    rows = []
    for p in used:
        src = lm_root / p
        with np.load(src, allow_pickle=False) as z:          # points only
            extra = set(z.files) - NPZ_KEYS
            if extra or "lm" not in z.files:
                raise SystemExit(f"{src}: unexpected arrays {sorted(extra)} (points only)")
        shutil.copy2(src, dest / flat_name(p))
        rows.append({"flat": flat_name(p), "rel_path": p, "size": src.stat().st_size,
                     "sha256": rc.file_sha256(dest / flat_name(p)), "role": "data", "source": DATA_SLUG})
    assert len({r["flat"] for r in rows}) == len(rows)
    rows += verify_rows(d, lm_root, kaggle_manifest)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["flat", "rel_path", "size", "sha256", "role", "source"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (dest / MANIFEST).write_text(buf.getvalue(), encoding="utf-8", newline="")
    if old is not None and old != (dest / MANIFEST).read_bytes():
        raise SystemExit(f"the rebuilt {MANIFEST} differs from the one that was there (a data file changed?): after "
                         f"the freeze the data staging must not change; restore the frozen files")
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATA_SLUG, "id": f"{user}/{DATA_SLUG}", "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
    n = sum(r["role"] == "data" for r in rows)
    print(f"wrote {dest} ({n} npz, {sum(int(r['size']) for r in rows if r['role'] == 'data') / 1e6:.1f} MB, + "
          f"{MANIFEST} with {len(rows) - n} verify rows)")
    return dest


# ------------------------------------------------------------------------------------------- code bundle

def git(args: list[str], repo: Path = ROOT) -> bytes:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True).stdout


def archive_zip(commit: str, zp: Path, repo: Path = ROOT) -> str:
    """`git archive --format=zip <commit> -- <ARCHIVE_PATHS present at that commit>` into zp; -> the short commit.
    Refuses a name that is not a commit of the repository."""
    full = git(["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"], repo).decode().strip()
    short = git(["rev-parse", "--short", full], repo).decode().strip()
    present = [p for p in ARCHIVE_PATHS if subprocess.run(["git", "cat-file", "-e", f"{full}:{p}"], cwd=repo,
                                                           capture_output=True).returncode == 0]
    if not {"rumooz_ml", "scripts", "configs"} <= set(present):
        raise SystemExit(f"commit {short} lacks rumooz_ml/, scripts/ or configs/")
    zp.parent.mkdir(parents=True, exist_ok=True)
    git(["archive", "--format=zip", "-o", str(zp), full, "--", *present], repo)
    return short


def add_vendored(zp: Path, short: str, root: Path = ROOT) -> int:
    """Append third_party/OpenHands (openhands/ without assets, examples/ssl, examples/configs/include, the licence;
    as rep_kaggle_kernels.build_code) and GIT_COMMIT to the zip. -> files added."""
    oh = root / "third_party" / "OpenHands"
    skip = ("__pycache__", ".pyc", ".pytest_cache", ".ipynb_checkpoints")
    n = 0
    with zipfile.ZipFile(zp, "a", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        names = set(z.namelist())
        for sub in ("openhands", "examples/ssl", "examples/configs/include"):
            for f in sorted((oh / sub).rglob("*")):
                r = f.relative_to(root).as_posix()
                if not f.is_file() or any(s in r for s in skip) or (sub == "openhands" and "/assets/" in r):
                    continue
                if r in names:
                    raise SystemExit(f"{r} is already in the zip")
                z.write(f, r)
                n += 1
        for lic in ("LICENSE", "LICENSE.txt"):
            if (oh / lic).is_file():
                z.write(oh / lic, f"third_party/OpenHands/{lic}")
                n += 1
        z.writestr("GIT_COMMIT", short + "\n")
    return n


def build_code(user: str, dest: Path, commit: str, grid: str, preflight: bool = True,
               reference: Path = PREFLIGHT_REF) -> tuple[Path, int]:
    """kaggle_upload/rep12/code_<user>/rumooz-code-rep12.zip from `git archive <commit>` + the vendored OpenHands +
    GIT_COMMIT, dataset-metadata.json, then the pre-flight (must exit 0). -> (zip, pre-flight exit code)."""
    if dest.exists():
        shutil.rmtree(dest)
    zp = dest / f"{CODE_SLUG}.zip"
    short = archive_zip(commit, zp)
    n = add_vendored(zp, short)
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": CODE_SLUG, "id": f"{user}/{CODE_SLUG}", "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
    print(f"wrote {zp} (git archive of {short}, + {n} vendored files, GIT_COMMIT {short})")
    code = 0
    if preflight:
        kp = _load("kaggle_preflight", ROOT / "scripts" / "kaggle_preflight.py")
        try:
            code = kp.run(zp, grid, reference, None, kp.DEFAULT_MANIFEST, kp.DEFAULT_LANDMARKS, ROOT)
        except kp.InputError as e:
            print(f"PRE-FLIGHT CANNOT RUN: {e}")
            code = 2
        if code != 0:
            raise SystemExit(f"the pre-flight failed (exit {code}) on {zp}: do not upload this bundle")
    return zp, code


# ------------------------------------------------------------------------------------------- kernel

def ft_steps(d: dict, workers: int) -> list[dict]:
    return [{"name": f"grid_rep12_{d['mode']}", "script": "scripts/rep12_kaggle_run.py", "min_h": 0.5,
             "args": ["--config", grid_rel(d), "--workers", str(workers), "--hard-stop-h", "{HS}"]}]


def kernel_meta(d: dict, user: str, code_dataset: str, data_dataset: str, ckpt_sources: list[str],
                resume_kernel: str | None = None) -> dict:
    slug = SLUG[d["mode"]]
    ck_data = [s.split(":", 1)[1] for s in ckpt_sources if s.startswith("dataset:")]
    ck_kern = [s for s in ckpt_sources if not s.startswith("dataset:")]
    ds = [f"{user}/{code_dataset}", f"{user}/rumooz-psl-landmarks"]
    if d["mode"] == "look":
        ds.append(f"{user}/rumooz-paksign-data")
    ds += [f"{user}/rumooz-rep-data", f"{user}/{data_dataset}", *ck_data]
    return {"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug.replace('-', '_')}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": ds, "competition_sources": [],
            "kernel_sources": ck_kern + ([resume_kernel] if resume_kernel else [])}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("look", "stage1"), default="look")
    ap.add_argument("--commit", help="the freeze commit the code bundle is built from (git archive); required for --code")
    ap.add_argument("--user", default="alifsayali")
    ap.add_argument("--code-dataset", default=CODE_SLUG)
    ap.add_argument("--data-dataset", default=DATA_SLUG)
    ap.add_argument("--ckpt-source", action="append", default=[])
    ap.add_argument("--resume-kernel")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hard-stop-h", type=float, default=7.0, help="wall-time hard stop (plan §10: 7 h)")
    ap.add_argument("--no-code", action="store_true", help="skip the code bundle and its pre-flight")
    ap.add_argument("--no-data", action="store_true", help="skip the data staging folder")
    ap.add_argument("--grid", help="(testing only) another grid YAML for the pre-flight, repo-relative")
    ap.add_argument("--out", help="folder for the kernel and staging folders (default kaggle_upload/rep12)")
    a = ap.parse_args(argv)
    d = rc.design(a.mode)
    out = Path(a.out) if a.out else OUT
    if not a.no_data:
        build_data(a.user, out / a.data_dataset, d)
    if not a.no_code:
        if not a.commit:
            ap.error("--commit is required to build the code bundle (the bundle comes from git, not the working tree)")
        build_code(a.user, out / f"code_{a.user}", a.commit, a.grid or grid_rel(d))
    m6k = _load("m6_kaggle_kernels", ROOT / "scripts" / "m6_kaggle_kernels.py")
    meta = kernel_meta(d, a.user, a.code_dataset, a.data_dataset,
                       a.ckpt_source or [DEFAULT_CKPT.format(user=a.user)], a.resume_kernel)
    m6k.write_kernel(out / a.user / SLUG[d["mode"]], meta, ft_steps(d, a.workers), [],   # no summary file: sealed
                     a.code_dataset, gpu=True, hard_stop_h=a.hard_stop_h)


if __name__ == "__main__":
    main()
