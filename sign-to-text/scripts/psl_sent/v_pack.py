r"""Stage V (PSL_SENTENCE_PLAN.md, Addendum 35): the code archive for Kaggle, a local copy unpacked as the Kaggle driver
unpacks it, and the Kaggle folders.

    .venv\Scripts\python -I scripts\psl_sent\v_pack.py                     kaggle_upload\psl_sent_v\psl_sent_v_code.bin
    .venv\Scripts\python -I scripts\psl_sent\v_pack.py --unpack-to <dir>    also: the archive unpacked into <dir> (empty)
                                                                          and checked against its manifest
    .venv\Scripts\python -I scripts\psl_sent\v_pack.py --kaggle-folders    also kaggle_upload\psl_sent_v\{dataset,
                                                                          kernel_v_cpu, kernel_v_gpu} (not uploaded)

The archive is a zip under the name .bin (Kaggle unpacks .zip files). It is SELF-CONTAINED: every file of the frozen
stage-K, stage-L and stage-W code archives (FROZEN_ARCHIVES) plus the stage-V files (V_FILES). The frozen files are
taken from the repo and must be byte for byte the files of their own archives (else the build is refused), so the
Kaggle runs use exactly the frozen code. v_manifest.json in the archive lists the SHA-256 of every file (the driver
checks it). Fixed time stamps, so the same files give the same bytes. Nothing here reads points or models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

CODE_ARCHIVE = "kaggle_upload/psl_sent_v/psl_sent_v_code.bin"
FROZEN_ARCHIVES = ["kaggle_upload/psl_sent_k/psl_sent_k_code.bin", "kaggle_upload/psl_sent_l/psl_sent_l_code.bin",
                   "kaggle_upload/psl_sent_w/psl_sent_w_code.bin"]
V_FILES = ["rumooz_ml/psl_sent/v_data.py", "scripts/psl_sent/v_train_run.py", "scripts/psl_sent/v_run_grid.py",
           "scripts/psl_sent/v_score_runs.py", "scripts/psl_sent/v_kaggle_driver.py", "scripts/psl_sent/v_pack.py"]
MANIFEST = "v_manifest.json"
# files the stage-V code needs at run time (checked after unpacking)
NEEDED = ["rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/l_data.py", "rumooz_ml/psl_sent/w_data.py",
          "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/d_compose.py", "rumooz_ml/psl_sent/b_data.py",
          "rumooz_ml/psl_sent/pack.py", "rumooz_ml/psl_sent/features.py", "rumooz_ml/psl_sent/model.py",
          "rumooz_ml/psl_sent/compose.py", "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py",
          "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/l_train_run.py", "scripts/psl_sent/w_train_run.py",
          "configs/psl_sent/k_splits.json", "configs/psl_sent/w_curve.json", "configs/psl_sent/d_signers.json",
          "configs/psl_sent/d_words.csv"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect() -> tuple[dict, dict, list[str]]:
    """-> (path -> bytes, path -> the frozen archive that holds it, problems). The frozen files come from the repo
    and are compared with their archive's bytes."""
    files, origin, problems = {}, {}, []
    for arch in FROZEN_ARCHIVES:
        ap = ROOT / arch
        if not ap.exists():
            problems.append(f"{arch} missing")
            continue
        with zipfile.ZipFile(ap) as zf:
            for n in zf.namelist():
                if n.endswith("/"):
                    continue
                want = zf.read(n)
                rp = ROOT / n
                if not rp.exists():
                    problems.append(f"{n} (in {arch}) missing in the repo")
                    continue
                got = rp.read_bytes()
                if got != want:
                    problems.append(f"{n}: the repo's file differs from the one in {arch}")
                    continue
                if n in files and files[n] != got:
                    problems.append(f"{n}: two frozen archives hold different versions")
                    continue
                files[n] = got
                origin.setdefault(n, arch)
    for n in V_FILES:
        rp = ROOT / n
        if not rp.exists():
            problems.append(f"{n} missing")
            continue
        if n in files:
            problems.append(f"{n} is also in a frozen archive")
            continue
        files[n] = rp.read_bytes()
        origin[n] = "stage V (new)"
    missing = [n for n in NEEDED if n not in files]
    if missing:
        problems.append(f"needed files not collected: {missing}")
    return files, origin, problems


def build(out: Path) -> int:
    files, origin, problems = collect()
    if problems:
        print("REFUSED: " + "; ".join(problems))
        return 2
    manifest = {"plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 35", "made_by": "scripts/psl_sent/v_pack.py",
                "frozen_archives": {a: sha256(ROOT / a) for a in FROZEN_ARCHIVES},
                "files": {n: sha256_bytes(b) for n, b in sorted(files.items())},
                "origin": dict(sorted(origin.items()))}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for n, b in sorted(files.items()) + [(MANIFEST, (json.dumps(manifest, indent=1) + "\n").encode("utf-8"))]:
            zi = zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, b)
    tmp.replace(out)
    print(f"code archive {out}: {len(files)} files + {MANIFEST}, {out.stat().st_size / 1e3:.1f} kB, sha256 {sha256(out)}")
    for n in V_FILES:
        print(f"  {n}  {manifest['files'][n]}")
    print(f"  frozen files: {sum(1 for v in origin.values() if v != 'stage V (new)')} (each equal to its archive's copy)")
    return 0


def unpack(archive: Path, dest: Path) -> int:
    """As v_kaggle_driver.py: unpack the archive and check every file against the manifest."""
    if dest.exists() and any(dest.iterdir()):
        print(f"REFUSED: {dest} is not empty")
        return 2
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
        names = sorted(n for n in zf.namelist() if not n.endswith("/"))
    man = json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
    bad = [p for p, h in man["files"].items() if not (dest / p).is_file() or sha256(dest / p) != h]
    extra = sorted(set(names) - set(man["files"]) - {MANIFEST})
    if bad or extra:
        print(f"REFUSED: the archive does not match its manifest: {bad} {extra}")
        return 2
    missing = [p for p in NEEDED + V_FILES if not (dest / p).is_file()]
    if missing:
        print(f"REFUSED: files missing after unpacking: {missing}")
        return 2
    print(f"unpacked {len(names)} files -> {dest}; manifest checked")
    return 0


KAGGLE_USER = "alifsayali"
V_DATASET = "rumooz-psl-sent-v-code"
SOURCES = ["rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", "rumooz-psl-sent-w-data", V_DATASET]
REHEARSAL_LINE = "REHEARSAL = False                           # True: the short CPU rehearsal; False: the 77 runs on GPU"


def kaggle_folders(archive: Path) -> int:
    """kaggle_upload/psl_sent_v/{dataset, kernel_v_cpu, kernel_v_gpu}. Nothing is uploaded here."""
    base = ROOT / "kaggle_upload" / "psl_sent_v"
    ds = base / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / archive.name).write_bytes(archive.read_bytes())
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": V_DATASET, "id": f"{KAGGLE_USER}/{V_DATASET}", "licenses": [{"name": "other"}]}, indent=2) + "\n",
        encoding="utf-8")
    drv = (HERE / "v_kaggle_driver.py").read_text(encoding="utf-8")
    if drv.count(REHEARSAL_LINE) != 1:
        print("REFUSED: the REHEARSAL line of v_kaggle_driver.py is not where v_pack.py expects it")
        return 2
    for rehearsal, name, gpu in ((True, "rumooz-psl-sent-v-cpu", False), (False, "rumooz-psl-sent-v", True)):
        kd = base / ("kernel_v_gpu" if gpu else "kernel_v_cpu")
        kd.mkdir(parents=True, exist_ok=True)
        line = REHEARSAL_LINE.replace("REHEARSAL = False", f"REHEARSAL = {rehearsal}", 1)
        (kd / "driver.py").write_text(drv.replace(REHEARSAL_LINE, line), encoding="utf-8", newline="\n")
        meta = {"id": f"{KAGGLE_USER}/{name}", "title": name, "code_file": "driver.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
                "dataset_sources": [f"{KAGGLE_USER}/{s}" for s in SOURCES],
                "competition_sources": [], "kernel_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"kernel folder {kd} (REHEARSAL {rehearsal}, GPU {gpu}); driver sha256 {sha256(kd / 'driver.py')}")
    print(f"dataset folder {ds}: {sorted(p.name for p in ds.iterdir())}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / CODE_ARCHIVE))
    ap.add_argument("--unpack-to", default=None)
    ap.add_argument("--kaggle-folders", action="store_true", help="also the dataset and kernel folders for upload")
    a = ap.parse_args(argv)
    rc = build(Path(a.out))
    if rc:
        return rc
    if a.kaggle_folders:
        rc = kaggle_folders(Path(a.out))
        if rc:
            return rc
    if not a.unpack_to:
        return 0
    return unpack(Path(a.out), Path(a.unpack_to))


if __name__ == "__main__":
    sys.exit(main())
