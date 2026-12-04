r"""Stage L (PSL_SENTENCE_PLAN.md, Addendum 29.4): the code archive for Kaggle, and a local copy laid out as the Kaggle
driver lays it out (for the rehearsal on the laptop).

    .venv\Scripts\python -I scripts\psl_sent\l_pack.py                     kaggle_upload\psl_sent_l\psl_sent_l_code.bin
    .venv\Scripts\python -I scripts\psl_sent\l_pack.py --unpack-to <dir>    also: the stage-K archive unpacked into <dir>
                                                                           and the stage-L files laid over it
    .venv\Scripts\python -I scripts\psl_sent\l_pack.py --kaggle-folders    also kaggle_upload\psl_sent_l\{dataset,
                                                                           kernel_l_cpu, kernel_l_gpu} (not uploaded)

The archive is a zip under the name .bin (Kaggle unpacks .zip files) holding ONLY the stage-L files (CODE_FILES); it
is laid over the unpacked frozen stage-K archive (kaggle_upload/psl_sent_k/psl_sent_k_code.bin). Fixed time stamps, so
the same files give the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

CODE_ARCHIVE = "kaggle_upload/psl_sent_l/psl_sent_l_code.bin"
K_ARCHIVE = "kaggle_upload/psl_sent_k/psl_sent_k_code.bin"
CODE_FILES = ["rumooz_ml/psl_sent/l_data.py", "scripts/psl_sent/l_train_run.py", "scripts/psl_sent/l_run_grid.py",
              "scripts/psl_sent/l_score_runs.py", "scripts/psl_sent/l_kaggle_driver.py", "scripts/psl_sent/l_pack.py"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(out: Path) -> int:
    files = [ROOT / p for p in CODE_FILES]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        print(f"REFUSED: code files missing: {missing}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zi = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, p.read_bytes())
    tmp.replace(out)
    print(f"code archive {out}: {len(files)} files, {out.stat().st_size / 1e3:.1f} kB, sha256 {sha256(out)}")
    for p in CODE_FILES:
        print(f"  {p}  {sha256(ROOT / p)}")
    return 0


def lay_over(k_archive: Path, l_archive: Path, dest: Path) -> int:
    """As l_kaggle_driver.py: unpack the stage-K archive, then extract only the l_*.py files of the stage-L archive,
    refusing when the stage-K archive holds other versions of them."""
    if dest.exists() and any(dest.iterdir()):
        print(f"REFUSED: {dest} is not empty")
        return 2
    zipfile.ZipFile(k_archive).extractall(dest)
    with zipfile.ZipFile(l_archive) as zf:
        mine = [n for n in zf.namelist() if os.path.basename(n).startswith("l_") and n.endswith(".py")]
        clash = [n for n in mine if (dest / n).exists() and (dest / n).read_bytes() != zf.read(n)]
        if clash:
            print(f"REFUSED: the stage-K archive holds other versions of {clash}")
            return 2
        for n in mine:
            zf.extract(n, dest)
    print(f"laid out {k_archive.name} + {len(mine)} stage-L files -> {dest}")
    return 0


KAGGLE_USER = "alifsayali"
L_DATASET = "rumooz-psl-sent-l-code"
K_DATASET = "rumooz-psl-sent-k-data"


def kaggle_folders(archive: Path) -> int:
    """kaggle_upload/psl_sent_l/{dataset, kernel_l_cpu, kernel_l_gpu}: the dataset folder (the archive + metadata) and
    the two kernels (the driver with STAGE cpu_rehearsal / grid + metadata). Nothing is uploaded here."""
    base = ROOT / "kaggle_upload" / "psl_sent_l"
    ds = base / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / archive.name).write_bytes(archive.read_bytes())
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": L_DATASET, "id": f"{KAGGLE_USER}/{L_DATASET}", "licenses": [{"name": "other"}]}, indent=2) + "\n",
        encoding="utf-8")
    drv = (HERE / "l_kaggle_driver.py").read_text(encoding="utf-8")
    line = 'STAGE = "grid"                              # "grid" or "cpu_rehearsal"'
    if drv.count(line) != 1:
        print("REFUSED: the STAGE line of l_kaggle_driver.py is not where l_pack.py expects it")
        return 2
    for stage, name, gpu in (("cpu_rehearsal", "rumooz-psl-sent-l-cpu", False), ("grid", "rumooz-psl-sent-l", True)):
        kd = base / ("kernel_l_gpu" if gpu else "kernel_l_cpu")
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "driver.py").write_text(drv.replace(line, line.replace('"grid"', f'"{stage}"', 1)), encoding="utf-8",
                                      newline="\n")
        meta = {"id": f"{KAGGLE_USER}/{name}", "title": name, "code_file": "driver.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
                "dataset_sources": [f"{KAGGLE_USER}/{K_DATASET}", f"{KAGGLE_USER}/{L_DATASET}"],
                "competition_sources": [], "kernel_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"kernel folder {kd} (STAGE {stage}, GPU {gpu}); driver sha256 {sha256(kd / 'driver.py')}")
    print(f"dataset folder {ds}")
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
    return lay_over(ROOT / K_ARCHIVE, Path(a.out), Path(a.unpack_to))


if __name__ == "__main__":
    sys.exit(main())
