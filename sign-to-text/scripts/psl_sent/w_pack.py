r"""Stage W (PSL_SENTENCE_PLAN.md, Addendum 31): the two config documents, the code archive for Kaggle, a local copy laid
out as the Kaggle driver lays it out, and the Kaggle folders.

    .venv\Scripts\python -I scripts\psl_sent\w_pack.py --make-configs      configs/psl_sent/w_curve.json and
                                                                          w_paksign_plus.json (pack columns only, no
                                                                          points), then the archive
    .venv\Scripts\python -I scripts\psl_sent\w_pack.py                     kaggle_upload\psl_sent_w\psl_sent_w_code.bin
    .venv\Scripts\python -I scripts\psl_sent\w_pack.py --unpack-to <dir>    also: the stage-K archive unpacked into <dir>,
                                                                          the stage-L files (l_*.py) and then every
                                                                          file of the stage-W archive laid over it
    .venv\Scripts\python -I scripts\psl_sent\w_pack.py --kaggle-folders    also kaggle_upload\psl_sent_w\{dataset,
                                                                          kernel_w_cpu, kernel_w_gpu} (not uploaded)

The archive is a zip under the name .bin (Kaggle unpacks .zip files) holding the stage-W files and the repo files they
need that the stage-K and stage-L archives do not hold (CODE_FILES; checked by --unpack-to / the driver: a file that
an earlier archive holds in ANOTHER version is refused). Fixed time stamps, so the same files give the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

CODE_ARCHIVE = "kaggle_upload/psl_sent_w/psl_sent_w_code.bin"
K_ARCHIVE = "kaggle_upload/psl_sent_k/psl_sent_k_code.bin"
L_ARCHIVE = "kaggle_upload/psl_sent_l/psl_sent_l_code.bin"
CODE_FILES = ["rumooz_ml/psl_sent/w_data.py", "scripts/psl_sent/w_train_run.py", "scripts/psl_sent/w_run_grid.py",
              "scripts/psl_sent/w_score_runs.py", "scripts/psl_sent/w_kaggle_driver.py", "scripts/psl_sent/w_pack.py",
              "configs/psl_sent/w_curve.json", "configs/psl_sent/w_paksign_plus.json",
              "configs/psl_sent/d_signers.json", "configs/psl_sent/d_words.csv"]
# files the stage-W code imports that must come from the stage-K / stage-L archives (checked after laying out)
NEEDED_FROM_K_L = ["rumooz_ml/psl_sent/k_data.py", "rumooz_ml/psl_sent/d_data.py", "rumooz_ml/psl_sent/d_compose.py",
                   "rumooz_ml/psl_sent/b_data.py", "rumooz_ml/psl_sent/pack.py", "rumooz_ml/psl_sent/features.py",
                   "rumooz_ml/psl_sent/model.py", "rumooz_ml/psl_sent/compose.py", "rumooz_ml/psl_sent/l_data.py",
                   "scripts/psl_sent/b_train_run.py", "scripts/psl_sent/b_run_grid.py", "scripts/psl_sent/k_train_run.py",
                   "scripts/psl_sent/l_train_run.py", "configs/psl_sent/k_splits.json"]
C1_NAME = "C1_ALL_seed0_model.bin"
PACK_B = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
PACK_EXTRA = "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
K_SPLITS = "configs/psl_sent/k_splits.json"
D_SIGNERS = "configs/psl_sent/d_signers.json"
D_WORDS = "configs/psl_sent/d_words.csv"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def make_configs() -> int:
    from rumooz_ml.psl_sent.w_data import W_CURVE, W_PLUS, check_w34_inputs, curve_doc_from, plus_doc_from
    signers, rows, problems = check_w34_inputs(ROOT / PACK_EXTRA, ROOT / D_SIGNERS, ROOT / D_WORDS)
    if problems:
        print("REFUSED: " + "; ".join(problems))
        return 2
    cd = curve_doc_from(ROOT / PACK_EXTRA, ROOT / D_SIGNERS, signers, rows)
    write_json(ROOT / W_CURVE, cd)
    pd = plus_doc_from(ROOT / PACK_B, ROOT / PACK_EXTRA, ROOT / K_SPLITS, signers, rows)
    write_json(ROOT / W_PLUS, pd)
    print(f"wrote {W_CURVE} ({sha256(ROOT / W_CURVE)}) and {W_PLUS} ({sha256(ROOT / W_PLUS)})")
    return 0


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


def lay_over(k_archive: Path, l_archive: Path, w_archive: Path, dest: Path) -> int:
    """As w_kaggle_driver.py: unpack the stage-K archive, extract only the l_*.py files of the stage-L archive (as the
    stage-L driver does), then every file of the stage-W archive; refuse when an earlier archive holds another version
    of a file."""
    if dest.exists() and any(dest.iterdir()):
        print(f"REFUSED: {dest} is not empty")
        return 2
    zipfile.ZipFile(k_archive).extractall(dest)
    for arch, pick in ((l_archive, lambda n: os.path.basename(n).startswith("l_") and n.endswith(".py")),
                       (w_archive, lambda n: not n.endswith("/"))):
        with zipfile.ZipFile(arch) as zf:
            mine = [n for n in zf.namelist() if pick(n)]
            clash = [n for n in mine if (dest / n).exists() and (dest / n).read_bytes() != zf.read(n)]
            if clash:
                print(f"REFUSED: an earlier archive holds other versions of {clash} ({arch.name})")
                return 2
            for n in mine:
                zf.extract(n, dest)
        print(f"laid {len(mine)} files of {arch.name} over {dest}")
    missing = [p for p in NEEDED_FROM_K_L + CODE_FILES if not (dest / p).is_file()]
    if missing:
        print(f"REFUSED: files missing after laying out: {missing}")
        return 2
    same = [p for p in NEEDED_FROM_K_L if (ROOT / p).exists() and sha256(ROOT / p) != sha256(dest / p)]
    if same:
        print(f"NOTE: these files differ between the repo and the archives (the archives' versions are used): {same}")
    print(f"laid out -> {dest}")
    return 0


KAGGLE_USER = "alifsayali"
W_DATASET = "rumooz-psl-sent-w-data"
SOURCES = ["rumooz-psl-sent-b-data", "rumooz-psl-sent-k-data", "rumooz-psl-sent-l-code", W_DATASET]


def kaggle_folders(archive: Path) -> int:
    """kaggle_upload/psl_sent_w/{dataset, kernel_w_cpu, kernel_w_gpu}. Nothing is uploaded here."""
    from rumooz_ml.psl_sent.w_data import C1_MODEL, C1_MODEL_SHA256
    base = ROOT / "kaggle_upload" / "psl_sent_w"
    ds = base / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / archive.name).write_bytes(archive.read_bytes())
    c1 = ROOT / C1_MODEL
    if sha256(c1) != C1_MODEL_SHA256:
        print(f"REFUSED: {c1} is not C1_ALL_seed0's model.pt (SHA-256 differs)")
        return 2
    if not (ds / C1_NAME).exists() or sha256(ds / C1_NAME) != C1_MODEL_SHA256:
        shutil.copyfile(c1, ds / C1_NAME)
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": W_DATASET, "id": f"{KAGGLE_USER}/{W_DATASET}", "licenses": [{"name": "other"}]}, indent=2) + "\n",
        encoding="utf-8")
    drv = (HERE / "w_kaggle_driver.py").read_text(encoding="utf-8")
    line = 'STAGE = "grid"                              # "grid" or "cpu_rehearsal"'
    if drv.count(line) != 1:
        print("REFUSED: the STAGE line of w_kaggle_driver.py is not where w_pack.py expects it")
        return 2
    for stage, name, gpu in (("cpu_rehearsal", "rumooz-psl-sent-w-cpu", False), ("grid", "rumooz-psl-sent-w", True)):
        kd = base / ("kernel_w_gpu" if gpu else "kernel_w_cpu")
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "driver.py").write_text(drv.replace(line, line.replace('"grid"', f'"{stage}"', 1)), encoding="utf-8",
                                      newline="\n")
        meta = {"id": f"{KAGGLE_USER}/{name}", "title": name, "code_file": "driver.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
                "dataset_sources": [f"{KAGGLE_USER}/{s}" for s in SOURCES],
                "competition_sources": [], "kernel_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"kernel folder {kd} (STAGE {stage}, GPU {gpu}); driver sha256 {sha256(kd / 'driver.py')}")
    print(f"dataset folder {ds}: {sorted(p.name for p in ds.iterdir())}; {C1_NAME} sha256 {sha256(ds / C1_NAME)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / CODE_ARCHIVE))
    ap.add_argument("--make-configs", action="store_true", help="(re)write w_curve.json and w_paksign_plus.json first")
    ap.add_argument("--unpack-to", default=None)
    ap.add_argument("--kaggle-folders", action="store_true", help="also the dataset and kernel folders for upload")
    a = ap.parse_args(argv)
    if a.make_configs:
        rc = make_configs()
        if rc:
            return rc
    rc = build(Path(a.out))
    if rc:
        return rc
    if a.kaggle_folders:
        rc = kaggle_folders(Path(a.out))
        if rc:
            return rc
    if not a.unpack_to:
        return 0
    return lay_over(ROOT / K_ARCHIVE, ROOT / L_ARCHIVE, Path(a.out), Path(a.unpack_to))


if __name__ == "__main__":
    sys.exit(main())
