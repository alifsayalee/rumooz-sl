r"""Stage H (Addendum 66): the code archive for the Kaggle sessions.

    .venv\Scripts\python -I scripts\psl_sent\h_code_archive.py

Writes kaggle_upload/psl_sent_h/dataset/psl_sent_h_code.bin: a zip under another name (Kaggle unpacks .zip files)
with every module of rumooz_ml/psl_sent, the stage-H scripts, the two helper scripts whose rules the pack uses
unchanged (psl_data_common.py: the cut rule; rep12_fix_glitches.py with rep12_common.py: the repair rule) and
h_manifest.json (the SHA-256 of every file, checked by the driver after unpacking).
The pack session runs from this archive. The training sessions run the FROZEN stage-X archive and copy only
rumooz_ml/psl_sent/h_data.py and scripts/psl_sent/h_train_run.py into it. No data file is in the archive.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle_upload/psl_sent_h/dataset/psl_sent_h_code.bin"
OTHER = ["rumooz_ml/__init__.py", "scripts/psl_sent/h_fetch_pack.py", "scripts/psl_sent/h_train_run.py",
         "scripts/psl_sent/h3_train_run.py", "scripts/psl_sent/h4_train_run.py",
         "scripts/psl_sent/h5_train_run.py", "scripts/psl_sent/h6_train_run.py", "scripts/psl_sent/psl_data_common.py", "scripts/rep12_fix_glitches.py", "scripts/rep12_common.py"]
MANIFEST = "h_manifest.json"


def main() -> int:
    files = sorted((ROOT / "rumooz_ml/psl_sent").glob("*.py")) + [ROOT / p for p in OTHER]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        print(f"REFUSED: files missing: {missing}")
        return 2
    man = {"files": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zi = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, p.read_bytes())
        zi = zipfile.ZipInfo(MANIFEST, date_time=(1980, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zi, json.dumps(man, indent=1))
    tmp.replace(OUT)
    print(f"{OUT.relative_to(ROOT).as_posix()}: {len(files)} files, {OUT.stat().st_size / 1e3:.0f} kB, sha256 "
          f"{hashlib.sha256(OUT.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
