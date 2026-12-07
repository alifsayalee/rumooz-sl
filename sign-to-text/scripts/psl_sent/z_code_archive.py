r"""Stage Z (Addendum 63): the code archive for the Kaggle sessions.

    .venv\Scripts\python -I scripts\psl_sent\z_code_archive.py

Writes kaggle_upload/psl_sent_z/dataset/psl_sent_z_code.bin: a zip under another name (Kaggle unpacks .zip files)
with every module of rumooz_ml/psl_sent, the few scripts the pack and the starting-model runs import, the stage-P
outputs file and z_manifest.json (the SHA-256 of every file, checked by the driver after unpacking).
The stage-X runs of stage Z do NOT use this archive: they run the frozen stage-X archive unchanged.
No ASL Citizen file is in the archive.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle_upload/psl_sent_z/dataset/psl_sent_z_code.bin"
SCRIPTS = ["b_train_run.py", "k_train_run.py", "z_train_run.py", "z_pack_aslc.py"]
OTHER = ["rumooz_ml/__init__.py", "configs/psl_sent/p_outputs.json"]
MANIFEST = "z_manifest.json"


def main() -> int:
    files = sorted((ROOT / "rumooz_ml/psl_sent").glob("*.py")) + [ROOT / "scripts/psl_sent" / n for n in SCRIPTS] + \
        [ROOT / p for p in OTHER]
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
