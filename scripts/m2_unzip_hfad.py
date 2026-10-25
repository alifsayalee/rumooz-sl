"""M2: unzip the HFAD release assets (flat zips) into data/raw/hfad and data/raw/hfad_ref_landmarks_csv."""
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for z, dst in [("pk-hfad-1.videos-mp4.zip", "data/raw/hfad"),
               ("pk-hfad-1.landmarks-mediapipe-image-csv.zip", "data/raw/hfad_ref_landmarks_csv")]:
    zf = zipfile.ZipFile(ROOT / "data/raw/_hfad_dl" / z)
    bad = [n for n in zf.namelist() if os.path.basename(n) != n or ".." in n]
    assert not bad, bad[:3]
    (ROOT / dst).mkdir(parents=True, exist_ok=True)
    zf.extractall(ROOT / dst)
    print(dst, len(os.listdir(ROOT / dst)))
