"""M2: montage of the middle frame of 40 random HFAD clips (single-signer check). Run in .venv."""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
files = sorted((ROOT / "data/raw/hfad").glob("*.mp4"))
random.Random(7).shuffle(files)
tiles = []
for p in files[:40]:
    cap = cv2.VideoCapture(str(p))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // 2))
    ok, fr = cap.read()
    cap.release()
    fr = cv2.resize(fr, (240, 180))
    cv2.putText(fr, p.stem[10:30], (3, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(fr)
rows = [np.concatenate(tiles[i:i + 8], axis=1) for i in range(0, 40, 8)]
out = ROOT / "data/qc/m2/hfad_signer_check.jpg"
cv2.imwrite(str(out), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out)
