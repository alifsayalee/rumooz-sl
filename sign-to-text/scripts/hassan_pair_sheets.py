r"""Hassan test set: three-row "same sign?" sheets per matched word (run in .venv).

Per matched word: data/qc/hassan/pairs/<wordId>-<slug>.jpg
  top     psl.org.pk clip, 6 frames from its active middle part (first / last 0.8 s skipped: fades), as in
          scripts/m2_pair_sheets.py
  middle  HFAD clip, 6 frames (5% margin each side)
  bottom  Hassan clip, 6 frames from the active signing (start_frame..end_frame of configs/hassan_test_pairs.csv;
          the whole caption segment if not finalized yet)
Overview pages: data/qc/hassan/pairs_overview_NN.jpg (8 words per page, 2 columns x 4 rows, half size).
No decision is made here; judgements go to configs/hassan_same_sign_pass1.csv.

Usage: .venv\Scripts\python scripts\hassan_pair_sheets.py [--only WORD_ID ...]
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m2_pair_sheets import FADE, HEAD, duration, row  # noqa: E402

OUT = ROOT / "data" / "qc" / "hassan"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    ours = {r["word_id"]: r for r in csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8"))}
    pairs = list(csv.DictReader(open(ROOT / "configs/hassan_test_pairs.csv", encoding="utf-8")))
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    made = []
    for r in pairs:
        if a.only and r["word_id"] not in a.only:
            continue
        o = ours[r["word_id"]]
        psl, hf, hs = ROOT / o["psl_path"], ROOT / o["hfad_path"] if o["hfad_path"] else None, ROOT / r["clip_path"]
        dp = duration(psl)
        a0, b0 = (FADE, dp - FADE) if dp > 2 * FADE + 1.5 else (0.25 * dp, 0.75 * dp)
        rows = [row(psl, a0, b0, f"psl.org.pk  {Path(o['psl_path']).stem}   clip {dp:.1f}s, active part {a0:.1f}-{b0:.1f}s")]
        if hf is not None and hf.exists():
            dh = duration(hf)
            rows.append(row(hf, 0.05 * dh, 0.95 * dh, f"HFAD  {o['hfad_gloss']}   clip {dh:.1f}s"))
        if not hs.exists():
            print("no Hassan clip yet:", hs)
            continue
        cap = cv2.VideoCapture(str(hs))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if r["start_frame"]:
            s, e = int(r["start_frame"]) / fps, (int(r["end_frame"]) + 1) / fps
        else:
            s, e = 0.0, duration(hs)
        rows.append(row(hs, s, e, f"Hassan  '{r['hassan_caption']}'  ({r['video_id']} {float(r['start']):.1f}-"
                                  f"{float(r['end']):.1f}s, match {r['match_quality']})"))
        head = np.full((HEAD, rows[0].shape[1], 3), 20, np.uint8)
        cv2.putText(head, f"word {r['word_id']}: {r['english_label']}   top psl.org.pk / middle HFAD / bottom Hassan",
                    (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        img = np.concatenate([head, *rows], axis=0)
        p = OUT / "pairs" / f"{r['word_id']}-{slug(r['english_label'])}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        made.append(p)
    print(len(made), "pair sheets")
    if a.only:
        return
    for old in OUT.glob("pairs_overview_*.jpg"):
        old.unlink()
    for pg in range(0, len(made), 8):
        tiles = []
        for p in made[pg:pg + 8]:
            im = cv2.imread(str(p))
            tiles.append(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA))
        h, w = max(t.shape[0] for t in tiles), tiles[0].shape[1]
        tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
        while len(tiles) < 8:
            tiles.append(np.zeros((h, w, 3), np.uint8))
        page = np.concatenate([np.concatenate(tiles[i:i + 2], axis=1) for i in range(0, 8, 2)], axis=0)
        op = OUT / f"pairs_overview_{pg // 8 + 1:02d}.jpg"
        cv2.imwrite(str(op), page, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(op, page.shape)


if __name__ == "__main__":
    main()
