r"""Rebuild tests/fixtures/m1_traces.npz from the three M1 landmark files and videos.

Only what the splitter reads is kept (a few KB instead of ~1 MB per npz):
  <name>_pts    float16 (T, 4, 2)  x, y of pose 11, 12, 15, 16 (shoulders, wrists), NaN = missing
  <name>_hands  bool    (T, 2)     left / right hand detected
  <name>_luma   uint8   (T,)       mean grey level per frame (fade detection)
  <name>_fps    float64 ()

    .venv\Scripts\python tests\fixtures\make_m1_traces.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import hand_presence, load_clip  # noqa: E402

VIDEOS = {"book": "24-classroom/1273-book", "pen": "24-classroom/1306-pen", "red": "27-colors/1448-red"}
PTS = [11, 12, 15, 16]


def luma(video: Path) -> np.ndarray:
    import cv2

    cap, out = cv2.VideoCapture(str(video)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).mean())
    cap.release()
    return np.round(out).astype(np.uint8)


def main() -> None:
    arrays = {}
    for name, rel in VIDEOS.items():
        lm, meta = load_clip(ROOT / "data/landmarks/psl_dictionary" / f"{rel}.npz")
        arrays[f"{name}_pts"] = lm[:, PTS, :2].astype(np.float16)
        arrays[f"{name}_hands"] = hand_presence(lm)
        arrays[f"{name}_luma"] = luma(ROOT / "data/raw/psl_dictionary" / f"{rel}.mp4")
        arrays[f"{name}_fps"] = np.float64(meta["fps"])
    np.savez_compressed(Path(__file__).with_name("m1_traces.npz"), **arrays)


if __name__ == "__main__":
    main()
