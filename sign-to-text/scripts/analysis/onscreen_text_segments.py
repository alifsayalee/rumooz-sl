r"""Trial tool: find the stretches of a lesson video during which the on-screen sentence stays the same.

The channel writes each sentence (English + Urdu) at the top left of the picture while it is signed. This
script looks only at the top-left band (text, no face), marks dark pixels, and starts a new segment when that
mask changes and stays changed. It writes
  <out>/<video id>_segments.csv   (k, start_s, end_s, n_frames, ink)
  <out>/<video id>_text_<n>.jpg   (sheets of the text band only, one tile per segment, for reading the text)
  <out>/clips/<video id>_<k>.mp4  (one clip per segment, with --clips)

    .venv-tasks\Scripts\python -I scripts\analysis\onscreen_text_segments.py <video> <out dir> [--clips]
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

video, out = Path(sys.argv[1]), Path(sys.argv[2])
want_clips = "--clips" in sys.argv
out.mkdir(parents=True, exist_ok=True)
X1, Y1 = 0.44, 0.17          # text band: left 44 % of the width, top 17 % of the height
MIN_LEN_S = 1.0              # a sentence is on screen at least this long
STABLE = 4                   # frames a new mask must hold

cap = cv2.VideoCapture(str(video))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
W, H = int(cap.get(3)), int(cap.get(4))
masks, bands = [], []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    band = fr[: int(H * Y1), : int(W * X1)]
    g = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    m = cv2.resize((g < 80).astype(np.uint8) * 255, (160, 48), interpolation=cv2.INTER_AREA) > 60
    masks.append(m)
    bands.append(cv2.resize(band, (420, int(420 * band.shape[0] / band.shape[1]))))
cap.release()
n = len(masks)


def same(a, b):
    u = (a | b).sum()
    return True if u < 12 else (a & b).sum() / u > 0.55


segs, start, ref = [], 0, masks[0]
i = 1
while i < n:
    if not same(ref, masks[i]):
        j = i
        while j < n and j < i + STABLE and same(masks[i], masks[j]):
            j += 1
        if j - i >= STABLE or j == n:
            segs.append((start, i - 1))
            start, ref = i, masks[min(i + STABLE - 1, n - 1)]
            i += STABLE
            continue
    i += 1
segs.append((start, n - 1))
rows = []
for a, b in segs:
    ink = int(np.mean([masks[t].sum() for t in range(a, b + 1)]))
    if (b - a + 1) / fps >= MIN_LEN_S and ink >= 40:
        rows.append((a, b, ink))
vid = video.stem
with open(out / f"{vid}_segments.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["k", "start_s", "end_s", "n_frames", "ink"])
    for k, (a, b, ink) in enumerate(rows):
        w.writerow([k, f"{a / fps:.2f}", f"{b / fps:.2f}", b - a + 1, ink])
        print(k, f"{a / fps:6.2f} {b / fps:6.2f}", b - a + 1, ink)
tiles = []
for k, (a, b, ink) in enumerate(rows):
    t = bands[(a + b) // 2].copy()
    cv2.rectangle(t, (0, t.shape[0] - 20), (150, t.shape[0]), (0, 0, 0), -1)
    cv2.putText(t, f"#{k} {a / fps:.1f}-{b / fps:.1f}s", (3, t.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1)
    tiles.append(t)
for s in range(0, len(tiles), 24):
    chunk = tiles[s:s + 24]
    while len(chunk) % 3:
        chunk.append(np.zeros_like(chunk[0]))
    cv2.imwrite(str(out / f"{vid}_text_{s // 24}.jpg"),
                np.vstack([np.hstack(chunk[j:j + 3]) for j in range(0, len(chunk), 3)]))
if want_clips:
    (out / "clips").mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fi, k, wr = 0, 0, None
    while k < len(rows):
        ok, fr = cap.read()
        if not ok:
            break
        a, b, _ = rows[k]
        if fi == a:
            wr = cv2.VideoWriter(str(out / "clips" / f"{vid}_{k:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (W, H))
        if a <= fi <= b:
            wr.write(fr)
        if fi == b:
            wr.release()
            k += 1
        fi += 1
    cap.release()
print(f"{vid}: {n} frames at {fps} fps, {len(rows)} text segments")
