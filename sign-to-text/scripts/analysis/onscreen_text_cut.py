r"""Cut one clip per cleaned on-screen sentence of the lesson videos (0.3 s of margin on both sides).

    .venv-tasks\Scripts\python -I scripts\analysis\onscreen_text_cut.py <videos dir> <_sentences_clean.csv> <out dir>

Clips are named <video id>_<k>.mp4 (k of the csv). Existing clips are kept. Local files only.
"""
import collections
import csv
import sys
from pathlib import Path

import cv2

vdir, table, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MARGIN = 0.3
out.mkdir(parents=True, exist_ok=True)
by = collections.defaultdict(list)
for r in csv.DictReader(open(table, encoding="utf-8")):
    by[r["video"]].append((int(r["k"]), float(r["start_s"]), float(r["end_s"])))
n_new = n_old = 0
for vid, segs in sorted(by.items()):
    todo = [(k, a, b) for k, a, b in segs if not (out / f"{vid}_{k:03d}.mp4").exists()]
    n_old += len(segs) - len(todo)
    if not todo:
        continue
    cap = cv2.VideoCapture(str(vdir / f"{vid}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    spans = sorted((max(0, int((a - MARGIN) * fps)), int((b + MARGIN) * fps), k) for k, a, b in todo)
    writers, fi, last = {}, 0, max(s[1] for s in spans)
    while fi <= last:
        ok, fr = cap.read()
        if not ok:
            break
        for a, b, k in spans:
            if a <= fi <= b:
                if k not in writers:
                    writers[k] = cv2.VideoWriter(str(out / f"{vid}_{k:03d}.part.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (W, H))
                writers[k].write(fr)
            elif fi > b and k in writers and writers[k] is not None:
                writers[k].release()
                (out / f"{vid}_{k:03d}.part.mp4").replace(out / f"{vid}_{k:03d}.mp4")
                writers[k] = None
                n_new += 1
        fi += 1
    for k, w in writers.items():
        if w is not None:
            w.release()
            (out / f"{vid}_{k:03d}.part.mp4").replace(out / f"{vid}_{k:03d}.mp4")
            n_new += 1
    cap.release()
    print(vid, len(todo), "clips", flush=True)
print("new clips", n_new, "| already there", n_old)
