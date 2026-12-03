r"""Find the sentences written on screen in lesson videos, with their times (Windows OCR, English lines only).

The channel writes each sentence (English, with Urdu under it) at the top of the picture while it is signed, on
the left or on the right. This script reads the top part of a frame five times per second, keeps the English
lines, and joins neighbouring frames with the same text into one segment.

    D:\tools\ytdlp_env\Scripts\python -I scripts\analysis\onscreen_text_ocr.py <video or folder> <out dir>

Writes <out>/<video id>_ocr.csv (k, start_s, end_s, n_reads, text) per video and, at the end,
<out>/_all_segments.csv. Videos with an existing csv are skipped. Nothing is cut here.
"""
import csv
import difflib
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import winocr

STEP_S = 0.2
TOP = 0.34                    # only text in the top 34 % of the picture
GAP_S = 0.7                   # a segment survives this long without a reading
MIN_LEN_S = 1.0
DROP = re.compile(r"^(psl|share|subscribe[d]?|like|pakistan sign language|sign language|pakistan|comment|"
                  r"episodes? ?\d*|thanks?( you)?( for watching)?)$", re.I)


def norm(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9' ?!.,-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def read_text(frame) -> str:
    h = frame.shape[0]
    top = frame[: int(h * TOP)]
    r = winocr.recognize_cv2_sync(top, "en")
    lines = []
    for ln in r["lines"]:
        t = norm(ln["text"])
        if len(re.sub(r"[^A-Za-z]", "", t)) < 2 or DROP.match(t.strip(" ?.!")):
            continue
        y = min(w["bounding_rect"]["y"] for w in ln["words"])
        lines.append((y, t))
    return " ".join(t for _, t in sorted(lines))


def same(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.75


def one_video(video: Path, out: Path) -> list:
    dst = out / f"{video.stem}_ocr.csv"
    if dst.exists():
        return list(csv.DictReader(open(dst, encoding="utf-8")))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    every = max(1, round(STEP_S * fps))
    reads, fi = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if fi % every == 0:
            ok, fr = cap.retrieve()
            if ok:
                reads.append((fi / fps, read_text(fr)))
        fi += 1
    cap.release()
    segs, cur = [], None       # cur = [start, last_seen, [texts]]
    for t, txt in reads:
        if cur and txt and same(Counter(cur[2]).most_common(1)[0][0], txt):
            cur[1] = t
            cur[2].append(txt)
            continue
        if cur and not txt and t - cur[1] <= GAP_S:
            continue
        if cur:
            segs.append(cur)
            cur = None
        if txt:
            cur = [t, t, [txt]]
    if cur:
        segs.append(cur)
    merged = []                # the same sentence read again after a short break is one segment
    for a, b, texts in segs:
        if merged and a - merged[-1][1] <= 2.0 and same(Counter(merged[-1][2]).most_common(1)[0][0],
                                                        Counter(texts).most_common(1)[0][0]):
            merged[-1][1] = b
            merged[-1][2] += texts
        else:
            merged.append([a, b, list(texts)])
    segs = merged
    rows = []
    for a, b, texts in segs:
        if b - a + STEP_S >= MIN_LEN_S:
            rows.append({"video": video.stem, "k": len(rows), "start_s": f"{a:.2f}", "end_s": f"{b + STEP_S:.2f}",
                         "n_reads": len(texts), "text": Counter(texts).most_common(1)[0][0]})
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "k", "start_s", "end_s", "n_reads", "text"])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dst)
    print(f"{video.stem}: {n / fps:.0f} s, {len(reads)} frames read, {len(rows)} segments", flush=True)
    return rows


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    videos = [src] if src.is_file() else sorted(src.glob("*.mp4"))
    t0, allrows = time.time(), []
    for v in videos:
        try:
            allrows += one_video(v, out)
        except Exception as e:  # one bad file must not stop the rest
            print(f"{v.stem}: FAILED {type(e).__name__}: {e}", flush=True)
    with open(out / "_all_segments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "k", "start_s", "end_s", "n_reads", "text"])
        w.writeheader()
        w.writerows(allrows)
    print(f"{len(videos)} videos, {len(allrows)} segments, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
