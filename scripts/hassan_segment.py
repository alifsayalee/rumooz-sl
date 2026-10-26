r"""Segment Hassan Ahmad's PSL videos into words using the on-screen English caption (run in .venv).

For every video in data/raw/hassan/hassan_index.csv:
  pass 1  read the video sequentially; every ~0.2 s (--step) turn the caption region (right half of
          the frame, --roi) into a binary "white text" mask (bright, unsaturated pixels) and also record
          the mean absolute grey-level difference of that region to the previous sample (frame
          difference check). rumooz_ml.hassan.caption_runs groups the samples into runs of one unchanged
          caption (mask IoU with the previous sample >= 0.93; inside a caption it stays ~0.97-1.0, while
          similar captions overlap a lot: "5" -> "6" ~0.6-0.8, "6 Months" -> "9 Months" ~0.9). Over-splits
          are harmless: neighbouring runs with the same OCR text are merged again..
  pass 2  OCR (easyocr, English) on three frames of every run (25 / 50 / 75 %), cropped to the text;
          the reading with the highest mean confidence wins; neighbouring runs with the same text
          are merged.
  Segment = caption appearance -> caption change / disappearance (start_s = first sample of the
  run, end_s = first sample after it, both in video seconds).
Manual corrections: configs/hassan_segment_overrides.csv (video_id, start_s, action, caption_text,
new_start_s, new_end_s, note); action = relabel | drop | retime | add. They are applied by
scripts/hassan_match.py when it writes configs/hassan_segments.csv, so re-running this script never
loses them.

Outputs
  data/qc/hassan/segments_raw/<video_id>.csv   raw OCR segments (one per caption run)
  data/qc/hassan/segments_raw/<video_id>.npz   per-sample mask pixel counts, IoU, frame diff (QC)
  data/qc/hassan/sheets/<video_id>_NN.jpg      contact sheets: every segment, 3 frames + caption + times

Usage: .venv\Scripts\python scripts\hassan_segment.py [--only VIDEO_ID ...] [--no-ocr]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.hassan import caption_runs, merge_same_text, normalize_caption  # noqa: E402

RAW = ROOT / "data" / "raw" / "hassan"
QC = ROOT / "data" / "qc" / "hassan"
ROI = (0.42, 0.12, 0.99, 0.84)  # x0, y0, x1, y1 as fractions of the frame: right half, above the subtitle bar
SCALE = 0.25                    # masks are computed at quarter resolution
WHITE_MIN = 228                 # white caption text: every channel >= this (the grey "Time Duration" background
                                # reaches ~215 next to the signer; text is ~250)
IOU_THRESH = 0.93               # caption change when the text mask's IoU with the previous sample drops below this
# Not segmented: "Different Countries" is a vertical outdoor vlog (moving camera, crowd, caption in a box at the
# bottom), not the studio layout, and none of its country names is one of our 100 words.
# "COVID-19 in Signs" has magenta captions over magenta virus pictures: the white / black text mask does not see them.
# Its 10 captions, read by eye from an overview (Covid, Mask, Sanitizer, Fever / Sick, Flu, Cough, Thermometer,
# Covid / PCR Test, PCR Test Positive / Negative, Vaccination), include none of our 100 words.
SKIP = {"hBYeoVz-Gg4": "vertical outdoor vlog, different layout; no overlap with our 100 words",
        "G7VFpc_mf5s": "magenta captions on a busy background (mask fails); none of its captions is one of our words"}
SEG_FIELDS = ["video_id", "seg_idx", "caption_text", "start_s", "end_s", "ocr_confidence", "ocr_agree", "ocr_alt",
              "n_samples", "min_iou", "mask_pixels"]


POLARITY = {"value": "white"}  # caption colour of the current video: white text (most videos) or dark text
                               # (Color Signs: black text on a white background), set per video by pass1


def text_mask_full(bgr: np.ndarray, polarity: str | None = None) -> np.ndarray:
    """Caption text pixels: unsaturated and bright (white text) or dark (black text)."""
    pol = polarity or POLARITY["value"]
    mn = bgr.min(axis=2).astype(np.int16)
    mx = bgr.max(axis=2).astype(np.int16)
    if pol == "dark":
        return (mx <= 75) & (mx - mn <= 40)
    return (mn >= WHITE_MIN) & (mx - mn <= 45)


def text_mask(bgr_roi: np.ndarray) -> np.ndarray:
    small = cv2.resize(bgr_roi, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return text_mask_full(small)


def detect_polarity(bgr_roi: np.ndarray) -> str:
    """A mostly white / unsaturated-bright caption region means dark text (only "Color Signs": ~50 % vs <= 30 %)."""
    small = cv2.resize(bgr_roi, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return "dark" if text_mask_full(small, "white").mean() > 0.35 else "white"


def roi_px(w: int, h: int) -> tuple[int, int, int, int]:
    return int(ROI[0] * w), int(ROI[1] * h), int(ROI[2] * w), int(ROI[3] * h)


def pass1(path: Path, step_s: float):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(step_s * fps)))
    masks, times, diffs, frames_idx = [], [], [], []
    raw_rois = []
    POLARITY["value"] = "white"
    prev = None
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                h, w = fr.shape[:2]
                x0, y0, x1, y1 = roi_px(w, h)
                roi = fr[y0:y1, x0:x1]
                if i == step * 25:  # ~5 s in (after the title card): decide the caption colour for this video
                    pol = detect_polarity(roi)
                    if pol != POLARITY["value"]:
                        POLARITY["value"] = pol
                        masks = [text_mask(r) for r in raw_rois]
                if i <= step * 25:
                    raw_rois.append(roi.copy())
                masks.append(text_mask(roi))
                g = cv2.cvtColor(cv2.resize(roi, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY).astype(np.float32)
                diffs.append(float(np.abs(g - prev).mean()) if prev is not None else 0.0)
                prev = g
                times.append(i / fps)
                frames_idx.append(i)
        i += 1
    cap.release()
    return fps, i, masks, np.array(times), np.array(diffs), np.array(frames_idx)


def read_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    got, i, last = {}, 0, max(wanted) if wanted else -1
    while i <= last:
        if not cap.grab():
            break
        if i in wanted:
            ok, fr = cap.retrieve()
            if ok:
                got[i] = fr
        i += 1
    cap.release()
    return got


_READER = None


def ocr(bgr_roi: np.ndarray, mask: np.ndarray) -> tuple[str, float]:
    """easyocr on the text bounding box; lines joined top-to-bottom, words left-to-right."""
    global _READER
    if _READER is None:
        import easyocr

        store = ROOT / ".cache" / "easyocr"
        store.mkdir(parents=True, exist_ok=True)
        _READER = easyocr.Reader(["en"], gpu=False, model_storage_directory=str(store), verbose=False)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return "", 0.0
    pad = 12
    y0 = max(0, int(ys.min() / SCALE) - pad); y1 = min(bgr_roi.shape[0], int((ys.max() + 1) / SCALE) + pad)
    x0 = max(0, int(xs.min() / SCALE) - pad); x1 = min(bgr_roi.shape[1], int((xs.max() + 1) / SCALE) + pad)
    crop = bgr_roi[y0:y1, x0:x1]
    # give OCR dark text on a plain white background
    full_mask = text_mask_full(crop)
    img = np.where(full_mask, 0, 255).astype(np.uint8)
    img = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    res = _READER.readtext(img, paragraph=False)
    if not res:
        return "", 0.0
    items = []
    for box, txt, conf in res:
        b = np.array(box)
        items.append((b[:, 1].mean(), b[:, 0].min(), b[:, 1].max() - b[:, 1].min(), txt, conf))
    items.sort(key=lambda r: r[0])
    lines, cur = [], [items[0]]
    for it in items[1:]:
        if abs(it[0] - cur[-1][0]) < 0.5 * max(it[2], cur[-1][2]):
            cur.append(it)
        else:
            lines.append(cur)
            cur = [it]
    lines.append(cur)
    text = " ".join(" ".join(t[3] for t in sorted(ln, key=lambda r: r[1])) for ln in lines)
    conf = float(np.mean([it[4] for it in items]))
    return text.strip(), conf


def contact_sheets(path: Path, vid: str, segs: list[dict], fps: float, out_dir: Path, per_page: int = 12) -> list[Path]:
    """One row per segment: 3 frames (start+0.3s, middle, end-0.3s) and the caption/time label."""
    cw, ch = 320, 180
    want = {}
    for s in segs:
        a, b = s["start_s"], s["end_s"]
        ts = [min(a + 0.3, (a + b) / 2), (a + b) / 2, max(b - 0.3, (a + b) / 2)]
        want[s["seg_idx"]] = [int(round(t * fps)) for t in ts]
    frames = read_frames(path, {f for v in want.values() for f in v})
    rows = []
    for s in segs:
        cells = []
        for f in want[s["seg_idx"]]:
            fr = frames.get(f)
            c = cv2.resize(fr, (cw, ch), interpolation=cv2.INTER_AREA) if fr is not None else np.zeros((ch, cw, 3), np.uint8)
            cv2.putText(c, f"{f / fps:.1f}s", (4, ch - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(c, f"{f / fps:.1f}s", (4, ch - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(c)
        lab = np.full((ch, 360, 3), 25, np.uint8)
        lines = [f"#{s['seg_idx']:02d}  {s['caption_text'][:26]}",
                 f"{s['start_s']:.2f}-{s['end_s']:.2f}s ({s['end_s'] - s['start_s']:.1f}s)",
                 f"ocr conf {float(s['ocr_confidence']):.2f}"]
        for k, t in enumerate(lines):
            cv2.putText(lab, t, (8, 40 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if k == 0 else 0.6,
                        (0, 220, 255) if k == 0 else (230, 230, 230), 2 if k == 0 else 1, cv2.LINE_AA)
        rows.append(np.concatenate([lab, *cells], axis=1))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{vid}_*.jpg"):
        old.unlink()
    pages = []
    for p in range(0, len(rows), per_page):
        page = np.concatenate(rows[p:p + per_page], axis=0)
        op = out_dir / f"{vid}_{p // per_page + 1:02d}.jpg"
        cv2.imwrite(str(op), page, [cv2.IMWRITE_JPEG_QUALITY, 82])
        pages.append(op)
    return pages


def segment_video(vid: str, step_s: float, do_ocr: bool) -> list[dict]:
    path = RAW / f"{vid}.mp4"
    fps, n_frames, masks, times, diffs, fidx = pass1(path, step_s)
    runs = caption_runs(masks, min_pixels=30, iou_thresh=IOU_THRESH, bridge=1, min_len=2)
    step_t = (times[1] - times[0]) if len(times) > 1 else step_s
    raw_dir = QC / "segments_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw_dir / f"{vid}.npz", times=times, diffs=diffs,
                        pixels=np.array([m.sum() for m in masks]),
                        iou_prev=np.array([1.0] + [float(np.logical_and(a, b).sum() / max(1, np.logical_or(a, b).sum()))
                                                   for a, b in zip(masks[:-1], masks[1:])]))
    segs = []
    wanted = {}
    for k, r in enumerate(runs):
        L = r.end - r.start + 1
        picks = sorted({r.start + int(L * q) for q in (0.25, 0.5, 0.75)})
        wanted[k] = picks
    frames = read_frames(path, {int(fidx[p]) for v in wanted.values() for p in v}) if do_ocr else {}
    for k, r in enumerate(runs):
        best, alts = ("", 0.0), []
        if do_ocr:
            for p in wanted[k]:
                fr = frames.get(int(fidx[p]))
                if fr is None:
                    continue
                h, w = fr.shape[:2]
                x0, y0, x1, y1 = roi_px(w, h)
                txt, conf = ocr(fr[y0:y1, x0:x1], masks[p])
                alts.append(f"{txt}:{conf:.2f}")
                if conf > best[1]:
                    best = (txt, conf)
        texts = {normalize_caption(x.rsplit(":", 1)[0]) for x in alts}
        segs.append({"video_id": vid, "seg_idx": k, "caption_text": best[0], "ocr_agree": int(len(texts) <= 1),
                     "start_s": round(float(times[r.start]), 3),
                     "end_s": round(float(min(times[r.end] + step_t, n_frames / fps)), 3),
                     "ocr_confidence": round(best[1], 3), "ocr_alt": " | ".join(alts),
                     "n_samples": r.end - r.start + 1, "min_iou": round(r.min_iou, 3),
                     "mask_pixels": int(masks[(r.start + r.end) // 2].sum())})
    segs = merge_same_text(segs)
    for k, s in enumerate(segs):
        s["seg_idx"] = k
    with open(raw_dir / f"{vid}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SEG_FIELDS)
        w.writeheader()
        w.writerows(segs)
    pages = contact_sheets(path, vid, segs, fps, QC / "sheets")
    print(f"{vid}: caption colour {POLARITY['value']}, {len(times)} samples, {len(runs)} caption runs -> {len(segs)} segments, "
          f"{len(pages)} sheet pages", flush=True)
    return segs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--step", type=float, default=0.2, help="sampling step in seconds")
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()
    idx = list(csv.DictReader(open(RAW / "hassan_index.csv", encoding="utf-8")))
    for r in idx:
        if a.only and r["video_id"] not in a.only:
            continue
        if r["video_id"] in SKIP and not a.only:
            print(f"{r['video_id']}: skipped ({SKIP[r['video_id']]})")
            continue
        segment_video(r["video_id"], a.step, not a.no_ocr)


if __name__ == "__main__":
    main()
