"""M2: side-by-side "same sign?" sheets for the 100 psl.org.pk / HFAD pairs (run in .venv).

Per word: data/qc/m2/pairs/<wordId>-<slug>.jpg
  top row    6 evenly spaced frames from the psl.org.pk clip's active middle part (first and last 0.8 s skipped:
             fades from / to black)
  bottom row 6 evenly spaced frames from the HFAD clip (whole clip, 5% margin each side)
Overview pages: data/qc/m2/pairs_overview_01.jpg ... (10 words per page, 2 columns x 5 rows).
No same / different decision is made here; this only produces images for human review.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/qc/m2"
CELL_W, CELL_H, N = 280, 210, 6
HEAD, LABEL_H = 34, 26
FADE = 0.8


def frames_at(path: Path, times: list[float]):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want = {int(round(t * fps)) for t in times}
    got, i = {}, 0
    last = max(want)
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                got[i] = fr
        i += 1
    n_read = i
    cap.release()
    return fps, got, n_read


def duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return n / fps


def cell(fr, text):
    h, w = fr.shape[:2]
    s = min(CELL_W / w, CELL_H / h)
    r = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    c = np.full((CELL_H, CELL_W, 3), 30, np.uint8)
    y0, x0 = (CELL_H - r.shape[0]) // 2, (CELL_W - r.shape[1]) // 2
    c[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    cv2.putText(c, text, (4, CELL_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return c


def row(path: Path, t0: float, t1: float, label: str):
    # bin centres: first / last cell sit inside the active span, not on its (still dim) edges
    times = [t0 + (i + 0.5) / N * (t1 - t0) for i in range(N)]
    fps, got, _ = frames_at(path, times)
    cells = []
    for t in times:
        k = int(round(t * fps))
        fr = got.get(k)
        if fr is None and got:
            k = min(got, key=lambda g: abs(g - k))
            fr = got[k]
        cells.append(cell(fr, f"t={k / fps:.2f}s f{k}") if fr is not None else np.zeros((CELL_H, CELL_W, 3), np.uint8))
    strip = np.concatenate(cells, axis=1)
    bar = np.full((LABEL_H, strip.shape[1], 3), 70, np.uint8)
    cv2.putText(bar, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, strip], axis=0)


def main():
    pairs = list(csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", newline="", encoding="utf-8")))
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    made = []
    for r in pairs:
        if not r["hfad_path"]:
            print("skip (no HFAD clip):", r["word_id"], r["english_label"])
            continue
        psl, hf = ROOT / r["psl_path"], ROOT / r["hfad_path"]
        dp, dh = duration(psl), duration(hf)
        a, b = (FADE, dp - FADE) if dp > 2 * FADE + 1.5 else (0.25 * dp, 0.75 * dp)
        top = row(psl, a, b, f"psl.org.pk  {Path(r['psl_path']).stem}   clip {dp:.1f}s, active part {a:.1f}-{b:.1f}s")
        bot = row(hf, 0.05 * dh, 0.95 * dh,
                  f"HFAD  {r['hfad_gloss']}   clip {dh:.1f}s   match={r['match_type']}"
                  f"{'  ' + r['flag'] if r['flag'] else ''}")
        head = np.full((HEAD, top.shape[1], 3), 20, np.uint8)
        cv2.putText(head, f"word {r['word_id']}: {r['english_label']}   (same sign? human decides)", (6, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        img = np.concatenate([head, top, bot], axis=0)
        p = OUT / "pairs" / f"{Path(r['psl_path']).stem}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        made.append(p)
    print(len(made), "pair sheets")
    # overview pages: 10 words per page, 2 columns x 5 rows, each pair at 0.5 scale
    for old in OUT.glob("pairs_overview_*.jpg"):
        old.unlink()
    for pg in range(0, len(made), 10):
        chunk = made[pg:pg + 10]
        tiles = []
        for p in chunk:
            im = cv2.imread(str(p))
            tiles.append(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA))
        h, w = tiles[0].shape[:2]
        while len(tiles) < 10:
            tiles.append(np.zeros((h, w, 3), np.uint8))
        rows = [np.concatenate(tiles[i:i + 2], axis=1) for i in range(0, 10, 2)]
        page = np.concatenate(rows, axis=0)
        op = OUT / f"pairs_overview_{pg // 10 + 1:02d}.jpg"
        cv2.imwrite(str(op), page, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(op, page.shape)


if __name__ == "__main__":
    main()
