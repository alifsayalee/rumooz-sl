r"""Skeleton sheet for stage P (Addendum 23, P.1): clips of one or more point packs drawn IN THE MODEL'S COORDINATES
(pack.prepare: missing rule, picture units, centred on the clip's median shoulder midpoint, one shoulder width = 1,
25 a second), so a person can check side, uprightness and scale of ASL / ISL clips beside a PSL dictionary clip.
No faces: body lines (shoulders, arms; the nose as a circle) and hand lines only. One row per clip, 8 frames over the
middle 80 % of the clip, the clip's label at the top left. Left hand (MediaPipe's 'left', points 33..53) BLUE, right
hand RED. Drawn with OpenCV (cv2).

    .venv\Scripts\python -I scripts\analysis\p_skeleton_sheet.py --out data/qc/stage_p/include_vs_paksign.png \
        --clip kaggle_upload/psl_sent_p/psl_sent_p_include_v1.npz=include/Adjectives/4. sad/MVI_9568 \
        --clip kaggle_upload/psl_sent_k/psl_sent_k_points_v1.npz=P1_S10_V1 ...
    (--pick PACK=N: the first N clips of the pack, spread evenly over its clips)

Also prints per clip, in shoulder widths: nose height above the shoulder line (positive = upright), which side the
pose's left shoulder is on (image x of left minus right shoulder: positive = MediaPipe's left shoulder at the image
right, as for a camera that is not mirrored), the median hand size (largest wrist-to-point distance) and the share of
frames with each hand found.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.features import BODY, LHAND, RHAND  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
        (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
BODY_LINES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]      # 7 body points: nose, l/r shoulder, l/r elbow, l/r wrist
S = 230


def clip_numbers(xy, found) -> dict:
    both = found[:, 1] & found[:, 2] & found[:, 0]
    sh_mid_y = (xy[:, 1, 1] + xy[:, 2, 1]) / 2
    nose_up = float(np.median((sh_mid_y - xy[:, 0, 1])[both])) if both.any() else float("nan")
    sh = found[:, 1] & found[:, 2]
    side = float(np.median((xy[:, 1, 0] - xy[:, 2, 0])[sh])) if sh.any() else float("nan")
    out = {"nose_above_shoulders": round(nose_up, 2), "left_minus_right_shoulder_x": round(side, 2)}
    for nm, h in (("left", LHAND), ("right", RHAND)):
        f = found[:, h].all(axis=1)
        sz = np.linalg.norm(xy[:, h] - xy[:, h][:, :1], axis=-1).max(axis=1)
        out[f"{nm}_hand_frames"] = round(float(f.mean()), 2) if len(f) else 0.0
        out[f"{nm}_hand_size"] = round(float(np.median(sz[f])), 2) if f.any() else None
    return out


def draw_row(xy, found, label) -> np.ndarray:
    t_len = len(xy)
    tiles = []
    idx = np.linspace(int(t_len * 0.1), max(int(t_len * 0.9) - 1, int(t_len * 0.1)), 8).astype(int)
    for t in idx:
        img = np.full((S, S, 3), 255, np.uint8)

        def P(p):
            return int(S / 2 + p[0] * S / 4.2), int(S * 0.3 + p[1] * S / 4.2)
        cv2.line(img, (S // 2, 0), (S // 2, S), (235, 235, 235), 1)
        b, fb = xy[t, BODY], found[t, BODY]
        for i, j in BODY_LINES:
            if fb[i] and fb[j]:
                cv2.line(img, P(b[i]), P(b[j]), (120, 120, 120), 2)
        if fb[0]:
            cv2.circle(img, P(b[0]), 9, (120, 120, 120), 2)
        for sl, col in ((LHAND, (200, 80, 0)), (RHAND, (0, 0, 220))):   # left hand blue, right hand red (BGR)
            if not found[t, sl].all():
                continue
            h = xy[t, sl]
            for i, j in HAND:
                cv2.line(img, P(h[i]), P(h[j]), col, 1)
        cv2.putText(img, f"{t}", (4, S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(img)
    row = np.hstack(tiles)
    cv2.putText(row, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 0), 1)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", action="append", default=[], help="PACK=KEY (in this order)")
    ap.add_argument("--pick", action="append", default=[], help="PACK=N: N clips spread evenly over the pack")
    a = ap.parse_args(argv)
    packs: dict[str, PointsPack] = {}

    def pack(p):
        if p not in packs:
            packs[p] = PointsPack(p)
        return packs[p]

    items = []
    for s in a.clip:
        p, k = s.split("=", 1)
        items.append((p, k))
    for s in a.pick:
        p, n = s.split("=", 1)
        keys = pack(p).keys
        items += [(p, keys[int(i)]) for i in np.linspace(0, len(keys) - 1, int(n)).round()]
    if not items:
        print("nothing to draw")
        return 2
    rows = []
    for p, k in items:
        pk = pack(p)
        if k not in pk:
            print(f"REFUSED: {k} is not in {p}")
            return 2
        raw = pk.raw(k)
        c = prepare(raw)
        xy, found = c.seq.xy, c.seq.found
        label = f"{raw.gloss}  |  {k}  |  {raw.width}x{raw.height}  |  {len(xy)} frames"
        print(f"{k}: {raw.gloss}; {clip_numbers(xy, found)}")
        rows.append(draw_row(xy, found, label))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"wrote {out} ({len(rows)} rows; left hand blue, right hand red)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
