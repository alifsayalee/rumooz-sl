r"""Stage C, step 1: word pieces of the real sentence clips.

    .venv\Scripts\python -I scripts\psl_sent\c_transfer.py

CSLRPSL2024 gives one label per sentence and no word times. For each of the 14 sentences the word boundaries
were marked ONCE, by looking at the video of one reference clip (configs/psl_sent/c_reference_cuts.csv; marked
by Claude, who is not a signer; rows with UNSURE in the note are guesses). This script carries those boundaries
over to every other clip of the same sentence: the reference clip and the other clip are lined up frame by
frame with DTW on the model's input features (same sentence against same sentence), also against the mirrored
clip (left-handed signers), and each boundary lands on the frame it is lined up with.

Writes data/manifests/psl_c_pieces.csv, one row per word of every clip (25 fps frames of the prepared clip, both
included). No model is used. numpy only.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_data import pack_columns, read_cslr  # noqa: E402
from rumooz_ml.psl_sent.compose import aug_mirror  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
REF = ROOT / "configs/psl_sent/c_reference_cuts.csv"
OUT = ROOT / "data/manifests/psl_c_pieces.csv"
MIN_FRAMES = 4


def dtw_path(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Full DTW of a (m, F) against b (n, F). -> cost per step, and for every frame of a the FIRST frame of b
    it is lined up with."""
    m, n = len(a), len(b)
    c = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    d = np.full((m, n), np.inf)
    d[0, 0] = c[0, 0]
    for j in range(1, n):
        d[0, j] = d[0, j - 1] + c[0, j]
    for i in range(1, m):
        d[i, 0] = d[i - 1, 0] + c[i, 0]
        row, prev = d[i], d[i - 1]
        for j in range(1, n):
            row[j] = c[i, j] + min(prev[j - 1], prev[j], row[j - 1])
    first = np.zeros(m, dtype=np.int32)
    i, j, steps = m - 1, n - 1, 1
    first[i] = j
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = int(np.argmin((d[i - 1, j - 1], d[i - 1, j], d[i, j - 1])))
            if k == 0:
                i, j = i - 1, j - 1
            elif k == 1:
                i -= 1
            else:
                j -= 1
        first[i] = j
        steps += 1
    return float(d[m - 1, n - 1] / steps), first


def main() -> int:
    cs = read_cslr(ROOT)
    cols = pack_columns(PACK)
    pack = PointsPack(str(PACK))
    by_sent: dict[int, list[str]] = {}
    for k, s, g in zip(cols["key"], cols["source"], cols["group"]):
        if str(s) == "cslr":
            by_sent.setdefault(int(str(g).split(":")[1]), []).append(str(k))
    ref: dict[int, list[dict]] = {}
    with open(REF, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ref.setdefault(int(r["sentence_no"]), []).append(r)
    rows = []
    for no in sorted(by_sent):
        rr = sorted(ref[no], key=lambda r: int(r["pos"]))
        label = list(cs[no].tokens)
        if [r["lemma"] for r in rr] != label:
            raise SystemExit(f"sentence {no}: the reference cuts spell {[r['lemma'] for r in rr]}, the label is {label}")
        rk = rr[0]["clip_id"]
        rc = prepare(pack.raw(rk))
        r0, r1 = int(rr[0]["start"]), min(int(rr[-1]["end"]), len(rc.seq) - 1)
        starts = [int(r["start"]) - r0 for r in rr]
        if any(b <= a for a, b in zip(starts, starts[1:])) or r1 - r0 + 1 < len(rr) * 2:
            raise SystemExit(f"sentence {no}: reference cuts are not increasing")
        fa = to_features(rc.seq.slice(r0, r1))
        unsure = ["UNSURE" in r["note"] for r in rr]
        n_bad = 0
        for k in by_sent[no]:
            c = prepare(pack.raw(k))
            n = len(c.seq)
            if k == rk:
                lo, hi, cost, mirrored = r0, r1, 0.0, 0
                tstarts = [lo + s for s in starts]
            else:
                lo, hi = (c.cut_start, c.cut_end) if c.cut_ok else (0, n - 1)
                seq = c.seq.slice(lo, hi)
                c1, f1 = dtw_path(fa, to_features(seq))
                c2, f2 = dtw_path(fa, to_features(aug_mirror(seq)))
                cost, first, mirrored = (c1, f1, 0) if c1 <= c2 else (c2, f2, 1)
                tstarts = [lo] + [lo + int(first[s]) for s in starts[1:]]
            ends = [t - 1 for t in tstarts[1:]] + [hi]
            ok = all(e - s + 1 >= MIN_FRAMES for s, e in zip(tstarts, ends))
            n_bad += not ok
            for i, w in enumerate(label):
                rows.append({"clip_id": k, "sentence": no, "pos": i, "n_tokens": len(label), "lemma": w,
                             "start": tstarts[i], "end": ends[i], "n_frames": n, "dtw_cost": round(cost, 4),
                             "mirrored": mirrored, "is_reference": int(k == rk), "unsure": int(unsure[i]),
                             "ok": int(ok)})
        print(f"sentence {no} ({' '.join(label)}): {len(by_sent[no])} clips, {n_bad} with a piece under "
              f"{MIN_FRAMES} frames", flush=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows ({len({r['clip_id'] for r in rows})} clips) to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
