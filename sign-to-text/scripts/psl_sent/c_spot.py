r"""Stage C, step 1 (second method): find each word of a real sentence clip by comparing the clip with the
single-sign clips of that word (dictionary and HFAD), not by asking the sentence model.

    .venv\Scripts\python -I scripts\psl_sent\c_spot.py [--sentences 1,2,...] [--limit N]

For a real clip with the label w1 w2 ... wn:
  - every word that has single-sign clips ("templates", cut tight) is searched inside the signing part of the
    real clip with subsequence DTW on the model's input features (the template may be stretched; it may start and
    end anywhere); the template is also tried mirrored (left-handed signers);
  - the places of all words are then chosen together so that they come in the order of the label and do not
    overlap (smallest total cost);
  - a word without any template (`cslr:` tokens) gets the frames between its neighbours.
Writes data/manifests/psl_c_spots.csv: one row per word of every CSLRPSL2024 clip (25 fps frames of the prepared
clip, both included), with the cost of the match. No model is used, so nothing depends on a held-out set.
numpy only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_data import WHOLE_VIDEO_FLAGS, pack_columns, read_cslr  # noqa: E402
from rumooz_ml.psl_sent.compose import aug_mirror  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut_raw  # noqa: E402

PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
MAX_TEMPLATES = 8
BIG = 1e18


def sub_dtw(q: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Template q (m, F) inside s (n, F). -> for every end frame j: cost per template frame of the best match
    ending at j, and the start frame of that match."""
    m, n = len(q), len(s)
    c = np.sqrt(((q[:, None, :] - s[None, :, :]) ** 2).sum(-1))            # (m, n)
    d = np.full((m, n), BIG)
    st = np.zeros((m, n), dtype=np.int32)
    d[0] = c[0]
    st[0] = np.arange(n)
    for i in range(1, m):
        d[i, 0] = d[i - 1, 0] + c[i, 0]
        st[i, 0] = 0
        for j in range(1, n):
            a, b, e = d[i - 1, j - 1], d[i - 1, j], d[i, j - 1]
            if a <= b and a <= e:
                d[i, j], st[i, j] = a + c[i, j], st[i - 1, j - 1]
            elif b <= e:
                d[i, j], st[i, j] = b + c[i, j], st[i - 1, j]
            else:
                d[i, j], st[i, j] = e + c[i, j], st[i, j - 1]
    return d[m - 1] / m, st[m - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", default="")
    ap.add_argument("--limit", type=int, default=0, help="clips per sentence (a check)")
    ap.add_argument("--out", default=str(ROOT / "data/manifests/psl_c_spots.csv"))
    a = ap.parse_args()
    cs = read_cslr(ROOT)
    cols = pack_columns(PACK)
    pack = PointsPack(str(PACK))
    want = {int(x) for x in a.sentences.split(",") if x} or set(cs)
    t5 = json.loads((ROOT / "configs/psl_sent/b_folds/b_test5.json").read_text(encoding="utf-8"))
    held = {i["clip_id"] for i in t5["items"]}
    label_words = {t for n in want for t in cs[n].tokens}
    tmpl_keys: dict[str, list[str]] = {}
    by_sent: dict[int, list[str]] = {}
    for k, s, lem, g, fl in zip(cols["key"], cols["source"], cols["lemma"], cols["group"], cols["flags"]):
        k, s, lem = str(k), str(s), str(lem)
        if s == "cslr":
            by_sent.setdefault(int(str(g).split(":")[1]), []).append(k)
        elif s in ("dict", "hfad") and lem in label_words and k not in held:
            if not ({f.split(":")[0] for f in str(fl).split(";") if f} & set(WHOLE_VIDEO_FLAGS)):
                tmpl_keys.setdefault(lem, []).append(k)
    templates: dict[str, list[tuple[str, np.ndarray]]] = {}
    for lem, keys in sorted(tmpl_keys.items()):
        hf = [k for k in keys if not k.startswith("dict/")]
        dc = [k for k in keys if k.startswith("dict/")]
        pick = (hf[: MAX_TEMPLATES - 2] + dc[:2]) if hf else dc[:MAX_TEMPLATES]
        out = []
        for k in pick:
            raw = pack.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            lo, hi = (c.prepared.to25(tc.start), c.prepared.to25(tc.end)) if not tc.fallback else (c.cut_start, c.cut_end)
            seq = c.seq.slice(lo, hi)
            if len(seq) >= 4:
                out.append((k, to_features(seq)))
                out.append((k + "#mirror", to_features(aug_mirror(seq))))
        templates[lem] = out
        print(f"templates {lem!r}: {len(out) // 2} clips ({len(hf)} HFAD, {len(dc)} dictionary available)", flush=True)
    rows = []
    for no in sorted(want):
        label = list(cs[no].tokens)
        keys = by_sent[no][: a.limit] if a.limit else by_sent[no]
        for k in keys:
            c = prepare(pack.raw(k))
            n_all = len(c.seq)
            lo, hi = (c.cut_start, c.cut_end) if c.cut_ok else (0, n_all - 1)
            s = to_features(c.seq.slice(lo, hi))
            n = len(s)
            prof = {}
            for i, w in enumerate(label):
                best_cost, best_start, best_t = np.full(n, BIG), np.zeros(n, dtype=np.int32), [""] * n
                for name, q in templates.get(w, []):
                    if len(q) > 3 * n:
                        continue
                    cost, start = sub_dtw(q, s)
                    better = cost < best_cost
                    best_cost = np.where(better, cost, best_cost)
                    best_start = np.where(better, start, best_start)
                    for j in np.nonzero(better)[0]:
                        best_t[j] = name
                if templates.get(w):
                    prof[i] = (best_cost, best_start, best_t)
            idx = sorted(prof)
            # words in label order, not overlapping: f[r][j] = smallest total cost with word idx[r] ending at j
            f = np.full((len(idx), n), BIG)
            arg = np.full((len(idx), n), -1, dtype=np.int32)
            for r, i in enumerate(idx):
                cost, start, _ = prof[i]
                for j in range(n):
                    if cost[j] >= BIG:
                        continue
                    if r == 0:
                        f[r, j] = cost[j]
                    else:
                        prev = f[r - 1, : max(0, int(start[j]))]
                        if len(prev) and prev.min() < BIG:
                            p = int(prev.argmin())
                            f[r, j], arg[r, j] = prev[p] + cost[j], p
            spans = {}
            if idx and f[-1].min() < BIG:
                j = int(f[-1].argmin())
                for r in range(len(idx) - 1, -1, -1):
                    i = idx[r]
                    spans[i] = (int(prof[i][1][j]), j, float(prof[i][0][j]), prof[i][2][j])
                    j = int(arg[r, j])
            # cuts: half-way between neighbouring found words; words without a place share the gap between them
            starts, ends = [None] * len(label), [None] * len(label)
            found = sorted(spans)
            for i in found:
                starts[i], ends[i] = spans[i][0], spans[i][1]
            edges = [0]
            last_end, pending = -1, []
            for i in range(len(label)):
                if i in spans:
                    gap_lo, gap_hi = last_end + 1, spans[i][0] - 1
                    if pending:                       # unknown words take the gap before this word, in equal parts
                        parts = np.linspace(gap_lo, gap_hi + 1, len(pending) + 1).round().astype(int)
                        for p_i, w_i in enumerate(pending):
                            starts[w_i], ends[w_i] = int(parts[p_i]), int(parts[p_i + 1]) - 1
                        pending = []
                    elif gap_hi >= gap_lo and found.index(i) > 0:   # empty gap between two found words: split it
                        prev_i = found[found.index(i) - 1]
                        mid = (gap_lo + gap_hi + 1) // 2
                        ends[prev_i], starts[i] = mid - 1, mid
                    last_end = spans[i][1]
                else:
                    pending.append(i)
            if pending:
                parts = np.linspace(last_end + 1, n, len(pending) + 1).round().astype(int)
                for p_i, w_i in enumerate(pending):
                    starts[w_i], ends[w_i] = int(parts[p_i]), int(parts[p_i + 1]) - 1
            if found:
                starts[found[0]] = 0 if found[0] == 0 else starts[found[0]]
                if found[-1] == len(label) - 1:
                    ends[found[-1]] = n - 1
            for i, w in enumerate(label):
                sp = spans.get(i)
                rows.append({"clip_id": k, "sentence": no, "pos": i, "n_tokens": len(label), "lemma": w,
                             "start": lo + int(starts[i]), "end": lo + int(ends[i]),
                             "match_start": "" if sp is None else lo + sp[0], "match_end": "" if sp is None else lo + sp[1],
                             "cost": "" if sp is None else round(sp[2], 4), "template": "" if sp is None else sp[3],
                             "has_template": int(bool(templates.get(w))), "n_frames": n_all, "cut_start": lo, "cut_end": hi})
        print(f"sentence {no} ({' '.join(label)}): {len(keys)} clips done", flush=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
