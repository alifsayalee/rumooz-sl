r"""Can dictionary signs be FOUND inside the psl.org.pk sentence videos by direct comparison (no trained model)?

    .venv\Scripts\python -I scripts\analysis\fesf_dict_spotting.py [--distractors 200] [--out <csv>] [--limit N]

For every sentence clip and every sign of its draft gloss that has a dictionary clip, the dictionary clip (cut to
its sign, tried at several speeds) is slid over the sentence clip with dynamic time warping on hand place and
hand shape. The same is done for random other dictionary signs ("distractors"). If comparison works, the signs
that really are in the sentence must score better than nearly all distractors.

Reported (report only; nothing here is a transcription):
  hit rate    share of draft signs that rank in the best 5 % among the distractors (chance: 5 %)
  control     the same draft signs scored on a WRONG sentence clip (must be near 5 %)
  order       for sentences with two or more hits: does the order of the match places equal the draft's order,
              and do the two repetitions agree
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rumooz_ml.psl_sent.features import F_FLAGS, F_LFLAG, F_LREL, F_RFLAG, F_RREL, to_features  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

PACK = ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
DRAFT = ROOT / "data/manifests/fesf_sentence_gloss_draft_v1.tsv"
RATES = (0.35, 0.5, 0.7, 1.0)          # template speeds tried (real signs last about half as long: Addendum 16)
MIN_T = 5
SEED = 20261204
TOP = 0.05
INF = 1e9


def feats(pack, key, cut):
    c = prepare(pack.raw(key))
    f = to_features(c.seq)
    if cut and c.cut_ok:
        f = f[c.cut_start: c.cut_end + 1]
    wr = f[:, 10:14].reshape(-1, 2, 2)                                   # body wrists: left, right
    wf = f[:, [F_FLAGS.start + 5, F_FLAGS.start + 6]] > 0.5
    rel = np.stack([f[:, F_LREL], f[:, F_RREL]], axis=1)                 # (T, 2, 42)
    hf = f[:, [F_LFLAG, F_RFLAG]] > 0.5
    return wr.astype(np.float32), wf, rel.astype(np.float32), hf


def resample(x, n):
    idx = np.clip(np.round(np.linspace(0, len(x[0]) - 1, n)).astype(int), 0, len(x[0]) - 1)
    return tuple(a[idx] for a in x)


def cost(tpl, sen):
    """(m, n) frame distance: wrist place + hand shape, with fixed penalties where a hand is found in one only."""
    twr, twf, trel, thf = tpl
    swr, swf, srel, shf = sen
    d = np.zeros((len(twr), len(swr)), np.float32)
    for h in (0, 1):
        both = twf[:, h][:, None] & swf[:, h][None, :]
        dist = np.sqrt(((twr[:, h][:, None, :] - swr[:, h][None, :, :]) ** 2).sum(-1))
        d += np.where(both, dist, 0.5)
        a, b = trel[:, h], srel[:, h]
        sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
        shape = np.sqrt(np.maximum(sq, 0.0) / 21.0)
        tb, sb = thf[:, h][:, None], shf[:, h][None, :]
        d += np.where(tb & sb, shape, np.where(tb ^ sb, 0.35, 0.0))
    return d


def spot(tpl, sen):
    """Best place of the template in the sentence: (mean cost per step, start frame, end frame)."""
    d = cost(tpl, sen)
    m, n = d.shape
    D = np.full((m, n), INF, np.float32)
    L = np.ones((m, n), np.float32)
    S = np.tile(np.arange(n, dtype=np.int32), (m, 1))
    D[0] = d[0]
    for i in range(1, m):
        best = np.full(n, INF, np.float32)
        bl = np.ones(n, np.float32)
        bs = np.arange(n, dtype=np.int32)
        for (di, dj) in ((1, 1), (1, 2), (2, 1)):
            if i - di < 0:
                continue
            pv = np.full(n, INF, np.float32)
            pv[dj:] = D[i - di, : n - dj]
            pl = np.ones(n, np.float32)
            pl[dj:] = L[i - di, : n - dj]
            ps = np.arange(n, dtype=np.int32)
            ps[dj:] = S[i - di, : n - dj]
            better = pv < best
            best = np.where(better, pv, best)
            bl = np.where(better, pl, bl)
            bs = np.where(better, ps, bs)
        D[i] = np.where(best < INF, best + d[i], INF)
        L[i] = bl + 1
        S[i] = bs
    norm = np.where(D[m - 1] < INF, D[m - 1] / L[m - 1], INF)
    j = int(np.argmin(norm))
    return float(norm[j]), int(S[m - 1, j]), j


def best_spot(templates, sen):
    best = (INF, 0, 0)
    n = len(sen[0])
    for tpl in templates:
        m0 = len(tpl[0])
        for r in RATES:
            m = max(MIN_T, int(round(m0 * r)))
            if m > 2 * n or m < 3:
                continue
            s = spot(resample(tpl, m), sen)
            if s[0] < best[0]:
                best = s
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distractors", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="only the first N sentences (for a quick look)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    draft = {}
    for line in open(DRAFT, encoding="utf-8"):
        if line.startswith("#") or "\t" not in line:
            continue
        cid, gl = line.rstrip("\r\n").split("\t")
        draft[cid] = [t.strip() for t in gl.split(";") if t.strip()]

    pack = PointsPack(str(PACK))
    by_gloss = collections.defaultdict(list)
    for k, g in zip(pack.keys, pack.gloss):
        if k.startswith("dict/"):
            by_gloss[g].append(k)
    other = collections.defaultdict(list)
    for k, g in zip(pack.keys, pack.gloss):
        if not k.startswith(("dict/", "fesf/", "cslr/")) and g:
            other[g].append(k)
    fesf = collections.defaultdict(list)
    for k in pack.keys:
        if k.startswith("fesf/"):
            fesf[k.split("/")[1].split("-")[0]].append(k)
    print(f"dictionary signs with a clip of the dictionary's own signers: {len(by_gloss)}; signs with clips of other "
          f"people only: {len(set(other) - set(by_gloss))}; sentences {len(fesf)}; {time.time() - t0:.0f} s", flush=True)

    tcache = {}

    def templates(g):
        if g not in tcache:
            keys = by_gloss.get(g) or other.get(g, [])[:3]
            out = []
            for k in keys:
                f = feats(pack, k, True)
                if len(f[0]) >= MIN_T:
                    out.append(f)
            tcache[g] = out
        return tcache[g]

    pool = sorted(by_gloss)
    dis = [pool[i] for i in rng.choice(len(pool), a.distractors, replace=False)]
    ids = sorted(fesf, key=int)
    if a.limit:
        ids = ids[: a.limit]
    sen_cache = {k: feats(pack, k, False) for cid in ids for k in fesf[cid]}
    all_clips = [k for cid in ids for k in fesf[cid]]
    rows = []
    for n_done, cid in enumerate(ids, 1):
        signs = [t for t in draft.get(cid, []) if not t.startswith("?") and not t.startswith("~")]
        signs = list(dict.fromkeys(signs))
        if not signs:
            continue
        for k in sorted(fesf[cid]):
            sen = sen_cache[k]
            dscore = np.array(sorted(best_spot(templates(g), sen)[0] for g in dis if g not in signs and templates(g)))
            wrong = all_clips[(all_clips.index(k) + len(all_clips) // 2) % len(all_clips)]
            for pos, g in enumerate(signs):
                tp = templates(g)
                if not tp:
                    rows.append(dict(id=cid, clip=k, sign=g, pos=pos, own=bool(by_gloss.get(g)), score=None))
                    continue
                sc, s0, s1 = best_spot(tp, sen)
                rank = float((dscore < sc).mean())
                wsc = best_spot(tp, sen_cache[wrong])[0]
                wd = np.array(sorted(best_spot(templates(x), sen_cache[wrong])[0] for x in dis[:60] if x != g and templates(x)))
                rows.append(dict(id=cid, clip=k, sign=g, pos=pos, own=bool(by_gloss.get(g)), score=sc, start=s0, end=s1,
                                 frames=len(sen[0]), rank=rank, wrong_rank=float((wd < wsc).mean()), n_signs=len(signs)))
        if n_done % 20 == 0:
            print(f"  {n_done}/{len(ids)} sentences, {time.time() - t0:.0f} s", flush=True)

    sc = [r for r in rows if r["score"] is not None]
    hit = [r for r in sc if r["rank"] < TOP]
    print(f"\ndraft signs scored: {len(sc)} (no clip for {len(rows) - len(sc)}) on {len({r['clip'] for r in sc})} clips; "
          f"distractors {a.distractors}")
    print(f"HIT RATE (rank in the best {TOP:.0%} of the distractors): {len(hit)} of {len(sc)} = {100 * len(hit) / max(len(sc), 1):.1f}% "
          f"| CONTROL on a wrong clip: {100 * np.mean([r['wrong_rank'] < TOP for r in sc]):.1f}% | chance {100 * TOP:.0f}%")
    print(f"median rank of a draft sign among the distractors: {100 * np.median([r['rank'] for r in sc]):.1f}% "
          f"(wrong clip: {100 * np.median([r['wrong_rank'] for r in sc]):.1f}%; no information = 50%)")
    for name, sel in (("dictionary signers' own clip", [r for r in sc if r["own"]]), ("other people's clip only", [r for r in sc if not r["own"]])):
        if sel:
            print(f"  {name}: {sum(r['rank'] < TOP for r in sel)} of {len(sel)} hits, median rank {100 * np.median([r['rank'] for r in sel]):.1f}%")
    byn = collections.defaultdict(list)
    for r in sc:
        byn[min(r["n_signs"], 5)].append(r["rank"] < TOP)
    print("  by number of draft signs in the sentence:", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(byn.items())})
    bw = collections.defaultdict(list)
    for r in sc:
        bw[r["sign"]].append(r["rank"] < TOP)
    top = sorted(bw.items(), key=lambda x: -len(x[1]))[:14]
    print("  most frequent signs (hits/clips):", ", ".join(f"{w} {sum(v)}/{len(v)}" for w, v in top))
    # order
    per_clip = collections.defaultdict(list)
    for r in hit:
        per_clip[r["clip"]].append(r)
    multi = {k: sorted(v, key=lambda r: (r["start"] + r["end"]) / 2) for k, v in per_clip.items() if len(v) >= 2}
    same = sum([r["pos"] for r in v] == sorted(r["pos"] for r in v) for v in multi.values())
    print(f"ORDER: clips with two or more hits: {len(multi)}; match places in the draft's order: {same} "
          f"({100 * same / max(len(multi), 1):.1f}%)")
    by_id = collections.defaultdict(dict)
    for k, v in multi.items():
        by_id[k.split("/")[1].split("-")[0]][k] = [r["sign"] for r in v]
    pairs = [v for v in by_id.values() if len(v) == 2]
    agree = sum(len({tuple(x) for x in v.values()}) == 1 for v in pairs)
    print(f"  sentences where both repetitions have two or more hits: {len(pairs)}; same signs in the same order: {agree}")
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "clip", "sign", "pos", "own", "score", "start", "end", "frames", "rank",
                                               "wrong_rank", "n_signs"])
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.out)
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
