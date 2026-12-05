r"""How much do different people differ when they sign the same word? (per landmark point)

    .venv\Scripts\python -I scripts\analysis\psl_signer_drift.py

Data: the W34 word set (81 words), ONLY the 26 training signers (the 8 test signers are not looked at). Every clip is
prepared as for the model (25 fps, centred on the shoulders, shoulder width = 1), cut to its sign part where a cut
exists, and brought to 32 time steps (nearest frame). Per word and signer the clips are averaged.
"Points": the 49 model points (absolute position, unit = shoulder width) and the 2 x 21 hand-shape points (hand minus
its wrist, divided by the hand's size: unit = hand size).

Per point it reports, in percent of the unit:
  drift       distance between one signer's path and the mean path of the OTHER signers of the same word
              (mean over time); mean / median / mode (2-point bins) over all word-signer pairs
  repeat      the same signer signing the same word twice (first two clips): distance between the two
  words       distance between the mean paths of two DIFFERENT words (mean over all pairs)
  shares of the drift (sum of squares): signer = one constant offset per signer, the same in all his words;
              word shift = a constant offset of that signer in that word; shape = what is left (path shape, timing)
And one test: is a signer's path nearer to the other signers' mean of ITS word than to that of any other word?
(nearest mean over the 81 words), as it is and after taking away that signer's constant offset learned from his OTHER
words.
"""
import collections
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore", category=RuntimeWarning)

from rumooz_ml.psl_sent.features import LHAND, RHAND, hand_relative  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

L, MIN_T, BIN = 32, 8, 2.0
HAND = ["wrist", "thumb 1", "thumb 2", "thumb 3", "thumb tip", "index 1", "index 2", "index 3", "index tip",
        "middle 1", "middle 2", "middle 3", "middle tip", "ring 1", "ring 2", "ring 3", "ring tip",
        "little 1", "little 2", "little 3", "little tip"]
NAMES = (["nose", "left shoulder", "right shoulder", "left elbow", "right elbow", "left wrist (arm)",
          "right wrist (arm)"] + ["left hand " + h for h in HAND] + ["right hand " + h for h in HAND]
         + ["left hand SHAPE " + h for h in HAND] + ["right hand SHAPE " + h for h in HAND])
GROUP = ["body"] * 7 + ["left hand, position"] * 21 + ["right hand, position"] * 21 + ["left hand, shape"] * 21 + \
    ["right hand, shape"] * 21
P = len(NAMES)

signers = json.load(open(ROOT / "configs/psl_sent/d_signers.json", encoding="utf-8"))
train = sorted(signers["training"])
sidx = {p: i for i, p in enumerate(train)}
path = ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
with np.load(path, allow_pickle=False) as z:
    keys = [str(k) for k in z["key"]]
    src = [str(s) for s in z["source"]]
    gloss = [str(g) for g in z["gloss"]]
rows = [(k, g, k.rsplit("/", 1)[-1].split("_sample")[0]) for k, s, g in zip(keys, src, gloss) if s == "w34"]
rows = [r for r in rows if r[2] in sidx]
words = sorted({r[1] for r in rows})
widx = {w: i for i, w in enumerate(words)}
print(f"W34 clips of the 26 training signers: {len(rows)}; words {len(words)}")

pack = PointsPack(path)
per = collections.defaultdict(list)
left_more = collections.Counter()
n_clips = collections.Counter()
n_cut = 0
for n, (k, g, person) in enumerate(rows):
    c = prepare(pack.raw(k))
    seq = c.seq
    if c.cut_ok and c.cut_end - c.cut_start + 1 >= MIN_T:
        seq = seq.slice(c.cut_start, c.cut_end)
        n_cut += 1
    t = len(seq)
    if t < MIN_T:
        continue
    idx = np.round(np.linspace(0, t - 1, L)).astype(int)
    xy, f = seq.xy[idx].astype(np.float32), seq.found[idx]
    a = np.full((L, P, 2), np.nan, dtype=np.float32)
    a[:, :49][f] = xy[f]
    for j, sl in enumerate((LHAND, RHAND)):
        hf = f[:, sl].all(axis=1)
        rel = hand_relative(xy[:, sl], hf)
        a[hf, 49 + 21 * j:49 + 21 * (j + 1)] = rel[hf]
    per[(widx[g], sidx[person])].append(a)
    # which arm moves more (path length of the two arm wrists over the whole sign part)
    full = seq.xy
    ff = seq.found
    pl = []
    for b in (5, 6):
        ok = ff[1:, b] & ff[:-1, b]
        pl.append(float(np.linalg.norm(full[1:, b] - full[:-1, b], axis=-1)[ok].sum()))
    left_more[person] += int(pl[0] > pl[1])
    n_clips[person] += 1
    if (n + 1) % 800 == 0:
        print(f"  {n + 1} clips read", flush=True)
del pack
print(f"clips used {sum(len(v) for v in per.values())}, with a sign cut {n_cut}; word-signer pairs {len(per)}")

W, S = len(words), len(train)
X = np.full((W, S, L, P, 2), np.nan, dtype=np.float32)
rep = []
for (w, s), cl in per.items():
    X[w, s] = np.nanmean(np.stack(cl), axis=0)
    if len(cl) >= 2:
        d = np.linalg.norm(cl[0] - cl[1], axis=-1)            # (L, P)
        ok = (~np.isnan(d)).sum(axis=0) >= MIN_T
        m = np.nanmean(d, axis=0)
        m[~ok] = np.nan
        rep.append(m)
rep = np.array(rep)
valid = ~np.isnan(X[..., 0])                                  # (W, S, L, P)
cnt = valid.sum(axis=1)                                       # (W, L, P)
sum_x = np.nansum(X, axis=1)                                  # (W, L, P, 2)
n_other = cnt[:, None] - valid                                # (W, S, L, P)
mu = (sum_x[:, None] - np.nan_to_num(X)) / np.maximum(n_other, 1)[..., None]
mu[n_other < 2] = np.nan                                      # the others' mean needs at least 2 other signers
diff = np.linalg.norm(X - mu, axis=-1)                        # (W, S, L, P)
okt = (~np.isnan(diff)).sum(axis=2) >= MIN_T
D = np.nanmean(diff, axis=2)                                  # (W, S, P)
D[~okt] = np.nan
signers_per_word = valid.any(axis=(2, 3)).sum(axis=1)
print("signers per word (training signers): min", int(signers_per_word.min()), "median",
      float(np.median(signers_per_word)), "max", int(signers_per_word.max()))

M = np.nanmean(X, axis=1)                                     # (W, L, P, 2) word mean paths
M[cnt < 3] = np.nan
bw = np.full((W, W, P), np.nan, dtype=np.float32)
for w in range(W):
    d = np.linalg.norm(M[w][None] - M, axis=-1)               # (W, L, P)
    ok = (~np.isnan(d)).sum(axis=1) >= MIN_T
    m = np.nanmean(d, axis=1)
    m[~ok] = np.nan
    bw[w] = m
    bw[w, w] = np.nan

# shares of the drift
dev = X - M[:, None]
a_off = np.nanmean(dev, axis=(0, 2))                          # (S, P, 2) one offset per signer
r1 = dev - a_off[None, :, None]
b_off = np.nanmean(r1, axis=2)                                # (W, S, P, 2) that signer's shift in that word
e = r1 - b_off[:, :, None]
vmask = ~np.isnan(dev[..., 0])
ss_tot = np.nansum(dev ** 2, axis=(0, 1, 2, 4))
ss_a = np.nansum(np.where(vmask[..., None], np.broadcast_to(a_off[None, :, None], dev.shape), np.nan) ** 2, axis=(0, 1, 2, 4))
ss_b = np.nansum(np.where(vmask[..., None], np.broadcast_to(b_off[:, :, None], dev.shape), np.nan) ** 2, axis=(0, 1, 2, 4))
ss_e = np.nansum(e ** 2, axis=(0, 1, 2, 4))


def mode_of(v):
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan")
    h = np.floor(v / BIN).astype(int)
    b = collections.Counter(h.tolist()).most_common(1)[0][0]
    return (b + 0.5) * BIN


out_dir = ROOT / "results/psl_sent/signer_drift"
out_dir.mkdir(parents=True, exist_ok=True)
table = []
for p in range(P):
    d = 100 * D[:, :, p].ravel()
    d = d[~np.isnan(d)]
    r = 100 * rep[:, p]
    r = r[~np.isnan(r)]
    b = 100 * bw[:, :, p].ravel()
    b = b[~np.isnan(b)]
    tot = ss_tot[p] if ss_tot[p] > 0 else np.nan
    table.append({"point": NAMES[p], "group": GROUP[p], "pairs": len(d),
                  "drift_mean": float(d.mean()) if len(d) else np.nan,
                  "drift_median": float(np.median(d)) if len(d) else np.nan, "drift_mode": mode_of(d),
                  "repeat_mean": float(r.mean()) if len(r) else np.nan,
                  "words_mean": float(b.mean()) if len(b) else np.nan,
                  "share_signer": float(ss_a[p] / tot), "share_word_shift": float(ss_b[p] / tot),
                  "share_shape": float(ss_e[p] / tot)})
with open(out_dir / "landmark_drift.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    for t in table:
        w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in t.items()})

print("\nper point (percent of the unit): drift mean / median / mode | repeat | other words | shares signer / word shift / shape")
for t in table:
    print(f"  {t['point']:<30} {t['drift_mean']:6.1f} {t['drift_median']:6.1f} {t['drift_mode']:6.1f} | "
          f"{t['repeat_mean']:6.1f} | {t['words_mean']:6.1f} | {100 * t['share_signer']:4.0f} "
          f"{100 * t['share_word_shift']:4.0f} {100 * t['share_shape']:4.0f}   n={t['pairs']}")

groups = []
print("\nby group (mean over its points)")
for g in dict.fromkeys(GROUP):
    idx = [i for i in range(P) if GROUP[i] == g and "shoulder" not in NAMES[i]]
    row = {"group": g, "points": len(idx)}
    for k in ("drift_mean", "drift_median", "drift_mode", "repeat_mean", "words_mean", "share_signer",
              "share_word_shift", "share_shape"):
        row[k] = float(np.nanmean([table[i][k] for i in idx]))
    groups.append(row)
    print(f"  {g:<22} drift mean {row['drift_mean']:5.1f} median {row['drift_median']:5.1f} mode {row['drift_mode']:5.1f}"
          f" | repeat {row['repeat_mean']:5.1f} | other words {row['words_mean']:5.1f} | shares "
          f"{100 * row['share_signer']:3.0f} / {100 * row['share_word_shift']:3.0f} / {100 * row['share_shape']:3.0f}")

# nearest-mean test over the 81 words (all points with data), as it is and without the signer's own offset
a_sum = np.nansum(dev, axis=(0, 2))                           # (S, P, 2)
a_n = vmask.sum(axis=(0, 2))                                  # (S, P)
res = {"as_is": [0, 0], "offset_removed": [0, 0]}
for (w, s) in per:
    x = X[w, s]
    own_sum = np.nansum(dev[w, s], axis=0)                    # (P, 2)
    own_n = vmask[w, s].sum(axis=0)                           # (P,)
    n_rest = a_n[s] - own_n
    a_rest = np.where((n_rest >= 4 * L)[:, None], (a_sum[s] - own_sum) / np.maximum(n_rest, 1)[:, None], 0.0)
    for name, xx in (("as_is", x), ("offset_removed", x - a_rest[None])):
        d = np.linalg.norm(xx[None] - mu[:, s], axis=-1)      # (W, L, P)
        dist = np.nanmean(d.reshape(W, -1), axis=1)
        if np.isnan(dist[w]):
            continue
        res[name][0] += int(np.nanargmin(dist) == w)
        res[name][1] += 1
print("\nnearest-mean test over the 81 words (a signer against the mean of the OTHER signers):")
for k, (c, n) in res.items():
    print(f"  {k}: {c} of {n} = {100 * c / max(1, n):.1f} %")

lm = {p: (left_more[p], n_clips[p]) for p in train}
lefties = [p for p in train if lm[p][1] and lm[p][0] / lm[p][1] > 0.5]
print("\nsigners whose LEFT arm moves more in most of their clips:", len(lefties), "of", len(train), lefties)

summary = {"clips": int(sum(len(v) for v in per.values())), "signers": S, "words": W, "time_steps": L,
           "word_signer_pairs": len(per), "signers_per_word_median": float(np.median(signers_per_word)),
           "groups": groups, "nearest_mean": {k: {"right": c, "of": n} for k, (c, n) in res.items()},
           "left_arm_signers": lefties, "unit_note": "percent of shoulder width (positions) or of hand size (shapes)"}
(out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print("wrote", out_dir)
