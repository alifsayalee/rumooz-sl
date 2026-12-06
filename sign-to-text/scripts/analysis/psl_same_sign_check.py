"""Do the dictionary signer and the three HFAD signers make the same sign for the same word?
(PSL_SENTENCE_PLAN.md, Addenda 47, 49, 52: the limit "nobody has checked that the dictionary and HFAD use the same
sign for a word".) Analysis only, no training, no torch. The HFAD clips are test clips of X1_p0_HFAD3: nothing here is
used to train or tune a model.

    .venv\\Scripts\\python -I scripts\\analysis\\psl_same_sign_check.py [--sheets data/qc/same_sign] [--n-sheets 24]

Words: the 375 held-out words with exactly one training person (the dictionary signer) in X1_p0_HFAD3's plan.
Per clip: the sign range of the prepared points (as the model sees them), cut to FRAMES frames by straight lines.
Distance of two clips: a time-warped (DTW) mean over frames of: both wrists and elbows (shoulder widths) and, where
both clips found the hand, the hand's shape (its 21 points minus its wrist). The smaller of the plain and the
left-right mirrored comparison is taken (a left-handed signer).
Measure: a clip of signer A is the question, one clip per word of signer B is the list of 375 answers; how often is
the same word's clip the nearest (top-1) or among the five nearest (top-5)? Chance: 0.27 % and 1.3 %.
  HFAD -> dictionary   and   HFAD -> another HFAD signer   (the same words, the same measure)
Also per word: do the HFAD signers find each other (top-5) and do they find the dictionary's clip (top-5)?
With --sheets: skeleton pictures (dictionary above, the HFAD signers below; no faces, points only) for words drawn at
random with a fixed seed, to be looked at by a person.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "psl_sent"))
FRAMES = 24
HFAD = ("hfad_m1", "person205", "person255")
BODY_ARM = [3, 4, 5, 6]                      # l_elbow, r_elbow, l_wrist, r_wrist of the 7 body points
MIRROR_ARM = [1, 0, 3, 2]                    # within BODY_ARM
LH, RH = slice(7, 28), slice(28, 49)


def cut(seq, a, b):
    """-> arms (F, 4, 2), hands (F, 2, 21, 2) relative to the hand's first point, found (F, 2) bool."""
    xy = seq.xy[a:b + 1].astype(np.float64)
    fd = seq.found[a:b + 1]
    n = len(xy)
    pos = np.linspace(0, n - 1, FRAMES)
    i0 = np.clip(np.floor(pos).astype(int), 0, max(n - 2, 0))
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None, None]
    arms = (1 - w) * xy[i0][:, BODY_ARM] + w * xy[i1][:, BODY_ARM]
    near = np.rint(pos).astype(int)
    hands = np.stack([xy[near][:, LH] - xy[near][:, 7:8], xy[near][:, RH] - xy[near][:, 28:29]], axis=1)
    found = np.stack([fd[near][:, LH].all(1), fd[near][:, RH].all(1)], axis=1)
    return arms, hands, found


def mirrored(f):
    arms, hands, found = f
    a = arms[:, MIRROR_ARM].copy()
    a[..., 0] *= -1
    h = hands[:, ::-1].copy()
    h[..., 0] *= -1
    return a, h, found[:, ::-1].copy()


def frame_cost(q, g_arms, g_hands, g_found):
    """q: one clip; g_*: (G, F, ...). -> (G, F, F) cost of question frame i against answer frame j."""
    arms, hands, found = q
    d_arm = np.sqrt(((arms[None, :, None] - g_arms[:, None, :]) ** 2).sum(-1)).mean(-1)          # (G, F, F)
    d_h = np.sqrt(((hands[None, :, None] - g_hands[:, None, :]) ** 2).sum(-1)).mean(-1)           # (G, F, F, 2)
    both = found[None, :, None, :] & g_found[:, None, :, :]
    n = both.sum(-1)
    d_hand = np.where(n > 0, (d_h * both).sum(-1) / np.maximum(n, 1), 0.0)
    one = found[None, :, None, :] ^ g_found[:, None, :, :]                                        # hand seen in one only
    return d_arm + 2.0 * d_hand + 0.05 * one.sum(-1)


def dtw(cost):
    """(G, F, F) -> (G,) warped mean cost (steps: right, down, diagonal)."""
    g, f, _ = cost.shape
    acc = np.full((g, f, f), np.inf)
    acc[:, 0, 0] = cost[:, 0, 0]
    for i in range(f):
        for j in range(f):
            if i == 0 and j == 0:
                continue
            best = np.full(g, np.inf)
            if i > 0:
                best = np.minimum(best, acc[:, i - 1, j])
            if j > 0:
                best = np.minimum(best, acc[:, i, j - 1])
            if i > 0 and j > 0:
                best = np.minimum(best, acc[:, i - 1, j - 1])
            acc[:, i, j] = cost[:, i, j] + best
    return acc[:, -1, -1] / (2 * f)


def dist_to_gallery(q, gal):
    d1 = dtw(frame_cost(q, *gal))
    d2 = dtw(frame_cost(mirrored(q), *gal))
    return np.minimum(d1, d2)


def stack(feats):
    return (np.stack([f[0] for f in feats]), np.stack([f[1] for f in feats]), np.stack([f[2] for f in feats]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", default=None, help="folder for skeleton pictures (git-ignored data/qc/...)")
    ap.add_argument("--n-sheets", type=int, default=24)
    ap.add_argument("--out", default=str(ROOT / "results/analysis_same_sign/same_sign.json"))
    a = ap.parse_args()
    import y2_pack as P
    from rumooz_ml.psl_sent.pack import PointsPack, prepare
    from rumooz_ml.psl_sent.y_data import sign_range
    plan, tests = P.y22_plan_from_columns()
    people = defaultdict(set)
    for r in plan["train"]:
        people[r["token"]].add(r["person"])
    held = [it for it in tests["heldout"] if len(people.get(it["ref"], ())) == 1]
    words = sorted({it["ref"] for it in held})
    print(f"words: {len(words)}; HFAD test clips on them: {len(held)}; an item looks like {held[0]}")
    wset = set(words)
    drows = [r for r in plan["train"] if r["token"] in wset]
    assert {r["person"] for r in drows} == {"psl_dict"}, "a one-signer word whose signer is not the dictionary"
    pack = PointsPack(str(ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"))
    clips = {}

    def feat(key):
        c = prepare(pack.raw(key))
        lo, hi = sign_range(c)
        clips[key] = (c, lo, hi)
        return cut(c.seq, lo, hi)

    dict_f = defaultdict(list)
    for r in drows:
        dict_f[r["token"]].append((r["key"], feat(r["key"])))
    hf = {sg: {} for sg in HFAD}
    for it in held:
        hf[it["signer"]][it["ref"]] = (it["id"], feat(it["id"]))
    del pack
    print("dictionary clips per word:", dict(sorted(__import__("collections").Counter(len(v) for v in dict_f.values()).items())))
    widx = {w: i for i, w in enumerate(words)}
    # galleries
    d_keys, d_word, d_feats = [], [], []
    for w in words:
        for k, f in dict_f[w]:
            d_keys.append(k)
            d_word.append(widx[w])
            d_feats.append(f)
    d_word = np.array(d_word)
    gal_d = stack(d_feats)
    gal_h = {sg: stack([hf[sg][w][1] for w in words]) for sg in HFAD if len(hf[sg]) == len(words)}
    assert len(gal_h) == 3, {sg: len(v) for sg, v in hf.items()}

    def ranks(dist_per_word, wi):
        order = np.argsort(dist_per_word, kind="stable")
        return int(np.where(order == wi)[0][0]) + 1

    res = {"words": len(words), "frames": FRAMES, "to_dict": {}, "to_hfad": {}}
    rank_d = {sg: {} for sg in HFAD}
    rank_h = {}
    for sg in HFAD:
        for w in words:
            q = hf[sg][w][1]
            d = dist_to_gallery(q, gal_d)
            per_word = np.full(len(words), np.inf)
            np.minimum.at(per_word, d_word, d)
            rank_d[sg][w] = ranks(per_word, widx[w])
            for sg2 in HFAD:
                if sg2 != sg:
                    rank_h[(sg, sg2, w)] = ranks(dist_to_gallery(q, gal_h[sg2]), widx[w])
        r = np.array(list(rank_d[sg].values()))
        res["to_dict"][sg] = {"top1": float((r == 1).mean() * 100), "top5": float((r <= 5).mean() * 100),
                              "median_rank": float(np.median(r))}
        print(f"{sg} -> dictionary: top-1 {(r == 1).mean() * 100:.1f} %, top-5 {(r <= 5).mean() * 100:.1f} %, "
              f"median place {np.median(r):.0f} of {len(words)}", flush=True)
    for sg in HFAD:
        for sg2 in HFAD:
            if sg == sg2:
                continue
            r = np.array([rank_h[(sg, sg2, w)] for w in words])
            res["to_hfad"][f"{sg}->{sg2}"] = {"top1": float((r == 1).mean() * 100), "top5": float((r <= 5).mean() * 100),
                                              "median_rank": float(np.median(r))}
            print(f"{sg} -> {sg2}: top-1 {(r == 1).mean() * 100:.1f} %, top-5 {(r <= 5).mean() * 100:.1f} %, "
                  f"median place {np.median(r):.0f}")
    allr = np.array([rank_d[sg][w] for sg in HFAD for w in words])
    allh = np.array(list(rank_h.values()))
    res["mean"] = {"to_dict_top1": float((allr == 1).mean() * 100), "to_dict_top5": float((allr <= 5).mean() * 100),
                   "to_hfad_top1": float((allh == 1).mean() * 100), "to_hfad_top5": float((allh <= 5).mean() * 100)}
    print(f"ALL: HFAD -> dictionary top-1 {res['mean']['to_dict_top1']:.1f} %, top-5 {res['mean']['to_dict_top5']:.1f} % | "
          f"HFAD -> another HFAD signer top-1 {res['mean']['to_hfad_top1']:.1f} %, top-5 {res['mean']['to_hfad_top5']:.1f} %")
    # per word
    groups = {"hfad_agree_dict_found": [], "hfad_agree_dict_not_found": [], "hfad_disagree_dict_found": [],
              "hfad_disagree_dict_not_found": []}
    for w in words:
        hh = sum(1 for sg in HFAD for sg2 in HFAD if sg != sg2 and rank_h[(sg, sg2, w)] <= 5)       # of 6
        dd = sum(1 for sg in HFAD if rank_d[sg][w] <= 5)                                             # of 3
        g = ("hfad_agree" if hh >= 4 else "hfad_disagree") + ("_dict_found" if dd >= 2 else "_dict_not_found")
        groups[g].append(w)
    res["groups"] = {k: len(v) for k, v in groups.items()}
    res["group_words"] = groups
    print("per word (HFAD agree = at least 4 of the 6 signer pairs find each other in the first five; dictionary found = "
          "at least 2 of the 3 HFAD signers have the dictionary's clip in the first five):")
    for k, v in groups.items():
        print(f"   {k}: {len(v)} words, e.g. {v[:8]}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out.relative_to(ROOT).as_posix())
    if a.sheets:
        sheets(Path(a.sheets), a.n_sheets, words, dict_f, hf, clips, rank_d)
    return 0


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
BODY_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]


def draw(ax, xy, found, title=None):
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(2.6, -2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, j in BODY_EDGES:
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="0.35", lw=1.5)
    if found[0]:
        ax.plot(xy[0, 0], xy[0, 1], "o", color="0.35", ms=7)
    for base, col in ((7, "tab:blue"), (28, "tab:red")):
        if found[base:base + 21].all():
            for i, j in HAND_EDGES:
                ax.plot([xy[base + i, 0], xy[base + j, 0]], [xy[base + i, 1], xy[base + j, 1]], color=col, lw=1.0)
    if title:
        ax.set_title(title, fontsize=7, loc="left")


def sheets(folder: Path, n: int, words, dict_f, hf, clips, rank_d) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261206)
    pick = [words[i] for i in sorted(rng.choice(len(words), size=min(n, len(words)), replace=False))]
    cols = 8
    listing = []
    for k, w in enumerate(pick):
        rows = [("dictionary", dict_f[w][0][0])] + [(sg, hf[sg][w][0]) for sg in HFAD]
        fig, axes = plt.subplots(len(rows), cols, figsize=(cols * 1.5, len(rows) * 1.7))
        for r, (who, key) in enumerate(rows):
            c, lo, hi = clips[key]
            idx = np.rint(np.linspace(lo, hi, cols)).astype(int)
            for j, t in enumerate(idx):
                draw(axes[r, j], c.seq.xy[t], c.seq.found[t],
                     f"{who}  ({hi - lo + 1} frames)" if j == 0 else None)
        places = ", ".join(f"{sg} {rank_d[sg][w]}" for sg in HFAD)
        fig.suptitle(f"word {k + 1}: '{w}'   (place of the dictionary's clip among 375 for each HFAD signer: {places})",
                     fontsize=9)
        fig.tight_layout()
        name = f"same_sign_{k + 1:02d}.png"
        fig.savefig(folder / name, dpi=80)
        plt.close(fig)
        listing.append({"n": k + 1, "word": w, "file": name, "dict_place": {sg: rank_d[sg][w] for sg in HFAD}})
    (folder / "words.json").write_text(json.dumps(listing, indent=1), encoding="utf-8")
    print(f"wrote {len(pick)} sheets to {folder}")


if __name__ == "__main__":
    sys.exit(main())
