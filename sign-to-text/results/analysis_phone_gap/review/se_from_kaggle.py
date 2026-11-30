"""Reviewer: SE guess for G and a D-like quantity from the ALREADY-SAVED Kaggle ctrl logits (no new scoring).
Sets read: hfad (main logits), hassan, p205, paksign; as a 'transformed clean' proxy: hfad_t, hassan_t, p205_cut
(re-extracted / cut versions of the same clean clips, also already scored)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import my_stats as ms  # noqa: E402

G = ms.ROOT / "results" / "kaggle_alifsayali_rumooz-rep-ft" / "results" / "rep_grid"


def load(seed: int, tag: str):
    stem = f"ctrl__shots-2__seed-{seed}" + (f"__{tag}" if tag else "")
    lg = np.load(G / f"{stem}__logits.npy")
    with open(G / f"{stem}__pred.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert lg.shape[0] == len(rows), (stem, lg.shape, len(rows))
    return lg, rows


def rr_fast(lg, words, classes):
    cid = {c: i for i, c in enumerate(classes)}
    y = np.array([cid[w] for w in words])
    zy = lg[np.arange(len(y)), y][:, None]
    return 1.0 / ((lg > zy).sum(1) + 1)


def main():
    W = ms.pak_words()
    clean_sets, proxy = ("", "hassan", "p205"), ("hfad_t", "hassan_t", "p205_cut")
    cr = {"base": [], "all": []}
    pr = {"raw": [], "all": []}
    meta = {}
    for s in range(6):
        classes = json.loads((G / f"ctrl__shots-2__seed-{s}.json").read_text(encoding="utf-8"))["class_order"]
        base, prox, cw, cw2 = [], [], [], []
        for a, b in zip(clean_sets, proxy):
            lg, rows = load(s, a)
            words = [r["word_id"] for r in rows]
            base.append(rr_fast(lg, words, classes)); cw += words
            lg2, rows2 = load(s, b)
            words2 = [r["word_id"] for r in rows2]
            assert words2 == words, (a, b)
            prox.append(rr_fast(lg2, words2, classes))
        lg, rows = load(s, "paksign")
        pw = [r["word_id"] for r in rows]
        pp = [r["npz"].split("_")[0] for r in rows]
        r = rr_fast(lg, pw, classes)
        cr["base"].append(np.concatenate(base)); cr["all"].append(np.concatenate(prox))
        pr["raw"].append(r); pr["all"].append(r)          # no PakSign variant exists: R = 0 proxy
        meta = {"clean_words": cw, "pak_words": pw, "pak_people": pp}
    cr = {k: np.array(v) for k, v in cr.items()}
    pr = {k: np.array(v) for k, v in pr.items()}
    n_matched = sum(w in set(W) for w in meta["clean_words"])
    print(f"clean clips on matched words: {n_matched}; PakSign clips {len(meta['pak_words'])}, people "
          f"{sorted(set(meta['pak_people']))}")
    res = ms.analyse(cr, pr, meta, n_boot=10000)
    for k in ("G", "F_all", "Df", "Dr"):
        v = res[k]
        print(f"{k:6s} d={v['d']:+.4f} se={v['se']:.4f} (boot {v['se_boot']:.4f}, seed var {v['seed_var']:.6f})")
    # levels
    lv = ms.analyse({"base": cr["base"], "all": cr["base"]}, pr, meta, n_boot=2000)
    print("(check) G with proxy=base:", round(lv["G"]["d"], 4))
    W2 = [w for w in W]
    Pp = sorted(set(meta["pak_people"]))
    cb = ms.clean_cells(cr["base"].mean(0), meta["clean_words"], W2)
    pc = ms.pak_cells(pr["raw"].mean(0), meta["pak_words"], meta["pak_people"], W2, Pp)
    print("clean(base) matched:", round(ms.clean_lvl(cb, range(len(W2))), 4), " pak(raw):",
          round(ms.pak_lvl(pc, range(len(W2)), range(len(Pp))), 4))
    print("per-person pak RR:", [round(float(np.nanmean(pc[a])), 3) for a in range(len(Pp))])
    print("clean word cells:", dict(zip(W2, np.round(cb, 3))))
    print("decisions: G thresh 1.645*se =", round(1.645 * res["G"]["se"], 4),
          "; D set-up thresh 1.96*se(Df) =", round(1.96 * res["Df"]["se"], 4),
          "; Dr (R=0 proxy) se =", round(res["Dr"]["se"], 4))


if __name__ == "__main__":
    main()
