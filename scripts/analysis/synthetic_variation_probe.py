r"""Rough, model-free probe: would "people-like" synthetic variants of the dictionary takes help recognise NEW people?

    .venv\Scripts\python -I scripts\analysis\synthetic_variation_probe.py [--k 20] [--out results/analysis_signer_variation]

Nearest-template recogniser on the dominant-hand path + handshape (DTW, scripts/analysis/signer_variation.py streams):
each HFAD / Hassan clip gets the word whose templates are closest. Templates per word:
  none      the 2 dictionary takes
  aug       + k copies of each take through our training augmentation (M5 rung C settings)
  aug+people + k copies through our augmentation AND people-like changes measured in signer_variation.py:
             dominant hand held higher / lower (N(0, 0.5) sw) and left / right (N(0, 0.1) sw), elbow moved half as far;
             movement bigger / smaller (x exp(N(0, 0.15)) around the clip's mean wrist position)
The sizes come from two different people signing the same sign in PakSign / WLPSL / FDMSE (typical height
difference 0.43-0.54 sw, side 0.08-0.15 sw, size 9-16 %). Exploratory: HFAD / Hassan have been reused many times,
and a template matcher is not the ST-GCN; the point is the direction of the change, not the level.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("sv", ROOT / "scripts/analysis/signer_variation.py")
sv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sv)

from rumooz_ml import dataset as ds  # noqa: E402

ELBOW_R = 6


SCALE = {"height": 0.5, "side": 0.1, "size": 0.15}   # --mild: 0.15 / 0.05 / 0.10


def people_like(a: np.ndarray, rng) -> np.ndarray:
    """Move the dominant hand's signing location and change its movement size (model frame, canonical clip)."""
    b = a.copy()
    dx, dy = rng.normal(0, SCALE["side"]), rng.normal(0, SCALE["height"])          # y in the model frame points DOWN
    s = float(np.exp(rng.normal(0, SCALE["size"])))
    hand = b[:, sv.RH]
    centre = np.nanmean(hand[:, 0], axis=0)
    b[:, sv.RH] = centre + (hand - centre) * s + np.array([dx, dy])
    b[:, ELBOW_R] = b[:, ELBOW_R] + 0.5 * np.array([dx, dy])
    return b


def as_tensor(a: np.ndarray):
    import torch

    x = torch.from_numpy(np.nan_to_num(a.transpose(2, 0, 1), nan=0.0)).float()
    miss = torch.from_numpy(np.isnan(a).any(-1))
    x[0][miss], x[1][miss] = sv.MISS[0], sv.MISS[1]
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_signer_variation"))
    ap.add_argument("--mild", action="store_true", help="smaller people-like changes (height 0.15, side 0.05, size 0.10)")
    a = ap.parse_args(argv)
    if a.mild:
        SCALE.update(height=0.15, side=0.05, size=0.10)
    import torch

    from rumooz_ml import train as tr

    torch.manual_seed(0)
    np.random.seed(0)
    rng = np.random.default_rng(0)
    cfg = tr.TrainConfig(shear_std=0.1, rotation_std=0.1, scale_std=0.1, time_stretch=0.2, aug_missing_xy=sv.MISS,
                         mirror_p=0.0, stretch_p=0.5, stretch_std=0.1, bottom_crop_p=0.5, bottom_crop_y=(0.8, 2.2),
                         hand_drop_p=0.5, hand_drop_both_p=0.3, hand_drop_frac=(0.1, 0.6), jitter_std=0.01,
                         frame_drop_p=0.3, frame_drop_max=0.2)
    lm = ROOT / "data" / "landmarks"
    pairs = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", lm)
    train, test, _ = ds.build_examples(pairs, sv.LOADER, log=lambda *x: None,
                                       split_overrides=ds.read_split_overrides(ROOT / "configs/split_overrides.csv"))
    words = sorted({str(e.word_id) for e in train})

    def st(arr):
        return sv.streams(sv.smooth(arr))

    templates = {"none": [], "aug": [], "aug+people": []}
    for e in train:
        base = sv.canonical(sv.model_frame(e.x))[0]
        s0 = st(base)
        if s0 is None:
            continue
        for kind in templates:
            templates[kind].append((str(e.word_id), s0))
        for _ in range(a.k):
            aug = sv.canonical(sv.mask_collapsed(sv.model_frame(tr.augment(as_tensor(base), cfg))))[0]
            s1 = st(aug)
            if s1 is not None:
                templates["aug"].append((str(e.word_id), s1))
            ppl = sv.canonical(sv.mask_collapsed(sv.model_frame(tr.augment(as_tensor(people_like(base, rng)), cfg))))[0]
            s2 = st(ppl)
            if s2 is not None:
                templates["aug+people"].append((str(e.word_id), s2))
    queries = [("HFAD", str(e.word_id), st(sv.canonical(sv.model_frame(e.x))[0])) for e in test]
    for r in csv.DictReader(open(ROOT / "configs/hassan_test_pairs.csv", encoding="utf-8")):
        if (r.get("word_id") or "").strip():
            arr = sv.load_npz_clip(lm / "hassan" / Path(r["npz_path"]).name, "hassan", int(r["start_frame"]), int(r["end_frame"]))
            queries.append(("Hassan", r["word_id"], st(sv.canonical(arr)[0])))
    queries = [q for q in queries if q[2] is not None]

    # distance scale: medians over a sample, so path and handshape count equally
    samp = [(queries[i % len(queries)][2], templates["none"][j % len(templates["none"])][1]) for i, j in
            zip(range(400), rng.integers(0, 10 ** 6, 400))]
    med = {k: float(np.median(sv.dtw_batch(np.stack([q[k] for q, _ in samp]), np.stack([t[k] for _, t in samp]))))
           for k in ("path", "shape")}
    res = {}
    for kind, tl in templates.items():
        T = {k: np.stack([t[1][k] for t in tl]) for k in ("path", "shape")}
        tw = np.array([t[0] for t in tl])
        for src in ("HFAD", "Hassan"):
            qs = [q for q in queries if q[0] == src]
            ranks = []
            for _, w, q in qs:
                d = sum(np.concatenate([sv.dtw_batch(np.repeat(q[k][None], min(4000, len(tl) - s), 0), T[k][s:s + 4000])
                                        for s in range(0, len(tl), 4000)]) / med[k] for k in ("path", "shape"))
                best = {ww: d[tw == ww].min() for ww in words}
                order = sorted(words, key=best.get)
                ranks.append(order.index(w) + 1)
            ranks = np.array(ranks)
            res[f"{src} | {kind}"] = {"n_queries": int(len(ranks)), "n_templates": int(len(tl)),
                                      "top1": round(100 * float((ranks == 1).mean()), 1),
                                      "top5": round(100 * float((ranks <= 5).mean()), 1),
                                      "mrr": round(100 * float((1 / ranks).mean()), 1)}
            print(src, kind, res[f"{src} | {kind}"], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"synthetic_probe{'_mild' if a.mild else ''}.json").write_text(json.dumps(
        {"k": a.k, "people_like_scale": SCALE, "distance_medians": med, "results": res}, indent=1),
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
