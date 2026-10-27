"""Frozen-encoder probes: is the ASL (GISLR) encoder's representation simply better for our inputs? (CPU, read-only)

    .venv\\Scripts\\python scripts\\analysis\\m4_features.py

No training of any network. Each pretrained encoder is used FROZEN (eval mode, one clip at a time, no padding) on the
exact M3 / M4 inputs (dataset.build_examples with the m3/m4 loader settings, packaged landmarks = the Kaggle files):

  encoders   asl_stgcn (M4 checkpoint), include_stgcn, include_slgcn, include_dpc (OpenHands INCLUDE checkpoints),
             random_stgcn (same architecture, random weights, 3 seeds: what the architecture alone gives)
  features   ST-GCN / SL-GCN: encoder output (global average over time and nodes); DPC: GRU context after final_bn
  classifier nearest class prototype, cosine similarity after subtracting the mean PSL training feature
             (prototype = mean of the word's dictionary takes). 2-shot = both takes; 1-shot = take 1 or take 2
             (mean of the two). Also a linear probe (logistic regression on the frozen, standardised features of the
             200 PSL takes). Nothing is fitted on HFAD / Hassan.
  scored on  HFAD (all 100 / full 93 / clean 48), Hassan (41 / clean subset), and the held-out dictionary take
             (1-shot prototype from one take, classify the other; the 9 duplicate-take words excluded) = same signer.
  variants   loader missing_xy = (-3.78, -2.94) (M3 / M4 setting) and missing_xy = None (OpenHands upstream: missing
             points at the clip-specific normalised zero) -> how sensitive each encoder is to that pipeline detail.
  stress     held-out dictionary take with the dominant (right) hand set missing for a contiguous 0 / 30 / 60 % of
             the frames, or every hand point below a line 1.5 shoulder widths under the shoulders set missing
             (tight framing, like HFAD): how fast each frozen encoder's same-signer accuracy degrades.

Outputs in results/analysis_review_m4m5/: frozen_probe.csv, frozen_probe_perword.csv, frozen_probe.md
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from rumooz_ml import dataset as ds  # noqa: E402
from rumooz_ml import extra_tests as xt  # noqa: E402
from rumooz_ml import openhands_compat as oh  # noqa: E402

OUT = ROOT / "results/analysis_review_m4m5"
LM = ROOT / "kaggle_upload/rumooz-psl-landmarks"   # the files the Kaggle runs used (data hash afbaa05a4e01)
MODELS = ROOT / "models/openhands"
STGCN_CFG = MODELS / "include_stgcn/include/st_gcn/config.yaml"
ENCODERS = {
    "asl_stgcn": ("openhands", STGCN_CFG, MODELS / "asl_stgcn/asl_stgcn.ckpt"),
    "include_stgcn": ("openhands", STGCN_CFG, MODELS / "include_stgcn/include/st_gcn/epoch=215-step=23543.ckpt"),
    "include_slgcn": ("openhands", MODELS / "include_slgcn/include/sl_gcn/config.yaml",
                      MODELS / "include_slgcn/include/sl_gcn/epoch=112-step=12203.ckpt"),
    "include_dpc": ("dpc", None, MODELS / "include_dpc/epoch=153-step=8315.ckpt"),
    "random_stgcn_s0": ("random", STGCN_CFG, 0),
    "random_stgcn_s1": ("random", STGCN_CFG, 1),
    "random_stgcn_s2": ("random", STGCN_CFG, 2),
}
M3_LOADER = dict(target_fps=25.0, max_gap_s=0.0, canvas_aspect=1.7777778, missing_xy=(-3.78, -2.94))
SPOT = M3_LOADER["missing_xy"]
RHAND27 = list(range(17, 27))  # 27-point layout: 0 nose, 1-2 eyes, 3-4 shoulders, 5-6 elbows, 7-16 left hand, 17-26 right hand
HANDS27 = list(range(7, 27))


def build_encoder(name: str):
    kind, cfg, ck = ENCODERS[name]
    if kind == "openhands":
        model, _ = oh.load_pretrained(cfg, ck)
        enc = model.encoder.eval()
        return lambda x: enc(x)
    if kind == "random":
        torch.manual_seed(int(ck))
        model = oh.build_model(cfg, 100)
        enc = model.encoder.eval()
        return lambda x: enc(x)
    model, _ = oh.load_dpc(ck)
    model.eval()

    def f(x):
        blk = torch.stack([oh.to_dpc_windows(xx) for xx in x])
        b, n, c, t, v = blk.shape
        feat = torch.relu(model.conv_encoder(blk.view(b * n, c, t, v)))
        ctx, _ = model.agg(feat.view(b, n, model.feature_size))
        return model.final_bn(ctx[:, -1, :])
    return f


@torch.no_grad()
def featurize(fn, xs: list) -> np.ndarray:
    return np.stack([fn(x[None].float())[0].numpy() for x in xs])


def proto_scores(train_f, train_w, test_f, classes, mu):
    """cosine to class prototypes (mean of L2-normalised, mean-centred features) -> (n_test, n_classes)."""
    def nz(a):
        a = a - mu
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    tf = nz(train_f)
    P = np.stack([tf[[i for i, w in enumerate(train_w) if w == c]].mean(0) for c in classes])
    P = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-8)
    return nz(test_f) @ P.T


def linear_probe(train_f, train_w, test_fs, classes, wd: float = 1e-2, steps: int = 500):
    """Multinomial logistic regression on frozen features (standardised with the PSL training mean / sd), full-batch
    Adam; a convex fit, so no seed dependence beyond float noise. Returns the class scores of each test set."""
    mu, sd = train_f.mean(0), train_f.std(0) + 1e-6
    X = torch.tensor((train_f - mu) / sd, dtype=torch.float32)
    cid = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cid[w] for w in train_w])
    lin = torch.nn.Linear(X.shape[1], len(classes))
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(X), y).backward()
        opt.step()
    with torch.no_grad():
        return [lin(torch.tensor((f - mu) / sd, dtype=torch.float32)).numpy() for f in test_fs]


def topk(S, classes, truth, k):
    idx = np.argsort(-S, axis=1)[:, :k]
    return np.array([truth[i] in [classes[j] for j in idx[i]] for i in range(len(truth))], float)


def drop_right_hand(x, frac: float, rng):
    x = x.clone()
    t = x.shape[1]
    n = int(round(frac * t))
    if n <= 0:
        return x
    s = int(rng.integers(0, t - n + 1))
    x[0, s:s + n, RHAND27] = SPOT[0]
    x[1, s:s + n, RHAND27] = SPOT[1]
    return x


def bottom_crop(x, y0: float):
    """Tight framing, as rumooz_ml.augment27.bottom_crop (M5): in every frame where any point of a hand lies more
    than y0 normalised units (~shoulder widths) below the clip's shoulder centre, that WHOLE hand is missing
    (MediaPipe detects a hand all-or-nothing); pose points stay. y grows downwards; coordinates are shoulder-centred."""
    x = x.clone()
    is_spot = (x[0] == SPOT[0]) & (x[1] == SPOT[1])
    below = (x[1] > y0) & ~is_spot
    for h in (range(7, 17), range(17, 27)):
        h = list(h)
        gone = below[:, h].any(dim=1)
        for v in h:
            x[0, gone, v] = SPOT[0]
            x[1, gone, v] = SPOT[1]
    return x


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    pairs = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", LM)
    subs = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    hsubs = json.loads((ROOT / "configs/hassan_test_subsets.json").read_text(encoding="utf-8"))
    rows, perword = [], []
    data = {}
    for variant, mxy in (("fixed_spot", SPOT), ("upstream_zero", None)):
        cfg = ds.LoaderConfig(**{**M3_LOADER, "missing_xy": mxy})
        pool, test, rep = ds.build_examples(pairs, cfg, log=lambda *a: None)
        hs = xt.load_test_set({"name": "hassan", "pairs_csv": "configs/hassan_test_pairs.csv", "source": "hassan"},
                              ROOT, ROOT / "data/landmarks", cfg, log=lambda *a: None)["examples"]
        data[variant] = (pool, test, hs)
        print(f"[data] {variant}: pool {len(pool)} test {len(test)} hassan {len(hs)}", flush=True)
    pool, test, hs = data["fixed_spot"]
    classes = sorted({e.word_id for e in pool}, key=lambda w: (len(w), w))
    dup = {e.word_id for e in pool if e.stats.get("duplicate_take")}
    words = [e.word_id for e in test]
    hwords = [e.word_id for e in hs]
    m_full = np.array([w in set(subs["full"]) for w in words])
    m_clean = np.array([w in set(subs["clean"]) for w in words])
    hm_clean = np.array([w in set(hsubs["clean"]) for w in hwords])
    rng = np.random.default_rng(0)

    for name in ENCODERS:
        fn = build_encoder(name)
        for variant in ("fixed_spot", "upstream_zero"):
            if variant == "upstream_zero" and name.startswith("random"):
                continue
            pool_v, test_v, hs_v = data[variant]
            Ftr = featurize(fn, [e.x for e in pool_v])
            Fte = featurize(fn, [e.x for e in test_v])
            Fhs = featurize(fn, [e.x for e in hs_v])
            trw = [e.word_id for e in pool_v]
            take = np.array([e.take for e in pool_v])
            mu = Ftr.mean(0)
            res = {"encoder": name, "loader": variant, "dim": Ftr.shape[1]}
            # 2-shot
            S2 = proto_scores(Ftr, trw, Fte, classes, mu)
            H2 = proto_scores(Ftr, trw, Fhs, classes, mu)
            t1, t5 = topk(S2, classes, words, 1), topk(S2, classes, words, 5)
            h1, h5 = topk(H2, classes, hwords, 1), topk(H2, classes, hwords, 5)
            res.update({"hfad2_top1_all": t1.mean(), "hfad2_top1_full": t1[m_full].mean(), "hfad2_top1_clean": t1[m_clean].mean(),
                        "hfad2_top5_all": t5.mean(), "hfad2_top5_clean": t5[m_clean].mean(),
                        "hassan2_top1_all": h1.mean(), "hassan2_top1_clean": h1[hm_clean].mean(), "hassan2_top5_all": h5.mean()})
            LS, LH = linear_probe(Ftr, trw, [Fte, Fhs], classes)
            l1, lh1 = topk(LS, classes, words, 1), topk(LH, classes, hwords, 1)
            res.update({"lin2_hfad_top1_all": l1.mean(), "lin2_hfad_top1_clean": l1[m_clean].mean(),
                        "lin2_hassan_top1_all": lh1.mean(), "lin2_hassan_top1_clean": lh1[hm_clean].mean()})
            if variant == "fixed_spot":
                for i, w in enumerate(words):
                    perword.append({"encoder": name, "word_id": w, "proto2_top1": int(t1[i]), "proto2_top5": int(t5[i]),
                                    "lin2_top1": int(l1[i])})
            # 1-shot (take 1 or take 2) + held-out take (same signer)
            a1, ac1, ho, ho_stress = [], [], [], {}
            for k in (1, 2):
                sel = take == k
                S1 = proto_scores(Ftr[sel], [w for w, s in zip(trw, sel) if s], Fte, classes, mu)
                a1.append(topk(S1, classes, words, 1).mean())
                ac1.append(topk(S1, classes, words, 1)[m_clean].mean())
                other = [i for i, e in enumerate(pool_v) if e.take == 3 - k and e.word_id not in dup]
                Sh = proto_scores(Ftr[sel], [w for w, s in zip(trw, sel) if s], Ftr[other], classes, mu)
                ho.append(topk(Sh, classes, [trw[i] for i in other], 1).mean())
                if variant == "fixed_spot":
                    for tag, tf in (("rhand_drop30", lambda x: drop_right_hand(x, 0.3, rng)),
                                    ("rhand_drop60", lambda x: drop_right_hand(x, 0.6, rng)),
                                    ("bottom_crop1.5", lambda x: bottom_crop(x, 1.5))):
                        Fs = featurize(fn, [tf(pool_v[i].x) for i in other])
                        Ss = proto_scores(Ftr[sel], [w for w, s in zip(trw, sel) if s], Fs, classes, mu)
                        ho_stress.setdefault(tag, []).append(topk(Ss, classes, [trw[i] for i in other], 1).mean())
            res.update({"hfad1_top1_all": float(np.mean(a1)), "hfad1_top1_clean": float(np.mean(ac1)),
                        "heldout_take1_top1": float(np.mean(ho))})
            for tag, v in ho_stress.items():
                res[f"heldout_{tag}_top1"] = float(np.mean(v))
            rows.append(res)
            print({k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)

    # random_stgcn: mean over its 3 seeds as one row
    rnd = [r for r in rows if r["encoder"].startswith("random_stgcn")]
    keys = [k for k in rnd[0] if k not in ("encoder", "loader", "dim")]
    rows.append({"encoder": "random_stgcn (mean of 3)", "loader": "fixed_spot", "dim": rnd[0]["dim"],
                 **{k: float(np.mean([r[k] for r in rnd if k in r])) for k in keys}})
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "frozen_probe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "frozen_probe_perword.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(perword[0]))
        w.writeheader()
        w.writerows(perword)

    pct = lambda v: f"{100 * v:.1f}" if isinstance(v, float) and v == v else ""  # noqa: E731
    L = ["# Frozen-encoder probe (no network trained; nearest class prototype on frozen features)", "",
         "Generated by `scripts/analysis/m4_features.py`. Inputs = the exact M3 / M4 PSL and HFAD tensors (packaged landmarks, "
         "m3/m4 loader). Prototype = mean of the word's dictionary takes (centred, L2-normalised features, cosine). "
         "Top-1 / top-5 in %. `heldout take` = same PSL signer, the other take (1-shot prototype; 9 duplicate-take words "
         "excluded). Stress columns: the held-out take with the right (dominant) hand missing for a contiguous 30 / 60 % "
         "of frames, or every hand point more than 1.5 shoulder widths below the shoulders set missing.", "",
         "| encoder | loader | HFAD 2-shot top-1 all | full | clean | top-5 clean | HFAD 1-shot top-1 all | clean | "
         "Hassan 2-shot top-1 (41) | clean | linear probe HFAD all | clean | linear probe Hassan all | clean | "
         "held-out take | right hand -30% | -60% | bottom crop |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["encoder"].startswith("random_stgcn_s"):
            continue
        L.append(f"| {r['encoder']} | {r['loader']} | {pct(r['hfad2_top1_all'])} | {pct(r['hfad2_top1_full'])} | "
                 f"{pct(r['hfad2_top1_clean'])} | {pct(r['hfad2_top5_clean'])} | {pct(r['hfad1_top1_all'])} | "
                 f"{pct(r['hfad1_top1_clean'])} | {pct(r['hassan2_top1_all'])} | {pct(r['hassan2_top1_clean'])} | "
                 f"{pct(r['lin2_hfad_top1_all'])} | {pct(r['lin2_hfad_top1_clean'])} | {pct(r['lin2_hassan_top1_all'])} | "
                 f"{pct(r['lin2_hassan_top1_clean'])} | "
                 f"{pct(r['heldout_take1_top1'])} | {pct(r.get('heldout_rhand_drop30_top1', float('nan')))} | "
                 f"{pct(r.get('heldout_rhand_drop60_top1', float('nan')))} | {pct(r.get('heldout_bottom_crop1.5_top1', float('nan')))} |")
    (OUT / "frozen_probe.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
