r"""Report for scripts/analysis/signer_variation.py: numbers (summary.json, summary.md) and figures (fig_*.png).

    .venv\Scripts\python -I scripts\analysis\signer_variation_report.py [--dir results/analysis_signer_variation]

All lengths are in shoulder widths (sw: the model's unit after CenterAndScaleNormalize), times in seconds.
"Typical difference between two people" = the median over pairs of two different people signing the same sign
(within one dataset); for our augmentation, the median over pairs (original take, one augmented copy of it).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed order
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1d", "#6b6a63", "#e4e3dd"
KINDS = ["same person twice", "original vs augmented copy", "two people, same sign", "two people, other sign"]
KIND_COLOR = dict(zip(KINDS, [SERIES[0], SERIES[3], SERIES[1], SERIES[2]]))
REAL = ["PakSign", "WLPSL", "FDMSE", "ours: dictionary / HFAD / Hassan"]
# FDMSE signers' APPARENT gender, judged by Claude from one frame each (D:/tools/kaggle_fdmse_extract/qc/contact_sheet.jpg,
# 30 Oct 2026). Visual guesses, not FDMSE metadata (it has none per signer); may be wrong.
FDMSE_APPARENT = {**{f"s{i:04d}": "man" for i in (1, 2, 3, 4, 5, 6, 7, 8, 19, 20)},
                  **{f"s{i:04d}": "woman" for i in range(9, 19)}}


def auc_less(x: np.ndarray, y: np.ndarray) -> float:
    """P(a random x < a random y) (+ half the ties)."""
    x, y = np.sort(np.asarray(x)), np.sort(np.asarray(y))
    lt = np.searchsorted(y, x, side="right")
    le = np.searchsorted(y, x, side="left")
    return float(((len(y) - lt) + 0.5 * (lt - le)).sum() / (len(x) * len(y)))


def pair_diffs(pairs: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Per pair: relative tempo / size / limb differences (|log ratio|) and location shift (sw)."""
    f = feats.set_index("clip_id")
    a, b = f.loc[pairs["i"].values].reset_index(drop=True), f.loc[pairs["j"].values].reset_index(drop=True)
    size = lambda d: np.hypot(d["extent_x"], d["extent_y"])  # noqa: E731
    out = pairs[["source", "kind"]].reset_index(drop=True).copy()
    out["tempo"] = np.abs(np.log(a["hand_s"] / b["hand_s"]))
    out["size"] = np.abs(np.log(size(a) / size(b)))
    out["height"] = np.abs(a["wrist_y_up"] - b["wrist_y_up"])
    out["side"] = np.abs(a["wrist_x"] - b["wrist_x"])
    for k in ("upper_arm", "forearm", "hand_len"):
        out[k] = np.abs(np.log(a[k] / b[k]))
    out["speed"] = np.abs(np.log(a["path_per_s"] / b["path_per_s"]))
    return out.replace([np.inf, -np.inf], np.nan)


def pct(v: float) -> float:
    """|log ratio| -> 'differs by x %' (the larger over the smaller)."""
    return float(100 * (np.exp(v) - 1))


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "results" / "analysis_signer_variation"))
    ap.add_argument("--examples", action="store_true", help="also draw the example-path figure (loads clips)")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    feats = pd.read_csv(d / "clips_features.csv")
    pairs = pd.read_csv(d / "pairs_dtw.csv")
    S = {"n_clips": feats.groupby("source").size().to_dict()}

    # 1. distances: medians and "how often is a same-sign pair closer than an other-sign pair"
    med = pairs.groupby(["source", "kind"])[["path", "path_c", "path_cs", "shape"]].median()
    S["median_distance"] = {f"{s} | {k}": v for (s, k), v in med.round(3).to_dict("index").items()}
    S["auc_same_vs_other"] = {}
    for src in REAL + ["PakSign_same_person", "dictionary_same_person"]:
        if src.endswith("_same_person"):
            s0 = src.split("_")[0]
            x = pairs[(pairs.source == s0) & (pairs.kind == "same person twice")]
            y = pairs[(pairs.source == s0) & (pairs.kind.isin(["same person, other sign", "two people, other sign"]))]
        else:
            x = pairs[(pairs.source == src) & (pairs.kind == "two people, same sign")]
            y = pairs[(pairs.source == src) & (pairs.kind == "two people, other sign")]
        if len(x) and len(y):
            S["auc_same_vs_other"][src] = {m: round(auc_less(x[m], y[m]), 3) for m in ("path", "path_c", "path_cs", "shape")}
    # how much of the between-person gap is location / size (PakSign: has repetitions of the same person)
    pk = med.loc["PakSign"]
    gap = {m: pk.loc["two people, same sign", m] - pk.loc["same person twice", m] for m in ("path", "path_c", "path_cs")}
    S["paksign_gap"] = {k: round(float(v), 3) for k, v in gap.items()}

    # 2. per-pair differences: real people vs our augmentation
    pdiff = pair_diffs(pairs, feats)
    real = pdiff[(pdiff.kind == "two people, same sign") & pdiff.source.isin(REAL)]
    aug = pdiff[pdiff.kind == "original vs augmented copy"]
    same = pdiff[(pdiff.kind == "same person twice")]
    cov = {}
    for k in ("tempo", "size", "speed", "upper_arm", "forearm", "hand_len"):
        cov[k] = {"real_by_source": {s: round(pct(real[real.source == s][k].median()), 1) for s in REAL},
                  "real_p90": round(pct(real[k].quantile(0.9)), 1), "real_median": round(pct(real[k].median()), 1),
                  "same_person_median": round(pct(same[k].median()), 1),
                  "aug_median": round(pct(aug[k].median()), 1), "aug_p90": round(pct(aug[k].quantile(0.9)), 1)}
    for k in ("height", "side"):
        cov[k] = {"real_by_source": {s: round(float(real[real.source == s][k].median()), 3) for s in REAL},
                  "real_p90": round(float(real[k].quantile(0.9)), 3), "real_median": round(float(real[k].median()), 3),
                  "same_person_median": round(float(same[k].median()), 3),
                  "aug_median": round(float(aug[k].median()), 3), "aug_p90": round(float(aug[k].quantile(0.9)), 3)}
    S["coverage"] = cov
    shp = pairs.groupby("kind")["shape"].median()
    S["handshape_median"] = {k: round(float(v), 3) for k, v in shp.items()}

    # 3. people: body proportions per signer, groups (dictionary man / woman / boy)
    body = ["upper_arm", "forearm", "hand_len", "head_up", "wrist_y_up", "extent_y", "path_per_s", "hand_s", "two_hand"]
    per = feats[feats.source.isin(["dictionary", "PakSign", "FDMSE", "HFAD", "Hassan"])].groupby(
        ["source", "signer", "group"], dropna=False)[body].median().reset_index()
    per.to_csv(d / "per_signer.csv", index=False)
    S["body_cv_across_signers"] = {}
    for src in ("dictionary", "PakSign", "FDMSE"):
        q = per[per.source == src]
        S["body_cv_across_signers"][src] = {"n_signers": int(len(q)), **{k: round(float(100 * q[k].std() / q[k].mean()), 1)
                                                                          for k in ("upper_arm", "forearm", "hand_len")}}
    grp = per[(per.source == "dictionary") & per.group.isin(["man", "woman", "boy"])]
    S["dictionary_groups"] = {g: {"n_signers": int(len(q)), **{k: round(float(q[k].mean()), 3) for k in body}}
                              for g, q in grp.groupby("group")}
    from scipy.stats import mannwhitneyu
    fd = per[per.source == "FDMSE"].copy()
    fd["group"] = fd["signer"].map(FDMSE_APPARENT)
    S["fdmse_apparent_groups"] = {"note": "same words for all 20 people; apparent gender from one frame (may be wrong)"}
    for k in body:
        m, w_ = fd[fd.group == "man"][k], fd[fd.group == "woman"][k]
        S["fdmse_apparent_groups"][k] = {"men_median": round(float(m.median()), 3), "women_median": round(float(w_.median()), 3),
                                        "men_range": [round(float(m.min()), 3), round(float(m.max()), 3)],
                                        "women_range": [round(float(w_.min()), 3), round(float(w_.max()), 3)],
                                        "p_mannwhitney": round(float(mannwhitneyu(m, w_).pvalue), 4)}
    fd.to_csv(d / "fdmse_per_signer_apparent_group.csv", index=False)
    S["missing_hand_rate"] = feats.groupby("source")["hand_rate"].median().round(3).to_dict()
    S["missing_shoulder_frames"] = shoulder_gaps()
    (d / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "figure.facecolor": SURFACE})

    # fig 1: distances by pair kind, per dataset (dominant-hand path, and handshape)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rows = [("PakSign", "PakSign (5 people)"), ("WLPSL", "WLPSL (8 people)"), ("FDMSE", "FDMSE ISL (20 people)"),
            ("ours: dictionary / HFAD / Hassan", "Our 100 words (3 sources)"), ("dictionary", "Dictionary (2 takes)"),
            ("augmented dictionary", "Our augmentation")]
    for ax, m, title in ((axes[0], "path", "Hand path: how far apart (sw)"), (axes[1], "shape", "Handshape: how far apart")):
        style(ax)
        ys = np.arange(len(rows))[::-1]
        for y, (src, lab) in zip(ys, rows):
            for k in KINDS:
                v = pairs[(pairs.source == src) & (pairs.kind == (k if not (src.startswith("ours") and k == "same person twice") else "x"))][m]
                if len(v) >= 10:
                    q1, q2, q3 = np.percentile(v, [25, 50, 75])
                    off = (KINDS.index(k) - 1.5) * 0.17
                    ax.plot([q1, q3], [y + off] * 2, color=KIND_COLOR[k], lw=2, solid_capstyle="round")
                    ax.plot(q2, y + off, "o", ms=6, color=KIND_COLOR[k], mec=SURFACE, mew=1.5)
        ax.set_yticks(ys, [lab for _, lab in rows] if ax is axes[0] else [""] * len(rows))
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlim(left=0)
    handles = [plt.Line2D([], [], color=KIND_COLOR[k], marker="o", lw=2, label=k) for k in KINDS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Dot = median, bar = middle half of the pairs. Smaller = more alike. Each dataset compared only "
             "with itself.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(d / "fig_distances.png", dpi=150)
    plt.close(fig)

    # fig 2: real people vs our augmentation, one small panel per kind of difference
    panels = [("tempo", "Speed of signing\n(% slower / faster)", True), ("size", "Size of the movement\n(% bigger / smaller)", True),
              ("height", "Hand height\n(shoulder widths)", False), ("side", "Hand left / right\n(shoulder widths)", False),
              ("forearm", "Forearm length\n(% longer / shorter)", True), ("hand_len", "Hand size\n(% bigger / smaller)", True)]
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 3.0))
    for ax, (k, title, rel) in zip(axes, panels):
        style(ax)
        f = pct if rel else float
        for y, (lab, df, col) in enumerate([("our augmentation", aug, SERIES[3]), ("real: two people", real, SERIES[1])]):
            q1, q2, q3 = (f(df[k].quantile(q)) for q in (0.25, 0.5, 0.75))
            ax.plot([q1, q3], [y, y], color=col, lw=2.5, solid_capstyle="round")
            ax.plot(q2, y, "o", ms=7, color=col, mec=SURFACE, mew=1.5)
            ax.text(q3, y + 0.18, f"{q2:.0f}%" if rel else f"{q2:.2f}", fontsize=8, color=INK, ha="right")
        ax.set_ylim(-0.6, 1.6)
        ax.set_yticks([0, 1], ["augmentation", "two people"] if ax is axes[0] else ["", ""])
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_xlim(left=0)
    fig.text(0.01, 0.01, "Typical difference (dot = median, bar = middle half). Real = two different people, same sign, same "
             "dataset (PakSign, WLPSL, FDMSE, our 3 sources). Augmentation = one dictionary take vs its augmented copy.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(d / "fig_coverage.png", dpi=150)
    plt.close(fig)

    # fig 3: body proportions per person (dictionary by group; other datasets in grey)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    gcol = {"woman": SERIES[1], "man": SERIES[0], "boy": SERIES[2]}
    for ax, k, title in zip(axes, ("upper_arm", "forearm", "hand_len"),
                            ("Upper arm", "Forearm", "Hand size")):
        style(ax)
        cats = [("dictionary: women", per[(per.source == "dictionary") & (per.group == "woman")], gcol["woman"]),
                ("dictionary: men", per[(per.source == "dictionary") & (per.group == "man")], gcol["man"]),
                ("dictionary: boys", per[(per.source == "dictionary") & (per.group == "boy")], gcol["boy"]),
                ("PakSign", per[per.source == "PakSign"], MUTED),
                ("FDMSE: women (apparent)", per[(per.source == "FDMSE") & (per.signer.map(FDMSE_APPARENT) == "woman")],
                 gcol["woman"]),
                ("FDMSE: men (apparent)", per[(per.source == "FDMSE") & (per.signer.map(FDMSE_APPARENT) == "man")],
                 gcol["man"]),
                ("HFAD / Hassan", per[per.source.isin(["HFAD", "Hassan"])], MUTED)]
        for y, (lab, q, col) in enumerate(cats[::-1]):
            ax.plot(q[k], np.full(len(q), y) + np.linspace(-0.12, 0.12, max(len(q), 1))[:len(q)], "o", ms=5,
                    color=col, alpha=0.85, mec=SURFACE, mew=0.8)
        ax.set_yticks(range(len(cats)), [c[0] for c in cats[::-1]] if ax is axes[0] else [""] * len(cats))
        ax.set_title(f"{title} (shoulder widths)", fontsize=9, loc="left", color=INK)
        ax.tick_params(axis="x", labelsize=7)
    fig.text(0.01, 0.01, "One dot per person (median over their clips). Dictionary groups: M3 visual review; FDMSE: apparent "
             "gender from one frame (may be wrong).\nPakSign uses another point extractor (shoulders sit wider), so its arms "
             "look shorter. Hand size = wrist to middle knuckle.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(d / "fig_body.png", dpi=150)
    plt.close(fig)

    if a.examples:
        draw_examples(d, plt)
    print(json.dumps(S, indent=1)[:6000])


def shoulder_gaps() -> dict:
    """Share of clips with frames where a shoulder is missing (OpenHands' clip-level centre / scale then averages in
    (0, 0) for those frames, shifting and shrinking the whole skeleton)."""
    import csv
    import glob

    from rumooz_ml import dataset as ds

    def frac(lm):
        return float(np.isnan(lm[:, [11, 12], 0]).any(1).mean())

    lm = ROOT / "data" / "landmarks"
    res = {"PakSign (all clips)": [frac(ds.load_npz(f)["lm"]) for f in glob.glob(str(lm / "paksign/*.npz"))],
           "HFAD": [frac(ds.load_npz(f)["lm"]) for f in glob.glob(str(lm / "hfad/*.npz"))],
           "FDMSE (s0001)": [frac(ds.load_npz(f)["lm"]) for f in sorted(glob.glob(str(lm / "fdmse_front/s0001/*.npz")))[:400]],
           "WLPSL": [frac(ds.load_npz(f)["lm"]) for f in glob.glob(str(lm / "wlpsl/*/*.npz"))]}
    pairs = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", lm)
    ov = ds.read_split_overrides(ROOT / "configs/split_overrides.csv")
    takes = []
    for r in pairs:
        segs, _, dd = ds.dictionary_takes(Path(r["psl_npz"]), override=ov.get(Path(r["psl_npz"]).stem))
        takes += [frac(dd["lm"][s:e + 1]) for s, e in segs]
    res["dictionary takes"] = takes
    hz = [r for r in csv.DictReader(open(ROOT / "configs/hassan_test_pairs.csv", encoding="utf-8")) if r["word_id"].strip()]
    res["Hassan clips"] = [frac(ds.load_npz(lm / "hassan" / Path(r["npz_path"]).name)["lm"][int(r["start_frame"]):int(r["end_frame"]) + 1])
                           for r in hz]
    test = {Path(r["npz_path"]).name for r in csv.DictReader(open(ROOT / "configs/paksign_test.csv", encoding="utf-8"))
            if r["word_id"].strip()}
    res["PakSign test clips"] = [frac(ds.load_npz(lm / "paksign" / n)["lm"]) for n in sorted(test)]
    return {k: {"n": len(v), "any_pct": round(100 * float(np.mean(np.array(v) > 0)), 1),
                "over5pct_frames_pct": round(100 * float(np.mean(np.array(v) > 0.05)), 1),
                "over15pct_frames_pct": round(100 * float(np.mean(np.array(v) > 0.15)), 1)} for k, v in res.items() if v}


def draw_examples(d: Path, plt):
    """One PakSign sign by its 5 people, and one of our words by dictionary / HFAD / Hassan: dominant-hand paths."""
    import csv

    import importlib.util
    spec = importlib.util.spec_from_file_location("sv", ROOT / "scripts/analysis/signer_variation.py")
    sv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sv)
    from rumooz_ml import dataset as ds

    lm = ROOT / "data" / "landmarks"
    man = list(csv.DictReader(open(lm / "paksign/manifest.csv", encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    examples = [("father", "PakSign 'father': 5 people"), ("eat", "PakSign 'eat': 5 people")]
    for ax, (sign, title) in zip(axes[:2], examples):
        rows = [r for r in man if r["english_label"] == sign and r["repetition"] == "1"]
        for c, r in enumerate(sorted(rows, key=lambda r: r["signer"])):
            arr = sv.smooth(sv.canonical(sv.load_npz_clip(lm / "paksign" / f"{r['sample']}.npz", "paksign"))[0])
            draw_one(ax, arr, SERIES[c], r["signer"], plt)
        body(ax, arr)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        if sign == "eat":
            ax.text(0.15, -3.6, "P2: shoulders not found in\n20 of 114 frames, so the\nwhole skeleton slid down\n"
                    "(a point-pipeline error,\nnot P2's signing)", fontsize=7, color=INK)
    pairs = {p["word_id"]: p for p in csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8"))}
    hz = {r["word_id"]: r for r in csv.DictReader(open(ROOT / "configs/hassan_test_pairs.csv", encoding="utf-8"))
          if (r.get("word_id") or "").strip()}
    wid = "1608" if "1608" in hz else sorted(hz)[0]   # brother
    rows_ = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", lm)
    tr, te, _ = ds.build_examples([r for r in rows_ if str(r["word_id"]) == wid], sv.LOADER, log=lambda *a: None,
                                  split_overrides=ds.read_split_overrides(ROOT / "configs/split_overrides.csv"))
    ax = axes[2]
    arrs = [("dictionary take 1", sv.model_frame(tr[0].x)), ("HFAD", sv.model_frame(te[0].x)),
            ("Hassan", sv.load_npz_clip(lm / "hassan" / Path(hz[wid]["npz_path"]).name, "hassan",
                                        int(hz[wid]["start_frame"]), int(hz[wid]["end_frame"])))]
    for c, (lab, arr) in enumerate(arrs):
        arr = sv.smooth(sv.canonical(arr)[0])
        draw_one(ax, arr, SERIES[c], lab, plt)
    body(ax, arr)
    ax.set_title(f"Our word '{pairs[wid]['english_label']}': 3 people", fontsize=10, loc="left", color=INK)
    fig.text(0.01, 0.01, "Path of the dominant wrist (as the model sees it: origin between the shoulders, 1 unit = 1 "
             "shoulder width, up is up). Grey = shoulders and nose of the last person.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(d / "fig_examples.png", dpi=150)
    plt.close(fig)


def draw_one(ax, arr, col, lab, plt):
    w = arr[:, 17]
    ok = ~np.isnan(w).any(-1)
    ax.plot(w[ok, 0], -w[ok, 1], color=col, lw=2, label=lab)
    ax.plot(w[ok, 0][0], -w[ok, 1][0], "o", ms=5, color=col, mec=SURFACE, mew=1)


def body(ax, arr):
    pts = np.nanmedian(arr[:, [3, 4, 0]], axis=0)
    ax.plot(pts[:2, 0], -pts[:2, 1], color=MUTED, lw=3, alpha=0.6)
    ax.plot(pts[2, 0], -pts[2, 1], "o", ms=14, mfc="none", mec=MUTED, alpha=0.6)
    ax.set_aspect("equal")
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.legend(frameon=False, fontsize=7, loc="lower left")


if __name__ == "__main__":
    main()
