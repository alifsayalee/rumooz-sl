"""Condition (d) analysis: asl_stgcn (ST-GCN pretrained on ASL / GISLR) vs stgcn_scratch (same M4 run),
include_stgcn (same architecture, ISL-pretrained, M3) and include_dpc (best M3 condition), on the HFAD test words.

    .venv\\Scripts\\python scripts\\asl_m4_stats.py [--m4-grid results/kaggle_rumooz-m4-grid/results/m4_grid]

Same method as scripts/analysis/m3_stats.py (its helpers are imported, not copied): the unit is the test WORD, a
word's score is its correctness averaged over seeds 0-2; paired contrasts = mean per-word difference with a
percentile bootstrap CI over words (B = 20000), a two-level CI (words and seeds), a two-sided sign-flip
permutation test (200000 flips) and exact McNemar on the seed-majority vote; Holm within each family
(subset x metric: 3 comparators x 2 shot levels = 6 tests). Also: stgcn_scratch M4 vs M3 (same condition, two
runs: a reproducibility check, not part of a family).
Outputs in results/analysis_m4/: accuracy_ci.csv, contrasts.csv, contrasts_d.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("m3_stats", ROOT / "scripts/analysis/m3_stats.py")
S = importlib.util.module_from_spec(spec)
sys.modules["m3_stats"] = S
spec.loader.exec_module(S)

M3_GRID = ROOT / "results/kaggle_rumooz-m3-grid/results/m3_grid"
OUT = ROOT / "results/analysis_m4"
SHOTS, SEEDS, SUBSETS = ["1", "2"], [0, 1, 2], ["all", "full", "clean"]
COMPARATORS = [("stgcn_scratch", "m4"), ("include_stgcn", "m3"), ("include_dpc", "m3")]


def load(m4_grid: Path) -> dict:
    pairs = S.read_csv(ROOT / "configs/test_pairs_100.csv")
    words = [r["word_id"] for r in pairs]
    subs = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    mask = {"all": np.ones(len(words), bool)}
    for s in ("full", "clean"):
        mask[s] = np.array([w in set(subs[s]) for w in words])
    T1, T5 = {}, {}
    runs = {"m4": (m4_grid, ["asl_stgcn", "stgcn_scratch"]),
            "m3": (M3_GRID, ["stgcn_scratch", "include_stgcn", "include_dpc"])}
    for tag, (grid, conds) in runs.items():
        for c in conds:
            for s in SHOTS:
                t1, t5 = [], []
                for sd in SEEDS:
                    rows = {r["word_id"]: r for r in S.read_csv(grid / f"{c}__shots-{s}__seed-{sd}__pred.csv")}
                    top = [rows[w]["top5_pred_word_ids"].split("|") for w in words]
                    t1.append([tp[0] == w for tp, w in zip(top, words)])
                    t5.append([w in tp for tp, w in zip(top, words)])
                key = (f"{c}@{tag}", s)
                T1[key], T5[key] = np.array(t1, float), np.array(t5, float)
    return {"words": words, "mask": mask, "T1": T1, "T5": T5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m4-grid", default=str(ROOT / "results/kaggle_rumooz-m4-grid/results/m4_grid"))
    a = ap.parse_args()
    D = load(Path(a.m4_grid))
    OUT.mkdir(parents=True, exist_ok=True)

    acc = []
    for sub in SUBSETS:
        m = D["mask"][sub]
        idx = S.boot_idx(int(m.sum()))
        for (c, s) in sorted(D["T1"]):
            for k, T in (("top1", D["T1"]), ("top5", D["T5"])):
                M = T[c, s][:, m]
                v = M.mean(0)
                wb = S.word_boot_mean(v, idx)
                acc.append({"subset": sub, "n_words": int(m.sum()), "condition": c, "shots": s, "metric": k,
                            "mean_pct": 100 * v.mean(), "sd_seeds_pct": 100 * M.mean(1).std(ddof=1),
                            "ci_words_lo": 100 * S.ci(wb)[0], "ci_words_hi": 100 * S.ci(wb)[1]})
    con = []
    for sub in SUBSETS:
        for k in ("top1", "top5"):
            fam = [S.contrast(D, sub, k, ("asl_stgcn@m4", s), (f"{c}@{t}", s)) for s in SHOTS for c, t in COMPARATORS]
            for r, p in zip(fam, S.holm([r["p_perm"] for r in fam])):
                r["family"] = "D1 asl_stgcn vs scratch / include_stgcn / include_dpc (6 tests)"
                r["p_holm"] = p
            con += fam
            for s in SHOTS:
                r = S.contrast(D, sub, k, ("stgcn_scratch@m4", s), ("stgcn_scratch@m3", s))
                r["family"] = "check: stgcn_scratch M4 run vs M3 run"
                r["p_holm"] = float("nan")
                con.append(r)
    S.write_csv(OUT / "accuracy_ci.csv", acc)
    S.write_csv(OUT / "contrasts.csv", con)

    L = ["# Condition (d): paired contrasts on the HFAD test words", "",
         "Per-word difference of seed-averaged correctness (A - B), percentile bootstrap CI over words, "
         "two-sided sign-flip permutation p, Holm within each subset x metric family of 6.", "",
         "| subset | metric | A | B | A % | B % | diff (pp) | 95% CI | p perm | p Holm | words A/B better |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in con:
        ph = "" if r["p_holm"] != r["p_holm"] else S.fp(r["p_holm"])
        L.append(f"| {r['subset']} (n={r['n_words']}) | {r['metric']} | {r['A']} | {r['B']} | {r['A_pct']:.1f} | "
                 f"{r['B_pct']:.1f} | {r['diff_pp']:+.1f} | {r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | "
                 f"{S.fp(r['p_perm'])} | {ph} | {r['words_A_better']}/{r['words_B_better']} |")
    (OUT / "contrasts_d.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
