"""M6a (Track A, ASL) analysis: asl_stgcn with the M5 rungs B / C vs asl_stgcn (M3 protocol), include_dpc_C and
include_slgcn_C (M5), on HFAD and on Hassan (second new signer), paired over test words.

    .venv\\Scripts\\python scripts\\asl_m6a_stats.py --m6a-proto <m6a_m3proto dir> --m6a <m6a_grid dir> [<dir> ...]

Method = scripts/analysis/m3_stats.py (helpers imported): unit = test word, a word's score = correctness averaged
over seeds 0-2; paired difference with a percentile bootstrap CI over words (B = 20000), two-level CI, two-sided
sign-flip permutation test, McNemar on the seed majority; Holm within each family (test set x subset x metric:
2 rungs x 3 comparators x 2 shot levels = 12 tests). Plus checks outside the families: asl_stgcn M6a re-run vs
the M4 run (HFAD, should be identical up to GPU nondeterminism), and C vs B.
Hassan predictions: <run>__hassan__pred.csv (scripts/hassan_eval.py score). Outputs in --out (results/analysis_m6a):
accuracy.csv, contrasts.csv, tables.md.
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

M4_GRID = ROOT / "results/kaggle_rumooz-m4-grid/results/m4_grid"
M5_DIRS = [ROOT / "results/kaggle_rumooz-m5-grid/results/m5_grid",
           ROOT / "results/kaggle_wania1_rumooz-m5-grid-1shot/results/m5_grid",
           ROOT / "results/kaggle_wania1_rumooz-m5-grid-slgcn/results/m5_grid"]
SHOTS, SEEDS, SUBSETS = ["1", "2"], [0, 1, 2], ["all", "full", "clean"]
TESTS = {"hfad": ("configs/test_pairs_100.csv", "configs/test_subsets.json", "__pred.csv"),
         "hassan": ("configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json", "__hassan__pred.csv")}


def find_run(dirs: list[Path], cond: str, shots: str, suffix: str) -> Path | None:
    for d in dirs:
        if (Path(d) / f"{cond}__shots-{shots}__seed-0{suffix}").exists():
            return Path(d)
    return None


def load(test: str, runs: dict[str, tuple[list[Path], str]]) -> dict:
    """runs: label -> (folders to search, condition name in those folders)."""
    pairs_csv, subs_json, suffix = TESTS[test]
    words = [r["word_id"] for r in S.read_csv(ROOT / pairs_csv)]
    subs = json.loads((ROOT / subs_json).read_text(encoding="utf-8"))
    mask = {"all": np.ones(len(words), bool)}
    for s in ("full", "clean"):
        mask[s] = np.array([w in set(subs[s]) for w in words])
    T1, T5, missing = {}, {}, []
    for label, (dirs, cond) in runs.items():
        for s in SHOTS:
            d = find_run(dirs, cond, s, suffix)
            if d is None:
                missing.append(f"{label} {s}-shot")
                continue
            t1, t5 = [], []
            for sd in SEEDS:
                rows = {r["word_id"]: r for r in S.read_csv(d / f"{cond}__shots-{s}__seed-{sd}{suffix}")}
                top = [rows[w]["top5_pred_word_ids"].split("|") for w in words]
                t1.append([tp[0] == w for tp, w in zip(top, words)])
                t5.append([w in tp for tp, w in zip(top, words)])
            T1[label, s], T5[label, s] = np.array(t1, float), np.array(t5, float)
    return {"words": words, "mask": mask, "T1": T1, "T5": T5, "missing": missing}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m6a-proto", required=True, help="m6a_m3proto grid folder (asl_stgcn, stgcn_scratch, M3 protocol)")
    ap.add_argument("--m6a", nargs="+", required=True, help="m6a_grid folders (asl_stgcn_B / asl_stgcn_C)")
    ap.add_argument("--out", default=str(ROOT / "results/analysis_m6a"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proto, m6a = [Path(a.m6a_proto)], [Path(p) for p in a.m6a]
    runs = {"asl_stgcn (M3 protocol)": (proto, "asl_stgcn"), "stgcn_scratch (M3 protocol)": (proto, "stgcn_scratch"),
            "asl_stgcn_B": (m6a, "asl_stgcn_B"), "asl_stgcn_C": (m6a, "asl_stgcn_C"),
            "include_dpc_C (M5)": (M5_DIRS, "include_dpc_C"), "include_slgcn_C (M5)": (M5_DIRS, "include_slgcn_C"),
            "include_dpc_B (M5)": (M5_DIRS, "include_dpc_B"), "include_slgcn_B (M5)": (M5_DIRS, "include_slgcn_B")}
    comparators = ["asl_stgcn (M3 protocol)", "include_dpc_C (M5)", "include_slgcn_C (M5)"]
    acc, con, L = [], [], ["# M6a: ASL-pretrained ST-GCN with the M5 rungs (paired over test words)", ""]
    for test in TESTS:
        D = load(test, runs)
        if D["missing"]:
            print(f"[{test}] missing runs: {D['missing']}")
        if test == "hfad":  # reproduction check of the M4 run (outside the families)
            D4 = load(test, {"asl_stgcn (M4 run)": ([M4_GRID], "asl_stgcn")})
            D["T1"].update(D4["T1"])
            D["T5"].update(D4["T5"])
        for sub in SUBSETS:
            m = D["mask"][sub]
            idx = S.boot_idx(int(m.sum()))
            for (c, s) in sorted(D["T1"]):
                for k, T in (("top1", D["T1"]), ("top5", D["T5"])):
                    M = T[c, s][:, m]
                    wb = S.word_boot_mean(M.mean(0), idx)
                    acc.append({"test": test, "subset": sub, "n_words": int(m.sum()), "condition": c, "shots": s,
                                "metric": k, "mean_pct": 100 * M.mean(), "sd_seeds_pct": 100 * M.mean(1).std(ddof=1),
                                "ci_words_lo": 100 * S.ci(wb)[0], "ci_words_hi": 100 * S.ci(wb)[1]})
            for k in ("top1", "top5"):
                fam = [S.contrast(D, sub, k, (r, s), (c, s)) for s in SHOTS for r in ("asl_stgcn_B", "asl_stgcn_C")
                       for c in comparators if (r, s) in D["T1"] and (c, s) in D["T1"]]
                for r, p in zip(fam, S.holm([r["p_perm"] for r in fam])):
                    r.update(test=test, family=f"F {test}: rungs B/C vs {', '.join(comparators)} ({len(fam)} tests)", p_holm=p)
                con += fam
                extra = [(("asl_stgcn_C", s), ("asl_stgcn_B", s)) for s in SHOTS]
                extra += [(("asl_stgcn (M3 protocol)", s), ("include_dpc_C (M5)", s)) for s in SHOTS]
                extra += [(("asl_stgcn (M3 protocol)", s), ("include_slgcn_C (M5)", s)) for s in SHOTS]
                if test == "hfad":
                    extra += [(("asl_stgcn (M3 protocol)", s), ("asl_stgcn (M4 run)", s)) for s in SHOTS]
                for x, y in extra:
                    if x in D["T1"] and y in D["T1"]:
                        r = S.contrast(D, sub, k, x, y)
                        r.update(test=test, family="extra (no Holm)", p_holm=float("nan"))
                        con.append(r)
    S.write_csv(out / "accuracy.csv", acc)
    S.write_csv(out / "contrasts.csv", con)
    for test in TESTS:
        L += [f"## {test.upper()}: accuracy (mean over seeds 0-2, %; 95% CI over words)", "",
              "| condition | shots | " + " | ".join(f"{k} {s}" for s in SUBSETS for k in ("top1", "top5")) + " |",
              "|---|---|" + "---|" * 6]
        rows = {(r["condition"], r["shots"], r["subset"], r["metric"]): r for r in acc if r["test"] == test}
        for c, s in sorted({(r["condition"], r["shots"]) for r in acc if r["test"] == test}):
            cells = []
            for sub in SUBSETS:
                for k in ("top1", "top5"):
                    r = rows[c, s, sub, k]
                    cells.append(f"{r['mean_pct']:.1f} ± {r['sd_seeds_pct']:.1f} (n={r['n_words']})")
            L.append(f"| {c} | {s} | " + " | ".join(cells) + " |")
        L += ["", f"## {test.upper()}: paired contrasts (A - B)", "",
              "| family | subset | metric | A | B | A % | B % | diff (pp) | 95% CI | p perm | p Holm | words A/B better |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in con:
            if r["test"] != test:
                continue
            ph = "" if r["p_holm"] != r["p_holm"] else S.fp(r["p_holm"])
            L.append(f"| {'Holm' if ph else 'extra'} | {r['subset']} (n={r['n_words']}) | {r['metric']} | {r['A']} | {r['B']} | "
                     f"{r['A_pct']:.1f} | {r['B_pct']:.1f} | {r['diff_pp']:+.1f} | {r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | "
                     f"{S.fp(r['p_perm'])} | {ph} | {r['words_A_better']}/{r['words_B_better']} |")
        L.append("")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
