"""J vs J-noaug vs asl_stgcn_C: one Holm family per test set x subset x metric over the 6 pairwise contrasts
(J - J-noaug, J-noaug - asl_stgcn_C, J - asl_stgcn_C, at 1 and 2 shots), using the permutation p-values that
scripts/m6_stats.py already wrote (no new resampling).

    .venv\\Scripts\\python scripts\\asl_m6j_compare.py [--contrasts results/analysis_m6_joint/contrasts.csv]
Outputs next to the input: j_noaug_contrasts.csv, j_noaug_table.md (accuracies from accuracy.csv).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("m3_stats", ROOT / "scripts/analysis/m3_stats.py")
S = importlib.util.module_from_spec(spec)
sys.modules["m3_stats"] = S
spec.loader.exec_module(S)

J, JN, ASLC = "J joint_stgcn_C", "J-noaug joint_noaug_stgcn_C", "asl_stgcn_C (M6a)"
PAIRS = [(J, JN), (JN, ASLC), (J, ASLC)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contrasts", default=str(ROOT / "results/analysis_m6_joint/contrasts.csv"))
    a = ap.parse_args()
    src = Path(a.contrasts)
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    acc = list(csv.DictReader(open(src.with_name("accuracy.csv"), encoding="utf-8")))
    pick = {}
    for r in rows:
        for x, y in PAIRS:
            for s in ("1", "2"):
                if r["A"] == f"{x} {s}-shot" and r["B"] == f"{y} {s}-shot":
                    pick[(r["test"], r["subset"], r["metric"], x, y, s)] = r
    out = []
    for test in ("hfad", "hassan"):
        for sub in ("all", "full", "clean"):
            for k in ("top1", "top5"):
                fam = [pick[(test, sub, k, x, y, s)] for x, y in PAIRS for s in ("1", "2") if (test, sub, k, x, y, s) in pick]
                adj = S.holm([float(r["p_perm"]) for r in fam])
                for r, p in zip(fam, adj):
                    out.append({"test": test, "subset": sub, "n_words": r["n_words"], "metric": k, "A": r["A"], "B": r["B"],
                                "A_pct": float(r["A_pct"]), "B_pct": float(r["B_pct"]), "diff_pp": float(r["diff_pp"]),
                                "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]), "p_perm": float(r["p_perm"]),
                                "p_holm_family6": p, "words_A_better": r["words_A_better"], "words_B_better": r["words_B_better"]})
    S.write_csv(src.with_name("j_noaug_contrasts.csv"), out)
    A = {(r["test"], r["subset"], r["metric"], r["condition"], r["shots"]): float(r["mean_pct"]) for r in acc}
    L = ["# J vs J-noaug vs asl_stgcn_C (mean over seeds 0-2, %; Holm over the 6 pairwise contrasts per test x subset x metric)", "",
         "| test | subset | metric | shots | J | J-noaug | asl_stgcn_C | J - J-noaug (Holm p) | J-noaug - aslC (Holm p) | J - aslC (Holm p) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    P = {(r["test"], r["subset"], r["metric"], r["A"], r["B"]): r for r in out}
    for test in ("hfad", "hassan"):
        for sub in ("all", "clean", "full"):
            for k in ("top1", "top5"):
                for s in ("1", "2"):
                    cells = [f"{A.get((test, sub, k, c, s), float('nan')):.1f}" for c in (J, JN, ASLC)]
                    diffs = []
                    for x, y in PAIRS:
                        r = P.get((test, sub, k, f"{x} {s}-shot", f"{y} {s}-shot"))
                        diffs.append(f"{r['diff_pp']:+.1f} ({S.fp(r['p_holm_family6'])})" if r else "n/a")
                    L.append(f"| {test} | {sub} | {k} | {s} | " + " | ".join(cells + diffs) + " |")
    src.with_name("j_noaug_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
