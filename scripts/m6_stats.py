"""M6 analysis: fair ISL-vs-ASL pretraining controls and joint ASL+ISL pretraining (J), on HFAD and Hassan, paired
over test words.

    .venv\\Scripts\\python scripts\\m6_stats.py --ctrl <m6_ctrl_grid dir> --proto <m6a_m3proto dir>
          [--joint <m6j_grid dir> ...] [--m6a <m6a_grid dir> ...] [--out results/analysis_m6]

Method = scripts/analysis/m3_stats.py (helpers imported, as in asl_m4_stats.py / asl_m6a_stats.py): unit = test
word, a word's score = correctness averaged over seeds 0-2; paired difference with a percentile bootstrap CI over
words (B = 20000), two-sided sign-flip permutation test, McNemar on the seed majority; Holm within each family
(test set x subset x metric).
  Family "controls" (M3 protocol, 2 shot levels x 3 contrasts = 6 tests):
    C-ISL (isl_stgcn) - include_stgcn      = our pipeline + recipe vs OpenHands' (same data, same architecture)
    C-ASL-small - C-ISL                    = language (ASL vs ISL) at equal size and pipeline
    asl_stgcn - C-ASL-small                = data size (94k vs 3.5k clips, 18 vs 7 signers) at equal language
  Family "joint" (M5 rung C fine-tuning, 2 shot levels x 3 comparators = 6 tests): joint_stgcn_C vs asl_stgcn_C,
    include_dpc_C, include_slgcn_C. Extra contrasts (no Holm): each control vs stgcn_scratch, include_stgcn M6 re-run
    vs M3 (reproduction), J vs J without pretraining regularisation, J vs asl_stgcn (M3 protocol).
Hassan predictions: <run>__hassan__pred.csv (scripts/hassan_eval.py score). Outputs: accuracy.csv, contrasts.csv,
tables.md in --out.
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
M4_GRID = ROOT / "results/kaggle_rumooz-m4-grid/results/m4_grid"
M5_DIRS = [ROOT / "results/kaggle_rumooz-m5-grid/results/m5_grid",
           ROOT / "results/kaggle_wania1_rumooz-m5-grid-1shot/results/m5_grid",
           ROOT / "results/kaggle_wania1_rumooz-m5-grid-slgcn/results/m5_grid"]
SHOTS, SEEDS, SUBSETS = ["1", "2"], [0, 1, 2], ["all", "full", "clean"]
TESTS = {"hfad": ("configs/test_pairs_100.csv", "configs/test_subsets.json", "__pred.csv"),
         "hassan": ("configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json", "__hassan__pred.csv")}
CISL, CSMALL, INC, ASL, SCR = ("C-ISL isl_stgcn", "C-ASL-small asl_small_stgcn", "include_stgcn (OpenHands, M6 re-run)",
                               "asl_stgcn (full GISLR)", "stgcn_scratch")
J, JN, ASLC, DPCC, SLC = ("J joint_stgcn_C", "J-noaug joint_noaug_stgcn_C", "asl_stgcn_C (M6a)", "include_dpc_C (M5)",
                          "include_slgcn_C (M5)")
CONTROL_FAMILY = [(CISL, INC, "pipeline + recipe"), (CSMALL, CISL, "language at equal size"),
                  (ASL, CSMALL, "data size")]


def find_run(dirs: list[Path], cond: str, shots: str, suffix: str) -> Path | None:
    for d in dirs:
        if all((Path(d) / f"{cond}__shots-{shots}__seed-{sd}{suffix}").exists() for sd in SEEDS):
            return Path(d)
    return None


def load(test: str, runs: dict[str, tuple[list[Path], str]]) -> dict:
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
    ap.add_argument("--ctrl", nargs="+", required=True, help="m6_ctrl_grid folder(s)")
    ap.add_argument("--proto", nargs="+", required=True, help="m6a_m3proto folder(s) (asl_stgcn, stgcn_scratch)")
    ap.add_argument("--joint", nargs="*", default=[], help="m6j_grid folder(s) (joint_stgcn_C, joint_noaug_stgcn_C)")
    ap.add_argument("--m6a", nargs="*", default=[], help="m6a_grid folder(s) (asl_stgcn_C)")
    ap.add_argument("--out", default=str(ROOT / "results/analysis_m6"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctrl, proto, joint, m6a = ([Path(p) for p in x] for x in (a.ctrl, a.proto, a.joint, a.m6a))
    runs = {CISL: (ctrl, "isl_stgcn"), CSMALL: (ctrl, "asl_small_stgcn"), INC: (ctrl, "include_stgcn"),
            ASL: (proto, "asl_stgcn"), SCR: (proto, "stgcn_scratch"),
            J: (joint, "joint_stgcn_C"), JN: (joint, "joint_noaug_stgcn_C"), ASLC: (m6a, "asl_stgcn_C"),
            DPCC: (M5_DIRS, "include_dpc_C"), SLC: (M5_DIRS, "include_slgcn_C")}
    acc, con = [], []
    for test in TESTS:
        D = load(test, runs)
        if test == "hfad":   # references: the original M3 / M4 runs (no weights saved; HFAD only)
            R = load(test, {"include_stgcn (M3 run)": ([M3_GRID], "include_stgcn"),
                            "asl_stgcn (M4 run)": ([M4_GRID], "asl_stgcn")})
            D["T1"].update(R["T1"])
            D["T5"].update(R["T5"])
        if D["missing"]:
            print(f"[{test}] not (yet) available: {D['missing']}")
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
                for fam_name, pairs in (("controls", [(x, y) for x, y, _ in CONTROL_FAMILY]),
                                        ("joint", [(J, c) for c in (ASLC, DPCC, SLC)])):
                    fam = [S.contrast(D, sub, k, (x, s), (y, s)) for s in SHOTS for x, y in pairs
                           if (x, s) in D["T1"] and (y, s) in D["T1"]]
                    for r, p in zip(fam, S.holm([r["p_perm"] for r in fam])):
                        r.update(test=test, family=f"{fam_name} ({len(fam)} tests)", p_holm=p)
                    con += fam
                extra = [(c, SCR) for c in (CISL, CSMALL, INC)] + [(J, JN), (J, ASL), (JN, ASLC)]
                if test == "hfad":
                    extra += [(INC, "include_stgcn (M3 run)"), (ASL, "asl_stgcn (M4 run)")]
                for x, y in extra:
                    for s in SHOTS:
                        if (x, s) in D["T1"] and (y, s) in D["T1"]:
                            r = S.contrast(D, sub, k, (x, s), (y, s))
                            r.update(test=test, family="extra (no Holm)", p_holm=float("nan"))
                            con.append(r)
    S.write_csv(out / "accuracy.csv", acc)
    S.write_csv(out / "contrasts.csv", con)
    L = ["# M6: pretraining controls and joint ASL+ISL pretraining (paired over test words)", "",
         "Generated by scripts/m6_stats.py. Mean over seeds 0-2 ± sd over seeds, %. Holm within each family "
         "(test x subset x metric).", ""]
    for test in TESTS:
        L += [f"## {test.upper()}: accuracy", "",
              "| condition | shots | " + " | ".join(f"{k} {s}" for s in SUBSETS for k in ("top1", "top5")) + " |",
              "|---|---|" + "---|" * 6]
        rows = {(r["condition"], r["shots"], r["subset"], r["metric"]): r for r in acc if r["test"] == test}
        for c, s in sorted({(r["condition"], r["shots"]) for r in acc if r["test"] == test}):
            cells = [f"{rows[c, s, sub, k]['mean_pct']:.1f} ± {rows[c, s, sub, k]['sd_seeds_pct']:.1f}"
                     for sub in SUBSETS for k in ("top1", "top5")]
            L.append(f"| {c} | {s} | " + " | ".join(cells) + " |")
        n = {sub: next((r["n_words"] for r in acc if r["test"] == test and r["subset"] == sub), 0) for sub in SUBSETS}
        L += ["", f"Words: all {n['all']}, full {n['full']}, clean {n['clean']}.", "",
              f"## {test.upper()}: paired contrasts (A - B)", "",
              "| family | subset | metric | A | B | A % | B % | diff (pp) | 95% CI | p perm | p Holm | words A/B better |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in con:
            if r["test"] != test:
                continue
            ph = "" if r["p_holm"] != r["p_holm"] else S.fp(r["p_holm"])
            L.append(f"| {r['family']} | {r['subset']} | {r['metric']} | {r['A']} | {r['B']} | "
                     f"{r['A_pct']:.1f} | {r['B_pct']:.1f} | {r['diff_pp']:+.1f} | {r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | "
                     f"{S.fp(r['p_perm'])} | {ph} | {r['words_A_better']}/{r['words_B_better']} |")
        L.append("")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
