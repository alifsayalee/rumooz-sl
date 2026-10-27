"""M7 analysis: (1) role flip (a second PSL signer in training) and (2) borrowing INCLUDE clips of 45 shared words, on
asl_stgcn_C (2-shot, seeds 0-2), paired over test words.

    .venv\\Scripts\\python scripts\\m7_stats.py --grid results/kaggle_rumooz-m7/results/m7_grid \\
        [--m6a results/kaggle_rumooz-m6a-asl-c/results/m6a_grid] [--out results/analysis_m7]

Method = scripts/analysis/m3_stats.py (helpers imported, as scripts/asl_m6a_stats.py): unit = test word, a word's
score = correctness averaged over seeds 0-2; paired difference with a percentile bootstrap CI over words (B = 20000)
and a two-level (words x seeds) CI; two-sided sign-flip permutation test; Holm within each family
(experiment x test signer x metric). Scores on a signer a run was TRAINED on are never used (m7_add_hfad on HFAD,
m7_add_hassan on Hassan).

Families (Holm inside each, per metric top-1 / top-5):
  E1 Hassan : m7_add_hfad (1b) - m7_ctrl (1a) on Hassan all / full / clean                      (3 tests)
  E1 HFAD   : m7_add_hassan (1c) - m7_ctrl on HFAD hassan41 (primary) / all / clean            (3 tests; full = extra)
  E2 <test> : m7_inc_all (2b) and m7_inc_run1 (2c) - m7_ctrl on all / full / clean             (6 tests per test signer)
  E2 DiD <test>: [mean change on the 45 borrowed words] - [mean change on the other words], 2b and 2c (2 tests per
              test signer); permutation of the borrowed / not-borrowed labels over words, stratified bootstrap CI
Outside the families: m7_ctrl vs the M6a asl_stgcn_C runs (reproduction), borrowed-only / other-only contrasts.

Outputs (--out): accuracy.csv, contrasts.csv, did.csv, per_word_borrowed.csv (45 words: change in top-1, top-5 and
mean true-class probability on HFAD and Hassan; flag = got worse), per_word_role_flip.csv, tables.md,
exploratory.csv (POST-HOC, not pre-registered, added after seeing the INCLUDE results: share of top-1 predictions that
fall in the 45 borrowed classes, and accuracy on borrowed-word clips when only the 45 borrowed classes may be
predicted = discrimination among borrowed words with the shift in class priors removed).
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

SEEDS = [0, 1, 2]
SHOTS = "2"
TESTS = {"hfad": ("configs/test_pairs_100.csv", "configs/test_subsets.json", ""),
         "hassan": ("configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json", "__hassan")}
CONDS = {"m7_ctrl": "ctrl (1a = 2a)", "m7_add_hfad": "1b +HFAD", "m7_add_hassan": "1c +Hassan",
         "m7_inc_all": "2b +INCLUDE all", "m7_inc_run1": "2c +INCLUDE 1/run"}
TRAINED_ON = {("m7_add_hfad", "hfad"), ("m7_add_hassan", "hassan")}
WORDS_CSV = ROOT / "configs/experiments/m7_include_words.csv"


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def load(test: str, dirs: dict[str, tuple[Path, str]]) -> dict:
    """dirs: label -> (folder, condition name). Returns words, masks, T1 / T5 / P (seeds x words) per label."""
    pairs_csv, subs_json, suffix = TESTS[test]
    rows = S.read_csv(ROOT / pairs_csv)
    words = [r["word_id"] for r in rows]
    assert len(set(words)) == len(words), f"{test}: one clip per word expected"
    subs = json.loads((ROOT / subs_json).read_text(encoding="utf-8"))
    borrowed = {r["word_id"] for r in S.read_csv(WORDS_CSV)}
    mask = {"all": np.ones(len(words), bool)}
    for s in ("full", "clean"):
        mask[s] = np.array([w in set(subs[s]) for w in words])
    if test == "hfad":
        hassan_words = {r["word_id"] for r in S.read_csv(ROOT / TESTS["hassan"][0])}
        mask["hassan41"] = np.array([w in hassan_words for w in words])
    mask["borrowed"] = np.array([w in borrowed for w in words])
    mask["other"] = ~mask["borrowed"]
    T1, T5, P, missing = {}, {}, {}, []
    for label, (d, cond) in dirs.items():
        t1, t5, pp = [], [], []
        for sd in SEEDS:
            stem = d / f"{cond}__shots-{SHOTS}__seed-{sd}"
            pred = Path(f"{stem}{suffix}__pred.csv")
            if not pred.exists():
                missing.append(str(pred))
                break
            prow = S.read_csv(pred)
            by = {r["word_id"]: r for r in prow}
            top = [by[w]["top5_pred_word_ids"].split("|") for w in words]
            t1.append([tp[0] == w for tp, w in zip(top, words)])
            t5.append([w in tp for tp, w in zip(top, words)])
            logit_f = Path(f"{stem}{suffix}__logits.npy")
            meta = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8")) if Path(f"{stem}.json").exists() else {}
            if logit_f.exists() and meta.get("class_order"):
                pr = softmax(np.load(logit_f).astype(np.float64))
                ci = {c: i for i, c in enumerate(meta["class_order"])}
                row = {r["word_id"]: k for k, r in enumerate(prow)}
                pp.append([pr[row[w], ci[w]] for w in words])
        else:
            T1[label], T5[label] = np.array(t1, float), np.array(t5, float)
            if len(pp) == len(SEEDS):
                P[label] = np.array(pp, float)
    return {"test": test, "words": words, "mask": mask, "T1": T1, "T5": T5, "P": P, "missing": missing,
            "labels": {r["word_id"]: r["english_label"] for r in rows}}


def contrast(D: dict, sub: str, k: str, a: str, b: str) -> dict:
    # m3_stats.contrast keys runs by (condition, shots)
    E = {"T1": {(a, SHOTS): D["T1"][a], (b, SHOTS): D["T1"][b]},
         "T5": {(a, SHOTS): D["T5"][a], (b, SHOTS): D["T5"][b]}, "mask": D["mask"]}
    r = S.contrast(E, sub, k, (a, SHOTS), (b, SHOTS))
    r.update(test=D["test"], A=CONDS.get(a, a), B=CONDS.get(b, b))
    return r


def did(D: dict, k: str, a: str, b: str, within: str = "all") -> dict:
    """Difference-in-differences over words: mean change (a - b) on borrowed words minus on the other words."""
    T = D["T1"] if k == "top1" else D["T5"]
    m = D["mask"][within]
    d = (T[a].mean(0) - T[b].mean(0))[m]
    g = D["mask"]["borrowed"][m]
    obs = d[g].mean() - d[~g].mean()
    ig, io = np.where(g)[0], np.where(~g)[0]
    bi = S.RNG.integers(0, len(ig), size=(S.B_BOOT, len(ig)))
    bo = S.RNG.integers(0, len(io), size=(S.B_BOOT, len(io)))
    boot = d[ig][bi].mean(1) - d[io][bo].mean(1)
    lo, hi = S.ci(boot)
    return {"test": D["test"], "within": within, "metric": k, "A": CONDS[a], "B": CONDS[b],
            "n_borrowed": int(g.sum()), "n_other": int((~g).sum()),
            "change_borrowed_pp": 100 * d[g].mean(), "change_other_pp": 100 * d[~g].mean(),
            "did_pp": 100 * obs, "ci_lo": 100 * lo, "ci_hi": 100 * hi, "p_perm": S.perm_group_diff(d, g)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, help="m7_grid output folder")
    ap.add_argument("--m6a", default=str(ROOT / "results/kaggle_rumooz-m6a-asl-c/results/m6a_grid"),
                    help="M6a rung C folder (asl_stgcn_C), for the reproduction check")
    ap.add_argument("--out", default=str(ROOT / "results/analysis_m7"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = Path(a.grid)
    dirs = {c: (g, c) for c in CONDS}
    if Path(a.m6a).exists():
        dirs["m6a asl_stgcn_C"] = (Path(a.m6a), "asl_stgcn_C")
    acc, con, dd = [], [], []
    data = {}
    for test in TESTS:
        D = load(test, dirs)
        if D["missing"]:
            print(f"[{test}] missing: {D['missing'][:4]}")
        for c in list(D["T1"]):
            if (c, test) in TRAINED_ON:  # trained on this signer: never scored
                for key in ("T1", "T5", "P"):
                    D[key].pop(c, None)
        data[test] = D
        subs = ["all", "full", "clean"] + (["hassan41"] if test == "hfad" else []) + ["borrowed", "other"]
        for sub in subs:
            m = D["mask"][sub]
            idx = S.boot_idx(int(m.sum()))
            for c in D["T1"]:
                for k, T in (("top1", D["T1"]), ("top5", D["T5"])):
                    M = T[c][:, m]
                    wb = S.word_boot_mean(M.mean(0), idx)
                    acc.append({"test": test, "subset": sub, "n_words": int(m.sum()), "condition": CONDS.get(c, c),
                                "metric": k, "mean_pct": 100 * M.mean(), "sd_seeds_pct": 100 * M.mean(1).std(ddof=1),
                                "ci_words_lo": 100 * S.ci(wb)[0], "ci_words_hi": 100 * S.ci(wb)[1],
                                "seeds_pct": " / ".join(f"{100 * v:.1f}" for v in M.mean(1))})

        def fam(name, items):
            rows = [contrast(D, sub, k_, x, y) for sub, k_, x, y in items]
            for r, p in zip(rows, S.holm([r["p_perm"] for r in rows])):
                r.update(family=f"{name} ({len(rows)} tests)", p_holm=p)
            return rows

        for k in ("top1", "top5"):
            if test == "hassan" and "m7_add_hfad" in D["T1"]:
                con += fam(f"E1 Hassan {k}", [(s, k, "m7_add_hfad", "m7_ctrl") for s in ("all", "full", "clean")])
            if test == "hfad" and "m7_add_hassan" in D["T1"]:
                con += fam(f"E1 HFAD {k}", [(s, k, "m7_add_hassan", "m7_ctrl") for s in ("hassan41", "all", "clean")])
                r = contrast(D, "full", k, "m7_add_hassan", "m7_ctrl")
                r.update(family="extra (no Holm)", p_holm=float("nan"))
                con.append(r)
            e2 = [(s, k, x, "m7_ctrl") for x in ("m7_inc_all", "m7_inc_run1") if x in D["T1"]
                  for s in ("all", "full", "clean")]
            if e2:
                con += fam(f"E2 {test} {k}", e2)
            rows = [did(D, k, x, "m7_ctrl") for x in ("m7_inc_all", "m7_inc_run1") if x in D["T1"]]
            for r, p in zip(rows, S.holm([r["p_perm"] for r in rows])):
                r.update(family=f"E2 DiD {test} {k} ({len(rows)} tests)", p_holm=p)
            dd += rows
            for x in ("m7_inc_all", "m7_inc_run1"):  # extra: within clean words, and borrowed-only / other-only
                if x not in D["T1"]:
                    continue
                r = did(D, k, x, "m7_ctrl", within="clean")
                r.update(family="extra (no Holm)", p_holm=float("nan"))
                dd.append(r)
                for s in ("borrowed", "other"):
                    r = contrast(D, s, k, x, "m7_ctrl")
                    r.update(family="extra (no Holm)", p_holm=float("nan"))
                    con.append(r)
            if "m6a asl_stgcn_C" in D["T1"]:
                for s in ("all", "clean"):
                    r = contrast(D, s, k, "m7_ctrl", "m6a asl_stgcn_C")
                    r.update(family="reproduction (no Holm)", p_holm=float("nan"))
                    con.append(r)
    S.write_csv(out / "accuracy.csv", acc)
    S.write_csv(out / "contrasts.csv", con)
    S.write_csv(out / "did.csv", dd)

    # per-word: the 45 borrowed words (2b and 2c vs control) on HFAD and Hassan
    pw = []
    words = S.read_csv(WORDS_CSV)
    for r in words:
        w = r["word_id"]
        row = {"word_id": w, "label": r["psl_label"], "include_folder": r["include_folder"]}
        worse, pdown = [], []
        for test, D in data.items():
            if w not in D["words"]:
                continue
            j = D["words"].index(w)
            row[f"{test}_subset"] = "clean" if D["mask"]["clean"][j] else ("full" if D["mask"]["full"][j] else "not full")
            for x, tag in (("m7_inc_all", "2b"), ("m7_inc_run1", "2c")):
                if x not in D["T1"]:
                    continue
                c1, x1 = D["T1"]["m7_ctrl"][:, j].mean(), D["T1"][x][:, j].mean()
                c5, x5 = D["T5"]["m7_ctrl"][:, j].mean(), D["T5"][x][:, j].mean()
                row[f"{test}_ctrl_top1"], row[f"{test}_{tag}_top1"] = round(c1, 3), round(x1, 3)
                row[f"{test}_{tag}_d_top1"], row[f"{test}_{tag}_d_top5"] = round(x1 - c1, 3), round(x5 - c5, 3)
                row[f"{test}_ctrl_top5"] = round(c5, 3)
                if "m7_ctrl" in D["P"] and x in D["P"]:
                    row[f"{test}_ctrl_p_true"] = round(D["P"]["m7_ctrl"][:, j].mean(), 4)
                    row[f"{test}_{tag}_d_p_true"] = round(D["P"][x][:, j].mean() - D["P"]["m7_ctrl"][:, j].mean(), 4)
                if tag == "2b" and x1 - c1 < 0:
                    worse.append(test)
                if tag == "2b" and f"{test}_2b_d_p_true" in row:
                    pdown.append(row[f"{test}_2b_d_p_true"] < 0)
        # flag (fixed before looking): 2b top-1 (seed mean) below the control on at least one test signer;
        # weaker hint: true-class probability lower on every test signer that has the word
        row["flag_2b_worse"] = "top-1 down: " + ", ".join(worse) if worse else ""
        row["p_true_down_everywhere"] = bool(pdown) and all(pdown)
        pw.append(row)
    S.write_csv(out / "per_word_borrowed.csv", pw)

    # per-word role flip
    rf = []
    for test, (x, tag) in (("hassan", ("m7_add_hfad", "1b")), ("hfad", ("m7_add_hassan", "1c"))):
        D = data[test]
        if x not in D["T1"]:
            continue
        for j, w in enumerate(D["words"]):
            if test == "hfad" and not D["mask"]["hassan41"][j]:
                continue
            rf.append({"test": test, "arm": tag, "word_id": w, "label": D["labels"][w],
                       "subset": "clean" if D["mask"]["clean"][j] else ("full" if D["mask"]["full"][j] else "not full"),
                       "ctrl_top1": round(D["T1"]["m7_ctrl"][:, j].mean(), 3), "arm_top1": round(D["T1"][x][:, j].mean(), 3),
                       "ctrl_top5": round(D["T5"]["m7_ctrl"][:, j].mean(), 3), "arm_top5": round(D["T5"][x][:, j].mean(), 3),
                       **({"d_p_true": round(D["P"][x][:, j].mean() - D["P"]["m7_ctrl"][:, j].mean(), 4)}
                          if x in D["P"] and "m7_ctrl" in D["P"] else {})})
    S.write_csv(out / "per_word_role_flip.csv", rf)

    # ---- tables.md ----
    L = ["# M7: role flip and INCLUDE shared signs on asl_stgcn_C (2-shot, seeds 0-2, paired over test words)", ""]
    for test in TESTS:
        subs = ["all", "full", "clean"] + (["hassan41"] if test == "hfad" else []) + ["borrowed", "other"]
        L += [f"## {test.upper()}: accuracy, mean over seeds (± sd over seeds), 95% CI over words", "",
              "| condition | " + " | ".join(f"{k} {s} (n={int(data[test]['mask'][s].sum())})" for s in subs
                                         for k in ("top1", "top5")) + " |",
              "|---|" + "---|" * (2 * len(subs))]
        rows = {(r["condition"], r["subset"], r["metric"]): r for r in acc if r["test"] == test}
        for c in dict.fromkeys(r["condition"] for r in acc if r["test"] == test):
            cells = []
            for s in subs:
                for k in ("top1", "top5"):
                    r = rows[c, s, k]
                    cells.append(f"{r['mean_pct']:.1f} ± {r['sd_seeds_pct']:.1f} [{r['ci_words_lo']:.0f}, {r['ci_words_hi']:.0f}]")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L += ["", f"## {test.upper()}: paired contrasts (A - B, percentage points)", "",
              "| family | subset | metric | A | B | A % | B % | diff | 95% CI words | 95% CI words x seeds | p perm | p Holm | words A/B better |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in con:
            if r["test"] != test:
                continue
            ph = "" if r["p_holm"] != r["p_holm"] else S.fp(r["p_holm"])
            L.append(f"| {r['family']} | {r['subset']} (n={r['n_words']}) | {r['metric']} | {r['A']} | {r['B']} | "
                     f"{r['A_pct']:.1f} | {r['B_pct']:.1f} | {r['diff_pp']:+.1f} | {r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | "
                     f"{r['ci2_lo']:+.1f} to {r['ci2_hi']:+.1f} | {S.fp(r['p_perm'])} | {ph} | "
                     f"{r['words_A_better']}/{r['words_B_better']} |")
        L += ["", f"## {test.upper()}: difference-in-differences, borrowed (45) vs other words", "",
              "| family | within | metric | A - B | n borrowed / other | change borrowed | change other | DiD | 95% CI | p perm | p Holm |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in dd:
            if r["test"] != test:
                continue
            ph = "" if r["p_holm"] != r["p_holm"] else S.fp(r["p_holm"])
            L.append(f"| {r['family']} | {r['within']} | {r['metric']} | {r['A']} - {r['B']} | {r['n_borrowed']} / {r['n_other']} | "
                     f"{r['change_borrowed_pp']:+.1f} | {r['change_other_pp']:+.1f} | {r['did_pp']:+.1f} | "
                     f"{r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | {S.fp(r['p_perm'])} | {ph} |")
        L.append("")
    flagged = [r for r in pw if r["flag_2b_worse"]]
    L += [f"## Borrowed words that got worse with INCLUDE (2b vs control; {len(flagged)} of 45)", "",
          "A hint for a PSL-fluent reviewer (the ISL sign may differ from the PSL sign), not a decision.", "",
          "| word | HFAD subset | HFAD top-1 ctrl -> 2b | HFAD d p(true) | Hassan subset | Hassan top-1 ctrl -> 2b | Hassan d p(true) | flag |",
          "|---|---|---|---|---|---|---|---|"]
    for r in flagged:
        L.append(f"| {r['label']} | {r.get('hfad_subset', '')} | {r.get('hfad_ctrl_top1', '')} -> {r.get('hfad_2b_top1', '')} | "
                 f"{r.get('hfad_2b_d_p_true', '')} | {r.get('hassan_subset', '-')} | "
                 f"{r.get('hassan_ctrl_top1', '-')} -> {r.get('hassan_2b_top1', '-')} | {r.get('hassan_2b_d_p_true', '-')} | "
                 f"{r['flag_2b_worse']} |")
    # ---- exploratory (post-hoc): prior shift towards the borrowed classes ----
    ex = []
    bw = [r["word_id"] for r in words]
    for test, D in data.items():
        _, _, suffix = TESTS[test]
        bset = set(bw)
        closed = {}
        for c in ("m7_ctrl", "m7_add_hfad", "m7_add_hassan", "m7_inc_all", "m7_inc_run1"):
            if c not in D["T1"]:
                continue
            share, other_share, acc45 = [], [], []
            for sd in SEEDS:
                stem = g / f"{c}__shots-{SHOTS}__seed-{sd}"
                co = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))["class_order"]
                lg = np.load(Path(f"{stem}{suffix}__logits.npy"))
                prow = S.read_csv(Path(f"{stem}{suffix}__pred.csv"))
                top = [co[i] for i in lg.argmax(1)]
                share.append(np.mean([t in bset for t in top]))
                other_share.append(np.mean([t in bset for t, r in zip(top, prow) if r["word_id"] not in bset]))
                bi = [co.index(w) for w in bw]
                by = {r["word_id"]: k for k, r in enumerate(prow)}
                tw = [w for w in D["words"] if w in bset]
                acc45.append([float(bw[int(np.argmax(lg[by[w], bi]))] == w) for w in tw])
            closed[c] = np.array(acc45)
            ex.append({"test": test, "condition": CONDS[c], "what": "share of top-1 predictions in the 45 borrowed classes",
                       "value_pct": 100 * np.mean(share), "n": len(D["words"])})
            ex.append({"test": test, "condition": CONDS[c], "what": "non-borrowed clips predicted as a borrowed class",
                       "value_pct": 100 * np.mean(other_share), "n": int(D["mask"]["other"].sum())})
            ex.append({"test": test, "condition": CONDS[c], "what": "45-way closed-set top-1 on borrowed clips",
                       "value_pct": 100 * closed[c].mean(), "n": closed[c].shape[1]})
        for c in closed:
            if c == "m7_ctrl":
                continue
            d = closed[c].mean(0) - closed["m7_ctrl"].mean(0)
            lo, hi = S.ci(d[S.boot_idx(len(d))].mean(1))
            ex.append({"test": test, "condition": CONDS[c], "what": "45-way closed-set top-1: change vs ctrl (pp)",
                       "value_pct": 100 * d.mean(), "n": len(d), "ci_lo": 100 * lo, "ci_hi": 100 * hi,
                       "p_perm": S.signflip_p(d)})
    S.write_csv(out / "exploratory.csv", ex)
    L += ["", "## EXPLORATORY (post-hoc, not pre-registered): prior shift towards the borrowed classes", "",
          "| test | condition | quantity | value % | n | 95% CI | p perm |", "|---|---|---|---|---|---|---|"]
    for r in ex:
        ci_ = f"{r['ci_lo']:+.1f} to {r['ci_hi']:+.1f}" if "ci_lo" in r else ""
        L.append(f"| {r['test']} | {r['condition']} | {r['what']} | {r['value_pct']:.1f} | {r['n']} | {ci_} | "
                 f"{S.fp(r['p_perm']) if 'p_perm' in r else ''} |")
    soft = [r["label"] for r in pw if not r["flag_2b_worse"] and r["p_true_down_everywhere"]]
    L += ["", f"Weaker hint (top-1 not down, but the true-class probability fell on every test signer with the word): "
          f"{', '.join(soft) if soft else 'none'}."]
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
