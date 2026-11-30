"""Why is asl_stgcn (M4 condition d) so much better on HFAD? Per-word comparison, hand-missingness, ensembles (read-only).

    .venv\\Scripts\\python scripts\\analysis\\m4_why.py        (needs results/analysis_m3/word_features.csv)

Unit = test word; a word's score = correctness averaged over seeds 0-2 (as in scripts/analysis/m3_stats.py).
  (a) per word: asl_stgcn (M4) vs include_dpc / include_stgcn / stgcn_scratch (M3) and include_dpc_C (M5), 2-shot:
      which words gain, and do gains follow word properties (HFAD hand missingness, hands below the frame,
      two-handedness, GISLR vocabulary overlap, clip length)?
  (b) the M3 "missing-hand shortcut": Spearman of a class's PSL no-hand share vs how often it is wrongly predicted,
      and the share of wrong predictions that go to a class with MORE missing hands than the true class.
      Plus accuracy by HFAD no-hand tertile for each condition.
  (c) post-hoc ensembles with the saved class scores: asl_stgcn + include_dpc_C (M5), asl_stgcn + include_dpc_C +
      include_slgcn_C (mean softmax, 3 seeds each), incl. lesson-of-10 (exact hypergeometric, rumooz_ml/scores.py).
Outputs in results/analysis_review_m4m5/: why_perword.csv, why_groups.csv, why_correlations.csv, why_attractors.csv,
why_ensembles.csv, why_d.md
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("m3_stats", ROOT / "scripts/analysis/m3_stats.py")
S = importlib.util.module_from_spec(spec)
sys.modules["m3_stats"] = S
spec.loader.exec_module(S)

from rumooz_ml import scores as SC  # noqa: E402

OUT = ROOT / "results/analysis_review_m4m5"
M3G = ROOT / "results/kaggle_rumooz-m3-grid/results/m3_grid"
M4G = ROOT / "results/kaggle_rumooz-m4-grid/results/m4_grid"
M5G = [ROOT / "results/kaggle_rumooz-m5-grid/results/m5_grid", ROOT / "results/kaggle_wania1_rumooz-m5-grid-1shot/results/m5_grid",
       ROOT / "results/kaggle_wania1_rumooz-m5-grid-slgcn/results/m5_grid"]
SEEDS = [0, 1, 2]
COND = {  # label -> (folder(s), condition name)
    "asl_stgcn": ([M4G], "asl_stgcn"), "scratch_m4": ([M4G], "stgcn_scratch"),
    "include_dpc": ([M3G], "include_dpc"), "include_stgcn": ([M3G], "include_stgcn"),
    "include_slgcn": ([M3G], "include_slgcn"), "stgcn_scratch": ([M3G], "stgcn_scratch"), "raw_dpc": ([M3G], "raw_dpc"),
    "include_dpc_C": (M5G, "include_dpc_C"), "include_slgcn_C": (M5G, "include_slgcn_C"), "stgcn_scratch_B": (M5G, "stgcn_scratch_B"),
}


def find(folders, cond, shots, seed) -> Path:
    for d in folders:
        p = d / f"{cond}__shots-{shots}__seed-{seed}__pred.csv"
        if p.exists():
            return p
    raise FileNotFoundError(f"{cond} {shots} {seed}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = S.read_csv(ROOT / "configs/test_pairs_100.csv")
    words = [r["word_id"] for r in pairs]
    label = {r["word_id"]: r["english_label"] for r in pairs}
    subs = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    clean = np.array([w in set(subs["clean"]) for w in words])
    full = np.array([w in set(subs["full"]) for w in words])
    feat = {r["word_id"]: r for r in S.read_csv(ROOT / "results/analysis_m3/word_features.csv")}
    ov = {r["word_id"]: int(r["overlap"]) for r in S.read_csv(ROOT / "results/analysis_m4/gislr_overlap_words.csv")}
    T1, P1 = {}, {}
    for c, (fold, name) in COND.items():
        for s in ("1", "2"):
            t, p = [], []
            for sd in SEEDS:
                rows = {r["word_id"]: r for r in S.read_csv(find(fold, name, s, sd))}
                top = [rows[w]["top5_pred_word_ids"].split("|") for w in words]
                t.append([tp[0] == w for tp, w in zip(top, words)])
                p.append([tp[0] for tp in top])
            T1[c, s] = np.array(t, float)
            P1[c, s] = p
    f = lambda k: np.array([float(feat[w][k]) for w in words])  # noqa: E731
    hf_nohand, hf_below, hf_rh, hf_lh = f("hfad_no_hand"), f("hfad_wrist_below"), f("hfad_rh"), f("hfad_lh")
    psl_nohand, two_hand, hf_frames = f("psl_no_hand"), f("hfad_two_hand_motion"), f("hfad_frames")
    gis = np.array([ov.get(w, 0) for w in words], bool)

    # ---- (a) per word ----
    acc = {c: T1[c, "2"].mean(0) for c, _ in COND.items()}
    pw = []
    for i, w in enumerate(words):
        pw.append({"word_id": w, "label": label[w], "clean": int(clean[i]), "full": int(full[i]), "gislr_overlap": int(gis[i]),
                   "hfad_no_hand": round(hf_nohand[i], 3), "hfad_wrist_below": round(hf_below[i], 3),
                   "hfad_rh": round(hf_rh[i], 3), "psl_no_hand": round(psl_nohand[i], 3),
                   "hfad_two_hand_motion": round(two_hand[i], 3),
                   **{f"{c}_2shot": round(acc[c][i], 3) for c in ("asl_stgcn", "include_dpc", "include_stgcn", "stgcn_scratch",
                                                                   "include_dpc_C", "include_slgcn_C", "stgcn_scratch_B")}})
    S.write_csv(OUT / "why_perword.csv", pw)
    gain = acc["asl_stgcn"] - acc["include_dpc"]
    gainC = acc["asl_stgcn"] - acc["include_dpc_C"]
    # correlations of per-word gain / accuracy with properties
    props = {"hfad_no_hand": hf_nohand, "hfad_wrist_below": hf_below, "hfad_rh_present": hf_rh, "psl_no_hand": psl_nohand,
             "hfad_two_hand_motion": two_hand, "hfad_frames": hf_frames}
    corr = []
    for pn, v in props.items():
        ok = np.isfinite(v)
        for tag, y in [("acc asl_stgcn", acc["asl_stgcn"]), ("acc include_dpc", acc["include_dpc"]),
                       ("acc include_dpc_C", acc["include_dpc_C"]), ("acc stgcn_scratch", acc["stgcn_scratch"]),
                       ("gain asl - include_dpc(M3)", gain), ("gain asl - include_dpc_C(M5)", gainC)]:
            corr.append({"property": pn, "quantity": tag, "spearman": S.spearman(v[ok], y[ok]),
                         "p_perm": S.spearman_perm_p(v[ok], y[ok], 5000), "n": int(ok.sum())})
    # tertiles of HFAD no-hand share
    q = np.quantile(hf_nohand, [1 / 3, 2 / 3])
    terc = np.digitize(hf_nohand, q)
    groups = []
    for c in ("asl_stgcn", "include_dpc", "include_stgcn", "stgcn_scratch", "include_dpc_C", "include_slgcn_C", "stgcn_scratch_B"):
        for g in range(3):
            m = terc == g
            groups.append({"grouping": "HFAD no-hand tertile", "group": ["low", "mid", "high"][g],
                           "range": f"{hf_nohand[m].min():.2f}-{hf_nohand[m].max():.2f}", "n_words": int(m.sum()),
                           "condition": c, "top1_2shot_pct": 100 * acc[c][m].mean()})
        for gname, mask in (("GISLR overlap", gis), ("no GISLR overlap", ~gis), ("wrist below frame > 0", hf_below > 0),
                            ("wrist never below", hf_below == 0)):
            groups.append({"grouping": "word group", "group": gname, "range": "", "n_words": int(mask.sum()), "condition": c,
                           "top1_2shot_pct": 100 * acc[c][mask].mean()})
    gtest = []
    for tag, d in (("asl - include_dpc(M3)", gain), ("asl - include_dpc_C(M5)", gainC),
                   ("asl - stgcn_scratch", acc["asl_stgcn"] - acc["stgcn_scratch"])):
        gtest.append({"contrast": tag, "test": "gain differs across no-hand tertiles (k-group permutation)",
                      "p": S.perm_kgroup(d, terc, 5000),
                      "gain_low": 100 * d[terc == 0].mean(), "gain_mid": 100 * d[terc == 1].mean(), "gain_high": 100 * d[terc == 2].mean()})
    S.write_csv(OUT / "why_groups.csv", groups + [{"grouping": "test", **g} for g in gtest])
    S.write_csv(OUT / "why_correlations.csv", corr)

    # ---- (b) missing-hand attractors ----
    pos = {w: i for i, w in enumerate(words)}
    att = []
    for c in ("asl_stgcn", "include_dpc", "include_stgcn", "include_slgcn", "raw_dpc", "stgcn_scratch", "include_dpc_C",
              "include_slgcn_C", "stgcn_scratch_B"):
        cnt = np.zeros(len(words))
        diffs = []
        for s in ("1", "2"):
            for sd in SEEDS:
                for i, p in enumerate(P1[c, s][sd]):
                    if p != words[i]:
                        cnt[pos[p]] += 1
                        diffs.append(psl_nohand[pos[p]] - psl_nohand[i])
        diffs = np.array(diffs)
        up, down = int((diffs > 0).sum()), int((diffs < 0).sum())
        top_attr = sorted(range(len(words)), key=lambda i: -cnt[i])[:3]
        att.append({"condition": c, "n_wrong": len(diffs), "spearman_class_psl_no_hand_vs_times_wrongly_predicted": S.spearman(psl_nohand, cnt),
                    "p_perm": S.spearman_perm_p(psl_nohand, cnt, 5000),
                    "share_wrong_to_class_with_more_missing_pct": 100 * up / max(up + down, 1),
                    "mean_no_hand_pred_minus_true_pp": 100 * float(diffs.mean()),
                    "top3_attractors": "; ".join(f"{label[words[i]]} ({int(cnt[i])}, no-hand {psl_nohand[i]:.2f})" for i in top_attr),
                    "share_wrong_to_top3_pct": 100 * cnt[top_attr].sum() / max(cnt.sum(), 1)})
    S.write_csv(OUT / "why_attractors.csv", att)

    # ---- (c) ensembles from saved class scores ----
    def runs_of(fold, name, s):
        out = []
        for sd in SEEDS:
            for d in fold:
                j = d / f"{name}__shots-{s}__seed-{sd}.json"
                if j.exists():
                    out.append(SC.load_run(j))
                    break
        return out

    ens = []
    members = {"asl_stgcn": ([M4G], "asl_stgcn"), "include_dpc_C": (M5G, "include_dpc_C"), "include_slgcn_C": (M5G, "include_slgcn_C")}
    combos = [("asl_stgcn",), ("include_dpc_C",), ("include_slgcn_C",), ("include_dpc_C", "include_slgcn_C"),
              ("asl_stgcn", "include_dpc_C"), ("asl_stgcn", "include_dpc_C", "include_slgcn_C")]
    sub_words = {"all": words, "full": [w for w, m in zip(words, full) if m], "clean": [w for w, m in zip(words, clean) if m]}
    for s in ("1", "2"):
        for combo in combos:
            rs = [r for c in combo for r in runs_of(*members[c], s)]
            P, wid, cls = SC.aligned_probs(rs, words)
            row = {"ensemble": " + ".join(combo), "shots": s, "n_runs": len(rs)}
            c1 = SC.correct_at(P, wid, cls, 1)
            c5 = SC.correct_at(P, wid, cls, 5)
            for sub, ws in sub_words.items():
                m = np.array([w in set(ws) for w in wid])
                row[f"top1_{sub}"] = 100 * c1[m].mean()
                row[f"top5_{sub}"] = 100 * c5[m].mean()
                if sub in ("all", "clean"):
                    bi = S.boot_idx(int(m.sum()))
                    lo, hi = S.ci(S.word_boot_mean(c1[m], bi))
                    row[f"top1_{sub}_ci"] = f"{100 * lo:.1f}-{100 * hi:.1f}"
                    mm = SC.beaten_counts(P, wid, cls, ws)
                    row[f"lesson10_top1_{sub}"] = 100 * SC.lesson_per_word(mm, len(ws), 10)["top1"].mean()
            ens.append(row)
    S.write_csv(OUT / "why_ensembles.csv", ens)

    # ---- report ----
    fp = S.fp
    L = ["# Why is asl_stgcn better? Per-word, hand-missingness and ensemble analysis", "",
         "Generated by `scripts/analysis/m4_why.py` (read-only; seed-averaged per-word correctness, 2-shot unless noted). "
         "M3 = include_dpc / include_stgcn / stgcn_scratch from the M3 grid; M5 = include_dpc_C / include_slgcn_C / stgcn_scratch_B.", "",
         "## (a) Which words gain", ""]
    for tag, d in (("vs include_dpc (M3)", gain), ("vs include_dpc_C (M5)", gainC)):
        win = [words[i] for i in np.argsort(-d) if d[i] >= 2 / 3 - 1e-9]
        lose = [words[i] for i in np.argsort(d) if d[i] <= -2 / 3 + 1e-9]
        L.append(f"- asl_stgcn {tag}: {int((d > 0).sum())} words better, {int((d < 0).sum())} worse, {int((d == 0).sum())} tied; "
                 f"clearly better (>= 2 of 3 seeds) on {len(win)}: {', '.join(label[w] for w in win)}; "
                 f"clearly worse on {len(lose)}: {', '.join(label[w] for w in lose) or 'none'}.")
    both = acc["asl_stgcn"] >= 2 / 3
    dc = acc["include_dpc_C"] >= 2 / 3
    L += ["", f"- words right in >= 2 of 3 seeds: asl_stgcn {int(both.sum())}, include_dpc_C {int(dc.sum())}, both {int((both & dc).sum())}, "
          f"either {int((both | dc).sum())} (of 100).", "", "Spearman correlation over the 100 words (permutation p):", "",
          "| word property | acc asl | acc include_dpc (M3) | acc include_dpc_C (M5) | acc scratch | gain asl - dpc (M3) | gain asl - dpc_C (M5) |",
          "|---|---|---|---|---|---|---|"]
    for pn in props:
        cells = [r for r in corr if r["property"] == pn]
        L.append(f"| {pn} | " + " | ".join(f"{r['spearman']:+.2f} (p {fp(r['p_perm'])})" for r in cells) + " |")
    L += ["", "Top-1 (%) by HFAD no-hand tertile (share of HFAD clip frames with no hand detected):", "",
          "| condition | " + " | ".join(f"{g['group']} ({g['range']}, n={g['n_words']})" for g in groups[:3]) + " | GISLR overlap (33) | no overlap (67) |",
          "|---|---|---|---|---|---|"]
    for c in ("asl_stgcn", "include_dpc", "include_stgcn", "stgcn_scratch", "include_dpc_C", "include_slgcn_C", "stgcn_scratch_B"):
        g = [x for x in groups if x["condition"] == c]
        L.append(f"| {c} | " + " | ".join(f"{x['top1_2shot_pct']:.1f}" for x in g[:5]) + " |")
    for g in gtest:
        L.append(f"\n- gain {g['contrast']} by tertile low / mid / high: {g['gain_low']:+.1f} / {g['gain_mid']:+.1f} / "
                 f"{g['gain_high']:+.1f} pp (k-group permutation p {fp(g['p'])})")
    L += ["", "## (b) Missing-hand attractors (1- and 2-shot, all seeds)", "",
          "| condition | wrong preds | Spearman (class PSL no-hand share vs times wrongly predicted) | p | % wrong to a class with more missing hands | top-3 attractors (count, PSL no-hand) | % of wrong preds on top 3 |",
          "|---|---|---|---|---|---|---|"]
    for a in att:
        L.append(f"| {a['condition']} | {a['n_wrong']} | {a['spearman_class_psl_no_hand_vs_times_wrongly_predicted']:+.2f} | {fp(a['p_perm'])} | "
                 f"{a['share_wrong_to_class_with_more_missing_pct']:.0f} | {a['top3_attractors']} | {a['share_wrong_to_top3_pct']:.0f} |")
    L += ["", "## (c) Post-hoc ensembles (mean softmax over 3 seeds per member; not tuned; same caveat as M5 ensembles)", "",
          "| ensemble | shots | runs | top-1 all | 95% CI | top-1 full | top-1 clean | 95% CI | top-5 clean | lesson-of-10 top-1 all | lesson-of-10 top-1 clean |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in ens:
        L.append(f"| {e['ensemble']} | {e['shots']} | {e['n_runs']} | {e['top1_all']:.1f} | {e['top1_all_ci']} | {e['top1_full']:.1f} | "
                 f"{e['top1_clean']:.1f} | {e['top1_clean_ci']} | {e['top5_clean']:.1f} | {e['lesson10_top1_all']:.1f} | {e['lesson10_top1_clean']:.1f} |")
    (OUT / "why_d.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
