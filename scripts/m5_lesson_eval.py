""""Lesson-of-k" accuracy (M5): the app only has to choose among the k words of today's lesson.

For k in {5, 10, 20} and each evaluated word set (HFAD all / full / clean), the predictions of every grid run
are restricted to the classes of the lesson's k words. Reported per condition x shots (single runs averaged over
seeds, like the grid table) and per ensemble (scripts/m5_ensemble.py output):
  - top-1 and top-3 accuracy of a random lesson, computed EXACTLY per word (hypergeometric, see
    rumooz_ml/scores.py), averaged over words; 95% CI = bootstrap over test words (the unit of analysis);
  - a Monte Carlo check with --lessons random lessons per k (default 1000; same lessons for every predictor):
    mean (should match the exact value) and the 5th-95th percentile of single-lesson accuracy (how much one
    lesson can differ from another);
  - for M3 runs (no saved scores, only top-5 lists), lower / upper bounds (--m3-grid).

    .venv\\Scripts\\python scripts\\m5_lesson_eval.py --grid <m5 grid dir> [<dir> ...] ^
        --ensembles results\\analysis_m5\\ensembles --m3-grid results\\kaggle_rumooz-m3-grid\\results\\m3_grid ^
        --out results\\analysis_m5
Outputs: lesson_results.csv / .md in --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml import scores as S  # noqa: E402

SUBSETS = ("all", "full", "clean")
JS = (1, 3)


def subset_words(subsets_json: Path, words: list[str]) -> dict[str, list[str]]:
    subs = json.loads(Path(subsets_json).read_text(encoding="utf-8"))
    out = {"all": list(words)}
    for k in ("full", "clean"):
        keep = {str(w) for w in subs.get(k, [])}
        out[k] = [w for w in words if w in keep]
    return out


def evaluate(score_sets: list[tuple[np.ndarray, list[str], list[str]]], ev: list[str], k: int, n_lessons: int,
             seed: int) -> dict:
    """score_sets: one (scores, word_ids, classes) per seed (or one ensemble). Per-word exact values are
    averaged over the score sets (seed-averaged, like m3_stats); Monte Carlo lessons use the same draws for all."""
    n = len(ev)
    per_word = {f"top{j}": np.zeros(n) for j in JS}
    mc = {f"top{j}": np.zeros(n_lessons) for j in JS}
    for sc, w, c in score_sets:
        m = S.beaten_counts(sc, w, c, ev)
        pw = S.lesson_per_word(m, n, k, JS)
        B = S.beat_matrix(sc, w, c, ev)
        draws = S.lesson_monte_carlo(B, ev, k, n_lessons, seed, JS)
        for j in JS:
            per_word[f"top{j}"] += pw[f"top{j}"] / len(score_sets)
            mc[f"top{j}"] += draws[f"top{j}"] / len(score_sets)
    out = {}
    for j in JS:
        v = per_word[f"top{j}"]
        lo, hi = S.boot_ci(v)
        out[f"top{j}"] = 100 * v.mean()
        out[f"top{j}_ci"] = (100 * lo, 100 * hi)
        out[f"top{j}_mc"] = 100 * mc[f"top{j}"].mean()
        out[f"top{j}_p5_p95"] = (100 * np.percentile(mc[f"top{j}"], 5), 100 * np.percentile(mc[f"top{j}"], 95))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs="*", default=[], help="grid folders with __logits.npy")
    ap.add_argument("--ensembles", help="folder of ensemble .npz files (scripts/m5_ensemble.py)")
    ap.add_argument("--m3-grid", help="M3 grid folder (pred.csv top-5 lists only -> bounds)")
    ap.add_argument("--m3-conditions", nargs="*", default=["include_dpc", "include_slgcn", "stgcn_scratch"])
    ap.add_argument("--ks", nargs="+", type=int, default=[5, 10, 20])
    ap.add_argument("--lessons", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--subsets", default=str(ROOT / "configs" / "test_subsets.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_m5"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    predictors: list[tuple[str, str, str, list]] = []   # (name, kind, shots, score sets)
    by = defaultdict(list)
    for d in a.grid:
        for f in sorted(Path(d).glob("*__shots-*__seed-*.json")):
            if f.with_name(f.name[:-5] + "__logits.npy").exists():
                r = S.load_run(f)
                by[(r["condition"], r["shots"])].append((r["logits"], r["word_ids"], r["classes"]))
    for (c, s), sets in sorted(by.items()):
        predictors.append((c, f"single runs (mean of {len(sets)} seeds)", s, sets))
    if a.ensembles:
        for f in sorted(Path(a.ensembles).glob("*.npz")):
            z = np.load(f)
            name, _, shots = f.stem.rpartition("__shots-")
            predictors.append((name, "ensemble", shots, [(z["probs"], [str(x) for x in z["word_ids"]],
                                                          [str(x) for x in z["classes"]])]))
    rows = []
    for name, kind, shots, sets in predictors:
        subs = subset_words(Path(a.subsets), sets[0][1])
        for sub in SUBSETS:
            for k in a.ks:
                if len(subs[sub]) < k:
                    continue
                r = evaluate(sets, subs[sub], k, a.lessons, a.seed)
                rows.append({"predictor": name, "kind": kind, "shots": shots, "subset": sub, "n_words": len(subs[sub]),
                             "k": k, **{f"top{j}": round(r[f'top{j}'], 1) for j in JS},
                             **{f"top{j}_ci": f"{r[f'top{j}_ci'][0]:.1f}-{r[f'top{j}_ci'][1]:.1f}" for j in JS},
                             **{f"top{j}_mc": round(r[f'top{j}_mc'], 1) for j in JS},
                             **{f"top{j}_lesson_p5_p95": f"{r[f'top{j}_p5_p95'][0]:.0f}-{r[f'top{j}_p5_p95'][1]:.0f}"
                                for j in JS}})
    if a.m3_grid:  # bounds from top-5 lists
        for c in a.m3_conditions:
            for s in ("1", "2"):
                files = sorted(Path(a.m3_grid).glob(f"{c}__shots-{s}__seed-*__pred.csv"))
                if not files:
                    continue
                t5s = [S.load_top5(f) for f in files]
                subs = subset_words(Path(a.subsets), list(t5s[0]))
                for sub in SUBSETS:
                    ev = subs[sub]
                    for k in a.ks:
                        if len(ev) < k:
                            continue
                        lo_w = {j: np.zeros(len(ev)) for j in JS}
                        hi_w = {j: np.zeros(len(ev)) for j in JS}
                        for t5 in t5s:
                            m_lo, m_hi = S.top5_bounds(t5, ev)
                            for j in JS:   # more beating words -> lower accuracy
                                hi_w[j] += S.p_within(m_lo, len(ev), k, j) / len(t5s)
                                lo_w[j] += S.p_within(m_hi, len(ev), k, j) / len(t5s)
                        rows.append({"predictor": f"M3 {c}", "kind": f"bounds from top-5 lists ({len(t5s)} seeds)",
                                     "shots": s, "subset": sub, "n_words": len(ev), "k": k,
                                     **{f"top{j}": f"{100 * lo_w[j].mean():.1f}-{100 * hi_w[j].mean():.1f}" for j in JS},
                                     **{f"top{j}_ci": "" for j in JS}, **{f"top{j}_mc": "" for j in JS},
                                     **{f"top{j}_lesson_p5_p95": "" for j in JS}})
    if not rows:
        raise SystemExit("nothing to evaluate")
    with open(out / "lesson_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Lesson-of-k accuracy", "",
          "Accuracy (%) when the model only chooses among the k words of a random lesson drawn from the evaluated "
          "word set. Exact expectation over lessons, [95% bootstrap CI over test words]; MC = mean of "
          f"{a.lessons} random lessons (check); p5-p95 = spread of single lessons. M3 rows are bounds "
          "(only top-5 lists were saved). Chance: 1/k for top-1, 3/k for top-3.", ""]
    for sub in SUBSETS:
        md += [f"## {sub}", "", "| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |",
               "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["subset"] != sub:
                continue
            ci1 = f" [{r['top1_ci']}]" if r["top1_ci"] else ""
            ci3 = f" [{r['top3_ci']}]" if r["top3_ci"] else ""
            md.append(f"| {r['predictor']} | {r['kind']} | {r['shots']} | {r['k']} | {r['top1']}{ci1} | "
                      f"{r['top3']}{ci3} | {r['top1_mc']} | {r['top1_lesson_p5_p95']} |")
        md.append("")
    (out / "lesson_results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out / 'lesson_results.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
