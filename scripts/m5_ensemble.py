"""M5 ensembles (post hoc, no training): average class probabilities over the seeds of a condition, and over
include_dpc + include_slgcn of the same ladder rung. Scored like the grid (top-1 / top-5 on HFAD all / full /
clean) with a bootstrap CI over test words, next to the mean of the single runs.

    .venv\\Scripts\\python scripts\\m5_ensemble.py --grid results\\kaggle_rumooz-m5-grid\\results\\m5_grid ^
        results\\kaggle_rumooz-m5-grid-slgcn\\results\\m5_grid --out results\\analysis_m5

Inputs: grid folders whose runs saved __logits.npy (M5 and later). Ensemble = mean of the members' softmax
probabilities over all classes (each run weighs the same; the two-model ensembles have 3 seeds of each model).
Outputs in --out: ensemble_results.csv / .md, and ensembles/<name>__shots-<s>.npz (probs, word_ids, classes,
members) for scripts/m5_lesson_eval.py.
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
PAIRS = [("include_dpc", "include_slgcn")]


def load_runs(dirs: list[Path]) -> list[dict]:
    runs = []
    for d in dirs:
        for f in sorted(Path(d).glob("*__shots-*__seed-*.json")):
            if f.with_name(f.name[:-5] + "__logits.npy").exists():
                runs.append(S.load_run(f))
    return runs


def subset_words(subsets_json: Path, words: list[str]) -> dict[str, list[str]]:
    subs = json.loads(Path(subsets_json).read_text(encoding="utf-8"))
    out = {"all": list(words)}
    for k in ("full", "clean"):
        keep = {str(w) for w in subs.get(k, [])}
        out[k] = [w for w in words if w in keep]
    return out


def rung_of(condition: str) -> tuple[str, str]:
    base, _, r = condition.rpartition("_")
    return (base, r) if r in ("A", "B", "C") else (condition, "")


def build(runs: list[dict]) -> dict[str, dict]:
    """{name: {"probs", "word_ids", "classes", "members", "kind", "shots"}} for seed and two-model ensembles."""
    by = defaultdict(list)
    for r in runs:
        by[(r["condition"], r["shots"])].append(r)
    ens = {}
    for (c, s), rs in sorted(by.items()):
        if len(rs) < 2:
            continue
        p, w, k = S.aligned_probs(rs)
        ens[f"{c}__seeds__shots-{s}"] = {"probs": p, "word_ids": w, "classes": k, "kind": "seeds", "shots": s,
                                         "condition": c, "members": [f"{c} seed {x['seed']}" for x in rs]}
    conds = {c for c, _ in by}
    for a, b in PAIRS:
        for c in sorted(conds):
            base, rung = rung_of(c)
            if base != a:
                continue
            other = f"{b}_{rung}" if rung else b
            for s in sorted({s for cc, s in by if cc == c}):
                if (other, s) not in by:
                    continue
                rs = by[(c, s)] + by[(other, s)]
                p, w, k = S.aligned_probs(rs)
                name = f"{a}+{b}{'_' + rung if rung else ''}"
                ens[f"{name}__models__shots-{s}"] = {"probs": p, "word_ids": w, "classes": k, "kind": "models",
                                                     "shots": s, "condition": name,
                                                     "members": [f"{x['condition']} seed {x['seed']}" for x in rs]}
    return ens


def single_run_mean(runs: list[dict], condition_names: list[str], shots: str, subs: dict, k: int, sub: str) -> float:
    vals = []
    for r in runs:
        if r["condition"] in condition_names and r["shots"] == shots:
            sc = S.softmax(r["logits"])
            corr = S.correct_at(sc, r["word_ids"], r["classes"], k)
            keep = set(subs[sub])
            vals.append(float(np.mean([c for c, w in zip(corr, r["word_ids"]) if w in keep])))
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs="+", required=True, help="grid result folders (with __logits.npy)")
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_m5"))
    ap.add_argument("--subsets", default=str(ROOT / "configs" / "test_subsets.json"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "ensembles").mkdir(parents=True, exist_ok=True)
    runs = load_runs([Path(d) for d in a.grid])
    if not runs:
        raise SystemExit(f"no runs with saved logits under {a.grid}")
    ens = build(runs)
    rows = []
    for name, e in ens.items():
        np.savez_compressed(out / "ensembles" / f"{name.replace('__seeds', '').replace('__models', '')}.npz",
                            probs=e["probs"].astype(np.float32), word_ids=np.array(e["word_ids"]),
                            classes=np.array(e["classes"]), members=np.array(e["members"]))
        subs = subset_words(Path(a.subsets), e["word_ids"])
        members = sorted({m.rsplit(" seed ", 1)[0] for m in e["members"]})
        row = {"ensemble": e["condition"], "kind": e["kind"], "shots": e["shots"], "n_runs": len(e["members"])}
        for sub in SUBSETS:
            idx = [e["word_ids"].index(w) for w in subs[sub]]
            for k in (1, 5):
                corr = S.correct_at(e["probs"], e["word_ids"], e["classes"], k)[idx]
                lo, hi = S.boot_ci(corr)
                row[f"top{k}_{sub}"] = round(100 * corr.mean(), 1)
                row[f"top{k}_{sub}_ci"] = f"{100 * lo:.1f}-{100 * hi:.1f}"
                row[f"top{k}_{sub}_single_mean"] = round(100 * single_run_mean(runs, members, e["shots"], subs, k, sub), 1)
            row[f"n_{sub}"] = len(idx)
        rows.append(row)
    with open(out / "ensemble_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hdr = ["ensemble", "kind", "shots", "runs"] + [f"top{k} {s} (single runs)" for s in SUBSETS for k in (1, 5)]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        md.append("| " + " | ".join([r["ensemble"], r["kind"], r["shots"], str(r["n_runs"])] +
                                    [f"{r[f'top{k}_{s}']} [{r[f'top{k}_{s}_ci']}] ({r[f'top{k}_{s}_single_mean']})"
                                     for s in SUBSETS for k in (1, 5)]) + " |")
    note = ("Ensemble accuracy in %, [95% bootstrap CI over test words], (mean of the member runs scored alone). "
            "Seed ensembles average the 3 seeds of one condition; model ensembles average include_dpc and "
            "include_slgcn of the same rung (3 seeds each).")
    (out / "ensemble_results.md").write_text("# M5 ensembles\n\n" + note + "\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {out / 'ensemble_results.csv'} and {len(ens)} ensemble score files")


if __name__ == "__main__":
    main()
