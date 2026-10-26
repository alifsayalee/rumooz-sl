"""M5 results vs the M3 baseline: table, accuracy CIs, paired statistics, ablation ladder, ensembles (read-only).

Same methods as scripts/analysis/m3_stats.py (whose helpers are imported, not changed): the unit is the test
word (one HFAD clip per word); a condition's per-word score is its correctness averaged over seeds 0-2; CIs are
percentile bootstraps over words; paired contrasts use the per-word difference with a paired bootstrap CI and a
two-sided sign-flip permutation p; Holm correction within each family (listed in the output).

    .venv\\Scripts\\python scripts\\m5_stats.py --m5 <grid dir> [<grid dir> ...] [--ensembles results\\analysis_m5\\ensembles]

Outputs in --out (default results/analysis_m5): m5_table.md / .csv (same format as the M3 table),
accuracy_ci.csv, contrasts.csv, analysis_tables.md.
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import m3_stats as M  # noqa: E402  (helpers only: boot_idx, ci, signflip_p, holm, binom_two_sided)

from rumooz_ml import scores as S  # noqa: E402

M3_GRID = ROOT / "results/kaggle_rumooz-m3-grid/results/m3_grid"
SUBSETS = ("all", "full", "clean")
SEEDS = (0, 1, 2)
MODELS = ("include_dpc", "include_slgcn", "stgcn_scratch")


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_grid(dirs: list[Path], words: list[str], seeds=SEEDS) -> tuple[dict, dict, dict]:
    """{(condition, shots): (seeds x words) top-1 and top-5 correctness}, {condition: epochs}."""
    found = defaultdict(dict)
    epochs = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*__shots-*__seed-*__pred.csv")):
            stem = f.name[:-len("__pred.csv")]
            c, s, sd = stem.split("__")
            sd = int(sd.split("-")[1])
            if sd in seeds:
                found[(c, s.split("-", 1)[1])][sd] = f
                j = f.with_name(stem + ".json")
                if j.exists():
                    epochs[c] = json.loads(j.read_text(encoding="utf-8"))["train_cfg"]["epochs"]
    T1, T5 = {}, {}
    for key, files in found.items():
        if sorted(files) != list(seeds):
            print(f"WARNING {key}: seeds {sorted(files)} (expected {list(seeds)}): skipped")
            continue
        t1, t5 = [], []
        for sd in seeds:
            rows = {r["word_id"]: r["top5_pred_word_ids"].split("|") for r in read_csv(files[sd])}
            t1.append([rows[w][0] == w for w in words])
            t5.append([w in rows[w] for w in words])
        T1[key], T5[key] = np.array(t1, float), np.array(t5, float)
    return T1, T5, epochs


def contrast(A: np.ndarray, B: np.ndarray, m: np.ndarray) -> dict:
    """A, B: (seeds x words) or (words,) correctness; paired over the words in mask m."""
    a = A.mean(0) if A.ndim == 2 else A
    b = B.mean(0) if B.ndim == 2 else B
    d = (a - b)[m]
    bd = d[M.boot_idx(len(d))].mean(1)
    lo, hi = M.ci(bd)
    return {"A_pct": 100 * a[m].mean(), "B_pct": 100 * b[m].mean(), "diff_pp": 100 * d.mean(), "ci_lo": 100 * lo,
            "ci_hi": 100 * hi, "p_perm": M.signflip_p(d), "words_A_better": int((d > 0).sum()),
            "words_B_better": int((d < 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m5", nargs="+", required=True, help="M5 grid result folders")
    ap.add_argument("--m3", default=str(M3_GRID))
    ap.add_argument("--ensembles", help="folder of ensemble .npz (scripts/m5_ensemble.py)")
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_m5"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), help="M5 seeds (M3 always uses 0 1 2)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = read_csv(ROOT / "configs/test_pairs_100.csv")
    words = [r["word_id"] for r in pairs]
    subs = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    mask = {"all": np.ones(len(words), bool)}
    for s in ("full", "clean"):
        mask[s] = np.array([w in set(subs[s]) for w in words])
    T1, T5, epochs = load_grid([Path(d) for d in a.m5], words, tuple(a.seeds))
    B1, B5, _ = load_grid([Path(a.m3)], words)
    T = {"top1": T1, "top5": T5}
    Bm = {"top1": B1, "top5": B5}
    conds = sorted({c for c, _ in T1}, key=lambda c: (next((i for i, m in enumerate(MODELS) if c.startswith(m)), 9), c))
    shots_all = ["1", "2", "all"]

    # ---- table (same format as M3) + CIs
    table, ci_rows = [], []
    for c in conds:
        for s in shots_all:
            if (c, s) not in T1:
                continue
            row = {"condition": c, "epochs": epochs.get(c, ""), "shots": s, "seeds": T1[(c, s)].shape[0]}
            for sub in SUBSETS:
                for k in ("top1", "top5"):
                    per_seed = T[k][(c, s)][:, mask[sub]].mean(1)
                    row[f"{k} {sub} (n={int(mask[sub].sum())})"] = f"{100 * per_seed.mean():.1f} ± {100 * per_seed.std(ddof=1):.1f}"
                    v = T[k][(c, s)][:, mask[sub]].mean(0)
                    lo, hi = M.ci(v[M.boot_idx(len(v))].mean(1))
                    ci_rows.append({"condition": c, "shots": s, "subset": sub, "metric": k, "pct": 100 * v.mean(),
                                    "ci_lo": 100 * lo, "ci_hi": 100 * hi})
            table.append(row)
    hdr = list(table[0])
    md_table = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + \
               ["| " + " | ".join(str(r[h]) for h in hdr) + " |" for r in table]
    (out / "m5_table.md").write_text("\n".join(md_table) + "\n", encoding="utf-8")
    with open(out / "m5_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(table)

    # ---- contrasts
    rows = []

    def fam(name: str, items: list[tuple[str, np.ndarray, str, np.ndarray]]) -> None:
        for sub in SUBSETS:
            for k in ("top1", "top5"):
                got = []
                for la, A, lb, B in items:
                    A_, B_ = (A[k] if isinstance(A, dict) else A), (B[k] if isinstance(B, dict) else B)
                    if A_ is None or B_ is None:
                        continue
                    r = {"family": name, "subset": sub, "n_words": int(mask[sub].sum()), "metric": k, "A": la, "B": lb,
                         **contrast(A_, B_, mask[sub])}
                    got.append(r)
                for r, p in zip(got, M.holm([r["p_perm"] for r in got])):
                    r["p_holm"] = p
                rows.extend(got)

    def g(src: dict, c: str, s: str):
        return {k: src[k].get((c, s)) for k in ("top1", "top5")}

    vs_m3 = []
    for m in MODELS:
        for c in conds:
            if not c.startswith(m + "_") or c.endswith("_Bgen"):
                continue
            for s in ("1", "2"):
                if (c, s) in T1 and (m, s) in B1:
                    vs_m3.append((f"M5 {c} {s}-shot", g(T, c, s), f"M3 {m} {s}-shot", g(Bm, m, s)))
    fam("vs M3 baseline (same model, same shots)", vs_m3)
    ladder = []
    for m in MODELS:
        for s in ("1", "2"):
            for x, y in (("B", "A"), ("C", "B")):
                if (f"{m}_{x}", s) in T1 and (f"{m}_{y}", s) in T1:
                    ladder.append((f"{m}_{x} {s}-shot", g(T, f"{m}_{x}", s), f"{m}_{y} {s}-shot", g(T, f"{m}_{y}", s)))
    fam("ablation ladder steps (B-A: augmentation, C-B: two-stage)", ladder)
    crop = []  # extra ablation: rung B with a PSL-only bottom-crop range (configs/experiments/m5_ablation_crop.yaml)
    for c in conds:
        if c.endswith("_Bgen"):
            m = c[:-len("_Bgen")]
            for s in ("1", "2"):
                for other in (f"{m}_B", f"{m}_A"):
                    if (c, s) in T1 and (other, s) in T1:
                        crop.append((f"{c} {s}-shot", g(T, c, s), f"{other} {s}-shot", g(T, other, s)))
                if (c, s) in T1 and (m, s) in B1:
                    crop.append((f"M5 {c} {s}-shot", g(T, c, s), f"M3 {m} {s}-shot", g(Bm, m, s)))
    if crop:
        fam("bottom-crop range: PSL-only (Bgen) vs HFAD-framing-informed (B), A and M3", crop)
    extra = [(f"{c} all", g(T, c, "all"), f"{c} 2-shot", g(T, c, "2")) for c in conds if (c, "all") in T1 and (c, "2") in T1]
    if extra:
        fam("'all' (2 takes + second dictionary videos) vs 2-shot", extra)
    if a.ensembles:
        ens = []
        for f in sorted(Path(a.ensembles).glob("*.npz")):
            z = np.load(f)
            name, _, s = f.stem.rpartition("__shots-")
            if s not in ("1", "2"):
                continue
            wi, cl = [str(x) for x in z["word_ids"]], [str(x) for x in z["classes"]]
            order = [wi.index(w) for w in words]
            corr = {f"top{k}": S.correct_at(z["probs"], wi, cl, k)[order] for k in (1, 5)}
            ens.append((f"ensemble {name} {s}-shot", corr, f"M3 include_dpc {s}-shot", g(Bm, "include_dpc", s)))
        fam("ensembles vs M3 include_dpc (same shots)", ens)
    with open(out / "contrasts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "accuracy_ci.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ci_rows[0]))
        w.writeheader()
        w.writerows(ci_rows)

    md = ["# M5 analysis tables", "", "Generated by scripts/m5_stats.py. Top-1 / top-5 in %; mean ± sd over seeds "
          "0-2 (same test pairs, subsets and seeds as M3).", "", "## Results", ""] + md_table + [""]
    for famname in dict.fromkeys(r["family"] for r in rows):
        md += [f"## {famname}", "", "diff = first - second, in percentage points; 95% paired bootstrap CI over words, "
               "sign-flip p, Holm within this family per subset and metric.", "",
               "| subset | metric | first | second | first % | second % | diff | CI | p | p Holm |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["family"] == famname:
                md.append(f"| {r['subset']} | {r['metric']} | {r['A']} | {r['B']} | {r['A_pct']:.1f} | {r['B_pct']:.1f} | "
                          f"{r['diff_pp']:+.1f} | {r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | {M.fp(r['p_perm'])} | "
                          f"{M.fp(r['p_holm'])} |")
        md.append("")
    (out / "analysis_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md_table))
    print(f"wrote {out}/m5_table.md, contrasts.csv ({len(rows)} rows), analysis_tables.md")


if __name__ == "__main__":
    main()
