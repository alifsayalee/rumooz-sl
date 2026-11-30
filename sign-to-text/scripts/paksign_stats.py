r"""PakSign analysis, exactly as pre-registered in docs/ml/PAKSIGN_TEST_PLAN.md (run in .venv).

  A  Version A: saved models scored by scripts/paksign_eval.py score (one folder per model family)
       .venv\Scripts\python -I scripts\paksign_stats.py A --family J=results/paksign_A/J --family asl=results/paksign_A/asl
  B  Version B: the paksign_grid output (pak_ctrl, pak_dup, pak_loso_P1..P5 x seeds 0-2)
       .venv\Scripts\python -I scripts\paksign_stats.py B --grid <.../results/paksign_grid> [--saved-j results/paksign_A/J]

Per clip: top-1 and top-5 among all classes, and 11-way top-1 (logits restricted to the 11 PakSign words).
Averaging: seeds -> clip -> (signer, word) cell -> equal weight per cell. Intervals: two-way bootstrap over signers and
words (approximate: 5 signers). Version B decision rule (the only one): over the 5 folds, pak_loso_Pk minus pak_dup on
signer Pk, 11-way top-1; "helped" if the mean of the 5 fold differences > 0 and at least 4 of 5 are > 0, "hurt" if the
mirror image, otherwise "not shown". A run is never scored on a clip in its own train_clips (asserted).
Output: results/analysis_paksign/{A,B}.md and per-cell CSVs.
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
OUT = ROOT / "results" / "analysis_paksign"
SIGNERS = ["P1", "P2", "P3", "P4", "P5"]
CLEAR6 = {"1273", "1608", "4909", "3957", "1289", "8102"}  # book brother come doctor fail see (plan section 1)
SEEDS = [0, 1, 2]
N_BOOT = 10000


def test_rows() -> dict[str, dict]:
    with open(ROOT / "configs" / "paksign_test.csv", encoding="utf-8") as f:
        return {Path(r["npz_path"]).name: r for r in csv.DictReader(f)}


TEST = test_rows()
WORDS = sorted({r["word_id"] for r in TEST.values()})
LABEL = {r["word_id"]: r["english_label"] for r in TEST.values()}


def clip_metrics(pred_csv: Path, logits_npy: Path, classes: list[str], words: list[str] | None = None) -> dict:
    """npz name -> {"word": id, "top1", "top5", "t11", "top1_on11"} (rows of pred_csv; logits in the same order)."""
    words = words or WORDS
    lg = np.load(logits_npy)
    with open(pred_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(lg), (pred_csv, len(rows), len(lg))
    cid = {c: i for i, c in enumerate(classes)}
    w_idx = np.array([cid[w] for w in words])
    out = {}
    for r, z in zip(rows, lg):
        y = cid[r["word_id"]]
        order = np.argsort(-z)
        sub = w_idx[np.argmax(z[w_idx])]
        out[r["npz"]] = {"word": r["word_id"], "top1": float(order[0] == y), "top5": float(y in order[:5]),
                         "t11": float(sub == y), "top1_on11": float(classes[order[0]] in set(words))}
    return out


def seed_mean(per_seed: list[dict]) -> dict:
    keys = per_seed[0].keys()
    assert all(d.keys() == keys for d in per_seed), "seeds scored different clips"
    return {k: {m: float(np.mean([d[k][m] for d in per_seed])) if m != "word" else per_seed[0][k][m]
                for m in per_seed[0][k]} for k in keys}


def cells(clips: dict, metric: str, signers=SIGNERS, words=None) -> np.ndarray:
    """(n_signers, n_words) cell means (NaN = empty cell)."""
    words = words or WORDS
    acc = defaultdict(list)
    for npz, v in clips.items():
        acc[(TEST[npz]["signer"], v["word"])].append(v[metric])
    return np.array([[np.mean(acc[(s, w)]) if acc[(s, w)] else np.nan for w in words] for s in signers])


def boot_ci(mat: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """Two-way bootstrap (signers x words) of the cell mean; approximate."""
    rng = np.random.default_rng(seed)
    S, W = mat.shape
    vals = []
    for _ in range(N_BOOT):
        si, wi = rng.integers(0, S, S), rng.integers(0, W, W)
        vals.append(np.nanmean(mat[np.ix_(si, wi)]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fmt(x: float) -> str:
    return f"{100 * x:.1f}"


def summary_line(name: str, mat: np.ndarray) -> str:
    lo, hi = boot_ci(mat)
    return f"| {name} | {fmt(np.nanmean(mat))} | {fmt(lo)} to {fmt(hi)} |"


def load_family(d: Path, shots: str = "2") -> dict:
    per_seed = []
    for s in SEEDS:
        hits = sorted(d.glob(f"*__shots-{shots}__seed-{s}__paksign.json"))
        assert len(hits) == 1, (d, s, hits)
        stem = hits[0].name[: -len("__paksign.json")]
        meta = json.loads(hits[0].read_text(encoding="utf-8"))
        per_seed.append(clip_metrics(d / f"{stem}__paksign__pred.csv", d / f"{stem}__paksign__logits.npy",
                                     meta["class_order"]))
    assert all(len(p) == len(TEST) for p in per_seed), "not all 273 clips scored"
    return seed_mean(per_seed)


def cmd_a(families: list[tuple[str, Path]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fam = {n: load_family(p) for n, p in families}
    L = ["# PakSign Version A: saved models on 5 new PakSign signers", "",
         "Plan: docs/ml/PAKSIGN_TEST_PLAN.md (frozen before scoring). 2 dictionary examples per word, seeds 0-2.",
         f"273 clips, 11 words, 5 signers. Cell-weighted means; 95% intervals: two-way bootstrap (signers x words), "
         f"approximate. clear6 = book, brother, come, doctor, fail, see.", ""]
    for n, clips in fam.items():
        L += [f"## {n}", "", "| metric | mean % | 95% interval |", "|---|---|---|"]
        for m, title in (("top1", "top-1 among all classes"), ("top5", "top-5 among all classes"),
                         ("t11", "11-way top-1 (among the 11 words)")):
            L.append(summary_line(title, cells(clips, m)))
            L.append(summary_line(title + ", clear6", cells(clips, m, words=sorted(CLEAR6))))
        L += ["", "Per signer (top-1 all classes / 11-way top-1):", ""]
        t1, t11 = cells(clips, "top1"), cells(clips, "t11")
        L += [f"- {s}: {fmt(np.nanmean(t1[i]))} / {fmt(np.nanmean(t11[i]))}" for i, s in enumerate(SIGNERS)]
        L += ["", "Per word (top-1 all classes / 11-way top-1):", ""]
        L += [f"- {LABEL[w]}: {fmt(np.nanmean(t1[:, j]))} / {fmt(np.nanmean(t11[:, j]))}" for j, w in enumerate(WORDS)]
        L.append("")
        with open(OUT / f"A_cells_{n}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["signer", "word_id", "label", "top1", "top5", "t11"])
            t5 = cells(clips, "top5")
            for i, s in enumerate(SIGNERS):
                for j, wd in enumerate(WORDS):
                    w.writerow([s, wd, LABEL[wd], t1[i, j], t5[i, j], t11[i, j]])
    names = list(fam)
    if len(names) == 2:
        a, b = names
        L += [f"## {a} minus {b} (descriptive only)", "", "| metric | difference (points) | 95% interval |", "|---|---|---|"]
        for m in ("top1", "top5", "t11"):
            L.append(summary_line(m, cells(fam[a], m) - cells(fam[b], m)))
    (OUT / "A.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def load_grid_run(grid: Path, stem: str, exclude_signer: str | None = None) -> tuple[dict, dict, set]:
    rec = json.loads((grid / f"{stem}.json").read_text(encoding="utf-8"))
    train = {c.split("#")[0] for c in rec.get("train_clips", [])}
    pak = clip_metrics(grid / f"{stem}__paksign__pred.csv", grid / f"{stem}__paksign__logits.npy", rec["class_order"])
    leaked = [n for n in pak if n in train]
    if exclude_signer is None:
        assert not leaked, f"{stem}: scored on {len(leaked)} of its own training clips"
    else:
        assert not [n for n in leaked if TEST[n]["signer"] == exclude_signer], f"{stem}: trained on {exclude_signer}"
        pak = {n: v for n, v in pak.items() if TEST[n]["signer"] == exclude_signer}
        assert pak and not [n for n in pak if n in train]
    return pak, rec, train


def other_sets(grid: Path, stem: str, classes: list[str]) -> dict:
    """11-way top-1 on the HFAD (main test) and Hassan clips of the 11 words (descriptive)."""
    out = {}
    for name, pred, lg in (("HFAD", f"{stem}__pred.csv", f"{stem}__logits.npy"),
                           ("Hassan", f"{stem}__hassan__pred.csv", f"{stem}__hassan__logits.npy")):
        if not (grid / pred).exists():
            continue
        m = clip_metrics(grid / pred, grid / lg, classes)
        v = [x["t11"] for x in m.values() if x["word"] in WORDS]
        out[name] = (float(np.mean(v)) if v else float("nan"), len(v))
    return out


def cmd_b(grid: Path, saved_j: Path | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stem = lambda c, s: f"{c}__shots-2__seed-{s}"  # noqa: E731
    res, other = {}, defaultdict(list)
    for c in ("pak_ctrl", "pak_dup"):
        runs = [load_grid_run(grid, stem(c, s)) for s in SEEDS]
        for r in runs:
            assert not [n for n in r[2] if n.startswith("P") and "_S" in n], f"{c} trained on PakSign"
        res[c] = seed_mean([r[0] for r in runs])
        for s, r in zip(SEEDS, runs):
            other[c].append(other_sets(grid, stem(c, s), r[1]["class_order"]))
    loso = {}
    for k, p in enumerate(SIGNERS, 1):
        c = f"pak_loso_P{k}"
        runs = [load_grid_run(grid, stem(c, s), exclude_signer=p) for s in SEEDS]
        for r in runs:
            n_pak = len([n for n in r[2] if n.startswith("P") and "_S" in n])
            want = len([n for n, t in TEST.items() if t["signer"] != p])
            assert n_pak == want, f"{c}: {n_pak} PakSign training clips, expected {want}"
        loso[p] = seed_mean([r[0] for r in runs])
        for s, r in zip(SEEDS, runs):
            other["pak_loso"].append(other_sets(grid, stem(c, s), r[1]["class_order"]))
    loso_all = {n: v for p in SIGNERS for n, v in loso[p].items()}  # each clip from the fold that held it out

    def fold_diffs(base: str, metric: str, words=None) -> tuple[list[float], np.ndarray]:
        dl, db = cells(loso_all, metric, words=words), cells(res[base], metric, words=words)
        d = dl - db
        return [float(np.nanmean(d[i])) for i in range(len(SIGNERS))], d

    fd, dmat = fold_diffs("pak_dup", "t11")
    mean = float(np.mean(fd))
    npos, nneg = sum(x > 0 for x in fd), sum(x < 0 for x in fd)
    verdict = "HELPED" if mean > 0 and npos >= 4 else "HURT" if mean < 0 and nneg >= 4 else "NOT SHOWN"
    lo, hi = boot_ci(dmat)
    L = ["# PakSign Version B: leave one PakSign signer out", "",
         "Plan: docs/ml/PAKSIGN_TEST_PLAN.md (frozen before scoring). J + rung C, 2-shot, seeds 0-2. Each pak_loso_Pk",
         "run is used only on signer Pk (asserted: none of Pk's clips in its train_clips).", "",
         "## Primary (pre-registered decision rule)", "",
         "pak_loso minus pak_dup, 11-way top-1 on the held-out signer, per fold (points):", "",
         *[f"- {p}: {100 * x:+.1f}" for p, x in zip(SIGNERS, fd)], "",
         f"Mean of the 5 folds: **{100 * mean:+.1f} points**; folds above 0: {npos}/5. "
         f"Approximate 95% interval (two-way bootstrap): {100 * lo:+.1f} to {100 * hi:+.1f}.", "",
         f"**Decision: {verdict}** (helped = mean > 0 and at least 4 of 5 folds > 0).", "",
         "## Reported, not deciding", "", "| comparison | metric | mean of 5 folds (points) | folds > 0 |", "|---|---|---|---|"]
    for base in ("pak_dup", "pak_ctrl"):
        for m in ("t11", "top1", "top5"):
            f_, _ = fold_diffs(base, m)
            L.append(f"| pak_loso - {base} | {m} | {100 * np.mean(f_):+.1f} | {sum(x > 0 for x in f_)}/5 |")
        f_, _ = fold_diffs(base, "t11", words=sorted(CLEAR6))
        L.append(f"| pak_loso - {base} | t11, clear6 | {100 * np.mean(f_):+.1f} | {sum(x > 0 for x in f_)}/5 |")
    L += ["", "Absolute levels (cell-weighted, %):", "", "| condition | top-1 | top-5 | 11-way | share of top-1 guesses on the 11 words |",
          "|---|---|---|---|---|"]
    for name, clips in (("pak_ctrl", res["pak_ctrl"]), ("pak_dup", res["pak_dup"]), ("pak_loso (held-out signer)", loso_all)):
        L.append(f"| {name} | {fmt(np.nanmean(cells(clips, 'top1')))} | {fmt(np.nanmean(cells(clips, 'top5')))} | "
                 f"{fmt(np.nanmean(cells(clips, 't11')))} | {fmt(np.mean([v['top1_on11'] for v in clips.values()]))} |")
    L += ["", "HFAD and Hassan clips of the 11 words, 11-way top-1 (mean over runs; descriptive):", ""]
    for c, lst in other.items():
        for name in ("HFAD", "Hassan"):
            v = [d[name] for d in lst if name in d]
            if v:
                L.append(f"- {c} on {name}: {fmt(np.mean([x[0] for x in v]))} (n clips per run {v[0][1]})")
    if saved_j:
        sj = load_family(saved_j)
        L += ["", f"Reproducibility check (not a result): pak_ctrl top-1 {fmt(np.nanmean(cells(res['pak_ctrl'], 'top1')))} "
              f"vs saved J (commit 21cb5b5, fp16) {fmt(np.nanmean(cells(sj, 'top1')))}."]
    (OUT / "B.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("A")
    a.add_argument("--family", action="append", required=True, help="NAME=DIR (output of paksign_eval.py score)")
    b = sub.add_parser("B")
    b.add_argument("--grid", required=True, type=Path)
    b.add_argument("--saved-j", type=Path)
    args = ap.parse_args()
    if args.cmd == "A":
        cmd_a([(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in args.family])
    else:
        cmd_b(args.grid, args.saved_j)


if __name__ == "__main__":
    main()
