r"""Compare two downloads of the person205 grid file by file (plan docs/ml/HFAD_REP_PLAN.md, Addendum 2).

    .venv\Scripts\python -I scripts\analysis\rep_compare_runs.py <grid A> <grid B> [--out <file.md>]

For every *__logits.npy of grid A: is the same file in grid B bit-identical, and if not, the largest absolute
difference and the share of clips whose top-1 class is the same. Also compares the *__pred.csv clip order and each
run JSON's data_hash, git_commit and env. No metric against the true labels is computed here: this is a
reproducibility check, not a score. If the logits are not all identical, the kernels' own aggregate.md tables are
printed one after the other (top-1 / top-5 as the grid itself wrote them).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def clip_names(p: Path) -> list[str]:
    with open(p, encoding="utf-8", newline="") as f:
        return [r["npz"] for r in csv.DictReader(f)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out")
    args = ap.parse_args()
    A, B = Path(args.a), Path(args.b)
    L = [f"# person205 grid: run-to-run comparison", "", f"A = `{A}`", f"B = `{B}`", ""]

    files = sorted(p.name for p in A.glob("*__logits.npy"))
    missing = [n for n in files if not (B / n).is_file()]
    extra = sorted(p.name for p in B.glob("*__logits.npy") if p.name not in set(files))
    same = diff = 0
    worst, worst_name, top1_same, top1_n, order_diff = 0.0, "", 0, 0, []
    per_arm: dict[str, list[float]] = {}
    for n in files:
        if n in missing:
            continue
        a, b = np.load(A / n, allow_pickle=False), np.load(B / n, allow_pickle=False)
        pa, pb = A / n.replace("__logits.npy", "__pred.csv"), B / n.replace("__logits.npy", "__pred.csv")
        if a.shape != b.shape or clip_names(pa) != clip_names(pb):
            order_diff.append(n)
            continue
        if np.array_equal(a, b):
            same += 1
            d = 0.0
        else:
            diff += 1
            d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
        if d > worst:
            worst, worst_name = d, n
        top1_same += int((a.argmax(1) == b.argmax(1)).sum())
        top1_n += len(a)
        per_arm.setdefault(n.split("__")[0], []).append(d)
    L += [f"- logits files in A: {len(files)}; missing in B: {len(missing)}; only in B: {len(extra)}",
          f"- bit-identical: {same}; different: {diff}; shape or clip order differs: {len(order_diff)}",
          f"- largest absolute logit difference: {worst:.6g}" + (f" (`{worst_name}`)" if worst_name else ""),
          f"- clips with the same top-1 class in A and B: {top1_same} of {top1_n}"
          + (f" ({100 * top1_same / top1_n:.2f}%)" if top1_n else ""), ""]
    L += ["| arm | files | largest difference |", "|---|---|---|"]
    L += [f"| {arm} | {len(v)} | {max(v):.6g} |" for arm, v in sorted(per_arm.items())]
    L.append("")

    keys = ("data_hash", "git_commit", "env")
    seen: dict[str, set[str]] = {k: set() for k in keys}
    for tag, G in (("A", A), ("B", B)):
        for p in sorted(G.glob("*__seed-?.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            for k in keys:
                seen[k].add(f"{tag}: {json.dumps(rec.get(k), sort_keys=True)}")
    for k in keys:
        L += [f"- {k}:"] + [f"  - {v}" for v in sorted(seen[k])]
    L.append("")

    if diff or missing or extra or order_diff:
        for tag, G in (("A", A), ("B", B)):
            agg = G / "aggregate.md"
            L += [f"## The grid's own aggregate table, {tag}", "", agg.read_text(encoding="utf-8") if agg.is_file()
                  else "(no aggregate.md)", ""]
    text = "\n".join(L)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
