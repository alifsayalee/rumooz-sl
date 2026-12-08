r"""Stage Z, read 2 and 3 (PSL_SENTENCE_PLAN.md, Addendum 63): the stage-X runs started from a stage-Z model
against the same runs started from P0_pre, on the SAME clips. Counts only; no torch.

    .venv\Scripts\python -I scripts\analysis\psl_z_score.py [--z-runs data/raw/asl_citizen/z_runs/psl_sent_z_runs]
        [--base results/psl_sent_x_official] [--out results/psl_sent/stage_z/z_scores.json]

Per run and test set: top-1 and top-5 among all outputs and the closed top-1; the held-out HFAD people also by how
many training people of that run signed the word (1 = the dictionary signer only; 8+ = the well-covered words).
Reading (fixed in Addendum 63, top-1): 3 points or more up on a line = helps there; W34 must not fall by 3.
Also copies the starting models' checks (ASL Citizen's own test list; NOT a PSL result).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELP = 3.0
PAIRS = [("X1_z0a_HFAD3_27658", "X1_p0_HFAD3_27658"), ("X1_z0b_HFAD3_27658", "X1_p0_HFAD3_27658"),
         ("X1_z0a_ALL_27658", "X1_p0_ALL_27658"), ("X1_z0b_ALL_27658", "X1_p0_ALL_27658")]
BINS = (("no training person", 0, 0), ("dictionary signer only (1)", 1, 1), ("2 or 3 people", 2, 3),
        ("4 to 7 people", 4, 7), ("8 or more people", 8, None))


def rows_of(folder: Path) -> dict:
    out = {}
    with open(folder / "decoded.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r["test"], r["id"])] = r
    return out


def block(rows: list) -> dict:
    n = len(rows)
    t1 = sum(1 for r in rows if int(r["rank"]) == 1)
    t5 = sum(1 for r in rows if int(r["rank"]) <= 5)
    cc = sum(1 for r in rows if r.get("closed_top1") == r["ref"])
    return {"clips": n, "top1": t1, "top5": t5, "closed": cc,
            "top1_pct": round(100.0 * t1 / n, 2) if n else None, "top5_pct": round(100.0 * t5 / n, 2) if n else None}


def sets_of(rows: dict) -> dict:
    out = {}
    for (test, _), r in rows.items():
        out.setdefault(test, []).append(r)
        if test == "heldout":
            k = int(r["n_train_people"])
            for lab, lo, hi in BINS:
                if k >= lo and (hi is None or k <= hi):
                    out.setdefault("heldout: " + lab, []).append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-runs", default="data/raw/asl_citizen/z_runs/psl_sent_z_runs")
    ap.add_argument("--base", default="results/psl_sent_x_official")
    ap.add_argument("--out", default="results/psl_sent/stage_z/z_scores.json")
    a = ap.parse_args()
    zdir, bdir = ROOT / a.z_runs, ROOT / a.base
    res = {"note": "counts only; top-1 = the reference is ranked first among all outputs", "help_points": HELP,
           "starting_models": {}, "pairs": {}}
    for z in ("Z0a", "Z0b"):
        p = zdir / z / "check.json"
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))
            res["starting_models"][z] = {k: {x: v[x] for x in ("clips", "top1_correct", "top5_correct")}
                                         for k, v in c.items() if isinstance(v, dict)}
            res["starting_models"][z]["note"] = "the starting data's own held-out signers; NOT a PSL result"
    for new, base in PAIRS:
        if not (zdir / new / "decoded.jsonl").exists():
            print(f"missing: {new}")
            continue
        rn, rb = rows_of(zdir / new), rows_of(bdir / base)
        if set(rn) != set(rb):
            print(f"REFUSED: {new} and {base} did not answer the same clips "
                  f"({len(set(rn) - set(rb))} only new, {len(set(rb) - set(rn))} only base)")
            return 2
        bad = [k for k in rn if rn[k]["ref"] != rb[k]["ref"] or rn[k].get("n_train_people") != rb[k].get("n_train_people")]
        if bad:
            print(f"REFUSED: {len(bad)} clips differ in reference or training people, e.g. {bad[:3]}")
            return 2
        sn, sb = sets_of(rn), sets_of(rb)
        tab = {}
        print(f"\n{new}  against  {base}")
        print(f"  {'clips':>6}  {'base top-1':>16}  {'new top-1':>16}  {'diff':>6}  {'base top-5':>10}  {'new top-5':>10}  set")
        for name in sorted(sn, key=lambda s: (not s.startswith("heldout"), s)):
            bn, bb = block(sn[name]), block(sb[name])
            d = None if bn["top1_pct"] is None else round(bn["top1_pct"] - bb["top1_pct"], 2)
            read = None if d is None else ("up" if d >= HELP else ("down" if d <= -HELP else "no difference"))
            tab[name] = {"base": bb, "new": bn, "top1_diff_points": d, "reading": read}
            print(f"  {bn['clips']:>6}  {bb['top1']:>6} = {bb['top1_pct']:>5} %  {bn['top1']:>6} = {bn['top1_pct']:>5} %  "
                  f"{d:>+6.2f}  {bb['top5_pct']:>8} %  {bn['top5_pct']:>8} %  {name}  [{read}]")
        res["pairs"][new] = {"base": base, "sets": tab}
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
