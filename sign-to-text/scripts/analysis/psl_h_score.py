r"""Stage H, the reads of Addendum 66 (H.3): the stage-H runs against the stage-X base runs on the SAME clips.
Counts only; no torch.

    .venv\Scripts\python -I scripts\analysis\psl_h_score.py [--h-runs data/raw/hfad_rep7/runs/psl_sent_h_runs]
        [--base results/psl_sent_x_official] [--out results/psl_sent/stage_h/h_scores.json]

The held-out HFAD clips are grouped by how many training people the word had in the BASE run (X1_p0_HFAD3_27658):
  one (the dictionary signer only): 1,218 clips, read 1;  nobody: 906 clips;  8 or more: the well-covered words.
Read 1: H1_front_HFAD3 against the base on the 1,218 clips, 3 points or more up = more HFAD people help.
Read 2: H1_all4_HFAD3 against H1_front_HFAD3 on the 1,218 + 906 clips: 3 up = all4, 3 down or between = front.
Read 3: a fall of 3 points or more on w34_test, test5, wlpsl or paksign is named.
The ALL runs are set beside X1_p0_ALL_27658 as a description (no held-out HFAD person there).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELP = 3.0
BASE_HELD, BASE_ALL = "X1_p0_HFAD3_27658", "X1_p0_ALL_27658"
GROUPS = (("one training person in the base run (dictionary signer only)", 1, 1),
          ("no training person in the base run", 0, 0),
          ("2 to 7 in the base run", 2, 7), ("8 or more in the base run", 8, None))
OTHER_TESTS = ("w34_test", "test5", "wlpsl", "paksign")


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
    return {"clips": n, "top1": t1, "top5": t5, "top1_pct": round(100.0 * t1 / n, 2) if n else None,
            "top5_pct": round(100.0 * t5 / n, 2) if n else None}


def group_of(k: int) -> str:
    for lab, lo, hi in GROUPS:
        if k >= lo and (hi is None or k <= hi):
            return lab
    raise ValueError(k)


def sets_by_base(rows: dict, base: dict) -> dict:
    """name -> rows of `rows`; the held-out clips also by the BASE run's training people and by signer."""
    out: dict[str, list] = {}
    for key, r in rows.items():
        test = key[0]
        out.setdefault(test, []).append(r)
        if test == "heldout":
            g = group_of(int(base[key]["n_train_people"]))
            out.setdefault("heldout: " + g, []).append(r)
            out.setdefault(f"heldout: {g} | {r['signer']}", []).append(r)
            if int(base[key]["n_train_people"]) <= 1:
                out.setdefault("heldout: words that gain people (one or nobody in the base run)", []).append(r)
    return out


def compare(new: dict, old: dict, base_for_groups: dict, label_new: str, label_old: str) -> dict:
    if set(new) != set(old):
        raise SystemExit(f"REFUSED: {label_new} and {label_old} did not answer the same clips "
                         f"({len(set(new) - set(old))} only new, {len(set(old) - set(new))} only old)")
    bad = [k for k in new if new[k]["ref"] != old[k]["ref"]]
    if bad:
        raise SystemExit(f"REFUSED: {len(bad)} clips differ in reference, e.g. {bad[:3]}")
    sn, so = sets_by_base(new, base_for_groups), sets_by_base(old, base_for_groups)
    tab = {}
    print(f"\n{label_new}  against  {label_old}")
    print(f"  {'clips':>6}  {'old top-1':>16}  {'new top-1':>16}  {'diff':>7}  {'old top-5':>9}  {'new top-5':>9}  set")
    for name in sorted(sn, key=lambda s: (not s.startswith("heldout"), s)):
        bn, bo = block(sn[name]), block(so[name])
        d = round(bn["top1_pct"] - bo["top1_pct"], 2)
        read = "up" if d >= HELP else ("down" if d <= -HELP else "no difference")
        tab[name] = {"old": bo, "new": bn, "top1_diff_points": d, "reading": read}
        print(f"  {bn['clips']:>6}  {bo['top1']:>6} = {bo['top1_pct']:>5} %  {bn['top1']:>6} = {bn['top1_pct']:>5} %  "
              f"{d:>+7.2f}  {bo['top5_pct']:>7} %  {bn['top5_pct']:>7} %  {name}  [{read}]")
    return tab


def people_hist(rows: dict) -> dict:
    h: dict[int, int] = {}
    for (test, _), r in rows.items():
        if test == "heldout":
            h[int(r["n_train_people"])] = h.get(int(r["n_train_people"]), 0) + 1
    return {str(k): v for k, v in sorted(h.items())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h-runs", default="data/raw/hfad_rep7/runs/psl_sent_h_runs")
    ap.add_argument("--base", default="results/psl_sent_x_official")
    ap.add_argument("--out", default="results/psl_sent/stage_h/h_scores.json")
    ap.add_argument("--steps", type=int, default=27658)
    a = ap.parse_args()
    hdir, bdir = ROOT / a.h_runs, ROOT / a.base
    base = rows_of(bdir / BASE_HELD)
    res = {"note": "counts only; top-1 = the reference is ranked first among all 6,420 outputs; groups by the BASE "
                   "run's training people of the word", "help_points": HELP, "pairs": {}, "runs": {}, "reads": {}}
    got = {}
    for arm in ("front", "all4"):
        name = f"H1_{arm}_HFAD3_{a.steps}"
        if (hdir / name / "decoded.jsonl").exists():
            got[arm] = rows_of(hdir / name)
            hj = hdir / name / "h_run.json"
            res["runs"][name] = {"heldout_clips_by_training_people": people_hist(got[arm]),
                                 "h_run": json.loads(hj.read_text(encoding="utf-8")) if hj.exists() else None}
            res["pairs"][f"{name} vs {BASE_HELD}"] = compare(got[arm], base, base, name, BASE_HELD)
        else:
            print(f"missing: {name}")
    key1 = "heldout: " + GROUPS[0][0]
    keyg = "heldout: words that gain people (one or nobody in the base run)"
    if "front" in got:
        t = res["pairs"][f"H1_front_HFAD3_{a.steps} vs {BASE_HELD}"][key1]
        res["reads"]["read1_more_people_help"] = {"set": key1, **t}
        print(f"\nREAD 1 (front against the base, {t['new']['clips']} clips): {t['old']['top1']} -> {t['new']['top1']} "
              f"= {t['top1_diff_points']:+.2f} points -> {'more HFAD people help' if t['reading'] == 'up' else t['reading']}")
    if "front" in got and "all4" in got:
        n1, n2 = f"H1_all4_HFAD3_{a.steps}", f"H1_front_HFAD3_{a.steps}"
        tab = compare(got["all4"], got["front"], base, n1, n2)
        res["pairs"][f"{n1} vs {n2}"] = tab
        t = tab[keyg]
        arm = "all4" if t["reading"] == "up" else "front"
        res["reads"]["read2_arm"] = {"set": keyg, **t, "arm": arm}
        print(f"\nREAD 2 (all4 against front, {t['new']['clips']} clips): {t['old']['top1']} -> {t['new']['top1']} = "
              f"{t['top1_diff_points']:+.2f} points -> arm {arm}")
    falls = {}
    for arm, rows in got.items():
        tab = res["pairs"][f"H1_{arm}_HFAD3_{a.steps} vs {BASE_HELD}"]
        falls[arm] = {t: tab[t]["top1_diff_points"] for t in OTHER_TESTS if t in tab}
    res["reads"]["read3_other_tests_diff_points"] = falls
    print(f"\nREAD 3 (other tests, points against the base; a fall of {HELP} or more is named): {falls}")
    base_all = rows_of(bdir / BASE_ALL) if (bdir / BASE_ALL / "decoded.jsonl").exists() else None
    for arm in ("front", "all4"):
        name = f"H1_{arm}_ALL_{a.steps}"
        if base_all is not None and (hdir / name / "decoded.jsonl").exists():
            res["pairs"][f"{name} vs {BASE_ALL}"] = compare(rows_of(hdir / name), base_all, base, name, BASE_ALL)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, run in res["runs"].items():                       # counts only in git: no pack path of the session
        if run["h_run"]:
            run["h_run"] = {k: v for k, v in run["h_run"].items() if k not in ("h_pack",)}
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
