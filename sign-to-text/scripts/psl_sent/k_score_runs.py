r"""Stage K scores (PSL_SENTENCE_PLAN.md, Addendum 20.2), from the run folders only (decoded.jsonl, settings.json,
done.json, chosen_steps.json). No torch.

    python -I scripts/psl_sent/k_score_runs.py --runs <psl_sent_k_runs> [--out <dir>]

Writes <out>/RESULTS.md and <out>/results.json (out defaults to --runs):
  - the pilot table (protocol V: validation top-1 / top-5 / best-path-exact per arm and length) and the chosen
    lengths (k_data.choose_length: best validation top-1, a tie goes to the shorter; chosen_steps.json is checked
    against it when present);
  - per arm, protocol R at the chosen length: the 5 test top-1 accuracies (seeds 0..4), mean and sample standard
    deviation (n - 1), the same for best-path-exact and top-5;
  - per arm, protocol S at the chosen length: per held-out signer and the mean;
  - the reading rule of 20.2, applied mechanically: on R "above" = mean - SD > 91.21; "at Ma'am's level" = mean >=
    89.77; else "not reached"; K1 against K0 on R: a gap (K1 mean - K0 mean) below 2 points in size is "not read as a
    difference". Protocol S is reported, not judged.
Accuracies are in percent of the run's test clips. top-1 = the sign whose one-sign label has the highest CTC score;
best-path-exact = the plain best-path reading is exactly [the sign].
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

ARMS = ("K0", "K1")
R_SEEDS = ("0", "1", "2", "3", "4")
SIGNERS = ("P1", "P2", "P3", "P4", "P5")
PILOT_STEPS = (1500, 3000, 6000)
MAAM_MEAN, MAAM_SD = 90.49, 0.72
LEVEL = round(MAAM_MEAN - MAAM_SD, 2)        # 89.77
ABOVE = round(MAAM_MEAN + MAAM_SD, 2)        # 91.21
GAP_POINTS = 2.0


def choose_length(acc_by_steps: dict) -> int:
    """k_data.choose_length (copied here so this file needs no numpy): best accuracy, a tie goes to the shorter."""
    if not acc_by_steps:
        raise ValueError("no pilot result")
    best = max(acc_by_steps.values())
    return min(int(s) for s, v in acc_by_steps.items() if v == best)


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def accuracy(rows: list[dict]) -> dict:
    """{'n', 'top1', 'top5', 'exact'} in percent (None when there is no row)."""
    n = len(rows)
    if not n:
        return {"n": 0, "top1": None, "top5": None, "exact": None, "top1_correct": 0}
    t1 = sum(1 for r in rows if r["top1"] == r["ref"])
    t5 = sum(1 for r in rows if r["ref"] in r["top5"])
    ex = sum(1 for r in rows if list(r["hyp"]) == [r["ref"]])
    return {"n": n, "top1": 100.0 * t1 / n, "top5": 100.0 * t5 / n, "exact": 100.0 * ex / n, "top1_correct": t1}


def find_runs(runs_dir: Path) -> dict:
    """name -> {'arm', 'protocol', 'fold', 'steps', 'done', 'acc'} for every folder with a settings.json of stage K."""
    out = {}
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        sp = d / "settings.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("stage") != "K":
            continue
        done = (d / "done.json").exists() and (d / "decoded.jsonl").exists()
        rows = read_rows(d / "decoded.jsonl") if done else []
        out[d.name] = {"arm": s["arm"], "protocol": s["protocol"], "fold": str(s["fold"]), "steps": int(s["steps"]),
                       "done": done, "acc": accuracy(rows), "n_test_expected": s.get("data", {}).get("test_clips"),
                       "train_seconds": s.get("train_seconds"), "smoke_model": s.get("smoke_model")}
    return out


def pilot_choice(runs: dict, pilot_steps=PILOT_STEPS) -> tuple[dict, dict, list[str]]:
    """-> (pilot table arm -> steps -> acc, chosen arm -> steps, problems). An arm is chosen only when all its pilot
    lengths are done."""
    table, chosen, problems = {}, {}, []
    for arm in ARMS:
        got = {r["steps"]: r["acc"] for r in runs.values() if r["arm"] == arm and r["protocol"] == "V" and r["done"]}
        table[arm] = {str(s): got.get(s) for s in pilot_steps}
        miss = [s for s in pilot_steps if s not in got]
        if miss:
            problems.append(f"{arm}: pilot lengths not done: {miss}")
            continue
        chosen[arm] = choose_length({s: got[s]["top1"] for s in pilot_steps})
    return table, chosen, problems


def sd(xs: list[float]) -> float | None:
    return statistics.stdev(xs) if len(xs) >= 2 else None


def reading(mean: float | None, s: float | None) -> str | None:
    if mean is None:
        return None
    if s is not None and mean - s > ABOVE:
        return "above"
    if mean >= LEVEL:
        return "at Ma'am's level"
    return "not reached"


def score(runs_dir: Path, pilot_steps=PILOT_STEPS) -> dict:
    runs = find_runs(runs_dir)
    table, chosen, problems = pilot_choice(runs, pilot_steps)
    cpath = runs_dir / "chosen_steps.json"
    saved = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else None
    if saved is not None:
        for arm, st in (saved.get("chosen") or {}).items():
            if arm in chosen and int(st) != chosen[arm]:
                problems.append(f"chosen_steps.json says {arm} {st}, the pilot rule gives {chosen[arm]}")
            chosen.setdefault(arm, int(st))
    res = {"runs_dir": str(runs_dir), "pilot": table, "pilot_steps": list(pilot_steps), "chosen_steps": chosen,
           "chosen_steps_file": saved, "R": {}, "S": {}, "rule": {}, "problems": problems,
           "constants": {"paper_mean": MAAM_MEAN, "paper_sd": MAAM_SD, "level": LEVEL, "above": ABOVE,
                         "gap_points": GAP_POINTS}}
    for arm in ARMS:
        st = chosen.get(arm)

        def pick(proto, fold):
            hits = [r for r in runs.values() if r["arm"] == arm and r["protocol"] == proto and r["fold"] == fold
                    and r["steps"] == st]
            return hits[0] if hits and hits[0]["done"] else None

        rr = {f: pick("R", f) for f in R_SEEDS}
        miss = [f for f, r in rr.items() if r is None]
        if st is not None and miss:
            problems.append(f"{arm}: protocol R runs at {st} steps not done: seeds {miss}")
        vals = {m: [rr[f]["acc"][m] for f in R_SEEDS if rr[f]] for m in ("top1", "top5", "exact")}
        res["R"][arm] = {"steps": st, "per_seed": {f: (rr[f]["acc"] if rr[f] else None) for f in R_SEEDS},
                         "n_runs": len(vals["top1"]),
                         **{m: {"mean": statistics.mean(v) if v else None, "sd": sd(v)} for m, v in vals.items()}}
        ss = {p: pick("S", p) for p in SIGNERS}
        miss = [p for p, r in ss.items() if r is None]
        if st is not None and miss:
            problems.append(f"{arm}: protocol S runs at {st} steps not done: {miss}")
        sv = {m: [ss[p]["acc"][m] for p in SIGNERS if ss[p]] for m in ("top1", "top5", "exact")}
        res["S"][arm] = {"steps": st, "per_signer": {p: (ss[p]["acc"] if ss[p] else None) for p in SIGNERS},
                         "n_runs": len(sv["top1"]),
                         **{m: {"mean": statistics.mean(v) if v else None} for m, v in sv.items()}}
        r1 = res["R"][arm]["top1"]
        complete = res["R"][arm]["n_runs"] == len(R_SEEDS)
        res["rule"][arm] = {"R_top1_mean": r1["mean"], "R_top1_sd": r1["sd"],
                            "R_mean_minus_sd": None if r1["mean"] is None or r1["sd"] is None else r1["mean"] - r1["sd"],
                            "reading": reading(r1["mean"], r1["sd"]) if complete else None,
                            "complete": complete}
    m0, m1 = res["R"]["K0"]["top1"]["mean"], res["R"]["K1"]["top1"]["mean"]
    both = res["rule"]["K0"]["complete"] and res["rule"]["K1"]["complete"]
    gap = None if m0 is None or m1 is None else m1 - m0
    res["rule"]["K1_vs_K0"] = {"gap_points": gap, "complete": both,
                               "reading": None if gap is None or not both else
                               ("not read as a difference" if abs(gap) < GAP_POINTS else
                                ("K1 above K0" if gap > 0 else "K1 below K0"))}
    return res


def f(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(res: dict) -> str:
    L = ["# Stage K, the PakSign baseline: results (PSL_SENTENCE_PLAN.md, Addendum 20.2)", "",
         f"Made by scripts/psl_sent/k_score_runs.py from the run folders in `{res['runs_dir']}`. Accuracies in percent "
         "of the test clips. top-1 / top-5: the signs whose one-sign label has the highest CTC score; exact: the "
         "plain best-path reading is exactly the sign.", ""]
    if res["problems"]:
        L += ["**Problems:**", ""] + [f"- {p}" for p in res["problems"]] + [""]
    L += ["## Choosing the length (protocol V: R0's training part minus its validation quarter, tested on the "
          "quarter)", "", "| arm | steps | validation top-1 | top-5 | exact | n |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for st in res["pilot_steps"]:
            a = res["pilot"][arm].get(str(st))
            L.append(f"| {arm} | {st} | {f(a and a['top1'])} | {f(a and a['top5'])} | {f(a and a['exact'])} | "
                     f"{a['n'] if a else '-'} |")
    L += ["", "Chosen lengths (best validation top-1, a tie goes to the shorter): " +
          ", ".join(f"{arm} {res['chosen_steps'].get(arm, '-')}" for arm in ARMS), ""]
    L += ["## Protocol R (5 random 80:20 splits, drawn within every sign)", "",
          "| arm | steps | " + " | ".join(f"seed {s} top-1" for s in R_SEEDS) +
          " | top-1 mean | top-1 SD | exact mean | exact SD | top-5 mean | top-5 SD |",
          "|---|---|" + "---|" * (len(R_SEEDS) + 6)]
    for arm in ARMS:
        r = res["R"][arm]
        L.append(f"| {arm} | {r['steps'] or '-'} | " + " | ".join(f(r["per_seed"][s] and r["per_seed"][s]["top1"])
                                                         for s in R_SEEDS) +
                 f" | {f(r['top1']['mean'])} | {f(r['top1']['sd'])} | {f(r['exact']['mean'])} | {f(r['exact']['sd'])}"
                 f" | {f(r['top5']['mean'])} | {f(r['top5']['sd'])} |")
    L += ["", "SD = sample standard deviation (n - 1) over the 5 seeds.", "",
          "## Protocol S (leave one signer out)", "",
          "| arm | steps | " + " | ".join(f"{p} top-1" for p in SIGNERS) + " | top-1 mean | exact mean | top-5 mean |",
          "|---|---|" + "---|" * (len(SIGNERS) + 3)]
    for arm in ARMS:
        s = res["S"][arm]
        L.append(f"| {arm} | {s['steps'] or '-'} | " + " | ".join(f(s["per_signer"][p] and s["per_signer"][p]["top1"])
                                                         for p in SIGNERS) +
                 f" | {f(s['top1']['mean'])} | {f(s['exact']['mean'])} | {f(s['top5']['mean'])} |")
    L += ["", "| arm | " + " | ".join(f"{p} exact" for p in SIGNERS) + " | " +
          " | ".join(f"{p} top-5" for p in SIGNERS) + " | " + " | ".join(f"{p} n" for p in SIGNERS) + " |",
          "|---|" + "---|" * (3 * len(SIGNERS))]
    for arm in ARMS:
        s = res["S"][arm]["per_signer"]
        L.append(f"| {arm} | " + " | ".join(f(s[p] and s[p]["exact"]) for p in SIGNERS) + " | " +
                 " | ".join(f(s[p] and s[p]["top5"]) for p in SIGNERS) + " | " +
                 " | ".join(str(s[p]["n"]) if s[p] else "-" for p in SIGNERS) + " |")
    c = res["constants"]
    L += ["", "## The reading rule of 20.2 (applied mechanically)", "",
          f"Paper: {c['paper_mean']} +- {c['paper_sd']}. On protocol R: \"above\" = our mean - our SD > {c['above']}; "
          f"\"at Ma'am's level\" = our mean >= {c['level']}; below {c['level']} = \"not reached\". K1 against K0: a "
          f"gap below {c['gap_points']:g} points is not read as a difference. Protocol S is reported, not judged.", "",
          "| arm | R top-1 mean | R top-1 SD | mean - SD | reading |", "|---|---|---|---|---|"]
    for arm in ARMS:
        r = res["rule"][arm]
        L.append(f"| {arm} | {f(r['R_top1_mean'])} | {f(r['R_top1_sd'])} | {f(r['R_mean_minus_sd'])} | "
                 f"{r['reading'] or 'not all 5 runs done'} |")
    g = res["rule"]["K1_vs_K0"]
    L += ["", f"K1 - K0 on R (top-1 means): {f(g['gap_points'])} points: {g['reading'] or 'not all runs done'}.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    runs_dir = Path(a.runs)
    out = Path(a.out) if a.out else runs_dir
    out.mkdir(parents=True, exist_ok=True)
    res = score(runs_dir)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown(res), encoding="utf-8")
    print(f"wrote {out / 'RESULTS.md'} and results.json; chosen {res['chosen_steps']}; "
          f"problems {len(res['problems'])}", flush=True)
    for p in res["problems"]:
        print("  " + p, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
