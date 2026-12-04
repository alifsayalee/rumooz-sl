r"""Stage W scores (PSL_SENTENCE_PLAN.md, Addendum 31), from the run folders only (settings.json, decoded.jsonl,
done.json) and, for W.2, stage K's results.json. No torch.

    python -I scripts/psl_sent/w_score_runs.py --runs <psl_sent_w_runs> [--out <dir>] [--steps 3000] \
        [--k-results results/psl_sent/stage_k/results.json]

Writes <out>/RESULTS.md, <out>/results.json and <out>/curve.csv (out defaults to --runs):
  W.1 (the signer curve; read as a description, no pass mark):
    - per arm, top-1 on the 853 test clips against n: for n = 1, 2, 4, 8 the three orders, their mean, min and max;
      for n = 16, 26 the one run;
    - per arm, top-1 against the number of the run's training signers who signed THAT word, bins 0, 1, 2, 3-4, 5-8,
      9+ (clips and correct per bin), pooled over all 14 runs of the arm, and for the n = 26 run alone;
    - curve.csv: arm, n, order_seed, correct, clips (one line per finished run).
  W.2: the five held-out-signer top-1 accuracies and their mean beside stage K's K1 (protocol S, 3,000 steps), the
    difference, and the rule of W.2: 3 points or more up = more PSL word data from other people helps a new signer.
A missing run is named; a reading that needs it (a mean over orders, a pooled table, the W.2 mean and rule) is withheld.
top-1 = the output whose one-sign label has the highest CTC score (decoded.jsonl "top1"), right when it equals "ref".
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent.w_data import (BINS, CURVE_ARMS, CURVE_NS, CURVE_RUNS, N_TEST_CLIPS, PLUS_FOLDS,  # noqa: E402
                                       STEPS, bin_of, run_name)

K_RESULTS = "results/psl_sent/stage_k/results.json"
RULE_POINTS = 3.0


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_runs(runs_dir: Path) -> dict:
    """name -> {'settings', 'done', 'rows'} for every folder with a stage-W settings.json."""
    out = {}
    if not runs_dir.exists():
        return out
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        sp = d / "settings.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("stage") != "W":
            continue
        done = (d / "done.json").exists() and (d / "decoded.jsonl").exists()
        out[d.name] = {"settings": s, "done": done, "rows": read_rows(d / "decoded.jsonl") if done else []}
    return out


def top1(rows: list[dict]) -> dict:
    n = len(rows)
    c = sum(1 for r in rows if r["top1"] == r["ref"])
    c5 = sum(1 for r in rows if r["ref"] in r["top5"])
    return {"clips": n, "correct": c, "top1": 100.0 * c / n if n else None,
            "top5_correct": c5, "top5": 100.0 * c5 / n if n else None}


def bins_of(rows: list[dict]) -> dict:
    """bin label -> {'clips', 'correct', 'top1'} over rows with n_train_signers."""
    out = {lab: {"clips": 0, "correct": 0} for lab, _, _ in BINS}
    for r in rows:
        b = out[bin_of(int(r["n_train_signers"]))]
        b["clips"] += 1
        b["correct"] += int(r["top1"] == r["ref"])
    for b in out.values():
        b["top1"] = 100.0 * b["correct"] / b["clips"] if b["clips"] else None
    return out


def score_curve(runs: dict, steps: int) -> tuple[dict, list[str], list[list]]:
    res, problems, csv_rows = {}, [], []
    for arm in CURVE_ARMS:
        per = {}
        missing = []
        for n, o in CURVE_RUNS:
            name = run_name("curve", arm, str(n), str(o), steps)
            r = runs.get(name)
            if not r or not r["done"]:
                missing.append(name)
                per[f"{n}:{o}"] = None
                continue
            acc = top1(r["rows"])
            if acc["clips"] != N_TEST_CLIPS:
                problems.append(f"{name}: {acc['clips']} test clips decoded, expected {N_TEST_CLIPS}")
            per[f"{n}:{o}"] = dict(acc, name=name, bins=bins_of(r["rows"]))
            csv_rows.append([arm, n, o, acc["correct"], acc["clips"]])
        table = {}
        for n in CURVE_NS:
            orders = [o for nn, o in CURVE_RUNS if nn == n]
            vals = {str(o): (per[f"{n}:{o}"]["top1"] if per[f"{n}:{o}"] else None) for o in orders}
            got = [v for v in vals.values() if v is not None]
            complete = len(got) == len(orders)
            table[str(n)] = {"orders": vals, "complete": complete,
                             "mean": statistics.mean(got) if complete else None,
                             "min": min(got) if complete else None, "max": max(got) if complete else None}
        all_rows = [x for k, v in per.items() if v for x in runs[v["name"]]["rows"]]
        pooled = bins_of(all_rows) if not missing else None
        n26 = per.get("26:0")
        res[arm] = {"runs": {k: ({kk: vv for kk, vv in v.items() if kk != "bins"} if v else None)
                             for k, v in per.items()},
                    "table": table, "missing": missing,
                    "bins_pooled": pooled, "bins_pooled_withheld": bool(missing),
                    "bins_n26": n26["bins"] if n26 else None}
        if missing:
            problems.append(f"W.1 {arm}: runs not done: {missing}")
    return res, problems, csv_rows


def score_plus(runs: dict, steps: int, k_results: Path | None) -> tuple[dict, list[str]]:
    problems = []
    per, missing = {}, []
    for f in PLUS_FOLDS:
        name = run_name("paksign_plus", "K1", "S", f, steps)
        r = runs.get(name)
        if not r or not r["done"]:
            missing.append(name)
            per[f] = None
            continue
        acc = top1(r["rows"])
        exp = (r["settings"].get("data") or {}).get("test_clips")
        if exp is not None and acc["clips"] != exp:
            problems.append(f"{name}: {acc['clips']} test clips decoded, expected {exp}")
        per[f] = dict(acc, name=name, other_source_share=r["settings"].get("other_source_share_of_examples"))
    complete = not missing
    mean = statistics.mean(per[f]["top1"] for f in PLUS_FOLDS) if complete else None
    mean5 = statistics.mean(per[f]["top5"] for f in PLUS_FOLDS) if complete else None
    k1 = None
    if k_results is not None and k_results.exists():
        kr = json.loads(k_results.read_text(encoding="utf-8"))
        s = (kr.get("S") or {}).get("K1") or {}
        ps = s.get("per_signer") or {}
        if all(ps.get(f) for f in PLUS_FOLDS):
            k1 = {"steps": s.get("steps"), "per_signer": {f: ps[f]["top1"] for f in PLUS_FOLDS},
                  "correct": {f: ps[f].get("top1_correct") for f in PLUS_FOLDS},
                  "clips": {f: ps[f].get("n") for f in PLUS_FOLDS}, "mean": s["top1"]["mean"],
                  "file": str(k_results)}
            if k1["steps"] != steps:
                problems.append(f"stage K's K1 is at {k1['steps']} steps, these runs at {steps}")
    if k1 is None:
        problems.append(f"stage K's results ({k_results}) not found or incomplete: the comparison with K1 is withheld")
    if missing:
        problems.append(f"W.2: runs not done: {missing}")
    diff = mean - k1["mean"] if (mean is not None and k1) else None
    if diff is None:
        reading = None
    elif diff >= RULE_POINTS:
        reading = "helps: 3 points or more up (more PSL word data from other people helps a new signer)"
    elif diff <= -RULE_POINTS:
        reading = "not shown to help: 3 points or more DOWN"
    else:
        reading = "not shown to help: less than 3 points up (and less than 3 down)"
    return {"per_fold": per, "missing": missing, "complete": complete, "mean": mean, "top5_mean": mean5, "K1": k1,
            "difference_points": diff, "rule_points": RULE_POINTS, "reading": reading}, problems


def score(runs_dir: Path, steps: int = STEPS, k_results: Path | None = None) -> tuple[dict, list[list]]:
    runs = find_runs(runs_dir)
    cur, p1, csv_rows = score_curve(runs, steps)
    plus, p2 = score_plus(runs, steps, k_results)
    return {"runs_dir": str(runs_dir), "steps": steps, "curve": cur, "paksign_plus": plus, "problems": p1 + p2,
            "bins": [b[0] for b in BINS], "found_runs": sorted(runs)}, csv_rows


def f(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(res: dict) -> str:
    L = ["# Stage W: results (PSL_SENTENCE_PLAN.md, Addendum 31)", "",
         f"Made by scripts/psl_sent/w_score_runs.py from the run folders in `{res['runs_dir']}` ({res['steps']} steps). "
         "Accuracies in percent of the test clips; top-1 = the output whose one-sign label has the highest CTC score.",
         ""]
    if res["problems"]:
        L += ["**Problems / withheld:**", ""] + [f"- {p}" for p in res["problems"]] + [""]
    L += ["## W.1 The signer curve (853 clips of the 8 test signers, 79 words; 81 outputs)", "",
          "Read as a description; no pass mark.", ""]
    for arm, c in res["curve"].items():
        L += [f"### arm {arm}: top-1 against n", "", "| n | order 0 | order 1 | order 2 | mean | min | max |",
              "|---|---|---|---|---|---|---|"]
        for n, t in c["table"].items():
            o = t["orders"]
            L.append(f"| {n} | {f(o.get('0'))} | {f(o.get('1'))} | {f(o.get('2'))} | "
                     f"{f(t['mean']) if len(o) > 1 else '-'} | {f(t['min']) if len(o) > 1 else '-'} | "
                     f"{f(t['max']) if len(o) > 1 else '-'} |")
        L += [""]
        for title, bins, withheld in (("pooled over the 14 runs", c["bins_pooled"], c["bins_pooled_withheld"]),
                                      ("the n = 26 run alone", c["bins_n26"], c["bins_n26"] is None)):
            L += [f"Top-1 against the number of the run's training signers who signed that word, {title}:", ""]
            if withheld or bins is None:
                L += ["withheld (runs missing: " + ", ".join(c["missing"]) + ")", ""]
                continue
            L += ["| signers of the word | clips | correct | top-1 |", "|---|---|---|---|"]
            for lab in res["bins"]:
                b = bins[lab]
                L.append(f"| {lab} | {b['clips']} | {b['correct']} | {f(b['top1'])} |")
            L += [""]
    p = res["paksign_plus"]
    L += ["## W.2 PakSign, unseen signer, with the rest of our PSL word data (protocol S)", "",
          "| run | " + " | ".join(PLUS_FOLDS) + " | mean |", "|---|" + "---|" * (len(PLUS_FOLDS) + 1)]
    L.append("| W.2 (K1 + other sources) | " + " | ".join(
        (f"{f(p['per_fold'][x]['top1'])} ({p['per_fold'][x]['correct']}/{p['per_fold'][x]['clips']})"
         if p["per_fold"][x] else "missing") for x in PLUS_FOLDS) + f" | {f(p['mean'])} |")
    k1 = p["K1"]
    if k1:
        L.append("| stage K, K1 | " + " | ".join(f(k1["per_signer"][x]) for x in PLUS_FOLDS) + f" | {f(k1['mean'])} |")
    L += ["", f"Top-5 mean: {f(p['top5_mean'])}. Share of training examples from other sources per run: " +
          ", ".join(f"{x} {f(p['per_fold'][x]['other_source_share'], 3) if p['per_fold'][x] else '-'}"
                    for x in PLUS_FOLDS) + ".", "",
          f"Difference (W.2 mean - K1 mean): {f(p['difference_points'])} points. Rule of W.2: 3 points or more up = "
          f"more PSL word data from other people helps a new signer. Reading: {p['reading'] or 'withheld'}.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--k-results", default=str(ROOT / K_RESULTS))
    a = ap.parse_args(argv)
    runs_dir = Path(a.runs)
    out = Path(a.out) if a.out else runs_dir
    out.mkdir(parents=True, exist_ok=True)
    res, csv_rows = score(runs_dir, a.steps, Path(a.k_results) if a.k_results else None)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown(res), encoding="utf-8")
    with open(out / "curve.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("arm,n,order_seed,correct,clips\n")
        for r in csv_rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    print(f"wrote {out / 'RESULTS.md'}, results.json, curve.csv; problems {len(res['problems'])}", flush=True)
    for pr in res["problems"]:
        print("  " + pr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
