r"""Stage X scores (PSL_SENTENCE_PLAN.md, Addendum 37), from the stage-X run folders (settings.json, done.json,
decoded.jsonl / decoded_before.jsonl + decoded_after.jsonl). No torch.

    python -I scripts/psl_sent/x_score_runs.py [--runs <psl_sent_x_runs>] [--out results/psl_sent/stage_x]
        [--x1-steps 27658] [--x2-steps 3000]

Per decoded clip the run stored the rank of the reference among all 6,420 outputs and the closed answer (the best
among the words of its test set; X.2's T sets: the 44 PakSign words). top-1 = rank 1, top-5 = rank <= 5.
X.1: per run and test set top-1 / top-5 among 6,420 and closed top-1 (counts and %); the held-out signer also by how
     many training people of THAT run signed the word (0 / 1 / 2 / 3+); per arm the plain mean of the three held-out
     signers' percentages; p0 minus scratch on the held-out signer's top-1 among 6,420: >= +3 points "the ASL + ISL
     start helps a new person here", <= -3 "p0 below scratch", between "no difference" (Addendum 37, X.1).
X.2: per run T1 / T2 / T3 / W34 before and after; plain means over the 10 runs; after minus before, top-1 among 6,420:
     T2 >= +3 "carries over to a new person", T3 >= +3 "carries over for the same people" (below: "no carry-over
     shown", <= -3 "falls"); W34: a fall of 3 points or more is named; the gain on T2 and T3 as a share of the gain on
     T1 and the top-5 numbers as a description.
A missing run is named and every mean or reading that needs it is withheld. Writes <out>/RESULTS.md, <out>/results.json.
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

from rumooz_ml.psl_sent.x_data import (HELP_POINTS, HFAD_SIGNERS, PEOPLE_BINS, X1_ARMS, X1_STEPS, X2_FOLDS,  # noqa: E402
                                       X2_STEPS, X2_TESTS, X1_TESTS, HALVES, ALL, HFAD3, block, people_bin, reading,
                                       run_name)

X_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-x/psl_sent_x_runs"
OUT = "results/psl_sent/stage_x"
METRICS = ("top1_pct", "top5_pct", "closed_pct")


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def finished(d: Path, files: tuple[str, ...]) -> dict | None:
    sp = d / "settings.json"
    if not (sp.exists() and (d / "done.json").exists() and all((d / f).exists() for f in files)):
        return None
    s = json.loads(sp.read_text(encoding="utf-8"))
    return s if s.get("stage") == "X" else None


def by_test(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["test"], []).append(r)
    return out


def mean_of(vals: list, n: int):
    """Plain mean when all n values are there (none is None), else None (withheld)."""
    if len(vals) != n or any(v is None for v in vals) or not n:
        return None
    return statistics.mean(vals)


def sub(x, y):
    return None if x is None or y is None else x - y


def score(runs: Path, x1_steps: int = X1_STEPS, x2_steps: int = X2_STEPS) -> dict:
    missing, problems, found = [], [], 0
    # ---------------- X.1
    x1 = {"runs": {}, "means": {}, "readings": {}}
    for arm, held in [("p0", ALL), ("p0", HFAD3)] + [(a, s) for s in HFAD_SIGNERS for a in X1_ARMS]:
        name = run_name("x1", arm, held, x1_steps)
        s = finished(runs / name, ("decoded.jsonl",))
        if s is None:
            missing.append(name)
            x1["runs"][name] = None
            continue
        found += 1
        bt = by_test(read_rows(runs / name / "decoded.jsonl"))
        r = {"arm": arm, "held_out": held, "max_test_clips": s.get("max_test_clips"),
             "tests": {t: block(bt.get(t, [])) for t in X1_TESTS if t in bt},
             "by_training_people": {t: {lab: block([x for x in bt[t] if people_bin(int(x["n_train_people"])) == lab])
                                        for lab, _, _ in PEOPLE_BINS} for t in bt},
             "heldout_by_signer": {sg: block([x for x in bt.get("heldout", []) if x.get("signer", "unknown") == sg])
                                   for sg in sorted({x.get("signer", "unknown") for x in bt.get("heldout", [])})},
             "data": {k: (s.get("data") or {}).get(k) for k in ("own_training_clips", "own_training_words",
                                                                 "heldout_test_clips", "heldout_test_words",
                                                                 "heldout_words_by_training_people")}}
        x1["runs"][name] = r
    for arm in X1_ARMS:
        rs = [x1["runs"].get(run_name("x1", arm, h, x1_steps)) for h in HFAD_SIGNERS]
        x1["means"][arm] = {}
        for t in X1_TESTS:
            x1["means"][arm][t] = {m: mean_of([(r["tests"].get(t) or {}).get(m) if r else None for r in rs],
                                              len(HFAD_SIGNERS)) for m in METRICS}
    d = {m: sub(x1["means"]["p0"]["heldout"][m], x1["means"]["scratch"]["heldout"][m]) for m in METRICS}
    x1["readings"]["p0_minus_scratch_heldout"] = {
        "diff_top1": d["top1_pct"], "diff_top5": d["top5_pct"], "diff_closed": d["closed_pct"],
        "reading": reading(d["top1_pct"], HELP_POINTS, "the ASL + ISL start helps a new person here",
                           "p0 below scratch")}
    # ---------------- X.2
    x2 = {"runs": {}, "means": {}, "readings": {}, "share_of_t1_gain": {}}
    for fold in X2_FOLDS:
        for half in HALVES:
            name = run_name("x2", fold, half, x2_steps)
            s = finished(runs / name, ("decoded_before.jsonl", "decoded_after.jsonl"))
            if s is None:
                missing.append(name)
                x2["runs"][name] = None
                continue
            found += 1
            b = by_test(read_rows(runs / name / "decoded_before.jsonl"))
            a = by_test(read_rows(runs / name / "decoded_after.jsonl"))
            for t in X2_TESTS:
                if [r["id"] for r in b.get(t, [])] != [r["id"] for r in a.get(t, [])]:
                    problems.append(f"{name} {t}: the before and after clips differ")
            r = {"fold": fold, "half": half, "max_test_clips": s.get("max_test_clips"),
                 "before": {t: block(b.get(t, [])) for t in X2_TESTS},
                 "after": {t: block(a.get(t, [])) for t in X2_TESTS},
                 "half_top1": {w: {t: block(rows.get(t, []), "half_top1") for t in ("T1", "T2", "T3")}
                               for w, rows in (("before", b), ("after", a))},
                 "paksign_training_clips": (s.get("data") or {}).get("paksign_training_clips")}
            r["after_minus_before"] = {t: {m: sub(r["after"][t][m], r["before"][t][m]) for m in METRICS}
                                       for t in X2_TESTS}
            x2["runs"][name] = r
    rs = [x2["runs"].get(run_name("x2", f, h, x2_steps)) for f in X2_FOLDS for h in HALVES]
    n2 = len(X2_FOLDS) * len(HALVES)
    for when in ("before", "after", "after_minus_before"):
        x2["means"][when] = {t: {m: mean_of([r[when][t][m] if r else None for r in rs], n2) for m in METRICS}
                             for t in X2_TESTS}
    g = {t: x2["means"]["after_minus_before"][t]["top1_pct"] for t in X2_TESTS}
    x2["readings"]["T2"] = {"diff_top1": g["T2"], "reading": reading(
        g["T2"], HELP_POINTS, "carries over to a new person", "falls", "no carry-over shown")}
    x2["readings"]["T3"] = {"diff_top1": g["T3"], "reading": reading(
        g["T3"], HELP_POINTS, "carries over for the same people", "falls", "no carry-over shown")}
    x2["readings"]["w34_test"] = {"diff_top1": g["w34_test"], "reading": None if g["w34_test"] is None else (
        "W34 falls by 3 points or more" if g["w34_test"] <= -HELP_POINTS else "no fall of 3 points")}
    for t in ("T2", "T3"):
        x2["share_of_t1_gain"][t] = (None if g[t] is None or g["T1"] is None or g["T1"] <= 0 else g[t] / g["T1"])
    return {"plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 37", "runs_dir": str(runs), "x1_steps": x1_steps,
            "x2_steps": x2_steps, "n_runs_found_done": found, "missing_runs": missing, "problems": problems,
            "x1": x1, "x2": x2}


# ------------------------------------------------------------------ markdown
def f(x, nd=2) -> str:
    return "withheld" if x is None else f"{x:.{nd}f}"


def cnt(b: dict | None, k: str) -> str:
    if not b or not b.get("n"):
        return "-"
    return f"{b[k]}/{b['n']} = {f(b[k + '_pct'])} %"


def markdown(res: dict) -> str:
    md = ["# Stage X results (PSL_SENTENCE_PLAN.md, Addendum 37)", "",
          f"Runs folder `{res['runs_dir']}`; runs found done: {res['n_runs_found_done']} of 18.", ""]
    if res["missing_runs"]:
        md += ["**Missing runs (every mean and reading that needs them is withheld):** " +
               ", ".join(f"`{n}`" for n in res["missing_runs"]), ""]
    if res["problems"]:
        md += ["**Problems:** " + "; ".join(res["problems"]), ""]
    x1 = res["x1"]
    md += ["## X.1 the big word model (6,420 outputs)", "",
           "| run | test | top-1 among 6,420 | top-5 among 6,420 | closed top-1 |", "|---|---|---|---|---|"]
    for name, r in x1["runs"].items():
        if r is None:
            md.append(f"| {name} | missing | | | |")
            continue
        note = f" (first {r['max_test_clips']} clips per test)" if r.get("max_test_clips") else ""
        for t, b in r["tests"].items():
            md.append(f"| {name}{note} | {t} | {cnt(b, 'top1')} | {cnt(b, 'top5')} | {cnt(b, 'closed')} |")
    md += ["", "Held-out signer by training people of the word in that run:", "",
           "| run | people | top-1 among 6,420 | top-5 | closed top-1 |", "|---|---|---|---|---|"]
    for name, r in x1["runs"].items():
        if r and "heldout" in r["by_training_people"]:
            for lab, b in r["by_training_people"]["heldout"].items():
                md.append(f"| {name} | {lab} | {cnt(b, 'top1')} | {cnt(b, 'top5')} | {cnt(b, 'closed')} |")
    md += ["", "Held-out test by signer (run HFAD3 holds out all three; Addendum 38):", "",
           "| run | signer | top-1 among 6,420 | top-5 | closed top-1 |", "|---|---|---|---|---|"]
    for name, r in x1["runs"].items():
        for sg, b in ((r or {}).get("heldout_by_signer") or {}).items():
            md.append(f"| {name} | {sg} | {cnt(b, 'top1')} | {cnt(b, 'top5')} | {cnt(b, 'closed')} |")
    md += ["", "Means of the three one-signer-held-out runs per arm (plain mean of the percentages):", "",
           "| arm | test | top-1 | top-5 | closed |", "|---|---|---|---|---|"]
    for arm, tt in x1["means"].items():
        for t, m in tt.items():
            md.append(f"| {arm} | {t} | {f(m['top1_pct'])} | {f(m['top5_pct'])} | {f(m['closed_pct'])} |")
    rd = x1["readings"]["p0_minus_scratch_heldout"]
    md += ["", f"**p0 minus scratch, held-out signer, top-1 among 6,420:** {f(rd['diff_top1'])} points -> "
               f"{rd['reading'] or 'withheld'} (top-5 {f(rd['diff_top5'])}, closed {f(rd['diff_closed'])}).", ""]
    x2 = res["x2"]
    md += ["## X.2 getting used to new people (D1_ALL_seed0_8N whole + PakSign half)", "",
           "| run | test | before top-1 | after top-1 | before top-5 | after top-5 | before closed | after closed |",
           "|---|---|---|---|---|---|---|---|"]
    for name, r in x2["runs"].items():
        if r is None:
            md.append(f"| {name} | missing | | | | | | |")
            continue
        note = f" (first {r['max_test_clips']} clips per test)" if r.get("max_test_clips") else ""
        for t in X2_TESTS:
            b, a = r["before"][t], r["after"][t]
            md.append(f"| {name}{note} | {t} | {cnt(b, 'top1')} | {cnt(a, 'top1')} | {cnt(b, 'top5')} | "
                      f"{cnt(a, 'top5')} | {cnt(b, 'closed')} | {cnt(a, 'closed')} |")
    md += ["", "Means over the 10 runs (%):", "", "| test | when | top-1 | top-5 | closed |", "|---|---|---|---|---|"]
    for t in X2_TESTS:
        for when in ("before", "after", "after_minus_before"):
            m = x2["means"][when][t]
            md.append(f"| {t} | {when} | {f(m['top1_pct'])} | {f(m['top5_pct'])} | {f(m['closed_pct'])} |")
    md += ["", "**Readings (after minus before, top-1 among 6,420, mean of the 10 runs):**", ""]
    for t in ("T2", "T3", "w34_test"):
        rd = x2["readings"][t]
        md.append(f"- {t}: {f(rd['diff_top1'])} points -> {rd['reading'] or 'withheld'}")
    md.append(f"- share of the T1 gain (description): T2 {f(x2['share_of_t1_gain']['T2'], 3)}, "
              f"T3 {f(x2['share_of_t1_gain']['T3'], 3)}")
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / X_RUNS))
    ap.add_argument("--out", default=str(ROOT / OUT))
    ap.add_argument("--x1-steps", type=int, default=X1_STEPS)
    ap.add_argument("--x2-steps", type=int, default=X2_STEPS)
    a = ap.parse_args(argv)
    res = score(Path(a.runs), a.x1_steps, a.x2_steps)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print(f"wrote {out / 'RESULTS.md'} and {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
