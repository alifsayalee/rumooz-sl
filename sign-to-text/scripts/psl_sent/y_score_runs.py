r"""Stage Y scores (PSL_SENTENCE_PLAN.md, Addendum 39 Y.4 and Addendum 41), from the stage-Y run folders (settings.json,
done.json, decoded.jsonl). No torch.

    python -I scripts/psl_sent/y_score_runs.py [--runs <psl_sent_y_runs>] [--out results/psl_sent/stage_y] [--steps 3000]

Per decoded clip the run stored the rank of the reference among the 81 outputs and the kind of its word in that run
(poor / rich / other). top-1 = rank 1, top-5 = rank <= 5.
  per run   top-1 (and top-5) on the poor words and on the rich words (counts and %)
  per arm   the plain mean of the 6 runs' percentages (2 cuts x 3 seeds)
  readings  (Y.4, fixed before any run) arm minus base, top-1 on the POOR words: >= +3 points "helps", <= -3 "hurts",
            between "no difference"; the gain as a share of (real2 minus base) when that is above 0; if real2 minus base
            is itself below 3 points "the set-up cannot tell" is said. Beside it: the rich words (a fall of 3 points or
            more is named). noise is read against path (noise minus path on the poor words, same 3 points): if path
            helps and noise is not 3 points below path, "the gain is from any variation, not from real signers" is said.
            Also the paired differences per (cut, seed) (a description).
A missing run is named and every mean, difference and reading that needs it is withheld.
Writes <out>/RESULTS.md and <out>/results.json.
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
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rumooz_ml.psl_sent.y_data import (ARMS, CUTS, HELP_POINTS, MADE_ARMS, N_RUNS, SEEDS, STEPS, cut_key,  # noqa: E402
                                       kind_blocks, reading, run_name)

Y_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-y/psl_sent_y_runs"
OUT = "results/psl_sent/stage_y"
PAIRS = [(c, s) for c in CUTS for s in SEEDS]


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def finished(d: Path) -> dict | None:
    sp = d / "settings.json"
    if not (sp.exists() and (d / "done.json").exists() and (d / "decoded.jsonl").exists()):
        return None
    s = json.loads(sp.read_text(encoding="utf-8"))
    return s if s.get("stage") == "Y" else None


def mean_of(vals: list, n: int):
    """Plain mean when all n values are there (none is None), else None (withheld)."""
    if len(vals) != n or any(v is None for v in vals) or not n:
        return None
    return statistics.mean(vals)


def sub(x, y):
    return None if x is None or y is None else x - y


def score(runs: Path, steps: int = STEPS) -> dict:
    missing, found = [], 0
    per_run = {}
    for arm in ARMS:
        for c, s in PAIRS:
            name = run_name(arm, c, s, steps)
            st = finished(runs / name)
            if st is None:
                missing.append(name)
                per_run[name] = None
                continue
            found += 1
            b = kind_blocks(read_rows(runs / name / "decoded.jsonl"))
            per_run[name] = {"arm": arm, "cut": c, "seed": s, "blocks": b, "max_test_clips": st.get("max_test_clips"),
                             "made_up_share_of_examples": st.get("made_up_share_of_examples"),
                             "training_clips": (st.get("data") or {}).get("training_clips")}

    def val(arm, c, s, kind, m="top1_pct"):
        r = per_run.get(run_name(arm, c, s, steps))
        return None if r is None else r["blocks"][kind][m]

    means = {}
    for arm in ARMS:
        means[arm] = {f"{k}_{m}": mean_of([val(arm, c, s, k, m) for c, s in PAIRS], len(PAIRS))
                      for k in ("poor", "rich") for m in ("top1_pct", "top5_pct")}
        means[arm]["runs_found"] = sum(1 for c, s in PAIRS if per_run.get(run_name(arm, c, s, steps)))
    base_p, base_r = means["base"]["poor_top1_pct"], means["base"]["rich_top1_pct"]
    ceiling = sub(means["real2"]["poor_top1_pct"], base_p)
    can_tell = None if ceiling is None else ceiling >= HELP_POINTS
    vs_base = {}
    for arm in ARMS:
        if arm == "base":
            continue
        dp = sub(means[arm]["poor_top1_pct"], base_p)
        dr = sub(means[arm]["rich_top1_pct"], base_r)
        share = None if dp is None or ceiling is None or ceiling <= 0 else dp / ceiling
        vs_base[arm] = {"diff_poor_top1": dp, "reading": reading(dp), "diff_rich_top1": dr,
                        "rich": None if dr is None else ("rich words fall by 3 points or more" if dr <= -HELP_POINTS
                                                         else "no fall of 3 points on the rich words"),
                        "share_of_real2_gain": None if arm == "real2" else share,
                        "paired_diff_poor_top1": {cut_key(c, s): sub(val(arm, c, s, "poor"), val("base", c, s, "poor"))
                                                  for c, s in PAIRS}}
    dnp = sub(means["noise"]["poor_top1_pct"], means["path"]["poor_top1_pct"])
    path_reading = vs_base["path"]["reading"]
    note = None
    if dnp is not None and path_reading is not None:
        if path_reading == "helps" and dnp > -HELP_POINTS:
            note = "the gain is from any variation, not from real signers"
        elif path_reading == "helps":
            note = "real differences between people beat random ones of the same size"
        else:
            note = "path does not help, so noise against path says nothing about real signers"
    noise_vs_path = {"diff_poor_top1": dnp, "reading": reading(dnp, up="noise above path", down="path above noise"),
                     "note": note,
                     "paired_diff_poor_top1": {cut_key(c, s): sub(val("noise", c, s, "poor"), val("path", c, s, "poor"))
                                               for c, s in PAIRS}}
    return {"plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 39 Y.4 and Addendum 41", "runs_dir": str(runs),
            "steps": steps, "n_runs": N_RUNS, "n_runs_found_done": found, "missing_runs": missing,
            "runs": per_run, "means": means,
            "ceiling": {"real2_minus_base_poor_top1": ceiling, "can_tell": can_tell,
                        "note": None if can_tell is None else (None if can_tell else
                                                               "real2 minus base is below 3 points: the set-up cannot tell")},
            "vs_base": vs_base, "noise_vs_path": noise_vs_path,
            "passing_arms": [a for a in MADE_ARMS if vs_base[a]["reading"] == "helps"]}


# ------------------------------------------------------------------ markdown
def f(x, nd=2) -> str:
    return "withheld" if x is None else f"{x:.{nd}f}"


def cnt(b: dict | None) -> str:
    if not b or not b.get("n"):
        return "-"
    return f"{b['top1']}/{b['n']} = {f(b['top1_pct'])} %"


def markdown(res: dict) -> str:
    md = ["# Stage Y results (PSL_SENTENCE_PLAN.md, Addendum 41)", "",
          f"Runs folder `{res['runs_dir']}`; runs found done: {res['n_runs_found_done']} of {res['n_runs']} "
          f"({res['steps']} steps).", ""]
    if res["missing_runs"]:
        md += ["**Missing runs (every mean, difference and reading that needs them is withheld):** " +
               ", ".join(f"`{n}`" for n in res["missing_runs"]), ""]
    md += ["## Per run (top-1 among the 81 outputs, 8 test signers)", "",
           "| run | poor words | rich words | made-up share of examples |", "|---|---|---|---|"]
    for name, r in res["runs"].items():
        if r is None:
            md.append(f"| {name} | missing | | |")
            continue
        note = f" (first {r['max_test_clips']} clips per kind)" if r.get("max_test_clips") else ""
        ms = r.get("made_up_share_of_examples")
        md.append(f"| {name}{note} | {cnt(r['blocks']['poor'])} | {cnt(r['blocks']['rich'])} | "
                  f"{'-' if ms is None else f'{ms:.3f}'} |")
    md += ["", "## Per arm (plain mean of the 6 runs, %)", "",
           "| arm | runs | poor top-1 | poor top-5 | rich top-1 | rich top-5 |", "|---|---|---|---|---|---|"]
    for arm, m in res["means"].items():
        md.append(f"| {arm} | {m['runs_found']} | {f(m['poor_top1_pct'])} | {f(m['poor_top5_pct'])} | "
                  f"{f(m['rich_top1_pct'])} | {f(m['rich_top5_pct'])} |")
    ce = res["ceiling"]
    md += ["", f"**Ceiling, real2 minus base on the poor words:** {f(ce['real2_minus_base_poor_top1'])} points"
               + (f" ({ce['note']})" if ce.get("note") else ""), "",
           "## Readings (Y.4: arm minus base, top-1 on the poor words, mean of the 6 runs; 3 points)", "",
           "| arm | minus base (poor) | reading | share of real2's gain | minus base (rich) | rich words |",
           "|---|---|---|---|---|---|"]
    for arm, v in res["vs_base"].items():
        md.append(f"| {arm} | {f(v['diff_poor_top1'])} | {v['reading'] or 'withheld'} | "
                  f"{f(v['share_of_real2_gain'], 3) if arm != 'real2' else '-'} | {f(v['diff_rich_top1'])} | "
                  f"{v['rich'] or 'withheld'} |")
    nv = res["noise_vs_path"]
    md += ["", f"**noise minus path (poor words):** {f(nv['diff_poor_top1'])} points -> {nv['reading'] or 'withheld'}"
               + (f"; {nv['note']}" if nv.get("note") else ""), "",
           "Paired differences per (cut, seed), poor words, top-1 points (a description):", "",
           "| comparison | " + " | ".join(cut_key(c, s) for c, s in PAIRS) + " |",
           "|---|" + "---|" * len(PAIRS)]
    for arm, v in res["vs_base"].items():
        md.append(f"| {arm} - base | " + " | ".join(f(v["paired_diff_poor_top1"][cut_key(c, s)], 1)
                                                    for c, s in PAIRS) + " |")
    md.append("| noise - path | " + " | ".join(f(nv["paired_diff_poor_top1"][cut_key(c, s)], 1) for c, s in PAIRS)
              + " |")
    md += ["", f"Arms that pass (3 points or more above base): {res['passing_arms'] or 'none'}"
               + ("" if not res["missing_runs"] else " (with runs missing, an arm whose mean is withheld cannot pass)"), ""]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / Y_RUNS))
    ap.add_argument("--out", default=str(ROOT / OUT))
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args(argv)
    res = score(Path(a.runs), a.steps)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print(f"wrote {out / 'RESULTS.md'} and {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
