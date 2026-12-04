r"""Score stage P (PSL_SENTENCE_PLAN.md, Addendum 23) with the reading of P.3 applied mechanically. Reads ONLY saved run
outputs (and the stage-D results file); the counting is d_score_runs.py's (its functions are imported, nothing is
copied).

    python -I scripts/psl_sent/p_score_runs.py --runs <folder with P0_pre/ and P1_ALL_seed0_2N/> \
        [--stage-d results/psl_sent/stage_d/results.json] [--out <dir>]

P1_ALL_seed0_2N is scored by c_score_runs.score_run + d_score_runs.score_d_tests, exactly as d_score_runs.main scores
a stage-D run, and printed beside D1_ALL_seed0_2N and D1_ALL_seed0_8N of --stage-d (the stage-D scorer's own output
of Addendum 18) and the base line C1_ALL_seed0 found there.
P.3, as written before the run:
  - test 8 (168 clips, dictionary-only words) and test 7 (853 clips), P1 against D1_ALL_seed0_2N: a gap below 5
    points is 'no difference'; 5 points or more either way is a 'gain' or a 'loss';
  - tests 2, 5, 6 against the limits of D.7 (test 2 exact >= 80.8 - 5, test 5 right >= 88.3 - 5, test 6 word error
    <= 18.3 + 5, all in points); tests 3, 4, 9 printed only;
  - P0_pre's pre-check (held-out ASL / ISL clips) printed only, NOT a result.
Writes <out>/p_results.json and <out>/P_RESULTS.md. Refuses smoke-model runs unless --allow-smoke.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from b_score_runs import load_runs  # noqa: E402
from c_score_runs import IDENTICAL, pct, score_run, twin_items  # noqa: E402
from d_score_runs import score_d_tests, test3_context  # noqa: E402
from rumooz_ml.psl_sent.b_data import read_cslr  # noqa: E402

GAP = 5.0                                   # points (P.3)
LIMITS = {"test2": ("exact_share", 0.808, -1), "test5": ("share", 0.883, -1), "test6": ("wer", 0.183, +1)}  # D.7


def reading(p: float | None, d: float | None) -> tuple[float | None, str]:
    if p is None or d is None:
        return None, "withheld (a number is missing)"
    g = 100.0 * (p - d)
    if abs(g) < GAP:
        return round(g, 2), "no difference (gap below 5 points)"
    return round(g, 2), "GAIN" if g > 0 else "LOSS"


def limit_kept(test: str, r: dict) -> tuple[float | None, bool | None]:
    key, base, sign = LIMITS[test]
    v = (r.get(test) or {}).get(key)
    if v is None:
        return None, None
    return v, (v >= base - GAP / 100) if sign < 0 else (v <= base + GAP / 100)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--stage-d", default=str(ROOT / "results/psl_sent/stage_d/results.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-smoke", action="store_true", help="LOCAL TESTS ONLY")
    a = ap.parse_args(argv)
    runs = load_runs(Path(a.runs))
    p1 = {n: r for n, r in runs.items() if (r["settings"].get("stage_p") or {}).get("run") == "P1"}
    if len(p1) != 1:
        print(f"REFUSED: expected exactly one finished P1 run in {a.runs}, found {sorted(p1)}")
        return 2
    name, run = next(iter(p1.items()))
    if run["settings"].get("smoke_model") and not a.allow_smoke:
        print(f"REFUSED: {name} is a smoke-model run (add --allow-smoke for local tests)")
        return 2
    res = score_run(run, read_cslr(ROOT), twin_items(ROOT / IDENTICAL))
    res.update(score_d_tests(run["rows"], test3_context()))
    res["name"] = run["settings"].get("name", name)
    sd = json.loads(Path(a.stage_d).read_text(encoding="utf-8")) if Path(a.stage_d).exists() else {"runs": {}}
    d2, d8 = sd["runs"].get("D1_ALL_seed0_2N"), sd["runs"].get("D1_ALL_seed0_8N")
    pre = Path(a.runs) / "P0_pre" / "pre_check.json"
    pre = json.loads(pre.read_text(encoding="utf-8")) if pre.exists() else None

    def t7(r):
        return ((r or {}).get("test7") or {}).get("all") or {}

    def t8(r):
        return ((r or {}).get("test8_split") or {}).get("dictionary_only") or {}

    read = {"test8_dictionary_only": reading(t8(res).get("share"), t8(d2).get("share")),
            "test7_all": reading(t7(res).get("share"), t7(d2).get("share"))}
    limits = {t: dict(zip(("value", "kept"), limit_kept(t, res))) for t in LIMITS}
    md = ["# Stage P: P1_ALL_seed0_2N against D1_ALL_seed0_2N (Addendum 23, reading of P.3)", "",
          "Written by scripts/psl_sent/p_score_runs.py from saved run outputs (counting = d_score_runs.py).", "",
          "| run | steps | test 8: dictionary-only words (168) | test 7: all (853) | test 2 exact | test 5 right | "
          "test 6 WER | test 3 WER vs label | test 4 WER | test 9 WER |", "|---|---|---|---|---|---|---|---|---|---|"]

    def blk(b):
        return f"{pct(b.get('share'))} ({b.get('exact')}/{b.get('clips')})" if b and b.get("clips") else "n/a"

    def row(n, r):
        g = lambda t, k: ((r or {}).get(t) or {}).get(k)  # noqa: E731
        return (f"| {n} | {(r or {}).get('steps')} | {blk(t8(r))} | {blk(t7(r))} | {pct(g('test2', 'exact_share'))} | "
                f"{pct(g('test5', 'share'))} | {pct(g('test6', 'wer'))} | {pct(g('test3', 'wer_against_label'))} | "
                f"{pct(g('test4', 'wer'))} | {pct(g('test9', 'wer'))} |")

    md.append(row(res["name"] + (" (smoke)" if res["smoke_model"] else ""), res))
    md.append(row("D1_ALL_seed0_2N", d2))
    md.append(row("D1_ALL_seed0_8N (other reference, P.4)", d8))
    md += ["", "## Reading (P.3, mechanical)", ""]
    for k, (g, verdict) in read.items():
        md.append(f"- {k}: P1 minus D1_ALL_seed0_2N = {g} points -> {verdict}")
    for t, v in limits.items():
        md.append(f"- {t}: {pct(v['value'])} -> limit of D.7 {'kept' if v['kept'] else 'NOT kept' if v['kept'] is False else 'n/a'}")
    md += ["- tests 3, 4, 9: printed only", "", "## P0_pre pre-check (NOT a result, P.3)", ""]
    if pre:
        for lang in ("asl", "isl"):
            v = pre.get(lang) or {}
            md.append(f"- {lang}: top-1 {v.get('top1_correct')}/{v.get('clips')} ({pct(v.get('top1'))}), top-5 "
                      f"{pct(v.get('top5'))}, chance {pct(v.get('chance_top1'))}")
    else:
        md.append("- pre_check.json not found")
    out = Path(a.out) if a.out else Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "p_results.json").write_text(json.dumps({"P1": res, "reading": read, "limits": limits, "pre_check": pre,
                                                    "stage_d_file": a.stage_d}, indent=1, default=str),
                                        encoding="utf-8")
    (out / "P_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out / 'p_results.json'} and {out / 'P_RESULTS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
