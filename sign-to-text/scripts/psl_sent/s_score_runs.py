r"""Score stage-S runs (PSL_SENTENCE_PLAN.md, Addendum 21, S.3 and S.4). Reads ONLY saved run outputs and label /
list files. Numbers, and the reading rule of S.4 applied mechanically.

    python -I scripts/psl_sent/s_score_runs.py --runs <folder with S0_ALL_seed0_2N/, S1_ALL_seed0_2N/> \
        [--baseline results/psl_sent/stage_s/baseline_D1_ALL_seed0_8N.json] \
        [--baseline-d results/psl_sent/stage_d/results.json] [--out <dir>]

For every run found (a folder with done.json and decoded.jsonl, settings stage "S"):
  tests 10 (U, unseen sentences) and 11 (X, twins), against the draft labels:
      word error (WER, summed edit counts / label signs), sentences exactly right (clips whose answer equals the
      label), share of label signs found anywhere in the answer (per clip the multiset intersection of label and
      answer, summed, over all label signs), average answer length, average label length;
  tests 2, 5, 6 (as c_score_runs.score_run, set ALL) and 7 (as d_score_runs.score_d_tests), and the limits:
      test 2 exactly right >= 75.8 %, test 5 >= 83.3 %, test 6 WER <= 23.3 % (D.7, against C1_ALL_seed0) and
      test 7 (all words) >= 74.3 % - 5 points = 69.3 % (S.4);
  test 3 restricted to the sentences in none of T, U, X (as d_score_runs.score_test3);
  the example kinds drawn in training.
The S.4 rule on test 10 (S1 against S0): WER of S0 minus WER of S1 >= 10 points = "helps"; |difference| < 5 points
= "no difference"; anything else = "unclear". The share of signs found, read beside it with the same marks (S1
minus S0 >= 10 points = "helps"). The base line row (tests 10 and 11 of D1_ALL_seed0_8N itself) comes from
--baseline (s_eval_saved.py), the stage-D numbers of D1_ALL_seed0_8N on tests 2, 5, 6, 7 from --baseline-d.
Writes <out>/results.json and <out>/RESULTS.md. Refuses smoke-model runs unless --allow-smoke.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from b_score_runs import load_runs  # noqa: E402
from c_score_runs import IDENTICAL, pct, score_run, twin_items  # noqa: E402
from d_score_runs import kinds_summary, score_d_tests, test3_context  # noqa: E402
from rumooz_ml.metrics import EditCounts, edit_counts  # noqa: E402
from rumooz_ml.psl_sent.b_data import read_cslr  # noqa: E402

LIMITS = {"test2_exact_min": 0.758, "test5_right_min": 0.833, "test6_wer_max": 0.233, "test7_all_min": 0.743 - 0.05}
HELPS, NO_DIFF = 0.10, 0.05
D1_8N = "D1_ALL_seed0_8N"


def sentence_block(rows: list[dict]) -> dict:
    """The S.3 numbers of test-10 / test-11 rows (ref = draft label)."""
    n = len(rows)
    c = sum((edit_counts(r["ref"], r["hyp"]) for r in rows), EditCounts())
    found = sum(sum((Counter(r["ref"]) & Counter(r["hyp"])).values()) for r in rows)
    exact = sum(1 for r in rows if r["hyp"] == r["ref"])
    lab = sum(len(r["ref"]) for r in rows)
    return {"clips": n, "sentences": len({r["group"] for r in rows}),
            "wer": c.wer if c.ref_len else None, "sub_del_ins": [c.sub, c.dele, c.ins], "label_signs": c.ref_len,
            "exact": exact, "exact_share": exact / n if n else None,
            "sentences_exact_both_clips": sum(1 for g in {r["group"] for r in rows}
                                              if all(r["hyp"] == r["ref"] for r in rows if r["group"] == g)),
            "signs_found": found, "signs_found_share": found / lab if lab else None,
            "avg_answer_len": sum(len(r["hyp"]) for r in rows) / n if n else None,
            "avg_label_len": lab / n if n else None, "no_answer": sum(1 for r in rows if not r["hyp"])}


def score_s_tests(rows: list[dict]) -> dict:
    """Tests 10 and 11 of a list of decoded rows (also used by s_eval_saved.py)."""
    return {"test10": sentence_block([r for r in rows if r["test"] == "test10"]),
            "test11": sentence_block([r for r in rows if r["test"] == "test11"])}


def limits(r: dict) -> dict:
    t2, t5, t6, t7 = (r.get("test2") or {}), (r.get("test5") or {}), (r.get("test6") or {}), (r.get("test7") or {})
    v2, v5, v6 = t2.get("exact_share"), t5.get("share"), t6.get("wer")
    v7 = (t7.get("all") or {}).get("share")
    def ok(v, lim, low):
        return None if v is None else bool(v >= lim if low else v <= lim)
    out = {"test2_exact": {"value": v2, "limit": LIMITS["test2_exact_min"], "kept": ok(v2, LIMITS["test2_exact_min"], True)},
           "test5_right": {"value": v5, "limit": LIMITS["test5_right_min"], "kept": ok(v5, LIMITS["test5_right_min"], True)},
           "test6_wer": {"value": v6, "limit": LIMITS["test6_wer_max"], "kept": ok(v6, LIMITS["test6_wer_max"], False)},
           "test7_all": {"value": v7, "limit": LIMITS["test7_all_min"], "kept": ok(v7, LIMITS["test7_all_min"], True)}}
    ks = [v["kept"] for v in out.values()]
    out["all_kept"] = None if None in ks else all(ks)
    return out


def mark(better_by: float | None) -> str | None:
    """S.4: better_by = how much S1 is better than S0 (in share points, 0.10 = 10 points)."""
    if better_by is None:
        return None
    if better_by >= HELPS - 1e-12:
        return "helps"
    if abs(better_by) < NO_DIFF:
        return "no difference"
    return "unclear"


def reading(s0: dict | None, s1: dict | None) -> dict:
    if not s0 or not s1:
        return {"applied": False, "why": "needs one S0 and one S1 run"}
    w0, w1 = s0["test10"]["wer"], s1["test10"]["wer"]
    f0, f1 = s0["test10"]["signs_found_share"], s1["test10"]["signs_found_share"]
    dw = None if w0 is None or w1 is None else w0 - w1
    df = None if f0 is None or f1 is None else f1 - f0
    return {"applied": True, "test10_wer_S0": w0, "test10_wer_S1": w1, "wer_lower_in_S1_by": dw,
            "wer_mark": mark(dw), "signs_found_S0": f0, "signs_found_S1": f1, "signs_found_higher_in_S1_by": df,
            "signs_found_mark": mark(df), "S1_limits_kept": s1["limits"]["all_kept"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baseline", default=None, help="s_eval_saved.py --summary json of D1_ALL_seed0_8N")
    ap.add_argument("--baseline-d", default=None, help="stage D results.json (results/psl_sent/stage_d/results.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-smoke", action="store_true", help="LOCAL TESTS ONLY")
    a = ap.parse_args(argv)
    runs = {n: r for n, r in load_runs(Path(a.runs)).items() if r["settings"].get("stage") == "S"}
    if not runs:
        print(f"REFUSED: no finished stage-S run in {a.runs}")
        return 2
    smoke = [n for n, r in runs.items() if r["settings"].get("smoke_model")]
    if smoke and not a.allow_smoke:
        print(f"REFUSED: smoke-model runs {smoke} (add --allow-smoke for local tests)")
        return 2
    cs = read_cslr(ROOT)
    twins = twin_items(ROOT / IDENTICAL)
    ctx = test3_context()
    R = {}
    for n, r in runs.items():
        res = score_run(r, cs, twins)
        res.update(score_d_tests(r["rows"], ctx))
        res.update(score_s_tests(r["rows"]))
        res["name"] = r["settings"].get("name", n)
        res["kinds"] = kinds_summary(r["settings"].get("example_kinds") or {})
        res["sent_real_drawn"] = sum(v for k, v in (r["settings"].get("example_kinds") or {}).items()
                                     if k.startswith("sent_real"))
        res["init_sha256"] = ((r["settings"].get("init") or {}).get("sha256"))
        res["limits"] = limits(res)
        R[n] = res
    s0 = [v for v in R.values() if v["arm"] == "S0"]
    s1 = [v for v in R.values() if v["arm"] == "S1"]
    rd = reading(s0[0] if len(s0) == 1 else None, s1[0] if len(s1) == 1 else None)
    base = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
    base_d = None
    if a.baseline_d:
        bd = json.loads(Path(a.baseline_d).read_text(encoding="utf-8"))
        x = (bd.get("runs") or {}).get(D1_8N)
        base_d = x and {k: x.get(k) for k in ("test2", "test5", "test6", "test7")}
    out_json = {"runs": R, "reading_S4": rd, "limits": LIMITS,
                "baseline_D1_ALL_seed0_8N": {"tests_10_11": base, "tests_2_5_6_7_stage_d": base_d}}
    md = ["# PSL sentence model, stage S: results (numbers, S.4 rule applied mechanically)", "",
          "Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addendum 21. Written by scripts/psl_sent/s_score_runs.py from the saved "
          "run outputs only. Labels are Claude's draft glosses (unchecked) in training and test.", "",
          "## Tests 10 (U, unseen sentences) and 11 (X, twins) against the draft labels", "",
          "| run | test | clips | WER | exactly right | signs found anywhere | avg answer length | avg label length |",
          "|---|---|---|---|---|---|---|---|"]

    def row10(name, d):
        lines = []
        for t in ("test10", "test11"):
            b = d.get(t) or {}
            if not b.get("clips"):
                continue
            lines.append(f"| {name} | {t} | {b['clips']} | {pct(b['wer'])} | {b['exact']} ({pct(b['exact_share'])}) | "
                         f"{b['signs_found']}/{b['label_signs']} ({pct(b['signs_found_share'])}) | "
                         f"{b['avg_answer_len']:.2f} | {b['avg_label_len']:.2f} |")
        return lines

    if base:
        md += row10(f"base line {D1_8N}", base)
    for n, r in R.items():
        md += row10(r["name"] + (" (smoke)" if r["smoke_model"] else ""), r)
    md += ["", "## Tests 2, 5, 6, 7 and the limits (D.7 / S.4)", "",
           "| run | test 2 exact (>= 75.8 %) | test 5 right (>= 83.3 %) | test 6 WER (<= 23.3 %) | test 7 all (>= 69.3 %) "
           "| all limits kept | test 3 (other sentences) WER vs label |", "|---|---|---|---|---|---|---|"]
    if base_d:
        md.append(f"| {D1_8N} (stage D) | {pct((base_d.get('test2') or {}).get('exact_share'))} | "
                  f"{pct((base_d.get('test5') or {}).get('share'))} | {pct((base_d.get('test6') or {}).get('wer'))} | "
                  f"{pct(((base_d.get('test7') or {}).get('all') or {}).get('share'))} | | |")
    for n, r in R.items():
        L = r["limits"]

        def cell(k):
            v = L[k]
            return f"{pct(v['value'])} {'kept' if v['kept'] else ('NOT kept' if v['kept'] is False else 'n/a')}"
        t3 = r.get("test3") or {}
        md.append(f"| {r['name']} | {cell('test2_exact')} | {cell('test5_right')} | {cell('test6_wer')} | "
                  f"{cell('test7_all')} | {L['all_kept']} | {pct(t3.get('wer_against_label'))} "
                  f"({t3.get('clips_with_label')} clips) |")
    md += ["", "## S.4 reading of test 10 (S1 against S0)", ""]
    if rd["applied"]:
        md += [f"- WER: S0 {pct(rd['test10_wer_S0'])}, S1 {pct(rd['test10_wer_S1'])}; lower in S1 by "
               f"{pct(rd['wer_lower_in_S1_by'])} -> **{rd['wer_mark']}**",
               f"- signs found: S0 {pct(rd['signs_found_S0'])}, S1 {pct(rd['signs_found_S1'])}; higher in S1 by "
               f"{pct(rd['signs_found_higher_in_S1_by'])} -> **{rd['signs_found_mark']}**",
               f"- S1 keeps all limits: {rd['S1_limits_kept']}"]
    else:
        md.append(f"- not applied: {rd['why']}")
    md += ["", "## Example kinds drawn in training", "", "| run | sent_real drawn | kinds |", "|---|---|---|"]
    for n, r in R.items():
        md.append(f"| {r['name']} | {r['sent_real_drawn']} | {json.dumps(r['kinds']['counts'])} |")
    out = Path(a.out) if a.out else Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(out_json, indent=1, default=str), encoding="utf-8")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out / 'results.json'} and {out / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
