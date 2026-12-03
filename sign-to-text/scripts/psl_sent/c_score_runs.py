r"""Score stage-C runs (PSL_SENTENCE_PLAN.md, Addendum 12, C.4). Reads ONLY the saved run outputs and the label files.
Numbers only: no verdict rule.

    python -I scripts/psl_sent/c_score_runs.py --runs <folder with C1_R1_seed0/, C1_ALL_seed0/, ...> \
        [--baseline results/psl_sent/stage_b/results.json] [--out <dir>]

For every run found (a folder with done.json and decoded.jsonl; arms B0, B1, C1; sets R1 to R3 and ALL):
  test 1 (held-out sentences; none for set ALL): per sentence content WER, new-word recall, exact share,
         memorised share (b_scoring, as stage B), their plain average (R3: also without the disputed sentence 14)
         and the recall of the SHARED words (content words of the held-out label that also occur in a training
         label, `what` / `you` left out: where a gain from real pieces could show, C.4); arm B0 runs are scored on
         the held-out sentences of each set;
  test 2 exact share and content WER (pooled); test 4 WER; test 5 share right, on all items and without the
  items whose video has an identical twin under another word (configs/psl_sent/b_identical_videos.csv, groups
  with same_lemma 0: plan Addendum 8); test 6 WER, exact share and no-answer count.
With --baseline (stage B's results.json) the stage-B numbers of the same sets are printed next to them.
Writes <out>/results.json and <out>/RESULTS.md (default <out> = --runs). Refuses smoke-model runs unless
--allow-smoke; different inputs between runs are printed as notes.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from b_score_runs import load_runs  # noqa: E402
from rumooz_ml.metrics import EditCounts, edit_counts  # noqa: E402
from rumooz_ml.psl_sent.b_data import DISPUTED, SETS, held_out, new_words, read_cslr, training_sentences  # noqa: E402
from rumooz_ml.psl_sent.b_labels import is_cslr_only  # noqa: E402
from rumooz_ml.psl_sent.b_scoring import content, per_sentence  # noqa: E402

IDENTICAL = "configs/psl_sent/b_identical_videos.csv"
NOT_SHARED = {"what", "you"}


def pct(x) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def strip(d: dict) -> dict:
    return {k: (strip(v) if isinstance(v, dict) else v) for k, v in d.items() if not str(k).startswith("_")}


def twin_items(path: Path) -> set[str]:
    """Video groups (dictionary video ids, without '#r<k>') that have an identical twin under ANOTHER word."""
    out = set()
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("same_lemma", "")).strip() == "0":
                out |= {v.strip() for v in r["videos"].split("|") if v.strip()}
    return out


def shared_words(cs, rset: str) -> dict[int, list[str]]:
    train = {t for n in training_sentences(cs, rset) for t in cs[n].tokens}
    out = {}
    for n in held_out(cs, rset):
        lab = list(cs[n].tokens)
        body, _ = content(lab, [])
        out[n] = sorted({t for t in body if t in train and t not in NOT_SHARED and not is_cslr_only(t)})
    return out


def test1(rows, cs, rset) -> dict:
    labels = {n: tuple(s.tokens) for n, s in cs.items()}
    held = held_out(cs, rset)
    main_s = [n for n in held if n not in DISPUTED]
    tl = [labels[n] for n in training_sentences(cs, rset)]
    ps = per_sentence(rows, labels, new_words(cs, rset), tl)
    out = {"set": rset, "held_out": held, "sentences": {str(n): strip(ps[n]) for n in held if n in ps},
           "average": strip(ps["average"]), "pooled": strip(ps["pooled"])}
    if main_s != held:
        out["average_without_disputed"] = strip(per_sentence([r for r in rows if r["sentence"] in main_s], labels,
                                                             new_words(cs, rset), tl)["average"])
    sw = shared_words(cs, rset)
    rec = {}
    for n in held:
        rr = [r for r in rows if r["sentence"] == n]
        tot = len(sw[n]) * len(rr)
        found = sum(1 for r in rr for w in sw[n] if w in r["hyp"])
        rec[str(n)] = {"words": sw[n], "recall": found / tot if tot else None}
    out["shared_word_recall"] = rec
    return out


def score_run(run: dict, cs, twins: set[str]) -> dict:
    st, rows = run["settings"], run["rows"]
    labels = {n: tuple(s.tokens) for n, s in cs.items()}
    by = {}
    for r in rows:
        by.setdefault(r["test"], []).append(r)
    res = {"arm": st.get("arm"), "set": st.get("set"), "seed": st.get("seed"), "steps": st.get("steps"),
           "n_sentences": st.get("n_sentences"), "smoke_model": bool(st.get("smoke_model")),
           "example_kinds": st.get("example_kinds"), "decoded_per_test": {k: len(v) for k, v in sorted(by.items())}}
    if st.get("arm") == "B0":
        res["test1"] = None
        res["test1_by_set"] = {rs: test1([r for r in by.get("cslr", []) if r["sentence"] in held_out(cs, rs)], cs, rs)
                               for rs in SETS}
    elif st.get("set") in SETS:
        res["test1"] = test1(by.get("test1", []), cs, st["set"])
    else:
        res["test1"] = None                                   # set ALL: nothing held out
    t2 = by.get("test2", [])
    res["test2"] = strip(per_sentence(t2, labels, {}, [])["pooled"]) if t2 else None
    r4 = by.get("test4", [])
    c4 = sum((edit_counts(r["ref"], r["hyp"]) for r in r4), EditCounts())
    res["test4"] = {"clips": len(r4), "wer": c4.wer if c4.ref_len else None, "exact": sum(r["hyp"] == r["ref"] for r in r4)}
    r5 = by.get("test5", [])
    r5b = [r for r in r5 if r["id"].split("#")[0] not in twins]
    ok5, ok5b = sum(r["hyp"] == r["ref"] for r in r5), sum(r["hyp"] == r["ref"] for r in r5b)
    res["test5"] = {"clips": len(r5), "right": ok5, "share": ok5 / len(r5) if r5 else None,
                    "clips_without_twins": len(r5b), "right_without_twins": ok5b,
                    "share_without_twins": ok5b / len(r5b) if r5b else None,
                    "left_out": sorted(r["id"] for r in r5 if r not in r5b)}
    r6 = by.get("test6", [])
    c6 = sum((edit_counts(r["ref"], r["hyp"]) for r in r6), EditCounts())
    ex6 = sum(r["hyp"] == r["ref"] for r in r6)
    res["test6"] = {"sequences": len(r6), "wer": c6.wer if c6.ref_len else None, "sub_del_ins": [c6.sub, c6.dele, c6.ins],
                    "exact": ex6, "exact_share": ex6 / len(r6) if r6 else None,
                    "no_answer": sum(1 for r in r6 if not r["hyp"])}
    return res


def notes(runs: dict) -> list[str]:
    out = []
    for key in ("points", "vocab", "lists", "labels", "pieces", "code"):
        vals = {json.dumps(r["inputs"].get(key), sort_keys=True) for r in runs.values()}
        if len(vals) > 1:
            out.append(f"inputs '{key}' differ between runs")
    for s in ("batch", "max_len", "amp", "n_tokens", "n_sentences"):
        if len({json.dumps(r["settings"].get(s)) for r in runs.values()}) > 1:
            out.append(f"setting {s} differs between runs")
    return out


def avg_of(t1: dict) -> dict:
    return t1.get("average_without_disputed", t1["average"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baseline", default=None, help="stage B results.json (results/psl_sent/stage_b/results.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-smoke", action="store_true", help="LOCAL TESTS ONLY")
    a = ap.parse_args(argv)
    runs = load_runs(Path(a.runs))
    if not runs:
        print(f"REFUSED: no finished run in {a.runs}")
        return 2
    smoke = [n for n, r in runs.items() if r["settings"].get("smoke_model")]
    if smoke and not a.allow_smoke:
        print(f"REFUSED: smoke-model runs {smoke} (add --allow-smoke for local tests)")
        return 2
    cs = read_cslr(ROOT)
    twins = twin_items(ROOT / IDENTICAL)
    base = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
    res = {"runs": {n: score_run(r, cs, twins) for n, r in runs.items()}, "notes": notes(runs),
           "baseline": str(a.baseline) if a.baseline else None}
    R = res["runs"]
    md = ["# PSL sentence model, stage C: results (numbers only)", "",
          "Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addendum 12. Written by scripts/psl_sent/c_score_runs.py from the saved "
          "run outputs only.", ""]
    md += [f"Note: {x}." for x in res["notes"]] + ([""] if res["notes"] else [])
    md += ["## All tests", "",
           "| run | arm | set | seed | steps | test 1 avg content WER | test 1 avg new-word recall | test 1 avg exact "
           "| test 1 avg memorised | test 2 exact | test 2 content WER | test 5 right: all / without twins "
           "| test 6 WER | test 6 exact | test 4 WER |", "|---|" + "---|" * 14]
    for n, r in R.items():
        t1 = r["test1"]
        av = avg_of(t1) if t1 else {}
        t2, t5, t6 = r["test2"] or {}, r["test5"], r["test6"]
        md.append(f"| {n}{' (smoke)' if r['smoke_model'] else ''} | {r['arm']} | {r['set'] or '-'} | {r['seed']} | "
                  f"{r['steps']} | {pct(av.get('content_wer'))} | {pct(av.get('new_word_recall'))} | "
                  f"{pct(av.get('exact_share'))} | {pct(av.get('memorised_share'))} | {pct(t2.get('exact_share'))} | "
                  f"{pct(t2.get('content_wer'))} | {pct(t5['share'])} ({t5['right']}/{t5['clips']}) / "
                  f"{pct(t5['share_without_twins'])} ({t5['right_without_twins']}/{t5['clips_without_twins']}) | "
                  f"{pct(t6['wer'])} | {pct(t6['exact_share'])} ({t6['exact']}/{t6['sequences']}) | "
                  f"{pct(r['test4']['wer'])} |")
    md += ["", "Test 1 averages are plain averages over the held-out sentences (R3: without the disputed sentence 14). "
           "Test 5 without twins leaves out: " + ", ".join(next((r["test5"]["left_out"] for r in R.values()
                                                                if r["test5"]["left_out"]), [])) + ".", ""]
    # ---------------------------------------------------------------- test 1 per set, per sentence
    for rs in SETS:
        entries = [(n, r["test1"]) for n, r in R.items() if r["test1"] and r["test1"]["set"] == rs]
        entries += [(f"{n} (B0)", r["test1_by_set"][rs]) for n, r in R.items() if r.get("test1_by_set")]
        if not entries:
            continue
        held = held_out(cs, rs)
        sw = shared_words(cs, rs)
        md += [f"## Test 1, {rs}: held-out sentences {held}", "",
               "Per sentence: content WER / new-word recall / exact / memorised; shared words: "
               + "; ".join(f"S{k}: {', '.join(v) or 'none'}" for k, v in sw.items()) + ".", "",
               "| run | " + " | ".join(f"S{k}" for k in held) + " | " + " | ".join(f"S{k} shared-word recall" for k in held)
               + " |", "|---|" + "---|" * (2 * len(held))]
        for n, t1 in entries:
            cells = []
            for k in held:
                s = t1["sentences"].get(str(k))
                cells.append("n/a" if not s else f"{pct(s['content_wer'])} / {pct(s['new_word_recall'])} / "
                                                 f"{pct(s['exact_share'])} / {pct(s['memorised_share'])}")
            cells += [pct(t1["shared_word_recall"][str(k)]["recall"]) for k in held]
            md.append(f"| {n} | " + " | ".join(cells) + " |")
        if base and rs in base.get("test1", {}):
            for bn, bt in base["test1"][rs]["runs"].items():
                cells = [f"{pct(bt[str(k)]['content_wer'])} / {pct(bt[str(k)]['new_word_recall'])} / "
                         f"{pct(bt[str(k)]['exact_share'])} / {pct(bt[str(k)]['memorised_share'])}"
                         if str(k) in bt else "n/a" for k in held]
                md.append(f"| stage B: {bn} | " + " | ".join(cells) + " | " + " | ".join("" for _ in held) + " |")
        md.append("")
    # ---------------------------------------------------------------- stage B next to it
    if base:
        md += ["## Stage B on the same sets (from the baseline file)", "",
               "| stage B run | test 1 avg content WER | test 1 avg new-word recall | test 2 exact | test 2 content WER "
               "| test 5 right | test 4 WER |", "|---|---|---|---|---|---|---|"]
        sets_here = {r["set"] for r in R.values() if r["set"]}
        for bn in sorted(base.get("test5", {})):
            bset = next((s for s in SETS if f"_{s}_" in bn), None)
            if bn.startswith("B1") and bset not in sets_here:
                continue
            t1s = [(s, base["test1"][s]["runs"][bn]) for s in SETS if bn in base.get("test1", {}).get(s, {}).get("runs", {})
                   and (bset == s or (bset is None and s in sets_here))]
            for s, t in t1s or [(None, None)]:
                av = (t.get("average_without_disputed") or t["average"]) if t else {}
                t2 = base.get("test2", {}).get(bn, {})
                md.append(f"| {bn}{f' on {s}' if s and bn.startswith('B0') else ''} | {pct(av.get('content_wer'))} | "
                          f"{pct(av.get('new_word_recall'))} | {pct(t2.get('exact_share'))} | "
                          f"{pct(t2.get('content_wer'))} | {pct(base['test5'][bn]['share'])} | "
                          f"{pct(base.get('test4', {}).get(bn, {}).get('wer'))} |")
        md += ["", "Set ALL has no stage-B run. Test 6 for the stage-B models: scripts/psl_sent/c_eval_saved.py.", ""]
    # ---------------------------------------------------------------- example kinds
    md += ["## Example kinds drawn in training", "", "| run | kinds |", "|---|---|"]
    md += [f"| {n} | {json.dumps(r['example_kinds'])} |" for n, r in R.items()]
    out = Path(a.out) if a.out else Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out / 'results.json'} and {out / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
