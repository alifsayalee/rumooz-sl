r"""Score stage-D runs (PSL_SENTENCE_PLAN.md, Addenda 15 and 16). Reads ONLY saved run outputs and label / list
files. Numbers only: no verdict rule.

    python -I scripts/psl_sent/d_score_runs.py --runs <folder with D1_ALL_seed0_8N/, ...> \
        [--baseline <d_eval_saved.py summary json of C1_ALL_seed0>] \
        [--baseline-c results/psl_sent/stage_c/results.json] [--out <dir>]

For every run found (a folder with done.json and decoded.jsonl):
  test 7  exactly right (the answer is exactly the word's one output): all words, shared-output words, own-output
          words; per test signer;
  test 8  exactly right (WLPSL words with exactly one entry), or 'dropped' when the run says so;
  test 9  word error (WER) and exactly right;
  test 3  as stage B scored it (b_scoring.word_spotting against data/manifests/fesf_sentence_keywords.csv, all /
          twins / others, configs/psl_sent/fesf_cslr_twins.csv) and, for Addendum 16, the WER against each clip's
          label (clips with a label);
  tests 2, 4, 5, 6 exactly as c_score_runs.score_run computes them (set ALL);
  the example kinds drawn in training (and the share varied strongly).
The base line row: the C1_ALL_seed0 numbers of --baseline (tests 3, 7, 8, 9, from d_eval_saved.py) and of
--baseline-c (tests 2, 4, 5, 6, stage C). Writes <out>/results.json and <out>/RESULTS.md. Refuses smoke-model runs
unless --allow-smoke.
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
from c_score_runs import IDENTICAL, pct, score_run, twin_items  # noqa: E402
from rumooz_ml.metrics import EditCounts, edit_counts  # noqa: E402
from rumooz_ml.psl_sent.b_data import read_cslr  # noqa: E402
from rumooz_ml.psl_sent.b_labels import parse_keyword_list  # noqa: E402
from rumooz_ml.psl_sent.b_scoring import read_twins, word_spotting  # noqa: E402

KEYWORDS = "data/manifests/fesf_sentence_keywords.csv"
TWINS = "configs/psl_sent/fesf_cslr_twins.csv"


def _share(a, b):
    return a / b if b else None


def exact_block(rows: list[dict]) -> dict:
    n = len(rows)
    ok = sum(1 for r in rows if r["hyp"] == r["ref"])
    return {"clips": n, "exact": ok, "share": _share(ok, n), "no_answer": sum(1 for r in rows if not r["hyp"])}


def test3_context() -> tuple[dict, set, dict]:
    vocab = set(json.loads((ROOT / "configs/psl_sent/b_vocab.json").read_text(encoding="utf-8"))["tokens"])
    with open(ROOT / KEYWORDS, encoding="utf-8", newline="") as f:
        guessed = {f"fesf:{r['word_id']}": parse_keyword_list(r["content_lemmas"]) for r in csv.DictReader(f)}
    twins = read_twins(ROOT / TWINS) if (ROOT / TWINS).exists() else {}
    return guessed, vocab, twins


def score_test3(rows: list[dict], ctx) -> dict:
    guessed, vocab, twins = ctx
    tw = [r for r in rows if r["group"] in twins]
    ot = [r for r in rows if r["group"] not in twins]
    lab = [r for r in rows if r.get("ref")]
    c = sum((edit_counts(r["ref"], r["hyp"]) for r in lab), EditCounts())
    return {"clips": len(rows), "word_spotting": {"all": word_spotting(rows, guessed, vocab),
                                                  "twins": word_spotting(tw, guessed, vocab),
                                                  "others": word_spotting(ot, guessed, vocab)},
            "clips_with_label": len(lab), "wer_against_label": c.wer if c.ref_len else None,
            "sub_del_ins": [c.sub, c.dele, c.ins], "label_words": c.ref_len,
            "exact_against_label": sum(1 for r in lab if r["hyp"] == r["ref"])}


_OTHER: set | None = None


def other_people_tokens() -> set:
    """Outputs trained from people other than the dictionary signer: the W34 tokens of configs/psl_sent/d_words.csv
    and the CSLR label tokens."""
    global _OTHER
    if _OTHER is None:
        p = ROOT / "configs/psl_sent/d_words.csv"
        w = list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
        _OTHER = {r["token"] for r in w if r["source_set"] == "w34"}
        _OTHER |= {t for s in read_cslr(ROOT).values() for t in s.tokens}
    return _OTHER


def score_d_tests(rows: list[dict], ctx=None) -> dict:
    """Tests 3, 7, 8, 9 of a list of decoded rows (also used by d_eval_saved.py)."""
    by = {}
    for r in rows:
        by.setdefault(r["test"], []).append(r)
    t7 = by.get("test7", [])
    per_signer = {}
    for r in t7:
        per_signer.setdefault(r.get("signer"), []).append(r)
    r9 = by.get("test9", [])
    c9 = sum((edit_counts(r["ref"], r["hyp"]) for r in r9), EditCounts())
    out = {"test7": {"all": exact_block(t7), "shared": exact_block([r for r in t7 if r.get("word_kind") == "shared"]),
                     "own": exact_block([r for r in t7 if r.get("word_kind") == "own"]),
                     "words": len({r["group"] for r in t7}),
                     "per_signer": {str(k): exact_block(v) for k, v in sorted(per_signer.items(), key=lambda x: str(x[0]))}},
           "test8": exact_block(by.get("test8", [])),
           # WLPSL words whose output is ALSO trained from other people (a W34 word or a CSLR label word)
           "test8_split": {"also_w34_or_real_label_word": exact_block([r for r in by.get("test8", [])
                                                                       if r["ref"][0] in other_people_tokens()]),
                           "dictionary_only": exact_block([r for r in by.get("test8", [])
                                                           if r["ref"][0] not in other_people_tokens()])},
           "test9": {"sequences": len(r9), "wer": c9.wer if c9.ref_len else None, "sub_del_ins": [c9.sub, c9.dele, c9.ins],
                     "ref_words": c9.ref_len, "exact": sum(1 for r in r9 if r["hyp"] == r["ref"]),
                     "exact_share": _share(sum(1 for r in r9 if r["hyp"] == r["ref"]), len(r9))}}
    if "test3" in by:
        out["test3"] = score_test3(by["test3"], ctx or test3_context())
    return out


def kinds_summary(kinds: dict) -> dict:
    n = sum(kinds.values()) or 1
    strong = sum(v for k, v in kinds.items() if k.endswith("+strong"))
    stitched = sum(v for k, v in kinds.items() if not k.startswith("real"))
    return {"counts": kinds, "share_real_kinds": sum(v for k, v in kinds.items() if k.startswith("real")) / n,
            "share_strong_of_stitched": strong / stitched if stitched else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baseline", default=None, help="d_eval_saved.py --summary json of C1_ALL_seed0")
    ap.add_argument("--baseline-c", default=None, help="stage C results.json (results/psl_sent/stage_c/results.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-smoke", action="store_true", help="LOCAL TESTS ONLY")
    a = ap.parse_args(argv)
    runs = {n: r for n, r in load_runs(Path(a.runs)).items() if r["settings"].get("stage") == "D"}
    if not runs:
        print(f"REFUSED: no finished stage-D run in {a.runs}")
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
        res["name"] = r["settings"].get("name", n)
        res["test8_dropped"] = bool(r["settings"].get("test8_dropped"))
        res["kinds"] = kinds_summary(r["settings"].get("example_kinds") or {})
        res["diagnostics"] = (r["settings"].get("data") or {}).get("diagnostics_first_examples")
        R[n] = res
    base = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
    base_c = None
    if a.baseline_c:
        bc = json.loads(Path(a.baseline_c).read_text(encoding="utf-8"))
        base_c = (bc.get("runs") or {}).get("C1_ALL_seed0")
    out_json = {"runs": R, "baseline_C1_ALL_seed0": {"tests_3_7_8_9": base, "tests_2_4_5_6": base_c and {
        k: base_c.get(k) for k in ("test2", "test4", "test5", "test6")}}}
    md = ["# PSL sentence model, stage D: results (numbers only)", "",
          "Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addenda 15 and 16. Written by scripts/psl_sent/d_score_runs.py from the "
          "saved run outputs only.", "",
          "## New signers (tests 7, 8, 9) and the psl.org.pk sentences (test 3)", "",
          "| run | arm | steps | test 7 exact: all | shared-output words | own-output words | test 8 exact: all words | test 8: dictionary-only words "
          "| test 9 WER | test 9 exact | test 3 WER vs label | test 3 spotting recall / precision |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def blk(b):
        return f"{pct(b['share'])} ({b['exact']}/{b['clips']})" if b and b.get("clips") else "n/a"

    def row7(name, arm, steps, d):
        t7, t8, t9, t3 = d.get("test7", {}), d.get("test8"), d.get("test9", {}), d.get("test3") or {}
        sp = (t3.get("word_spotting") or {}).get("all") or {}
        return (f"| {name} | {arm} | {steps} | {blk(t7.get('all'))} | {blk(t7.get('shared'))} | {blk(t7.get('own'))} | "
                f"{blk(t8) if not d.get('test8_dropped') else 'dropped'} | "
                f"{blk((d.get('test8_split') or {}).get('dictionary_only'))} | {pct(t9.get('wer'))} | "
                f"{pct(t9.get('exact_share'))} ({t9.get('exact')}/{t9.get('sequences')}) | "
                f"{pct(t3.get('wer_against_label'))} ({t3.get('clips_with_label')} clips) | "
                f"{pct(sp.get('recall'))} / {pct(sp.get('precision'))} |")

    for n, r in R.items():
        md.append(row7(r["name"] + (" (smoke)" if r["smoke_model"] else ""), r["arm"], r["steps"], r))
    if base:
        md.append(row7("base line C1_ALL_seed0", "C1", 27658, base))
    md += ["", "## Tests 2, 4, 5, 6 (as stage C, set ALL)", "",
           "| run | test 2 exact | test 2 content WER | test 5 right | test 6 WER | test 6 exact | test 4 WER |",
           "|---|---|---|---|---|---|---|"]

    def row2(name, r):
        t2, t5, t6, t4 = r.get("test2") or {}, r.get("test5") or {}, r.get("test6") or {}, r.get("test4") or {}
        return (f"| {name} | {pct(t2.get('exact_share'))} | {pct(t2.get('content_wer'))} | {pct(t5.get('share'))} "
                f"({t5.get('right')}/{t5.get('clips')}) | {pct(t6.get('wer'))} | {pct(t6.get('exact_share'))} | "
                f"{pct(t4.get('wer'))} |")

    for n, r in R.items():
        md.append(row2(r["name"], r))
    if base_c:
        md.append(row2("base line C1_ALL_seed0 (stage C)", base_c))
    md += ["", "## Test 7 per test signer (exactly right)", "", "| run | " + " | ".join(
        sorted({s for r in R.values() for s in r["test7"]["per_signer"]})) + " |"]
    sig = sorted({s for r in R.values() for s in r["test7"]["per_signer"]})
    md.append("|---|" + "---|" * len(sig))
    for n, r in R.items():
        md.append(f"| {r['name']} | " + " | ".join(blk(r["test7"]["per_signer"].get(s)) for s in sig) + " |")
    md += ["", "## Example kinds drawn in training", "", "| run | share of real kinds | share varied strongly (of the "
           "other kinds) | kinds |", "|---|---|---|---|"]
    for n, r in R.items():
        k = r["kinds"]
        md.append(f"| {r['name']} | {pct(k['share_real_kinds'])} | {pct(k['share_strong_of_stitched'])} | "
                  f"{json.dumps(k['counts'])} |")
    out = Path(a.out) if a.out else Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(out_json, indent=1, default=str), encoding="utf-8")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out / 'results.json'} and {out / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
