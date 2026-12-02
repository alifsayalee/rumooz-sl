r"""Score the stage-B runs (PSL_SENTENCE_PLAN.md, Addendum 7 v2, B.3 and B.5). Reads ONLY the saved run outputs and
the label files.

    python -I scripts/psl_sent/b_score_runs.py --runs <folder with B0_seed0/, B1_R1_seed0/, ...> [--out <dir>]

Reads <runs>/<run>/decoded.jsonl, settings.json, inputs.json, done.json; configs/psl_sent/cslr_glosses.csv (labels,
held-out sets), data/manifests/fesf_sentence_keywords.csv (guessed content words), data/manifests/
configs/psl_sent/fesf_cslr_twins.csv (the twin table fixed by b_make_test_lists.py before training; only the
matches marked used), configs/psl_sent/b_vocab.json. Writes <out>/results.json and <out>/RESULTS.md. R1 gets the
B.5 verdict; R2 and R3 get the same numbers with one B1 seed, marked as a check. Refuses smoke-model runs and runs whose settings or input hashes differ.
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

from rumooz_ml.metrics import EditCounts, edit_counts  # noqa: E402
from rumooz_ml.psl_sent.b_data import (DISPUTED, PLAN_NEW_WORDS, SETS, held_out, new_words, read_cslr,  # noqa: E402
                                       training_sentences)
from rumooz_ml.psl_sent.b_labels import parse_keyword_list  # noqa: E402
from rumooz_ml.psl_sent.b_scoring import (b1_beats_b0, per_sentence, read_twins, reference_lines,  # noqa: E402
                                          word_spotting)

SAME = ("steps", "batch", "max_len", "amp", "n_tokens", "n_sentences")
EXPECTED = ["B0_seed0", "B0_seed1", "B1_R1_seed0", "B1_R1_seed1", "B1_R2_seed0", "B1_R3_seed0"]


def pct(x) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def load_runs(d: Path) -> dict:
    runs = {}
    for r in sorted(d.iterdir()):
        if r.is_dir() and (r / "done.json").exists() and (r / "decoded.jsonl").exists():
            st = json.loads((r / "settings.json").read_text(encoding="utf-8"))
            rows = [json.loads(x) for x in (r / "decoded.jsonl").read_text(encoding="utf-8").splitlines() if x]
            inp = json.loads((r / "inputs.json").read_text(encoding="utf-8")) if (r / "inputs.json").exists() else {}
            runs[r.name] = {"settings": st, "rows": rows, "inputs": inp}
    return runs


def check(runs: dict) -> list[str]:
    bad = [f"{n}: smoke model" for n, r in runs.items() if r["settings"].get("smoke_model")]
    for s in SAME:
        if len({json.dumps(r["settings"].get(s)) for r in runs.values()}) > 1:
            bad.append(f"setting {s} differs between runs")
    for key in ("points", "vocab", "lists", "labels", "code"):
        if len({json.dumps(r["inputs"].get(key), sort_keys=True) for r in runs.values()}) > 1:
            bad.append(f"inputs '{key}' differ between runs")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--twins", default=str(ROOT / "configs/psl_sent/fesf_cslr_twins.csv"))
    ap.add_argument("--allow-smoke", action="store_true", help="LOCAL TESTS ONLY")
    a = ap.parse_args(argv)
    runs = load_runs(Path(a.runs))
    out = Path(a.out) if a.out else Path(a.runs)
    problems = [p for p in check(runs) if not (a.allow_smoke and p.endswith("smoke model"))]
    if problems:
        for p in problems:
            print("REFUSED:", p)
        return 2
    cs = read_cslr(ROOT)
    labels = {n: tuple(s.tokens) for n, s in cs.items()}
    for r in SETS:
        got = {w for v in new_words(cs, r).values() for w in v}
        if got != PLAN_NEW_WORDS[r]:
            raise SystemExit(f"new words of {r} {sorted(got)} differ from the plan {sorted(PLAN_NEW_WORDS[r])}")
    vocab = set(json.loads((ROOT / "configs/psl_sent/b_vocab.json").read_text(encoding="utf-8"))["tokens"])
    with open(ROOT / "data/manifests/fesf_sentence_keywords.csv", encoding="utf-8", newline="") as f:
        guessed = {f"fesf:{r['word_id']}": parse_keyword_list(r["content_lemmas"]) for r in csv.DictReader(f)}
    if not Path(a.twins).exists():
        print(f"REFUSED: twin table {a.twins} missing: it is written by b_make_test_lists.py before training")
        return 2
    twin_groups = read_twins(a.twins)                # fixed before training; only the matches marked used
    with open(a.twins, encoding="utf-8", newline="") as f:
        twins = list(csv.DictReader(f))
    res = {"runs": sorted(runs), "missing": [n for n in EXPECTED if n not in runs], "twins": twins}
    md = ["# PSL sentence model, stage B: results", "",
          "Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addendum 7 v2. Written by scripts/psl_sent/b_score_runs.py from the "
          "saved run outputs only.", "",
          f"Runs found: {len(runs)} of 6." + (f" MISSING: {', '.join(res['missing'])}." if res["missing"] else ""), ""]

    def run_rows(name, test):
        return [r for r in runs[name]["rows"] if r["test"] == test]

    def set_rows(name, rset):
        """Test-1 rows of a run for a held-out set (B0: its 'cslr' rows of those sentences)."""
        held = set(held_out(cs, rset))
        if name.startswith("B0"):
            return [r for r in run_rows(name, "cslr") if r["sentence"] in held]
        return run_rows(name, "test1") if runs[name]["settings"].get("set") == rset else []

    # ---------------------------------------------------------------- test 1 per set
    res["test1"] = {}
    for rset in SETS:
        held = held_out(cs, rset)
        main_s = [n for n in held if n not in DISPUTED]
        train = training_sentences(cs, rset)
        tl = [labels[n] for n in train]
        nw = new_words(cs, rset)
        refs = reference_lines(main_s, labels, train)
        refs_all = reference_lines(held, labels, train) if main_s != held else refs
        tab = {}
        for name in runs:
            rows = set_rows(name, rset)
            if not rows:
                continue
            ps = per_sentence(rows, labels, nw, tl)
            if main_s != held:
                ps["average_without_disputed"] = per_sentence([r for r in rows if r["sentence"] in main_s],
                                                              labels, nw, tl)["average"]
            tab[name] = ps
        res["test1"][rset] = {"held_out": held, "new_words": {str(k): v for k, v in nw.items()},
                              "reference_lines": refs, "reference_lines_all_three": refs_all,
                              "runs": {n: {str(k): {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                                           for k, v in t.items()} for n, t in tab.items()}}
        md += [f"## Test 1, {rset}: new sentences {held}" + (" (sentence 14 is disputed: reported apart, not in the average)"
                                                            if main_s != held else ""), "",
               f"New words: {', '.join(f'{k}: {v}' for k, v in nw.items())}.", "",
               "| run | " + " | ".join(f"S{n} content WER / new-word recall" for n in held)
               + " | average content WER | average new-word recall | full WER pooled | exact: average / pooled "
               "| memorised: average / pooled |",
               "|---|" + "---|" * (len(held) + 5)]
        for name, ps in tab.items():
            avg = ps.get("average_without_disputed", ps["average"])
            md.append(f"| {name} | " + " | ".join(f"{pct(ps[n]['content_wer'])} / {pct(ps[n]['new_word_recall'])}"
                                                  if n in ps else "n/a" for n in held)
                      + f" | {pct(avg['content_wer'])} | {pct(avg['new_word_recall'])} | {pct(ps['pooled']['full_wer'])} | "
                      f"{pct(avg['exact_share'])} / {pct(ps['pooled']['exact_share'])} | "
                      f"{pct(avg['memorised_share'])} / {pct(ps['pooled']['memorised_share'])} |")
        for k, v in refs.items():
            md.append(f"| reference: {k.replace('_', ' ')} ({' '.join(v['answer']) or 'nothing'}) | "
                      + " | ".join("" for _ in held) + f" | {pct(v['content_wer'])} | | | | |")
        md.append("")
        # the B.5 rule: on R1 with two seeds per arm (the verdict); on R2 / R3 the same numbers with ONE B1 seed
        b1 = [tab[n] for n in tab if n.startswith(f"B1_{rset}_")]
        b0 = [tab[n] for n in ("B0_seed0", "B0_seed1") if n in tab]
        if b1 and b0:
            if main_s != held:                        # R3: the rule on the two undisputed sentences
                b1 = [dict(t, average=t["average_without_disputed"]) for t in b1]
                b0 = [dict(t, average=t["average_without_disputed"]) for t in b0]
            rule = b1_beats_b0(b1, b0, main_s)
            per_s = {str(n): {"b1_max": max(float(t[n]["_content_frac"]) for t in b1),
                              "b0_min": min(float(t[n]["_content_frac"]) for t in b0)} for n in main_s}
            rule["per_sentence"] = per_s
            key = "rule_R1" if rset == "R1" else f"rule_numbers_{rset}"
            if rset == "R1" and not (len(b1) == 2 and len(b0) == 2):
                res["rule_R1"] = {"available": False, "numbers": rule}
                md += ["B.5 rule on R1: not available (it needs two B1 R1 seeds and two B0 seeds).", ""]
            else:
                res[key] = rule
                head = ("**B.5 rule on R1:**" if rset == "R1" else
                        f"**The rule's numbers on {rset} (one B1 seed: a check, not a verdict):**")
                md += [f"{head} per sentence (highest B1 / lowest B0 content WER): "
                       + "; ".join(f"S{n} {pct(v['b1_max'])} / {pct(v['b0_min'])}" for n, v in per_s.items())
                       + f". B1 below B0 in each sentence: {rule['both_b1_below_both_b0_in_each_sentence']}; average "
                       f"difference {rule['average_difference_points']:+.1f} points (needs at least +10)."
                       + ((" Verdict: " + ("**B1 beats B0 on new sentences.**" if rule["beats"] else
                                           "**B1 has not been shown to beat B0 on new sentences.**"))
                          if rset == "R1" else ""), ""]
        elif rset == "R1":
            res["rule_R1"] = {"available": False}
            md += ["B.5 rule on R1: not available (a B0 or B1 R1 run is missing).", ""]
    # ---------------------------------------------------------------- test 1b (twins of held-out sentences)
    md += ["## Test 1b: psl.org.pk twins of the held-out sentences (listed, no rule)", "",
           "| run | twin | sentence | repetition | output | word spotting (recall) |", "|---|---|---|---|---|---|"]
    res["test1b"] = {}
    for name in runs:
        rset = runs[name]["settings"].get("set")
        held = set(held_out(cs, rset)) if rset else {n for s in SETS for n in held_out(cs, s)}
        for r in run_rows(name, "test3"):
            no = twin_groups.get(r["group"])
            if no in held:
                ws = word_spotting([r], guessed, vocab)
                res["test1b"].setdefault(name, []).append({"id": r["id"], "sentence": no, "hyp": r["hyp"], **ws})
                md.append(f"| {name} | {r['id']} | {no} | {r['id'][-1]} | {' '.join(r['hyp']) or '(nothing)'} | "
                          f"{pct(ws['recall'])} |")
    md.append("")
    # ---------------------------------------------------------------- test 2
    md += ["## Test 2: known sentences, held-out clips (B1 doing better here is expected, not a finding)", "",
           "| run | clips | content WER | full WER | exact |", "|---|---|---|---|---|"]
    res["test2"] = {}
    for name in runs:
        if name.startswith("B0"):
            continue
        rows = run_rows(name, "test2")
        ids = {r["id"] for r in rows}
        for nm, rr in ((name, rows),) + tuple((b0, [r for r in run_rows(b0, "cslr") if r["id"] in ids])
                                              for b0 in runs if b0.startswith("B0")):
            if not rr:
                continue
            ps = per_sentence(rr, labels, {}, [])["pooled"]
            key = nm if nm == name else f"{nm} on {name}'s test-2 clips"
            res["test2"][key] = {k: v for k, v in ps.items() if not k.startswith("_")}
            md.append(f"| {key} | {ps['clips']} | {pct(ps['content_wer'])} | {pct(ps['full_wer'])} | {pct(ps['exact_share'])} |")
    md.append("")
    # ---------------------------------------------------------------- test 3
    md += ["## Test 3: psl.org.pk sentences, word spotting against the guessed content words (rough)", "",
           "| run | all clips: recall / precision | twins: recall / precision | others: recall / precision |",
           "|---|---|---|---|"]
    res["test3"] = {}
    for name in runs:
        rows = run_rows(name, "test3")
        tw = [r for r in rows if r["group"] in twin_groups]
        ot = [r for r in rows if r["group"] not in twin_groups]
        w_all, w_tw, w_ot = (word_spotting(x, guessed, vocab) for x in (rows, tw, ot))
        res["test3"][name] = {"all": w_all, "twins": w_tw, "others": w_ot}
        md.append(f"| {name} | {pct(w_all['recall'])} / {pct(w_all['precision'])} | {pct(w_tw['recall'])} / "
                  f"{pct(w_tw['precision'])} | {pct(w_ot['recall'])} / {pct(w_ot['precision'])} |")
    md.append("")
    # ---------------------------------------------------------------- tests 4 and 5
    md += ["## Test 4: HFAD real sentences (development) and test 5: second repetitions of dictionary words", "",
           "| run | test 4 WER | test 4 exact | test 5 right |", "|---|---|---|---|"]
    res["test4"], res["test5"] = {}, {}
    for name in runs:
        r4 = run_rows(name, "test4")
        c = sum((edit_counts(r["ref"], r["hyp"]) for r in r4), EditCounts())
        ex4 = sum(r["hyp"] == r["ref"] for r in r4)
        r5 = run_rows(name, "test5")
        ok5 = sum(r["hyp"] == r["ref"] for r in r5)
        res["test4"][name] = {"clips": len(r4), "wer": c.wer if c.ref_len else None, "sub_del_ins": [c.sub, c.dele, c.ins],
                              "exact": ex4}
        res["test5"][name] = {"clips": len(r5), "right": ok5, "share": ok5 / len(r5) if r5 else None}
        md.append(f"| {name} | {pct(c.wer if c.ref_len else None)} ({c.errors}/{c.ref_len}) | {ex4}/{len(r4)} | "
                  f"{pct(ok5 / len(r5) if r5 else None)} ({ok5}/{len(r5)}) |")
    md.append("")
    md += ["## Twin table (configs/psl_sent/fesf_cslr_twins.csv, matched by English words; check by hand)", "",
           "| CSLR sentence | psl.org.pk | score | used |", "|---|---|---|---|"]
    md += [f"| {t['sentence_no']} {t['cslr_english']} | {t['fesf_word_id']} {t['fesf_english']} | {t['score']} | "
           f"{t['used']} |" for t in twins]
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out / 'results.json'} and {out / 'RESULTS.md'} (twins from {a.twins})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
