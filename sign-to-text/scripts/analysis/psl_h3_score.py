r"""Stage H, part 3: the reads of Addendum 70. Counts only; no torch.

    .venv\Scripts\python -I scripts\analysis\psl_h3_score.py [--runs data/raw/hfad_rep7/runs_h3/psl_sent_h3_runs]
        [--d-results results/psl_sent/stage_d/results.json] [--out results/psl_sent/stage_h/h3_scores.json]

Test 4 = the 30 labelled HFAD sentence clips of hfad_m1, person205 and person255 (never trained as people in these
runs). Per run: signs wrong (word error against the label), signs of the label found in the answer (in any place),
clips exactly right, average answer length; the same per held-out person, per sentence, and for the two halves of
arm w5s5 (the five sentences it trains from other people, the five it does not).
Marks (stage S): a difference of 10 points or more in signs wrong = a difference, below 5 = none, between = unclear.
Read 1: the level of H3_w5.  Read 2: H3_w5 against H3_w1.  Read 3: H3_w5s10 against H3_w5.
Read 4: H3_w5s5 against H3_w5 on the 15 clips of the sentences H3_w5s5 does not train.
Read 5: tests 2, 5 and 7 of each run (a description).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rumooz_ml.psl_sent.scoring import wer  # noqa: E402

ARMS = ("w1", "w5", "w5s5", "w5s10")
DIFF, SAME = 10.0, 5.0


def rows_of(folder: Path) -> list[dict]:
    with open(folder / "decoded.jsonl", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def found(ref: list, hyp: list) -> int:
    """How many signs of the label are in the answer, in any place (each answer sign counts once)."""
    c = Counter(hyp)
    n = 0
    for t in ref:
        if c[t] > 0:
            c[t] -= 1
            n += 1
    return n


def block(rows: list[dict]) -> dict:
    refs, hyps = [list(r["ref"]) for r in rows], [list(r["hyp"]) for r in rows]
    e = wer(refs, hyps)
    signs = sum(len(r) for r in refs)
    f = sum(found(r, h) for r, h in zip(refs, hyps))
    return {"clips": len(rows), "signs": signs, "errors": int(e.errors),
            "signs_wrong_pct": round(100.0 * e.errors / e.ref_len, 2) if e.ref_len else None,
            "signs_found": f, "signs_found_pct": round(100.0 * f / signs, 2) if signs else None,
            "exactly_right": sum(1 for r, h in zip(refs, hyps) if r == h),
            "answer_length": round(sum(len(h) for h in hyps) / len(hyps), 2) if hyps else None}


def single(rows: list[dict]) -> dict:
    n = len(rows)
    ok = sum(1 for r in rows if list(r["hyp"]) == list(r["ref"]))
    return {"clips": n, "exactly_right": ok, "pct": round(100.0 * ok / n, 2) if n else None}


def mark(d: float) -> str:
    return "a difference" if abs(d) >= DIFF else ("no difference" if abs(d) < SAME else "unclear")


def gloss(r: dict) -> str:
    return r["id"].split("/", 1)[1][len("pk-hfad-1_"):]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="data/raw/hfad_rep7/runs_h3/psl_sent_h3_runs")
    ap.add_argument("--d-results", default="results/psl_sent/stage_d/results.json")
    ap.add_argument("--out", default="results/psl_sent/stage_h/h3_scores.json")
    ap.add_argument("--steps", type=int, default=55316)
    a = ap.parse_args()
    rdir = ROOT / a.runs
    res = {"note": "counts only; test 4 = 30 labelled HFAD sentence clips of three people never trained in these "
                   "runs; signs wrong = word error against the label", "marks": {"difference": DIFF, "none_below": SAME},
           "runs": {}, "reads": {}, "stage_d_reference": {}}
    t4, missing = {}, []
    for arm in ARMS:
        name = f"H3_{arm}_HFAD3_{a.steps}"
        if not (rdir / name / "decoded.jsonl").exists():
            missing.append(name)
            continue
        rows = rows_of(rdir / name)
        hj = rdir / name / "h3_run.json"
        hr = json.loads(hj.read_text(encoding="utf-8")) if hj.exists() else {}
        x = sorted((r for r in rows if r["test"] == "test4"), key=lambda r: r["id"])
        t4[arm] = x
        people = sorted({r["id"].split("/")[0] for r in x})
        trained = set(hr.get("h_sentences_trained") or {})
        out = {"test4": block(x), "test4_people": people,
               "test4_per_person": {p: block([r for r in x if r["id"].startswith(p + "/")]) for p in people},
               "test4_per_sentence": {g: block([r for r in x if gloss(r) == g]) for g in sorted({gloss(r) for r in x})},
               "sentences_trained_from_other_people": sorted(trained),
               "test2_content": None,
               "test5": single([r for r in rows if r["test"] == "test5"]),
               "test7": single([r for r in rows if r["test"] == "test7"]),
               "test2_exact": single([r for r in rows if r["test"] == "test2"]),
               "added": {k: hr.get(k) for k in ("people", "h_word_clips", "h_sentence_clips", "b_held_word_clips",
                                                "words_without_clip_before", "real_sentences_in_training")}}
        if trained:
            out["test4_trained_sentences"] = block([r for r in x if gloss(r) in trained])
            out["test4_other_sentences"] = block([r for r in x if gloss(r) not in trained])
        res["runs"][name] = out
        b = out["test4"]
        print(f"{name}: test 4 {b['clips']} clips, {b['signs']} signs | wrong {b['errors']} = {b['signs_wrong_pct']} % | "
              f"found {b['signs_found']} = {b['signs_found_pct']} % | exactly right {b['exactly_right']} | answer "
              f"length {b['answer_length']} | test 7 {out['test7']['exactly_right']}/{out['test7']['clips']} = "
              f"{out['test7']['pct']} % | test 5 {out['test5']['exactly_right']}/{out['test5']['clips']} | test 2 "
              f"{out['test2_exact']['exactly_right']}/{out['test2_exact']['clips']}")
        for p, pb in out["test4_per_person"].items():
            print(f"    {p}: wrong {pb['signs_wrong_pct']} %, found {pb['signs_found']}/{pb['signs']}, exactly right "
                  f"{pb['exactly_right']}/{pb['clips']}")
    if missing:
        print("missing:", missing)
    res["missing"] = missing

    def pair(new: str, old: str, keep=None) -> dict | None:
        if new not in t4 or old not in t4:
            return None
        rn = [r for r in t4[new] if keep is None or keep(r)]
        ro = [r for r in t4[old] if keep is None or keep(r)]
        if [r["id"] for r in rn] != [r["id"] for r in ro]:
            raise SystemExit(f"REFUSED: {new} and {old} did not answer the same test-4 clips")
        bn, bo = block(rn), block(ro)
        d = round(bn["signs_wrong_pct"] - bo["signs_wrong_pct"], 2)
        return {"new": new, "old": old, "new_block": bn, "old_block": bo, "signs_wrong_diff_points": d,
                "signs_found_diff_points": round(bn["signs_found_pct"] - bo["signs_found_pct"], 2), "reading": mark(d)}

    if "w5" in t4:
        res["reads"]["read1_level_w5"] = res["runs"][f"H3_w5_HFAD3_{a.steps}"]["test4"]
    r2, r3 = pair("w5", "w1"), pair("w5s10", "w5")
    if r2:
        res["reads"]["read2_signers_w5_against_w1"] = r2
        print(f"\nREAD 2 (five people against one): signs wrong {r2['old_block']['signs_wrong_pct']} % -> "
              f"{r2['new_block']['signs_wrong_pct']} % = {r2['signs_wrong_diff_points']:+.2f} points: {r2['reading']}")
    if r3:
        res["reads"]["read3_same_sentences_from_other_people"] = r3
        print(f"READ 3 (the ten sentences from other people in training): {r3['old_block']['signs_wrong_pct']} % -> "
              f"{r3['new_block']['signs_wrong_pct']} % = {r3['signs_wrong_diff_points']:+.2f} points: {r3['reading']}")
    name5 = f"H3_w5s5_HFAD3_{a.steps}"
    if name5 in res["runs"] and "w5" in t4:
        tr = set(res["runs"][name5]["sentences_trained_from_other_people"])
        r4 = pair("w5s5", "w5", keep=lambda r: gloss(r) not in tr)
        r4b = pair("w5s5", "w5", keep=lambda r: gloss(r) in tr)
        res["reads"]["read4_carry_to_untrained_sentences"] = r4
        res["reads"]["read4_beside_trained_sentences"] = r4b
        print(f"READ 4 (five sentences NOT trained in w5s5, {r4['new_block']['clips']} clips): "
              f"{r4['old_block']['signs_wrong_pct']} % -> {r4['new_block']['signs_wrong_pct']} % = "
              f"{r4['signs_wrong_diff_points']:+.2f} points: {r4['reading']}; the five trained: "
              f"{r4b['old_block']['signs_wrong_pct']} % -> {r4b['new_block']['signs_wrong_pct']} %")
    dp = ROOT / a.d_results
    if dp.exists():
        d = json.loads(dp.read_text(encoding="utf-8"))["runs"]
        for n in ("D1_ALL_seed0_2N", "D0_ALL_seed0_4N", "D1_ALL_seed0_8N"):
            if n in d:
                res["stage_d_reference"][n] = {"test4_signs_wrong_pct": round(100 * d[n]["test4"]["wer"], 2),
                                               "test4_exactly_right": d[n]["test4"]["exact"],
                                               "test7_pct": round(100 * d[n]["test7"]["all"]["share"], 2)}
        print("\nstage D (the test people's own words were in training; other lengths):", res["stage_d_reference"])
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
