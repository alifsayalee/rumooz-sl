"""Closer look at stage D answers. argv: runs dir."""
import collections
import json
import sys
from pathlib import Path

runs = Path(sys.argv[1])


def load(run):
    by = collections.defaultdict(list)
    for x in open(runs / run / "decoded.jsonl", encoding="utf-8"):
        r = json.loads(x)
        by[r["test"]].append(r)
    return by


best = load("D1_ALL_seed0_8N")
for w in ("free (at liberty)", "go", "see", "roti", "happy", "late"):
    c = collections.Counter(" | ".join(r["hyp"]) or "(nothing)" for r in best["test7"] if r["ref"] == [w])
    print(f"test7 '{w}':", c.most_common(6))
# test 8: per word right, all runs
print()
for run in ("D0_ALL_seed0_2N", "D1_ALL_seed0_2N", "D2_ALL_seed0_2N", "D0_ALL_seed0_4N", "D1_ALL_seed0_8N"):
    by = load(run)
    pw = collections.defaultdict(lambda: [0, 0])
    for r in by["test8"]:
        pw[r["ref"][0]][1] += 1
        pw[r["ref"][0]][0] += r["hyp"] == r["ref"]
    print(run, "test8 right by word:", ", ".join(f"{w} {a}/{b}" for w, (a, b) in sorted(pw.items()) if a))
    # test 2 exact per run and test 3 exact
    t2 = sum(r["hyp"] == r["ref"] for r in by["test2"])
    t3 = [r for r in by["test3"] if r.get("ref")]
    t3x = sum(r["hyp"] == r["ref"] for r in t3)
    hit = sum(len(set(r["ref"]) & set(r["hyp"])) for r in t3)
    nref = sum(len(set(r["ref"])) for r in t3)
    print(f"   test2 exact {t2}/{len(by['test2'])} | test3 exact {t3x}/{len(t3)} | test3 label words found {hit}/{nref}"
          f" | test9 by length:", end=" ")
    bl = collections.defaultdict(lambda: [0, 0])
    for r in by["test9"]:
        bl[len(r["ref"])][1] += 1
        bl[len(r["ref"])][0] += r["hyp"] == r["ref"]
    print(", ".join(f"{k} words {a}/{b}" for k, (a, b) in sorted(bl.items())))
# test 7: share of the answer being a word of another W34 word vs. a non-W34 output (best run)
w34 = {r["ref"][0] for r in best["test7"]}
wrong = [r for r in best["test7"] if r["hyp"] != r["ref"]]
one = [r for r in wrong if len(r["hyp"]) == 1]
print("\nbest run test7 wrong:", len(wrong), "| one-word wrong answers:", len(one), "| of them another test-7 word:",
      sum(r["hyp"][0] in w34 for r in one), "| empty:", sum(not r["hyp"] for r in wrong))
# word_kind split
wk = collections.defaultdict(lambda: [0, 0])
for r in best["test7"]:
    wk[r.get("word_kind")][1] += 1
    wk[r.get("word_kind")][0] += r["hyp"] == r["ref"]
print("test7 by word_kind:", dict(wk))
wk = collections.defaultdict(lambda: [0, 0])
for r in best["test8"]:
    wk[r.get("word_kind")][1] += 1
    wk[r.get("word_kind")][0] += r["hyp"] == r["ref"]
print("test8 by word_kind:", dict(wk))
