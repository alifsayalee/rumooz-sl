"""Hand check of stage C numbers from decoded.jsonl (independent of the scorer) and a look at the test-2 errors.
argv: runs dir of stage C."""
import collections
import json
import sys
from pathlib import Path

runs = Path(sys.argv[1])


def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


for d in sorted(p for p in runs.iterdir() if (p / "decoded.jsonl").exists()):
    rows = [json.loads(x) for x in open(d / "decoded.jsonl", encoding="utf-8")]
    out = [d.name]
    for t in ("test2", "test6", "test5"):
        rr = [r for r in rows if r["test"] == t]
        if not rr:
            continue
        e = sum(edit(r["ref"], r["hyp"]) for r in rr)
        n = sum(len(r["ref"]) for r in rr)
        ex = sum(r["hyp"] == r["ref"] for r in rr)
        out.append(f"{t}: WER {100 * e / n:.1f}%, exact {ex}/{len(rr)} = {100 * ex / len(rr):.1f}%")
    print(" | ".join(out))
    if d.name in ("C1_ALL_seed0", "C1_R1_seed0"):
        t2 = [r for r in rows if r["test"] == "test2"]
        per = collections.Counter()
        tot = collections.Counter()
        miss = collections.Counter()
        extra = collections.Counter()
        for r in t2:
            tot[r["sentence"]] += 1
            per[r["sentence"]] += r["hyp"] == r["ref"]
            if r["hyp"] != r["ref"]:
                for w in set(r["ref"]) - set(r["hyp"]):
                    miss[w] += 1
                for w in set(r["hyp"]) - set(r["ref"]):
                    extra[w] += 1
        print("   test 2 exact per sentence:", {k: f"{per[k]}/{tot[k]}" for k in sorted(tot)})
        print("   words missing in wrong answers:", miss.most_common(8))
        print("   words added in wrong answers:", extra.most_common(8))
        for r in [r for r in t2 if r["hyp"] != r["ref"]][:8]:
            print("      ref:", " | ".join(r["ref"]), " -> hyp:", " | ".join(r["hyp"]) or "(nothing)")
        t6 = [r for r in rows if r["test"] == "test6"]
        for r in t6[:5]:
            print("      test 6 ref:", " | ".join(r["ref"]), " -> hyp:", " | ".join(r["hyp"]) or "(nothing)")
        by_len = collections.defaultdict(lambda: [0, 0])
        for r in t6:
            by_len[len(r["ref"])][0] += r["hyp"] == r["ref"]
            by_len[len(r["ref"])][1] += 1
        print("   test 6 exact by number of words:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_len.items())})
