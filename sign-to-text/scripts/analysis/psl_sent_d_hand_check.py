"""Independent hand check of stage D numbers from decoded.jsonl (own counting, not the scorer). argv: runs dir."""
import collections
import json
import sys
from pathlib import Path

runs = Path(sys.argv[1])


def wer(pairs):
    err = n = 0
    for ref, hyp in pairs:
        d = list(range(len(hyp) + 1))
        for i, r in enumerate(ref, 1):
            prev, d[0] = d[0], i
            for j, h in enumerate(hyp, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
        err += d[-1]
        n += len(ref)
    return err, n


for run in sorted(p for p in runs.iterdir() if (p / "decoded.jsonl").exists()):
    rows = [json.loads(x) for x in open(run / "decoded.jsonl", encoding="utf-8")]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["test"]].append(r)
    out = [run.name]
    for t in ("test7", "test8", "test5"):
        ok = sum(r["hyp"] == r["ref"] for r in by[t])
        out.append(f"{t} exact {ok}/{len(by[t])}")
    for t in ("test9", "test4", "test6"):
        e, n = wer([(r["ref"], r["hyp"]) for r in by[t]])
        ex = sum(r["hyp"] == r["ref"] for r in by[t])
        out.append(f"{t} WER {e}/{n}={100 * e / n:.1f}% exact {ex}/{len(by[t])}")
    print(" | ".join(out))

best = runs / "D1_ALL_seed0_8N" / "decoded.jsonl"
rows = [json.loads(x) for x in open(best, encoding="utf-8")]
print("\nkeys seen:", sorted({k for r in rows for k in r}))
t7 = [r for r in rows if r["test"] == "test7"]
print("\ntest7 first 6 rows (D1 8N):")
for r in t7[:6]:
    print("  ", r["id"], "| ref", r["ref"], "| hyp", r["hyp"])
pw = collections.defaultdict(lambda: [0, 0])
for r in t7:
    w = r["ref"][0] if r["ref"] else "?"
    pw[w][1] += 1
    pw[w][0] += r["hyp"] == r["ref"]
worst = sorted(pw.items(), key=lambda x: x[1][0] / x[1][1])
print("test7 words:", len(pw), "| worst 15:", ", ".join(f"{w} {a}/{b}" for w, (a, b) in worst[:15]))
print("words fully right:", sum(a == b for a, b in pw.values()), "| words with 0 right:", sum(a == 0 for a, b in pw.values()))
emp = sum(not r["hyp"] for r in t7)
multi = sum(len(r["hyp"]) > 1 for r in t7)
print("test7 empty answers", emp, "| answers with more than one word", multi)
t8 = [r for r in rows if r["test"] == "test8"]
print("\ntest8 sample (D1 8N):")
for r in t8[::26]:
    print("  ", r["id"], "| ref", r["ref"], "| hyp", r["hyp"])
print("test8 empty", sum(not r["hyp"] for r in t8))
t3 = [r for r in rows if r["test"] == "test3"]
print("\ntest3 sample (D1 8N):")
for r in t3[::45]:
    print("  ", r["id"], "| ref", r.get("ref"), "| hyp", r["hyp"], "| frames", r.get("n_frames"))
print("test3 empty answers", sum(not r["hyp"] for r in t3), "of", len(t3),
      "| mean answer words", sum(len(r["hyp"]) for r in t3) / len(t3),
      "| mean label words", sum(len(r["ref"] or []) for r in t3) / max(1, sum(bool(r.get('ref')) for r in t3)))
c = collections.Counter(h for r in t3 for h in r["hyp"])
print("test3 most frequent answers:", c.most_common(12))
t9 = [r for r in rows if r["test"] == "test9"]
print("\ntest9 sample (D1 8N):")
for r in t9[::50]:
    print("  ", r["id"], "| ref", r["ref"], "| hyp", r["hyp"])
t4 = [r for r in rows if r["test"] == "test4"]
print("\ntest4 all (D1 8N):")
for r in t4:
    print("  ", r["ref"], "->", r["hyp"])
