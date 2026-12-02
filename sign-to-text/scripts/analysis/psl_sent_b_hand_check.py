"""Hand check of stage B numbers from decoded.jsonl (independent of the scorer). argv: root, runs dir."""
import collections
import csv
import json
import sys
from pathlib import Path

root, runs = Path(sys.argv[1]), Path(sys.argv[2])


def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def strip(seq):
    seq = list(seq)
    if seq[:2] == ["what", "you"]:
        return seq[2:]
    if seq[:1] == ["what"]:
        return seq[1:]
    return seq


def strip_like(hyp, ref):
    hyp, ref = list(hyp), list(ref)
    op = ["what", "you"] if ref[:2] == ["what", "you"] else (["what"] if ref[:1] == ["what"] else [])
    return hyp[len(op):] if op and hyp[:len(op)] == op else hyp


R = {}
for d in sorted(p for p in runs.iterdir() if (p / "decoded.jsonl").exists()):
    R[d.name] = [json.loads(x) for x in open(d / "decoded.jsonl", encoding="utf-8")]
print("keys of a row:", sorted(R["B1_R1_seed0"][0].keys()))

print("\n== test 2 (known sentences, held-out clips): exact share and content WER, by hand")
for name in ("B1_R1_seed0", "B1_R1_seed1", "B1_R2_seed0", "B1_R3_seed0"):
    t2 = [r for r in R[name] if r["test"] == "test2"]
    ex = sum(r["hyp"] == r["ref"] for r in t2)
    e = sum(edit(strip(r["ref"]), strip_like(r["hyp"], r["ref"])) for r in t2)
    n = sum(len(strip(r["ref"])) for r in t2)
    per = collections.Counter()
    tot = collections.Counter()
    for r in t2:
        tot[r["sentence"]] += 1
        per[r["sentence"]] += r["hyp"] == r["ref"]
    print(f"  {name}: {ex} of {len(t2)} exact = {100 * ex / len(t2):.1f}%; content WER {100 * e / n:.1f}%; per sentence exact",
          {k: f"{per[k]}/{tot[k]}" for k in sorted(tot)})

print("\n== test 1, R1 held-out sentences: what the models say (most frequent outputs)")
for name in ("B1_R1_seed0", "B1_R1_seed1", "B0_seed0", "B0_seed1"):
    rows = [r for r in R[name] if (r["test"] == "test1") or (r["test"] == "cslr" and r["sentence"] in (7, 8, 12))]
    for s in (7, 8, 12):
        rr = [r for r in rows if r["sentence"] == s]
        if not rr:
            continue
        c = collections.Counter(" ".join(r["hyp"]) or "(nothing)" for r in rr)
        e = sum(edit(strip(r["ref"]), strip_like(r["hyp"], r["ref"])) for r in rr)
        n = sum(len(strip(r["ref"])) for r in rr)
        print(f"  {name} S{s} ref: {' '.join(rr[0]['ref'])} | clips {len(rr)} | content WER {100 * e / n:.1f}%")
        for h, k in c.most_common(5):
            print(f"       {k:3d} x  {h}")

print("\n== test 5 (second repetition of 300 dictionary words), all and without the two twins")
twins = set()
for r in csv.DictReader(open(root / "configs/psl_sent/b_identical_videos.csv", encoding="utf-8")):
    twins |= {v.strip() for v in r["videos"].split("|")}
for name, rows in R.items():
    r5 = [r for r in rows if r["test"] == "test5"]
    ok = sum(r["hyp"] == r["ref"] for r in r5)
    r5b = [r for r in r5 if r["id"].split("#")[0] not in twins]
    okb = sum(r["hyp"] == r["ref"] for r in r5b)
    empty = sum(not r["hyp"] for r in r5)
    print(f"  {name}: {ok}/{len(r5)} = {100 * ok / len(r5):.1f}% | without twins {okb}/{len(r5b)} = {100 * okb / len(r5b):.1f}% | empty outputs {empty}")

print("\n== test 4 (HFAD real sentences): a few outputs of B1_R1_seed0")
for r in [r for r in R["B1_R1_seed0"] if r["test"] == "test4"][:8]:
    print("   ref:", " ".join(r["ref"]), "| hyp:", " ".join(r["hyp"]) or "(nothing)")

print("\n== B0 on ALL real sentences (it never saw any): exact and most frequent outputs for 3 sentences")
for name in ("B0_seed0",):
    rows = [r for r in R[name] if r["test"] == "cslr"]
    print("  exact:", sum(r["hyp"] == r["ref"] for r in rows), "of", len(rows))
    for s in (1, 4, 12):
        rr = [r for r in rows if r["sentence"] == s]
        c = collections.Counter(" ".join(r["hyp"]) or "(nothing)" for r in rr)
        print(f"  S{s} ref: {' '.join(rr[0]['ref'])}:", c.most_common(4))
