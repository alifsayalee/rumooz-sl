r"""Score a b_predict csv on the 34-signer word set: is the model's output exactly the one word of the folder?

    .venv\Scripts\python -I scripts\analysis\words34_score.py <pred.csv> configs\psl_sent\b_vocab.json
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
v = json.load(open(sys.argv[2], encoding="utf-8"))
toks = v.get("tokens") if isinstance(v, dict) else v
toks = [str(t) for t in toks]
base = collections.defaultdict(list)
for t in toks:
    base[re.sub(r"\s*\(.*?\)", "", t.replace("cslr:", "")).strip().lower()].append(t)
ALIAS = {"color": "colour", "grey": "gray", "hard-of-hearing": "hard of hearing", "eggs": "egg", "lentils": "lentil"}

words = sorted({Path(r["file"]).parent.name for r in rows})
ok_tokens, missing = {}, []
for w in words:
    cands = base.get(w) or base.get(ALIAS.get(w, "")) or []
    if cands:
        ok_tokens[w] = set(cands)
    else:
        missing.append(w)
print(f"words {len(words)} | with an entry in our sign list {len(ok_tokens)} | without: {missing}")
print("more than one entry:", {w: sorted(c) for w, c in ok_tokens.items() if len(c) > 1})

n = exact = contains = empty = 0
per_w = collections.defaultdict(lambda: [0, 0])
per_p = collections.defaultdict(lambda: [0, 0])
wrong = collections.Counter()
nlen = collections.Counter()
for r in rows:
    f = Path(r["file"])
    w, person = f.parent.name, f.name.split("_sample")[0]
    if w not in ok_tokens:
        continue
    hyp = [h.strip() for h in r["output"].split("|") if h.strip()]
    n += 1
    nlen[min(len(hyp), 3)] += 1
    e = len(hyp) == 1 and hyp[0] in ok_tokens[w]
    exact += e
    contains += any(h in ok_tokens[w] for h in hyp)
    empty += not hyp
    per_w[w][0] += e
    per_w[w][1] += 1
    per_p[person][0] += e
    per_p[person][1] += 1
    if not e:
        wrong[" | ".join(hyp) or "(nothing)"] += 1
print(f"clips scored {n} | exactly right {exact} = {100 * exact / n:.1f}% | right word somewhere in the answer "
      f"{contains} = {100 * contains / n:.1f}% | no answer {empty} = {100 * empty / n:.1f}%")
print("answer length (0, 1, 2, 3+):", [nlen[i] for i in range(4)])
pw = sorted(per_w.items(), key=lambda x: -x[1][0] / x[1][1])
print("best words:", [(w, f"{a}/{b}") for w, (a, b) in pw[:12]])
print("words with none right:", sum(a == 0 for _, (a, b) in pw), "of", len(pw))
pp = sorted(per_p.items(), key=lambda x: -x[1][0] / x[1][1])
print("per person, best:", [(p, f"{a}/{b}") for p, (a, b) in pp[:5]], "| worst:", [(p, f"{a}/{b}") for p, (a, b) in pp[-5:]])
ps = sorted(100 * a / b for _, (a, b) in pp)
print("per person % right: min", round(ps[0], 1), "median", round(ps[len(ps) // 2], 1), "max", round(ps[-1], 1),
      "| persons", len(ps))
print("most frequent wrong answers:", wrong.most_common(12))
