r"""How many different people signed each word of the sign list, over all our PSL word clips.

    .venv\Scripts\python -I scripts\analysis\psl_word_signer_counts.py

Reads only the string columns of the packs (no points): the stage-B pack (dictionary, HFAD, sentences), the stage-D
extra pack (W34, WLPSL) and the PakSign splits file. A "word clip" = a clip whose label is one sign of the sign list.
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
tokens = json.load(open(ROOT / "configs/psl_sent/d_vocab.json", encoding="utf-8"))["tokens"]
tokset = set(tokens)


def cols(p):
    out = {}
    with np.load(p, allow_pickle=False) as z:
        print(p.name, "columns:", [k for k in z.files if k not in ("xy", "found", "points", "lm")][:20])
        for k in ("key", "signer", "gloss", "source", "label", "lemma", "group", "repetition"):
            if k in z.files:
                out[k] = [str(x) for x in z[k]]
    return out


signers = collections.defaultdict(set)   # token -> {(source, signer)}
clips = collections.Counter()
by_source = collections.Counter()

b = cols(ROOT / "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz")
print("stage-B pack: sources", collections.Counter(b["source"]).most_common(12))
print("  example rows:", [(b["key"][i], b["signer"][i], b["gloss"][i], b["source"][i], b["label"][i]) for i in (0, len(b["key"]) // 2, len(b["key"]) - 1)])
for i in range(len(b["key"])):
    lab = b["label"][i] if b["label"][i] else b["gloss"][i]
    if lab in tokset:
        signers[lab].add((b["source"][i], b["signer"][i]))
        clips[lab] += 1
        by_source[b["source"][i]] += 1

e = cols(ROOT / "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz")
print("extra pack: sources", collections.Counter(e["source"]).most_common(12))
print("  example rows:", [(e["key"][i], e["signer"][i], e["gloss"][i], e["source"][i], e["label"][i]) for i in (0, len(e["key"]) // 2, len(e["key"]) - 1)])
w34map = {}
with open(ROOT / "configs/psl_sent/d_words.csv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        w34map[(r["source_set"], r["word"])] = r["token"]
miss = collections.Counter()
for i in range(len(e["key"])):
    lab = e["label"][i] if e["label"][i] else e["gloss"][i]
    tok = lab if lab in tokset else w34map.get((e["source"][i], lab)) or w34map.get((e["source"][i], e["gloss"][i]))
    if tok in tokset:
        person = e["key"][i].rsplit("/", 1)[-1].split("_sample")[0] if e["source"][i] == "w34" else e["signer"][i]
        signers[tok].add((e["source"][i], person))
        clips[tok] += 1
        by_source[e["source"][i]] += 1
    else:
        miss[e["source"][i]] += 1
print("extra pack clips not matched to the sign list:", dict(miss))

sp = json.load(open(ROOT / "configs/psl_sent/k_splits.json", encoding="utf-8"))
n_pak = 0
for k, c in sp["clips"].items():
    t = c["token"]
    if t in tokset:
        signers[t].add(("paksign", c["signer"]))
        clips[t] += 1
        n_pak += 1
by_source["paksign"] = n_pak
print("PakSign: clips of words in the sign list", n_pak, "of", len(sp["clips"]), "; PakSign words not in the list:",
      sorted({c["token"] for c in sp["clips"].values()} - tokset))

print("\nword clips by source:", dict(by_source), "total", sum(by_source.values()))
n = {t: len(signers[t]) for t in tokens}
bins = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5-9", 5, 9), ("10+", 10, 10 ** 9)]
print("\npeople per word | words | clips")
for name, lo, hi in bins:
    ws = [t for t in tokens if lo <= n[t] <= hi]
    print(f"  {name:>4} | {len(ws):5d} | {sum(clips[t] for t in ws):6d}")
print("words in the sign list:", len(tokens), "; with at least 2 people:", sum(1 for t in tokens if n[t] >= 2),
      "; at least 3:", sum(1 for t in tokens if n[t] >= 3), "; at least 4:", sum(1 for t in tokens if n[t] >= 4),
      "; at least 5:", sum(1 for t in tokens if n[t] >= 5))
combo = collections.Counter(tuple(sorted({s for s, _ in signers[t]})) for t in tokens)
print("\nwhich sources a word has (words):")
for k, v in combo.most_common(20):
    print(f"  {v:5d}  {k}")
out = ROOT / "results/psl_sent/word_signer_counts.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["token", "people", "clips", "sources"])
    for t in tokens:
        w.writerow([t, n[t], clips[t], "+".join(sorted({s for s, _ in signers[t]}))])
print("wrote", out)
