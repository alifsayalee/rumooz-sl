r"""Rough look: does a model's output on a lesson-video sentence clip contain the words written on screen?

The clips have the English sentence on screen but no sign order. For every clip the words of the sentence that have
an output in the model's sign list (by base name, simple endings stripped; function words left out) are the
"expected words". Reported: how many expected words appear in the model's answer (recall), how many answer words
are expected (precision), and how often the answer is empty. This is NOT word error: order is unknown, the signer
may sign other words than the English sentence has, and no signer has checked anything.

    .venv\Scripts\python -I scripts\analysis\lesson_sentences_spot.py <b_predict csv> <_sentences_clean.csv>
"""
import collections
import csv
import re
import sys
from pathlib import Path

STOP = set("a an the of to in on at by for and or is are was were be been am has have had will would shall with from it "
           "its this that these those as do does did so than then there here s t re ll ve d m not don't doesn't it's "
           "i'm can could should may might must".split())
PRON = {"me": "i", "my": "i", "mine": "i", "your": "you", "yours": "you", "him": "he", "his": "he", "her": "she",
        "us": "we", "our": "we", "them": "they", "their": "they"}


def base(tok: str) -> str:
    return re.sub(r"\s*[\(\[].*?[\)\]]", "", tok.replace("cslr:", "").replace("w34:", "")).strip().lower()


def forms(w: str):
    w = PRON.get(w, w)
    out = [w]
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("ly", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            out.append(w[: -len(suf)] + rep)
    return out


pred = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
sent = {f"{r['video']}_{int(r['k']):03d}": r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
outs = collections.Counter()
for r in pred:
    for h in r["output"].split("|"):
        if h.strip():
            outs[base(h)] += 1
known = set()          # base names the model can answer: taken from all outputs seen plus the optional sign list
if len(sys.argv) > 3:
    import json
    v = json.load(open(sys.argv[3], encoding="utf-8"))
    toks = v.get("tokens") if isinstance(v, dict) else v
    known = {base(str(t)) for t in toks}
n = n_exp = hit = n_out = out_hit = empty = clips_any = 0
per_word = collections.defaultdict(lambda: [0, 0])
ans = collections.Counter()
for r in pred:
    key = Path(r["file"]).stem
    if key not in sent:
        continue
    words = [w for w in re.findall(r"[a-z']+", sent[key]["text"].lower()) if w not in STOP]
    exp = set()
    for w in words:
        f = [x for x in forms(w) if x in known]
        if f:
            exp.add(f[0])
    hyp = [base(h) for h in r["output"].split("|") if h.strip()]
    for h in hyp:
        ans[h] += 1
    n += 1
    empty += not hyp
    if not exp:
        continue
    n_exp += len(exp)
    got = exp & set(hyp)
    hit += len(got)
    clips_any += bool(got)
    n_out += len(hyp)
    out_hit += sum(h in exp for h in hyp)
    for w in exp:
        per_word[w][1] += 1
        per_word[w][0] += w in got
print(f"clips {n} | empty answers {empty} ({100 * empty / max(n, 1):.1f}%) | expected words {n_exp} | found {hit} "
      f"= recall {100 * hit / max(n_exp, 1):.1f}% | answer words {n_out}, expected among them {out_hit} "
      f"= precision {100 * out_hit / max(n_out, 1):.1f}% | clips with at least one expected word found {clips_any}")
top = sorted(per_word.items(), key=lambda x: -x[1][1])[:25]
print("most frequent expected words (found/expected):", ", ".join(f"{w} {a}/{b}" for w, (a, b) in top))
best = sorted((x for x in per_word.items() if x[1][1] >= 5), key=lambda x: -x[1][0] / x[1][1])[:15]
print("best found (5+ clips):", ", ".join(f"{w} {a}/{b}" for w, (a, b) in best))
print("most frequent answers:", ans.most_common(15))
