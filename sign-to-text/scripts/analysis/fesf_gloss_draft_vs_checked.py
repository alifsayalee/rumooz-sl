r"""How wrong were Claude's draft glosses? Compare them with the glosses Ali checked against the videos.

    .venv\Scripts\python -I scripts\analysis\fesf_gloss_draft_vs_checked.py [<decoded.jsonl of a run> ...]

Draft: data/manifests/fesf_sentence_gloss_draft_v1.tsv (optional "?" signs dropped, as in stage S).
Checked: data/manifests/fesf_sentence_gloss_checked_ali_v1.tsv.
Reported with and without the question sign that Ali added at the end of questions (the draft never has it).
With run files: tests 10 / 11 of that run scored again on the checked sentences, against the draft label and
against the checked label.
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
Q = "question mark"


def read(path, col=1):
    out = {}
    for line in open(ROOT / path, encoding="utf-8"):
        if line.startswith("#") or "\t" not in line:
            continue
        p = line.rstrip("\r\n").split("\t")
        out[p[0]] = [t.strip() for t in p[col].split(";") if t.strip()]
    return out


def edit(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


draft = {k: [t for t in v if not t.startswith("?")] for k, v in read("data/manifests/fesf_sentence_gloss_draft_v1.tsv").items()}
chk = read("data/manifests/fesf_sentence_gloss_checked_ali_v1.tsv")
toks = set(json.load(open(ROOT / "configs/psl_sent/d_vocab.json", encoding="utf-8"))["tokens"])
bad = sorted({t for v in chk.values() for t in v if t not in toks})
print("checked sentences:", len(chk), "| checked signs not in the sign list:", bad)
for name, strip in (("WITHOUT the question sign", True), ("WITH the question sign", False)):
    exact = same_bag = err = n = 0
    kinds = collections.Counter()
    for cid, ref in chk.items():
        r = [t for t in ref if not (strip and t == Q)]
        h = draft[cid]
        exact += h == r
        same_bag += sorted(h) == sorted(r)
        e = edit(r, h)
        err += e
        n += len(r)
        if h != r:
            kinds["order only" if sorted(h) == sorted(r) else "signs differ"] += 1
    print(f"{name}: draft exactly right {exact} of {len(chk)} ({100 * exact / len(chk):.0f}%) | same signs in any order "
          f"{same_bag} | sign error of the draft {err}/{n} = {100 * err / n:.1f}% | wrong drafts: {dict(kinds)}")
nq = sum(Q in v for v in chk.values())
print(f"sentences where Ali added the question sign: {nq}; drafts that had an optional `what` at the start for them: "
      f"{sum(1 for k, v in chk.items() if Q in v and any(t.startswith('?what') for t in read('data/manifests/fesf_sentence_gloss_draft_v1.tsv')[k]))}")
for cid, ref in chk.items():
    r = [t for t in ref if t != Q]
    if draft[cid] != r:
        print(f"  {cid}: draft {' | '.join(draft[cid])}   ->   checked {' | '.join(ref)}")

for f in sys.argv[1:]:
    rows = [json.loads(x) for x in open(f, encoding="utf-8")]
    rows = [r for r in rows if r.get("test") in ("test10", "test11") and r["id"].split("/")[1].split("-")[0] in chk]
    for label, strip in (("draft label", None), ("checked label, question sign left out", True), ("checked label as it is", False)):
        e = n = found = 0
        for r in rows:
            cid = r["id"].split("/")[1].split("-")[0]
            ref = list(r["ref"]) if strip is None else [t for t in chk[cid] if not (strip and t == Q)]
            hyp = list(r["hyp"])
            e += edit(ref, hyp)
            n += len(ref)
            c = collections.Counter(hyp)
            for s in ref:
                if c[s] > 0:
                    c[s] -= 1
                    found += 1
        print(f"{Path(f).parent.name}: {len(rows)} test clips of checked sentences | {label}: sign error {100 * e / max(n, 1):.1f}% "
              f"({e}/{n}), signs found {found}/{n}")
