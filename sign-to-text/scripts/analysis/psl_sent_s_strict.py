r"""Stage S, the reading lines fixed in plan Addendum 24 (written before the GPU run).

    .venv\Scripts\python -I scripts\analysis\psl_sent_s_strict.py <runs dir> [<base line jsonl>]

For every run folder with a decoded.jsonl (and the optional base line file of s_eval_saved.py), tests 10 (unseen
sentences) and 11 (twins): word error against the draft label, clips exactly right, share of the label's signs
found anywhere in the answer, average answer and label length, on four lines:
  all          every clip of the test, answers as they are
  all-what     the same, a leading `what` in the answer is ignored (the labels drop the optional question sign)
  strict       test 10 without the three sentences whose label lies inside a training label (4271, 4310, 4384)
  strict-what  both; THIS is the line the 10-point / 5-point rule of S.4 is read on
"""
import collections
import json
import sys
from pathlib import Path

NEAR_COPIES = {"4271", "4310", "4384"}


def edit(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def line(rows, drop_what):
    err = n = exact = found = hl = 0
    for r in rows:
        hyp = list(r["hyp"])
        if drop_what and hyp[:1] == ["what"]:
            hyp = hyp[1:]
        ref = list(r["ref"])
        err += edit(ref, hyp)
        n += len(ref)
        exact += hyp == ref
        c = collections.Counter(hyp)
        for s in ref:
            if c[s] > 0:
                c[s] -= 1
                found += 1
        hl += len(hyp)
    k = max(len(rows), 1)
    return dict(clips=len(rows), wer=100 * err / max(n, 1), errors=err, signs=n, exact=exact, found=found,
                found_pct=100 * found / max(n, 1), answer_len=hl / k, label_len=n / k)


def sid(r):
    return r["id"].split("/")[1].split("-")[0].split("#")[0]


def report(name, rows):
    out = {}
    for test in ("test10", "test11"):
        t = [r for r in rows if r.get("test") == test and r.get("ref")]
        if not t:
            continue
        strict = [r for r in t if sid(r) not in NEAR_COPIES]
        for tag, sel, dw in (("all", t, False), ("all-what", t, True), ("strict", strict, False), ("strict-what", strict, True)):
            if test == "test11" and tag.startswith("strict"):
                continue
            x = line(sel, dw)
            out[f"{test} {tag}"] = x
            print(f"{name:28s} {test} {tag:11s} clips {x['clips']:3d} | word error {x['wer']:5.1f}% ({x['errors']}/{x['signs']}) | "
                  f"exactly right {x['exact']:2d} | signs found {x['found']:3d}/{x['signs']} ({x['found_pct']:4.1f}%) | "
                  f"answer length {x['answer_len']:.2f} vs label {x['label_len']:.2f}")
    return out


res = {}
if len(sys.argv) > 2:
    res["base line"] = report("base line", [json.loads(x) for x in open(sys.argv[2], encoding="utf-8")])
for run in sorted(p for p in Path(sys.argv[1]).iterdir() if (p / "decoded.jsonl").exists()):
    res[run.name] = report(run.name, [json.loads(x) for x in open(run / "decoded.jsonl", encoding="utf-8")])
s0 = next((v for k, v in res.items() if k.startswith("S0_")), None)
s1 = next((v for k, v in res.items() if k.startswith("S1_")), None)
if s0 and s1 and "test10 strict-what" in s0 and "test10 strict-what" in s1:
    gap = s0["test10 strict-what"]["wer"] - s1["test10 strict-what"]["wer"]
    fg = s1["test10 strict-what"]["found_pct"] - s0["test10 strict-what"]["found_pct"]

    def mark(g):
        return "helps" if g >= 10 else "worse" if g <= -5 else "no difference" if abs(g) < 5 else "unclear"
    print(f"\nREADING (S.4 on test 10 strict-what): word error S0 - S1 = {gap:+.1f} points -> {mark(gap)}; "
          f"signs found S1 - S0 = {fg:+.1f} points -> {mark(fg)}")
