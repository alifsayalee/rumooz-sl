r"""Independent recount of stage W from the saved answers (own counting, not the scorer).

    .venv\Scripts\python -I scripts\analysis\psl_sent_w_hand_check.py <psl_sent_w_runs>
"""
import collections
import json
import sys
from pathlib import Path

runs = Path(sys.argv[1])
rows_by = {}
for run in sorted(p for p in runs.iterdir() if (p / "decoded.jsonl").exists()):
    rows_by[run.name] = [json.loads(x) for x in open(run / "decoded.jsonl", encoding="utf-8")]
first = next(iter(rows_by.values()))[0]
print("fields:", sorted(first))
count_key = next((k for k in first if "signer" in k and k not in ("signer",) and isinstance(first[k], int)), None)
print("signers-per-word field:", count_key)
for arm in ("scratch", "c1"):
    pooled = collections.defaultdict(lambda: [0, 0])
    for name, rows in rows_by.items():
        if not name.startswith(f"W1_{arm}_"):
            continue
        ok = sum(r["top1"] == r["ref"] for r in rows)
        print(f"{name}: {ok}/{len(rows)} = {100 * ok / len(rows):.2f}%")
        for r in rows:
            k = r[count_key]
            b = "0" if k == 0 else "1" if k == 1 else "2" if k == 2 else "3-4" if k <= 4 else "5-8" if k <= 8 else "9+"
            pooled[b][1] += 1
            pooled[b][0] += r["top1"] == r["ref"]
    print(arm, "pooled by signers of the word:", {b: f"{a}/{n} = {100 * a / n:.1f}%" for b, (a, n) in sorted(pooled.items())})
w2 = {n: r for n, r in rows_by.items() if n.startswith("W2_")}
tot = []
for name, rows in w2.items():
    ok = sum(r["top1"] == r["ref"] for r in rows)
    tot.append(100 * ok / len(rows))
    print(f"{name}: {ok}/{len(rows)} = {100 * ok / len(rows):.2f}%")
if tot:
    print("W.2 mean of the five signers:", round(sum(tot) / len(tot), 2))
best = rows_by.get("W1_c1_n26_o0_3000")
if best:
    pw = collections.defaultdict(lambda: [0, 0])
    ps = collections.defaultdict(lambda: [0, 0])
    for r in best:
        pw[r["ref"]][1] += 1
        pw[r["ref"]][0] += r["top1"] == r["ref"]
        ps[r["signer"]][1] += 1
        ps[r["signer"]][0] += r["top1"] == r["ref"]
    worst = sorted(pw.items(), key=lambda x: x[1][0] / x[1][1])[:10]
    print("c1, 26 signers: weakest words:", ", ".join(f"{w} {a}/{n}" for w, (a, n) in worst))
    print("words right in every clip:", sum(a == n for a, n in pw.values()), "of", len(pw))
    print("per test signer:", ", ".join(f"{s.split('_')[-1]} {a}/{n} ({100 * a / n:.0f}%)" for s, (a, n) in sorted(ps.items())))
