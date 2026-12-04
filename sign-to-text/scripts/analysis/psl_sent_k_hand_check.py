import json, sys, collections, statistics
from pathlib import Path
runs = Path(sys.argv[1])
acc = {}
for run in sorted(p for p in runs.iterdir() if (p / "decoded.jsonl").exists()):
    rows = [json.loads(x) for x in open(run / "decoded.jsonl", encoding="utf-8")]
    keys = list(rows[0])
    true_k = "ref"
    top_k = next(k for k in keys if k in ("top1", "top_1", "pred"))
    ok = sum(r[top_k] == r[true_k] for r in rows)
    acc[run.name] = (ok, len(rows))
for arm in ("K0", "K1"):
    r = [100 * a / b for n, (a, b) in acc.items() if n.startswith(arm + "_R_")]
    s = [(n, a, b) for n, (a, b) in acc.items() if n.startswith(arm + "_S_")]
    print(arm, "R:", [f"{acc[n][0]}/{acc[n][1]}" for n in acc if n.startswith(arm + "_R_")], f"mean {statistics.mean(r):.2f} SD {statistics.stdev(r):.2f}")
    print(arm, "S:", [f"{n.split('_')[2]} {a}/{b}" for n, a, b in s], f"mean {statistics.mean(100 * a / b for n, a, b in s):.2f}",
          f"pooled {100 * sum(a for _, a, _ in s) / sum(b for _, _, b in s):.2f}")
best = [json.loads(x) for x in open(runs / "K1_R_seed0_3000" / "decoded.jsonl", encoding="utf-8")]
print("keys:", list(best[0]))
