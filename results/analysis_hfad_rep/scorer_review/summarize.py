"""One line per scorer output: Q1 delta/SE, Q3 / Q5 d, SE, seed var vs floor, per-set d_t / 1.645 SE_t, harm."""
import json, sys
from pathlib import Path
Z = 1.645
for d in sys.argv[1:]:
    r = json.loads((Path(d) / "rep_results.json").read_text(encoding="utf-8"))
    q1 = r["stage1"]["q1_contrast"]
    s = [f"{Path(d).name:24s} Q1 d/SE={q1['d']/q1['se']:+.2f}"]
    for q in ("q3", "q5"):
        c = r[f"{q}_contrast"]
        tt = " ".join(f"{t}:{x['d']:+.4f}({x['d']/x['se']:+.2f})" for t, x in c["t"].items())
        s.append(f"{q.upper()} d={c['d']:+.4f} SE={c['se']:.4f} d/SE={c['d']/c['se']:+.2f} var={c['seed_var']:.6f}"
                 f"{'<' if c['seed_var'] < c['floor'] else '>'}floor [{tt}] -> {r[q]}")
    h = r["harm_top1"]
    s.append("harm " + " ".join(f"{t}:{x['d']:+.3f}/{x['se']:.3f}{'!' if x['harm'] else ''}" for t, x in h.items()))
    g = r["q4_tasks_group"], r["q4_old_group"]
    s.append(f"Q4 tasks {g[0]['d']/g[0]['se']:+.2f} old {g[1]['d']/g[1]['se']:+.2f}")
    print(" | ".join(s))
