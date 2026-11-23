"""Table: grid | verdicts (indep / scorer) | max |diff| (ddof 0) | max |diff| (indep with ddof 1)."""
import json, sys
from pathlib import Path
names = sys.argv[1:]
rows = []
for n in names:
    d = Path("out") / f"scorer_{n}"
    try:
        c0 = json.loads((d / "compare.json").read_text(encoding="utf-8"))
        c1 = json.loads((d / "compare_ddof1.json").read_text(encoding="utf-8")) if (d / "compare_ddof1.json").exists() else {}
    except FileNotFoundError:
        print(f"| {n} | (no comparison) |"); continue
    v = {k: (x, y) for k, x, y in c0["verdicts"]}
    def f(k):
        x, y = v[k]
        x = str(x).replace("the Tasks extractor ", "").replace("no clear extractor effect", "none")
        y = str(y).replace("the Tasks extractor ", "").replace("no clear extractor effect", "none")
        return x if x == y else f"{x} / {y} (DIFF)"
    rows.append(f"| {n} | {f('Q1')} | {f('Q3')} | {f('Q5')} | {f('Q4 tasks')}, {f('Q4 old')} | "
                f"{f('harm hassan')}, {f('harm paksign')} | {f('role')} | {c0['n']} | {c0['max_abs_diff']:.1e} | "
                f"{c1.get('max_abs_diff', float('nan')):.1e} | {len(c0['mismatches'])} |")
print("| grid | Q1 | Q3 | Q5 | Q4 tasks, old | harm hassan, paksign | role | numbers | max diff (ddof 0) | max diff (ddof 1) | verdict mismatches |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
