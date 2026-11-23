"""Tune one synthetic effect size x so that a rule statistic lands on a target (bisection), using indep.py (ddof 0).
    python -I tune.py <name> <scenario> <metric> <target> <lo> <hi> '<boost_over json with "X" for x>' ['<extra json>']"""
import io, contextlib, json, math, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_fake as BF, indep as IN

name, scen, metric, target, lo, hi, tmpl = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
extra = json.loads(sys.argv[8]) if len(sys.argv) > 8 else {}
g = Path("grids") / name


def stat(res):
    if metric == "q3": return res["q3"]["d"] / res["q3"]["se"]
    if metric == "q5": return res["q5"]["d"] / res["q5"]["se"]
    if metric == "q3_nofloor": c = res["q3"]; return c["d"] / math.sqrt(c["se_boot"] ** 2 + c["seed_var"] / 6)
    if metric == "q1": return res["q1"]["d"] / res["q1"]["se"]
    if metric == "harm_pak": h = res["harm_top1"]["paksign"]; return h["d"] / h["se"]
    if metric == "q4_tasks": return res["q4"]["tasks"]["d"] / res["q4"]["tasks"]["se"]
    if metric == "q4_old": return res["q4"]["old"]["d"] / res["q4"]["old"]["se"]
    raise ValueError(metric)


def evaluate(x):
    if g.exists(): shutil.rmtree(g)
    over = json.loads(tmpl.replace('"X"', repr(x)).replace('"-X"', repr(-x)))
    p = dict(extra); p["boost"] = BF.boosts(**over)
    with contextlib.redirect_stdout(io.StringIO()):
        BF.build_syn(scen, g, p)
        res = IN.main([str(g), str(Path("out") / f"tune_{name}.json"), "--ddof", "0"])
    return stat(res), res


IN.DDOF[0] = 0
flo, _ = evaluate(lo); fhi, _ = evaluate(hi)
assert (flo - target) * (fhi - target) < 0, (flo, fhi)
for _ in range(14):
    mid = (lo + hi) / 2
    fm, res = evaluate(mid)
    if (fm - target) * (flo - target) > 0: lo, flo = mid, fm
    else: hi, fhi = mid, fm
    if abs(fm - target) < 0.01: break
fm, res = evaluate(mid)
print(f"{name}: x={mid:.5f} {metric}={fm:+.3f} (target {target:+.2f}) Q1={res['q1']['verdict']} Q3={res['q3']['verdict']} "
      f"Q5={res['q5']['verdict']} Q4={res['q4']['tasks_helps_tasks']},{res['q4']['tasks_costs_old']} role={res['role']} "
      f"q3var={res['q3']['seed_var']:.6f}")
Path("grids", name + ".params.json").write_text(json.dumps({"scen": scen, "x": mid, "boost_over": json.loads(tmpl.replace('"X"', repr(mid)).replace('"-X"', repr(-mid))), **extra}), encoding="utf-8")
