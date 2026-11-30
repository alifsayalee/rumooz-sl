"""Cross-check of the REAL result (Claude, 23 Nov 2026, after the frozen scorer wrote ARM.md).

Runs the reviewer's independent implementation (review/my_stats.py: numpy + csv only, written from the plan text) on the
real Kaggle grid and compares every number with the scorer's arm_results.json. The v2 rule changes (Q1 seed floor, Q0
needs a clear cost, role rule against ctrl) are re-derived here from my_stats' OWN numbers, as in crosscheck_v2.py.
The role rule's point estimate (arm_sym3 - ctrl on paksign) is ALSO recomputed here with my_stats' functions.

    .venv\\Scripts\\python -I results\\analysis_arm_aug\\review_v2\\real_crosscheck.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "review"))
import my_stats as ms  # noqa: E402

GRID = ROOT / "results" / "kaggle_alifsayali_rumooz-arm-ft" / "results" / "arm_grid"
off = json.loads((HERE.parent / "arm_results.json").read_text(encoding="utf-8"))
TOL, Z, F = 1e-9, 1.645, 0.00077

mine = ms.score(GRID)
arms = ("ctrl", "dup", "arm_sym", "arm_pak", "dup3", "arm_sym3")
sets = ("hfad", "hassan", "paksign", "p205", "paksign_cut", "hfad_elb", "hassan_elb", "p205_elb")
R, classes = ms.load(GRID, arms, sets)
B = ms.Boot(classes)
hmc = ms.contrast(B, ms.diff_items(R, "arm_sym3", "ctrl", ["paksign"]))
levels = {a: {t: float(B.value(t, R[a][t][0], R[a][t][1], R[a][t][2].mean(0))[0]) for t in sets} for a in arms}

pairs = []


def q0pairs(ko, km):
    o, m = off[ko], mine[km]
    for a, b in (("cost_base", "C_base"), ("cost_arm", "C_arm"), ("D", "D"), ("H", "H")):
        for f in ("d", "se"):
            pairs.append((f"{ko}.{a}.{f}", o[a][f], m[b][f]))
        for t in ms.CLEAN:
            pairs.append((f"{ko}.{a}.{t}.d", o[a]["t"][t]["d"], m[b]["t"][t]["d"]))
            pairs.append((f"{ko}.{a}.{t}.se", o[a]["t"][t]["se"], m[b]["t"][t]["se"]))


def q1_v2(c, harm):
    se = float(np.sqrt(c["se_boot"] ** 2 + max(c["seed_var"], F) / 6))
    if c["d"] > Z * se and not harm["d"] < -Z * harm["se"]:
        return "HELPED", se
    return ("HURT" if c["d"] < -Z * se else "UNCLEAR"), se


def q0_v2(m):
    cb, D, H = m["C_base"], m["D"], m["H"]
    if not cb["d"] > Z * cb["se"]:
        return "UNCLEAR"
    if D["d"] > Z * D["se"]:
        return "REDUCED"
    return "NOT REDUCED" if H["d"] > Z * H["se"] else "UNCLEAR"


q0pairs("q0_detail", "q0")
q0pairs("q0_low", "q0_low")
v2 = {}
for k in ("q1", "q1_low", "q2"):
    c, h = mine[k]["c"], mine[k]["harm"]
    v2[k], se2 = q1_v2(c, h)
    pairs.append((f"{k}.d_paksign.d", off[f"{k}_contrast"]["d"], c["d"]))
    pairs.append((f"{k}.d_paksign.se (floored)", off[f"{k}_contrast"]["se"], se2))
    for f in ("d", "se"):
        pairs.append((f"{k}.harm.{f}", off[f"{k}_harm"][f], h[f]))
for a in off["q3"]:
    pairs.append((f"q3.{a}.d", off["q3"][a]["d"], mine["q3"][a]["d"]))
    pairs.append((f"q3.{a}.se", off["q3"][a]["se"], mine["q3"][a]["se"]))
_, hmc_se = q1_v2(hmc, {"d": 0.0, "se": 1.0})
pairs.append(("high_minus_ctrl.d", off["high_minus_ctrl"]["d"], hmc["d"]))
pairs.append(("high_minus_ctrl.se (floored)", off["high_minus_ctrl"]["se"], hmc_se))

role = "joins" if v2["q1"] == "HELPED" and hmc["d"] > 0 else "does not join"
verd = {"q0": (off["q0"], q0_v2(mine["q0"])), "q1": (off["q1"], v2["q1"]), "q2": (off["q2"], v2["q2"]),
        "dose": (off["dose_reading"], mine["dose"]), "role": (off["role"], role),
        **{f"q3.{a}": (off["q3"][a]["reading"], mine["q3"][a]["reading"]) for a in off["q3"]}}
diffs = [(n, x, y) for n, x, y in pairs if abs(x - y) > TOL]
out = {"n_numbers": len(pairs), "n_diff_gt_1e-9": len(diffs), "diffs": diffs[:20],
       "max_abs_diff": max(abs(x - y) for _, x, y in pairs),
       "verdicts scorer / independent": {k: list(v) for k, v in verd.items()},
       "verdict_mismatch": [k for k, (a, b) in verd.items() if str(a) != str(b)],
       "independent high_minus_ctrl": {"d": hmc["d"], "se_floored": hmc_se},
       "independent levels (RR)": levels}
(HERE / "real_crosscheck.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "independent levels (RR)"}, indent=1))
for a in arms:
    print(a, " ".join(f"{t} {levels[a][t]:.4f}" for t in sets))
