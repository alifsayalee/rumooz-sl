"""v2 cross-check (builder, 23 Nov 2026): run the CHANGED scorer (scripts/arm_stats.py, plan v2) on the reviewer's six
synthetic grids (results/analysis_arm_aug/review/grids/, read only; no real clip is scored) and compare with the
reviewer's own implementation (review/my_stats.py, which implements the v1.1 rules).

Differences caused only by the v2 rules are re-derived from my_stats' OWN numbers and must then agree:
  M2  Q1 / low-dose Q1 / Q2 SE on paksign: sqrt(se_boot^2 + max(seed_var, 0.00077) / 6)
  M3  Q0 verdict: UNCLEAR if C(dup3) <= 1.645 SE; else REDUCED if D > 1.645 SE; else NOT REDUCED if H > 1.645 SE; else
      UNCLEAR
  M2  Q1 / Q2 verdicts recomputed with the floored SE (same HELPED / HURT / UNCLEAR rule)
  M1  role: Q1 (v2) = HELPED and arm_sym3 - ctrl > 0 on paksign (that point estimate is taken from the scorer's
      output: my_stats does not compute it; NOT independently recomputed)
Everything else (every C, D, H with its SE, the harm summaries, Q3, the dose reading) must agree to 1e-9 unchanged.

    .venv\\Scripts\\python -I results\\analysis_arm_aug\\review_v2\\crosscheck_v2.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent / "review"
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(REV))
import arm_common as ac  # noqa: E402
import my_stats as ms  # noqa: E402

spec = importlib.util.spec_from_file_location("arm_stats", ROOT / "scripts" / "arm_stats.py")
st = importlib.util.module_from_spec(spec)
sys.modules["arm_stats"] = st
spec.loader.exec_module(st)

TOL, Z, F = 1e-9, 1.645, ac.Q1_FLOOR


def q0_v2(m):
    cb, D, H = m["C_base"], m["D"], m["H"]
    if not cb["d"] > Z * cb["se"]:
        return "UNCLEAR"
    if D["d"] > Z * D["se"]:
        return "REDUCED"
    return "NOT REDUCED" if H["d"] > Z * H["se"] else "UNCLEAR"


def q1_v2(c, harm):
    se = float(np.sqrt(c["se_boot"] ** 2 + max(c["seed_var"], F) / 6))
    if c["d"] > Z * se and not harm["d"] < -Z * harm["se"]:
        return "HELPED", se
    return ("HURT" if c["d"] < -Z * se else "UNCLEAR"), se


report = {}
grids = sorted(p for p in (REV / "grids").iterdir() if p.is_dir() and not p.name.startswith("_")
               and not p.name.endswith("_ref"))
for g in grids:
    out = HERE / "official" / g.name
    off = st.run(g, out, ref_grid=REV / "grids" / f"{g.name}_ref", check_freeze=False, lm_root=REV / "grids" / "_lm",
                 kaggle_manifest=HERE / "none.json")
    mine = ms.score(g)
    pairs, expected = [], []

    def q0pairs(ko, km):
        o, m = off[ko], mine[km]
        for a, b in (("cost_base", "C_base"), ("cost_arm", "C_arm"), ("D", "D"), ("H", "H")):
            for f in ("d", "se"):
                pairs.append((f"{ko}.{a}.{f}", o[a][f], m[b][f]))
            for t in ms.CLEAN:
                pairs.append((f"{ko}.{a}.{t}.d", o[a]["t"][t]["d"], m[b]["t"][t]["d"]))
                pairs.append((f"{ko}.{a}.{t}.se", o[a]["t"][t]["se"], m[b]["t"][t]["se"]))

    q0pairs("q0_detail", "q0")
    q0pairs("q0_low", "q0_low")
    v2 = {}
    for k in ("q1", "q1_low", "q2"):
        c, h = mine[k]["c"], mine[k]["harm"]
        v, se2 = q1_v2(c, h)
        v2[k] = v
        pairs.append((f"{k}.d_paksign.d", off[f"{k}_contrast"]["d"], c["d"]))
        pairs.append((f"{k}.d_paksign.se (v2: floored, from my_stats' se_boot and seed_var)", off[f"{k}_contrast"]["se"], se2))
        if abs(se2 - c["se"]) > TOL:
            expected.append(f"{k}: SE {c['se']:.6f} (v1.1, no floor) -> {se2:.6f} (v2 floor {F})")
        for f in ("d", "se"):
            pairs.append((f"{k}.harm.{f}", off[f"{k}_harm"][f], h[f]))
    for a in off["q3"]:
        pairs.append((f"q3.{a}.d", off["q3"][a]["d"], mine["q3"][a]["d"]))
        pairs.append((f"q3.{a}.se", off["q3"][a]["se"], mine["q3"][a]["se"]))
    diffs = [(n, x, y) for n, x, y in pairs if abs(x - y) > TOL]
    q0v2 = q0_v2(mine["q0"])
    role_v2 = "joins" if v2["q1"] == "HELPED" and off["high_minus_ctrl"]["d"] > 0 else "does not join"
    verd = {"q0": (off["q0"], q0v2), "q1": (off["q1"], v2["q1"]), "q2": (off["q2"], v2["q2"]),
            "q1_low": (off["q1_low"], None), "dose": (off["dose_reading"], mine["dose"]), "role": (off["role"], role_v2),
            **{f"q3.{a}": (off["q3"][a]["reading"], mine["q3"][a]["reading"]) for a in off["q3"]}}
    old = {"q0": mine["q0"]["verdict"], "q1": mine["q1"]["verdict"], "q2": mine["q2"]["verdict"], "role": mine["role"]}
    for k, v in old.items():
        if v != verd[k][1]:
            expected.append(f"{k}: v1.1 rule {v} -> v2 rule {verd[k][1]}")
    report[g.name] = {"n_numbers": len(pairs), "n_diff_gt_1e-9": len(diffs), "diffs": diffs[:10],
                      "max_abs_diff": max(abs(x - y) for _, x, y in pairs),
                      "verdict_mismatch_v2": [k for k, (a, b) in verd.items() if a != b],
                      "verdicts_v2": {k: v[0] for k, v in verd.items()},
                      "expected_changes_from_v1.1_rules": expected,
                      "q0_label": off["q0_label"], "q0_reason": off["q0_reason"]}
    print(g.name, len(pairs), len(diffs), f"{report[g.name]['max_abs_diff']:.2g}", report[g.name]["verdict_mismatch_v2"],
          {k: v[0] for k, v in verd.items() if not k.startswith("q3")}, "| v1.1 -> v2:", expected, flush=True)
(HERE / "crosscheck_v2.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
