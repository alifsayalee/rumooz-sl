"""Compare the frozen scorer's arm_results.json with my_stats.py on every synthetic grid. Reviewer, 23 Nov 2026."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import my_stats as ms  # noqa: E402

TOL = 1e-9
report = {}
for g in sorted(p for p in (HERE / "official").iterdir() if p.is_dir()):
    off = json.loads((g / "arm_results.json").read_text(encoding="utf-8"))
    mine = ms.score(HERE / "grids" / g.name)
    pairs = []

    def q0pairs(key_o, key_m):
        o, m = off[key_o], mine[key_m]
        for a, b in (("cost_base", "C_base"), ("cost_arm", "C_arm"), ("D", "D"), ("H", "H")):
            for f in ("d", "se"):
                pairs.append((f"{key_o}.{a}.{f}", o[a][f], m[b][f]))
            for t in ms.CLEAN:
                pairs.append((f"{key_o}.{a}.{t}.d", o[a]["t"][t]["d"], m[b]["t"][t]["d"]))
                pairs.append((f"{key_o}.{a}.{t}.se", o[a]["t"][t]["se"], m[b]["t"][t]["se"]))

    q0pairs("q0_detail", "q0")
    q0pairs("q0_low", "q0_low")
    for k in ("q1", "q1_low", "q2"):
        for f in ("d", "se"):
            pairs.append((f"{k}.d_paksign.{f}", off[f"{k}_contrast"][f], mine[k]["c"][f]))
            pairs.append((f"{k}.harm.{f}", off[f"{k}_harm"][f], mine[k]["harm"][f]))
    for a in off["q3"]:
        pairs.append((f"q3.{a}.d", off["q3"][a]["d"], mine["q3"][a]["d"]))
        pairs.append((f"q3.{a}.se", off["q3"][a]["se"], mine["q3"][a]["se"]))
    diffs = [(n, x, y) for n, x, y in pairs if abs(x - y) > TOL]
    verd = {"q0": (off["q0"], mine["q0"]["verdict"]), "q1": (off["q1"], mine["q1"]["verdict"]),
            "q2": (off["q2"], mine["q2"]["verdict"]), "q1_low": (off["q1_low"], mine["q1_low"]["verdict"]),
            "dose": (off["dose_reading"], mine["dose"]), "role": (off["role"], mine["role"]),
            **{f"q3.{a}": (off["q3"][a]["reading"], mine["q3"][a]["reading"]) for a in off["q3"]}}
    report[g.name] = {"n_numbers": len(pairs), "n_diff_gt_1e-9": len(diffs), "diffs": diffs[:10],
                      "max_abs_diff": max(abs(x - y) for _, x, y in pairs),
                      "verdicts": verd, "verdict_mismatch": [k for k, (a, b) in verd.items() if a != b],
                      "key_numbers": {"D": off["q0_detail"]["D"]["d"], "SE_D": off["q0_detail"]["D"]["se"],
                                      "C_dup3": off["q0_detail"]["cost_base"]["d"],
                                      "C_sym3": off["q0_detail"]["cost_arm"]["d"],
                                      "H": off["q0_detail"]["H"]["d"], "SE_H": off["q0_detail"]["H"]["se"],
                                      "d_q1": off["q1_contrast"]["d"], "SE_q1": off["q1_contrast"]["se"],
                                      "harm": off["q1_harm"]["d"], "SE_harm": off["q1_harm"]["se"]}}
    print(g.name, report[g.name]["n_numbers"], report[g.name]["n_diff_gt_1e-9"], report[g.name]["max_abs_diff"],
          report[g.name]["verdict_mismatch"], {k: v[0] for k, v in verd.items() if not k.startswith("q3")}, flush=True)
(HERE / "compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
