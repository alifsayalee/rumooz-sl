"""Recompute the plan's seed-noise floors (0.000420, 0.000522) two ways, check real0's levels against the frozen
Spreadthesign scorer's output, and count bootstrap replicates that draw none of PakSign's words.
    python -I floors.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import indep as IN  # noqa: E402

ROOT = HERE.parents[2]
st = json.loads((ROOT / "results/analysis_st/st_results.json").read_text(encoding="utf-8"))
out = {}


def ds(c, t):
    return np.array(c["t"][t]["d_s"])


# 1) from st_results.json (per-set seed-wise contrasts of the frozen ST scorer)
q1, q2, tot = st["q1_contrast"], st["q2_contrast"], st["st_minus_ctrl"]
two = ("hassan", "paksign")
summ = lambda f: np.mean([f(t) for t in two], axis=0)  # noqa: E731
v = lambda x: float(np.var(x, ddof=1))  # noqa: E731
out["from_st_results"] = {
    "dup-ctrl (Q3 floor)": v(summ(lambda t: ds(tot, t) - ds(q1, t))),
    "mix-pair (Q5 floor)": v(summ(lambda t: ds(q2, t))),
    "st-dup": v(summ(lambda t: ds(q1, t))),
    "st-ctrl": v(summ(lambda t: ds(tot, t))),
    "dup-ctrl, ddof 0": float(np.var(summ(lambda t: ds(tot, t) - ds(q1, t)))),
    "dup-ctrl, 3 sets (hfad too)": float(np.var(np.mean([ds(tot, t) - ds(q1, t) for t in ("hfad",) + two], axis=0), ddof=1)),
}

# 2) from the ST grid's own logits (real0: ctrl, dup, pair = ST bytes; rep = ST st; pair_t = ST mix), own code
exp = IN.expected_clips()
D, co, _ = IN.load_grid(HERE / "grids" / "real0", exp)
A = IN.Agg(exp, co[("ctrl", 0)])
W, P = IN.draws(co[("ctrl", 0)], "interleaved")
IN.DDOF[0] = 0
res = {}
for nm, a, b in [("dup-ctrl", "dup", "ctrl"), ("pair_t(=mix)-pair", "pair_t", "pair"), ("rep(=st)-dup", "rep", "dup"),
                 ("rep(=st)-ctrl", "rep", "ctrl")]:
    c = IN.contrast(A, D, a, b, list(two), "rr", W, P, None)
    res[nm] = {"seed_var": c["seed_var"], "se_boot": c["se_boot"], "d": c["d"]}
out["from_st_grid_logits"] = res

# 3) real0 levels vs the frozen ST scorer's levels (same logits for ctrl / dup / pair, rep = st, pair_t = mix)
chk = {}
for arm, starm in (("ctrl", "ctrl"), ("dup", "dup"), ("pair", "pair"), ("rep", "st"), ("pair_t", "mix")):
    for t, m, key in (("hfad", "rr", "hfad rr"), ("hassan", "rr", "hassan rr"), ("paksign", "rr", "paksign rr"),
                      ("hfad", "top1", "hfad top1"), ("hassan", "top1", "hassan top1"), ("paksign", "top1", "paksign top1"),
                      ("paksign", "top5", "paksign top5"), ("paksign", "t11", "paksign t11")):
        mine = A.point(t, IN.metric_of(D[(arm, t)], m).mean(0))
        chk[f"{arm}={starm} {key}"] = (mine, st["levels"][starm][key], abs(mine - st["levels"][starm][key]))
out["levels_vs_st_scorer_max_abs_diff"] = max(x[2] for x in chk.values())
# 4) undefined replicates: no PakSign word drawn (seed 0, interleaved words / people, class order)
pw = [A.wpos[w] for w in A.pak_words]
hw = [A.wpos[c["word"]] for c in exp["hassan"]]
out["replicates_without_a_paksign_word"] = int((W[:, pw].sum(1) == 0).sum())
out["replicates_without_a_hassan_word"] = int((W[:, hw].sum(1) == 0).sum())
out["min_paksign_word_draws"] = int(W[:, pw].sum(1).min())
# 5) the plan's power statement: SE_boot of the Q3 two-set summary (st - dup) and the floor
sb = res["rep(=st)-dup"]["se_boot"]
se = float(np.sqrt(sb ** 2 + 0.000420 / 6))
out["power"] = {"se_boot_st-dup_two_sets": sb, "SE_with_floor": se, "1.645SE": 1.645 * se, "2.49SE": 2.487 * se}
(HERE / "out" / "floors.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
