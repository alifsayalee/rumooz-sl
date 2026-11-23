"""Build synthetic grids (format of tests/test_arm.py's _fake_grid, reused as the generator only) and run the frozen
scorer arm_stats.run on them (check_freeze=False: synthetic only). Reviewer, 23 Nov 2026. No real clip is scored."""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("test_arm", ROOT / "tests" / "test_arm.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
st = T._script("arm_stats")

SCEN = {
    "s1_helped_reduced": dict(eff={("arm_sym3", "paksign"): 1.5, ("arm_sym3", "paksign_cut"): 1.5,
                                   ("arm_pak", "paksign"): 1.5}, cost={"ctrl": 1.0, "dup": 1.0, "dup3": 1.0,
                                                                     "arm_sym": 0.6, "arm_pak": 0.0, "arm_sym3": 0.0}),
    "s2_null": dict(),
    "s3_notreduced_hurt": dict(eff={("arm_sym3", "paksign"): -1.5}, cost={a: 1.0 for a in ("ctrl", "dup", "dup3", "arm_sym", "arm_pak", "arm_sym3")}),
    "s4_gain_with_harm_partial": dict(eff={("arm_sym3", "paksign"): 1.5, ("arm_sym3", "hassan"): -1.5,
                                           ("arm_sym3", "p205"): -1.5}, cost={"dup3": 1.2, "arm_sym3": 0.7, "dup": 1.0}),
    "s5_edge_negative_cost": dict(eff={("ctrl", "paksign_cut"): 1.0}, cost={"dup3": 0.0, "arm_sym3": -1.0}),
    "s6_borderline": dict(eff={("arm_sym3", "paksign"): 0.35, ("arm_pak", "paksign"): -0.35},
                          cost={"dup3": 0.5, "arm_sym3": 0.3, "dup": 0.5, "arm_sym": 0.45}),
}
which = sys.argv[1:] or list(SCEN)
lm = T._fake_landmarks(HERE / "grids" / "_lm")
for name in which:
    g = T._fake_grid(HERE / "grids" / name, st, lm, **SCEN[name])
    ref = T._fake_ref(g, HERE / "grids" / f"{name}_ref")
    out = HERE / "official" / name
    res = st.run(g, out, ref_grid=ref, check_freeze=False, lm_root=lm, kaggle_manifest=HERE / "none.json")
    print(name, res["q0"], res["q1"], res["q2"], res["role"], flush=True)
