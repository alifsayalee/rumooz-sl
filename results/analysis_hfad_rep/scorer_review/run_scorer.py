"""Run the scorer under review (check_freeze=False, as tests/test_rep.py does) on a grid; write its outputs to <out>.
    python -I run_scorer.py <grid> <out> [<ref_grid>|default] [<lm_root>|default] [presence:fake|real]"""
import importlib.util, io, contextlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("rep_stats", ROOT / "scripts/rep_stats.py")
m = importlib.util.module_from_spec(spec); sys.modules["rep_stats"] = m; spec.loader.exec_module(m)
import rep_common as rc
kw = {}
if len(sys.argv) > 3 and sys.argv[3] != "default": kw["ref_grid"] = Path(sys.argv[3])
if len(sys.argv) > 4 and sys.argv[4] != "default": kw["lm_root"] = Path(sys.argv[4])
pres = sys.argv[5] if len(sys.argv) > 5 else "fake"
if pres == "fake":
    kw["presence"] = {t: {"clips": rc.EXPECTED_N[t], "frames": {"all": 1, "rest": 1, "raised": 0},
                          **{f"{s}_{k}": 0.5 for s in ("left", "right") for k in ("all", "rest", "raised")}} for t in rc.TESTS}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        res = m.run(Path(sys.argv[1]), Path(sys.argv[2]), check_freeze=False, **kw)
except SystemExit as e:
    print("SCORER REFUSED:", e)
    sys.exit(3)
print("SCORER", "Q1:", res["stage1"]["q1"], "| Q3:", res["q3"], "| Q5:", res["q5"], "| Q4:", res["q4_helps_tasks"],
      res["q4_costs_old"], "| role:", res["role"], "| repro:", res["reproduction"], "| ties:", res["ties"])
