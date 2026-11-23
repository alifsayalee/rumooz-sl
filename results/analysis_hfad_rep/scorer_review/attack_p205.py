"""Re-check attack 37 with a NaN-aware comparison of every number in rep_results.json and REP.md."""
import contextlib, importlib.util, io, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("rep_stats", ROOT / "scripts/rep_stats.py")
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs); rc = rs.rc
PRES = {t: {"clips": rc.EXPECTED_N[t], "frames": {"all": 1, "rest": 1, "raised": 0},
            **{f"{s}_{k}": 0.5 for s in ("left", "right") for k in ("all", "rest", "raised")}} for t in rc.TESTS}
def run(g, o):
    with contextlib.redirect_stdout(io.StringIO()):
        rs.run(g, o, ref_grid=HERE / "grids/syn_helped_ref", check_freeze=False, presence=PRES)
    return (o / "rep_results.json").read_text(encoding="utf-8"), (o / "REP.md").read_text(encoding="utf-8")
w = HERE / "attack_work2"; shutil.rmtree(w, ignore_errors=True)
g = w / "g"; shutil.copytree(HERE / "grids/syn_helped", g)
a_json, a_md = run(g, w / "o1")
for arm in ("rep", "rep_t"):
    for s in range(6):
        for t in ("p205", "p205_cut"):
            lp = g / f"{rc.stem(arm, s)}__{t}__logits.npy"; x = np.load(lp); x[:] = 0; x[:, 0] = 1e3; np.save(lp, x)
b_json, b_md = run(g, w / "o2")
print("rep_results.json identical text:", a_json == b_json, "| REP.md identical:", a_md == b_md)
shutil.rmtree(w, ignore_errors=True)
