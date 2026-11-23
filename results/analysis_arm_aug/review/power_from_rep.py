"""Power side-check from ALREADY-SAVED person205-grid logits (no new scoring): dup - ctrl (100 duplicated take-1 clips)
on hfad, hassan, p205, paksign, with the plan's SE machinery (my_stats.py). Reviewer, 23 Nov 2026."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import my_stats as ms  # noqa: E402

G = ms.ROOT / "results" / "kaggle_alifsayali_rumooz-rep-ft" / "results" / "rep_grid"
R, classes = ms.load(G, ("ctrl", "dup"), ("hfad", "hassan", "p205", "paksign"))
B = ms.Boot(classes)
out = {}
for t in ("paksign", "hfad", "hassan", "p205"):
    c = ms.contrast(B, ms.diff_items(R, "dup", "ctrl", [t]))
    out[t] = {k: c[k] for k in ("d", "se", "se_boot", "seed_var")}
h = ms.contrast(B, ms.diff_items(R, "dup", "ctrl", ["hassan", "p205"]))
out["hassan+p205"] = {k: h[k] for k in ("d", "se", "se_boot", "seed_var")}
# paired-by-seed correlation of per-clip RR between dup and ctrl on PakSign (how much seeds share)
for t in ("paksign",):
    a, b = R["dup"][t][2], R["ctrl"][t][2]
    out[f"{t}_clip_corr_dup_ctrl_seedmean"] = float(np.corrcoef(a.mean(0), b.mean(0))[0, 1])
print(json.dumps(out, indent=1))
(Path(__file__).resolve().parent / "power_from_rep.json").write_text(json.dumps(out, indent=1))
