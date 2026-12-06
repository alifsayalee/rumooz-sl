"""Description only: stage Y2.2's arms (made-up signers on the 6,420-word model) on the 375 one-signer words, split by
the word groups of the plain shape comparison (results/analysis_same_sign/same_sign.json, plan Addendum 55)."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
gw = json.loads((ROOT / "results/analysis_same_sign/same_sign.json").read_text(encoding="utf-8"))["group_words"]
word_group = {w: g for g, ws in gw.items() for w in ws}
RUNS = {
    "base": ROOT / "results/psl_sent_x_combined_gpu/X1_p0_HFAD3_27658",
    "path": ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-y2b/psl_sent_y2_runs/Y2_big_path_HFAD3_27658",
    "noise": ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-y2b/psl_sent_y2_runs/Y2_big_noise_HFAD3_27658",
}
tab = {}
for arm, d in RUNS.items():
    rows = [json.loads(x) for x in open(d / "decoded.jsonl", encoding="utf-8")]
    rows = [x for x in rows if x.get("test") == "heldout" and x["ref"] in word_group]
    assert len(rows) == 1218, (arm, len(rows))
    for x in rows:
        g = "dictionary found" if word_group[x["ref"]].endswith("dict_found") else "dictionary not found"
        t = tab.setdefault((g, arm), [0, 0, 0])
        t[0] += 1
        t[1] += x["top10"][0] == x["ref"]
        t[2] += x["ref"] in x["top10"][:5]
for g in ("dictionary found", "dictionary not found"):
    for arm in RUNS:
        n, a, b = tab[(g, arm)]
        print(f"{g:22s} {arm:6s} clips {n:4d} | right {a:3d} = {a / n * 100:5.2f} % | in first five {b:3d} = {b / n * 100:5.2f} %")
