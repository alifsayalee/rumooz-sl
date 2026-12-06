"""Cross-check: the 6,420-word model's answers on the 375 one-signer words (base run X1_p0_HFAD3_27658), split by the
word groups of the plain shape comparison (results/analysis_same_sign/same_sign.json)."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
root = Path(__file__).resolve().parents[2]
r = json.loads((root / "results/analysis_same_sign/same_sign.json").read_text(encoding="utf-8"))
gw = r["group_words"]
word_group = {w: g for g, ws in gw.items() for w in ws}
assert len(word_group) == 375
rows = [json.loads(x) for x in open(root / "results/psl_sent_x_combined_gpu/X1_p0_HFAD3_27658/decoded.jsonl", encoding="utf-8")]
print("decoded rows:", len(rows), "| keys:", sorted(rows[0])[:12])
rows = [x for x in rows if x.get("test") == "heldout" and x["ref"] in word_group]
print("held-out clips on the 375 words:", len(rows))
tot = {}
for x in rows:
    g = word_group[x["ref"]]
    t = tot.setdefault(g, [0, 0, 0])
    t[0] += 1
    t[1] += x["top10"][0] == x["ref"]
    t[2] += x["ref"] in x["top10"][:5]
for g, (n, a, b) in sorted(tot.items()):
    print(f"{g:32s} words {len(gw[g]):3d} clips {n:4d} | model right {a:3d} = {a / n * 100:5.2f} % | in first five {b:3d} = {b / n * 100:5.2f} %")
n = sum(t[0] for t in tot.values()); a = sum(t[1] for t in tot.values())
print(f"all: {a} of {n} = {a / n * 100:.2f} %")
found = [g for g in tot if g.endswith("dict_found")]
nf = sum(tot[g][0] for g in found); af = sum(tot[g][1] for g in found)
print(f"dictionary found (49 words): {af} of {nf} = {af / nf * 100:.2f} % | not found (326 words): {a - af} of {n - nf} = {(a - af) / (n - nf) * 100:.2f} %")
