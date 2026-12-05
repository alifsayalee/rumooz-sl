r"""Independent recount of stage L from the saved answers (own counting, not the scorer).

    .venv\Scripts\python -I scripts\analysis\psl_sent_l_hand_check.py <psl_sent_l_runs> <k0_base_scores dir>
"""
import json
import sys
from pathlib import Path

runs, base = Path(sys.argv[1]), Path(sys.argv[2])
FOLDS = ("P1", "P2", "P3", "P4", "P5")


def rows(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def acc(name):
    f = runs / name / "decoded.jsonl"
    if not f.exists():
        return None
    r = rows(f)
    return sum(x["top1"] == x["ref"] for x in r), len(r)


for variant, arm in (("L1", "K0"), ("L1", "K1"), ("L2", "K0"), ("L3", "K0"), ("L3", "K1")):
    a = [acc(f"{variant}_{arm}_S_{f}_3000") for f in FOLDS]
    if any(x is None for x in a):
        print(variant, arm, "missing runs:", [f for f, x in zip(FOLDS, a) if x is None])
        continue
    print(variant, arm, [f"{c}/{n}" for c, n in a], "mean of the five %.2f" % (sum(100 * c / n for c, n in a) / 5))

tokens = json.load(open(Path(__file__).resolve().parents[2] / "configs/psl_sent/k_splits.json", encoding="utf-8"))["tokens"]
out = {"groups": [], "seeds": [], "base": []}
for f in FOLDS:
    b = {x["id"]: x for x in rows(base / f"{f}.jsonl")}
    sets = {"groups": [f"L4G{i}_K0_S_{f}_3000" for i in (1, 2, 3)], "seeds": [f"L4S{i}_K0_S_{f}_3000" for i in (100, 200, 300)]}
    out["base"].append(100 * sum(tokens[max(range(len(tokens)), key=lambda j: x["scores"][j])] == x["ref"] for x in b.values()) / len(b))
    for kind, names in sets.items():
        members = [{x["id"]: x for x in rows(runs / n / "decoded.jsonl")} for n in names]
        ok = 0
        for cid, x in b.items():
            tot = [x["scores"][j] + sum(m[cid]["scores"][j] for m in members) for j in range(len(tokens))]
            ok += tokens[max(range(len(tokens)), key=lambda j: tot[j])] == x["ref"]
        out[kind].append(100 * ok / len(b))
for k, v in out.items():
    print("L4", k, ["%.2f" % x for x in v], "mean %.2f" % (sum(v) / len(v)))
