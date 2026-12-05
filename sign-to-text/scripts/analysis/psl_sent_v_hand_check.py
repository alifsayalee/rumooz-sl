r"""Independent recount of stage V from the saved answers (own counting, not the scorer).

    .venv\Scripts\python -I scripts\analysis\psl_sent_v_hand_check.py <psl_sent_v_runs>

Base lines are read from the stage W run folders, results/psl_sent/stage_v/k1_base_scores and the stage L L3_K1 runs.
A vote = the sum of the members' score lists per clip; the answer is the first index with the highest sum.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
runs = Path(sys.argv[1])
W = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-w/psl_sent_w_runs"
LR = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-l/psl_sent_l_runs"
K1 = ROOT / "results/psl_sent/stage_v/k1_base_scores"
PAK_TOKENS = json.load(open(ROOT / "configs/psl_sent/k_splits.json", encoding="utf-8"))["tokens"]


def rows(p):
    return {r["id"]: r for r in (json.loads(x) for x in open(p, encoding="utf-8") if x.strip())}


def run(d):
    d = Path(d)
    if not (d / "done.json").exists():
        return None
    toks = json.load(open(d / "settings.json", encoding="utf-8"))["tokens"]
    return toks, rows(d / "decoded.jsonl")


def best(sc):
    return max(range(len(sc)), key=lambda j: (sc[j], -j))


def single(m):
    toks, r = m
    return sum(toks[best(x["scores"])] == x["ref"] for x in r.values()), len(r)


def vote(members):
    if any(m is None for m in members):
        return None
    toks = members[0][0]
    assert all(m[0] == toks for m in members), "token order differs"
    ids = sorted(members[0][1])
    assert all(sorted(m[1]) == ids for m in members), "clip ids differ"
    ok = {}
    for i in ids:
        tot = [sum(m[1][i]["scores"][j] for m in members) for j in range(len(toks))]
        ok[i] = toks[best(tot)] == members[0][1][i]["ref"]
    return ok


def show(label, base, members):
    v = vote(members)
    if v is None or base is None:
        print(f"  {label}: missing runs")
        return None
    toks, br = base
    bok = {i: toks[best(x['scores'])] == x["ref"] for i, x in br.items()}
    right = sum(1 for i in v if v[i] and not bok[i])
    wrong = sum(1 for i in v if bok[i] and not v[i])
    k, n = sum(v.values()), len(v)
    print(f"  {label}: {k}/{n} = {100 * k / n:.2f} %   turned right {right}, turned wrong {wrong}")
    return 100 * k / n


def pct(m):
    if m is None:
        return None
    k, n = single(m)
    return 100 * k / n


def one(label, m):
    if m is None:
        print(f"  {label}: missing")
        return
    k, n = single(m)
    print(f"  {label}: {k}/{n} = {100 * k / n:.2f} %")


def mean(xs):
    return None if any(x is None for x in xs) else sum(xs) / len(xs)


def fm(x):
    return "missing" if x is None else f"{x:.2f}"


print("== W34, 26 training signers")
base = run(W / "W1_c1_n26_o0_3000")
v = {k: run(runs / f"V1_{k}_n26_o0_3000") for k in ("B", "F", "G1", "G2", "G3", "S100", "S200", "S300", "FG1", "FG2", "FG3")}
one("base line (stage W run)", base)
for k, m in v.items():
    one(k, m)
show("seeds vote", base, [base, v["S100"], v["S200"], v["S300"]])
show("groups vote", base, [base, v["G1"], v["G2"], v["G3"]])
show("filled groups vote", base, [v["F"], v["FG1"], v["FG2"], v["FG3"]])
show("seeds vote with B", v["B"], [v["B"], v["S100"], v["S200"], v["S300"]])
show("groups vote with B", v["B"], [v["B"], v["G1"], v["G2"], v["G3"]])

print("== W34, 8 training signers")
acc = {k: [] for k in ("base", "F", "G1", "G2", "G3", "S100", "S200", "S300", "seeds", "groups")}
for o in (0, 1, 2):
    print(f" order {o}")
    base = run(W / f"W1_c1_n08_o{o}_3000")
    v = {k: run(runs / f"V1_{k}_n08_o{o}_3000") for k in ("F", "G1", "G2", "G3", "S100", "S200", "S300")}
    one("base line", base)
    acc["base"].append(pct(base))
    for k, m in v.items():
        one(k, m)
        acc[k].append(pct(m))
    acc["seeds"].append(show("seeds vote", base, [base, v["S100"], v["S200"], v["S300"]]))
    acc["groups"].append(show("groups vote", base, [base, v["G1"], v["G2"], v["G3"]]))
print(" means of the three orders:", {k: fm(mean(x)) for k, x in acc.items()})

print("== PakSign from the PSL model (K1), signer never seen")
names = ("base", "fill", "G1", "G2", "G3", "S100", "S200", "S300", "FG1", "FG2", "FG3", "seeds", "groups", "filled groups")
acc = {k: [] for k in names}
for f in ("P1", "P2", "P3", "P4", "P5"):
    print(f" signer {f}")
    base = (PAK_TOKENS, rows(K1 / f"{f}.jsonl"))
    fill = run(LR / f"L3_K1_S_{f}_3000")
    v = {k: run(runs / f"V2_{k}_K1_S_{f}_3000") for k in ("G1", "G2", "G3", "S100", "S200", "S300", "FG1", "FG2", "FG3")}
    one("base line (stage K K1)", base)
    one("filling (stage L L3_K1)", fill)
    acc["base"].append(pct(base))
    acc["fill"].append(pct(fill))
    for k, m in v.items():
        one(k, m)
        acc[k].append(pct(m))
    acc["seeds"].append(show("seeds vote", base, [base, v["S100"], v["S200"], v["S300"]]))
    acc["groups"].append(show("groups vote", base, [base, v["G1"], v["G2"], v["G3"]]))
    acc["filled groups"].append(show("filled groups vote", base, [fill, v["FG1"], v["FG2"], v["FG3"]]))
print(" means of the five signers:", {k: fm(mean(x)) for k, x in acc.items()})
