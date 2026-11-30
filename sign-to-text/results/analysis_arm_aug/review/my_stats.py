"""Independent re-implementation of the ARM_AUG_PLAN.md v1.1 §3 / §6 quantities, written from the plan text only
(reviewer, 23 Nov 2026). Does NOT import arm_stats.py, rep_stats.py or arm_common.py. numpy + csv only.

Grid format read: <stem><suffix>__pred.csv (column npz, word_id) + <stem><suffix>__logits.npy (+ <stem>.json for the
class order), stem = <arm>__shots-2__seed-<s>, suffix "" for hfad and "__<set>" otherwise.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
Z = 1.645
N_BOOT = 10000
SEEDS = range(6)
CLEAN = ("hfad", "hassan", "p205")
ELB = {"hfad": "hfad_elb", "hassan": "hassan_elb", "p205": "p205_elb"}
PAKSETS = ("paksign", "paksign_cut")
FLOOR_Q0 = 0.000088


def pak_people() -> dict:
    with open(ROOT / "configs" / "paksign_test.csv", encoding="utf-8") as f:
        return {Path(r["npz_path"]).name: r["signer"] for r in csv.DictReader(f)}


PEOPLE_OF = pak_people()
PEOPLE = sorted(set(PEOPLE_OF.values()))


def rr_file(grid: Path, stem: str, t: str, classes: list[str]) -> dict:
    suf = "" if t == "hfad" else f"__{t}"
    lg = np.load(grid / f"{stem}{suf}__logits.npy").astype(np.float64)
    with open(grid / f"{stem}{suf}__pred.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ci = {c: i for i, c in enumerate(classes)}
    out = {}
    for r, z in zip(rows, lg):
        y = ci[r["word_id"]]
        out[r["npz"]] = (r["word_id"], 1.0 / (1 + int(np.sum(z > z[y]))))
    return out


def load(grid: Path, arms, sets) -> tuple[dict, list[str]]:
    """{arm: {set: (names, words, rr[seed, clip])}} ; clips sorted by file name (same order in twins)."""
    grid = Path(grid)
    classes = None
    R = {}
    for a in arms:
        R[a] = {}
        for t in sets:
            per = []
            for s in SEEDS:
                st = f"{a}__shots-2__seed-{s}"
                if classes is None:
                    classes = json.loads((grid / f"{st}.json").read_text(encoding="utf-8"))["class_order"]
                per.append(rr_file(grid, st, t, classes))
            names = sorted(per[0])
            R[a][t] = (names, [per[0][n][0] for n in names], np.array([[p[n][1] for n in names] for p in per]))
    return R, classes


class Boot:
    """Crossed bootstrap, plan §6: per replicate the 100 word ids drawn with replacement (one draw used in every test
    set), then PakSign's 5 people drawn with replacement. Seed 0, 10,000 replicates."""

    def __init__(self, classes):
        self.wi = {w: i for i, w in enumerate(classes)}
        rng = np.random.default_rng(0)
        nw, npp = len(classes), len(PEOPLE)
        self.W = np.zeros((N_BOOT, nw))
        self.P = np.zeros((N_BOOT, npp))
        for b in range(N_BOOT):
            self.W[b] = np.bincount(rng.integers(0, nw, nw), minlength=nw)
            self.P[b] = np.bincount(rng.integers(0, npp, npp), minlength=npp)

    def value(self, t, names, words, v, boot=False):
        """Set value of per-clip values v. Clean sets: mean over clips (a drawn word brings all its clips, as often as
        drawn). PakSign versions: mean over people of (mean over words of the person-word cell means)."""
        w = np.array([self.wi[x] for x in words])
        Wt = self.W if boot else np.ones((1, len(self.wi)))
        if t not in PAKSETS:
            num = np.zeros(len(self.wi)); den = np.zeros(len(self.wi))
            np.add.at(num, w, v); np.add.at(den, w, 1)
            return (Wt @ num) / (Wt @ den)
        p = np.array([PEOPLE.index(PEOPLE_OF[n]) for n in names])
        Pt = self.P if boot else np.ones((1, len(PEOPLE)))
        per = []
        for j in range(len(PEOPLE)):
            num = np.zeros(len(self.wi)); den = np.zeros(len(self.wi))
            m = p == j
            np.add.at(num, w[m], v[m]); np.add.at(den, w[m], 1)
            cell = np.where(den > 0, num / np.maximum(den, 1), 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                per.append((Wt @ cell) / (Wt @ (den > 0).astype(float)))     # NaN if no word of that person drawn
        per = np.array(per)                                                  # (people, reps)
        ok = np.isfinite(per)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (Pt.T * np.where(ok, per, 0)).sum(0) / (Pt.T * ok).sum(0)


def contrast(B: Boot, items, floor=None) -> dict:
    """items: [(set, names, words, X[seed, clip])] of per-clip DIFFERENCES (linear quantities). d_t = value(set,
    seed-mean of X); summary = mean of items; SE = sqrt(SE_boot^2 + seed term); seed term per set var/6, summary
    max(var, floor)/6 (var of the 6 seed-wise summary values, ddof 1)."""
    per, boots, seeds = {}, [], []
    for t, names, words, X in items:
        d = float(B.value(t, names, words, X.mean(0))[0])
        bt = B.value(t, names, words, X.mean(0), boot=True)
        ds = np.array([float(B.value(t, names, words, X[s])[0]) for s in range(X.shape[0])])
        sv = float(np.var(ds, ddof=1))
        per[t] = {"d": d, "se": float(np.sqrt(np.nanstd(bt) ** 2 + sv / len(ds))), "seed_var": sv}
        boots.append(bt); seeds.append(ds)
    bs, ds = np.mean(boots, 0), np.mean(seeds, 0)
    var = float(np.var(ds, ddof=1))
    s2 = (var if floor is None else max(var, floor)) / len(ds)
    se_b = float(np.nanstd(bs))
    return {"d": float(np.mean([x["d"] for x in per.values()])), "se": float(np.sqrt(se_b ** 2 + s2)),
            "se_boot": se_b, "seed_var": var, "t": per}


def nonlinear_ok(t):  # PakSign aggregation is a ratio of sums, but with fixed cells it is linear in v: safe to difference
    return True


def diff_items(R, a, b, sets, ta=None):
    """arm a on set (or ta[set]) minus arm b on set, paired by clip name."""
    out = []
    for t in sets:
        na, wa, Xa = R[a][(ta or {}).get(t, t)]
        nb, wb, Xb = R[b][t]
        assert na == nb and wa == wb, (a, b, t)
        out.append((t, na, wa, Xa - Xb))
    return out


def cost_items(R, arm, k=1.0, other=None, k2=0.0):
    """k * C(arm) - k2 * C(other) per clean set, C = RR(t) - RR(t_elb)."""
    out = []
    for t in CLEAN:
        n, w, X = R[arm][t]
        ne, we, Xe = R[arm][ELB[t]]
        assert n == ne and w == we
        Y = k * (X - Xe)
        if other:
            n2, w2, X2 = R[other][t]; _, _, X2e = R[other][ELB[t]]
            assert n2 == n
            Y = Y - k2 * (X2 - X2e)
        out.append((t, n, w, Y))
    return out


def score(grid: Path) -> dict:
    arms = ("ctrl", "dup", "arm_sym", "arm_pak", "dup3", "arm_sym3")
    sets = ("hfad", "hassan", "paksign", "p205", "paksign_cut", "hfad_elb", "hassan_elb", "p205_elb")
    R, classes = load(grid, arms, sets)
    B = Boot(classes)
    res = {}

    def q0(arm, base):
        cb = contrast(B, cost_items(R, base))
        ca = contrast(B, cost_items(R, arm))
        D = contrast(B, cost_items(R, base, 1.0, arm, 1.0), floor=FLOOR_Q0)
        H = contrast(B, cost_items(R, arm, 1.0, base, 0.5))
        if D["d"] > Z * D["se"]:
            v = "REDUCED"
        elif cb["d"] > Z * cb["se"] and H["d"] > Z * H["se"]:
            v = "NOT REDUCED"
        else:
            v = "UNCLEAR"
        return {"C_base": cb, "C_arm": ca, "D": D, "H": H, "verdict": v}

    res["q0"] = q0("arm_sym3", "dup3")
    res["q0_low"] = q0("arm_sym", "dup")
    res["q0_low"]["verdict"] = None
    res["dose"] = "dose-response consistent" if res["q0"]["D"]["d"] > res["q0_low"]["D"]["d"] else \
        "dose-response not consistent"

    def q1(a, b, verdict=True):
        c = contrast(B, diff_items(R, a, b, ["paksign"]))
        h = contrast(B, diff_items(R, a, b, ["hassan", "p205"]))
        v = None
        if verdict:
            if c["d"] > Z * c["se"] and not (h["d"] < -Z * h["se"]):
                v = "HELPED"
            elif c["d"] < -Z * c["se"]:
                v = "HURT"
            else:
                v = "UNCLEAR"
        return {"c": c, "harm": h, "verdict": v}

    res["q1"] = q1("arm_sym3", "dup3")
    res["q1_low"] = q1("arm_sym", "dup", verdict=False)
    res["q2"] = q1("arm_pak", "dup")
    res["q3"] = {}
    for a in arms:
        n1, w1, X1 = R[a]["paksign_cut"]; n0, w0, X0 = R[a]["paksign"]
        assert n1 == n0
        c = contrast(B, [("paksign_cut", n1, w1, X1 - X0)])
        c["reading"] = "cutting helps" if c["d"] > Z * c["se"] else "cutting costs" if c["d"] < -Z * c["se"] else \
            "no clear effect"
        res["q3"][a] = c
    res["role"] = "joins" if res["q1"]["verdict"] == "HELPED" else "does not join"
    return res


if __name__ == "__main__":
    r = score(Path(sys.argv[1]))
    print(json.dumps({k: (v if not isinstance(v, dict) else "...") for k, v in r.items()}))
