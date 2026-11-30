"""Reviewer's OWN implementation of docs/ml/HFAD_REP_PLAN.md v3 (Stage 1: Q1, Q2; Stage 2: Q3, Q4, Q5, role decision,
decision-relevant "also reported" items), written from the plan text (and the Spreadthesign plan §5-§6 it points to,
and the PakSign plan's definition of "cell-weighted"). It does NOT import or copy scripts/rep_stats.py or
scripts/rep_common.py. numpy + stdlib only.

    .venv\\Scripts\\python -I indep.py <grid> <out.json> [--rng interleaved|blocked|<other>] [--q1-boot shared|fresh]

Conventions chosen from the plan text (each is an assumption where the plan is silent; see the report):
- rank of the true word = 1 + number of classes with a strictly larger logit (ties counted and reported);
  RR = 1 / rank; top-1 = rank 1; top-5 = rank <= 5; 11-way top-1 = rank 1 among PakSign's 11 words.
- per clip: mean over the 6 seeds. Per test set: mean over clips, PakSign: mean over its 5 people of the mean over
  words of (person, word) cell means (PakSign plan: "equal weight per cell").
- crossed bootstrap: 10,000 replicates, seed 0; each replicate draws the 100 word ids (class order) with replacement
  and PakSign's 5 people with replacement; a word drawn k times weighs k in every test set (cell weights for PakSign).
- seed variance: sample variance (ddof 1) of the 6 seed-wise contrasts; seed term = var / 6 (summary: max(var,
  floor) / 6 for Q3 / Q5); SE = sqrt(SD_boot^2 + seed term); SD_boot with ddof 1 over the defined replicates.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ARMS = ["ctrl", "dup", "rep", "pair", "pair_t", "dup_t", "rep_t"]
SHOTS = {"ctrl": 2, "dup": 2, "rep": 2, "pair": 0, "pair_t": 0, "dup_t": 0, "rep_t": 0}
TESTS = ["hfad", "hassan", "paksign", "hfad_t", "hassan_t", "p205", "p205_cut"]
TRAINED_ON_P205 = {"rep", "rep_t"}
SEEDS = list(range(6))
R = 10_000
Z = 1.645
FLOOR_Q3, FLOOR_Q5 = 0.000420, 0.000522


def rows(rel):
    with open(ROOT / rel, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


def base(p):
    return p.replace("\\", "/").rsplit("/", 1)[-1]


def norm_frame(x):
    x = (x or "").strip()
    return None if x in ("", "None", "none", "null") else int(float(x))


def expected_clips():
    """{test: [ {word, base, start, end, person} ]} from the frozen test lists (the plan's §3 table)."""
    out = {}
    out["hfad"] = [dict(word=r["word_id"], base=base(r["hfad_path"]).replace(".mp4", ".npz"), start=None, end=None,
                        person="hfad") for r in rows("configs/test_pairs_100.csv")]
    out["hassan"] = [dict(word=r["word_id"], base=base(r["npz_path"]), start=norm_frame(r["start_frame"]),
                          end=norm_frame(r["end_frame"]), person="hassan") for r in rows("configs/hassan_test_pairs.csv")]
    for t, rel in [("paksign", "configs/paksign_test.csv"), ("hfad_t", "configs/rep_test_hfad_t.csv"),
                   ("hassan_t", "configs/rep_test_hassan_t.csv"), ("p205", "configs/rep_test_p205.csv"),
                   ("p205_cut", "configs/rep_test_p205_cut.csv")]:
        out[t] = [dict(word=r["word_id"], base=base(r["npz_path"]), start=norm_frame(r["start_frame"]),
                       end=norm_frame(r["end_frame"]), person=r["signer"]) for r in rows(rel)]
    return out


def stem(arm, s):
    return f"{arm}__shots-{SHOTS[arm]}__seed-{s}"


def suffix(t):
    return "" if t == "hfad" else f"__{t}"


class Refused(Exception):
    pass


def load_grid(grid: Path, exp):
    """-> per (arm, test): dict(rank (6,n), top1pred (6,n) word ids) aligned to the expected clip order."""
    grid = Path(grid)
    data, class_orders, ties = {}, {}, 0
    for arm in ARMS:
        for t in TESTS:
            if arm in TRAINED_ON_P205 and t in ("p205", "p205_cut"):
                continue
            ranks, preds = [], []
            for s in SEEDS:
                st = stem(arm, s)
                js = json.loads((grid / f"{st}.json").read_text(encoding="utf-8"))
                if js.get("condition") != arm or int(js.get("seed")) != s:
                    raise Refused(f"{st}: json says {js.get('condition')} seed {js.get('seed')}")
                classes = [str(c) for c in js["class_order"]]
                class_orders[(arm, s)] = classes
                cid = {c: i for i, c in enumerate(classes)}
                lg = np.load(grid / f"{st}{suffix(t)}__logits.npy", allow_pickle=False).astype(np.float64)
                with open(grid / f"{st}{suffix(t)}__pred.csv", encoding="utf-8", newline="") as f:
                    pr = list(csv.DictReader(f))
                if lg.shape != (len(pr), len(classes)):
                    raise Refused(f"{st} {t}: logits {lg.shape} vs {len(pr)} rows x {len(classes)} classes")
                if not np.all(np.isfinite(lg)):
                    raise Refused(f"{st} {t}: non-finite logits")
                idx = {}
                for i, r in enumerate(pr):
                    k = (r["word_id"], base(r["npz"]))
                    if k in idx:
                        raise Refused(f"{st} {t}: duplicate clip {k}")
                    idx[k] = i
                e = exp[t]
                if set(idx) != {(c["word"], c["base"]) for c in e} or len(pr) != len(e):
                    raise Refused(f"{st} {t}: clip set differs from the frozen list ({len(pr)} vs {len(e)})")
                order = []
                for c in e:
                    i = idx[(c["word"], c["base"])]
                    r = pr[i]
                    if "start_frame" in r and (norm_frame(r["start_frame"]), norm_frame(r["end_frame"])) != (c["start"], c["end"]):
                        raise Refused(f"{st} {t}: {c['base']} cut {r['start_frame']}-{r['end_frame']} vs list "
                                      f"{c['start']}-{c['end']}")
                    order.append(i)
                lg = lg[order]
                true = np.array([cid[c["word"]] for c in e])
                tl = lg[np.arange(len(e)), true]
                rank = 1 + (lg > tl[:, None]).sum(1)
                ties += int(((lg == tl[:, None]).sum(1) - 1 > 0).sum())
                ranks.append(rank)
                preds.append(np.array([classes[j] for j in lg.argmax(1)]))
                if t == "paksign":
                    data.setdefault(("_pak11", arm), []).append(lg)
            data[(arm, t)] = dict(rank=np.array(ranks), pred=np.array(preds))
    # 11-way on PakSign
    pak_words = sorted({c["word"] for c in exp["paksign"]})
    for arm in ARMS:
        r11 = []
        for s, lg in enumerate(data.pop(("_pak11", arm))):
            classes = class_orders[(arm, s)]
            cols = [classes.index(w) for w in pak_words]
            sub = lg[:, cols]
            true = np.array([pak_words.index(c["word"]) for c in exp["paksign"]])
            tl = sub[np.arange(len(true)), true]
            r11.append(1 + (sub > tl[:, None]).sum(1))
        data[(arm, "paksign")]["rank11"] = np.array(r11)
    return data, class_orders, ties


class Agg:
    """Per test set aggregation with optional bootstrap weights (word counts W (R,100), person counts P (R,5))."""

    def __init__(self, exp, word_order):
        self.exp = exp
        self.wpos = {w: i for i, w in enumerate(word_order)}
        self.nw = len(word_order)
        pk = exp["paksign"]
        self.persons = sorted({c["person"] for c in pk})
        self.pak_words = sorted({c["word"] for c in pk})

    def point(self, t, v, words=None):
        """v: (n,) per clip (seed-averaged or one seed). words: optional subset of word ids to restrict to."""
        e = self.exp[t]
        keep = np.array([words is None or c["word"] in words for c in e])
        if t != "paksign":
            return float(v[keep].mean()) if keep.any() else float("nan")
        pv = []
        for p in self.persons:
            cells = []
            for w in self.pak_words:
                m = np.array([c["person"] == p and c["word"] == w for c in e]) & keep
                if m.any():
                    cells.append(v[m].mean())
            pv.append(np.mean(cells) if cells else np.nan)
        return float(np.mean(pv))

    def person_points(self, v):
        e = self.exp["paksign"]
        out = {}
        for p in self.persons:
            cells = []
            for w in self.pak_words:
                m = np.array([c["person"] == p and c["word"] == w for c in e])
                if m.any():
                    cells.append(v[m].mean())
            out[p] = float(np.mean(cells))
        return out

    def boot(self, t, v, W, P):
        """-> (R,) bootstrap replicate values (nan where undefined)."""
        e = self.exp[t]
        wi = np.array([self.wpos[c["word"]] for c in e])
        if t != "paksign":
            Wc = W[:, wi]
            den = Wc.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(den > 0, (Wc @ v) / np.where(den > 0, den, 1), np.nan)
        C = np.zeros((len(self.persons), self.nw))
        M = np.zeros_like(C)
        for pi, p in enumerate(self.persons):
            for w in self.pak_words:
                m = np.array([c["person"] == p and c["word"] == w for c in e])
                if m.any():
                    C[pi, self.wpos[w]] = v[m].mean()
                    M[pi, self.wpos[w]] = 1
        num, den = W @ C.T, W @ M.T  # (R, 5)
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        return (val * P).sum(1) / P.sum(1)


def draws(word_order, mode="interleaved", seed=0, n_persons=5):
    rng = np.random.default_rng(seed)
    nw = len(word_order)
    W = np.zeros((R, nw))
    P = np.zeros((R, n_persons))
    if mode == "interleaved":
        for r in range(R):
            np.add.at(W[r], rng.integers(0, nw, nw), 1)
            np.add.at(P[r], rng.integers(0, n_persons, n_persons), 1)
    elif mode == "blocked":
        wi = rng.integers(0, nw, (R, nw))
        pi = rng.integers(0, n_persons, (R, n_persons))
        for r in range(R):
            np.add.at(W[r], wi[r], 1)
            np.add.at(P[r], pi[r], 1)
    elif mode == "words_only":
        for r in range(R):
            np.add.at(W[r], rng.integers(0, nw, nw), 1)
        P[:] = 1
    else:
        raise ValueError(mode)
    return W, P


DDOF = [1]


def sd(x, ddof=None):
    ddof = DDOF[0] if ddof is None else ddof
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=ddof)), int(R - len(x))


def contrast(A, D, a, b, tests, metric, W, P, floor=None, words=None):
    """a - b on `tests` (summary = equal-weight mean). metric: 'rr' | 'top1'."""
    per = {}
    boots, seeds_sum = [], np.zeros(len(SEEDS))
    for t in tests:
        va, vb = metric_of(D[(a, t)], metric), metric_of(D[(b, t)], metric)
        diff = va.mean(0) - vb.mean(0)
        d = A.point(t, diff, words)
        bt = A.boot(t, diff, W, P) if words is None else None
        ds = np.array([A.point(t, va[s] - vb[s], words) for s in SEEDS])
        sv = float(np.var(ds, ddof=1))
        sb, nund = sd(bt) if bt is not None else (float("nan"), 0)
        per[t] = dict(d=d, se_boot=sb, seed_var=sv, d_s=ds.tolist(), se=float(np.sqrt(sb ** 2 + sv / 6)),
                      n_undefined=nund)
        if bt is not None:
            boots.append(bt)
        seeds_sum += ds
    d = float(np.mean([per[t]["d"] for t in tests]))
    out = dict(a=a, b=b, metric=metric, tests=list(tests), t=per, d=d)
    if words is None:
        bt = np.mean(boots, axis=0)
        ds = seeds_sum / len(tests)
        sv = float(np.var(ds, ddof=1))
        sterm = (max(sv, floor) if floor is not None else sv) / 6
        sb, nund = sd(bt)
        out.update(se_boot=sb, seed_var=sv, seed_term=sterm, d_s=ds.tolist(), se=float(np.sqrt(sb ** 2 + sterm)),
                   n_undefined=nund)
    return out


def metric_of(x, metric):
    if metric == "rr":
        return 1.0 / x["rank"]
    if metric == "top1":
        return (x["rank"] == 1).astype(float)
    if metric == "top5":
        return (x["rank"] <= 5).astype(float)
    if metric == "t11":
        return (x["rank11"] == 1).astype(float)
    raise ValueError(metric)


def rule(c, tests):
    d, se = c["d"], c["se"]
    pos = all(c["t"][t]["d"] > 0 for t in tests)
    neg = all(c["t"][t]["d"] < 0 for t in tests)
    clear_neg = any(c["t"][t]["d"] < -Z * c["t"][t]["se"] for t in tests)
    clear_pos = any(c["t"][t]["d"] > Z * c["t"][t]["se"] for t in tests)
    if d > Z * se and pos and not clear_neg:
        return "HELPED"
    if d < -Z * se and neg and not clear_pos:
        return "HURT"
    return "UNCLEAR"


def main(argv):
    grid, out = Path(argv[0]), Path(argv[1])
    mode = "interleaved"
    q1boot = "shared"
    word_order_kind = "class_order"
    ddof_boot = 1
    a = argv[2:]
    for i, x in enumerate(a):
        if x == "--rng":
            mode = a[i + 1]
        if x == "--q1-boot":
            q1boot = a[i + 1]
        if x == "--word-order":
            word_order_kind = a[i + 1]
        if x == "--ddof":
            DDOF[0] = int(a[i + 1])
    exp = expected_clips()
    D, class_orders, ties = load_grid(grid, exp)
    co = class_orders[("ctrl", 0)]
    if any(v != co for v in class_orders.values()):
        mixed_class_order = True
    else:
        mixed_class_order = False
    word_order = co if word_order_kind == "class_order" else sorted(co)
    A = Agg(exp, word_order)
    W, P = draws(word_order, mode)
    if q1boot == "shared":
        W1 = W
    else:
        W1, _ = draws(word_order, "words_only")
    res = dict(ties=ties, mixed_class_order=mixed_class_order, rng=mode, q1_boot=q1boot, ddof=DDOF[0])

    # ---------- Stage 1 (ctrl only)
    def paired(t_new, t_old, arm="ctrl", metric="rr", Wb=W1):
        va, vb = metric_of(D[(arm, t_new)], metric), metric_of(D[(arm, t_old)], metric)
        # the expected lists are in the same word order? pair by word id explicitly
        e_new, e_old = exp[t_new], exp[t_old]
        pos_old = {c["word"]: i for i, c in enumerate(e_old)}
        assert len(pos_old) == len(e_old)
        idx = np.array([pos_old[c["word"]] for c in e_new])
        diff_s = va - vb[:, idx]                 # (6, n) aligned on t_new's order
        return diff_s, t_new

    q1 = {}
    boots, dss = [], []
    for name, tn, to in [("H", "hfad_t", "hfad"), ("S", "hassan_t", "hassan")]:
        diff_s, t = paired(tn, to)
        d = A.point(t, diff_s.mean(0))
        bt = A.boot(t, diff_s.mean(0), W1, np.ones((R, 5)))
        ds = np.array([A.point(t, diff_s[s]) for s in SEEDS])
        sb, nund = sd(bt)
        sv = float(np.var(ds, ddof=1))
        q1[name] = dict(d=d, se_boot=sb, seed_var=sv, d_s=ds.tolist(), se=float(np.sqrt(sb ** 2 + sv / 6)))
        boots.append(bt)
        dss.append(ds)
    bt = (boots[0] + boots[1]) / 2
    ds = (dss[0] + dss[1]) / 2
    sb, _ = sd(bt)
    sv = float(np.var(ds, ddof=1))
    se = float(np.sqrt(sb ** 2 + sv / 6))
    d = (q1["H"]["d"] + q1["S"]["d"]) / 2
    q1.update(d=d, se_boot=sb, seed_var=sv, d_s=ds.tolist(), se=se, mde=2.49 * se)
    q1["verdict"] = ("the Tasks extractor costs accuracy" if d < -Z * se else
                     "it gains" if d > Z * se else "no clear extractor effect")
    res["q1"] = q1

    # Q2
    q2 = {"levels": {}, "gaps": {}}
    for t in ("p205", "p205_cut", "hfad", "hfad_t"):
        v = metric_of(D[("ctrl", t)], "rr").mean(0)
        lv = A.point(t, v)
        bt = A.boot(t, v, W1, np.ones((R, 5)))
        bt = bt[np.isfinite(bt)]
        q2["levels"][t] = dict(rr=lv, lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5)))
    for name, ta, tb in [("p205-hfad_t", "p205", "hfad_t"), ("hfad_t-hfad", "hfad_t", "hfad"),
                         ("p205_cut-p205", "p205_cut", "p205")]:
        diff_s, t = paired(ta, tb)
        d = A.point(t, diff_s.mean(0))
        bt = A.boot(t, diff_s.mean(0), W1, np.ones((R, 5)))
        ds = np.array([A.point(t, diff_s[s]) for s in SEEDS])
        sb, _ = sd(bt)
        sv = float(np.var(ds, ddof=1))
        q2["gaps"][name] = dict(d=d, se_boot=sb, seed_var=sv, se=float(np.sqrt(sb ** 2 + sv / 6)))
    clean46 = {r["word_id"] for r in rows("configs/rep_select.csv") if r["same_sign"] == "same"}
    for t in ("p205", "p205_cut"):
        t1 = metric_of(D[("ctrl", t)], "top1").mean(0)
        q2["levels"][t]["top1_all"] = A.point(t, t1)
        q2["levels"][t]["top1_clean46"] = A.point(t, t1, clean46)
        q2["levels"][t]["n_clean"] = sum(c["word"] in clean46 for c in exp[t])
    # per-word table for p205: mean rank over seeds
    q2["p205_rank"] = {c["word"]: float(D[("ctrl", "p205")]["rank"][:, i].mean()) for i, c in enumerate(exp["p205"])}
    q2["p205_mean_rr"] = {c["word"]: float((1.0 / D[("ctrl", "p205")]["rank"][:, i]).mean()) for i, c in enumerate(exp["p205"])}
    res["q2"] = q2

    # ---------- Stage 2
    q3 = contrast(A, D, "rep", "dup", ["hassan", "paksign"], "rr", W, P, FLOOR_Q3)
    q3["verdict"] = rule(q3, ["hassan", "paksign"])
    q5 = contrast(A, D, "rep_t", "dup_t", ["hassan_t", "paksign"], "rr", W, P, FLOOR_Q5)
    q5["verdict"] = rule(q5, ["hassan_t", "paksign"])
    res["q3"], res["q5"] = q3, q5

    # Q4: f_t per test set, two group means (no floor)
    q4 = {"t": {}}
    for t in TESTS:
        c = contrast(A, D, "pair_t", "pair", [t], "rr", W, P, None)
        q4["t"][t] = c["t"][t]
    for g, ts in [("tasks", ["hfad_t", "hassan_t", "p205"]), ("old", ["hfad", "hassan", "paksign"])]:
        c = contrast(A, D, "pair_t", "pair", ts, "rr", W, P, None)
        q4[g] = dict(d=c["d"], se_boot=c["se_boot"], seed_var=c["seed_var"], se=c["se"], d_s=c["d_s"])
    q4["tasks_helps_tasks"] = bool(q4["tasks"]["d"] > Z * q4["tasks"]["se"])
    q4["tasks_costs_old"] = bool(q4["old"]["d"] < -Z * q4["old"]["se"])
    res["q4"] = q4

    # role decision
    harm = {}
    for t in ("hassan", "paksign"):
        c = contrast(A, D, "rep", "ctrl", [t], "top1", W, P, None)["t"][t]
        harm[t] = dict(d=c["d"], se=c["se"], se_boot=c["se_boot"], seed_var=c["seed_var"],
                       harm=bool(c["d"] < -Z * c["se"]))
    res["harm_top1"] = harm
    res["role"] = "training" if q3["verdict"] == "HELPED" and not any(h["harm"] for h in harm.values()) else "test"

    # also reported
    rc_ = contrast(A, D, "rep", "ctrl", ["hassan", "paksign"], "rr", W, P, FLOOR_Q3)
    res["rep_minus_ctrl"] = dict(d=rc_["d"], se=rc_["se"], se_boot=rc_["se_boot"], seed_var=rc_["seed_var"],
                                 t={t: rc_["t"][t] for t in rc_["t"]})
    va, vb = metric_of(D[("rep", "paksign")], "rr"), metric_of(D[("dup", "paksign")], "rr")
    res["q3_per_person"] = {p: v for p, v in A.person_points(va.mean(0) - vb.mean(0)).items()}
    # share of top-1 guesses on PakSign's 11 words (per arm, test set), next to the true share
    pak11 = set(A.pak_words)
    share = {}
    for arm in ARMS:
        for t in TESTS:
            if (arm, t) not in D:
                continue
            pr = D[(arm, t)]["pred"]
            share[f"{arm}/{t}"] = float(np.isin(pr, list(pak11)).mean())
    share["true"] = {t: float(np.mean([c["word"] in pak11 for c in exp[t]])) for t in TESTS}
    res["pak11_share"] = share
    sel = rows("configs/rep_select.csv")
    flags = {}
    for key, col, vals in [("same_sign", "same_sign", ["same", "variant", "different"]),
                           ("hands", "hands", ["one", "two"])]:
        for v in vals:
            words = {r["word_id"] for r in sel if r[col] == v}
            for t in ("hassan", "paksign", "hfad"):
                c = contrast(A, D, "rep", "dup", [t], "rr", W, P, None, words=words)
                flags[f"{key}={v}/{t}"] = c["t"][t]["d"]
    res["splits"] = flags
    # levels per arm / test set
    lev = {}
    for arm in ARMS:
        for t in TESTS:
            if (arm, t) not in D:
                continue
            for m in ("rr", "top1", "top5"):
                lev[f"{arm}/{t}/{m}"] = A.point(t, metric_of(D[(arm, t)], m).mean(0))
        lev[f"{arm}/paksign/t11"] = A.point("paksign", metric_of(D[(arm, "paksign")], "t11").mean(0))
        hc = {w for w in json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))["clean"]}
        sc = {w for w in json.loads((ROOT / "configs/hassan_test_subsets.json").read_text(encoding="utf-8"))["clean"]}
        for t, cl in (("hfad", hc), ("hfad_t", hc), ("hassan", sc), ("hassan_t", sc)):
            lev[f"{arm}/{t}/top1_clean"] = A.point(t, metric_of(D[(arm, t)], "top1").mean(0), cl)
    res["levels"] = lev
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("INDEP", "Q1:", q1["verdict"], "| Q3:", q3["verdict"], "| Q5:", q5["verdict"], "| Q4:",
          q4["tasks_helps_tasks"], q4["tasks_costs_old"], "| role:", res["role"], "| ties:", ties)
    return res


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Refused as e:
        print("INDEP REFUSED:", e)
        sys.exit(3)
