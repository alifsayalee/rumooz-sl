"""Independent Track A review (read-only): integrity, leakage, recomputed headline numbers, statistics, lesson-of-k.

    .venv\\Scripts\\python results\\analysis_review_trackA\\review_trackA.py

Written from scratch for this review: it does NOT import scripts/analysis/m3_stats.py, scripts/m6_stats.py,
scripts/m7_stats.py or rumooz_ml/scores.py, so a bug there cannot hide here. Inputs are only the raw per-run files
under results/kaggle_*/results/*/ (<run>.json, <run>__pred.csv, <run>__logits.npy and the __hassan__ variants) and
the test definitions in configs/. Outputs (this folder): integrity.md/.json, accuracy.csv, claims_check.csv,
contrasts.csv, holm_families.csv, lesson.csv, m7_prior_shift.csv, report_tables.md.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
R = ROOT / "results"
RNG = np.random.default_rng(31415926)
SEEDS = (0, 1, 2)

M5MAIN = R / "kaggle_rumooz-m5-grid/results/m5_grid"
M5ONE = R / "kaggle_wania1_rumooz-m5-grid-1shot/results/m5_grid"
M5SL = R / "kaggle_wania1_rumooz-m5-grid-slgcn/results/m5_grid"
GROUPS = {   # label -> {shots: (folder, condition)}
    "J": {s: (R / "kaggle_wania1_rumooz-m6-joint/results/m6j_grid", "joint_stgcn_C") for s in "12"},
    "J-noaug": {s: (R / "kaggle_rumooz-m6-joint-noaug/results/m6j_grid", "joint_noaug_stgcn_C") for s in "12"},
    "asl_stgcn_C": {s: (R / "kaggle_rumooz-m6a-asl-c/results/m6a_grid", "asl_stgcn_C") for s in "12"},
    "asl_stgcn (M3 proto)": {s: (R / "kaggle_rumooz-m6a-m3proto/results/m6a_m3proto", "asl_stgcn") for s in "12"},
    "include_dpc_C": {"1": (M5ONE, "include_dpc_C"), "2": (M5MAIN, "include_dpc_C")},
    "include_slgcn_C": {s: (M5SL, "include_slgcn_C") for s in "12"},
    "m7_ctrl": {"2": (R / "kaggle_rumooz-m7/results/m7_grid", "m7_ctrl")},
    "m7_add_hfad": {"2": (R / "kaggle_rumooz-m7/results/m7_grid", "m7_add_hfad")},
    "m7_add_hassan": {"2": (R / "kaggle_rumooz-m7/results/m7_grid", "m7_add_hassan")},
    "m7_inc_all": {"2": (R / "kaggle_rumooz-m7/results/m7_grid", "m7_inc_all")},
    "m7_inc_run1": {"2": (R / "kaggle_rumooz-m7/results/m7_grid", "m7_inc_run1")},
}
TRAINED_ON = {("m7_add_hfad", "hfad"), ("m7_add_hassan", "hassan")}


def rcsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wcsv(p, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- test definitions
HF_PAIRS = rcsv(ROOT / "configs/test_pairs_100.csv")
HA_PAIRS = rcsv(ROOT / "configs/hassan_test_pairs.csv")
HF_WORDS = [r["word_id"] for r in HF_PAIRS]
HA_WORDS = [r["word_id"] for r in HA_PAIRS]
HF_NPZ = {Path(r["hfad_path"]).stem + ".npz" for r in HF_PAIRS if r.get("hfad_path")}
HA_NPZ = {Path(r["npz_path"]).name for r in HA_PAIRS}
SUBS = {"hfad": json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8")),
        "hassan": json.loads((ROOT / "configs/hassan_test_subsets.json").read_text(encoding="utf-8"))}
WORDS = {"hfad": HF_WORDS, "hassan": HA_WORDS}
LABEL = {r["word_id"]: r["english_label"] for r in HF_PAIRS}
BORROWED = [r["word_id"] for r in rcsv(ROOT / "configs/experiments/m7_include_words.csv")]


def masks(test):
    w = WORDS[test]
    m = {"all": np.ones(len(w), bool), "full": np.array([x in set(SUBS[test]["full"]) for x in w]),
         "clean": np.array([x in set(SUBS[test]["clean"]) for x in w])}
    if test == "hfad":
        m["hassan41"] = np.array([x in set(HA_WORDS) for x in w])
        m["other59"] = ~m["hassan41"]
    return m


MASK = {t: masks(t) for t in ("hfad", "hassan")}


def softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------- load + integrity
issues, notes = [], []
RUNS = {}       # (label, shots, seed, test) -> dict(top1 (W,), top5 (W,), logits (W, K) aligned to words, classes)
META = defaultdict(list)   # label -> run JSONs


def load_one(label, shots, seed, test):
    d, cond = GROUPS[label][shots]
    stem = d / f"{cond}__shots-{shots}__seed-{seed}"
    js = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    suf = "" if test == "hfad" else "__hassan"
    pred = rcsv(f"{stem}{suf}__pred.csv")
    lg = np.load(f"{stem}{suf}__logits.npy").astype(np.float64)
    if test == "hassan":
        hj = Path(f"{stem}__hassan.json")
        hjs = json.loads(hj.read_text(encoding="utf-8")) if hj.exists() else None
        classes = (hjs or js)["class_order"]
        ref = {k: hjs[k] for k in hjs if k.startswith(("top1", "top5"))} if hjs else \
              {k.replace("_hassan", ""): v for k, v in js.items() if k.startswith(("top1_hassan", "top5_hassan"))}
    else:
        classes = js["class_order"]
        ref = {k: v for k, v in js.items() if k.startswith(("top1", "top5")) and "hassan" not in k}
    words = WORDS[test]
    rows = [r["word_id"] for r in pred]
    if sorted(rows) != sorted(words) or len(rows) != len(set(rows)):
        issues.append(f"{label} {shots}-shot seed {seed} {test}: pred.csv words != test pairs")
    if lg.shape != (len(rows), len(classes)):
        issues.append(f"{label} {shots}/{seed} {test}: logits shape {lg.shape}")
    ri = {w: i for i, w in enumerate(rows)}
    ci = {c: i for i, c in enumerate(classes)}
    # pred.csv top-5 list == argsort of logits
    bad = 0
    for i, r in enumerate(pred):
        t5 = r["top5_pred_word_ids"].split("|")
        lt = [classes[j] for j in np.argsort(-lg[i], kind="stable")[:5]]
        if t5[0] != lt[0] or set(t5) != set(lt):
            bad += 1
        if int(r["correct_top1"]) != int(t5[0] == r["word_id"]):
            bad += 1
    if bad:
        issues.append(f"{label} {shots}/{seed} {test}: {bad} pred.csv rows disagree with logits")
    order = [ri[w] for w in words]
    L = lg[order]
    true = np.array([ci[w] for w in words])
    own = L[np.arange(len(words)), true]
    rank = (L > own[:, None]).sum(1)
    t1 = np.array([pred[ri[w]]["top5_pred_word_ids"].split("|")[0] == w for w in words], float)
    t5 = np.array([w in pred[ri[w]]["top5_pred_word_ids"].split("|") for w in words], float)
    if not np.array_equal(t1, (rank < 1).astype(float)) or not np.array_equal(t5, (rank < 5).astype(float)):
        issues.append(f"{label} {shots}/{seed} {test}: top-k from logits != pred.csv (ties?)")
    # JSON-reported accuracy == recomputed
    for sub in ("all", "full", "clean"):
        m = MASK[test][sub]
        for k, v in (("top1", t1), ("top5", t5)):
            key = k if sub == "all" else f"{k}_{sub}"
            if key in ref and abs(float(ref[key]) - v[m].mean()) > 1e-6:
                issues.append(f"{label} {shots}/{seed} {test}: JSON {key} {ref[key]:.4f} != recomputed {v[m].mean():.4f}")
    return {"t1": t1, "t5": t5, "logits": L, "classes": classes, "js": js}


for label, by_shot in GROUPS.items():
    for shots in by_shot:
        for seed in SEEDS:
            for test in ("hfad", "hassan"):
                try:
                    RUNS[label, shots, seed, test] = load_one(label, shots, seed, test)
                except FileNotFoundError as e:
                    issues.append(f"missing file for {label} {shots}/{seed} {test}: {e.filename}")
            if (label, shots, seed, "hfad") in RUNS:
                META[label].append(RUNS[label, shots, seed, "hfad"]["js"])

# provenance / settings per group, and leakage through train_clips
prov = []
for label, jss in META.items():
    def uniq(f):
        return sorted({json.dumps(f(j), sort_keys=True, default=str) for j in jss})
    tc_keys = lambda j: {k: v for k, v in j["train_cfg"].items() if k not in ("log_every", "save_checkpoint")}
    row = {"group": label, "n_runs": len(jss), "git_commit": uniq(lambda j: j.get("git_commit")),
           "data_hash": uniq(lambda j: j.get("data_hash")), "epochs": uniq(lambda j: j["train_cfg"]["epochs"]),
           "ckpt": uniq(lambda j: j["spec"].get("ckpt")), "n_train_cfg_variants": len(uniq(tc_keys)),
           "loader_cfg_variants": len(uniq(lambda j: j.get("loader_cfg"))),
           "bottom_crop_y": uniq(lambda j: j["train_cfg"].get("bottom_crop_y") if j["train_cfg"].get("bottom_crop_p") else None),
           "config_file": uniq(lambda j: Path(str(j.get("config_file"))).name)}
    leak = []
    for j in jss:
        clips = [c.split("#")[0] for c in j.get("train_clips", [])]
        n_hf = sum(c in HF_NPZ for c in clips)
        n_ha = sum(c in HA_NPZ for c in clips)
        exp_hf = 100 if j["condition"] == "m7_add_hfad" else 0
        exp_ha = 41 if j["condition"] == "m7_add_hassan" else 0
        if (n_hf, n_ha) != (exp_hf, exp_ha):
            leak.append(f"{j['condition']} {j['shots']}/{j['seed']}: {n_hf} HFAD + {n_ha} Hassan training clips "
                        f"(expected {exp_hf} / {exp_ha})")
        if not clips:
            leak.append(f"{j['condition']} {j['shots']}/{j['seed']}: no train_clips recorded")
    row["test_clips_in_training"] = "; ".join(leak) if leak else "none beyond design"
    if leak:
        issues += leak
    prov.append(row)

# M7 control vs M6a asl_stgcn_C: identical predictions?
same = []
for test in ("hfad", "hassan"):
    for sd in SEEDS:
        a, b = RUNS["m7_ctrl", "2", sd, test], RUNS["asl_stgcn_C", "2", sd, test]
        same.append(float(np.abs(a["logits"] - b["logits"]).max()))
        if not (np.array_equal(a["t1"], b["t1"]) and np.array_equal(a["t5"], b["t5"])):
            issues.append(f"m7_ctrl != asl_stgcn_C seed {sd} {test}")
m7tc = [c for c in RUNS["m7_ctrl", "2", 0, "hfad"]["js"]["train_clips"]]
m6tc = [c for c in RUNS["asl_stgcn_C", "2", 0, "hfad"]["js"]["train_clips"]]
notes.append(f"m7_ctrl vs M6a asl_stgcn_C 2-shot: same training clips {m7tc == m6tc}; max |logit diff| over seeds/tests "
             f"{max(same):.2e}; data_hash {RUNS['m7_ctrl', '2', 0, 'hfad']['js']['data_hash']} vs "
             f"{RUNS['asl_stgcn_C', '2', 0, 'hfad']['js']['data_hash']}")

# pilot runs of J / J-noaug: test clips must be dictionary takes only
for lab, d in (("J", R / "kaggle_wania1_rumooz-m6-joint/results/m6j_pilot"),
               ("J-noaug", R / "kaggle_rumooz-m6-joint-noaug/results/m6j_pilot")):
    n, bad, accs = 0, 0, defaultdict(list)
    for f in sorted(d.rglob("*__shots-*__seed-*__pred.csv")):
        n += 1
        rows = rcsv(f)
        if any(r["npz"] in HF_NPZ or r["npz"] in HA_NPZ for r in rows):
            bad += 1
        accs[f.parent.name].append(np.mean([int(r["correct_top1"]) for r in rows]))
    notes.append(f"{lab} pilot: {n} runs, runs scoring an HFAD/Hassan clip: {bad}; held-out-take top-1 by budget: "
                 + ", ".join(f"{k} {100 * np.mean(v):.1f}%" for k, v in sorted(accs.items())))
    if bad:
        issues.append(f"{lab} pilot scored test-signer clips")


# ---------------------------------------------------------------- accuracy table
def acc(label, shots, test, sub, k):
    M = np.array([RUNS[label, shots, sd, test]["t1" if k == "top1" else "t5"] for sd in SEEDS])
    return M[:, MASK[test][sub]]


acc_rows = []
for label, by_shot in GROUPS.items():
    for shots in by_shot:
        for test in ("hfad", "hassan"):
            if (label.split()[0], test) in TRAINED_ON:
                continue
            for sub in MASK[test]:
                for k in ("top1", "top5"):
                    M = acc(label, shots, test, sub, k)
                    acc_rows.append({"group": label, "shots": shots, "test": test, "subset": sub, "n_words": M.shape[1],
                                     "metric": k, "mean_pct": round(100 * M.mean(), 2),
                                     "seeds_pct": " / ".join(f"{100 * x:.1f}" for x in M.mean(1))})
wcsv(OUT / "accuracy.csv", acc_rows)
A = {(r["group"], r["shots"], r["test"], r["subset"], r["metric"]): r["mean_pct"] for r in acc_rows}

# claims from the findings files (value as written there)
CLAIMS = [
    ("FINDINGS_J", "J", "1", "hfad", "all", "top1", 46.3), ("FINDINGS_J", "J", "1", "hfad", "clean", "top1", 69.4),
    ("FINDINGS_J", "J", "1", "hassan", "all", "top1", 36.6), ("FINDINGS_J", "J", "1", "hassan", "clean", "top1", 68.5),
    ("FINDINGS_J", "J", "1", "hassan", "all", "top5", 56.1),
    ("FINDINGS_J", "J", "2", "hfad", "all", "top1", 44.3), ("FINDINGS_J", "J", "2", "hfad", "clean", "top1", 64.6),
    ("FINDINGS_J", "J", "2", "hassan", "all", "top1", 35.0), ("FINDINGS_J", "J", "2", "hassan", "clean", "top1", 61.1),
    ("FINDINGS_J", "J", "2", "hassan", "all", "top5", 57.7),
    ("FINDINGS_J", "J-noaug", "1", "hfad", "all", "top1", 43.3), ("FINDINGS_J", "J-noaug", "1", "hfad", "clean", "top1", 64.6),
    ("FINDINGS_J", "J-noaug", "1", "hassan", "all", "top1", 22.0), ("FINDINGS_J", "J-noaug", "1", "hassan", "clean", "top1", 44.4),
    ("FINDINGS_J", "J-noaug", "2", "hfad", "all", "top1", 42.7), ("FINDINGS_J", "J-noaug", "2", "hfad", "clean", "top1", 63.2),
    ("FINDINGS_J", "J-noaug", "2", "hassan", "all", "top1", 22.8), ("FINDINGS_J", "J-noaug", "2", "hassan", "clean", "top1", 42.6),
    ("FINDINGS_J", "asl_stgcn_C", "1", "hfad", "all", "top1", 36.3), ("FINDINGS_J", "asl_stgcn_C", "2", "hfad", "all", "top1", 37.3),
    ("FINDINGS_J", "asl_stgcn_C", "1", "hfad", "clean", "top1", 58.3), ("FINDINGS_J", "asl_stgcn_C", "2", "hfad", "clean", "top1", 56.2),
    ("FINDINGS_J", "asl_stgcn_C", "1", "hassan", "all", "top1", 21.1), ("FINDINGS_J", "asl_stgcn_C", "2", "hassan", "all", "top1", 25.2),
    ("FINDINGS_J", "asl_stgcn_C", "1", "hassan", "clean", "top1", 42.6), ("FINDINGS_J", "asl_stgcn_C", "2", "hassan", "clean", "top1", 51.9),
    ("FINDINGS_m6a", "asl_stgcn_C", "2", "hfad", "clean", "top5", 82.6), ("FINDINGS_m6a", "asl_stgcn_C", "2", "hassan", "clean", "top5", 87.0),
    ("FINDINGS_m6a", "asl_stgcn (M3 proto)", "2", "hfad", "all", "top1", 39.0),
    ("FINDINGS_m6a", "asl_stgcn (M3 proto)", "2", "hfad", "clean", "top1", 56.2),
    ("FINDINGS_m6a", "asl_stgcn (M3 proto)", "2", "hassan", "all", "top1", 24.4),
    ("FINDINGS_m6a", "asl_stgcn (M3 proto)", "2", "hassan", "clean", "top1", 42.6),
    ("FINDINGS_m6a", "include_dpc_C", "2", "hfad", "all", "top1", 25.3), ("FINDINGS_m6a", "include_dpc_C", "2", "hfad", "clean", "top1", 42.4),
    ("FINDINGS_m6a", "include_dpc_C", "2", "hfad", "clean", "top5", 69.4), ("FINDINGS_m6a", "include_dpc_C", "2", "hassan", "all", "top1", 12.2),
    ("FINDINGS_m6a", "include_dpc_C", "2", "hassan", "clean", "top1", 27.8), ("FINDINGS_m6a", "include_dpc_C", "2", "hassan", "clean", "top5", 37.0),
    ("FINDINGS_m6a", "include_slgcn_C", "2", "hfad", "all", "top1", 24.7), ("FINDINGS_m6a", "include_slgcn_C", "2", "hfad", "clean", "top1", 36.8),
    ("FINDINGS_m6a", "include_slgcn_C", "2", "hfad", "clean", "top5", 65.3), ("FINDINGS_m6a", "include_slgcn_C", "2", "hassan", "all", "top1", 26.8),
    ("FINDINGS_m6a", "include_slgcn_C", "2", "hassan", "clean", "top1", 35.2), ("FINDINGS_m6a", "include_slgcn_C", "2", "hassan", "clean", "top5", 63.0),
    ("FINDINGS_M7", "m7_ctrl", "2", "hfad", "all", "top1", 37.3), ("FINDINGS_M7", "m7_ctrl", "2", "hfad", "clean", "top1", 56.2),
    ("FINDINGS_M7", "m7_ctrl", "2", "hassan", "all", "top1", 25.2), ("FINDINGS_M7", "m7_ctrl", "2", "hassan", "clean", "top1", 51.9),
    ("FINDINGS_M7", "m7_ctrl", "2", "hfad", "hassan41", "top1", 54.5), ("FINDINGS_M7", "m7_add_hassan", "2", "hfad", "hassan41", "top1", 69.9),
    ("FINDINGS_M7", "m7_ctrl", "2", "hfad", "other59", "top1", 25.4), ("FINDINGS_M7", "m7_add_hassan", "2", "hfad", "other59", "top1", 24.9),
    ("FINDINGS_M7", "m7_ctrl", "2", "hfad", "hassan41", "top5", 74.0), ("FINDINGS_M7", "m7_add_hassan", "2", "hfad", "hassan41", "top5", 90.2),
    ("FINDINGS_M7", "m7_add_hassan", "2", "hfad", "all", "top1", 43.3), ("FINDINGS_M7", "m7_add_hassan", "2", "hfad", "clean", "top1", 64.6),
    ("FINDINGS_M7", "m7_add_hfad", "2", "hassan", "all", "top1", 30.1), ("FINDINGS_M7", "m7_add_hfad", "2", "hassan", "clean", "top1", 55.6),
    ("FINDINGS_M7", "m7_ctrl", "2", "hassan", "all", "top5", 49.6), ("FINDINGS_M7", "m7_add_hfad", "2", "hassan", "all", "top5", 58.5),
    ("FINDINGS_M7", "m7_inc_all", "2", "hfad", "all", "top1", 43.0), ("FINDINGS_M7", "m7_inc_run1", "2", "hfad", "all", "top1", 43.0),
    ("FINDINGS_M7", "m7_inc_all", "2", "hfad", "clean", "top1", 66.0), ("FINDINGS_M7", "m7_inc_run1", "2", "hfad", "clean", "top1", 66.7),
    ("FINDINGS_M7", "m7_inc_all", "2", "hassan", "all", "top1", 9.8), ("FINDINGS_M7", "m7_inc_run1", "2", "hassan", "all", "top1", 13.8),
    ("FINDINGS_M7", "m7_ctrl", "2", "hassan", "full", "top1", 26.5), ("FINDINGS_M7", "m7_inc_all", "2", "hassan", "full", "top1", 7.7),
    ("FINDINGS_M7", "m7_inc_run1", "2", "hassan", "full", "top1", 12.0),
    ("FINDINGS_M7", "m7_inc_all", "2", "hassan", "clean", "top1", 16.7), ("FINDINGS_M7", "m7_inc_run1", "2", "hassan", "clean", "top1", 20.4),
]
claims = []
for src, g, s, t, sub, k, v in CLAIMS:
    got = A.get((g, s, t, sub, k))
    ok = got is not None and abs(got - v) <= 0.051
    claims.append({"source": src, "group": g, "shots": s, "test": t, "subset": sub, "metric": k, "claimed": v,
                   "recomputed": got, "match": "yes" if ok else "NO"})
    if not ok:
        issues.append(f"claim mismatch {src}: {g} {s}-shot {t} {sub} {k}: claimed {v}, recomputed {got}")
wcsv(OUT / "claims_check.csv", claims)


# ---------------------------------------------------------------- paired statistics (own implementation)
def signflip(d, b=200_000):
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0:
        return 1.0
    obs = abs(d.sum())
    if len(d) <= 18:   # exact: all 2^n sign patterns
        n = len(d)
        signs = (((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1).astype(np.float64)
        return float((np.abs(signs @ d) >= obs - 1e-9).mean())
    hits = 0
    for s in range(0, b, 50_000):
        sg = RNG.choice((-1.0, 1.0), size=(min(50_000, b - s), len(d)))
        hits += int((np.abs(sg @ d) >= obs - 1e-9).sum())
    return (hits + 1) / (b + 1)


def boot_ci(d, b=20_000):
    idx = RNG.integers(0, len(d), size=(b, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def contrast(a, b, shots_a, shots_b, test, sub, k):
    A_, B_ = acc(a, shots_a, test, sub, k), acc(b, shots_b, test, sub, k)
    d = A_.mean(0) - B_.mean(0)
    lo, hi = boot_ci(d)
    return {"A": a, "A_shots": shots_a, "B": b, "B_shots": shots_b, "test": test, "subset": sub, "metric": k,
            "n_words": len(d), "A_pct": round(100 * A_.mean(), 1), "B_pct": round(100 * B_.mean(), 1),
            "diff_pp": round(100 * d.mean(), 1), "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1),
            "p_perm": signflip(d), "A_better": int((d > 0).sum()), "B_better": int((d < 0).sum())}


con = {}
pairs = [("J", "asl_stgcn_C"), ("J", "include_dpc_C"), ("J", "include_slgcn_C"), ("J", "J-noaug"),
         ("J-noaug", "asl_stgcn_C"), ("asl_stgcn_C", "asl_stgcn (M3 proto)"), ("J", "asl_stgcn (M3 proto)")]
for a, b in pairs:
    for s in "12":
        for test in ("hfad", "hassan"):
            for sub in ("all", "full", "clean"):
                for k in ("top1", "top5"):
                    con[a, b, s, test, sub, k] = contrast(a, b, s, s, test, sub, k)
m7_items = [("m7_add_hfad", "hassan", sub) for sub in ("all", "full", "clean")] + \
           [("m7_add_hassan", "hfad", sub) for sub in ("hassan41", "all", "full", "clean", "other59")] + \
           [(x, t, sub) for x in ("m7_inc_all", "m7_inc_run1") for t in ("hfad", "hassan") for sub in ("all", "full", "clean")]
for x, t, sub in m7_items:
    for k in ("top1", "top5"):
        con[x, "m7_ctrl", "2", t, sub, k] = contrast(x, "m7_ctrl", "2", "2", t, sub, k)

# compare our permutation p with the repo's contrasts.csv (independent RNG -> agree within MC error)
repo_p = []
REPO_CON = {"J": R / "analysis_m6_joint/contrasts.csv", "M7": R / "analysis_m7/contrasts.csv"}
name_map = {"J joint_stgcn_C": "J", "J-noaug joint_noaug_stgcn_C": "J-noaug", "asl_stgcn_C (M6a)": "asl_stgcn_C",
            "include_dpc_C (M5)": "include_dpc_C", "include_slgcn_C (M5)": "include_slgcn_C",
            "asl_stgcn (full GISLR)": "asl_stgcn (M3 proto)"}
for r in rcsv(REPO_CON["J"]):
    try:
        a, sa = r["A"].rsplit(" ", 1)[0], r["A"].rsplit(" ", 1)[1].split("-")[0]
        b, sb = r["B"].rsplit(" ", 1)[0], r["B"].rsplit(" ", 1)[1].split("-")[0]
    except IndexError:
        continue
    key = (name_map.get(a), name_map.get(b), sa, r["test"], r["subset"], r["metric"])
    if key in con and sa == sb:
        c = con[key]
        repo_p.append({"source": "analysis_m6_joint/contrasts.csv", "A": key[0], "B": key[1], "shots": sa,
                       "test": r["test"], "subset": r["subset"], "metric": r["metric"], "family": r["family"],
                       "repo_diff": round(float(r["diff_pp"]), 1), "our_diff": c["diff_pp"],
                       "repo_p": float(r["p_perm"]), "our_p": c["p_perm"],
                       "repo_ci": f"{float(r['ci_lo']):+.1f}..{float(r['ci_hi']):+.1f}", "our_ci": f"{c['ci_lo']:+.1f}..{c['ci_hi']:+.1f}",
                       "repo_p_holm": r["p_holm"]})
m7map = {"ctrl (1a = 2a)": "m7_ctrl", "1b +HFAD": "m7_add_hfad", "1c +Hassan": "m7_add_hassan",
         "2b +INCLUDE all": "m7_inc_all", "2c +INCLUDE 1/run": "m7_inc_run1"}
for r in rcsv(REPO_CON["M7"]):
    key = (m7map.get(r["A"]), m7map.get(r["B"]), "2", r["test"], r["subset"], r["metric"])
    if key in con:
        c = con[key]
        repo_p.append({"source": "analysis_m7/contrasts.csv", "A": key[0], "B": key[1], "shots": "2", "test": r["test"],
                       "subset": r["subset"], "metric": r["metric"], "family": r["family"],
                       "repo_diff": round(float(r["diff_pp"]), 1), "our_diff": c["diff_pp"],
                       "repo_p": float(r["p_perm"]), "our_p": c["p_perm"],
                       "repo_ci": f"{float(r['ci_lo']):+.1f}..{float(r['ci_hi']):+.1f}", "our_ci": f"{c['ci_lo']:+.1f}..{c['ci_hi']:+.1f}",
                       "repo_p_holm": r["p_holm"]})
for r in repo_p:
    if abs(r["repo_diff"] - r["our_diff"]) > 0.051:
        issues.append(f"contrast diff mismatch {r}")
    tol = max(0.006, 0.15 * max(r["repo_p"], r["our_p"]))   # Monte Carlo noise when > 20 non-zero words
    r["p_agree"] = "yes" if abs(r["repo_p"] - r["our_p"]) <= tol else "CHECK"
wcsv(OUT / "contrasts_vs_repo.csv", repo_p)

# Holm under several family definitions (sensitivity of the J claims to the family choice)
fam_rows = []


def family(name, keys):
    ps = [con[k]["p_perm"] for k in keys]
    for k, p in zip(keys, holm(ps)):
        c = con[k]
        fam_rows.append({"family": f"{name} ({len(keys)} tests)", "A": c["A"], "B": c["B"], "shots": c["A_shots"],
                         "test": c["test"], "subset": c["subset"], "metric": c["metric"], "diff_pp": c["diff_pp"],
                         "ci": f"{c['ci_lo']:+.1f}..{c['ci_hi']:+.1f}", "p_perm": round(c["p_perm"], 5), "p_holm": round(p, 4)})


for test in ("hfad", "hassan"):
    for sub in ("all", "full", "clean"):
        for k in ("top1", "top5"):
            family(f"F-joint as in m6_stats [{test} {sub} {k}]",
                   [("J", y, s, test, sub, k) for s in "12" for y in ("asl_stgcn_C", "include_dpc_C", "include_slgcn_C")])
            family(f"F-6 as in asl_m6j_compare [{test} {sub} {k}]",
                   [(x, y, s, test, sub, k) for x, y in (("J", "J-noaug"), ("J-noaug", "asl_stgcn_C"), ("J", "asl_stgcn_C"))
                    for s in "12"])
# one family for the whole question "is J better than asl_stgcn_C?" (2 tests x 2 shots x {all, clean} x top-1)
family("F-wide J vs asl_stgcn_C top-1 all+clean both signers both shots",
       [("J", "asl_stgcn_C", s, t, sub, "top1") for t in ("hfad", "hassan") for s in "12" for sub in ("all", "clean")])
family("F-wide J vs J-noaug top-1 all+clean both signers both shots",
       [("J", "J-noaug", s, t, sub, "top1") for t in ("hfad", "hassan") for s in "12" for sub in ("all", "clean")])
family("F-wide J-noaug vs asl_stgcn_C top-1 all+clean both signers both shots",
       [("J-noaug", "asl_stgcn_C", s, t, sub, "top1") for t in ("hfad", "hassan") for s in "12" for sub in ("all", "clean")])
# M7 as reported and a single family for experiment 1
for k in ("top1", "top5"):
    family(f"M7 E1 Hassan as reported [{k}]", [("m7_add_hfad", "m7_ctrl", "2", "hassan", s, k) for s in ("all", "full", "clean")])
    family(f"M7 E1 HFAD as reported [{k}]", [("m7_add_hassan", "m7_ctrl", "2", "hfad", s, k) for s in ("hassan41", "all", "clean")])
family("M7 E1 one family (both directions, top-1 and top-5, primary subsets)",
       [("m7_add_hfad", "m7_ctrl", "2", "hassan", "all", k) for k in ("top1", "top5")] +
       [("m7_add_hassan", "m7_ctrl", "2", "hfad", "hassan41", k) for k in ("top1", "top5")])
wcsv(OUT / "holm_families.csv", fam_rows)
wcsv(OUT / "contrasts.csv", list(con.values()))


# ---------------------------------------------------------------- lesson-of-k (exact, own derivation) + Monte Carlo
def lesson_from_scores(S):
    """S: (n, n) score matrix on the eval words: S[a, b] = score of class b on word a's clip."""
    own = np.diag(S)
    beat = (S >= own[:, None]).sum(1) - 1
    return beat


def p_top1(beat, n, k):
    """Exact expected top-1 of a random k-word lesson (drawn from the n eval words) that contains the test word:
    correct iff none of the k-1 other lesson words is among the m words that score >= the own word."""
    return np.array([math.comb(n - 1 - m, k - 1) / math.comb(n - 1, k - 1) for m in beat])


def eval_matrix(run, test, ev):
    ci = {c: i for i, c in enumerate(run["classes"])}
    wi = {w: i for i, w in enumerate(WORDS[test])}
    return run["logits"][np.ix_([wi[w] for w in ev], [ci[w] for w in ev])]


lesson_rows = []
for label in ("J", "J-noaug", "asl_stgcn_C", "include_slgcn_C", "include_dpc_C", "asl_stgcn (M3 proto)"):
    for s in GROUPS[label]:
        for test in ("hfad", "hassan"):
            for sub in ("all", "clean"):
                ev = [w for w, m in zip(WORDS[test], MASK[test][sub]) if m]
                n = len(ev)
                for k in (5, 10):
                    ex, mc = [], []
                    for sd in SEEDS:
                        Sm = eval_matrix(RUNS[label, s, sd, test], test, ev)
                        ex.append(p_top1(lesson_from_scores(Sm), n, k))
                        # Monte Carlo: 20000 random lessons, accuracy over the lesson's k clips
                        draws = np.argsort(RNG.random((20000, n)), axis=1)[:, :k]
                        M = Sm[draws[:, :, None], draws[:, None, :]]          # (lessons, k, k)
                        mc.append(float((M.argmax(2) == np.arange(k)).mean()))
                    v = np.mean(ex, 0)
                    lo, hi = boot_ci(v)
                    lesson_rows.append({"group": label, "shots": s, "test": test, "subset": sub, "n_words": n, "k": k,
                                        "exact_top1_pct": round(100 * v.mean(), 1), "mc_top1_pct": round(100 * np.mean(mc), 1),
                                        "ci_words": f"{100 * lo:.1f}-{100 * hi:.1f}"})
# repo lesson tables
repo_lesson = {}
for f, test in ((R / "analysis_m6_joint/lesson_hfad/lesson_results.csv", "hfad"),
                (R / "analysis_m6_joint/lesson_hassan/lesson_results.csv", "hassan"),
                (R / "analysis_m6a/lesson_results.csv", "hfad")):
    if f.exists():
        for r in rcsv(f):
            if r["kind"].startswith("single"):
                repo_lesson[(r["predictor"], r["shots"], test, r["subset"], int(r["k"]))] = float(r["top1"])
cmap = {"J": "joint_stgcn_C", "J-noaug": "joint_noaug_stgcn_C", "asl_stgcn_C": "asl_stgcn_C",
        "include_slgcn_C": "include_slgcn_C", "include_dpc_C": "include_dpc_C", "asl_stgcn (M3 proto)": "asl_stgcn"}
for r in lesson_rows:
    rv = repo_lesson.get((cmap[r["group"]], r["shots"], r["test"], r["subset"], r["k"]))
    r["repo_top1_pct"] = rv
    r["match"] = "" if rv is None else ("yes" if abs(rv - r["exact_top1_pct"]) <= 0.051 else "NO")
    if r["match"] == "NO":
        issues.append(f"lesson mismatch {r}")
wcsv(OUT / "lesson.csv", lesson_rows)

# realistic lessons: the psl.org.pk dictionary category of each word (e.g. numbers, colours, family) as the lesson,
# against a random lesson of the same size from the same test words (exact formula); categories with >= 4 test words
CAT = {r["word_id"]: r["psl_path"].replace("\\", "/").split("/")[3] for r in HF_PAIRS}
cat_rows = []
for label in ("J", "J-noaug", "asl_stgcn_C", "include_slgcn_C"):
    for s in ("1", "2"):
        for test in ("hfad", "hassan"):
            words = WORDS[test]
            cats = defaultdict(list)
            for w in words:
                cats[CAT[w]].append(w)
            cats = {c: ws for c, ws in cats.items() if len(ws) >= 4}
            hit_cat, hit_rand, n = 0.0, 0.0, 0
            per_cat = {}
            for c, ws in cats.items():
                hc, hr = [], []
                for sd in SEEDS:
                    run = RUNS[label, s, sd, test]
                    Sm = eval_matrix(run, test, ws)
                    hc.append(np.mean(np.argmax(Sm, 1) == np.arange(len(ws))))
                    Sa = eval_matrix(run, test, words)
                    beat = lesson_from_scores(Sa)
                    idx = [words.index(w) for w in ws]
                    hr.append(np.mean(p_top1(beat, len(words), len(ws))[idx]))
                per_cat[c] = (len(ws), np.mean(hc), np.mean(hr))
                hit_cat += np.mean(hc) * len(ws)
                hit_rand += np.mean(hr) * len(ws)
                n += len(ws)
            cat_rows.append({"group": label, "shots": s, "test": test, "n_categories": len(cats), "n_words": n,
                             "category_lesson_top1_pct": round(100 * hit_cat / n, 1),
                             "random_lesson_same_size_top1_pct": round(100 * hit_rand / n, 1),
                             "per_category (k: category / random)": "; ".join(
                                 f"{c} ({k}): {100 * a:.0f}/{100 * b:.0f}" for c, (k, a, b) in sorted(per_cat.items()))})
wcsv(OUT / "lesson_category.csv", cat_rows)

# seed ensembles of J (mean softmax over the 3 fine-tuning seeds): what a 3-model product ensemble would score
ens_rows = []
for label in ("J", "asl_stgcn_C", "J-noaug"):
    for s in ("1", "2"):
        for test in ("hfad", "hassan"):
            P = np.mean([softmax(RUNS[label, s, sd, test]["logits"]) for sd in SEEDS], 0)
            classes = RUNS[label, s, 0, test]["classes"]
            ci = {c: i for i, c in enumerate(classes)}
            true = np.array([ci[w] for w in WORDS[test]])
            rank = (P > P[np.arange(len(true)), true][:, None]).sum(1)
            for sub in ("all", "clean"):
                m = MASK[test][sub]
                ens_rows.append({"group": label, "shots": s, "test": test, "subset": sub,
                                 "ensemble_top1_pct": round(100 * (rank[m] < 1).mean(), 1),
                                 "ensemble_top5_pct": round(100 * (rank[m] < 5).mean(), 1),
                                 "single_run_mean_top1_pct": A[(label, s, test, sub, "top1")]})
wcsv(OUT / "seed_ensembles.csv", ens_rows)

# EXPLORATORY (post-hoc): do wrong guesses pile up on the words of one DICTIONARY signer? Each training word is signed
# by one psl.org.pk signer (results/analysis_m3/psl_signer_visual.csv), so signer and word are confounded in training.
SIG = {r["word_id"]: r["signer_cluster"] for r in rcsv(R / "analysis_m3/psl_signer_visual.csv")}
base = defaultdict(int)
for w in SIG.values():
    base[w] += 1
att_rows = []
for label in ("J", "J-noaug", "asl_stgcn_C", "include_slgcn_C"):
    for test in ("hfad", "hassan"):
        wrong = []
        for sd in SEEDS:
            run = RUNS[label, "2", sd, test]
            for w, i in zip(WORDS[test], run["logits"].argmax(1)):
                if run["classes"][i] != w:
                    wrong.append((w, run["classes"][i]))
        cnt = defaultdict(int)
        for t, q in wrong:
            cnt[SIG[q]] += 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:3]
        att_rows.append({"group": label, "shots": "2", "test": test, "n_wrong": len(wrong),
                         "top_attractor_signers (% of wrong guesses / % of the 100 classes)":
                             "; ".join(f"{k} {100 * v / len(wrong):.0f}% / {base[k]}%" for k, v in top),
                         "wrong guess from same dictionary signer as true word %":
                             round(100 * np.mean([SIG[t] == SIG[q] for t, q in wrong]), 1),
                         "expected if uniform %": round(100 * np.mean([(base[SIG[t]] - 1) / 99 for t, q in wrong]), 1),
                         "same dictionary category %": round(100 * np.mean([CAT[t] == CAT[q] for t, q in wrong]), 1)})
wcsv(OUT / "exploratory_signer_attractors.csv", att_rows)


# ---------------------------------------------------------------- M7: prior shift towards the extra-trained classes
ps_rows = []
H41 = set(HA_WORDS)
for test, arm, cls, what in (("hfad", "m7_add_hassan", H41, "Hassan's 41 classes (3 clips each in the arm)"),
                             ("hassan", "m7_add_hfad", set(HF_WORDS), "all 100 classes (1 HFAD clip each)"),
                             ("hfad", "m7_inc_all", set(BORROWED), "45 borrowed classes"),
                             ("hassan", "m7_inc_all", set(BORROWED), "45 borrowed classes")):
    for c in ("m7_ctrl", arm):
        shares, other_share, closed = [], [], []
        for sd in SEEDS:
            run = RUNS[c, "2", sd, test]
            pred = [run["classes"][i] for i in run["logits"].argmax(1)]
            words = WORDS[test]
            shares.append(np.mean([p in cls for p in pred]))
            oth = [p in cls for p, w in zip(pred, words) if w not in cls]
            other_share.append(np.mean(oth) if oth else np.nan)
            ev = [w for w in words if w in cls]
            Sm = eval_matrix(run, test, ev)
            closed.append(np.mean(np.argmax(Sm, 1) == np.arange(len(ev))))
        ps_rows.append({"test": test, "condition": c, "classes": what,
                        "share_top1_in_classes_pct": round(100 * np.mean(shares), 1),
                        "share_among_clips_of_other_words_pct": round(100 * np.nanmean(other_share), 1),
                        "closed_set_top1_on_those_words_pct": round(100 * np.mean(closed), 1),
                        "n_words_in_classes_on_test": len([w for w in WORDS[test] if w in cls])})
# closed-set paired contrast for +Hassan on HFAD hassan41 (prior shift removed)
ev = [w for w in HF_WORDS if w in H41]
cs = {}
for c in ("m7_ctrl", "m7_add_hassan"):
    cs[c] = np.mean([np.argmax(eval_matrix(RUNS[c, "2", sd, "hfad"], "hfad", ev), 1) == np.arange(len(ev)) for sd in SEEDS], 0)
d = cs["m7_add_hassan"] - cs["m7_ctrl"]
lo, hi = boot_ci(d)
ps_rows.append({"test": "hfad", "condition": "m7_add_hassan - m7_ctrl", "classes": "41-way closed set on Hassan's 41 words",
                "closed_set_top1_on_those_words_pct": f"{100 * d.mean():+.1f} (CI {100 * lo:+.1f}..{100 * hi:+.1f}, "
                                                     f"p {signflip(d):.3f}, {int((d > 0).sum())}/{int((d < 0).sum())} words)"})
# same for +HFAD on Hassan (41-way = the Hassan words; HFAD adds one clip to every class, so no prior shift among them)
# and for INCLUDE on each test signer, closed over the borrowed words PRESENT on that test (the repo's exploratory
# check closes over all 45 borrowed classes, so the borrowed classes absent from the test still act as magnets)
for test, arm, cls, what in (("hassan", "m7_add_hfad", set(HA_WORDS), "41-way closed set on Hassan's 41 words"),
                             ("hfad", "m7_inc_all", set(BORROWED), "closed set over the borrowed words on this test"),
                             ("hfad", "m7_inc_run1", set(BORROWED), "closed set over the borrowed words on this test"),
                             ("hassan", "m7_inc_all", set(BORROWED), "closed set over the borrowed words on this test"),
                             ("hassan", "m7_inc_run1", set(BORROWED), "closed set over the borrowed words on this test")):
    ev = [w for w in WORDS[test] if w in cls]
    cs = {c: np.mean([np.argmax(eval_matrix(RUNS[c, "2", sd, test], test, ev), 1) == np.arange(len(ev)) for sd in SEEDS], 0)
          for c in ("m7_ctrl", arm)}
    d = cs[arm] - cs["m7_ctrl"]
    lo, hi = boot_ci(d)
    ps_rows.append({"test": test, "condition": f"{arm} - m7_ctrl", "classes": f"{what} ({len(ev)} words)",
                    "closed_set_top1_on_those_words_pct": f"{100 * cs['m7_ctrl'].mean():.1f} -> {100 * cs[arm].mean():.1f}: "
                                                         f"{100 * d.mean():+.1f} (CI {100 * lo:+.1f}..{100 * hi:+.1f}, "
                                                         f"p {signflip(d):.3f}, {int((d > 0).sum())}/{int((d < 0).sum())} words)"})
wcsv(OUT / "m7_prior_shift.csv", ps_rows)

# ---------------------------------------------------------------- write integrity + summary tables
integ = {"issues": issues, "notes": notes, "provenance": prov}
(OUT / "integrity.json").write_text(json.dumps(integ, indent=1, default=str), encoding="utf-8")
L = ["# Track A review: integrity and recomputation", "",
     "Generated by `review_trackA.py` (independent implementation; reads only raw per-run files and configs).", "",
     f"**Issues found: {len(issues)}**", ""] + [f"- {x}" for x in issues] + ["", "## Notes", ""] + [f"- {x}" for x in notes] + \
    ["", "## Provenance per group", "", "| group | runs | commit | data hash | epochs | ckpt | train cfg variants | bottom crop range | test-signer clips in training |",
     "|---|---|---|---|---|---|---|---|---|"]
for p in prov:
    L.append(f"| {p['group']} | {p['n_runs']} | {', '.join(p['git_commit'])} | {', '.join(p['data_hash'])} | "
             f"{', '.join(p['epochs'])} | {', '.join(p['ckpt'])} | {p['n_train_cfg_variants']} | {', '.join(p['bottom_crop_y'])} | "
             f"{p['test_clips_in_training']} |")
L += ["", "## Claims vs recomputed (mean of seeds 0-2, %)", "", "| source | group | shots | test | subset | metric | claimed | recomputed | match |",
      "|---|---|---|---|---|---|---|---|---|"]
for c in claims:
    L.append(f"| {c['source']} | {c['group']} | {c['shots']} | {c['test']} | {c['subset']} | {c['metric']} | {c['claimed']} | "
             f"{c['recomputed']} | {c['match']} |")
L += ["", "## Holm under different family choices (top-1 unless stated)", "",
      "| family | A | B | shots | test | subset | metric | diff | 95% CI | p perm | p Holm |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in fam_rows:
    if r["family"].startswith(("F-wide", "M7")) or (r["subset"] in ("all", "clean") and r["metric"] == "top1"):
        L.append(f"| {r['family']} | {r['A']} | {r['B']} | {r['shots']} | {r['test']} | {r['subset']} | {r['metric']} | "
                 f"{r['diff_pp']:+.1f} | {r['ci']} | {r['p_perm']:.4f} | {r['p_holm']:.3f} |")
L += ["", "## Lesson-of-k (top-1 %, exact; MC = 20k random lessons; repo = value in the analysis folders)", "",
      "| group | shots | test | subset | k | exact | MC | 95% CI words | repo | match |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in lesson_rows:
    L.append(f"| {r['group']} | {r['shots']} | {r['test']} | {r['subset']} | {r['k']} | {r['exact_top1_pct']} | {r['mc_top1_pct']} | "
             f"{r['ci_words']} | {r['repo_top1_pct']} | {r['match']} |")
L += ["", "## M7 prior shift", "", "| test | condition | classes | share of top-1 in classes | share among other words' clips | closed-set top-1 |",
      "|---|---|---|---|---|---|"]
for r in ps_rows:
    L.append(f"| {r['test']} | {r['condition']} | {r['classes']} | {r.get('share_top1_in_classes_pct', '')} | "
             f"{r.get('share_among_clips_of_other_words_pct', '')} | {r['closed_set_top1_on_those_words_pct']} |")
n_chk = sum(r["p_agree"] != "yes" for r in repo_p)
L += ["", f"## Permutation p: ours vs repo ({len(repo_p)} contrasts compared, {n_chk} outside Monte Carlo tolerance)", ""]
(OUT / "integrity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[:12]))
print(f"issues: {len(issues)}; contrasts compared {len(repo_p)}, p disagreements {n_chk}")
