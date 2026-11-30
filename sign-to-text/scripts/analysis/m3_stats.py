"""Statistics, per-word analysis and confusions for the M3 HFAD grid (read-only; numpy only).

    .venv\\Scripts\\python scripts\\analysis\\m3_stats.py          (run m3_landmark_features.py first)

Unit of analysis = the test WORD (one HFAD clip per word). For each condition x shots, a word's score is its
correctness averaged over the 3 seeds (0, 1/3, 2/3 or 1), so seed noise is averaged out before resampling words.

  accuracy CIs     percentile bootstrap over words (B = 20000) of the seed-averaged accuracy; plus a two-level
                   bootstrap (words AND seeds resampled) that also carries seed-to-seed variation.
  paired contrasts per-word difference of seed-averaged correctness (A - B, same words):
                     - mean difference with a paired bootstrap CI over words,
                     - two-sided p from a paired sign-flip permutation test (200000 random flips),
                     - exact McNemar on the seed-majority vote (word counted correct if >= 2 of 3 seeds),
                     - two-level bootstrap CI (words and seeds resampled independently for A and B).
                   Holm correction within each family (listed in the output).
Outputs in results/analysis_m3/: accuracy_ci.csv, contrasts.csv, per_word.csv, group_effects.csv,
confusions.csv, analysis_tables.md.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "results/kaggle_rumooz-m3-grid/results/m3_grid"
PILOT = ROOT / "results/kaggle_rumooz-m3-pilot/results/m3_pilot"
OUT = ROOT / "results/analysis_m3"
CONDS = ["stgcn_scratch", "include_stgcn", "include_slgcn", "raw_dpc", "include_dpc"]
PRE = CONDS[1:]
SHOTS = ["1", "2"]
SEEDS = [0, 1, 2]
SUBSETS = ["all", "full", "clean"]
B_BOOT = 20000
B_PERM = 200000
RNG = np.random.default_rng(20261026)

# Rough English concept match between the 100 PSL words and INCLUDE's 263 classes (exact word after removing
# numbering / punctuation, plus one synonym). LOOSE = related but not the same concept (reported separately).
INCLUDE_SYNONYM = {"airplane": "plane"}
INCLUDE_LOOSE = {"difficult": "hard", "work": "job", "people": "crowd", "garden": "park", "desk": "table",
                 "crow": "bird", "peacock": "bird", "notebook": "book", "classroom": "school", "principal": "teacher",
                 "examination": "school", "elephant": "animal", "come": "", "first": "second (number)"}


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(s: str) -> str:
    s = re.sub(r"^\s*(\d+\.|ex\.)\s*", "", s.strip().lower())
    return re.sub(r"[^a-z ()]", "", s).strip()


# ---------------------------------------------------------------------------------------------
# stats helpers
# ---------------------------------------------------------------------------------------------

def boot_idx(n: int, b: int = B_BOOT) -> np.ndarray:
    return RNG.integers(0, n, size=(b, n))


def ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def word_boot_mean(v: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return v[idx].mean(1)


def hier_boot_mean(m: np.ndarray, b: int = B_BOOT) -> np.ndarray:
    """m: (seeds, words). Resample words and seeds (with replacement) per replicate."""
    s, n = m.shape
    wi = RNG.integers(0, n, size=(b, n))
    si = RNG.integers(0, s, size=(b, s))
    out = np.empty(b)
    for k in range(b):
        out[k] = m[np.ix_(si[k], wi[k])].mean()
    return out


def hier_boot_diff(ma: np.ndarray, mb: np.ndarray, b: int = 5000) -> np.ndarray:
    s, n = ma.shape
    out = np.empty(b)
    for k in range(b):
        w = RNG.integers(0, n, size=n)
        sa, sb = RNG.integers(0, s, size=s), RNG.integers(0, s, size=s)
        out[k] = ma[np.ix_(sa, w)].mean() - mb[np.ix_(sb, w)].mean()
    return out


def signflip_p(d: np.ndarray, b: int = B_PERM) -> float:
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.mean())
    if len(d) <= 16:  # exact
        tot = 0
        for mask in range(1 << len(d)):
            sg = np.array([1 if (mask >> i) & 1 else -1 for i in range(len(d))])
            tot += abs((sg * d).mean()) >= obs - 1e-12
        return tot / (1 << len(d))
    cnt = 0
    chunk = 20000
    for start in range(0, b, chunk):
        sg = RNG.choice([-1.0, 1.0], size=(min(chunk, b - start), len(d)))
        cnt += int((np.abs((sg * d).mean(1)) >= obs - 1e-12).sum())
    return (cnt + 1) / (b + 1)


def binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Bin(n, p)."""
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def perm_group_diff(v: np.ndarray, g: np.ndarray, b: int = 50000) -> float:
    """Two-sided permutation p for mean(v[g]) - mean(v[~g])."""
    if g.sum() == 0 or (~g).sum() == 0:
        return float("nan")
    obs = abs(v[g].mean() - v[~g].mean())
    cnt = 0
    for _ in range(b // 1000):
        perm = np.array([RNG.permutation(len(v)) for _ in range(1000)])
        gp = g[perm]
        dd = np.abs((v[None] * gp).sum(1) / g.sum() - (v[None] * ~gp).sum(1) / (~g).sum())
        cnt += int((dd >= obs - 1e-12).sum())
    return (cnt + 1) / (b + 1)


def perm_kgroup(v: np.ndarray, labels: np.ndarray, b: int = 20000) -> float:
    """Permutation p for the between-group sum of squares (k groups)."""
    cats = [c for c in np.unique(labels)]

    def ss(lab):
        return sum((lab == c).sum() * (v[lab == c].mean() - v.mean()) ** 2 for c in cats)

    obs = ss(labels)
    cnt = sum(ss(RNG.permutation(labels)) >= obs - 1e-12 for _ in range(b))
    return (cnt + 1) / (b + 1)


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------

def load() -> dict:
    pairs = read_csv(ROOT / "configs/test_pairs_100.csv")
    words = [r["word_id"] for r in pairs]
    label = {r["word_id"]: r["english_label"] for r in pairs}
    subs = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    mask = {"all": np.ones(len(words), bool)}
    for s in ("full", "clean"):
        mask[s] = np.array([w in set(subs[s]) for w in words])
    T1, T5, P1, P5 = {}, {}, {}, {}
    for c in CONDS:
        for s in SHOTS:
            t1, t5, p1, p5 = [], [], [], []
            for sd in SEEDS:
                rows = {r["word_id"]: r for r in read_csv(GRID / f"{c}__shots-{s}__seed-{sd}__pred.csv")}
                top = [rows[w]["top5_pred_word_ids"].split("|") for w in words]
                t1.append([tp[0] == w for tp, w in zip(top, words)])
                t5.append([w in tp for tp, w in zip(top, words)])
                p1.append([tp[0] for tp in top])
                p5.append(top)
            T1[c, s], T5[c, s] = np.array(t1, float), np.array(t5, float)
            P1[c, s], P5[c, s] = p1, p5
    pilot = {}
    for c in CONDS:
        hits = defaultdict(list)
        for sd in SEEDS:
            for r in read_csv(PILOT / f"e200/{c}__shots-1__seed-{sd}__pred.csv"):
                hits[r["word_id"]].append(int(r["correct_top1"]))
        pilot[c] = hits
    return {"words": words, "label": label, "mask": mask, "T1": T1, "T5": T5, "P1": P1, "P5": P5, "pilot": pilot,
            "subsets": subs}


def word_meta(D: dict) -> dict[str, dict]:
    words = D["words"]
    rev = {r["word_id"]: r for r in read_csv(ROOT / "configs/same_sign_review_pass1.csv")}
    sig = {r["word_id"]: r for r in read_csv(OUT / "psl_signer_visual.csv")}
    feat = {r["word_id"]: r for r in read_csv(OUT / "word_features.csv")}
    inc = set()
    for f in ("train_include.csv", "test_include.csv"):
        for r in read_csv(ROOT / "models/openhands/include_metadata/Train_Test_Split" / f):
            inc.add(norm(r["Word"]))
    inc_words = set()
    for c in inc:
        c = re.sub(r"\s*\(.*?\)", "", c).strip()       # "you (plural)" -> "you", "second (number)" -> "second"
        inc_words.add(c)
        inc_words.update(p.strip() for p in re.split(r"\bor\b", c))  # "street or road"
        if c in ("big large", "small little"):         # two synonyms in one class name
            inc_words.update(c.split())
        # phrases ("how are you", "good morning", "thank you") are NOT split into words
    D["include_classes"] = sorted(inc)
    meta = {}
    for w in words:
        lab = norm(D["label"][w].replace("?", ""))
        lab = {"four": "four", "true": "true", "10": "ten"}.get(lab, lab)
        m_exact = lab in inc_words or INCLUDE_SYNONYM.get(lab, "") in inc_words
        meta[w] = {"label": D["label"][w], "verdict": rev[w]["verdict"], "confidence": rev[w]["confidence"],
                   "one_handed_psl": rev[w]["one_handed_top"], "one_handed_hfad": rev[w]["one_handed_bottom"],
                   "signer_group": sig[w]["signer_group"], "signer_cluster": sig[w]["signer_cluster"],
                   "include_match": int(m_exact),
                   "include_loose": int(m_exact or (lab in INCLUDE_LOOSE and INCLUDE_LOOSE[lab] != "")),
                   "in_full": int(w in set(D["subsets"]["full"])), "in_clean": int(w in set(D["subsets"]["clean"])),
                   **{k: feat[w][k] for k in ("psl_duplicate_take", "psl_split_method", "psl_w", "psl_fps", "psl_rh", "psl_no_hand",
                                              "psl_lh", "psl_shoulder_w", "hfad_frames", "hfad_rh", "hfad_lh",
                                              "hfad_no_hand", "hfad_wrist_below", "hfad_shoulder_w")}}
    return meta


# ---------------------------------------------------------------------------------------------
# analyses
# ---------------------------------------------------------------------------------------------

def accuracy_table(D: dict) -> list[dict]:
    rows = []
    for sub in SUBSETS:
        m = D["mask"][sub]
        idx = boot_idx(int(m.sum()))
        for c in CONDS:
            for s in SHOTS:
                for k, T in (("top1", D["T1"]), ("top5", D["T5"])):
                    M = T[c, s][:, m]
                    v = M.mean(0)
                    wb = word_boot_mean(v, idx)
                    hb = hier_boot_mean(M, 4000)
                    per_seed = M.mean(1)
                    rows.append({"subset": sub, "n_words": int(m.sum()), "condition": c, "shots": s, "metric": k,
                                 "mean_pct": 100 * v.mean(), "sd_seeds_pct": 100 * per_seed.std(ddof=1),
                                 "se_words_pct": 100 * wb.std(), "ci_words_lo": 100 * ci(wb)[0], "ci_words_hi": 100 * ci(wb)[1],
                                 "ci_2level_lo": 100 * ci(hb)[0], "ci_2level_hi": 100 * ci(hb)[1],
                                 "majority_correct": int((M.sum(0) >= 2).sum()), "any_seed_correct": int((M.sum(0) >= 1).sum())})
    return rows


def contrast(D: dict, sub: str, k: str, a: tuple, b: tuple) -> dict:
    T = D["T1"] if k == "top1" else D["T5"]
    m = D["mask"][sub]
    A, Bm = T[a][:, m], T[b][:, m]
    d = A.mean(0) - Bm.mean(0)
    idx = boot_idx(len(d))
    bd = d[idx].mean(1)
    hb = hier_boot_diff(A, Bm, 3000)
    va, vb = A.sum(0) >= 2, Bm.sum(0) >= 2
    b01, b10 = int((va & ~vb).sum()), int((~va & vb).sum())
    pooled_b = int(((A == 1) & (Bm == 0)).sum())
    pooled_c = int(((A == 0) & (Bm == 1)).sum())
    return {"subset": sub, "n_words": int(m.sum()), "metric": k, "A": f"{a[0]} {a[1]}-shot", "B": f"{b[0]} {b[1]}-shot",
            "A_pct": 100 * A.mean(), "B_pct": 100 * Bm.mean(), "diff_pp": 100 * d.mean(),
            "ci_lo": 100 * ci(bd)[0], "ci_hi": 100 * ci(bd)[1], "ci2_lo": 100 * ci(hb)[0], "ci2_hi": 100 * ci(hb)[1],
            "p_perm": signflip_p(d), "words_A_better": int((d > 0).sum()), "words_B_better": int((d < 0).sum()),
            "mcnemar_A_only": b01, "mcnemar_B_only": b10, "p_mcnemar_majority": binom_two_sided(b01, b01 + b10),
            "p_mcnemar_pooled_seeds": binom_two_sided(pooled_b, pooled_b + pooled_c)}


def contrasts(D: dict) -> list[dict]:
    rows = []
    for sub in SUBSETS:
        for k in ("top1", "top5"):
            fam = []
            for s in SHOTS:
                for c in PRE:
                    fam.append(contrast(D, sub, k, (c, s), ("stgcn_scratch", s)))
            for r, p in zip(fam, holm([r["p_perm"] for r in fam])):
                r["family"] = "F1 pretrained vs scratch (8 tests)"
                r["p_holm"] = p
            rows += fam
            fam = []
            for s in SHOTS:
                for c in ("include_slgcn", "include_stgcn", "raw_dpc"):
                    fam.append(contrast(D, sub, k, ("include_dpc", s), (c, s)))
                fam.append(contrast(D, sub, k, ("include_slgcn", s), ("include_stgcn", s)))
            for r, p in zip(fam, holm([r["p_perm"] for r in fam])):
                r["family"] = "F2 between pretrained models (8 tests)"
                r["p_holm"] = p
            rows += fam
            fam = [contrast(D, sub, k, (c, "2"), (c, "1")) for c in CONDS]
            for r, p in zip(fam, holm([r["p_perm"] for r in fam])):
                r["family"] = "F3 2-shot vs 1-shot (5 tests)"
                r["p_holm"] = p
            rows += fam
    return rows


def pooled_contrasts(D: dict) -> list[dict]:
    """Average of the 4 pretrained conditions vs scratch, and 2-shot vs 1-shot averaged over the 5 conditions."""
    out = []
    for sub in SUBSETS:
        m = D["mask"][sub]
        for k, T in (("top1", D["T1"]), ("top5", D["T5"])):
            for s in SHOTS:
                pre = np.mean([T[c, s][:, m].mean(0) for c in PRE], 0)
                d = pre - T["stgcn_scratch", s][:, m].mean(0)
                bd = d[boot_idx(len(d))].mean(1)
                out.append({"subset": sub, "metric": k, "contrast": f"mean of 4 pretrained vs scratch, {s}-shot",
                            "diff_pp": 100 * d.mean(), "ci_lo": 100 * ci(bd)[0], "ci_hi": 100 * ci(bd)[1], "p_perm": signflip_p(d)})
            d = np.mean([T[c, "2"][:, m].mean(0) - T[c, "1"][:, m].mean(0) for c in CONDS], 0)
            bd = d[boot_idx(len(d))].mean(1)
            out.append({"subset": sub, "metric": k, "contrast": "2-shot vs 1-shot, mean over 5 conditions",
                        "diff_pp": 100 * d.mean(), "ci_lo": 100 * ci(bd)[0], "ci_hi": 100 * ci(bd)[1], "p_perm": signflip_p(d)})
    return out


def chance_tests(D: dict) -> list[dict]:
    out = []
    for c in CONDS:
        for s in SHOTS:
            for k, T, p0 in (("top1", D["T1"], 0.01), ("top5", D["T5"], 0.05)):
                hits = T[c, s].sum(1).astype(int)
                out.append({"condition": c, "shots": s, "metric": k, "hits_per_seed": [int(h) for h in hits],
                            "p_vs_chance_worst_seed": binom_sf(int(hits.min()), 100, p0)})
    return out


def per_word(D: dict, meta: dict) -> list[dict]:
    rows = []
    best = ("include_dpc", "2")
    for i, w in enumerate(D["words"]):
        r = {"word_id": w, **meta[w]}
        for c in CONDS:
            for s in SHOTS:
                r[f"{c}_{s}s_top1"] = int(D["T1"][c, s][:, i].sum())
                r[f"{c}_{s}s_top5"] = int(D["T5"][c, s][:, i].sum())
        preds = Counter(D["P1"][best][sd][i] for sd in SEEDS)
        r["best_model_top1_preds"] = "|".join(f"{D['label'][p]}x{n}" for p, n in preds.most_common())
        ph = D["pilot"]["include_dpc"].get(w)
        r["pilot_include_dpc_heldout_top1"] = sum(ph) if ph else ""
        r["all_runs_top1_hits_of_30"] = int(sum(D["T1"][c, s][:, i].sum() for c in CONDS for s in SHOTS))
        rows.append(r)
    return rows


def group_effects(D: dict, meta: dict) -> list[dict]:
    words = D["words"]
    out = []
    v_best = D["T1"]["include_dpc", "2"].mean(0)
    v_best5 = D["T5"]["include_dpc", "2"].mean(0)
    v_scr = D["T1"]["stgcn_scratch", "2"].mean(0)
    v_pre = np.mean([D["T1"][c, s].mean(0) for c in PRE for s in SHOTS], 0)
    v_scr_all = np.mean([D["T1"]["stgcn_scratch", s].mean(0) for s in SHOTS], 0)
    gain = v_pre - v_scr_all
    v_all = np.mean([D["T1"][c, s].mean(0) for c in CONDS for s in SHOTS], 0)
    full = D["mask"]["full"]

    def fval(k, default=np.nan):
        return np.array([float(meta[w][k]) if meta[w][k] not in ("", None) else default for w in words])

    hand_bins = np.digitize(fval("hfad_no_hand"), [0.2, 0.5])
    groupings = {
        "INCLUDE concept match (exact)": np.array([("yes" if meta[w]["include_match"] else "no") for w in words]),
        "INCLUDE concept match (loose)": np.array([("yes" if meta[w]["include_loose"] else "no") for w in words]),
        "same-sign verdict": np.array([meta[w]["verdict"] for w in words]),
        "one-handed in PSL (review)": np.array([{"y": "one", "n": "two", "?": "unclear"}[meta[w]["one_handed_psl"]] for w in words]),
        "one-handed in HFAD (review)": np.array([{"y": "one", "n": "two", "?": "unclear"}[meta[w]["one_handed_hfad"]] for w in words]),
        "hand count agrees PSL vs HFAD": np.array([("agree" if meta[w]["one_handed_psl"] == meta[w]["one_handed_hfad"]
                                                   else ("unclear" if "?" in (meta[w]["one_handed_psl"],) else "differ"))
                                                  for w in words]),
        "PSL signer group (visual)": np.array([meta[w]["signer_group"] for w in words]),
        "PSL duplicate take (2-shot = 1 take twice)": np.array([("dup" if meta[w]["psl_duplicate_take"] == "1" else "two takes") for w in words]),
        "HFAD frames with no hand": np.array([["<20%", "20-50%", ">50%"][b] for b in hand_bins]),
        "PSL signer cluster (visual)": np.array([meta[w]["signer_cluster"] for w in words]),
    }
    for name, lab in groupings.items():
        for scope, sel in (("all", np.ones(len(words), bool)), ("full", full)):
            L = lab[sel]
            cats = sorted(set(L))
            p_best = perm_kgroup(v_best[sel], L, 5000) if len(cats) > 1 else float("nan")
            p_gain = perm_kgroup(gain[sel], L, 5000) if len(cats) > 1 else float("nan")
            for cat in cats:
                g = L == cat
                out.append({"grouping": name, "scope": scope, "group": cat, "n_words": int(g.sum()),
                            "include_dpc_2s_top1_pct": 100 * v_best[sel][g].mean(),
                            "include_dpc_2s_top5_pct": 100 * v_best5[sel][g].mean(),
                            "scratch_2s_top1_pct": 100 * v_scr[sel][g].mean(),
                            "pretrained_mean_top1_pct": 100 * v_pre[sel][g].mean(),
                            "gain_pretrained_minus_scratch_pp": 100 * gain[sel][g].mean(),
                            "all_runs_mean_top1_pct": 100 * v_all[sel][g].mean(),
                            "p_perm_include_dpc": p_best, "p_perm_gain": p_gain})
    # pilot by signer group (held-out take, include_dpc, e200)
    return out


def confusions(D: dict, meta: dict) -> tuple[list[dict], list[dict], list[dict]]:
    words, label = D["words"], D["label"]
    summ = []
    man_classes = {w for w in words if meta[w]["signer_group"] == "man"}
    for c in CONDS:
        for s in SHOTS:
            preds = [p for sd in SEEDS for p in D["P1"][c, s][sd]]
            cnt = Counter(preds)
            pr = np.array(list(cnt.values())) / len(preds)
            top = cnt.most_common(3)
            per_seed_max = [Counter(D["P1"][c, s][sd]).most_common(1)[0][1] for sd in SEEDS]
            summ.append({"condition": c, "shots": s, "distinct_pred_classes_of_100": len(cnt),
                         "max_clips_one_class_per_seed": max(per_seed_max),
                         "norm_entropy": float(-(pr * np.log(pr)).sum() / np.log(100)),
                         "top3_predicted": "; ".join(f"{label[p]} {n}/300" for p, n in top),
                         "share_pred_man_signed_classes_pct": 100 * np.mean([p in man_classes for p in preds]),
                         "share_pred_woman_signed_pct": 100 * np.mean([meta[p]["signer_group"] == "woman" for p in preds]),
                         "share_pred_boy_signed_pct": 100 * np.mean([meta[p]["signer_group"] == "boy" for p in preds])})
    pairs = Counter()
    for c in CONDS:
        for s in SHOTS:
            for sd in SEEDS:
                for w, p in zip(words, D["P1"][c, s][sd]):
                    if p != w:
                        pairs[w, p] += 1
    top_pairs = [{"true": label[w], "true_id": w, "predicted": label[p], "pred_id": p, "runs_of_30": n,
                  "same_signer_cluster": int(meta[w]["signer_cluster"] == meta[p]["signer_cluster"])}
                 for (w, p), n in pairs.most_common(25)]
    best = Counter(p for sd in SEEDS for p in D["P1"]["include_dpc", "2"][sd])
    best_rows = [{"predicted": label[p], "pred_id": p, "times_of_300": n,
                  "of_which_correct": sum(1 for sd in SEEDS for w, q in zip(words, D["P1"]["include_dpc", "2"][sd]) if q == p and w == p),
                  "signer_group": meta[p]["signer_group"]} for p, n in best.most_common(12)]
    return summ, top_pairs, best_rows


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_perm_p(x: np.ndarray, y: np.ndarray, b: int = 20000) -> float:
    obs = abs(spearman(x, y))
    cnt = sum(abs(spearman(x, RNG.permutation(y))) >= obs - 1e-12 for _ in range(b))
    return (cnt + 1) / (b + 1)


def missing_hand_attractors(D: dict, meta: dict) -> list[dict]:
    """Do WRONG predictions go to classes whose PSL training takes often have no hand detected?
    (HFAD clips: no hand in ~37% of frames vs ~10% for PSL takes.)
      - Spearman over the 100 classes: class's PSL no-hand fraction vs how often it is wrongly predicted;
      - per wrong prediction: PSL no-hand fraction of the predicted class minus that of the true class
        (mean, and share of wrong predictions where it is higher; sign test)."""
    words = D["words"]
    nh = np.array([float(meta[w]["psl_no_hand"]) for w in words])
    pos = {w: i for i, w in enumerate(words)}
    fallback = {w for w in words if meta[w]["psl_split_method"] != "rest"}  # takes cut by the splitter's fallback
    out = []
    for c in CONDS + ["all conditions"]:
        cs = CONDS if c == "all conditions" else [c]
        cnt = np.zeros(len(words))
        diffs = []
        for cc in cs:
            for s in SHOTS:
                for sd in SEEDS:
                    for i, p in enumerate(D["P1"][cc, s][sd]):
                        if p != words[i]:
                            cnt[pos[p]] += 1
                            diffs.append(nh[pos[p]] - nh[i])
        diffs = np.array(diffs)
        up, down = int((diffs > 0).sum()), int((diffs < 0).sum())
        out.append({"condition": c, "spearman_class_no_hand_vs_times_wrongly_predicted": spearman(nh, cnt),
                    "p_perm": spearman_perm_p(nh, cnt, 5000), "n_wrong": len(diffs),
                    "mean_no_hand_pred_minus_true_pp": 100 * float(diffs.mean()),
                    "share_pred_class_more_missing_pct": 100 * up / max(up + down, 1),
                    "p_sign": binom_two_sided(up, up + down),
                    "pct_wrong_preds_on_7_fallback_split_classes": 100 * float(sum(cnt[pos[w]] for w in fallback) / max(cnt.sum(), 1))})
    return out


def seed_agreement(D: dict) -> list[dict]:
    out = []
    for c in CONDS:
        for s in SHOTS:
            P = D["P1"][c, s]
            ag = [np.mean([a == b for a, b in zip(P[i], P[j])]) for i, j in ((0, 1), (0, 2), (1, 2))]
            T = D["T1"][c, s]
            out.append({"condition": c, "shots": s, "top1_agreement_between_seeds_pct": 100 * float(np.mean(ag)),
                        "words_correct_in_all_3": int((T.sum(0) == 3).sum()), "in_2": int((T.sum(0) == 2).sum()),
                        "in_1": int((T.sum(0) == 1).sum()), "in_0": int((T.sum(0) == 0).sum())})
    return out


def rank_fusion(D: dict, runs: list[tuple]) -> dict:
    """Approximate ensemble from saved top-5 lists only (logits were not saved): Borda score 5..1 per run,
    summed over runs; ties broken by the first run's order. Reported for curiosity, not as a result."""
    words = D["words"]
    hit1, hit5 = [], []
    for i, w in enumerate(words):
        score = defaultdict(float)
        for (c, s, sd) in runs:
            for r, p in enumerate(D["P5"][c, s][sd][i]):
                score[p] += 5 - r
        ranked = sorted(score, key=lambda p: -score[p])
        hit1.append(ranked[0] == w)
        hit5.append(w in ranked[:5])
    m = D["mask"]
    return {sub: {"top1_pct": 100 * float(np.mean(np.array(hit1)[m[sub]])), "top5_pct": 100 * float(np.mean(np.array(hit5)[m[sub]]))}
            for sub in SUBSETS}


def include_stratified(D: dict, meta: dict) -> list[dict]:
    words = D["words"]
    best = D["T1"]["include_dpc", "2"].mean(0)
    scr = D["T1"]["stgcn_scratch", "2"].mean(0)
    out = []
    strata = {"all words": lambda w: True, "without the boy-signed words": lambda w: meta[w]["signer_group"] != "boy",
              "clean": lambda w: meta[w]["in_clean"] == 1, "PSL signer woman": lambda w: meta[w]["signer_group"] == "woman",
              "PSL signer man": lambda w: meta[w]["signer_group"] == "man"}
    for name, f in strata.items():
        for m in (1, 0):
            idx = [i for i, w in enumerate(words) if f(w) and meta[w]["include_match"] == m]
            out.append({"stratum": name, "concept_in_INCLUDE": "yes" if m else "no", "n_words": len(idx),
                        "include_dpc_2s_top1_pct": 100 * float(best[idx].mean()), "scratch_2s_top1_pct": 100 * float(scr[idx].mean()),
                        "diff_pp": 100 * float(best[idx].mean() - scr[idx].mean())})
    return out


def pilot_vs_hfad(D: dict, meta: dict) -> dict:
    words = D["words"]
    out = {}
    for c in CONDS:
        ph = D["pilot"][c]
        sel = [i for i, w in enumerate(words) if w in ph]
        pil = np.array([np.mean(ph[words[i]]) for i in sel])
        hf = D["T1"][c, "1"].mean(0)[sel]
        out[c] = {"n_words": len(sel), "pilot_pct": 100 * pil.mean(), "hfad_1shot_same_words_pct": 100 * hf.mean(),
                  "pilot_maj_and_hfad_maj": int(((pil >= 2 / 3) & (hf >= 2 / 3)).sum()),
                  "pilot_maj_not_hfad": int(((pil >= 2 / 3) & (hf < 2 / 3)).sum()),
                  "hfad_maj_not_pilot": int(((pil < 2 / 3) & (hf >= 2 / 3)).sum()),
                  "neither": int(((pil < 2 / 3) & (hf < 2 / 3)).sum())}
        grp = defaultdict(list)
        for i, w in zip(sel, [words[i] for i in sel]):
            grp[meta[w]["signer_group"]].append(np.mean(ph[w]))
        out[c]["pilot_by_signer_group_pct"] = {g: round(100 * float(np.mean(v)), 1) for g, v in sorted(grp.items())}
    return out


# ---------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def fp(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    D = load()
    meta = word_meta(D)
    acc = accuracy_table(D)
    con = contrasts(D)
    pooled = pooled_contrasts(D)
    chance = chance_tests(D)
    pw = per_word(D, meta)
    ge = group_effects(D, meta)
    csumm, cpairs, cbest = confusions(D, meta)
    pvh = pilot_vs_hfad(D, meta)
    attr = missing_hand_attractors(D, meta)
    agree = seed_agreement(D)
    incs = include_stratified(D, meta)
    fusion = {"include_dpc 2-shot, 3 seeds": rank_fusion(D, [("include_dpc", "2", sd) for sd in SEEDS]),
              "include_dpc 1+2-shot, 6 runs": rank_fusion(D, [("include_dpc", s, sd) for s in SHOTS for sd in SEEDS]),
              "4 pretrained x 2-shot x 3 seeds (12 runs)": rank_fusion(D, [(c, "2", sd) for c in PRE for sd in SEEDS])}
    write_csv(OUT / "missing_hand_attractors.csv", attr)
    write_csv(OUT / "seed_agreement.csv", agree)
    write_csv(OUT / "include_stratified.csv", incs)
    (OUT / "rank_fusion.json").write_text(json.dumps(fusion, indent=1), encoding="utf-8")
    write_csv(OUT / "accuracy_ci.csv", acc)
    write_csv(OUT / "contrasts.csv", con + [{"family": "pooled", **r} for r in pooled])
    write_csv(OUT / "per_word.csv", pw)
    write_csv(OUT / "group_effects.csv", ge)
    write_csv(OUT / "confusions.csv", [{"table": "summary", **r} for r in csumm] + [{"table": "top_pairs_all_runs", **r} for r in cpairs]
              + [{"table": "include_dpc_2shot_most_predicted", **r} for r in cbest])
    (OUT / "pilot_vs_hfad.json").write_text(json.dumps(pvh, indent=1), encoding="utf-8")
    (OUT / "chance_tests.json").write_text(json.dumps(chance, indent=1, default=int), encoding="utf-8")

    L = ["# M3 analysis tables (generated by scripts/analysis/m3_stats.py)", "",
         "Percentages. CI = 95% percentile bootstrap over test words of the seed-averaged score; 2-level CI also "
         "resamples seeds. p = paired sign-flip permutation test on per-word seed-averaged differences; Holm within family.", ""]
    for sub in SUBSETS:
        L += [f"## Accuracy, subset `{sub}`", "", "| condition | shots | top-1 | 95% CI (words) | 2-level CI | sd seeds | top-5 | 95% CI (words) |",
              "|---|---|---|---|---|---|---|---|"]
        for c in CONDS:
            for s in SHOTS:
                a1 = next(r for r in acc if (r["subset"], r["condition"], r["shots"], r["metric"]) == (sub, c, s, "top1"))
                a5 = next(r for r in acc if (r["subset"], r["condition"], r["shots"], r["metric"]) == (sub, c, s, "top5"))
                L.append(f"| {c} | {s} | {a1['mean_pct']:.1f} | {a1['ci_words_lo']:.1f}-{a1['ci_words_hi']:.1f} | "
                         f"{a1['ci_2level_lo']:.1f}-{a1['ci_2level_hi']:.1f} | {a1['sd_seeds_pct']:.1f} | {a5['mean_pct']:.1f} | "
                         f"{a5['ci_words_lo']:.1f}-{a5['ci_words_hi']:.1f} |")
        L.append("")
    for sub in SUBSETS:
        for k in ("top1", "top5"):
            L += [f"## Contrasts, `{sub}`, {k}", "", "| family | A | B | A | B | diff (pp) | 95% CI | 2-level CI | p perm | p Holm | McNemar (maj.) A-only/B-only, p |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in con:
                if r["subset"] == sub and r["metric"] == k:
                    L.append(f"| {r['family'][:2]} | {r['A']} | {r['B']} | {r['A_pct']:.1f} | {r['B_pct']:.1f} | {r['diff_pp']:+.1f} | "
                             f"{r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | {r['ci2_lo']:+.1f} to {r['ci2_hi']:+.1f} | {fp(r['p_perm'])} | "
                             f"{fp(r['p_holm'])} | {r['mcnemar_A_only']}/{r['mcnemar_B_only']}, {fp(r['p_mcnemar_majority'])} |")
            L.append("")
    L += ["## Pooled contrasts", "", "| subset | metric | contrast | diff (pp) | 95% CI | p perm |", "|---|---|---|---|---|---|"]
    for r in pooled:
        L.append(f"| {r['subset']} | {r['metric']} | {r['contrast']} | {r['diff_pp']:+.1f} | {r['ci_lo']:+.1f} to {r['ci_hi']:+.1f} | {fp(r['p_perm'])} |")
    L += ["", "## Above chance? (binomial, worst seed, n=100, chance 1% top-1 / 5% top-5)", "", "| condition | shots | metric | hits per seed | p (worst seed) |", "|---|---|---|---|---|"]
    for r in chance:
        L.append(f"| {r['condition']} | {r['shots']} | {r['metric']} | {r['hits_per_seed']} | {fp(r['p_vs_chance_worst_seed'])} |")
    L += ["", "## Group effects (exploratory; top-1, seed-averaged; p = permutation test of group differences)", "",
          "| grouping | scope | group | n | include_dpc 2s top-1 | top-5 | scratch 2s top-1 | pretrained mean | gain vs scratch (pp) | p (include_dpc) | p (gain) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ge:
        L.append(f"| {r['grouping']} | {r['scope']} | {r['group']} | {r['n_words']} | {r['include_dpc_2s_top1_pct']:.1f} | {r['include_dpc_2s_top5_pct']:.1f} | "
                 f"{r['scratch_2s_top1_pct']:.1f} | {r['pretrained_mean_top1_pct']:.1f} | {r['gain_pretrained_minus_scratch_pp']:+.1f} | "
                 f"{fp(r['p_perm_include_dpc'])} | {fp(r['p_perm_gain'])} |")
    L += ["", "## Prediction spread (top-1, 3 seeds x 100 clips = 300 predictions per row)", "",
          "| condition | shots | distinct classes predicted | max clips on one class (one seed) | norm. entropy | top-3 predicted | % preds on man-signed classes (41% of classes) |",
          "|---|---|---|---|---|---|---|"]
    for r in csumm:
        L.append(f"| {r['condition']} | {r['shots']} | {r['distinct_pred_classes_of_100']} | {r['max_clips_one_class_per_seed']} | {r['norm_entropy']:.2f} | "
                 f"{r['top3_predicted']} | {r['share_pred_man_signed_classes_pct']:.0f} |")
    L += ["", "## Most frequent confusions over all 30 runs (true -> predicted, number of runs)", "",
          "| true | predicted | runs of 30 | same PSL signer |", "|---|---|---|---|"]
    for r in cpairs:
        L.append(f"| {r['true']} | {r['predicted']} | {r['runs_of_30']} | {'yes' if r['same_signer_cluster'] else 'no'} |")
    L += ["", "## include_dpc 2-shot: most predicted classes", "", "| predicted | times of 300 | of which correct | PSL signer |", "|---|---|---|---|"]
    for r in cbest:
        L.append(f"| {r['predicted']} | {r['times_of_300']} | {r['of_which_correct']} | {r['signer_group']} |")
    L += ["", "## Pilot (held-out dictionary take, e200, 1-shot) vs HFAD 1-shot, same words", "",
          "| condition | words | pilot top-1 | HFAD top-1 | both (maj.) | pilot only | HFAD only | neither | pilot by PSL signer |", "|---|---|---|---|---|---|---|---|---|"]
    for c, r in pvh.items():
        L.append(f"| {c} | {r['n_words']} | {r['pilot_pct']:.1f} | {r['hfad_1shot_same_words_pct']:.1f} | {r['pilot_maj_and_hfad_maj']} | "
                 f"{r['pilot_maj_not_hfad']} | {r['hfad_maj_not_pilot']} | {r['neither']} | {r['pilot_by_signer_group_pct']} |")
    L += ["", "## Missing-hand attractors (do wrong predictions go to classes whose PSL takes often lack a detected hand?)", "",
          "| condition | Spearman (class no-hand share vs times wrongly predicted) | p | wrong preds | mean no-hand share, predicted minus true class (pp) | % wrong preds to a class with more missing hands | p (sign) | % wrong preds on the 7 classes whose takes were cut by the splitter fallback (7% of classes) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in attr:
        L.append(f"| {r['condition']} | {r['spearman_class_no_hand_vs_times_wrongly_predicted']:.2f} | {fp(r['p_perm'])} | {r['n_wrong']} | "
                 f"{r['mean_no_hand_pred_minus_true_pp']:+.1f} | {r['share_pred_class_more_missing_pct']:.0f} | {fp(r['p_sign'])} | {r['pct_wrong_preds_on_7_fallback_split_classes']:.1f} |")
    L += ["", "## Seed agreement", "", "| condition | shots | top-1 agreement between seeds (%) | words right in 3 / 2 / 1 / 0 seeds |", "|---|---|---|---|"]
    for r in agree:
        L.append(f"| {r['condition']} | {r['shots']} | {r['top1_agreement_between_seeds_pct']:.0f} | {r['words_correct_in_all_3']} / {r['in_2']} / {r['in_1']} / {r['in_0']} |")
    L += ["", "## INCLUDE concept overlap, stratified (top-1, 2-shot)", "", "| stratum | concept in INCLUDE | n | include_dpc | scratch | diff (pp) |", "|---|---|---|---|---|---|"]
    for r in incs:
        L.append(f"| {r['stratum']} | {r['concept_in_INCLUDE']} | {r['n_words']} | {r['include_dpc_2s_top1_pct']:.1f} | {r['scratch_2s_top1_pct']:.1f} | {r['diff_pp']:+.1f} |")
    L += ["", "## Approximate rank-fusion ensemble from saved top-5 lists (exploratory)", "", "| runs fused | subset | top-1 | top-5 |", "|---|---|---|---|"]
    for k, v in fusion.items():
        for sub in SUBSETS:
            L.append(f"| {k} | {sub} | {v[sub]['top1_pct']:.1f} | {v[sub]['top5_pct']:.1f} |")
    (OUT / "analysis_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", [p.name for p in sorted(OUT.iterdir())])


if __name__ == "__main__":
    main()
