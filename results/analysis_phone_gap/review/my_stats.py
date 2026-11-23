"""Reviewer's own implementation of PHONE_GAP_PLAN.md §3/§7 quantities, written from the plan text only.
Does NOT import gap_stats.py. Numpy only.

Data in: per set, per seed, per variant, a (draws, clips, classes) logit array plus clip words (and people for PakSign).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def pak_words() -> list[str]:
    with open(ROOT / "configs" / "paksign_words.csv", newline="", encoding="utf-8") as f:
        return [r["our_word_id"] for r in csv.DictReader(f) if r["decision"] == "use"]


def rr_per_clip(logits: np.ndarray, words, classes) -> np.ndarray:
    """(K, N, C) -> (N,) reciprocal rank, ties count for the model, mean over the K draws."""
    classes = list(classes)
    out = np.empty(logits.shape[1])
    for i, w in enumerate(words):
        y = classes.index(w)
        vals = []
        for k in range(logits.shape[0]):
            z = logits[k, i]
            rank = 1 + sum(1 for j in range(len(z)) if z[j] > z[y])
            vals.append(1.0 / rank)
        out[i] = sum(vals) / len(vals)
    return out


class Draws:
    """Replicate index lists: for each replicate, words drawn with replacement, then people with replacement."""

    def __init__(self, n_words: int, n_people: int, n_boot: int = 10000, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w, self.p = [], []
        for _ in range(n_boot):
            self.w.append(rng.integers(0, n_words, n_words))
            self.p.append(rng.integers(0, n_people, n_people))


def clean_cells(rr: np.ndarray, words, W) -> np.ndarray:
    """mean RR per word over the pooled clean clips; NaN for a word with no clip."""
    out = np.full(len(W), np.nan)
    for j, w in enumerate(W):
        v = [rr[i] for i in range(len(words)) if words[i] == w]
        if v:
            out[j] = float(np.mean(v))
    return out


def clean_lvl(cells: np.ndarray, widx) -> float:
    v = [cells[j] for j in widx if not np.isnan(cells[j])]
    return float(np.mean(v)) if v else float("nan")


def pak_cells(rr: np.ndarray, words, people, W, Pp) -> np.ndarray:
    out = np.full((len(Pp), len(W)), np.nan)
    for a, p in enumerate(Pp):
        for j, w in enumerate(W):
            v = [rr[i] for i in range(len(words)) if words[i] == w and people[i] == p]
            if v:
                out[a, j] = float(np.mean(v))
    return out


def pak_lvl(cells: np.ndarray, widx, pidx) -> float:
    per = []
    for a in pidx:
        v = [cells[a, j] for j in widx if not np.isnan(cells[a, j])]
        if v:
            per.append(float(np.mean(v)))
    return float(np.mean(per)) if per else float("nan")


def quantity(terms, clean_rr: dict, pak_rr: dict, meta: dict, dr: Draws, W, Pp) -> dict:
    """terms: list of (coef, 'clean'|'pak', variant). clean_rr[variant] = (S, N_clean) RR; pak_rr[variant] = (S, N_pak).
    Point value on the seed mean; bootstrap on the seed mean; seed term var(per-seed values, ddof 1) / S."""
    S = next(iter(pak_rr.values())).shape[0] if pak_rr else next(iter(clean_rr.values())).shape[0]
    allw, allp = list(range(len(W))), list(range(len(Pp)))
    cache = {}

    def cells(kind, var, s):
        key = (kind, var, s)
        if key not in cache:
            if kind == "clean":
                x = clean_rr[var].mean(0) if s is None else clean_rr[var][s]
                cache[key] = clean_cells(x, meta["clean_words"], W)
            else:
                x = pak_rr[var].mean(0) if s is None else pak_rr[var][s]
                cache[key] = pak_cells(x, meta["pak_words"], meta["pak_people"], W, Pp)
        return cache[key]

    def value(s, widx, pidx):
        tot = 0.0
        for coef, kind, var in terms:
            c = cells(kind, var, s)
            tot += coef * (clean_lvl(c, widx) if kind == "clean" else pak_lvl(c, widx, pidx))
        return tot

    point = value(None, allw, allp)
    per_seed = np.array([value(s, allw, allp) for s in range(S)])
    boots = np.array([value(None, dr.w[b], dr.p[b]) for b in range(len(dr.w))])
    sd_b = float(np.std(boots[np.isfinite(boots)]))
    sv = float(np.var(per_seed, ddof=1))
    return {"d": point, "se": float(np.sqrt(sd_b ** 2 + sv / S)), "se_boot": sd_b, "seed_var": sv,
            "per_seed_mean": float(per_seed.mean())}


def verdict(G, Df, Dr):
    if G["d"] <= 1.645 * G["se"]:
        return "CANNOT TELL"
    if Df["d"] > 1.96 * Df["se"] or Dr["d"] > 1.96 * Dr["se"]:
        return "MOSTLY SET-UP"
    if Df["d"] < -1.645 * Df["se"] and Dr["d"] < -1.645 * Dr["se"]:
        return "MOSTLY PEOPLE / SIGN FORM"
    return "CANNOT TELL"


def analyse(clean_rr, pak_rr, meta, n_boot=10000) -> dict:
    W = [w for w in pak_words() if w in set(meta["pak_words"])]
    Pp = sorted(set(meta["pak_people"]))
    dr = Draws(len(W), len(Pp), n_boot, 0)
    q = lambda t: quantity(t, clean_rr, pak_rr, meta, dr, W, Pp)  # noqa: E731
    out = {"G": q([(1, "clean", "base"), (-1, "pak", "raw")]),
           "F_all": q([(1, "clean", "base"), (-1, "clean", "all")]),
           "R_all": q([(1, "pak", "all"), (-1, "pak", "raw")]),
           "Df": q([(0.5, "clean", "base"), (-1, "clean", "all"), (0.5, "pak", "raw")]),
           "Dr": q([(1, "pak", "all"), (-0.5, "pak", "raw"), (-0.5, "clean", "base")])}
    if "all_f" in clean_rr:
        out["Df_f"] = q([(0.5, "clean", "base"), (-1, "clean", "all_f"), (0.5, "pak", "raw")])
        out["verdict_with_elbows"] = verdict(out["G"], out["Df_f"], out["Dr"])
    out["verdict"] = verdict(out["G"], out["Df"], out["Dr"])
    return out
