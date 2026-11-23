"""COPY of review/crosscheck.py adapted to the v2 verdict names (original untouched).
Reviewer: cross-check gap_stats.analyse against my_stats (own implementation from the plan text) on synthetic
logits in gap_score.py's format ((draws, clips, 100) per variant per seed). Synthetic data only; no model, no clip.
gap_stats is used only as the thing under test (its freeze / file checks are bypassed the way tests/test_gap.py does:
build D with gs.clip_metrics and call gs.analyse)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent / "review"     # v2 copy: the reviewer's my_stats.py, unchanged
sys.path.insert(0, str(HERE))
import my_stats as ms  # noqa: E402

sys.path.insert(0, str(ms.ROOT / "scripts"))
import gap_stats as gs  # noqa: E402  (the thing under test)

PW = ms.pak_words()
CLASSES = PW + [f"w{i}" for i in range(100 - len(PW))]
HASSAN_W = ["1289", "1608", "4909", "8037"]
FWD = ["base", "hands", "jitter", "fps", "rest", "frame", "elbow", "all", "all_f"]
REV = ["raw", "trim", "fill", "smooth", "all"]
STOCH = {"hands", "jitter", "all", "all_f"}
S = 6
# v2 copy (builder, 23 Nov): only change besides the import path: the v2 verdict names map onto the reviewer's v1 names
NAMES = {"MODELLED SET-UP EXPLAINS MOST OF THE GAP": "MOSTLY SET-UP",
         "MODELLED SET-UP DOES NOT EXPLAIN THE GAP": "MOSTLY PEOPLE / SIGN FORM", "CANNOT TELL": "CANNOT TELL"}


def clean_words(name, rng):
    if name == "hassan":
        ws = HASSAN_W + list(rng.choice(CLASSES[11:], 37))
    else:
        ws = PW + list(rng.choice(CLASSES[11:], 89))
    return [str(w) for w in ws]


def make_logits(abil, word_idx, rng, tie_mask=None):
    """abil (N,) latent; -> (N, 100) logits whose true-class rank follows abil."""
    N = len(abil)
    out = rng.normal(0, 1, (N, 100)).astype(np.float32)
    p = 1 / (1 + np.exp(-abil))
    r = np.minimum(rng.geometric(np.clip(p, 1e-3, 1)), 100)
    for i in range(N):
        y = word_idx[i]
        others = np.sort(np.delete(out[i], y))[::-1]
        if r[i] == 1:
            out[i, y] = others[0] + 1
        elif r[i] == 100:
            out[i, y] = others[-1] - 1
        else:
            out[i, y] = (others[r[i] - 2] + others[r[i] - 1]) / 2
        if tie_mask is not None and tie_mask[i] == 1:
            out[i] = 0.0                                  # all tied: rank 1 for the model
        elif tie_mask is not None and tie_mask[i] == 2:
            j = (y + 1) % 100
            out[i, j] = out[i, y]                         # true tied with one other class
    return out


def scenario(cfg: dict, seed: int):
    rng = np.random.default_rng(seed)
    sets = {}
    wfx = {w: rng.normal(0, cfg.get("word_sd", 0.6)) for w in CLASSES}
    for name in ("hfad", "hassan", "p205"):
        words = clean_words(name, rng)
        lat = np.array([wfx[w] for w in words]) + rng.normal(0, 0.5, len(words))
        wi = [CLASSES.index(w) for w in words]
        ties = rng.choice([0, 1, 2], len(words), p=[0.9, 0.05, 0.05]) if cfg.get("ties") else None
        V = {}
        for v in FWD:
            K = 5 if v in STOCH else 1
            shift = cfg["clean"].get(v, cfg["clean"].get("other", 0.0))
            V[v] = np.stack([np.stack([make_logits(lat + cfg["clean"]["base"] + shift + rng.normal(0, 0.15, len(lat))
                                                   + rng.normal(0, 0.05), wi, rng, ties) for _ in range(K)])
                             for _ in range(S)])
        sets[name] = {"words": words, "V": V}
    people = ["P1", "P2", "P3", "P4", "P5"]
    pw, pp = [], []
    for a, p in enumerate(people):
        for j, w in enumerate(PW):
            n = 0 if (a == 3 and j == 2) else int(rng.integers(3, 8))      # one empty (person, word) cell
            pw += [w] * n
            pp += [p] * n
    pfx = {p: rng.normal(0, cfg.get("person_sd", 0.4)) for p in people}
    lat = np.array([wfx[w] for w in pw]) + np.array([pfx[p] for p in pp]) + rng.normal(0, 0.5, len(pw))
    wi = [CLASSES.index(w) for w in pw]
    ties = rng.choice([0, 1, 2], len(pw), p=[0.9, 0.05, 0.05]) if cfg.get("ties") else None
    V = {}
    for v in REV:
        shift = cfg["pak"].get(v, cfg["pak"].get("other", 0.0))
        V[v] = np.stack([make_logits(lat + cfg["pak"]["raw"] + shift + rng.normal(0, 0.15, len(lat)) + rng.normal(0, 0.05),
                                     wi, rng, ties)[None] for _ in range(S)])
    sets["paksign"] = {"words": pw, "people": pp, "V": V}
    return sets


def to_gs(sets):
    D = {"clean": {}, "pak": None}
    for name, e in sets.items():
        per = {}
        for v, arr in e["V"].items():
            ms_ = [gs.clip_metrics(arr[s], e["words"], CLASSES) for s in range(S)]
            per[v] = {k: np.array([m[k] for m in ms_]) for k in gs.METRICS}
        ent = {"words": e["words"], **per}
        if name == "paksign":
            ent["people"] = e["people"]
            D["pak"] = ent
        else:
            D["clean"][name] = ent
    return D


def to_mine(sets):
    cw = sum((sets[n]["words"] for n in ("hfad", "hassan", "p205")), [])
    clean = {v: np.stack([np.concatenate([ms.rr_per_clip(sets[n]["V"][v][s], sets[n]["words"], CLASSES)
                                          for n in ("hfad", "hassan", "p205")]) for s in range(S)]) for v in FWD}
    p = sets["paksign"]
    pak = {v: np.stack([ms.rr_per_clip(p["V"][v][s], p["words"], CLASSES) for s in range(S)]) for v in REV}
    return clean, pak, {"clean_words": cw, "pak_words": p["words"], "pak_people": p["people"]}


SCEN = {
    "1_forward_setup": {"clean": {"base": 1.5, "all": -2.3, "all_f": -2.5, "other": -0.2}, "pak": {"raw": -1.0, "other": 0.0},
                        "word_sd": 0.3, "person_sd": 0.15},
    "2_reverse_setup": {"clean": {"base": 1.5, "all": 1.4, "all_f": 1.3, "other": -0.1},
                        "pak": {"raw": -1.0, "all": 2.3, "other": 0.1}, "word_sd": 0.3, "person_sd": 0.15},
    "3_people": {"clean": {"base": 1.5, "all": 1.45, "all_f": -1.5, "other": -0.05}, "pak": {"raw": -1.0, "other": 0.0},
                 "word_sd": 0.3, "person_sd": 0.15},
    "4_cannot_tell_mid": {"clean": {"base": 1.5, "all": -0.6, "all_f": -0.6, "other": -0.1}, "pak": {"raw": -1.0, "all": 0.6},
                          "word_sd": 0.6, "person_sd": 0.4},
    "5_G_near_zero_ties": {"clean": {"base": -0.6, "all": -0.9, "other": 0.0}, "pak": {"raw": -0.0, "all": 0.1},
                           "ties": True},
    "6_G_negative": {"clean": {"base": -1.5, "all": -1.6, "other": 0.0}, "pak": {"raw": 1.0, "other": 0.0}},
    "7_G_near_zero_ties": {"clean": {"base": -0.25, "all": -0.5, "other": 0.0}, "pak": {"raw": 0.0, "all": 0.1},
                           "ties": True},
    "8_G_near_zero_b": {"clean": {"base": -0.15, "all": -0.5, "other": 0.0}, "pak": {"raw": 0.0, "all": 0.1},
                        "ties": True},
}


def main():
    worst = 0.0
    only = sys.argv[1:]
    for name, cfg in SCEN.items():
        if only and name not in only:
            continue
        sets = scenario(cfg, seed=abs(hash(name)) % 1000 if False else len(name) * 7 + 1)
        res = gs.analyse(to_gs(sets), n_boot=10000)
        clean, pak, meta = to_mine(sets)
        mine = ms.analyse(clean, pak, meta, n_boot=10000)
        theirs = {"G": res["G"], "F_all": res["F"]["all"], "R_all": res["R"]["all"], "Df": res["Df"], "Dr": res["Dr"],
                  "Df_f": res["Df_f"]}
        print(f"\n== {name}: gap_stats {res['verdict']!r} / elbows {res['verdict_with_elbows']!r};  "
              f"mine {mine['verdict']!r} / elbows {mine['verdict_with_elbows']!r}")
        for k in theirs:
            for f in ("d", "se", "se_boot", "seed_var"):
                a, b = theirs[k][f], mine[k][f]
                diff = abs(a - b)
                worst = max(worst, diff)
                flag = "  <-- DIFF" if diff > 1e-9 else ""
                print(f"  {k:5s} {f:8s} gap_stats {a:+.10f}  mine {b:+.10f}{flag}")
            print(f"  {k:5s} z = {theirs[k]['d'] / theirs[k]['se']:+.3f}")
        if (NAMES[res["verdict"]] != mine["verdict"]
                or NAMES[res["verdict_with_elbows"]] != mine["verdict_with_elbows"]):
            print("  VERDICT MISMATCH")
        print(f"  n_undefined G {res['G']['n_undefined']}")
    print(f"\nlargest absolute difference: {worst:.3e}")


if __name__ == "__main__":
    main()
