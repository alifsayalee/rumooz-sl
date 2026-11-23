r"""Phone-gap diagnostic (docs/ml/PHONE_GAP_PLAN.md §7): the scorer. Reads gap_score.py's outputs for the four sets,
applies the plan's frozen rules and writes results/analysis_phone_gap/GAP.md and gap_results.json.

    .venv\Scripts\python -I scripts\gap_stats.py [--scores results\analysis_phone_gap\scores]

Refuses to run unless gap_common.check_frozen passes, every score file is present, and every score file was made by
the frozen model file and the frozen params.json at a clean code commit (not plumbing).

Metric: reciprocal rank (RR) of the true word among all 100, per clip; a variant with random steps is the mean over
its draws; then per seed (= saved model). Levels:
  clean(v)  mean over words of the word cell (mean over the clean clips of that word, HFAD + Hassan + person205 pooled)
  pak(v)    mean over PakSign's 5 people of their mean over words of the cell means (the PakSign convention)
Matched words = PakSign's 11. Uncertainty: crossed bootstrap (10,000 replicates, seed 0; the words with replacement,
then PakSign's 5 people) on seed-averaged values, plus seed noise var(per-seed values) / 6. SE = sqrt(boot^2 + seed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gap_common as gc  # noqa: E402

METRICS = ("rr", "top1", "t11")


# ----------------------------------------------------------------------------------------------- per clip

def clip_metrics(logits: np.ndarray, words: list[str], classes: list[str], pak_words=gc.PAK_WORDS) -> dict:
    """logits (draws, clips, classes) -> {metric: (clips,)} averaged over draws. Ties count for the model (as
    rep_stats). t11 = top-1 among the 11 PakSign words, logits restricted to them (NaN for other words)."""
    cid = {c: i for i, c in enumerate(classes)}
    y = np.array([cid[w] for w in words])
    w11 = np.array([cid[w] for w in pak_words if w in cid])
    zy = np.take_along_axis(logits, y[None, :, None], axis=2)              # (K, N, 1)
    rank = (logits > zy).sum(-1) + 1
    in11 = np.array([w in set(pak_words) for w in words])
    t11 = ((logits[..., w11] > zy).sum(-1) == 0).astype(float)
    t11[:, ~in11] = np.nan
    return {"rr": (1.0 / rank).mean(0), "top1": (rank == 1).astype(float).mean(0), "t11": t11.mean(0)}


# ----------------------------------------------------------------------------------------------- levels

class Boot:
    """Crossed bootstrap draws over a word universe and PakSign's people (shared by every quantity: paired)."""

    def __init__(self, words: list[str], people: list[str], n_boot: int = gc.N_BOOT, seed: int = gc.BOOT_SEED):
        self.words, self.people = list(words), list(people)
        rng = np.random.default_rng(seed)
        nw, npp = len(self.words), len(self.people)
        self.cw, self.cp = np.empty((n_boot, nw)), np.empty((n_boot, npp))
        for b in range(n_boot):
            self.cw[b] = np.bincount(rng.integers(0, nw, nw), minlength=nw)
            self.cp[b] = np.bincount(rng.integers(0, npp, npp), minlength=npp)


def clean_level(v: np.ndarray, clip_words: list[str], B: Boot, boot: bool) -> np.ndarray:
    """v (clips,) -> word cells pooled over the clean clips -> mean over words (bootstrap weights if boot)."""
    wi = {w: i for i, w in enumerate(B.words)}
    keep = np.array([w in wi for w in clip_words])
    idx = np.array([wi[w] for w in np.asarray(clip_words)[keep]], int)
    s = np.bincount(idx, weights=v[keep], minlength=len(B.words))
    n = np.bincount(idx, minlength=len(B.words)).astype(float)
    cell = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    has = (n > 0).astype(float)
    cw = B.cw if boot else np.ones((1, len(B.words)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cw @ cell) / (cw @ has)


def pak_level(v: np.ndarray, clip_words: list[str], clip_people: list[str], B: Boot, boot: bool) -> np.ndarray:
    """v (clips,) -> per person the mean over words of the (person, word) cell means -> mean over people."""
    wi = {w: i for i, w in enumerate(B.words)}
    pi = {p: i for i, p in enumerate(B.people)}
    keep = np.array([w in wi for w in clip_words])
    w = np.array([wi[x] for x in np.asarray(clip_words)[keep]], int)
    p = np.array([pi[x] for x in np.asarray(clip_people)[keep]], int)
    s, n = np.zeros((len(B.people), len(B.words))), np.zeros((len(B.people), len(B.words)))
    np.add.at(s, (p, w), v[keep])
    np.add.at(n, (p, w), 1)
    cw = B.cw if boot else np.ones((1, len(B.words)))
    cp = B.cp if boot else np.ones((1, len(B.people)))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = ((s / np.maximum(n, 1)) @ cw.T) / ((n > 0).astype(float) @ cw.T)       # (people, B)
        ok = np.isfinite(m)
        return (cp.T * np.where(ok, m, 0)).sum(0) / (cp.T * ok).sum(0)


def combo(terms: list[tuple], D: dict, B: Boot, metric: str = "rr") -> dict:
    """Linear combination of levels. terms: (coef, "clean" | "pak", variant[, clean sets]). D: the data
    ({"clean": {set: {"words", variant: {metric: (S, N)}}}, "pak": {"words", "people", variant: {...}}}).
    -> {"d", "se", "se_boot", "seed_var", "d_s", "boot"}."""
    S = None
    point, boots, seeds = 0.0, 0.0, None
    for t in terms:
        coef, kind, var = t[0], t[1], t[2]
        if kind == "clean":
            sets = t[3] if len(t) > 3 else tuple(D["clean"])
            words = sum((list(D["clean"][s]["words"]) for s in sets), [])
            A = np.concatenate([D["clean"][s][var][metric] for s in sets], axis=1)
            lv = lambda v, b: clean_level(v, words, B, b)  # noqa: E731
        else:
            A = D["pak"][var][metric]
            lv = lambda v, b: pak_level(v, D["pak"]["words"], D["pak"]["people"], B, b)  # noqa: E731
        S = A.shape[0]
        point += coef * float(lv(np.nanmean(A, 0), False)[0])
        boots = boots + coef * lv(np.nanmean(A, 0), True)
        ps = np.array([float(lv(A[s], False)[0]) for s in range(S)])
        seeds = coef * ps if seeds is None else seeds + coef * ps
    sv = float(np.var(seeds, ddof=1)) if S and S > 1 else 0.0
    se_b = float(np.nanstd(boots))
    return {"d": point, "se": float(np.sqrt(se_b ** 2 + sv / S)), "se_boot": se_b, "seed_var": sv,
            "d_s": seeds.tolist(), "boot": boots, "n_undefined": int(np.isnan(boots).sum())}


# ----------------------------------------------------------------------------------------------- rules (plan §7)

def verdict(G: dict, Df: dict, Dr: dict) -> tuple[str, str]:
    """-> (verdict, reason). G = the matched-word gap clean(base) - pak(raw); Df = F_all - 0.5 G; Dr = R_all - 0.5 G.
    1. G <= 1.645 SE(G): CANNOT TELL (no clear gap on the matched words).
    2. Df > 1.96 SE(Df) or Dr > 1.96 SE(Dr): MODELLED SET-UP EXPLAINS MOST OF THE GAP.
    3. Df < -1.645 SE(Df) and Dr < -1.645 SE(Dr): MODELLED SET-UP DOES NOT EXPLAIN THE GAP.
    4. otherwise CANNOT TELL. (Thresholds and logic as plan v1 §7; only the names changed, review H1.)"""
    if not G["d"] > gc.Z * G["se"]:
        return gc.V_CANNOT, "no clear gap between the clean sets and PakSign on the matched words"
    f_up, r_up = Df["d"] > gc.Z_SETUP * Df["se"], Dr["d"] > gc.Z_SETUP * Dr["se"]
    if f_up or r_up:
        arm = " and ".join(x for x, y in (("forward", f_up), ("reverse", r_up)) if y)
        return gc.V_SETUP, f"the {arm} arm explains clearly more than half of the gap"
    if Df["d"] < -gc.Z * Df["se"] and Dr["d"] < -gc.Z * Dr["se"]:
        return gc.V_NOT, "both arms explain clearly less than half of the gap"
    return gc.V_CANNOT, "neither arm is clearly above or clearly below half of the gap"


def share(num: dict, den: dict) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num["boot"] / den["boot"]
    r = r[np.isfinite(r)]
    return {"share": num["d"] / den["d"] if den["d"] else float("nan"),
            "p05": float(np.percentile(r, 5)) if len(r) else float("nan"),
            "p95": float(np.percentile(r, 95)) if len(r) else float("nan")}


def analyse(D: dict, n_boot: int = gc.N_BOOT) -> dict:
    """All numbers of the report from the data D (see combo). Matched words = the PakSign words present."""
    pw = [w for w in gc.PAK_WORDS if w in set(D["pak"]["words"])]
    people = sorted(set(D["pak"]["people"]))
    BM = Boot(pw, people, n_boot)
    all_words = sorted(set(sum((list(D["clean"][s]["words"]) for s in D["clean"]), [])))
    BA = Boot(all_words, people, n_boot)
    fwd = [v for v in gc.FORWARD if v != "base"]
    rev = [v for v in gc.REVERSE if v != "raw"]
    res = {"matched_words": pw, "people": people, "n_boot": n_boot}
    G = combo([(1, "clean", "base"), (-1, "pak", "raw")], D, BM)
    F = {v: combo([(1, "clean", "base"), (-1, "clean", v)], D, BM) for v in fwd}
    R = {v: combo([(1, "pak", v), (-1, "pak", "raw")], D, BM) for v in rev}
    Df = combo([(0.5, "clean", "base"), (-1, "clean", "all"), (0.5, "pak", "raw")], D, BM)
    Dr = combo([(1, "pak", "all"), (-0.5, "pak", "raw"), (-0.5, "clean", "base")], D, BM)
    Df_f = combo([(0.5, "clean", "base"), (-1, "clean", "all_f"), (0.5, "pak", "raw")], D, BM)
    # review M5: does the simulation cost clearly more than the whole gap? (F_all - G = pak(raw) - clean(all))
    O = combo([(-1, "clean", "all"), (1, "pak", "raw")], D, BM)
    O_f = combo([(-1, "clean", "all_f"), (1, "pak", "raw")], D, BM)
    # review L: count NaN replicates; refuse if a rule quantity has more than 5%
    res["nan_replicates"] = {k: c["n_undefined"] for k, c in (("G", G), ("D_f", Df), ("D_r", Dr), ("D_f elbows", Df_f),
                                                               ("F_all - G", O))}
    worst = max(res["nan_replicates"].values()) / n_boot
    if worst > gc.MAX_NAN_SHARE:
        raise SystemExit(f"refusing: {worst:.1%} of the bootstrap replicates of a rule quantity are NaN "
                         f"({res['nan_replicates']}); more than {gc.MAX_NAN_SHARE:.0%}")
    res["verdict"], res["reason"] = verdict(G, Df, Dr)
    res["verdict_with_elbows"], res["reason_with_elbows"] = verdict(G, Df_f, Dr)
    res["overshoot"] = O["d"] > gc.Z_SETUP * O["se"]
    res["overshoot_with_elbows"] = O_f["d"] > gc.Z_SETUP * O_f["se"]
    res.update(G=G, F=F, R=R, Df=Df, Dr=Dr, Df_f=Df_f, O=O, O_f=O_f,
               share_f=share(F["all"], G), share_f_elbows=share(F["all_f"], G), share_r=share(R["all"], G))
    # descriptive
    res["levels"] = {m: {**{f"clean:{v}": combo([(1, "clean", v)], D, BM, m) for v in gc.FORWARD},
                         **{f"pak:{v}": combo([(1, "pak", v)], D, BM, m) for v in gc.REVERSE}} for m in METRICS}
    res["G_metric"] = {m: combo([(1, "clean", "base"), (-1, "pak", "raw")], D, BM, m) for m in ("top1", "t11")}
    # per clean set, on the PakSign words THAT set has, on both sides (Hassan: its 4 shared words; review L)
    res["G_by_set"] = {}
    for s in D["clean"]:
        sw = [w for w in pw if w in set(D["clean"][s]["words"])]
        if sw:
            res["G_by_set"][s] = {"words": sw, **combo([(1, "clean", "base", (s,)), (-1, "pak", "raw")], D,
                                                       Boot(sw, people, n_boot))}
    res["F_by_set"] = {s: {v: combo([(1, "clean", "base", (s,)), (-1, "clean", v, (s,))], D, BM) for v in fwd}
                       for s in D["clean"]}
    res["F_all_words"] = {v: combo([(1, "clean", "base"), (-1, "clean", v)], D, BA) for v in fwd}
    res["level_all_words"] = combo([(1, "clean", "base")], D, BA)
    res["R_by_person"] = {}
    for p in people:
        k = np.array([x == p for x in D["pak"]["people"]])
        sub = {"words": list(np.asarray(D["pak"]["words"])[k]), "people": [p] * int(k.sum()),
               **{v: {m: D["pak"][v][m][:, k] for m in METRICS} for v in gc.REVERSE}}
        Bp = Boot(pw, [p], n_boot)
        res["R_by_person"][p] = {v: combo([(1, "pak", v), (-1, "pak", "raw")], {"clean": {}, "pak": sub}, Bp)
                                 for v in rev}
    return res


# ----------------------------------------------------------------------------------------------- loading

def load_scores(scores: Path, frozen: dict | None, plumbing_ok: bool = False) -> dict:
    """-> D for analyse(). Refuses on a missing file, another model or params file, a dirty commit, plumbing output,
    clips that are not the frozen set's, or seeds that scored different clips."""
    import hashlib

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    params_sha = sha(gc.PARAMS)
    D = {"clean": {}, "pak": None}
    for name in gc.SETS:
        rows = gc.set_rows(name)
        exp_names = [r["npz_path"] for r in rows]
        per_var: dict = {}
        for s in gc.SEEDS:
            stem = Path(scores) / f"{name}__seed-{s}"
            if not (stem.with_suffix(".npz").is_file() and stem.with_suffix(".json").is_file()):
                raise SystemExit(f"refusing: missing score files {stem}.npz / .json")
            meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
            mp = gc.model_path(s)
            problems = []
            if meta.get("model_sha256") != sha(mp):
                problems.append("model file differs")
            if frozen is not None and mp.relative_to(gc.ROOT).as_posix() not in frozen["files"]:
                problems.append("model file not frozen")
            if meta.get("params_sha256") != params_sha:
                problems.append("params.json differs")
            if meta.get("plumbing") and not plumbing_ok:
                problems.append("plumbing output")
            if not plumbing_ok and (str(meta.get("code_commit", "")).endswith("-dirty") or
                                    meta.get("code_commit") in (None, "unknown")):
                problems.append(f"code commit {meta.get('code_commit')!r} is not clean")
            if frozen is not None and not problems:
                problems += gc.commit_problems(meta["code_commit"], frozen["files"])
            if problems:
                raise SystemExit(f"refusing: {stem.name}: {problems}")
            z = np.load(stem.with_suffix(".npz"), allow_pickle=False)
            names, words, classes = list(z["names"]), list(z["words"]), list(z["class_order"])
            if names != exp_names:
                raise SystemExit(f"refusing: {stem.name} scored other clips than the frozen {name} list")
            for v in gc.variants(name):
                lg = z[f"logits__{v}"]
                if lg.shape != (gc.n_draws(gc.variants(name)[v]), len(names), len(classes)) or not np.isfinite(lg).all():
                    raise SystemExit(f"refusing: {stem.name} logits__{v} has shape {lg.shape} or non-finite values")
                m = clip_metrics(lg, words, classes)
                for k in METRICS:
                    per_var.setdefault(v, {}).setdefault(k, []).append(m[k])
        entry = {"words": [r["word_id"] for r in rows],
                 **{v: {k: np.array(x) for k, x in mm.items()} for v, mm in per_var.items()}}
        if name == gc.PAKSIGN:
            entry["people"] = [r["signer"] for r in rows]
            D["pak"] = entry
        else:
            D["clean"][name] = entry
    return D


# ----------------------------------------------------------------------------------------------- report

def f4(x: float) -> str:
    return "-" if x is None or x != x else f"{x:+.4f}"


def row(label: str, c: dict) -> str:
    return (f"| {label} | {f4(c['d'])} | {c['se']:.4f} | {c['se_boot']:.4f} | {c['seed_var']:.6f} | "
            + ", ".join(f"{v:+.3f}" for v in c["d_s"]) + " |")


def render(res: dict, header: list[str]) -> str:
    H = "| quantity | value | SE | SE_boot | seed var | per seed |\n|---|---|---|---|---|---|"
    L = ["# Phone-gap diagnostic: result", "", *header, "",
         f"**VERDICT: {gc.label(res['verdict'])}** ({res['reason']}).", "",
         f"With elbow placement counted as set-up (secondary, `all_f`): {gc.label(res['verdict_with_elbows'])} "
         f"({res['reason_with_elbows']}).", "",
         *([f"**Overshoot flag:** F_all - G = {res['O']['d']:+.4f} > 1.96 SE ({gc.Z_SETUP * res['O']['se']:.4f}): "
            "the simulation costs clearly more than the whole gap: it is harsher than the phone; read the first "
            "verdict with that in mind.", ""] if res["overshoot"] else
           [f"Overshoot flag: not raised (F_all - G = {res['O']['d']:+.4f}, 1.96 SE = "
            f"{gc.Z_SETUP * res['O']['se']:.4f}).", ""]),
         *([f"Overshoot flag with elbows (`all_f`): raised (F_all_f - G = {res['O_f']['d']:+.4f}).", ""]
           if res["overshoot_with_elbows"] else []),
         "NaN bootstrap replicates (left out of the SE; the scorer refuses above 5%): "
         + ", ".join(f"{k} {v}" for k, v in res["nan_replicates"].items()) + f" of {res['n_boot']}.", "",
         f"Matched words ({len(res['matched_words'])}): {', '.join(res['matched_words'])}. PakSign people: "
         f"{', '.join(res['people'])}.", "", "## The rule's three numbers (RR, matched words)", "", H,
         row("G = clean(base) - pak(raw)", res["G"]),
         row("D_f = F_all - 0.5 G", res["Df"]), row("D_r = R_all - 0.5 G", res["Dr"]),
         row("D_f with elbows = F_all_f - 0.5 G", res["Df_f"]), row("F_all - G (overshoot)", res["O"]), "",
         f"Thresholds: G > 1.645 SE = {gc.Z * res['G']['se']:.4f}; set-up if D_f > {gc.Z_SETUP * res['Df']['se']:.4f} "
         f"or D_r > {gc.Z_SETUP * res['Dr']['se']:.4f}; people if D_f < {-gc.Z * res['Df']['se']:.4f} and "
         f"D_r < {-gc.Z * res['Dr']['se']:.4f}.", "",
         "Shares of the gap (descriptive; 5-95% bootstrap percentiles): "
         + "; ".join(f"{k} {res[k]['share']:.2f} [{res[k]['p05']:.2f}, {res[k]['p95']:.2f}]"
                     for k in ("share_f", "share_f_elbows", "share_r")), "",
         "## Forward arm: drop per factor (clean(base) - clean(v)), matched words", "", H]
    L += [row(v, c) for v, c in res["F"].items()]
    L += ["", "## Forward arm on all words the clean sets have (descriptive)", "",
          f"clean(base) on all words: {res['level_all_words']['d']:.4f}", "", H]
    L += [row(v, c) for v, c in res["F_all_words"].items()]
    L += ["", "## Reverse arm: gain per step (pak(v) - pak(raw))", "", H]
    L += [row(v, c) for v, c in res["R"].items()]
    L += ["", "## Levels (matched words)", "", "| level | RR | top-1 | 11-way top-1 |", "|---|---|---|---|"]
    for k in res["levels"]["rr"]:
        L.append(f"| {k} | {res['levels']['rr'][k]['d']:.4f} | {res['levels']['top1'][k]['d']:.4f} | "
                 f"{res['levels']['t11'][k]['d']:.4f} |")
    L += ["", "Gap in other metrics: " + "; ".join(f"{m} {c['d']:+.4f} (SE {c['se']:.4f})"
                                                  for m, c in res["G_metric"].items()), "",
          "## Per clean set (descriptive)", "", H]
    L += [row(f"G, {s} only, on its {len(c['words'])} shared words (both sides)", c) for s, c in res["G_by_set"].items()]
    for s, d in res["F_by_set"].items():
        L += [row(f"F {v}, {s}", c) for v, c in d.items()]
    L += ["", "## Reverse gain per PakSign person (descriptive)", "", H]
    for p, d in res["R_by_person"].items():
        L += [row(f"{p}: {v}", c) for v, c in d.items()]
    return "\n".join(L) + "\n"


def strip_boot(x):
    if isinstance(x, dict):
        return {k: strip_boot(v) for k, v in x.items() if k != "boot"}
    return x


def run(scores: Path, out: Path) -> dict:
    frozen = gc.check_frozen()
    D = load_scores(scores, frozen)
    res = analyse(D)
    header = [f"Freeze check passed: {len(frozen['files'])} files, plan commit {frozen['commit']}.",
              "All scores are LOCAL (the six saved half-precision `ctrl` models, CPU); every comparison is local "
              "against local. Not comparable with the Kaggle runs' levels."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "GAP.md").write_text(render(res, header), encoding="utf-8")
    (out / "gap_results.json").write_text(json.dumps(strip_boot(res), indent=1, default=float), encoding="utf-8")
    print(f"VERDICT: {gc.label(res['verdict'])} ({res['reason']})")
    return res


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=str(gc.SCORES))
    ap.add_argument("--out", default=str(gc.OUT))
    a = ap.parse_args(argv)
    run(Path(a.scores), Path(a.out))


if __name__ == "__main__":
    main()
