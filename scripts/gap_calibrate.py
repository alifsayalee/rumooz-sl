r"""Phone-gap diagnostic (docs/ml/PHONE_GAP_PLAN.md §4): point statistics of PakSign and the clean test sets, and the
transform strengths that follow from them. NO model is run: only the landmark files and the unchanged loader.

    .venv\Scripts\python -I scripts\gap_calibrate.py [--out results\analysis_phone_gap\calibration]

Writes to --out:
  params.json      the forward and reverse parameters (aggregate numbers only; frozen in the plan's Addendum 1)
  CALIBRATION.md   per-set statistics (median [quartiles]) and, per clean set, each statistic before / after its
                   forward step (one draw), so it can be seen that each step moves the set toward PakSign
  per_clip.csv     one row per clip (holds per-clip PakSign numbers: LOCAL ONLY, never committed; a .gitignore is
                   written next to it)

Sets: paksign (273 test clips), hfad (100), hassan (41, cut to the sign), p205 (100), and the dictionary training
takes (take 1 of each word, configs/st_dup_takes.csv), which serve as the "training look" for the reverse arm.
"""
from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gap_common as gc  # noqa: E402
import gap_transforms as gt  # noqa: E402
import rep_common as rc  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

DICT = "dictionary"
SETS_ORDER = ("paksign", "hfad", "hassan", "p205", DICT)
CAL_SEED = 7                          # the noise draws used while calibrating jitter (not the scoring draws)
FILL_MAX_GAP_S = 0.3                  # rumooz_ml.dataset docstring: the loader's existing gap-fill ablation value
MIN_KEEP = rc.MIN_KEEP                # 0.4, the Spreadthesign / person205 trim fallback
REST_TRANS_S = 0.4                    # rest -> sign blend in add_rest (fixed, not calibrated)

# 27-point indices (rumooz_ml.openhands_compat.OPENHANDS_27): elbows 5 / 6, left hand 7-16, right hand 17-26;
# inside a hand block: 0 wrist, 1 thumb tip, 2 index mcp, 3 index tip, 4 middle mcp, ...
EL = {"left": 5, "right": 6}
HB = {"left": 7, "right": 17}


def grid_loader():
    import yaml

    from rumooz_ml import dataset as ds

    g = yaml.safe_load(rc.GRID_YAML.read_text(encoding="utf-8"))
    return ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in (g.get("loader") or {}).items()})


def rows_of(name: str) -> list[dict]:
    if name == DICT:
        return [{"word_id": r["word_id"], "english_label": r.get("english_label", ""), "npz_path": rc.rel_npz(r["npz_path"]),
                 "start_frame": r["start_frame"], "end_frame": r["end_frame"], "signer": "dictionary"}
                for r in rc.read_rows("configs/st_dup_takes.csv")]
    return gc.set_rows(name)


def src_name(name: str) -> str:
    return gc.PLUMB if name == DICT else name      # PLUMB maps to source psl_dictionary


def load(name: str, whole: bool = False) -> list[tuple[dict, dict]]:
    return [(r, gc.load_raw(r, src_name(name), whole=whole)) for r in rows_of(name)]


# ----------------------------------------------------------------------------------------------- statistics

def track_jitter(p: np.ndarray) -> float:
    """Median |p(t+1) - 2 p(t) + p(t-1)| over frames where all three are found; p (T, 2)."""
    if len(p) < 3:
        return float("nan")
    a = p[2:] - 2 * p[1:-1] + p[:-2]
    n = np.linalg.norm(a, axis=-1)
    n = n[np.isfinite(n)]
    return float(np.median(n)) if len(n) else float("nan")


def model_stats(c: dict, cfg) -> dict:
    """Jitter on the model's own input (27 points after the loader, 25 fps, shoulder units), dominant side."""
    a = gc.model_frame(gc.prepare(c, cfg))
    dom = gt.dominant(c)
    h = a[:, HB[dom]:HB[dom] + 10]
    return {"T_model": len(a),
            "jit_wrist": track_jitter(h[:, 0]),
            "jit_shape": track_jitter(h[:, 3] - h[:, 0]),          # index tip relative to the wrist
            "jit_tip": track_jitter(h[:, 3]),                     # index tip
            "jit_mcp": track_jitter(h[:, 4]),                     # middle knuckle (the 31 Oct "tip_jitter" point)
            "jit_elbow": track_jitter(a[:, EL[dom]])}


def raw_stats(c: dict) -> dict:
    out = {"frames": len(c["xy"]), "fps": c["fps"], "dur_s": float(c["t"][-1] - c["t"][0]) if len(c["t"]) > 1 else 0.0,
           "width": c["width"], "height": c["height"], "dominant": gt.dominant(c)}
    for role in ("dom", "non"):
        for state in ("active", "rest"):
            out[f"miss_{role}_{state}"] = gt.missing_share(c, role, state)
        hand = gt.role_hand(c, role)
        out[f"miss_{role}_all"] = float((~gt.hand_present(c, hand)).mean())
        up = gt.raised(c, hand)
        out[f"n_{role}_active"], out[f"n_{role}_rest"] = int(up.sum()), int((~up).sum())
    out["lead_in_s"], out["lead_out_s"] = gt.lead_in_out_s(c)
    out["rest_share"] = float((~gt.any_raised(c)).mean())
    p = gt.to_px(c)
    out["sw_frac"] = gt.shoulder_width_px(c) / c["height"]
    cx, cy = gt.shoulder_centre_px(c)
    out["centre_x"], out["centre_y"] = cx / c["width"], cy / c["height"]
    with np.errstate(invalid="ignore"):
        wr = c["xy"][:, [gt.L_WR, gt.R_WR]]
        out["wrist_outside"] = float(((wr[..., 0] < 0) | (wr[..., 0] > 1) | (wr[..., 1] < 0) | (wr[..., 1] > 1))
                                     .any(1).mean())
    rest = ~gt.any_raised(c)
    for role in ("dom", "non"):
        side = gt.role_hand(c, role)
        for k, fr in (("all", None), ("rest", rest)):
            o = gt.elbow_offset(c, side, fr)
            out[f"elbow_{role}_{k}_out"], out[f"elbow_{role}_{k}_down"] = float(o[0]), float(o[1])
    del p
    return out


def missing_runs_s(c: dict, role: str) -> list[float]:
    """Lengths (seconds) of the role hand's missing runs; a run covering the whole clip is left out."""
    hand = gt.role_hand(c, role)
    miss = ~gt.hand_present(c, hand)
    T = len(miss)
    return [(b - a) / c["fps"] for a, b in gt.runs(miss) if not (a == 0 and b == T)]


def pooled_missing(clips: list[dict], role: str, state: str) -> float:
    n = m = 0
    for c in clips:
        hand = gt.role_hand(c, role)
        up = gt.raised(c, hand)
        sel = up if state == "active" else ~up
        n += int(sel.sum())
        m += int((~gt.hand_present(c, hand))[sel].sum())
    return m / n if n else float("nan")


def med(v) -> float:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return float(np.median(v)) if len(v) else float("nan")


def q(v) -> str:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return "-"
    return f"{np.median(v):.3g} [{np.percentile(v, 25):.3g}, {np.percentile(v, 75):.3g}]"


# ----------------------------------------------------------------------------------------------- calibration

def set_jitter(clips: list[dict], cfg, sig: tuple[float, float, float], noises: list[dict]) -> dict:
    vals = [model_stats(gt.jitter(c, *sig, noise=z), cfg) for c, z in zip(clips, noises)]
    return {k: med([v[k] for v in vals]) for k in ("jit_wrist", "jit_shape", "jit_elbow", "jit_tip")}


def bisect(f, target: float, lo: float = 0.0, hi: float = 0.5, it: int = 16) -> float:
    """Smallest sigma in [lo, hi] with f(sigma) >= target (0 if f(0) already reaches it; hi if never)."""
    if f(lo) >= target:
        return 0.0
    if f(hi) < target:
        return hi
    for _ in range(it):
        mid = (lo + hi) / 2
        if f(mid) >= target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def calibrate_jitter(clips: list[dict], cfg, target: dict) -> dict:
    """sig_point from the shape jitter (the shared hand offset cancels in tip - wrist), then sig_common from the wrist
    jitter given sig_point, then sig_pose from the elbow jitter. Each matches the clean set's median to PakSign's."""
    rng = np.random.default_rng(CAL_SEED)
    noises = [gt.jitter_noise(c, rng) for c in clips]
    sp = bisect(lambda s: set_jitter(clips, cfg, (0.0, s, 0.0), noises)["jit_shape"], target["jit_shape"])
    sc = bisect(lambda s: set_jitter(clips, cfg, (s, sp, 0.0), noises)["jit_wrist"], target["jit_wrist"])
    so = bisect(lambda s: set_jitter(clips, cfg, (0.0, 0.0, s), noises)["jit_elbow"], target["jit_elbow"])
    return {"sig_common": round(sc, 5), "sig_point": round(sp, 5), "sig_pose": round(so, 5)}


def calibrate_smoothing(clips: list[dict], cfg, target_wrist: float) -> float:
    """R3: the Gaussian sigma (seconds) that brings PakSign's median dominant-wrist jitter down to the dictionary's.
    0 if PakSign is already at or below it."""
    def f(s):
        return -med([model_stats(gt.smooth(c, s), cfg)["jit_wrist"] for c in clips])
    if -f(0.0) <= target_wrist:
        return 0.0
    return round(bisect(f, -target_wrist, 0.0, 0.2, 14), 4)


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(gc.CALIB))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("# per-clip PakSign numbers: local only (PakSign plan: academic use, never public)\n"
                                    "per_clip.csv\n", encoding="utf-8")
    cfg = grid_loader()
    if tuple(cfg.missing_xy or ()) != gc.MISS_XY:
        raise SystemExit(f"loader missing_xy {cfg.missing_xy} is not {gc.MISS_XY}")

    data = {s: load(s) for s in SETS_ORDER}
    for s, v in data.items():
        if s in gc.EXPECTED_N and len(v) != gc.EXPECTED_N[s]:
            raise SystemExit(f"{s}: {len(v)} clips, expected {gc.EXPECTED_N[s]}")
    per, stats = [], {}
    for s, items in data.items():
        rows = []
        for r, c in items:
            st = {"set": s, "npz": r["npz_path"], "word_id": r["word_id"], "signer": r.get("signer", ""),
                  **raw_stats(c), **model_stats(c, cfg)}
            rows.append(st)
        per += rows
        stats[s] = rows
        print(f"[stats] {s}: {len(rows)} clips", flush=True)

    pak = [c for _, c in data["paksign"]]
    P = {s: {k: med([r[k] for r in stats[s]]) for k in stats[s][0] if isinstance(stats[s][0][k], (int, float))}
         for s in stats}
    for s in stats:
        for role in ("dom", "non"):
            for state in ("active", "rest"):
                P[s][f"pooled_miss_{role}_{state}"] = pooled_missing([c for _, c in data[s]], role, state)

    # ---- forward parameters (PakSign points only; the clean sets' own points for their own baselines)
    run_s = {role: [round(x, 4) for c in pak for x in missing_runs_s(c, role)] for role in ("dom", "non")}
    fwd = {
        "hands": {"targets": {role: {st: round(P["paksign"][f"pooled_miss_{role}_{st}"], 4) for st in ("active", "rest")}
                              for role in ("dom", "non")}, "run_s": run_s},
        "capture_fps": P["paksign"]["fps"],
        "rest": {"lead_in_s": round(P["paksign"]["lead_in_s"], 4), "lead_out_s": round(P["paksign"]["lead_out_s"], 4),
                 "trans_s": REST_TRANS_S},
        "frame": {"sw_frac": round(P["paksign"]["sw_frac"], 4),
                  "centre": [round(P["paksign"]["centre_x"], 4), round(P["paksign"]["centre_y"], 4)],
                  "size": [int(P["paksign"]["width"]), int(P["paksign"]["height"])]},
        "jitter": {}, "elbow": {}, "rest_template": {},
    }
    target = {k: P["paksign"][k] for k in ("jit_wrist", "jit_shape", "jit_elbow")}
    for s in gc.CLEAN:
        clips = [c for _, c in data[s]]
        fwd["jitter"][s] = calibrate_jitter(clips, cfg, target)
        fwd["elbow"][s] = {role: [round(P["paksign"][f"elbow_{role}_rest_out"] - P[s][f"elbow_{role}_rest_out"], 4),
                                  round(P["paksign"][f"elbow_{role}_rest_down"] - P[s][f"elbow_{role}_rest_down"], 4)]
                           for role in ("dom", "non")}
        whole = [c for _, c in load(s, whole=True)]           # hassan: the whole files around the cut hold its rest
        fwd["rest_template"][s] = np.round(gt.rest_template(whole), 5).tolist()
        # jitter inside "all" / "all_f": matched on the clip the earlier steps make (the capture-rate step smooths)
        fp = gc.forward_params({"forward": {**fwd, "jitter_all": {s: fwd["jitter"][s]}}}, s)
        pre = [gc.apply_forward(c, ("d", "e", "c", "a"), fp, gc.clip_rng(s, "all", 0, i)) for i, c in enumerate(clips)]
        fwd.setdefault("jitter_all", {})[s] = calibrate_jitter(pre, cfg, target)
        print(f"[calibrate] {s}: jitter {fwd['jitter'][s]}, in all {fwd['jitter_all'][s]}, elbow {fwd['elbow'][s]}", flush=True)
    rev = {"fill_max_gap_s": FILL_MAX_GAP_S, "min_keep": MIN_KEEP,
           "smooth_sigma_s": calibrate_smoothing(pak, cfg, P[DICT]["jit_wrist"])}
    print(f"[calibrate] reverse: {rev}", flush=True)
    params = {"note": "phone-gap diagnostic calibration (docs/ml/PHONE_GAP_PLAN.md §4); PakSign points only, no model",
              "loader": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
              "forward": fwd, "reverse": rev,
              "set_medians": {s: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in P[s].items()} for s in P}}
    (out / "params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")

    # ---- after-transform check (one draw per clip, points only)
    check = {}
    for s in gc.CLEAN:
        fp = gc.forward_params(params, s)
        clips = [c for _, c in data[s]]
        res = {}
        for v in ("hands", "jitter", "fps", "rest", "frame", "elbow", "all", "all_f"):
            tc = [gc.apply_forward(c, gc.FORWARD[v], fp, gc.clip_rng(s, v, 0, i)) for i, c in enumerate(clips)]
            rs = [raw_stats(c) for c in tc]
            ms = [model_stats(c, cfg) for c in tc]
            res[v] = {**{k: med([r[k] for r in rs]) for k in ("lead_in_s", "lead_out_s", "rest_share", "fps",
                                                                "elbow_dom_rest_down", "elbow_dom_rest_out")},
                      **{f"pooled_miss_{ro}_{st}": pooled_missing(tc, ro, st) for ro in ("dom", "non")
                         for st in ("active", "rest")},
                      **{k: med([m[k] for m in ms]) for k in ("jit_wrist", "jit_shape", "jit_elbow", "jit_tip",
                                                              "T_model")}}
        check[s] = res
    smoothed = [gt.smooth(c, rev["smooth_sigma_s"]) for c in pak]
    pak_smooth_wrist = med([model_stats(c, cfg)["jit_wrist"] for c in smoothed])
    (out / "after_transform.json").write_text(json.dumps(check, indent=1), encoding="utf-8")

    # ---- per-clip CSV (local only) and the summary
    keys = list(per[0])
    with open(out / "per_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(per)
    L = ["# Phone-gap calibration: point statistics (no model)", "",
         "Medians over clips [quartiles]. Shares are per clip; \"pooled\" rows pool frames over the set. Raw-level "
         "statistics are on the pixel grid in shoulder widths (sw); jitter is on the model's input (27 points, "
         "25 fps, the loader's shoulder units), dominant side. 'active' = that side's wrist above its elbow.", "",
         "| statistic | " + " | ".join(f"{s} (n={len(stats[s])})" for s in SETS_ORDER) + " |",
         "|---|" + "---|" * len(SETS_ORDER)]
    for k in keys[4:]:
        if not isinstance(per[0][k], (int, float)) or isinstance(per[0][k], bool):
            continue
        L.append(f"| {k} | " + " | ".join(q([r[k] for r in stats[s]]) for s in SETS_ORDER) + " |")
    for role in ("dom", "non"):
        for st in ("active", "rest"):
            k = f"pooled_miss_{role}_{st}"
            L.append(f"| {k} (pooled) | " + " | ".join(f"{P[s][k]:.3f}" for s in SETS_ORDER) + " |")
    L += ["", "## Parameters (params.json)", "", "```json",
          json.dumps({"forward": {k: v for k, v in fwd.items() if k not in ("rest_template",)} | {
              "hands": {"targets": fwd["hands"]["targets"],
                        "run_s": {r: f"{len(v)} runs, median {med(v):.3f} s" for r, v in run_s.items()}}},
                      "reverse": rev}, indent=1), "```", "",
          f"R3 check: PakSign median dominant-wrist jitter {P['paksign']['jit_wrist']:.4f} -> {pak_smooth_wrist:.4f} after "
          f"smoothing (target: dictionary {P[DICT]['jit_wrist']:.4f}).", "",
          "## Each forward step moves the clean set toward PakSign (one draw per clip)", ""]
    cols = ["pooled_miss_dom_active", "pooled_miss_dom_rest", "jit_wrist", "jit_shape", "jit_elbow", "lead_in_s",
            "lead_out_s", "rest_share", "elbow_dom_rest_down", "T_model"]
    for s in gc.CLEAN:
        L += [f"### {s}", "", "| variant | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        base = {**{c: P[s].get(c, float("nan")) for c in cols}}
        L.append("| base | " + " | ".join(f"{base[c]:.3f}" for c in cols) + " |")
        for v, r in check[s].items():
            L.append(f"| {v} | " + " | ".join(f"{r.get(c, float('nan')):.3f}" for c in cols) + " |")
        L.append("| **PakSign** | " + " | ".join(f"{P['paksign'].get(c, float('nan')):.3f}" for c in cols) + " |")
        L.append("")
    (out / "CALIBRATION.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
