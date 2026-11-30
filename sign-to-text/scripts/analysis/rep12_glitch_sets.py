r"""Pose glitches (collapsed shoulders) in every landmark set we hold, and how the hands behave in those frames.

Evidence for decision D13 of docs/ml/HFAD_REP12_PLAN.md. Points only: no model, no score, no test label is read.

A frame is a pose glitch if its shoulder width (pose points 11 and 12, in pixels) is under half of that FILE's median
shoulder width (the same definition as scripts/analysis/rep12_raw_glitch_count.py, here on the converted npz files).

Part 1: per set, the number of files, frames, glitch frames, files with a glitch, and the longest run.
Part 2 (one replication signer, --hands <person>_<angle>): in glitch frames where a hand was found and the same hand
        was found in the nearest good frame before AND after, how far the wrist is from the straight line between
        those two good frames (in median shoulder widths), compared with the same measure on good frames
        (frame t against the line between t-1 and t+1).

Only totals per set are written (no per-clip rows), so the output can be committed for every set.

usage: .venv\Scripts\python -I scripts\analysis\rep12_glitch_sets.py [--hands person255_front]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LM = ROOT / "data" / "landmarks"
OUT = ROOT / "results" / "analysis_hfad_rep12" / "glitch_sets.json"
L_SH, R_SH = 11, 12
L_WRIST, R_WRIST = 33, 54          # first point of the left / right hand block in the 543-point layout
GLITCH_RATIO = 0.5

SETS = {                            # name -> (folder under data/landmarks, glob)
    "psl_dictionary (legacy, whole videos)": ("psl_dictionary", "**/*.npz"),
    "hfad (legacy)": ("hfad", "*.npz"),
    "hassan (legacy)": ("hassan", "**/*.npz"),
    "paksign (authors' Holistic)": ("paksign", "**/*.npz"),
    "spreadthesign (legacy)": ("spreadthesign", "**/*.npz"),
    "tasks re-extractions of our videos": ("tasks", "**/*.npz"),
    "hfad_rep person205_front (Tasks, maintainer)": ("hfad_rep/person205_front", "*.npz"),
    "hfad_rep person255_front (Tasks, maintainer)": ("hfad_rep/person255_front", "*.npz"),
}


def load(path: Path):
    with np.load(path, allow_pickle=False) as z:
        lm = z["lm"].astype(np.float64)
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return lm, meta


def glitch_mask(lm: np.ndarray, w: float, h: float) -> tuple[np.ndarray, float]:
    """-> (bool mask of glitch frames, median shoulder width in pixels). Frames with no pose are not glitches."""
    sh = lm[:, [L_SH, R_SH], :2] * np.array([w, h])
    sw = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1)
    if not np.isfinite(sw).any():
        return np.zeros(len(lm), bool), float("nan")
    med = float(np.nanmedian(sw))
    return np.isfinite(sw) & (sw < GLITCH_RATIO * med), med


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True as (first, last) frame indices."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    parts = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [(int(p[0]), int(p[-1])) for p in parts]


def count_set(folder: Path, pattern: str) -> dict:
    files = sorted(folder.glob(pattern)) if folder.is_dir() else []
    n_frames = n_bad = n_files_bad = longest = n_nopose = 0
    for p in files:
        lm, meta = load(p)
        w, h = float(meta.get("width") or 1280), float(meta.get("height") or 720)
        bad, med = glitch_mask(lm, w, h)
        n_frames += len(lm)
        if not np.isfinite(med):
            n_nopose += 1
            continue
        n_bad += int(bad.sum())
        if bad.any():
            n_files_bad += 1
            longest = max(longest, max(b - a + 1 for a, b in runs(bad)))
    return {"files": len(files), "frames": n_frames, "glitch_frames": n_bad,
            "glitch_share": round(n_bad / n_frames, 6) if n_frames else None,
            "files_with_a_glitch": n_files_bad, "longest_run": longest, "files_with_no_pose_at_all": n_nopose}


def hands_check(folder: Path) -> dict:
    """Wrist distance from the line between the two nearest good frames, glitch frames vs good frames."""
    out = {}
    dev = {"glitch": {"left": [], "right": []}, "good": {"left": [], "right": []}}
    found = {"left": [0, 0], "right": [0, 0]}          # [hand found in a glitch frame, glitch frames]
    usable = {"left": 0, "right": 0}
    for p in sorted(folder.glob("*.npz")):
        lm, meta = load(p)
        w, h = float(meta.get("width") or 1280), float(meta.get("height") or 720)
        bad, med = glitch_mask(lm, w, h)
        if not np.isfinite(med):
            continue
        px = lm[:, :, :2] * np.array([w, h])
        for name, wi in (("left", L_WRIST), ("right", R_WRIST)):
            wr = px[:, wi]
            ok = np.isfinite(wr[:, 0])
            for a, b in runs(bad):
                for t in range(a, b + 1):
                    found[name][1] += 1
                    found[name][0] += int(ok[t])
                    if a - 1 < 0 or b + 1 >= len(lm) or not (ok[t] and ok[a - 1] and ok[b + 1]):
                        continue
                    usable[name] += 1
                    f = (t - (a - 1)) / ((b + 1) - (a - 1))
                    line = wr[a - 1] * (1 - f) + wr[b + 1] * f
                    dev["glitch"][name].append(float(np.linalg.norm(wr[t] - line) / med))
            good = ~bad
            t = np.arange(1, len(lm) - 1)
            keep = good[t] & good[t - 1] & good[t + 1] & ok[t] & ok[t - 1] & ok[t + 1]
            t = t[keep]
            if len(t):
                d = np.linalg.norm(wr[t] - 0.5 * (wr[t - 1] + wr[t + 1]), axis=1) / med
                dev["good"][name].extend(d.tolist())
    for kind in ("glitch", "good"):
        for name in ("left", "right"):
            a = np.array(dev[kind][name])
            out[f"{kind}_{name}"] = {"n": int(len(a)),
                                    "median": round(float(np.median(a)), 4) if len(a) else None,
                                    "p90": round(float(np.quantile(a, 0.9)), 4) if len(a) else None,
                                    "share_over_0.25": round(float((a > 0.25).mean()), 4) if len(a) else None,
                                    "share_over_0.5": round(float((a > 0.5).mean()), 4) if len(a) else None,
                                    "share_over_1.0": round(float((a > 1.0).mean()), 4) if len(a) else None}
    out["hand_found_in_glitch_frames"] = {k: {"found": v[0], "glitch_frames": v[1]} for k, v in found.items()}
    out["glitch_frames_usable_for_the_distance"] = usable
    out["unit"] = "median shoulder widths of the file"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", default="person255_front")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    res = {"definition": f"shoulder width (pose 11, 12, pixels) under {GLITCH_RATIO} of the file's median",
           "sets": {}}
    for name, (sub, pat) in SETS.items():
        res["sets"][name] = count_set(LM / sub, pat)
        print(name, res["sets"][name], flush=True)
    res["hands_in_glitch_frames"] = {a.hands: hands_check(LM / "hfad_rep" / a.hands)}
    print(json.dumps(res["hands_in_glitch_frames"], indent=1))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
