r"""Frames in which the two pose shoulders have swapped sides, in every landmark set we hold. Points only.

Follow-up evidence for decision D13 (docs/ml/HFAD_REP12_PLAN.md section 9a): the helper who built the repair found
that in many of person255's glitch runs the good frame before and the good frame after face opposite ways.
No model, no score, no label is read. Only totals per set are written.

Definitions (per file):
  side(t)  = sign of (x of pose 11, the left shoulder) - (x of pose 12, the right shoulder), in pixels;
  usual    = the side most frames of the file have;
  swapped  = a frame with a pose whose side is not the usual one;
  glitch   = shoulder width under half the file's median (section 9a);
  bad      = glitch or swapped. Runs of bad frames are counted, and how many are longer than 15 frames.
For one signer (--detail), in swapped frames that are not glitch frames:
  - does the FACE keep its usual side order (face points 234 and 454)? If yes, the head did not turn.
  - is the left-hand wrist nearer to where the RIGHT-hand wrist was in the last good frame than to where the left one
    was (and the same for the right hand)? If yes, the hands are swapped too.

usage: .venv\Scripts\python -I scripts\analysis\rep12_swap_check.py [--detail person255_front]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import rep12_glitch_sets as gs  # noqa: E402

OUT = ROOT / "results" / "analysis_hfad_rep12" / "swap_check.json"
FACE_A, FACE_B = 75 + 234, 75 + 454
MAX_RUN = 15


def masks(lm: np.ndarray, w: float, h: float):
    """-> (has pose, glitch, swapped) boolean masks, and the usual side (+1 / -1)."""
    x11, x12 = lm[:, gs.L_SH, 0] * w, lm[:, gs.R_SH, 0] * w
    has = np.isfinite(x11) & np.isfinite(x12)
    glitch, _ = gs.glitch_mask(lm, w, h)
    side = np.sign(x11 - x12)
    usual = 1.0 if (side[has] > 0).sum() >= (side[has] < 0).sum() else -1.0
    swapped = has & (side == -usual)
    return has, glitch, swapped, usual


def count_set(folder: Path, pattern: str) -> dict:
    files = sorted(folder.glob(pattern)) if folder.is_dir() else []
    tot = Counter()
    runlen = Counter()
    usual_sides = Counter()
    for p in files:
        lm, meta = gs.load(p)
        w, h = float(meta.get("width") or 1280), float(meta.get("height") or 720)
        has, glitch, swapped, usual = masks(lm, w, h)
        usual_sides[int(usual)] += 1
        bad = glitch | swapped
        tot["frames"] += len(lm)
        tot["glitch_frames"] += int(glitch.sum())
        tot["swapped_frames"] += int(swapped.sum())
        tot["swapped_not_glitch_frames"] += int((swapped & ~glitch).sum())
        tot["bad_frames"] += int(bad.sum())
        tot["files_with_a_swapped_frame"] += int(swapped.any())
        tot["files_with_a_bad_frame"] += int(bad.any())
        for a, b in gs.runs(bad):
            n = b - a + 1
            runlen["1"] += n == 1
            runlen["2-5"] += 2 <= n <= 5
            runlen["6-15"] += 6 <= n <= MAX_RUN
            runlen["16+"] += n > MAX_RUN
            tot["bad_runs"] += 1
            tot["longest_bad_run"] = max(tot["longest_bad_run"], n)
            if n > MAX_RUN:
                tot["frames_in_runs_over_15"] += n
            tot["bad_runs_touching_file_start_or_end"] += int(a == 0 or b == len(lm) - 1)
    out = {"files": len(files), **{k: int(v) for k, v in tot.items()},
           "bad_run_lengths": {k: int(v) for k, v in runlen.items()},
           "files_by_usual_side(+1 = left shoulder on the picture's right)": dict(usual_sides)}
    return out


def detail(folder: Path) -> dict:
    """Face order and hand swap in swapped frames that are not glitch frames."""
    face = Counter()
    hands = {"left": Counter(), "right": Counter()}
    for p in sorted(folder.glob("*.npz")):
        lm, meta = gs.load(p)
        w, h = float(meta.get("width") or 1280), float(meta.get("height") or 720)
        has, glitch, swapped, usual = masks(lm, w, h)
        px = lm[:, :, :2] * np.array([w, h])
        fside = np.sign(px[:, FACE_B, 0] - px[:, FACE_A, 0])
        fok = np.isfinite(fside)
        good = has & ~glitch & ~swapped
        if not (fok & good).any():
            continue
        fusual = 1.0 if (fside[fok & good] > 0).sum() >= (fside[fok & good] < 0).sum() else -1.0
        target = swapped & ~glitch
        for t in np.flatnonzero(target):
            if fok[t]:
                face["face_found"] += 1
                face["face_keeps_its_usual_order"] += int(fside[t] == fusual)
            else:
                face["face_not_found"] += 1
            prev = np.flatnonzero(good[:t])
            if len(prev) == 0:
                continue
            g = prev[-1]
            lw_g, rw_g = px[g, gs.L_WRIST], px[g, gs.R_WRIST]
            if not (np.isfinite(lw_g[0]) and np.isfinite(rw_g[0])):
                continue
            if np.linalg.norm(lw_g - rw_g) < 0.5 * np.nanmedian(np.linalg.norm(px[:, 11] - px[:, 12], axis=1)):
                continue                                   # hands too close together to tell
            for name, wi in (("left", gs.L_WRIST), ("right", gs.R_WRIST)):
                cur = px[t, wi]
                if not np.isfinite(cur[0]):
                    hands[name]["hand_not_found"] += 1
                    continue
                own = np.linalg.norm(cur - (lw_g if name == "left" else rw_g))
                other = np.linalg.norm(cur - (rw_g if name == "left" else lw_g))
                hands[name]["compared"] += 1
                hands[name]["nearer_to_the_OTHER_hand's_last_good_place"] += int(other < own)
    return {"swapped_not_glitch_frames": {k: int(v) for k, v in face.items()},
            "hands_in_those_frames": {k: {a: int(b) for a, b in v.items()} for k, v in hands.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", default="person255_front")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    res = {"sets": {}}
    for name, (sub, pat) in gs.SETS.items():
        res["sets"][name] = count_set(gs.LM / sub, pat)
        print(name, json.dumps(res["sets"][name]), flush=True)
    res["detail"] = {a.detail: detail(gs.LM / "hfad_rep" / a.detail)}
    print(json.dumps(res["detail"], indent=1))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
