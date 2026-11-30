"""
EXPERIMENT (v2) - fix 1: throw away impossible hand detections before cleaning.

Wraps the original clean.py (unchanged). Before cleaning, every detected hand frame is checked;
a frame is marked "missing" (NaN) when MediaPipe's answer is physically impossible:

  a. palm flip     : the palm faces >70 deg away from where it faces in the surrounding frames
                     (MediaPipe swaps index <-> pinky on side-on / blurred hands for 1-3 frames)
  b. bone lengths  : the hand's finger bones are >25% longer/shorter than usual for this video
  c. far from arm  : the hand is far from the pose wrist it was assigned to
  d. merged hands  : both slots hold (almost) the same hand -> keep the one nearer its own wrist
  e. tiny islands  : a valid stretch of <= 2 frames between missing frames (usually a glitch)

The existing gap filling in clean.py then bridges those frames. Longer gaps are filled later in
rotation space by retarget_v2.py, so the gap limit here is raised a little (0.4 s -> 0.6 s).

Delete this file (and retarget_v2.py, tools/try_v2.py) to undo the experiment.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import clean as clean_v1  # noqa: E402

LEFT, RIGHT = 0, 1
POSE_WRIST = {LEFT: 15, RIGHT: 16}
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

PALM_MAX_DEG = 70        # a. max angle between this frame's palm and the local consensus
PALM_WINDOW = 4          # a. frames each side used for the consensus
BONE_MAX_ERR = 0.25      # b. mean relative bone-length error
FAR_FROM_WRIST = 0.35    # c. in shoulder widths
MERGED_DIST = 0.12       # d. in shoulder widths
MIN_ISLAND = 3           # e. valid stretches shorter than this are dropped
GAP_FILL_S = 0.6


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _palm_normal(hw):
    return _unit(np.cross(hw[:, 5] - hw[:, 0], hw[:, 17] - hw[:, 0]))


def _palm_outliers(hw, valid):
    """Frames whose palm direction disagrees with the frames around them (majority vote)."""
    n = _palm_normal(hw)
    bad = np.zeros(len(hw), bool)
    for _ in range(2):                                    # second pass ignores first-pass outliers
        ok = valid & ~bad
        for t in np.where(valid)[0]:
            lo, hi = max(0, t - PALM_WINDOW), min(len(hw), t + PALM_WINDOW + 1)
            nb = [k for k in range(lo, hi) if k != t and ok[k]]
            if len(nb) < 2:
                continue
            ref = _unit(n[nb].sum(axis=0))
            bad[t] = np.degrees(np.arccos(np.clip(np.dot(n[t], ref), -1, 1))) > PALM_MAX_DEG
    return bad


def _bone_outliers(hw, valid):
    L = np.stack([np.linalg.norm(hw[:, b] - hw[:, a], axis=1) for a, b in BONES], axis=1)
    if valid.sum() < 5:
        return np.zeros(len(hw), bool)
    med = np.median(L[valid], axis=0)
    err = np.mean(np.abs(L - med) / np.maximum(med, 1e-6), axis=1)
    return valid & (err > BONE_MAX_ERR)


def _drop_islands(valid):
    v = valid.copy()
    for a, e in clean_v1.segments(valid):
        if e - a < MIN_ISLAND:
            v[a:e] = False
    return v


def reject_bad_hands(raw, log=print):
    """Returns a copy of raw with impossible hand frames set to NaN, plus a per-side report."""
    raw = dict(raw)
    hi = raw["hands_img"].astype(np.float32).copy()
    hw = raw["hands_world"].astype(np.float32).copy()
    W, H = (int(v) for v in raw["size"])
    px = raw["pose_img"][..., :2] * (W, H)
    shoulder = np.nanmedian(np.linalg.norm(px[:, 11] - px[:, 12], axis=1))
    hpx = hi[..., :2] * (W, H)
    valid = ~np.isnan(hi[:, :, 0, 0])
    report = {}

    # d. merged: both slots on the same hand -> keep the slot whose own pose wrist is nearer
    both = valid.all(axis=1)
    same = both & (np.linalg.norm(hpx[:, 0, 0] - hpx[:, 1, 0], axis=1) / shoulder < MERGED_DIST)
    for t in np.where(same)[0]:
        d = [np.linalg.norm(hpx[t, s, 0] - px[t, POSE_WRIST[s]]) for s in (LEFT, RIGHT)]
        valid[t, int(np.argmax(d))] = False

    for s, name in ((LEFT, "L"), (RIGHT, "R")):
        v0 = valid[:, s].copy()
        far = v0 & (np.linalg.norm(hpx[:, s, 0] - px[:, POSE_WRIST[s]], axis=1) / shoulder > FAR_FROM_WRIST)
        bone = _bone_outliers(hw[:, s], v0 & ~far)
        palm = _palm_outliers(hw[:, s], v0 & ~far & ~bone)
        v = _drop_islands(v0 & ~far & ~bone & ~palm)
        report[name] = dict(detected=int(v0.sum()), merged=int((same & ~valid[:, s]).sum()),
                            far=int(far.sum()), bone=int(bone.sum()), palm=int(palm.sum()),
                            island=int((v0 & ~far & ~bone & ~palm & ~v).sum()), kept=int(v.sum()))
        hi[~v, s] = np.nan
        hw[~v, s] = np.nan
    raw["hands_img"], raw["hands_world"] = hi, hw
    log("    hand frames rejected: " + "  ".join(
        f"{k}: {r['detected'] - r['kept']}/{r['detected']} (palm {r['palm']}, bone {r['bone']}, "
        f"far {r['far']}, merged {r['merged']}, island {r['island']})" for k, r in report.items()))
    return raw, report


def clean(raw, log=print):
    """Same output as clean.clean(), after rejecting impossible hand frames."""
    raw, report = reject_bad_hands(raw, log)
    old = config.MAX_GAP_FILL_S
    config.MAX_GAP_FILL_S = GAP_FILL_S
    try:
        out = clean_v1.clean(raw, log)
    finally:
        config.MAX_GAP_FILL_S = old
    out["rejected"] = report
    return out
