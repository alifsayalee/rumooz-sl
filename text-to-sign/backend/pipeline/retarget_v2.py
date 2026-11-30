"""
EXPERIMENT (v2) - fixes 3, 4 and 5, applied AFTER the original retarget.py (unchanged).

The original Retargeter turns every frame into bone rotations. This file then post-processes the
whole clip in rotation space:

  fix 3  missing hand  : frames where the hand was not detected (or was rejected by clean_v2) no
                         longer snap to a flat hand / rough pose guess. Short gaps (<= 1 s) are
                         interpolated between the good frames around them; at the clip ends and in
                         long gaps the last good hand pose is held, then eased to a relaxed hand.
  fix 4  joint limits  : fingers bend only towards the palm, within human ranges (middle and end
                         joints are hinges, base knuckle may spread +-20 deg); the wrist bends
                         within +-80 deg and does not twist; forearm twist is kept continuous
                         (no half-turn jumps) and limited to a human pronation/supination range.
  fix 5  rotation filter: removes single-frame spikes (a bone jumping away and straight back) and
                         then lightly smooths every bone (gaussian, ~40 ms).

Delete this file (and clean_v2.py, tools/try_v2.py) to undo the experiment.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from retarget import (BONE_ORDER, FINGERS, Retargeter, expressions, qinv, qmul, qnorm,  # noqa: E402
                      qslerp, twist, unit)

I = np.array([0, 0, 0, 1.0])
PALM = np.array([0, -1.0, 0])          # avatar palms face down in its rest (T) pose

# ---- settings -------------------------------------------------------------------------
INTERP_GAP_S = 1.0       # fix 3: interior gaps up to this long are interpolated
HOLD_S = 0.3             # fix 3: otherwise hold the last good pose this long ...
EASE_S = 0.5             # ...then ease to a relaxed hand over this long
SPIKE_DEG = 25           # fix 5: a frame this far from both neighbours' midpoint is a spike
SMOOTH_SIGMA_FRAMES = 1.2  # fix 5: gaussian smoothing (frames at 30 fps)
TWIST_SPIKE_DEG = 35
OCCLUDE_GAP = 0.5        # v3: signer's palms closer than this (shoulder widths) = one hand may hide the other
OCCLUDE_PAD_S = 0.3      # v3: widen those stretches a little on both sides
HIDDEN_MAX_RATE = 0.5    # v3: in a close-hands stretch, the hand seen in fewer frames than this is 'hidden'
HIDDEN_MIN_LEAD = 0.3    # v3: ... and only if the other hand is seen in at least this much more of the frames
# fix 4: (flex_min, flex_max, spread_min, spread_max) in degrees; flex > 0 = towards the palm
LIMITS = {
    "Proximal": (-15, 95, -20, 20),
    "Intermediate": (-5, 110, 0, 0),
    "Distal": (-5, 85, 0, 0),
    "Hand": (-75, 80, -35, 35),
}
THUMB_MAX_DEG = 75
# forearm twist range (degrees, relative to the palm-down T-pose). Supination (palm turning up)
# is negative on the left arm and positive on the right arm.
TWIST_RANGE = {"left": (-195, 90), "right": (-90, 195)}
RELAXED_FLEX = {"Proximal": 15, "Intermediate": 17, "Distal": 11}


# --------------------------------------------------------------------------- small helpers
def rotvec(q):
    q = qnorm(q)
    s = np.linalg.norm(q[:3])
    if s < 1e-9:
        return np.zeros(3)
    return q[:3] / s * 2 * np.arctan2(s, q[3])


def from_rotvec(r):
    a = np.linalg.norm(r)
    if a < 1e-9:
        return I.copy()
    return np.append(np.sin(a / 2) * r / a, np.cos(a / 2))


def axis_angle_q(axis, ang):
    return np.append(np.sin(ang / 2) * unit(axis), np.cos(ang / 2))


def twist_angle(q, axis):
    t = twist(q, axis)
    return 2 * np.arctan2(np.dot(t[:3], axis), t[3])


def bone_axes(a):
    """bone axis a -> (flex axis, spread axis); rotating about the flex axis moves a towards the palm."""
    f = unit(np.cross(a, PALM))
    n = unit(PALM - np.dot(PALM, a) * a)
    return f, n


def limit(q, a, lim):
    """Remove twist about the bone axis and clamp flex / spread (degrees)."""
    f, n = bone_axes(a)
    t = twist(q, a)
    r = rotvec(qmul(q, qinv(t)))                      # swing only
    flex = np.clip(np.degrees(np.dot(r, f)), lim[0], lim[1])
    spread = np.clip(np.degrees(np.dot(r, n)), lim[2], lim[3])
    return from_rotvec(np.radians(flex) * f + np.radians(spread) * n)


def limit_angle(q, max_deg):
    r = rotvec(q)
    a = np.linalg.norm(r)
    m = np.radians(max_deg)
    return from_rotvec(r * (m / a)) if a > m else qnorm(q)


def align_signs(Q):
    Q = Q.copy()
    for i in range(1, len(Q)):
        if np.dot(Q[i], Q[i - 1]) < 0:
            Q[i] = -Q[i]
    return Q


def despike(Q, deg=SPIKE_DEG):
    """Replace frames that jump away from both neighbours (and the neighbours agree) by their midpoint."""
    Q = align_signs(Q)
    thr = np.radians(deg)
    for _ in range(2):
        for i in range(1, len(Q) - 1):
            mid = qnorm(qslerp(Q[i - 1], Q[i + 1], 0.5))
            d_mid = 2 * np.arccos(np.clip(abs(np.dot(Q[i], mid)), 0, 1))
            d_nb = 2 * np.arccos(np.clip(abs(np.dot(Q[i - 1], Q[i + 1])), 0, 1))
            if d_mid > thr and d_mid > 1.5 * d_nb:
                Q[i] = mid if np.dot(mid, Q[i - 1]) >= 0 else -mid
    return Q


def gauss_q(Q, sigma=SMOOTH_SIGMA_FRAMES):
    if sigma <= 0 or len(Q) < 3:
        return Q
    Q = align_signs(Q)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    pad = np.concatenate([np.repeat(Q[:1], r, 0), Q, np.repeat(Q[-1:], r, 0)])
    out = np.stack([np.convolve(pad[:, j], k / k.sum(), mode="valid") for j in range(4)], axis=1)
    return np.array([qnorm(q) for q in out])


def gauss_1d(x, sigma=SMOOTH_SIGMA_FRAMES):
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    pad = np.concatenate([np.repeat(x[:1], r), x, np.repeat(x[-1:], r)])
    return np.convolve(pad, k / k.sum(), mode="valid")


def despike_1d(x, deg=TWIST_SPIKE_DEG):
    """Median-of-5 based spike removal for an angle track (radians, already unwrapped)."""
    x = x.copy()
    thr = np.radians(deg)
    for i in range(len(x)):
        w = x[max(0, i - 2): i + 3]
        m = np.median(w)
        if abs(x[i] - m) > thr:
            x[i] = m
    return x


def to_range(a, lo, hi):
    """Angle a (radians) moved by full turns into [lo, hi]; if no turn fits, the one nearest to it."""
    best = None
    for k in (-1, 0, 1):
        v = a + 2 * np.pi * k
        d = 0.0 if lo <= v <= hi else min(abs(v - lo), abs(v - hi))
        if best is None or d < best[0]:
            best = (d, v)
    return best[1]


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# --------------------------------------------------------------------------- v3: occlusion-aware hold
def occlusion_mask(cleaned):
    """Frames where the signer's two palms are close, so a missing hand is most likely hidden by the
    other hand (not gone). Uses pose world points: palm ~ mean(wrist, pinky, index)."""
    P = cleaned["pose_world"][..., :3]
    sh = np.nanmedian(np.linalg.norm(P[:, 11] - P[:, 12], axis=1))
    pl, pr = P[:, [15, 17, 19]].mean(axis=1), P[:, [16, 18, 20]].mean(axis=1)
    gap = np.linalg.norm(pl - pr, axis=1) / sh
    m = np.nan_to_num(gap, nan=9.0) < OCCLUDE_GAP
    pad = int(round(OCCLUDE_PAD_S * cleaned["fps"]))
    out = m.copy()
    for i in np.where(m)[0]:
        out[max(0, i - pad): i + pad + 1] = True
    return out


def hold_through_occlusion(values, valid, occluded, fps, max_back_s=0.6):
    """While the hand is hidden by the other hand, keep its last good pose (instead of easing it to a
    neutral pose). Returns (values, valid) with those frames filled and marked valid."""
    values, valid = list(values), valid.copy()
    n = len(values)
    i = 0
    while i < n:
        if occluded[i] and not valid[i]:
            j = i
            while j < n and occluded[j] and not valid[j]:
                j += 1
            back = [k for k in range(i - 1, max(-1, i - 1 - int(max_back_s * fps)), -1) if valid[k]]
            fwd = [k for k in range(j, min(n, j + int(max_back_s * fps))) if valid[k]]
            src = back[0] if back else (fwd[0] if fwd else None)
            if src is not None:
                for k in range(i, j):
                    values[k] = values[src]
                    valid[k] = True
            i = j
        else:
            i += 1
    return values, valid


def distrust_hidden_hand(hand_valid, occluded):
    """In each close-hands stretch, the hand that is detected less often is (mostly) behind the other
    one: its few detections there are unreliable (flipped palm, or the other hand's landmarks), so
    all of them are dropped and the hand keeps its pose from just before the stretch."""
    hv = hand_valid.copy()
    dropped = [0, 0]
    m = np.concatenate([[False], occluded, [False]]).astype(int)
    starts, ends = np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0]
    for a, e in zip(starts, ends):
        rate = hv[a:e].mean(axis=0)
        side = int(np.argmin(rate))
        if rate[side] < HIDDEN_MAX_RATE and rate[1 - side] - rate[side] >= HIDDEN_MIN_LEAD:
            dropped[side] += int(hv[a:e, side].sum())
            hv[a:e, side] = False
    return hv, dropped


# --------------------------------------------------------------------------- fix 3: fill
def fill_track(values, valid, fps, neutral, lerp):
    """values: list per frame; valid: bool array. Fills invalid frames (see module doc)."""
    n = len(values)
    out = list(values)
    good = np.where(valid)[0]
    if len(good) == 0:
        return [neutral(i) for i in range(n)]
    max_gap = INTERP_GAP_S * fps
    for i in range(n):
        if valid[i]:
            continue
        prv = good[good < i]
        nxt = good[good > i]
        p = prv[-1] if len(prv) else None
        q = nxt[0] if len(nxt) else None
        if p is not None and q is not None and q - p <= max_gap:
            out[i] = lerp(values[p], values[q], (i - p) / (q - p))
            continue
        # hold the nearest good pose, then ease to neutral
        dist_p = i - p if p is not None else np.inf
        dist_q = q - i if q is not None else np.inf
        src, dist = (p, dist_p) if dist_p <= dist_q else (q, dist_q)
        w = smoothstep((dist / fps - HOLD_S) / EASE_S)
        out[i] = lerp(values[src], neutral(i), w)
    return out


# --------------------------------------------------------------------------- main
def build_clip(cleaned, meta, occlusion_hold=False):
    rt = Retargeter()
    n = len(cleaned["pose_world"])
    fps = cleaned["fps"]
    loc = []
    for i in range(n):
        fm = cleaned["face_matrix"][i] if len(cleaned["face_matrix"]) else None
        loc.append(rt.frame(cleaned["pose_world"][i], cleaned["hands_world"][i], fm))
    tracks = {b: np.array([qnorm(l.get(b, I)) for l in loc]) for b in BONE_ORDER}
    hand_valid = ~np.isnan(cleaned["hands_world"]).any(axis=(2, 3))     # (n, 2)
    occluded = occlusion_mask(cleaned) if occlusion_hold else np.zeros(n, bool)
    stats = {}
    if occlusion_hold:
        hand_valid, dropped = distrust_hidden_hand(hand_valid, occluded)
        stats = {"close_hands_frames": int(occluded.sum()),
                 "hidden_hand_detections_dropped": {"left": dropped[0], "right": dropped[1]}}

    for si, s in ((0, "left"), (1, "right")):
        valid = hand_valid[:, si]
        r_la = rt.rest[f"{s}LowerArm"]

        # ---- forearm: split into swing (elbow, from the pose) and twist (from the hand)
        la = tracks[f"{s}LowerArm"]
        tw = np.array([twist_angle(q, r_la) for q in la])
        swing = np.array([qmul(q, qinv(axis_angle_q(r_la, a))) for q, a in zip(la, tw)])
        # put every frame's twist on the one branch (+-360 deg) that lies in the human range,
        # so a wrap-around at +-180 deg can never become a full spin of the forearm
        lo, hi = np.radians(TWIST_RANGE[s])
        tw = np.array([to_range(a, lo, hi) for a in tw])
        # neutral twist when the hand is unknown: the original rough guess, heavily smoothed
        tw_guess = gauss_1d(tw, 6.0)
        tw_l, tw_valid = hold_through_occlusion(list(tw), valid, occluded, fps)
        tw = np.array(fill_track(tw_l, tw_valid, fps, lambda i: tw_guess[i],
                                 lambda a, b, t: a + (b - a) * t))
        jumps_before = int((np.abs(np.diff(tw)) > np.radians(45)).sum())
        tw = np.clip(gauss_1d(despike_1d(tw), SMOOTH_SIGMA_FRAMES), lo, hi)
        stats[f"{s}_twist_deg_range"] = [round(float(np.degrees(tw.min()))), round(float(np.degrees(tw.max())))]
        stats[f"{s}_twist_jumps_removed"] = jumps_before

        # ---- hand + fingers: fill gaps, then joint limits
        relaxed = {}
        for f, segs in FINGERS.items():
            for seg, _, _ in segs:
                name = f"{s}{f}{seg}"
                if f == "Thumb":
                    relaxed[name] = I
                else:
                    fa, _ = bone_axes(rt.rest[name])
                    relaxed[name] = axis_angle_q(fa, np.radians(RELAXED_FLEX[seg]))
        relaxed[f"{s}Hand"] = I
        slerp = lambda a, b, t: qnorm(qslerp(a, b if np.dot(a, b) >= 0 else -b, t))  # noqa: E731
        for name in [f"{s}Hand"] + [f"{s}{f}{seg}" for f, segs in FINGERS.items() for seg, _, _ in segs]:
            Q, q_valid = hold_through_occlusion(list(tracks[name]), valid, occluded, fps)
            Q = fill_track(Q, q_valid, fps, lambda i, nm=name: relaxed[nm], slerp)
            seg = "Hand" if name.endswith("Hand") else next(k for k in LIMITS if name.endswith(k)) \
                if "Thumb" not in name else None
            a = rt.rest[name]
            if seg is None:
                Q = [limit_angle(q, THUMB_MAX_DEG) for q in Q]
            else:
                Q = [limit(q, a, LIMITS[seg]) for q in Q]
            tracks[name] = np.array(Q)

        # recombine forearm swing + cleaned twist
        tracks[f"{s}LowerArm"] = np.array([qmul(sw, axis_angle_q(r_la, a)) for sw, a in zip(swing, tw)])
        stats[f"{s}_hand_frames_filled"] = int((~valid).sum())
        if occlusion_hold:
            stats[f"{s}_hand_frames_held_while_hidden"] = int((hold_through_occlusion(
                [0] * n, valid, occluded, fps)[1] & ~valid).sum())

    # ---- fix 5: spike removal + light smoothing on every bone, then limits again
    for b in BONE_ORDER:
        tracks[b] = gauss_q(despike(tracks[b]))
    for s in ("left", "right"):
        for f, segs in FINGERS.items():
            for seg, _, _ in segs:
                name = f"{s}{f}{seg}"
                if f == "Thumb":
                    tracks[name] = np.array([limit_angle(q, THUMB_MAX_DEG) for q in tracks[name]])
                else:
                    tracks[name] = np.array([limit(q, rt.rest[name], LIMITS[seg]) for q in tracks[name]])
        tracks[f"{s}Hand"] = np.array([limit(q, rt.rest[f"{s}Hand"], LIMITS["Hand"]) for q in tracks[f"{s}Hand"]])

    out_tracks = {}
    for b in BONE_ORDER:
        Q = align_signs(np.array([qnorm(q) for q in tracks[b]]))
        if np.abs(Q - I).max() > 1e-3:
            out_tracks[b] = [round(float(v), 4) for v in Q.reshape(-1)]
    return {
        "format": "psl-avatar-clip",
        "version": config.CLIP_FORMAT_VERSION,
        **meta,
        "fps": fps,
        "frames": n,
        "active": cleaned["active"],
        "source_range_s": cleaned.get("source_range_s"),
        "tracks": out_tracks,
        "expressions": expressions(cleaned["face_blend"], cleaned["blend_names"]),
        "quality": {"reps_found": cleaned["reps_found"], "hand_coverage": round(cleaned["hand_coverage"], 3)},
        "experiment": {"name": "v2", "rejected": cleaned.get("rejected"), **stats},
    }
