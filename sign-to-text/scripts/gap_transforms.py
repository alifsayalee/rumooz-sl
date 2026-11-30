r"""Phone-gap diagnostic (docs/ml/PHONE_GAP_PLAN.md): the point transforms. numpy only (no torch, no model).

A clip here is a dict on the RAW level, before the loader (rumooz_ml.dataset.prepare_clip):

    {"xy": (T, 75, 2) float64, image-normalised x / y (pose 33 | left hand 21 | right hand 21), NaN = missing,
     "t": (T,) float64 seconds, "width": int, "height": int, "fps": float}

Every transform returns a NEW clip and never changes its input. Randomness comes only from the `rng` argument
(numpy Generator), so a fixed seed gives the same clip. Distances that must not depend on the camera are measured on
the PIXEL grid (x * width, y * height) in shoulder widths (median distance of pose points 11 / 12 over the clip).

FORWARD arm (clean clips made to look like PakSign; plan §5):
  drop_hands     (a) remove hand detections until each hand's missing share, in "active" and "rest" frames
                     separately, reaches the target; missing runs drawn from PakSign's run lengths
  jitter         (b) add frame-by-frame noise: one shared offset per hand + per point, and per pose point
  capture_rate   (c) re-sample the clip to PakSign's capture rate (linear in time, nearest next to a gap)
  add_rest       (d) add rest frames before / after the sign (the clean signer's own rest pose, hands not found)
  reframe        (e) put the body into PakSign's square frame at PakSign's size and position; hands that leave the
                     frame are lost. Without cropping this is invisible to the model (shoulder normalisation)
  shift_elbows   (f) move the pose elbows by PakSign's median elbow offset (shoulder widths)
REVERSE arm (PakSign clips cleaned; plan §6):
  trim_to_sign   R1 cut to the signing part (rumooz_ml.hassan.active_range, the Spreadthesign / person205 rule)
  fill_gaps      R2 fill short internal hand gaps by linear interpolation
  smooth         R3 NaN-aware Gaussian smoothing in time
"""
from __future__ import annotations

import numpy as np

POSE = slice(0, 33)
LH = slice(33, 54)
RH = slice(54, 75)
HANDS = {"left": LH, "right": RH}
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
SIDE = {"left": (L_SH, L_EL, L_WR), "right": (R_SH, R_EL, R_WR)}


# ----------------------------------------------------------------------------------------------- helpers

def copy_clip(c: dict, **kw) -> dict:
    out = {"xy": np.array(c["xy"], dtype=np.float64, copy=True), "t": np.array(c["t"], dtype=np.float64, copy=True),
           "width": int(c["width"]), "height": int(c["height"]), "fps": float(c["fps"])}
    out.update(kw)
    return out


def to_px(c: dict) -> np.ndarray:
    p = np.array(c["xy"], dtype=np.float64, copy=True)
    p[..., 0] *= c["width"]
    p[..., 1] *= c["height"]
    return p


def from_px(p: np.ndarray, width: int, height: int) -> np.ndarray:
    xy = np.array(p, dtype=np.float64, copy=True)
    xy[..., 0] /= width
    xy[..., 1] /= height
    return xy


def shoulder_width_px(c: dict) -> float:
    p = to_px(c)
    sw = np.linalg.norm(p[:, L_SH] - p[:, R_SH], axis=-1)
    sw = sw[np.isfinite(sw)]
    if not len(sw):
        raise ValueError("clip has no frame with both shoulders")
    return float(np.median(sw))


def shoulder_centre_px(c: dict) -> np.ndarray:
    p = to_px(c)
    m = (p[:, L_SH] + p[:, R_SH]) / 2
    m = m[np.isfinite(m).all(-1)]
    return np.median(m, axis=0)


def hand_present(c: dict, hand: str) -> np.ndarray:
    """(T,) bool: the hand block has at least one finite point."""
    return ~np.isnan(c["xy"][:, HANDS[hand], 0]).all(axis=1)


def raised(c: dict, side: str) -> np.ndarray:
    """(T,) bool: that side's pose wrist is above its pose elbow (image y points down). No pose -> False (rest)."""
    _, el, wr = SIDE[side]
    with np.errstate(invalid="ignore"):
        up = c["xy"][:, wr, 1] < c["xy"][:, el, 1]
    return np.nan_to_num(up.astype(float)) > 0


def any_raised(c: dict) -> np.ndarray:
    """(T,) bool: either wrist above its elbow (the complement of st_trim.rest_share's rest frames)."""
    return raised(c, "left") | raised(c, "right")


def dominant(c: dict) -> str:
    """'left' / 'right': the side whose pose wrist travels further on the pixel grid (ties -> right)."""
    p = to_px(c)
    tr = {}
    for side, (_, _, wr) in SIDE.items():
        step = np.linalg.norm(np.diff(p[:, wr], axis=0), axis=-1)
        tr[side] = float(np.nansum(step))
    return "left" if tr["left"] > tr["right"] else "right"


def role_hand(c: dict, role: str) -> str:
    d = dominant(c)
    return d if role == "dom" else ("left" if d == "right" else "right")


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(start, end_exclusive)] of the True runs of a 1-D bool array."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def lead_in_out_s(c: dict) -> tuple[float, float]:
    """Seconds from the clip start to the first raised frame and from the last raised frame to the end
    (whole clip each, if no frame is raised)."""
    up = any_raised(c)
    t = c["t"]
    if not up.any():
        dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        return dur, dur
    i, j = int(np.argmax(up)), int(len(up) - 1 - np.argmax(up[::-1]))
    return float(t[i] - t[0]), float(t[-1] - t[j])


# ----------------------------------------------------------------------------------------------- identity

def identity(c: dict, rng=None) -> dict:
    return copy_clip(c)


# ----------------------------------------------------------------------------------------------- (a) hands

def drop_hands(c: dict, targets: dict, run_s: dict, rng: np.random.Generator) -> dict:
    """Remove hand detections until, for each hand ROLE (dom / non) and each frame STATE (active = that side's wrist
    above its elbow / rest = the other frames), the missing share in that state reaches round(target * frames).
    Only removes (a share already at or above the target is left as it is). Each removal deletes a run that starts at a
    random present frame of that state; its length (seconds, converted with the clip's fps, at least 1 frame) is drawn
    from run_s[role] (PakSign's missing-run lengths); frames of the run outside the state, or already missing, are
    skipped; the last run is cut short so the target is hit exactly.
    targets = {"dom": {"active": q, "rest": q}, "non": {...}}; run_s = {"dom": array, "non": array}."""
    out = copy_clip(c)
    T = len(out["xy"])
    if T == 0:
        return out
    for role in ("dom", "non"):
        hand = role_hand(c, role)
        side_up = raised(c, hand)
        lengths = np.asarray(run_s[role], dtype=float)
        for state, in_state in (("active", side_up), ("rest", ~side_up)):
            q = float(targets[role][state])
            n_state = int(in_state.sum())
            if n_state == 0:
                continue
            present = hand_present(out, hand) & in_state
            need = int(round(q * n_state)) - (n_state - int(present.sum()))
            while need > 0:
                cand = np.flatnonzero(present)
                start = int(cand[rng.integers(len(cand))])
                L = max(1, int(round(float(lengths[rng.integers(len(lengths))]) * out["fps"]))) if len(lengths) else 1
                for i in range(start, min(T, start + L)):
                    if need == 0:
                        break
                    if present[i]:
                        out["xy"][i, HANDS[hand]] = np.nan
                        present[i] = False
                        need -= 1
    return out


def missing_share(c: dict, role: str, state: str, ref: dict | None = None) -> float:
    """Missing share of a hand role in a frame state; roles and states are read from `ref` (default: c itself)."""
    ref = ref or c
    hand = role_hand(ref, role)
    up = raised(ref, hand)
    m = up if state == "active" else ~up
    return float((~hand_present(c, hand))[m].mean()) if m.any() else float("nan")


# ----------------------------------------------------------------------------------------------- (b) jitter

def jitter_noise(c: dict, rng: np.random.Generator) -> dict:
    """The standard-normal draws jitter() scales (drawn once, so calibration can re-scale the same noise)."""
    T = len(c["xy"])
    return {"common": rng.standard_normal((T, 2, 2)), "point": rng.standard_normal((T, 42, 2)),
            "pose": rng.standard_normal((T, 33, 2))}


def jitter(c: dict, sig_common: float, sig_point: float, sig_pose: float, rng: np.random.Generator | None = None,
           noise: dict | None = None) -> dict:
    """Add noise on the pixel grid, in shoulder widths: per frame and hand one shared 2-D offset (sig_common) plus one
    per hand point (sig_point); per pose point (sig_pose). Missing points stay missing. Give `rng` or `noise`."""
    out = copy_clip(c)
    if len(out["xy"]) == 0 or (sig_common == 0 and sig_point == 0 and sig_pose == 0):
        return out
    z = noise if noise is not None else jitter_noise(c, rng)
    sw = shoulder_width_px(c)
    p = to_px(out)
    hands = np.concatenate([np.repeat(z["common"][:, :1], 21, 1), np.repeat(z["common"][:, 1:], 21, 1)], axis=1)
    p[:, 33:75] += sw * (sig_common * hands + sig_point * z["point"])
    p[:, :33] += sw * sig_pose * z["pose"]
    out["xy"] = from_px(p, out["width"], out["height"])
    return out


# ----------------------------------------------------------------------------------------------- (c) capture rate

def resample(xy: np.ndarray, t: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Like rumooz_ml.dataset.resample_time: linear in time, nearest neighbour where one neighbour is missing."""
    if len(t) < 2:
        return np.array(xy, copy=True)
    i1 = np.clip(np.searchsorted(t, grid, side="right"), 1, len(t) - 1)
    i0 = i1 - 1
    span = np.maximum(t[i1] - t[i0], 1e-9)
    w = np.clip((grid - t[i0]) / span, 0.0, 1.0)[:, None, None]
    a, b = xy[i0], xy[i1]
    lin = a * (1 - w) + b * w
    near = np.where(w < 0.5, a, b)
    return np.where(np.isnan(lin), near, lin)


def capture_rate(c: dict, fps: float) -> dict:
    """Re-sample to `fps` frames per second over the clip's own time span (identity if already at that rate)."""
    out = copy_clip(c)
    if abs(out["fps"] - fps) < 0.01 or len(out["t"]) < 2:
        return out
    t0, t1 = out["t"][0], out["t"][-1]
    grid = t0 + np.arange(int(np.floor((t1 - t0) * fps + 1e-6)) + 1) / fps
    out["xy"] = resample(out["xy"], out["t"], grid)
    out["t"], out["fps"] = grid, float(fps)
    return out


# ----------------------------------------------------------------------------------------------- (d) rest frames

def rest_template(clips: list[dict]) -> np.ndarray:
    """(33, 2) median pose of the rest frames (no wrist above its elbow) of a signer's clips, relative to the
    shoulder centre, in shoulder widths, on the pixel grid. NaN rows where a point is never found at rest."""
    rows = []
    for c in clips:
        rest = ~any_raised(c) & np.isfinite(c["xy"][:, [L_SH, R_SH], 0]).all(1)
        if not rest.any():
            continue
        p = to_px(c)[rest][:, :33]
        centre = (p[:, L_SH] + p[:, R_SH]) / 2
        sw = np.linalg.norm(p[:, L_SH] - p[:, R_SH], axis=-1)
        rows.append((p - centre[:, None]) / sw[:, None, None])
    if not rows:
        raise ValueError("no rest frame in these clips")
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.concatenate(rows), axis=0)


def _rest_frame(c: dict, template: np.ndarray, at: int) -> np.ndarray:
    """(75, 2) normalised rest frame for clip c: head and shoulders (pose 0-12) and legs from frame `at` of the clip;
    arms (pose 13-22) from the template placed at that frame's shoulders; hands not found (NaN)."""
    p = to_px(c)[at]
    f = np.full((75, 2), np.nan)
    f[:33] = p[:33]
    centre = (p[L_SH] + p[R_SH]) / 2
    sw = float(np.linalg.norm(p[L_SH] - p[R_SH]))
    if not np.isfinite(sw) or sw <= 0:
        sw, centre = shoulder_width_px(c), shoulder_centre_px(c)
    arm = list(range(13, 23))
    tmpl = centre + template[arm] * sw
    f[arm] = np.where(np.isfinite(tmpl), tmpl, f[arm])
    return from_px(f, c["width"], c["height"])


def add_rest(c: dict, lead_in_s: float, lead_out_s: float, template: np.ndarray, trans_s: float = 0.4) -> dict:
    """Add rest frames so the clip's lead-in / lead-out (lead_in_out_s) reach the targets (only adds). The added frames
    next to the clip blend linearly from the rest frame to the clip's first / last frame over trans_s seconds (pose
    points found in both; hands stay not found in every added frame); the earlier / later ones hold the rest frame.
    Times continue at the clip's fps."""
    out = copy_clip(c)
    T = len(out["xy"])
    if T == 0:
        return out
    own_in, own_out = lead_in_out_s(c)
    fps = out["fps"]
    n_in = int(round(max(0.0, lead_in_s - own_in) * fps))
    n_out = int(round(max(0.0, lead_out_s - own_out) * fps))
    n_tr = max(1, int(round(trans_s * fps)))

    def block(n, at, toward_clip_end):
        if n == 0:
            return np.zeros((0, 75, 2))
        rest = _rest_frame(c, template, at)
        edge = c["xy"][at]
        b = np.repeat(rest[None], n, axis=0)
        k = min(n_tr, n)
        for j in range(k):                       # j = 0 is the added frame next to the clip
            w = (k - j) / (k + 1)                # weight of the clip's edge frame
            mix = (1 - w) * rest[:33] + w * edge[:33]
            idx = n - 1 - j if toward_clip_end else j
            b[idx, :33] = np.where(np.isfinite(mix), mix, rest[:33])
        return b

    pre = block(n_in, 0, True)
    post = block(n_out, T - 1, False)
    out["xy"] = np.concatenate([pre, out["xy"], post])
    t = out["t"]
    out["t"] = np.concatenate([t[0] - np.arange(n_in, 0, -1) / fps, t, t[-1] + np.arange(1, n_out + 1) / fps])
    return out


# ----------------------------------------------------------------------------------------------- (e) frame

def reframe(c: dict, sw_frac: float, centre: tuple[float, float], size: tuple[int, int] = (480, 480),
            crop: bool = True) -> dict:
    """Film the body again in a `size` frame: scale on the pixel grid so the median shoulder width is sw_frac of the
    frame height, and move the median shoulder centre to `centre` (fractions of width / height). With crop, a hand is
    lost in a frame when its wrist or more than half of its 21 points fall outside the frame (pose points are kept:
    MediaPipe pose extrapolates points outside the frame)."""
    W, H = int(size[0]), int(size[1])
    out = copy_clip(c, width=W, height=H)
    if len(out["xy"]) == 0:
        return out
    k = sw_frac * H / shoulder_width_px(c)
    p = (to_px(c) - shoulder_centre_px(c)) * k + np.array([centre[0] * W, centre[1] * H])
    xy = from_px(p, W, H)
    if crop:
        for sl in (LH, RH):
            h = xy[:, sl]
            with np.errstate(invalid="ignore"):
                outside = (h[..., 0] < 0) | (h[..., 0] > 1) | (h[..., 1] < 0) | (h[..., 1] > 1)
            found = np.isfinite(h[..., 0])
            lost = found.any(1) & (outside[:, 0] | (outside.sum(1) > 0.5 * found.sum(1)))
            xy[lost, sl] = np.nan
    out["xy"] = xy
    return out


# ----------------------------------------------------------------------------------------------- (f) elbows

def shift_elbows(c: dict, offset_dom: tuple[float, float], offset_non: tuple[float, float]) -> dict:
    """Move the pose elbows by an offset in shoulder widths on the pixel grid. Offsets are (outward, down): outward =
    away from the other shoulder (so one number serves both sides), down = image y. Same units as elbow_offset()."""
    out = copy_clip(c)
    if len(out["xy"]) == 0:
        return out
    sw = shoulder_width_px(c)
    p = to_px(out)
    dom = dominant(c)
    for side, off in ((dom, offset_dom), ("left" if dom == "right" else "right", offset_non)):
        sh, el, _ = SIDE[side]
        other = L_SH if sh == R_SH else R_SH
        # outward direction on the image x axis: from the other shoulder toward this one
        sgn = np.sign(np.nanmedian(p[:, sh, 0] - p[:, other, 0]))
        sgn = 1.0 if sgn == 0 or not np.isfinite(sgn) else sgn
        p[:, el, 0] += sw * off[0] * sgn
        p[:, el, 1] += sw * off[1]
    out["xy"] = from_px(p, out["width"], out["height"])
    return out


def elbow_offset(c: dict, side: str, frames: np.ndarray | None = None) -> np.ndarray:
    """(outward, down) median position of `side`'s pose elbow relative to its own shoulder, in shoulder widths, on the
    pixel grid, over `frames` (default all). Outward = away from the other shoulder."""
    p = to_px(c)
    sh, el, _ = SIDE[side]
    other = L_SH if sh == R_SH else R_SH
    sw = np.linalg.norm(p[:, L_SH] - p[:, R_SH], axis=-1)
    sgn = np.sign(p[:, sh, 0] - p[:, other, 0])
    rel = np.stack([(p[:, el, 0] - p[:, sh, 0]) * sgn / sw, (p[:, el, 1] - p[:, sh, 1]) / sw], -1)
    if frames is not None:
        rel = rel[frames]
    rel = rel[np.isfinite(rel).all(-1)]
    return np.median(rel, axis=0) if len(rel) else np.full(2, np.nan)


# ----------------------------------------------------------------------------------------------- reverse arm

def trim_to_sign(c: dict, rest_ref: np.ndarray | None, min_keep: float = 0.4) -> tuple[dict, dict]:
    """R1: cut to the signing part with rumooz_ml.hassan.active_range (rest pose rest_ref, pick "span", no padding),
    on the pixel grid, exactly as scripts/rep_trim.py; whole clip when the cut keeps under min_keep of the frames.
    -> (clip, {"start", "end", "method"})."""
    from rumooz_ml.hassan import active_range

    p = np.concatenate([to_px(c), np.zeros(c["xy"].shape[:2] + (1,))], axis=-1)
    T = len(p)
    s, e, method, _ = active_range(p, c["fps"], rest_ref=rest_ref, pick="span", pad_s=0.0)
    if (e - s + 1) < min_keep * T:
        s, e, method = 0, T - 1, "whole_fallback"
    out = copy_clip(c)
    out["xy"], out["t"] = out["xy"][s:e + 1], out["t"][s:e + 1]
    return out, {"start": int(s), "end": int(e), "method": method}


def fill_gaps(c: dict, max_gap_s: float) -> dict:
    """R2: fill internal hand gaps of at most max_gap_s (a detection on both sides) linearly, per point (as
    rumooz_ml.dataset.interpolate_hand_gaps, which the loader leaves off)."""
    out = copy_clip(c)
    max_gap = int(np.floor(max_gap_s * out["fps"] + 1e-6))
    if max_gap <= 0:
        return out
    xy = out["xy"]
    T = len(xy)
    for v in range(33, 75):
        for ch in range(2):
            s = xy[:, v, ch]
            for a, b in runs(np.isnan(s)):
                if a > 0 and b < T and (b - a) <= max_gap:
                    w = (np.arange(a, b) - (a - 1)) / (b - (a - 1))
                    s[a:b] = s[a - 1] + (s[b] - s[a - 1]) * w
    return out


def smooth(c: dict, sigma_s: float, parts: tuple[str, ...] = ("pose", "hands")) -> dict:
    """R3: Gaussian smoothing in time (sigma in seconds), NaN-aware (normalised convolution inside each run of found
    frames; missing points stay missing and are never filled)."""
    out = copy_clip(c)
    sig = sigma_s * out["fps"]
    if sig <= 0 or len(out["xy"]) < 2:
        return out
    r = int(np.ceil(3 * sig))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    cols = []
    if "pose" in parts:
        cols += list(range(33))
    if "hands" in parts:
        cols += list(range(33, 75))
    xy = out["xy"]
    for v in cols:
        for ch in range(2):
            s = xy[:, v, ch]
            ok = np.isfinite(s)
            if not ok.any():
                continue
            res = np.full_like(s, np.nan)
            for a, b in runs(ok):            # smooth inside each run of found frames only
                n = np.convolve(s[a:b], k, mode="full")[r:r + (b - a)]
                d = np.convolve(np.ones(b - a), k, mode="full")[r:r + (b - a)]
                res[a:b] = n / d
            xy[:, v, ch] = res
    return out
