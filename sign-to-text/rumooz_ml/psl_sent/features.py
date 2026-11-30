"""Plan section 4: points used, missing rule, geometry, time (pure numpy).

Pipeline for ONE clip (`prepare_clip`), in this order:
  1. points used: 7 body points (nose, shoulders, elbows, wrists) + 21 per hand = 49 points, x and y only;
  2. missing: a body point is missing when it is NaN, outside the picture (x or y < 0 or > 1) or its pose
     visibility is < 0.5 (visibility test skipped when the file has no `vis`); a hand is missing when NaN;
  3. geometry: x times width / height (picture-shaped units), then centred on the clip's median shoulder
     midpoint and scaled so that the clip's median shoulder width is 1 (only frames with both shoulders found);
  4. time: resampled to 25 fps by the time stamps (`t_ms`, else frame / fps); a point is interpolated only
     between two frames where it is found, its found flag is taken from the nearer frame and never averaged.
The result is a point sequence: xy (T, 49, 2) float32 (0 where not found) and found (T, 49) bool.
Augmentation (compose.py) works on such point sequences; `to_features` turns one into the model input:
  body xy (7 x 2) | left hand xy | right hand xy | left hand rel. | right hand rel. | 9 flags  = 191 numbers.
The hand-relative copy is the hand minus its own wrist, divided by its own size (largest wrist-to-point
distance, per frame). No other scaling, nothing computed over the data set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 25.0
DT = 1.0 / FPS

# indices into the 75 pose+hand points of the landmark files (pose 0..32 | left hand 33..53 | right hand 54..74)
BODY_POSE_IDX = (0, 11, 12, 13, 14, 15, 16)   # nose, l_shoulder, r_shoulder, l_elbow, r_elbow, l_wrist, r_wrist
IDX49 = np.array(list(BODY_POSE_IDX) + list(range(33, 54)) + list(range(54, 75)), dtype=np.int64)
N_POINTS = 49
N_BODY = 7
BODY = slice(0, 7)
LHAND = slice(7, 28)
RHAND = slice(28, 49)
HANDS = (LHAND, RHAND)
L_SH, R_SH = 1, 2
L_WR, R_WR = 5, 6                      # body wrists (pose)
HAND_WRIST, HAND_MID_BASE = 0, 9       # inside a 21-point hand
BODY_MIRROR = np.array([0, 2, 1, 4, 3, 6, 5], dtype=np.int64)

# feature columns
F_BODY = slice(0, 14)
F_LABS = slice(14, 56)
F_RABS = slice(56, 98)
F_LREL = slice(98, 140)
F_RREL = slice(140, 182)
F_FLAGS = slice(182, 191)              # 7 body flags, then left hand, right hand
F_LFLAG, F_RFLAG = 189, 190
FEAT_DIM = 191
HAND_FEATURE_COLS = (
    np.r_[np.arange(14, 56), np.arange(98, 140), [F_LFLAG]],
    np.r_[np.arange(56, 98), np.arange(140, 182), [F_RFLAG]],
)

VIS_MIN = 0.5
MIN_SHOULDER_WIDTH = 0.02   # picture heights; a smaller median width is unusable (real minimum seen: 0.117)


@dataclass
class PointSeq:
    xy: np.ndarray      # (T, 49, 2) float32, normalised; 0 where not found
    found: np.ndarray   # (T, 49) bool

    def __len__(self) -> int:
        return int(self.xy.shape[0])

    def copy(self) -> "PointSeq":
        return PointSeq(self.xy.copy(), self.found.copy())

    def slice(self, a: int, b: int) -> "PointSeq":
        """Frames a..b, both included."""
        return PointSeq(self.xy[a:b + 1].copy(), self.found[a:b + 1].copy())


def select_points(xy75: np.ndarray) -> np.ndarray:
    """(T, 75 or 543, >=2) -> (T, 49, 2) float32."""
    return np.asarray(xy75[:, IDX49, :2], dtype=np.float32)


def found_mask(xy49_raw: np.ndarray, vis33: np.ndarray | None) -> np.ndarray:
    """Missing rule on RAW 0..1 coordinates. xy49_raw (T, 49, 2) with NaN = not detected."""
    found = np.isfinite(xy49_raw).all(axis=-1)                       # (T, 49); NaN or inf = not found
    body = xy49_raw[:, BODY]
    with np.errstate(invalid="ignore"):
        inside = (body >= 0.0).all(-1) & (body <= 1.0).all(-1)
    fb = found[:, BODY] & inside
    if vis33 is not None:
        v = np.asarray(vis33, dtype=np.float32)[:, list(BODY_POSE_IDX)]
        with np.errstate(invalid="ignore"):
            fb &= np.nan_to_num(v, nan=-1.0) >= VIS_MIN
    found[:, BODY] = fb
    for h in HANDS:                                                  # a hand is found whole or not at all
        found[:, h] = found[:, h].all(axis=1, keepdims=True)
    return found


def picture_units(xy: np.ndarray, width: float, height: float) -> np.ndarray:
    out = np.array(xy, dtype=np.float32, copy=True)
    out[..., 0] *= float(width) / float(height)
    return out


def shoulder_frame(xy: np.ndarray, found: np.ndarray) -> tuple[np.ndarray, float, str]:
    """Clip median shoulder midpoint and median shoulder width (frames with both shoulders found).

    Fallbacks (written down as a choice, see the code notes): shoulders present but failing the missing
    rule -> use them anyway; no shoulders at all, or a median width below MIN_SHOULDER_WIDTH -> centre = mean
    of all found points, width = 0.3 picture heights. The third value names the case: 'ok', 'fallback_unfiltered', 'fallback_none'.
    """
    both = found[:, L_SH] & found[:, R_SH]
    case = "ok"
    if not both.any():
        both = np.isfinite(xy[:, L_SH]).all(-1) & np.isfinite(xy[:, R_SH]).all(-1)
        case = "fallback_unfiltered"
    if both.any():
        ls, rs = xy[both, L_SH].astype(np.float64), xy[both, R_SH].astype(np.float64)
        centre = np.median((ls + rs) / 2.0, axis=0)
        width = float(np.median(np.linalg.norm(ls - rs, axis=-1)))
        if width >= MIN_SHOULDER_WIDTH:
            return centre.astype(np.float32), width, case
    pts = xy[found]
    centre = pts.mean(axis=0) if len(pts) else np.zeros(2)
    return np.asarray(centre, dtype=np.float32), 0.3, "fallback_none"


def frame_times(n: int, t_ms: np.ndarray | None, fps: float) -> np.ndarray:
    """Seconds of each frame: the time stamps when they are finite and strictly increasing, else i / fps."""
    if t_ms is not None:
        t = np.asarray(t_ms, dtype=np.float64)
        if t.shape == (n,) and np.isfinite(t).all() and (n < 2 or (np.diff(t) > 0).all()):
            return (t - t[0]) / 1000.0
    return np.arange(n, dtype=np.float64) / float(fps)


def resample(xy: np.ndarray, found: np.ndarray, src_t: np.ndarray, dst_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample a point sequence at new times.

    For each new time: the two source frames around it; the flag is the NEARER frame's flag (tie -> the
    earlier); a found point is interpolated when it is found in both frames, otherwise it takes the nearer
    frame's value. Not-found points are 0.
    """
    xy = np.asarray(xy, dtype=np.float32)
    n = xy.shape[0]
    m = len(dst_t)
    if n == 0 or m == 0:
        return np.zeros((m,) + xy.shape[1:], np.float32), np.zeros((m,) + found.shape[1:], bool)
    if n == 1:
        out_xy = np.repeat(xy, m, axis=0)
        out_f = np.repeat(found, m, axis=0)
        out_xy[~out_f] = 0.0
        return out_xy, out_f
    j = np.searchsorted(src_t, dst_t, side="right") - 1
    j = np.clip(j, 0, n - 2)
    t0, t1 = src_t[j], src_t[j + 1]
    w = np.clip((dst_t - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)
    near = np.where(w <= 0.5, j, j + 1)
    out_f = found[near]
    both = found[j] & found[j + 1]
    wv = w.astype(np.float32)[:, None, None]
    interp = (1.0 - wv) * xy[j] + wv * xy[j + 1]
    out_xy = np.where(both[..., None], interp, xy[near]).astype(np.float32)
    out_xy[~out_f] = 0.0
    return out_xy, out_f


def grid_25(src_t: np.ndarray) -> np.ndarray:
    span = float(src_t[-1] - src_t[0]) if len(src_t) else 0.0
    m = int(np.floor(span / DT + 1e-6)) + 1
    return src_t[0] + np.arange(m, dtype=np.float64) * DT


@dataclass
class Prepared:
    seq: PointSeq            # 25 fps, normalised
    src_t: np.ndarray        # seconds of the ORIGINAL frames (for mapping cut points)
    width_case: str

    def to25(self, frame: int) -> int:
        """Original frame number -> 25 fps frame number."""
        frame = int(np.clip(frame, 0, len(self.src_t) - 1))
        k = int(round((self.src_t[frame] - self.src_t[0]) / DT))
        return int(np.clip(k, 0, len(self.seq) - 1))


def prepare_clip(xy75: np.ndarray, vis33: np.ndarray | None, t_ms: np.ndarray | None, fps: float,
                 width: float, height: float) -> Prepared:
    """Raw landmark points of one file -> normalised 25 fps point sequence (steps 1 to 4 above)."""
    raw = select_points(xy75)
    found = found_mask(raw, vis33)
    xy = picture_units(raw, width, height)
    centre, scale, case = shoulder_frame(xy, found)
    xy = (xy - centre[None, None, :]) / np.float32(scale)
    xy = np.where(found[..., None], xy, 0.0).astype(np.float32)
    src_t = frame_times(len(xy), t_ms, fps)
    if len(xy) == 0:
        return Prepared(PointSeq(xy, found), src_t, case)
    dst_t = grid_25(src_t)
    rxy, rf = resample(xy, found, src_t, dst_t)
    return Prepared(PointSeq(rxy, rf), src_t, case)


def hand_relative(hand_xy: np.ndarray, hand_found: np.ndarray) -> np.ndarray:
    """(T, 21, 2) -> hand minus its wrist, divided by the hand's own size = its largest wrist-to-point distance
    in that frame (so every value lies in -1..1). The wrist-to-middle-finger-base distance was tried first on
    real clips and blew up to |x| > 80 for hands seen edge-on, hence this choice."""
    rel = hand_xy - hand_xy[:, HAND_WRIST:HAND_WRIST + 1]
    size = np.linalg.norm(rel, axis=-1).max(axis=-1)
    ok = hand_found & (size > 1e-4)
    out = np.zeros_like(rel)
    out[ok] = rel[ok] / size[ok, None, None]
    return out


def to_features(seq: PointSeq) -> np.ndarray:
    """Point sequence -> (T, 191) float32 model input."""
    xy, found = seq.xy, seq.found
    t = xy.shape[0]
    pts = np.where(found[..., None], xy, 0.0).astype(np.float32)
    lf = found[:, LHAND].all(axis=1)
    rf = found[:, RHAND].all(axis=1)
    out = np.zeros((t, FEAT_DIM), dtype=np.float32)
    out[:, F_BODY] = pts[:, BODY].reshape(t, -1)
    out[:, F_LABS] = (pts[:, LHAND] * lf[:, None, None]).reshape(t, -1)
    out[:, F_RABS] = (pts[:, RHAND] * rf[:, None, None]).reshape(t, -1)
    out[:, F_LREL] = hand_relative(pts[:, LHAND], lf).reshape(t, -1)
    out[:, F_RREL] = hand_relative(pts[:, RHAND], rf).reshape(t, -1)
    out[:, 182:189] = found[:, BODY]
    out[:, F_LFLAG] = lf
    out[:, F_RFLAG] = rf
    return out
