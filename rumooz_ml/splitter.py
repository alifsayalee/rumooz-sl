"""Split a PSL-dictionary video into its two repetitions.

Each dictionary video shows one signer doing the same sign twice, dropping
the arms to rest in between (Hamza & Wali 2023). The old toolkit just cuts at
the midpoint after skipping 0.7 s at each end. Here we find the rest pose
instead:

    activity h(t) = how high the highest wrist is above "arms hanging",
                    measured in shoulder widths:
                    h = (shoulder_mid_y - wrist_y) / shoulder_width
    (image y points down, so a raised wrist gives a larger h)

Arms hanging gives h around -1.5 to -2; signing in front of the chest/face
gives h around -0.8 to +0.5. Frames with h > threshold are "active".

Hand gating (fix after the M1 review): a side's pose wrist is only used while
MediaPipe also detects that HAND. When the hands hang out of frame (signers
framed to the hips), BlazePose still guesses wrist positions, often at waist
height (h around -1.0, right at the threshold), which made take 1 of
1273-book start at frame 9 instead of 35. Detection gaps of <= `gap_s` are
closed and the detected stretch is widened by `dilate_s` on both sides; all
other frames get the rest value REST_VALUE (-3.0), never a forward-filled one.

Fade trimming: the videos fade in from and out to black. Leading / trailing
frames where the pose is missing, or (if per-frame brightness is given) the
frame is very dark, are excluded from every take.

Fallbacks, recorded in SplitResult.method so QC can review them:
    "rest"     two active runs found (normal case)
    "dip"      one long run: split at the lowest point in its middle part
    "midpoint" nothing usable: old toolkit behaviour (trim + halve)
Every take is at least `min_take_s` long, otherwise the next fallback is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import LHAND, POSE, RHAND, P

DEFAULT_THRESHOLD = -1.0  # h above this = active (shoulder widths)
REST_VALUE = -3.0         # h for frames without a detected hand (well below the threshold)


@dataclass
class SplitResult:
    segments: list[tuple[int, int]]  # inclusive (start, end) frame indices
    method: str
    activity: np.ndarray             # smoothed h(t), for QC plots
    threshold: float = DEFAULT_THRESHOLD
    valid_range: tuple[int, int] | None = None  # (first, last) frame kept after fade trimming


def _close_and_dilate(mask: np.ndarray, gap: int, dilate: int) -> np.ndarray:
    """Fill False gaps of <= `gap` frames between True frames, then widen every True run by `dilate`."""
    m = np.asarray(mask, dtype=bool).copy()
    idx = np.flatnonzero(m)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap + 1:
            m[a:b] = True
    out = m.copy()
    for k in range(1, dilate + 1):
        out[k:] |= m[:-k]
        out[:-k] |= m[k:]
    return out


def _hand_presence(lm: np.ndarray) -> np.ndarray:
    left = ~np.isnan(lm[:, LHAND, 0]).all(axis=1)
    right = ~np.isnan(lm[:, RHAND, 0]).all(axis=1)
    return np.stack([left, right], axis=1)


def activity_signal(lm: np.ndarray, fps: float = 25.0, smooth: int = 5, gate_by_hands: bool = True,
                    gap_s: float = 0.3, dilate_s: float = 0.2, rest: float = REST_VALUE) -> np.ndarray:
    """h(t) on RAW (unnormalised) MediaPipe coordinates.

    With `gate_by_hands` (default) a side's wrist height counts only while that hand is
    detected (gaps <= gap_s closed, then widened by dilate_s); frames with no usable wrist
    get `rest`. `gate_by_hands=False` uses the pose wrists regardless (pre-review
    behaviour, but still `rest` instead of a forward fill for missing wrists).
    """
    ls, rs = lm[:, P["l_shoulder"], :2], lm[:, P["r_shoulder"], :2]
    mid_y = (ls[:, 1] + rs[:, 1]) / 2.0
    width = np.linalg.norm(ls - rs, axis=1)
    width = np.where(width > 1e-6, width, np.nan)
    gap, dil = int(round(gap_s * fps)), int(round(dilate_s * fps))
    pres = _hand_presence(lm)
    heights = []
    for side, wi in ((0, P["l_wrist"]), (1, P["r_wrist"])):
        h_side = (mid_y - lm[:, wi, 1]) / width
        if gate_by_hands:
            h_side = np.where(_close_and_dilate(pres[:, side], gap, dil), h_side, np.nan)
        heights.append(h_side)
    with np.errstate(all="ignore"):
        h = np.fmax(*heights)  # fmax ignores a single NaN
    h = np.where(np.isnan(h), rest, h).astype(np.float64)
    if smooth > 1 and len(h) >= smooth:
        kernel = np.ones(smooth) / smooth
        h = np.convolve(np.pad(h, (smooth // 2, smooth - 1 - smooth // 2), mode="edge"), kernel, mode="valid")
    return h


def fade_range(lm: np.ndarray, brightness: np.ndarray | None = None,
               dark_frac: float = 0.15) -> tuple[int, int] | None:
    """(first, last) frame that is neither fade nor pose-less, trimming only at the two ends.

    A frame is "fade" if no pose landmark is detected, or if `brightness` (per-frame mean
    grey level, any scale) is below `dark_frac` x the clip's median brightness.
    Returns None if every frame is fade.
    """
    bad = np.isnan(lm[:, POSE, 0]).all(axis=1)
    if brightness is not None:
        b = np.asarray(brightness, dtype=np.float64)
        if len(b) == len(bad) and np.isfinite(b).any():
            med = np.nanmedian(b)
            bad = bad | ~(b >= dark_frac * med)  # NaN brightness counts as dark
    good = np.flatnonzero(~bad)
    if not len(good):
        return None
    return int(good[0]), int(good[-1])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _merge_close(runs: list[tuple[int, int]], min_gap: int) -> list[tuple[int, int]]:
    if not runs:
        return runs
    merged = [runs[0]]
    for s, e in runs[1:]:
        ps, pe = merged[-1]
        if s - pe - 1 < min_gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _merge_to(runs: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    runs = list(runs)
    while len(runs) > n:  # merge the two closest runs
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        i = int(np.argmin(gaps))
        runs[i:i + 2] = [(runs[i][0], runs[i + 1][1])]
    return runs


def split_repetitions(
    lm: np.ndarray,
    fps: float,
    n_expected: int = 2,
    threshold: float = DEFAULT_THRESHOLD,
    min_len_s: float = 0.3,
    min_gap_s: float = 0.25,
    pad_s: float = 0.15,
    trim_s: float = 0.7,
    min_take_s: float = 0.5,
    brightness: np.ndarray | None = None,
    gate_by_hands: bool = True,
) -> SplitResult:
    """Cut a clip into `n_expected` takes. Segments are inclusive frame ranges.

    `brightness` (optional, per-frame mean grey level, e.g. the `luma` array of a v2
    landmark file) lets fade trimming also drop very dark frames at the start and end;
    without it only pose-less frames are trimmed.
    """
    t = lm.shape[0]
    h = activity_signal(lm, fps=fps, gate_by_hands=gate_by_hands)
    min_len, min_gap, pad, min_take = (max(1, int(round(x * fps)))
                                       for x in (min_len_s, min_gap_s, pad_s, min_take_s))

    vr = fade_range(lm, brightness)
    lo_v, hi_v = vr if vr is not None else (0, t - 1)
    h_use = h.copy()
    h_use[:lo_v] = REST_VALUE
    h_use[hi_v + 1:] = REST_VALUE

    def result(segs, method):
        return SplitResult(segs, method, h, threshold, vr)

    runs = _merge_close(_runs(h_use > threshold), min_gap)
    runs = [r for r in runs if r[1] - r[0] + 1 >= min_len]
    runs = _merge_to(runs, n_expected)
    # a take shorter than min_take is not a repetition: drop the shortest run and re-check
    while runs and min(e - s + 1 for s, e in runs) < min_take:
        runs.pop(int(np.argmin([e - s + 1 for s, e in runs])))

    if len(runs) == n_expected:
        segs = []
        for i, (s, e) in enumerate(runs):
            lo = max(lo_v, s - pad)
            hi = min(hi_v, e + pad)
            if i > 0:  # never overlap the previous repetition
                lo = max(lo, (runs[i - 1][1] + s) // 2 + 1)
            if i < len(runs) - 1:
                hi = min(hi, (e + runs[i + 1][0]) // 2)
            segs.append((lo, hi))
        return result(segs, "rest")

    if n_expected == 2 and len(runs) == 1:
        s, e = runs[0]
        length = e - s + 1
        a, b = s + int(0.2 * length), s + int(0.8 * length)
        if b > a:
            cut = a + int(np.argmin(h_use[a:b + 1]))
            segs = [(max(lo_v, s - pad), cut), (cut + 1, min(hi_v, e + pad))]
            if min(y - x + 1 for x, y in segs) >= min_take:
                return result(segs, "dip")

    n_v = hi_v - lo_v + 1
    trim = int(round(trim_s * fps))
    lo, hi = lo_v + min(trim, n_v // 4), max(hi_v - trim, lo_v + 3 * n_v // 4)
    mid = (lo + hi) // 2
    segs = [(lo, mid), (mid + 1, hi)] if n_expected == 2 else [(lo, hi)]
    return result(segs, "midpoint")
