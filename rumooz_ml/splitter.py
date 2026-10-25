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

Fallbacks, recorded in SplitResult.method so QC can review them:
    "rest"     two active runs found (normal case)
    "dip"      one long run: split at the lowest point in its middle part
    "midpoint" nothing usable: old toolkit behaviour (trim + halve)

Tune `threshold` on ~20 real videos and eyeball the QC plots before running
on everything.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import P


@dataclass
class SplitResult:
    segments: list[tuple[int, int]]  # inclusive (start, end) frame indices
    method: str
    activity: np.ndarray             # smoothed h(t), for QC plots


def activity_signal(lm: np.ndarray, smooth: int = 5) -> np.ndarray:
    """h(t) on RAW (unnormalised) MediaPipe coordinates."""
    ls, rs = lm[:, P["l_shoulder"], :2], lm[:, P["r_shoulder"], :2]
    mid_y = (ls[:, 1] + rs[:, 1]) / 2.0
    width = np.linalg.norm(ls - rs, axis=1)
    width = np.where(width > 1e-6, width, np.nan)
    h_l = (mid_y - lm[:, P["l_wrist"], 1]) / width
    h_r = (mid_y - lm[:, P["r_wrist"], 1]) / width
    with np.errstate(all="ignore"):
        h = np.fmax(h_l, h_r)  # fmax ignores a single NaN
    # Fill gaps by carrying the last valid value, then smooth.
    h = _ffill(h)
    if smooth > 1 and len(h) >= smooth:
        kernel = np.ones(smooth) / smooth
        h = np.convolve(np.pad(h, (smooth // 2, smooth - 1 - smooth // 2), mode="edge"), kernel, mode="valid")
    return h


def _ffill(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    valid = ~np.isnan(out)
    if not valid.any():
        return np.full_like(out, -10.0)  # treat as "at rest"
    first = int(np.argmax(valid))
    out[:first] = out[first]
    for i in range(first + 1, len(out)):
        if np.isnan(out[i]):
            out[i] = out[i - 1]
    return out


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


def split_repetitions(
    lm: np.ndarray,
    fps: float,
    n_expected: int = 2,
    threshold: float = -1.0,
    min_len_s: float = 0.3,
    min_gap_s: float = 0.25,
    pad_s: float = 0.15,
    trim_s: float = 0.7,
) -> SplitResult:
    t = lm.shape[0]
    h = activity_signal(lm)
    min_len, min_gap, pad = (max(1, int(round(x * fps))) for x in (min_len_s, min_gap_s, pad_s))

    runs = _merge_close(_runs(h > threshold), min_gap)
    runs = [r for r in runs if r[1] - r[0] + 1 >= min_len]
    while len(runs) > n_expected:  # merge the two closest runs
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        i = int(np.argmin(gaps))
        runs[i:i + 2] = [(runs[i][0], runs[i + 1][1])]

    if len(runs) == n_expected:
        segs = []
        for i, (s, e) in enumerate(runs):
            lo = max(0, s - pad)
            hi = min(t - 1, e + pad)
            if i > 0:  # never overlap the previous repetition
                lo = max(lo, (runs[i - 1][1] + s) // 2 + 1)
            if i < len(runs) - 1:
                hi = min(hi, (e + runs[i + 1][0]) // 2)
            segs.append((lo, hi))
        return SplitResult(segs, "rest", h)

    if n_expected == 2 and len(runs) == 1:
        s, e = runs[0]
        length = e - s + 1
        a, b = s + int(0.2 * length), s + int(0.8 * length)
        if b > a:
            cut = a + int(np.argmin(h[a:b + 1]))
            return SplitResult([(max(0, s - pad), cut), (cut + 1, min(t - 1, e + pad))], "dip", h)

    trim = int(round(trim_s * fps))
    lo, hi = min(trim, t // 4), max(t - 1 - trim, 3 * t // 4)
    mid = (lo + hi) // 2
    segs = [(lo, mid), (mid + 1, hi)] if n_expected == 2 else [(lo, hi)]
    return SplitResult(segs, "midpoint", h)
