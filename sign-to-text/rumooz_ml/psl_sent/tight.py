"""Stage A2 (PSL_SENTENCE_PLAN.md, Addendum 4): the TIGHT cut of a single-sign clip, pure numpy.

Computed from one clip alone, on the raw packed points, before any augmentation, in the clip's own frames:
  - height of each pose wrist above the shoulder line, in shoulder widths (picture-shaped units, the clip's
    median shoulder midpoint and width, as in features.py); a wrist that is detected but counts as missing by
    the missing rule of features.found_mask (outside the picture, or visibility < 0.5) is placed AT THE BOTTOM
    EDGE of the picture (y = 1) for that frame (decision of 1 Dec, before any A2 result: the resting hand of
    hfad_m1 is below the picture in almost every clip); a wrist that is not detected at all has no height;
  - per hand: rest = median height over the frames with a height OUTSIDE the existing cut [sign_start, sign_end]
    when there are at least 3 of them, else the 10th percentile of the hand's heights in the whole clip;
    top = highest height INSIDE the existing cut; rise = top - rest;
  - the signing hand is the one with the larger rise; the other hand also counts when its rise is at least
    half of the signing hand's;
  - a frame is "up" when a counted hand has a height there >= rest + 0.60 * rise of that hand (a frame placed at
    the bottom edge is up only if the bottom edge itself reaches that level);
  - tight_start / tight_end = first / last up frame, clamped inside [sign_start, sign_end].
Fallback to the existing cut (counted, with a reason) when the signing hand's rise is not above 0, when no frame
is up, or when the tight range is shorter than 4 frames. Clips with segment_ok = 0 get no tight cut (they stay
whole, as in stage A).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import L_SH, L_WR, R_SH, R_WR, found_mask, picture_units, select_points, shoulder_frame

UP_FRACTION = 0.60          # Addendum 4: chosen once, not tuned
OTHER_HAND_SHARE = 0.5      # the other hand counts when its rise is at least half of the signing hand's
MIN_TIGHT_FRAMES = 4        # at the clip's own frame rate
MIN_OUTSIDE_FRAMES = 3
REST_PERCENTILE = 10.0


@dataclass
class TightCut:
    start: int              # original frames, inclusive
    end: int
    fallback: bool          # True = the existing cut is used
    reason: str             # '' | 'segment_not_ok' | 'no_rise' | 'no_up_frame' | 'too_short'
    hands: tuple            # indices of the counted hands (0 = left, 1 = right)
    rises: tuple            # rise of left, right hand (shoulder widths; nan when the hand has no found frame)


def wrist_heights(xy75: np.ndarray, vis33: np.ndarray | None, width: float, height: float):
    """Heights of the two pose wrists above the shoulder line (shoulder widths, up = positive), (T, 2), and a
    (T, 2) flag of frames that have a height.

    A wrist that is found has its own height. A wrist that is detected (finite x, y) but counts as missing by the
    plan's missing rule (outside the picture, or visibility < 0.5) is placed AT THE BOTTOM EDGE of the picture
    (y = 1) for that frame (decision of 1 Dec, before any A2 result). A wrist that is not detected at all (NaN)
    has no height."""
    raw = select_points(xy75)
    found = found_mask(raw, vis33)
    xy = picture_units(raw, width, height)
    centre, scale, _ = shoulder_frame(xy, found)
    bottom = -(1.0 - float(centre[1])) / scale
    hs, fs = [], []
    for p in (L_WR, R_WR):
        h = -(xy[:, p, 1] - centre[1]) / scale
        detected = np.isfinite(raw[:, p]).all(-1)
        filled = detected & ~found[:, p]
        hs.append(np.where(found[:, p], h, np.where(filled, bottom, np.nan)))
        fs.append(found[:, p] | filled)
    return np.stack(hs, axis=1).astype(np.float64), np.stack(fs, axis=1)


def tight_cut(xy75: np.ndarray, vis33: np.ndarray | None, width: float, height: float,
              sign_start: int, sign_end: int, segment_ok: bool) -> TightCut:
    t = int(xy75.shape[0])
    a, b = int(sign_start), int(sign_end)
    if not segment_ok or t == 0 or not (0 <= a <= b <= t - 1):
        return TightCut(a, b, True, "segment_not_ok", (), (np.nan, np.nan))
    h, f = wrist_heights(xy75, vis33, width, height)
    inside = np.zeros(t, bool)
    inside[a:b + 1] = True
    rest, rise = np.full(2, np.nan), np.full(2, np.nan)
    for k in range(2):
        fk = f[:, k]
        if not fk.any():
            continue
        out_vals = h[fk & ~inside, k]
        rest[k] = np.median(out_vals) if len(out_vals) >= MIN_OUTSIDE_FRAMES else np.percentile(h[fk, k], REST_PERCENTILE)
        in_vals = h[fk & inside, k]
        if len(in_vals):
            rise[k] = np.max(in_vals) - rest[k]
    r = np.nan_to_num(rise, nan=-np.inf)
    main = int(np.argmax(r))
    rises = (float(rise[0]), float(rise[1]))
    if not r[main] > 0:
        return TightCut(a, b, True, "no_rise", (), rises)
    hands = [main]
    other = 1 - main
    if r[other] > 0 and r[other] >= OTHER_HAND_SHARE * r[main]:
        hands.append(other)
    up = np.zeros(t, bool)
    for k in hands:
        with np.errstate(invalid="ignore"):
            up |= f[:, k] & (h[:, k] >= rest[k] + UP_FRACTION * rise[k])
    idx = np.where(up)[0]
    if len(idx) == 0:
        return TightCut(a, b, True, "no_up_frame", tuple(sorted(hands)), rises)
    s, e = max(int(idx[0]), a), min(int(idx[-1]), b)
    if e - s + 1 < MIN_TIGHT_FRAMES:
        return TightCut(a, b, True, "too_short", tuple(sorted(hands)), rises)
    return TightCut(s, e, False, "", tuple(sorted(hands)), rises)


def tight_cut_raw(raw) -> TightCut:
    """Tight cut of a pack.RawClip."""
    return tight_cut(raw.xy75, raw.vis, raw.width, raw.height, raw.sign_start, raw.sign_end, raw.segment_ok)


def tight_cuts_for_pool(pool, pack) -> tuple[dict, dict]:
    """Tight cuts (25 fps frames) of every clip of a folds.TrainPool, read through the SAME guarded pack.

    Returns ({clip key: (start25, end25) or None when it falls back or is not cut}, stats)."""
    if getattr(pack, "guard", None) is None:
        raise ValueError("tight_cuts_for_pool needs the guarded training pack")
    cuts, reasons, lengths_own, lengths_25 = {}, {}, [], []
    for clip in pool.clips.values():
        tc = tight_cut_raw(pack.raw(clip.key))
        reasons[tc.reason or "tight"] = reasons.get(tc.reason or "tight", 0) + 1
        if tc.fallback:
            cuts[clip.key] = None
            continue
        s25, e25 = clip.prepared.to25(tc.start), clip.prepared.to25(tc.end)
        cuts[clip.key] = (s25, e25)
        lengths_own.append(tc.end - tc.start + 1)
        lengths_25.append(e25 - s25 + 1)
    n = len(cuts)
    stats = {"clips": n, "tight": reasons.get("tight", 0),
             "fallback": n - reasons.get("tight", 0) - reasons.get("segment_not_ok", 0),
             "segment_not_ok": reasons.get("segment_not_ok", 0), "reasons": reasons,
             "median_tight_frames_own_fps": float(np.median(lengths_own)) if lengths_own else None,
             "median_tight_frames_25fps": float(np.median(lengths_25)) if lengths_25 else None}
    return cuts, stats
