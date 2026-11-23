"""Reference for the steps the PHONE APP must do before it calls the exported model (docs/ml/phone_export.md).

Plain Python on purpose (no numpy, no torch): every function here is meant to be copied line by line into Dart or
Kotlin. scripts/phone_export.py checks it against the training pipeline (rumooz_ml/dataset.py) on real clips, and
writes test vectors that the app's own copy must reproduce.

The app's job for one recorded sign:
  1. per camera frame: run MediaPipe Holistic, keep 75 points = pose 33 | left hand 21 | right hand 21
     (x, y as MediaPipe gives them: fractions of the frame width / height; a point that was not found = None);
  2. select_27        the 27 points the model uses;
  3. to_canvas        make x, y look as if the frame were 16:9;
  4. resample_25fps   put the frames on a regular 25 fps time grid;
  5. feed the result, shape (1, T, 27, 2) float32 with NaN for a missing point, to the model.
Centring, scaling and the fixed place for missing points are done INSIDE the exported model.
"""
from __future__ import annotations

import math

# Indices into the 75-point list pose33 | left hand 21 | right hand 21 (= OpenHands "mediapipe_holistic_minimal_27").
# 0 nose, 1 left eye, 2 right eye, 3 left shoulder, 4 right shoulder, 5 left elbow, 6 right elbow,
# 7..16 left hand (wrist, thumb tip, index base, index tip, middle base, middle tip, ring base, ring tip, little
# base, little tip), 17..26 right hand (same order). "Left" is the SIGNER's left.
POINTS_27 = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54,
             58, 59, 62, 63, 66, 67, 70, 71, 74]
TARGET_FPS = 25.0
CANVAS_ASPECT = 16.0 / 9.0

Point = "tuple[float, float] | None"


def select_27(frame75: list) -> list:
    """75 points (each (x, y) or None) -> the model's 27 points, same order as POINTS_27."""
    return [frame75[i] for i in POINTS_27]


def to_canvas(p, width: int, height: int, aspect: float = CANVAS_ASPECT):
    """One point (x, y) in fractions of a width x height frame -> the same point on a centred 16:9 canvas of the
    same height (a narrow frame, such as a phone held upright, is squeezed in x around the middle; a wider frame
    is squeezed in y). None stays None."""
    if p is None:
        return None
    x, y = p
    a = width / height
    if abs(a - aspect) < 1e-6:
        return (x, y)
    if a < aspect:
        return (0.5 + (x - 0.5) * (a / aspect), y)
    return (x, 0.5 + (y - 0.5) * (aspect / a))


def resample_25fps(frames: list, times_s: list, fps: float = TARGET_FPS) -> list:
    """frames[i] = 27 points seen at time times_s[i] (seconds, rising) -> frames on a regular grid at `fps` that
    starts at the first frame. Between two frames a point is the straight line between them when it exists in both;
    when it is missing in either one it takes the value of the NEARER frame (which may be None). With fewer than 2
    frames the input is returned unchanged."""
    n_in = len(times_s)
    if n_in < 2:
        return [list(f) for f in frames]
    t0, t1 = times_s[0], times_s[-1]
    n = int(math.floor((t1 - t0) * fps + 1e-6)) + 1
    out = []
    j = 1                                   # index of the frame AFTER the grid time (1 .. n_in - 1)
    for k in range(n):
        g = t0 + k / fps
        while j < n_in - 1 and times_s[j] <= g:
            j += 1
        i0, i1 = j - 1, j
        span = max(times_s[i1] - times_s[i0], 1e-9)
        w = min(1.0, max(0.0, (g - times_s[i0]) / span))
        row = []
        for a, b in zip(frames[i0], frames[i1]):
            if a is not None and b is not None:
                row.append((a[0] * (1 - w) + b[0] * w, a[1] * (1 - w) + b[1] * w))
            else:
                row.append(a if w < 0.5 else b)
        out.append(row)
    return out


def prepare(frames75: list, times_s: list, width: int, height: int) -> list:
    """Steps 2-4 for one recorded sign -> T rows of 27 points ((x, y) or None)."""
    sel = [[to_canvas(p, width, height) for p in select_27(f)] for f in frames75]
    return resample_25fps(sel, times_s)


def to_flat_float32(rows: list) -> list:
    """T x 27 points -> a flat list of T * 27 * 2 numbers in the order the model reads them (frame, point, x then
    y), with NaN for a missing point. Give it to the model with shape [1, T, 27, 2]."""
    flat = []
    for row in rows:
        for p in row:
            if p is None:
                flat.extend((float("nan"), float("nan")))
            else:
                flat.extend((float(p[0]), float(p[1])))
    return flat
