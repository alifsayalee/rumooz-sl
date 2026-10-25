"""Landmark layout, storage and normalisation for Rumooz.

One clip = float array of shape (T, 543, 3) in this fixed order
(MediaPipe Holistic outputs, re-ordered by us):

    [0:33]    pose        33 BlazePose landmarks
    [33:54]   left hand   21 hand landmarks (the SIGNER's left hand)
    [54:75]   right hand  21 hand landmarks (the SIGNER's right hand)
    [75:543]  face        468 face-mesh landmarks (drop iris points if the
                          model returns 478)

Coordinates are MediaPipe's (x, y, z): x and y in [0, 1] image units
(y points DOWN), z is relative depth. Missing landmarks are NaN, never 0.

We store everything and select subsets at training time, so the same files
can feed an OpenHands-style 27-keypoint model, a Kaggle-style 130-keypoint
model, or our own model.

NOTE: Kaggle's ISLR parquet files use a different order (face, left hand,
pose, right hand, by a `type` column). Convert into this layout on import.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

N_POSE, N_HAND, N_FACE = 33, 21, 468
N_LANDMARKS = N_POSE + 2 * N_HAND + N_FACE  # 543

POSE = slice(0, 33)
LHAND = slice(33, 54)
RHAND = slice(54, 75)
FACE = slice(75, 543)
BODY_AND_HANDS = slice(0, 75)

# BlazePose indices we use by name.
P = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_pinky": 17, "r_pinky": 18,
    "l_index": 19, "r_index": 20,
    "l_thumb": 21, "r_thumb": 22,
    "l_hip": 23, "r_hip": 24,
}

# Left/right pairs inside the 33 pose points (used when mirroring).
POSE_MIRROR_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]

# Exact 27-keypoint selection used by OpenHands (AI4Bharat), copied from
# openhands/datasets/pose_transforms.py, preset "mediapipe_holistic_minimal_27"
# (commit b9ccf9e). Indices into pose33 | lhand21 | rhand21, i.e. the first 75 rows
# of this layout: nose, l/r eye, l/r shoulder, l/r elbow, then 10 points per hand
# (wrist, thumb tip, index mcp+tip, middle mcp+tip, ring mcp+tip, pinky mcp+tip).
# Names and graph edges: rumooz_ml/openhands_compat.py. Checked on real PSL video in M1
# (data/qc/m1/*_oh27.png).
OPENHANDS_27: list[int] = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54,
                           58, 59, 62, 63, 66, 67, 70, 71, 74]


def empty_clip(n_frames: int) -> np.ndarray:
    """All-NaN clip of the standard shape."""
    return np.full((n_frames, N_LANDMARKS, 3), np.nan, dtype=np.float32)


def save_clip(path: str | Path, lm: np.ndarray, meta: dict[str, Any] | None = None) -> None:
    """Save one clip as compressed .npz (float16 to keep the dataset small)."""
    if lm.ndim != 3 or lm.shape[1:] != (N_LANDMARKS, 3):
        raise ValueError(f"expected (T, {N_LANDMARKS}, 3), got {lm.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, lm=lm.astype(np.float16), meta=json.dumps(meta or {}))


def load_clip(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        lm = z["lm"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
    return lm, meta


def hand_presence(lm: np.ndarray) -> np.ndarray:
    """(T, 2) bool: is the left / right hand detected in each frame."""
    left = ~np.isnan(lm[:, LHAND, 0]).all(axis=1)
    right = ~np.isnan(lm[:, RHAND, 0]).all(axis=1)
    return np.stack([left, right], axis=1)


def shoulder_frame(lm: np.ndarray) -> tuple[np.ndarray, float]:
    """Clip-level body reference: mean shoulder midpoint (x, y) and median
    shoulder width. Raises if shoulders are never visible."""
    ls = lm[:, P["l_shoulder"], :2]
    rs = lm[:, P["r_shoulder"], :2]
    mid = (ls + rs) / 2.0
    width = np.linalg.norm(ls - rs, axis=1)
    if np.isnan(width).all():
        raise ValueError("shoulders never detected; cannot normalise this clip")
    return np.nanmean(mid, axis=0), float(np.nanmedian(width))


def normalize(lm: np.ndarray) -> np.ndarray:
    """Centre on the mean shoulder midpoint and scale by shoulder width.

    After this, the shoulder midpoint is ~(0, 0) and shoulder width ~1, so
    signers of different sizes and distances from the camera line up.
    z is scaled by the same factor. Returns a new array; NaNs are kept.
    """
    centre, width = shoulder_frame(lm)
    if not np.isfinite(width) or width <= 1e-6:
        raise ValueError("degenerate shoulder width")
    out = lm.astype(np.float32, copy=True)
    out[..., 0] = (out[..., 0] - centre[0]) / width
    out[..., 1] = (out[..., 1] - centre[1]) / width
    out[..., 2] = out[..., 2] / width
    return out
