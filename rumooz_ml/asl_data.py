"""Google "Isolated Sign Language Recognition" (GISLR, Kaggle competition `asl-signs`) -> our landmark layout.

Source: 94,477 sequences of 250 ASL signs by 21 Deaf signers, MediaPipe Holistic landmarks, licence CC BY 4.0
(Google / Deaf Professional Arts Network). One parquet per sequence with columns
`frame, row_id, type, landmark_index, x, y, z`; `type` is one of face (468), left_hand (21), pose (33),
right_hand (21), `landmark_index` counts within the type, missing points are NaN (a whole hand is NaN in the
frames where it was not detected). `train.csv`: path, participant_id, sequence_id, sign.

Our layout (rumooz_ml/landmarks.py): (T, 543, 3) = pose 33 | left hand 21 | right hand 21 | face 468, NaN =
missing. The GISLR order (face, left_hand, pose, right_hand) is mapped by `type` + `landmark_index`, never by
row position (`gislr_to_lm`).

Two decisions, both measured on the data (scripts/asl_check_convention.py on 213 sequences, about 10 per signer;
results/m4_asl_convention.json; docs/ml/M4_asl_pretraining.md):

* Left / right. MediaPipe names pose and hand points after the body it sees, so a mirrored (selfie-preview)
  recording turns the signer's dominant right hand into "left_hand". Geometry cannot reveal a mirror (in a
  mirrored image the "left shoulder" is still on the image right: l_shoulder x > r_shoulder x in 100% of frames
  in GISLR, PSL, HFAD and INCLUDE alike), only handedness can. PSL / HFAD signers are right-dominant with the
  dominant hand labelled right_hand (89-90% of clips). GISLR signers are almost all clearly one-handed in the
  labels, but 8 of the 21 have the dominant hand labelled left_hand (left-handed or recorded mirrored; 38% is far
  more than the share of left-handers, so probably mostly mirrored recordings; the two cannot be told apart).
  So the data is NOT mirrored as a whole (`MIRROR = False`); instead the pretraining canonicalises handedness per
  signer (scripts/asl_pretrain.py --mirror signer): all sequences of a signer whose sequences are mostly
  left-dominant go through `mirror_lm`, so every signer looks like PSL (dominant hand = right_hand).
* Aspect (`GISLR_FRAME`). GISLR gives no frame size. x / y are fractions of the frame width / height, so the
  frame shape shows up as an anisotropy of body proportions. The ratio shoulder width (x units) / eye-to-shoulder
  height (y units), times the known W/H, is 1.50 on PSL (1280x720), 1.47 on HFAD (640x480) and 1.46 on INCLUDE
  (1920x1080): a stable body constant. On GISLR the raw ratio is 2.06 (IQR 1.97-2.17), i.e. W/H = 1.47 / 2.06 =
  0.71 (per signer 0.60-0.80): portrait video. We use 3:4 portrait (480x640, W/H 0.75), the nearest standard frame
  shape (9:16 = 0.56 is clearly off; a camera below eye level, as with a phone on a table, lowers the estimate),
  and then `dataset.to_canvas` exactly as for HFAD (pillarbox into the 16:9 canvas).

Frames: GISLR frame numbers are kept as timestamps at `GISLR_FPS` (t_ms = (frame - first) / fps * 1000), so
gaps in the numbering stay gaps, and `dataset.prepare_clip` resamples to 25 fps like every other source.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from .landmarks import LHAND, N_LANDMARKS, POSE_MIRROR_PAIRS, RHAND

# type -> (first row in our layout, number of points)
GISLR_TYPES: dict[str, tuple[int, int]] = {
    "pose": (0, 33),
    "left_hand": (33, 21),
    "right_hand": (54, 21),
    "face": (75, 468),
}
GISLR_FPS = 30.0             # not published; phone capture at ~30 fps (assumption, documented)
# Frame shape used for the canvas step: 3:4 portrait, from the body-proportion check (module docstring).
GISLR_FRAME = (480, 640)     # (width, height)
MIRROR = False               # no global mirror; handedness is canonicalised per signer in scripts/asl_pretrain.py
NUM_SIGNS = 250
NUM_SEQUENCES = 94_477


class GislrFormatError(ValueError):
    pass


def gislr_to_lm(frame, typ, landmark_index, x, y, z) -> tuple[np.ndarray, np.ndarray]:
    """Columns of one GISLR parquet -> (lm (T, 543, 3) float32 with NaN = missing, frames (T,) int).

    T = number of distinct frame numbers (sorted); a point that has no row is NaN. Raises
    GislrFormatError on an unknown type, an out-of-range landmark_index or a duplicated
    (frame, type, landmark_index)."""
    frame = np.asarray(frame).astype(np.int64)
    typ = np.asarray(typ).astype(str)
    li = np.asarray(landmark_index).astype(np.int64)
    frames = np.unique(frame)
    lm = np.full((len(frames), N_LANDMARKS, 3), np.nan, dtype=np.float32)
    if len(frame) == 0:
        return lm, frames
    unknown = set(np.unique(typ)) - set(GISLR_TYPES)
    if unknown:
        raise GislrFormatError(f"unknown landmark type(s) {sorted(unknown)}")
    offset = np.zeros(len(typ), dtype=np.int64)
    size = np.zeros(len(typ), dtype=np.int64)
    for name, (o, n) in GISLR_TYPES.items():
        m = typ == name
        offset[m], size[m] = o, n
    if (li < 0).any() or (li >= size).any():
        bad = np.flatnonzero((li < 0) | (li >= size))[0]
        raise GislrFormatError(f"landmark_index {li[bad]} out of range for type {typ[bad]!r}")
    t = np.searchsorted(frames, frame)
    row = offset + li
    flat = t * N_LANDMARKS + row
    if len(np.unique(flat)) != len(flat):
        raise GislrFormatError("duplicated (frame, type, landmark_index) rows")
    lm[t, row, 0] = np.asarray(x, dtype=np.float32)
    lm[t, row, 1] = np.asarray(y, dtype=np.float32)
    lm[t, row, 2] = np.asarray(z, dtype=np.float32)
    return lm, frames


def read_parquet(path: str | Path, with_face: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """One GISLR parquet -> (lm (T, 543, 3), frames). `with_face=False` skips the 468 face rows on read
    (they stay NaN; training uses only the first 75 points) - about 6x faster."""
    import pyarrow.parquet as pq

    cols = ["frame", "type", "landmark_index", "x", "y", "z"]
    filters = None if with_face else [("type", "!=", "face")]
    tab = pq.read_table(str(path), columns=cols, filters=filters)
    c = {k: tab.column(k).to_numpy(zero_copy_only=False) for k in cols}
    # GISLR writes all 543 rows for every frame (NaN where not detected), so the pose rows alone already
    # give every frame number.
    return gislr_to_lm(c["frame"], c["type"], c["landmark_index"], c["x"], c["y"], c["z"])


def mirror_lm(lm: np.ndarray) -> np.ndarray:
    """Undo a horizontal mirror: x -> 1 - x, left and right hand blocks swapped, pose left/right pairs swapped.
    Face points get x -> 1 - x only (their indices are not swapped; the face is not used for training)."""
    out = np.array(lm, dtype=np.float32, copy=True)
    out[..., 0] = 1.0 - out[..., 0]
    lh, rh = out[:, LHAND].copy(), out[:, RHAND].copy()
    out[:, LHAND], out[:, RHAND] = rh, lh
    for a, b in POSE_MIRROR_PAIRS:
        pa, pb = out[:, a].copy(), out[:, b].copy()
        out[:, a], out[:, b] = pb, pa
    return out


def frames_to_ms(frames: np.ndarray, fps: float = GISLR_FPS) -> np.ndarray:
    f = np.asarray(frames, dtype=np.float64)
    return (f - (f[0] if len(f) else 0.0)) / fps * 1000.0


def prepare_sequence(path: str | Path, cfg=None, mirror: bool = MIRROR, fps: float = GISLR_FPS,
                     frame: tuple[int, int] = GISLR_FRAME):
    """GISLR parquet -> OpenHands tensor (2, T', 27) + stats, through the SAME `dataset.prepare_clip` as PSL /
    HFAD / INCLUDE (canvas step for `frame`, resampling to cfg.target_fps, missing_xy, OpenHands normalisation)."""
    from .dataset import prepare_clip

    lm, frames = read_parquet(path)
    if mirror:
        lm = mirror_lm(lm)
    w, h = frame
    return prepare_clip(lm, fps, w, h, t_ms=frames_to_ms(frames, fps), cfg=cfg)


# ---------------------------------------------------------------------------------------------
# train.csv and splits
# ---------------------------------------------------------------------------------------------

def read_train_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{"path": r["path"], "participant_id": str(r["participant_id"]), "sequence_id": str(r["sequence_id"]),
                 "sign": r["sign"]} for r in csv.DictReader(f)]


def sign_classes(rows: Iterable[dict]) -> list[str]:
    """Class order = sorted sign names (deterministic, independent of the competition's index map)."""
    return sorted({r["sign"] for r in rows})


def signer_split(rows: list[dict], n_val_signers: int = 3, seed: int = 0) -> tuple[list[dict], list[dict], list[str]]:
    """Signer-independent split: `n_val_signers` participants (seeded choice) go to validation, the rest to
    training. Returns (train_rows, val_rows, val_participants)."""
    parts = sorted({r["participant_id"] for r in rows}, key=lambda p: (len(p), p))
    if n_val_signers <= 0 or n_val_signers >= len(parts):
        raise ValueError(f"n_val_signers must be in 1..{len(parts) - 1}")
    rng = np.random.default_rng(seed)
    val = sorted(rng.choice(parts, size=n_val_signers, replace=False).tolist(), key=lambda p: (len(p), p))
    vs = set(val)
    return [r for r in rows if r["participant_id"] not in vs], [r for r in rows if r["participant_id"] in vs], val


def per_signer_counts(rows: Iterable[dict]) -> dict[str, int]:
    c: dict[str, int] = defaultdict(int)
    for r in rows:
        c[r["participant_id"]] += 1
    return dict(c)
