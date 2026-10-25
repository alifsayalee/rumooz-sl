"""Robust reading / writing of landmark .npz files (v2 extras, atomic writes, validation).

`rumooz_ml.landmarks.save_clip` / `load_clip` define the base format (`lm` float16
(T, 543, 3) + `meta` JSON string). Format v2 (scripts/extract_landmarks_v2.py) keeps
both keys unchanged and may add OPTIONAL per-frame arrays:

    vis   float16 (T, 33)  BlazePose visibility per pose landmark, NaN when no pose
    t_ms  float64 (T,)     frame timestamp from OpenCV CAP_PROP_POS_MSEC
    luma  uint8   (T,)     mean grey level of the frame (0-255), for fade / dark-frame trimming

Old files have none of them, so every loader must treat them as optional
(`load_extras` simply leaves missing keys out).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .landmarks import N_LANDMARKS

FORMAT_VERSION = 2
OPTIONAL_KEYS = ("vis", "t_ms", "luma")
_DTYPES = {"vis": np.float16, "t_ms": np.float64, "luma": np.uint8}
_TRAILING = {"vis": (33,), "t_ms": (), "luma": ()}


def atomic_savez(path: str | Path, **arrays: Any) -> None:
    """np.savez_compressed to `<path>.tmp`, then os.replace: a crash never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:  # file object: numpy does not append ".npz"
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_clip_v2(path: str | Path, lm: np.ndarray, meta: dict[str, Any] | None = None,
                 vis: np.ndarray | None = None, t_ms: np.ndarray | None = None,
                 luma: np.ndarray | None = None) -> None:
    """Same `lm` / `meta` as landmarks.save_clip plus optional v2 arrays; atomic write."""
    if lm.ndim != 3 or lm.shape[1:] != (N_LANDMARKS, 3):
        raise ValueError(f"expected (T, {N_LANDMARKS}, 3), got {lm.shape}")
    T = lm.shape[0]
    meta = dict(meta or {})
    meta.setdefault("format_version", FORMAT_VERSION)
    arrays: dict[str, Any] = {"lm": lm.astype(np.float16), "meta": json.dumps(meta)}
    for key, arr in (("vis", vis), ("t_ms", t_ms), ("luma", luma)):
        if arr is None:
            continue
        arr = np.asarray(arr)
        if arr.shape != (T, *_TRAILING[key]):
            raise ValueError(f"{key}: expected shape {(T, *_TRAILING[key])}, got {arr.shape}")
        if key == "luma":
            arr = np.clip(np.round(arr), 0, 255)
        arrays[key] = arr.astype(_DTYPES[key])
    atomic_savez(path, **arrays)


def load_extras(path: str | Path) -> dict[str, np.ndarray]:
    """The optional v2 arrays present in the file (empty dict for old files)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in OPTIONAL_KEYS if k in z.files}


def validate_clip(path: str | Path) -> str | None:
    """None if `path` is a complete, readable landmark file, else a short reason.

    Checks: loads with np.load, `lm` is float16 (T, 543, 3), `meta` parses as JSON and
    its n_frames (if present) equals T, and any v2 array has the right shape and dtype.
    Used on resume instead of a bare exists() check.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            if "lm" not in z.files or "meta" not in z.files:
                return f"missing keys (have {z.files})"
            lm = z["lm"]
            if lm.dtype != np.float16 or lm.ndim != 3 or lm.shape[1:] != (N_LANDMARKS, 3):
                return f"bad lm {lm.dtype} {lm.shape}"
            meta = json.loads(str(z["meta"]))
            T = lm.shape[0]
            if "n_frames" in meta and int(meta["n_frames"]) != T:
                return f"meta n_frames {meta['n_frames']} != {T}"
            for k in OPTIONAL_KEYS:
                if k in z.files:
                    a = z[k]
                    if a.shape != (T, *_TRAILING[k]) or a.dtype != _DTYPES[k]:
                        return f"bad {k} {a.dtype} {a.shape}"
    except Exception as exc:  # noqa: BLE001  (truncated zip, bad JSON, ...)
        return f"unreadable: {exc!r}"
    return None


def video_luma(video_path: str | Path, size: tuple[int, int] = (160, 90)) -> np.ndarray:
    """Mean grey level (0-255) of every frame, computed on a downscaled copy. Needs opencv."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    out = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out.append(cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY).mean())
    finally:
        cap.release()
    return np.asarray(out, dtype=np.float32)
