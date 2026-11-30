"""Landmark-space augmentation (applied on the fly during training).

All functions take a NORMALISED clip (see landmarks.normalize) of shape
(T, 543, 3), keep NaNs as NaNs, and return a new array. Nothing is written
to disk: augmentation happens inside the data loader.

Evidence and caveats (see docs/ml/research/03_papers.md):
- Hamza & Wali 2023 (RGB video models): rotation + translation helped most.
- Hamza & Wali 2025 (landmark images): rotation/translation HURT.
- Both tested on the same person signing twice, so neither could show the
  real benefit (new signers). Judge every augmentation ONLY on the
  new-people test set, and keep the ones that help there.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .landmarks import FACE, LHAND, P, POSE, POSE_MIRROR_PAIRS, RHAND


def _xy_affine(lm: np.ndarray, m: np.ndarray, shift: np.ndarray | None = None) -> np.ndarray:
    out = lm.copy()
    xy = out[..., :2] @ m.T
    if shift is not None:
        xy = xy + shift
    out[..., :2] = xy
    return out


def rotate(lm: np.ndarray, rng: np.random.Generator, max_deg: float = 15.0) -> np.ndarray:
    """Small in-plane rotation (camera tilt)."""
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    return _xy_affine(lm, m)


def scale(lm: np.ndarray, rng: np.random.Generator, lo: float = 0.85, hi: float = 1.15) -> np.ndarray:
    """Uniform zoom in/out (signer closer to / further from the camera)."""
    s = rng.uniform(lo, hi)
    out = lm.copy()
    out[..., :3] *= s
    return out


def shear(lm: np.ndarray, rng: np.random.Generator, max_shear: float = 0.15) -> np.ndarray:
    """Horizontal shear (slightly off-angle camera)."""
    s = rng.uniform(-max_shear, max_shear)
    m = np.array([[1.0, s], [0.0, 1.0]], dtype=np.float32)
    return _xy_affine(lm, m)


def translate(lm: np.ndarray, rng: np.random.Generator, max_shift: float = 0.1) -> np.ndarray:
    """Small whole-body shift (signer not centred)."""
    shift = rng.uniform(-max_shift, max_shift, size=2).astype(np.float32)
    return _xy_affine(lm, np.eye(2, dtype=np.float32), shift)


def jitter(lm: np.ndarray, rng: np.random.Generator, sigma: float = 0.01) -> np.ndarray:
    """Gaussian noise on every coordinate (phone-camera tracking noise)."""
    return lm + rng.normal(0.0, sigma, size=lm.shape).astype(np.float32)


def mirror(lm: np.ndarray) -> np.ndarray:
    """Left-right flip: x -> -x, swap the two hand blocks and pose L/R pairs.

    Simulates left-handed signers. Face points are x-flipped but NOT
    re-indexed (approximation; the face is roughly symmetric).
    CAUTION: some signs carry meaning in direction. Keep mirroring
    probability modest and exclude direction-sensitive glosses if found.
    """
    out = lm.copy()
    out[..., 0] = -out[..., 0]
    left = out[:, LHAND].copy()
    out[:, LHAND] = out[:, RHAND]
    out[:, RHAND] = left
    pose = out[:, POSE]
    for a, b in POSE_MIRROR_PAIRS:
        tmp = pose[:, a].copy()
        pose[:, a] = pose[:, b]
        pose[:, b] = tmp
    out[:, POSE] = pose
    return out


def limb_length(lm: np.ndarray, rng: np.random.Generator, lo: float = 0.9, hi: float = 1.1) -> np.ndarray:
    """Change upper-arm and forearm lengths per side ("a different body").

    Elbow moves along shoulder->elbow, wrist along elbow->wrist; the hand
    (hand block + pose hand points) moves with the wrist.
    """
    out = lm.copy()
    sides = [
        ("l", LHAND, (P["l_pinky"], P["l_index"], P["l_thumb"])),
        ("r", RHAND, (P["r_pinky"], P["r_index"], P["r_thumb"])),
    ]
    for side, hand, extra in sides:
        s, e, w = P[f"{side}_shoulder"], P[f"{side}_elbow"], P[f"{side}_wrist"]
        a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
        S, E, W = lm[:, s, :2], lm[:, e, :2], lm[:, w, :2]
        # If a parent joint is missing, leave that frame unchanged.
        new_e = S + a * (E - S)
        new_e = np.where(np.isnan(new_e), E, new_e)
        new_w = new_e + b * (W - E)
        new_w = np.where(np.isnan(new_w), W, new_w)
        shift = new_w - W  # (T, 2)
        shift = np.where(np.isnan(shift), 0.0, shift)
        out[:, e, :2] = new_e
        out[:, w, :2] = new_w
        out[:, hand, :2] = lm[:, hand, :2] + shift[:, None, :]
        for k in extra:
            out[:, k, :2] = lm[:, k, :2] + shift
    return out


def time_warp(lm: np.ndarray, rng: np.random.Generator, lo: float = 0.8, hi: float = 1.25) -> np.ndarray:
    """Play the sign faster or slower by linear resampling.

    factor > 1 = faster (fewer frames). Frames that were missing in the
    original stay missing at the nearest resampled position.
    """
    t = lm.shape[0]
    factor = rng.uniform(lo, hi)
    n_new = max(2, int(round(t / factor)))
    src = np.linspace(0, t - 1, n_new)
    out = np.full((n_new,) + lm.shape[1:], np.nan, dtype=np.float32)
    flat_in = lm.reshape(t, -1)
    flat_out = out.reshape(n_new, -1)
    frames = np.arange(t)
    for j in range(flat_in.shape[1]):
        col = flat_in[:, j]
        ok = ~np.isnan(col)
        if ok.sum() >= 2:
            flat_out[:, j] = np.interp(src, frames[ok], col[ok])
        elif ok.sum() == 1:
            flat_out[:, j] = col[ok][0]
    nearest_missing = np.isnan(flat_in)[np.rint(src).astype(int)]
    flat_out[nearest_missing] = np.nan
    return out


def temporal_crop(lm: np.ndarray, rng: np.random.Generator, min_keep: float = 0.85) -> np.ndarray:
    """Keep a random contiguous chunk (imperfect start/end of a sign)."""
    t = lm.shape[0]
    keep = max(2, int(round(t * rng.uniform(min_keep, 1.0))))
    start = int(rng.integers(0, t - keep + 1))
    return lm[start:start + keep].copy()


def drop_hands(lm: np.ndarray, rng: np.random.Generator, p: float = 0.05) -> np.ndarray:
    """Randomly lose a hand in some frames (motion blur, MediaPipe misses)."""
    out = lm.copy()
    t = lm.shape[0]
    for hand in (LHAND, RHAND):
        mask = rng.random(t) < p
        out[mask, hand] = np.nan
    return out


def drop_face(lm: np.ndarray) -> np.ndarray:
    """Remove face points (for hand/body-only models)."""
    out = lm.copy()
    out[:, FACE] = np.nan
    return out


@dataclass
class AugmentConfig:
    """Probability of applying each augmentation to one sample."""
    p_rotate: float = 0.5
    p_scale: float = 0.5
    p_shear: float = 0.3
    p_translate: float = 0.3
    p_jitter: float = 0.5
    p_mirror: float = 0.2
    p_limb: float = 0.5
    p_time_warp: float = 0.5
    p_crop: float = 0.3
    p_drop_hands: float = 0.3
    kwargs: dict = field(default_factory=dict)  # per-function overrides


def random_augment(lm: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig | None = None) -> np.ndarray:
    """Apply a random subset of augmentations (spatial first, then temporal)."""
    cfg = cfg or AugmentConfig()
    kw = cfg.kwargs
    out = lm
    if rng.random() < cfg.p_mirror:
        out = mirror(out)
    if rng.random() < cfg.p_limb:
        out = limb_length(out, rng, **kw.get("limb_length", {}))
    if rng.random() < cfg.p_rotate:
        out = rotate(out, rng, **kw.get("rotate", {}))
    if rng.random() < cfg.p_scale:
        out = scale(out, rng, **kw.get("scale", {}))
    if rng.random() < cfg.p_shear:
        out = shear(out, rng, **kw.get("shear", {}))
    if rng.random() < cfg.p_translate:
        out = translate(out, rng, **kw.get("translate", {}))
    if rng.random() < cfg.p_time_warp:
        out = time_warp(out, rng, **kw.get("time_warp", {}))
    if rng.random() < cfg.p_crop:
        out = temporal_crop(out, rng, **kw.get("temporal_crop", {}))
    if rng.random() < cfg.p_drop_hands:
        out = drop_hands(out, rng, **kw.get("drop_hands", {}))
    if rng.random() < cfg.p_jitter:
        out = jitter(out, rng, **kw.get("jitter", {}))
    return out
