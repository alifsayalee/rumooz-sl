"""M5 augmentations on the model input: normalised OpenHands 27-point clips (2, T, 27) (all opt-in).

They run in `train.augment` BEFORE the M3 augmentations (time stretch, shear, rotation, scale), and only when
switched on in TrainConfig (every probability / std defaults to 0, and then not a single random number is
drawn, so M3 / M4 runs are unchanged). Randomness comes from numpy's global generator, seeded per run by
`train.seed_everything`, like the M3 augmentations.

Missing points: after `dataset.prepare_clip` with `LoaderConfig.missing_xy = (mx, my)`, every missing point sits
exactly at (mx, my). The functions here find missing points by that exact value and write new missing points
(dropped hands, cropped hands) with the same value, so an augmented gap is indistinguishable from a real one:
the later M3 transforms (shear / rotation / scale) move both alike. Geometric changes (mirror, stretch,
jitter) never touch missing points.

27-point layout (rumooz_ml.openhands_compat.OPENHANDS_27_NAMES):
    0 nose, 1 left eye, 2 right eye, 3 left shoulder, 4 right shoulder, 5 left elbow, 6 right elbow,
    7 left wrist (hand), 8-16 left hand, 17 right wrist (hand), 18-26 right hand.
Coordinates are centred on the shoulders and scaled to unit mean shoulder width; image y points DOWN, so
"below" = larger y (hands at rest sit about +2.5 to +3 below the shoulders).
"""
from __future__ import annotations

import numpy as np

NOSE, L_EYE, R_EYE, L_SH, R_SH, L_EL, R_EL = range(7)
L_HAND = list(range(7, 17))   # 7 = left wrist
R_HAND = list(range(17, 27))  # 17 = right wrist
L_WR, R_WR = 7, 17
HEAD = [NOSE, L_EYE, R_EYE]
# left <-> right permutation of the 27 points (mirror)
MIRROR_PERM = [0, 2, 1, 4, 3, 6, 5] + R_HAND + L_HAND


def missing_mask(x, spot) -> "np.ndarray":
    """(T, 27) bool: points exactly at the missing spot (mx, my)."""
    mx, my = float(spot[0]), float(spot[1])
    return (x[0] == mx) & (x[1] == my)


def _set_missing(x, mask, spot):
    x[0][mask] = float(spot[0])
    x[1][mask] = float(spot[1])
    return x


def mirror(x, spot):
    """Signer's left <-> right: swap the left/right points (eyes, shoulders, elbows, hands) and flip x (x -> -x
    about the shoulder centre). Missing points stay at the missing spot."""
    miss = missing_mask(x, spot)
    y = x[:, :, MIRROR_PERM].clone()
    m = miss[:, MIRROR_PERM]
    y[0] = -y[0]
    return _set_missing(y, m, spot)


def hand_dropout(x, spot, both_p: float = 0.3, frac=(0.1, 0.6)):
    """One stretch of frames (length U(frac) x T, at least 1 frame, random start) in which one hand (random side)
    or, with probability `both_p`, both hands are missing."""
    t = x.shape[1]
    sides = [L_HAND, R_HAND] if np.random.uniform() < both_p else [[L_HAND, R_HAND][np.random.randint(2)]]
    n = int(np.clip(round(np.random.uniform(frac[0], frac[1]) * t), 1, t))
    s = np.random.randint(0, t - n + 1)
    mask = missing_mask(x, spot).clone()
    for h in sides:
        mask[s:s + n, h[0]:h[-1] + 1] = True
    return _set_missing(x.clone(), mask, spot)


def bottom_crop(x, spot, y_range=(0.8, 2.2), pose: bool = False):
    """Imitate a camera that frames the signer from above: a horizontal line y0 ~ U(y_range) (shoulder widths
    below the shoulder centre, fixed for the clip); in every frame where any point of a hand lies below it, that
    whole hand is missing (MediaPipe detects a hand all-or-nothing). `pose=True` also drops pose points (elbows,
    ...) below the line; by default they stay (BlazePose keeps estimating them outside the frame)."""
    y0 = float(np.random.uniform(y_range[0], y_range[1]))
    miss = missing_mask(x, spot)
    below = (x[1] > y0) & ~miss
    mask = miss.clone()
    for h in (L_HAND, R_HAND):
        gone = below[:, h[0]:h[-1] + 1].any(dim=1)
        mask[gone, h[0]:h[-1] + 1] = True
    if pose:
        mask[:, :7] |= below[:, :7]
    return _set_missing(x.clone(), mask, spot)


def body_stretch(x, spot, std: float = 0.1):
    """Different body proportions at the same shoulder width (the normalisation unit stays exact):
    head size f_head (about the shoulder centre of the frame), upper arm f_up (shoulder -> elbow), forearm
    f_fore (elbow -> wrist) and hand size f_hand (about the wrist), each ~ N(1, std) clipped to 1 +- 3 std,
    the same for both sides. Points downstream of a changed segment move with it (rigidly). Missing points,
    and frames where a segment's anchor is missing, are left as they are."""
    import torch

    f_head, f_up, f_fore, f_hand = (float(np.clip(np.random.normal(1.0, std), 1 - 3 * std, 1 + 3 * std))
                                    for _ in range(4))
    miss = missing_mask(x, spot)
    ok = ~miss
    p = x.permute(1, 2, 0).clone()  # (T, 27, 2)
    out = p.clone()
    sh_ok = ok[:, L_SH] & ok[:, R_SH]
    mid = (p[:, L_SH] + p[:, R_SH]) / 2
    for i in HEAD:
        m = sh_ok & ok[:, i]
        out[m, i] = mid[m] + (p[m, i] - mid[m]) * f_head
    for sh, el, hand in ((L_SH, L_EL, L_HAND), (R_SH, R_EL, R_HAND)):
        wr = hand[0]
        m_el = ok[:, sh] & ok[:, el]
        out[m_el, el] = p[m_el, sh] + (p[m_el, el] - p[m_el, sh]) * f_up
        m_wr = ok[:, wr]
        new_wr = p[:, wr].clone()
        a = m_wr & m_el                                   # elbow known: rebuild the forearm from the new elbow
        new_wr[a] = out[a, el] + (p[a, wr] - p[a, el]) * f_fore
        b = m_wr & ~m_el & ok[:, sh]                      # no elbow: scale shoulder -> wrist by f_up * f_fore
        new_wr[b] = p[b, sh] + (p[b, wr] - p[b, sh]) * (f_up * f_fore)
        moved = a | b
        out[moved, wr] = new_wr[moved]
        for j in hand[1:]:
            m = moved & ok[:, j]
            out[m, j] = new_wr[m] + (p[m, j] - p[m, wr]) * f_hand
    y = out.permute(2, 0, 1).contiguous().to(x.dtype)
    return _set_missing(y, miss, spot)


def jitter(x, spot, std: float = 0.01):
    """Independent Gaussian noise N(0, std) on every present coordinate (shoulder-width units)."""
    import torch

    miss = missing_mask(x, spot)
    noise = torch.from_numpy(np.random.normal(0.0, std, size=tuple(x.shape)).astype(np.float32)).to(x.dtype)
    y = x + noise
    return _set_missing(y, miss, spot)


def frame_drop(x, max_frac: float = 0.2):
    """Drop each frame with probability r ~ U(0, max_frac) (keeps the order; at least 2 frames stay)."""
    t = x.shape[1]
    r = float(np.random.uniform(0.0, max_frac))
    keep = np.random.uniform(size=t) >= r
    if keep.sum() < 2:
        return x
    import torch

    return x[:, torch.from_numpy(np.flatnonzero(keep))]


def enabled(cfg) -> bool:
    """True if any M5 augmentation is switched on in this TrainConfig."""
    return any(float(getattr(cfg, k, 0) or 0) > 0 for k in
               ("mirror_p", "stretch_p", "bottom_crop_p", "hand_drop_p", "jitter_std", "frame_drop_p"))


def apply(x, cfg):
    """All enabled M5 augmentations in a fixed order: mirror, body stretch, bottom crop, hand dropout,
    jitter, frame dropping. Each fires with its own probability (jitter: always when jitter_std > 0)."""
    spot = cfg.aug_missing_xy
    if spot is None:
        raise ValueError("M5 augmentations need the missing-point spot: set loader.missing_xy (train_grid copies "
                         "it to train.aug_missing_xy)")
    if cfg.mirror_p > 0 and np.random.uniform() < cfg.mirror_p:
        x = mirror(x, spot)
    if cfg.stretch_p > 0 and np.random.uniform() < cfg.stretch_p:
        x = body_stretch(x, spot, cfg.stretch_std)
    if cfg.bottom_crop_p > 0 and np.random.uniform() < cfg.bottom_crop_p:
        x = bottom_crop(x, spot, tuple(cfg.bottom_crop_y), cfg.bottom_crop_pose)
    if cfg.hand_drop_p > 0 and np.random.uniform() < cfg.hand_drop_p:
        x = hand_dropout(x, spot, cfg.hand_drop_both_p, tuple(cfg.hand_drop_frac))
    if cfg.jitter_std > 0:
        x = jitter(x, spot, cfg.jitter_std)
    if cfg.frame_drop_p > 0 and np.random.uniform() < cfg.frame_drop_p:
        x = frame_drop(x, cfg.frame_drop_max)
    return x
