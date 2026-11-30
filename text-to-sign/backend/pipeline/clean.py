"""
Step 2 of the pipeline: raw landmarks -> clean, single-repetition motion at 30 fps.

What it does (in order):
  1. trims the fade-in / fade-out frames (dark frames at the start and end)
  2. fills short gaps where a hand was not detected (linear interpolation)
  3. smooths jitter (gaussian filter over time, NaN-aware)
  4. finds the two repetitions of the sign (each dictionary video shows it twice)
     using how far the wrists move away from their rest position, and keeps the
     repetition with the fewest missing hand frames
  5. resamples everything to config.CLIP_FPS (30 fps)

Usable on its own for debugging:
    python backend/pipeline/clean.py data/landmarks/101-english-alphabet/134-a_v1.npz
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

LEFT, RIGHT = 0, 1


# --------------------------------------------------------------------------- basic signal tools
def fill_gaps(x, max_gap):
    """Linear interpolation along axis 0 over NaN runs of length <= max_gap (interior only)."""
    x = x.copy()
    flat = x.reshape(len(x), -1)
    valid = ~np.isnan(flat[:, 0])
    idx = np.where(valid)[0]
    if len(idx) < 2:
        return x
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            w = (np.arange(a + 1, b) - a) / (b - a)
            flat[a + 1:b] = flat[a] * (1 - w[:, None]) + flat[b] * w[:, None]
    return flat.reshape(x.shape)


def smooth(x, sigma):
    """NaN-aware gaussian smoothing along axis 0 (sigma in frames)."""
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    flat = x.reshape(len(x), -1)
    valid = ~np.isnan(flat)
    num = np.zeros_like(flat, dtype=np.float64)
    den = np.zeros_like(flat, dtype=np.float64)
    vals = np.where(valid, flat, 0.0)
    for i, w in enumerate(k):
        s = i - r
        lo, hi = max(0, -s), min(len(flat), len(flat) - s)
        num[lo:hi] += w * vals[lo + s:hi + s]
        den[lo:hi] += w * valid[lo + s:hi + s]
    out = np.where(valid, num / np.maximum(den, 1e-9), np.nan)
    return out.reshape(x.shape).astype(np.float32)


def resample(x, t_src, t_dst):
    """Linear resampling along axis 0; NaNs stay NaN where either neighbour is NaN."""
    flat = x.reshape(len(x), -1).astype(np.float64)
    j = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 2)
    w = ((t_dst - t_src[j]) / (t_src[j + 1] - t_src[j]))[:, None]
    w = np.clip(w, 0, 1)
    out = flat[j] * (1 - w) + flat[j + 1] * w
    return out.reshape((len(t_dst),) + x.shape[1:]).astype(np.float32)


def segments(mask):
    """[(start, end_exclusive), ...] of True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# --------------------------------------------------------------------------- main cleaning
def clean(raw, log=print):
    fps = float(raw["fps_src"]) / int(raw["stride"])
    n = len(raw["frame"])
    t = np.asarray(raw["frame"], np.float64) / float(raw["fps_src"])
    W, H = (int(v) for v in raw["size"])

    pose_img = raw["pose_img"].astype(np.float32)
    pose_world = raw["pose_world"].astype(np.float32)
    hands_img = raw["hands_img"].astype(np.float32)
    hands_world = raw["hands_world"].astype(np.float32)
    face_blend = raw["face_blend"].astype(np.float32)
    face_matrix = raw["face_matrix"].astype(np.float32)

    # 1. fade trim ---------------------------------------------------------
    b = raw["brightness"]
    bright = b >= config.FADE_BRIGHTNESS_RATIO * np.median(b)
    s0 = int(np.argmax(bright))
    s1 = n - int(np.argmax(bright[::-1]))
    keep = slice(s0, s1)

    # 2-3. gap fill + smooth --------------------------------------------------
    max_gap = int(round(config.MAX_GAP_FILL_S * fps))
    sigma = config.SMOOTH_SIGMA_S * fps
    pose_img = smooth(fill_gaps(pose_img, max_gap), sigma)
    pose_world = smooth(fill_gaps(pose_world, max_gap), sigma)
    for s in (LEFT, RIGHT):
        hands_img[:, s] = smooth(fill_gaps(hands_img[:, s], max_gap), sigma)
        hands_world[:, s] = smooth(fill_gaps(hands_world[:, s], max_gap), sigma)
    if face_blend.shape[1]:
        face_blend = smooth(fill_gaps(face_blend, max_gap), sigma)

    # 4. find repetitions ------------------------------------------------------
    px = pose_img[..., :2] * (W, H)                          # pixels
    shoulder = np.nanmedian(np.linalg.norm(px[:, 11] - px[:, 12], axis=1))
    wrists = px[:, [15, 16]]                                   # (n, 2, 2)
    idx = np.arange(n)
    inner = idx[keep]
    edge = max(3, int(0.12 * len(inner)))
    rest_frames = np.concatenate([inner[:edge], inner[-edge:]])
    rest = np.nanmedian(wrists[rest_frames], axis=0)          # (2, 2)
    dist = np.linalg.norm(wrists - rest, axis=2)
    act = np.where(np.isnan(dist).all(axis=1), 0.0, np.nan_to_num(dist, nan=-1.0).max(axis=1)) / shoulder
    act = np.clip(act, 0, None)
    act[: s0] = 0
    act[s1:] = 0
    # signing = hands far from rest. Between the two repetitions the (often out-of-frame) wrists
    # are tracked poorly, so use a relative threshold that sits above that noise.
    thr = max(0.25, 0.7 * act.max())
    segs = [sg for sg in segments(act > thr)]
    # merge segments separated by short pauses, drop tiny blips
    merged = []
    for a, e in segs:
        if merged and a - merged[-1][1] < 0.3 * fps:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((a, e))
    merged = [(a, e) for a, e in merged if e - a >= 0.25 * fps]
    if not merged:
        merged = [(s0, s1)]
        log("    ! no clear signing movement found - using whole video")

    # pick the repetition with the most hand coverage (ties -> first)
    have_hand = ~np.isnan(hands_img[:, :, 0, 0])            # (n, 2)
    used_sides = have_hand[s0:s1].mean(axis=0) > 0.1
    def coverage(seg):
        a, e = seg
        return have_hand[a:e][:, used_sides].mean() if used_sides.any() else 0.0
    scores = [coverage(sg) for sg in merged]
    best = int(np.argmax(np.round(scores, 2)))
    a, e = merged[best]

    # include the movement from rest to the sign and back (stop halfway to the other rep)
    lo = merged[best - 1][1] if best > 0 else s0
    hi = merged[best + 1][0] if best + 1 < len(merged) else s1
    lead = int(0.6 * fps)
    start = max((lo + a) // 2 if best > 0 else lo, a - lead)
    end = min((e + hi) // 2 if best + 1 < len(merged) else hi, e + lead)
    log(f"    reps found: {len(merged)}  -> using #{best + 1} (hand coverage {scores[best]:.0%}), "
        f"frames {start}-{end} (active {a}-{e})")

    # 5. crop + resample to clip fps ------------------------------------------------------
    sl = slice(start, end)
    t_crop = t[sl] - t[start]
    t_dst = np.arange(0, t_crop[-1] + 1e-6, 1.0 / config.CLIP_FPS)
    out = {
        "fps": config.CLIP_FPS,
        "pose_world": resample(pose_world[sl], t_crop, t_dst),
        "pose_img": resample(pose_img[sl], t_crop, t_dst),
        "hands_world": resample(hands_world[sl], t_crop, t_dst),
        "hands_img": resample(hands_img[sl], t_crop, t_dst),
        "face_blend": resample(face_blend[sl], t_crop, t_dst) if face_blend.shape[1] else face_blend[:0],
        "face_matrix": resample(face_matrix[sl], t_crop, t_dst),
        "blend_names": list(raw["blend_names"]),
        "active": [int(round((t[a] - t[start]) * config.CLIP_FPS)),
                   int(round((t[min(e, n - 1)] - t[start]) * config.CLIP_FPS))],
        "source_range_s": [round(float(t[start]), 3), round(float(t[end - 1]), 3)],
        "reps_found": len(merged),
        "hand_coverage": float(scores[best]),
        "activity": act,  # for debugging plots
    }
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        c = clean(dict(np.load(p)))
        print(f"    -> {len(c['pose_world'])} frames @ {c['fps']} fps, active {c['active']}")
