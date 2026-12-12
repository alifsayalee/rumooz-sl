"""
v4 cleaning: like clean_v2 (impossible hand detections removed, gaps filled, smoothed), but the two
repetitions in a dictionary video are found from the PAUSES between them, so the whole sign is kept.

Why: clean.py counts a frame as "signing" only when the hands are >= 70% as far from rest as their
furthest point in the video. Parts of a sign done close to the body fall below that, the sign is
chopped into pieces, and only one piece is kept (21% of videos lost > 1/4 of the sign).

How v4 finds the repetitions:
  1. "at rest" = BOTH wrists dropped to within REST_THR shoulder widths of their lowest usual height
     (arms hanging down, often at / below the bottom edge of the video). Everything else is signing.
     Short dips (< MERGE_GAP_S) are bridged, tiny blips (< MIN_BLOCK_S) ignored -> signing blocks
  2. two or more blocks: the longest pause between blocks separates repetition 1 and 2; each
     repetition runs from its first block's start to its last block's end (pauses inside one
     repetition are kept)
  3. one block (no pause between the repetitions): split where the second part best repeats the
     first part's motion. If the two parts still differ a lot, the whole block is kept and the clip
     is flagged "review" (better shown twice than cut)
  4. the repetition with the best hand tracking is used (as before), plus LEAD_S before / after

Used by build_clips_v4.py. clean.py and clean_v2.py are not changed.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import clean_v2  # noqa: E402
from clean import fill_gaps, resample, segments, smooth  # noqa: E402

LEFT, RIGHT = 0, 1
REST_THR = 0.3          # a wrist higher than this (shoulder widths) above its rest height = signing
MERGE_GAP_S = 0.4       # shorter pauses than this are bridged
MIN_BLOCK_S = 0.4       # shorter signing blocks are ignored
LEAD_S = 0.4            # kept before / after a repetition (hands leaving / returning to rest)
SPLIT_MIN_RATIO = 0.6   # one-block split: shorter part must be >= 60% of the longer
SPLIT_MAX_COST = 0.6    # ... and the two parts must move alike (mean distance in shoulder widths)
GAP_FILL_S = 0.6


def _merge(segs, gap):
    out = []
    for a, e in segs:
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((a, e))
    return out


def _resample_traj(x, m=50):
    t = np.linspace(0, len(x) - 1, m)
    return np.stack([np.interp(t, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])], axis=1)


def _wrist_traj(px, shoulder):
    """Both wrists relative to the shoulder centre, in shoulder widths: (n, 4)."""
    mid = (px[:, 11] + px[:, 12]) / 2
    traj = np.concatenate([(px[:, 15] - mid) / shoulder, (px[:, 16] - mid) / shoulder], axis=1)
    return np.nan_to_num(traj, nan=0.0)


def _split_one_block(traj, act, x, y, fps):
    """Best split frame k of block [x, y) so that [x, k) and [k, y) move alike. Returns (k, cost, ratio)."""
    L = y - x
    best = None
    for k in range(x + int(0.3 * L), x + int(0.7 * L) + 1):
        if k - x < 3 or y - k < 3:
            continue
        c = float(np.mean(np.linalg.norm(_resample_traj(traj[x:k]) - _resample_traj(traj[k:y]), axis=1)))
        c += 0.5 * float(act[k])                       # prefer splitting where the hands are near rest
        if best is None or c < best[1]:
            best = (k, c)
    k, cost = best
    ratio = min(k - x, y - k) / max(k - x, y - k)
    return k, cost, ratio


def find_repetitions(pose_img, size, brightness, fps, log=print):
    """Returns dict with keys s0, s1 (bright part), reps [(a, e), ...], act, flags."""
    n = len(pose_img)
    W, H = size
    bright = brightness >= config.FADE_BRIGHTNESS_RATIO * np.median(brightness)
    s0 = int(np.argmax(bright))
    s1 = n - int(np.argmax(bright[::-1]))
    px = pose_img[..., :2] * (W, H)
    shoulder = np.nanmedian(np.linalg.norm(px[:, 11] - px[:, 12], axis=1))
    wy = px[:, [15, 16], 1]                                       # wrist heights (image y grows down)
    rest_y = np.nanpercentile(wy[s0:s1], 90, axis=0)              # lowest usual height = arms down
    lift = np.nan_to_num((rest_y - wy) / shoulder, nan=0.0)       # missing wrist = out of frame = down
    act = np.clip(lift, 0, None).max(axis=1)                      # how far the higher hand is lifted
    act[:s0] = 0
    act[s1:] = 0
    flags = []
    blocks = [(a, e) for a, e in _merge(segments(act > REST_THR), MERGE_GAP_S * fps) if e - a >= MIN_BLOCK_S * fps]
    if not blocks:
        flags.append("no movement found - whole video used")
        return dict(s0=s0, s1=s1, reps=[(s0, s1)], act=act, flags=flags)
    if len(blocks) >= 2:
        gaps = [blocks[i + 1][0] - blocks[i][1] for i in range(len(blocks) - 1)]
        g = int(np.argmax(gaps))                       # the longest pause separates the repetitions
        reps = [(blocks[0][0], blocks[g][1]), (blocks[g + 1][0], blocks[-1][1])]
        d = [e - a for a, e in reps]
        if min(d) / max(d) < SPLIT_MIN_RATIO:
            # lopsided: usually the long part holds BOTH repetitions (the pause between them was not
            # deep enough) and the short part is a stray movement -> try splitting the long part
            x, y = reps[int(np.argmax(d))]
            traj = _wrist_traj(px, shoulder)
            k, cost, ratio = _split_one_block(traj, act, x, y, fps)
            if ratio >= SPLIT_MIN_RATIO and cost <= SPLIT_MAX_COST:
                reps = [(x, k), (k, y)]
                flags.append(f"uneven parts ({d[0] / fps:.1f}s vs {d[1] / fps:.1f}s) - longer part split by "
                             f"motion (similarity cost {cost:.2f})")
            else:
                flags.append(f"review: repetitions differ in length ({d[0] / fps:.1f}s vs {d[1] / fps:.1f}s)")
    else:
        x, y = blocks[0]
        traj = _wrist_traj(px, shoulder)
        k, cost, ratio = _split_one_block(traj, act, x, y, fps)
        if ratio >= SPLIT_MIN_RATIO and cost <= SPLIT_MAX_COST:
            reps = [(x, k), (k, y)]
            flags.append(f"no pause between repetitions - split by motion (similarity cost {cost:.2f})")
        else:
            reps = [(x, y)]
            flags.append(f"review: could not split the two repetitions (cost {cost:.2f}, length ratio "
                         f"{ratio:.2f}) - both kept")
    return dict(s0=s0, s1=s1, reps=reps, act=act, flags=flags)


def clean(raw, log=print):
    """Same output keys as clean.clean(), plus 'rejected', 'flags', 'rep_ranges_s'."""
    raw, report = clean_v2.reject_bad_hands(raw, log)
    fps = float(raw["fps_src"]) / int(raw["stride"])
    t = np.asarray(raw["frame"], np.float64) / float(raw["fps_src"])
    pose_img = raw["pose_img"].astype(np.float32)
    pose_world = raw["pose_world"].astype(np.float32)
    hands_img = raw["hands_img"].astype(np.float32)
    hands_world = raw["hands_world"].astype(np.float32)
    face_blend = raw["face_blend"].astype(np.float32)
    face_matrix = raw["face_matrix"].astype(np.float32)

    max_gap = int(round(GAP_FILL_S * fps))
    sigma = config.SMOOTH_SIGMA_S * fps
    pose_img = smooth(fill_gaps(pose_img, max_gap), sigma)
    pose_world = smooth(fill_gaps(pose_world, max_gap), sigma)
    for s in (LEFT, RIGHT):
        hands_img[:, s] = smooth(fill_gaps(hands_img[:, s], max_gap), sigma)
        hands_world[:, s] = smooth(fill_gaps(hands_world[:, s], max_gap), sigma)
    if face_blend.shape[1]:
        face_blend = smooth(fill_gaps(face_blend, max_gap), sigma)

    # repetitions from pauses (on a more strongly smoothed copy, so jitter does not split blocks)
    seg = find_repetitions(smooth(pose_img.copy(), 2.0), raw["size"], raw["brightness"], fps, log)
    s0, s1, reps = seg["s0"], seg["s1"], seg["reps"]
    have_hand = ~np.isnan(hands_img[:, :, 0, 0])
    used = have_hand[s0:s1].mean(axis=0) > 0.1
    scores = [have_hand[a:e][:, used].mean() if used.any() else 0.0 for a, e in reps]
    best = int(np.argmax(np.round(scores, 2)))
    if any(f.startswith("review: repetitions differ") for f in seg["flags"]):
        best = int(np.argmax([e - a for a, e in reps]))    # lopsided: the shorter one is likely partial
    a, e = reps[best]
    lead = int(round(LEAD_S * fps))
    lo = (reps[best - 1][1] + a) // 2 if best > 0 else s0
    hi = (e + reps[best + 1][0]) // 2 if best + 1 < len(reps) else s1
    start, end = max(lo, a - lead), min(hi, e + lead)
    end = max(end, start + 2)
    log(f"    reps found: {len(reps)} -> using #{best + 1} (hand coverage {scores[best]:.0%}), "
        f"{t[a]:.2f}-{t[min(e, len(t) - 1)]:.2f}s" + (f"  [{'; '.join(seg['flags'])}]" if seg["flags"] else ""))

    sl = slice(start, end)
    t_crop = t[sl] - t[start]
    t_dst = np.arange(0, t_crop[-1] + 1e-6, 1.0 / config.CLIP_FPS)
    return {
        "fps": config.CLIP_FPS,
        "pose_world": resample(pose_world[sl], t_crop, t_dst),
        "pose_img": resample(pose_img[sl], t_crop, t_dst),
        "hands_world": resample(hands_world[sl], t_crop, t_dst),
        "hands_img": resample(hands_img[sl], t_crop, t_dst),
        "face_blend": resample(face_blend[sl], t_crop, t_dst) if face_blend.shape[1] else face_blend[:0],
        "face_matrix": resample(face_matrix[sl], t_crop, t_dst),
        "blend_names": list(raw["blend_names"]),
        # clamped to the clip: when two repetitions touch (split by motion) the sign ends on the last
        # kept frame, and rounding could put "active" past the end (defect D-09, Dec 2026)
        "active": [min(int(round((t[a] - t[start]) * config.CLIP_FPS)), len(t_dst) - 2),
                   min(int(round((t[min(e, len(t) - 1)] - t[start]) * config.CLIP_FPS)), len(t_dst) - 1)],
        "source_range_s": [round(float(t[start]), 3), round(float(t[end - 1]), 3)],
        "rep_ranges_s": [[round(float(t[x]), 2), round(float(t[min(y, len(t) - 1)]), 2)] for x, y in reps],
        "reps_found": len(reps),
        "hand_coverage": float(scores[best]),
        "flags": seg["flags"],
        "rejected": report,
        "activity": seg["act"],
    }
