"""
Cleaning for HFAD videos. Same steps as clean_v4, except the repetition logic.

Why a separate cleaner: psl.org.pk videos show every sign TWICE, and clean_v4 looks for two
repetitions and keeps one. HFAD videos show the sign ONCE (about 2 s). Run through clean_v4, every
HFAD video is flagged "review: could not split the two repetitions", and a sign whose two halves
move alike (out-and-back, tap-tap) would be cut in half.

What this does instead:
  1. bad hand detections removed, gaps filled, smoothing     (clean_v2 / clean.py, unchanged)
  2. "signing" = a wrist lifted more than REST_THR shoulder widths above its rest height (as v4);
     short dips bridged, tiny blips ignored -> signing blocks
  3. the sign = first block start .. last block end (pauses INSIDE the sign are kept), + LEAD_S
  4. flags only for things worth a look: no movement, poor hand tracking, a long pause inside

Hand-rejection thresholds are a little looser than clean_v2 (bone error 0.35 instead of 0.25, islands
of 2 frames kept instead of 3): HFAD is 640x480 and each sign is only ~45 frames, so with the v2
values a few signs ("and", "with") lost every right-hand frame. Tested on 46 HFAD signs: 82% -> 90%
of hand detections kept. Check the flagged clips visually before trusting them.
"""
from contextlib import contextmanager

import numpy as np

import hfad_config  # noqa: F401  (sets sys.path to the main pipeline)
import config  # noqa: E402
import clean_v2  # noqa: E402
from clean import fill_gaps, resample, segments, smooth  # noqa: E402
from clean_v4 import GAP_FILL_S, MERGE_GAP_S, MIN_BLOCK_S, REST_THR, _merge  # noqa: E402

LEFT, RIGHT = 0, 1
LEAD_S = 0.3              # kept before / after the sign (hands leaving / returning to rest)
LONG_PAUSE_S = 0.6        # a pause this long inside the sign is flagged (compound sign or two signs?)
MIN_HAND_COVERAGE = 0.6   # below this the clip is flagged
BONE_MAX_ERR = 0.35       # clean_v2 uses 0.25
MIN_ISLAND = 2            # clean_v2 uses 3


@contextmanager
def _hfad_thresholds():
    """Use the HFAD thresholds inside clean_v2 for one call, then put the v2 values back."""
    old = clean_v2.BONE_MAX_ERR, clean_v2.MIN_ISLAND
    clean_v2.BONE_MAX_ERR, clean_v2.MIN_ISLAND = BONE_MAX_ERR, MIN_ISLAND
    try:
        yield
    finally:
        clean_v2.BONE_MAX_ERR, clean_v2.MIN_ISLAND = old


def find_sign(pose_img, size, brightness, fps):
    """Returns dict s0, s1 (bright part), span (a, e), blocks, act, flags."""
    n = len(pose_img)
    W, H = size
    bright = brightness >= config.FADE_BRIGHTNESS_RATIO * np.median(brightness)
    s0 = int(np.argmax(bright))
    s1 = n - int(np.argmax(bright[::-1]))
    px = pose_img[..., :2] * (W, H)
    shoulder = np.nanmedian(np.linalg.norm(px[:, 11] - px[:, 12], axis=1))
    wy = px[:, [15, 16], 1]
    rest_y = np.nanpercentile(wy[s0:s1], 90, axis=0)
    lift = np.nan_to_num((rest_y - wy) / shoulder, nan=0.0)
    act = np.clip(lift, 0, None).max(axis=1)
    act[:s0] = 0
    act[s1:] = 0
    blocks = [(a, e) for a, e in _merge(segments(act > REST_THR), MERGE_GAP_S * fps) if e - a >= MIN_BLOCK_S * fps]
    flags = []
    if not blocks:
        flags.append("no movement found - whole video used")
        return dict(s0=s0, s1=s1, span=(s0, s1), blocks=[], act=act, flags=flags)
    pauses = [(blocks[i + 1][0] - blocks[i][1]) / fps for i in range(len(blocks) - 1)]
    if pauses and max(pauses) >= LONG_PAUSE_S:
        flags.append(f"review: {max(pauses):.1f}s pause inside the sign ({len(blocks)} movements) - "
                     "compound sign or two signs?")
    return dict(s0=s0, s1=s1, span=(blocks[0][0], blocks[-1][1]), blocks=blocks, act=act, flags=flags)


def clean(raw, log=print):
    """Same output keys as clean_v4.clean(), so retarget_v2 / contact_v3 work unchanged."""
    with _hfad_thresholds():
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

    seg = find_sign(smooth(pose_img.copy(), 2.0), raw["size"], raw["brightness"], fps)
    s0, s1 = seg["s0"], seg["s1"]
    a, e = seg["span"]
    flags = list(seg["flags"])

    have_hand = ~np.isnan(hands_img[:, :, 0, 0])
    used = have_hand[a:e].mean(axis=0) > 0.1                 # hands that take part in the sign
    coverage = float(have_hand[a:e][:, used].mean()) if used.any() else 0.0
    if coverage < MIN_HAND_COVERAGE:
        flags.append(f"review: hands tracked in only {coverage:.0%} of the sign")

    lead = int(round(LEAD_S * fps))
    start, end = max(s0, a - lead), min(s1, e + lead)
    end = max(end, start + 2)
    log(f"    sign {t[a]:.2f}-{t[min(e, len(t) - 1)]:.2f}s, {len(seg['blocks'])} movement(s), "
        f"hand coverage {coverage:.0%}" + (f"  [{'; '.join(flags)}]" if flags else ""))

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
        "rep_ranges_s": [[round(float(t[a]), 2), round(float(t[min(e, len(t) - 1)]), 2)]],
        "reps_found": 1,
        "hand_coverage": coverage,
        "flags": flags,
        "rejected": report,
        "activity": seg["act"],
    }
