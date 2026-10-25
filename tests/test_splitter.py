import numpy as np

from conftest import make_clip
from rumooz_ml.splitter import split_repetitions

REST, ACTIVE = 0.75, 0.45  # wrist y (shoulders at 0.4, width 0.2)


def _wrist(n, active_spans, dip=None):
    y = np.full(n, REST, dtype=np.float32)
    for s, e in active_spans:
        y[s:e + 1] = ACTIVE
    if dip:
        s, e, val = dip
        y[s:e + 1] = val
    return y


def test_two_reps_found_by_rest():
    clip = make_clip(200, wrist_y=_wrist(200, [(20, 70), (110, 170)]))
    res = split_repetitions(clip, fps=25)
    assert res.method == "rest"
    (a0, a1), (b0, b1) = res.segments
    assert a0 <= 20 and 70 <= a1 < b0 and b0 <= 110 and b1 >= 170
    assert a1 < 90 < b0  # cut lands in the rest gap


def test_dip_fallback_when_hands_never_rest():
    y = _wrist(200, [(20, 170)], dip=(92, 98, 0.58))  # partial lowering only
    res = split_repetitions(make_clip(200, wrist_y=y), fps=25)
    assert res.method == "dip"
    assert 90 <= res.segments[0][1] <= 100


def test_midpoint_fallback_when_no_signing():
    res = split_repetitions(make_clip(200, wrist_y=REST), fps=25)
    assert res.method == "midpoint" and len(res.segments) == 2


def test_extra_runs_are_merged():
    y = _wrist(240, [(20, 50), (56, 80), (130, 200)])  # first rep has a short drop
    res = split_repetitions(make_clip(240, wrist_y=y), fps=25, min_gap_s=0.1)
    assert res.method == "rest" and len(res.segments) == 2
    assert res.segments[0][1] >= 80 and res.segments[1][0] >= 81


# ---- M1 review fixes: hand gating, fade trimming, minimum take length ----

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from rumooz_ml.landmarks import LHAND, RHAND, empty_clip  # noqa: E402
from rumooz_ml.splitter import DEFAULT_THRESHOLD, REST_VALUE, activity_signal, fade_range  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "m1_traces.npz"


def _m1_clip(name):
    """Rebuild a splitter-sufficient (T, 543, 3) clip from the stored M1 traces."""
    with np.load(FIXTURE) as z:
        pts, hands, luma, fps = (z[f"{name}_{k}"] for k in ("pts", "hands", "luma", "fps"))
    lm = empty_clip(len(pts))
    lm[:, [11, 12, 15, 16], :2] = pts.astype(np.float32)
    lm[:, [11, 12, 15, 16], 2] = np.where(np.isnan(pts[..., 0]), np.nan, 0.0)
    lm[hands[:, 0], LHAND.start] = 0.5
    lm[hands[:, 1], RHAND.start] = 0.5
    return lm, float(fps), luma


@pytest.mark.parametrize("name, expected", [
    ("book", [(35, 102), (131, 195)]),  # was (9, 102): hallucinated waist-height wrists before frame 35
    ("pen", [(41, 95), (135, 179)]),
    ("red", [(37, 85), (130, 181)]),
])
def test_m1_videos_split_in_rest_gaps(name, expected):
    lm, fps, luma = _m1_clip(name)
    for b in (None, luma):
        res = split_repetitions(lm, fps, brightness=b)
        assert res.method == "rest" and res.segments == expected
        lo, hi = res.valid_range
        assert lo <= expected[0][0] and expected[-1][1] <= hi


def test_m1_book_old_behaviour_started_early():
    lm, fps, _ = _m1_clip("book")
    assert split_repetitions(lm, fps, gate_by_hands=False).segments[0][0] < 20


def test_no_take_starts_before_first_hand_on_hallucinated_wrists():
    n, fps = 200, 25
    y = _wrist(n, [(40, 80), (120, 170)])
    y[10:31] = 0.4 + 0.2 * 0.95  # pose wrist guessed at waist height: h = -0.95, just above -1.0
    lm = make_clip(n, wrist_y=y)
    hand_frames = np.zeros(n, bool)
    hand_frames[40:81] = hand_frames[120:171] = True
    lm[~hand_frames, 33:75] = np.nan  # hands not detected outside the two takes
    res = split_repetitions(lm, fps)
    pad, half_smooth = round(0.15 * fps), 5 // 2
    assert res.method == "rest"
    assert res.segments[0][0] >= 40 - pad - half_smooth
    # the ungated signal would have started the first take inside frames 10-30
    assert split_repetitions(lm, fps, gate_by_hands=False).segments[0][0] < 31


def test_ungated_frames_get_rest_value_not_forward_fill():
    n = 60
    lm = make_clip(n, wrist_y=0.3)  # wrists high (active) everywhere
    lm[30:, 33:75] = np.nan          # hands vanish at frame 30
    h = activity_signal(lm, fps=25, smooth=1)
    assert (h[:30] > DEFAULT_THRESHOLD).all()
    dil = round(0.2 * 25)
    assert np.allclose(h[30 + dil:], REST_VALUE)


def test_short_hand_gaps_are_closed():
    lm = make_clip(60, wrist_y=0.3)
    lm[20:27, 33:75] = np.nan  # 7 frames = 0.28 s <= 0.3 s
    assert (activity_signal(lm, fps=25, smooth=1) > DEFAULT_THRESHOLD).all()
    lm = make_clip(60, wrist_y=0.3)
    lm[20:40, 33:75] = np.nan  # 0.8 s: stays a gap
    h = activity_signal(lm, fps=25, smooth=1)
    assert np.allclose(h[26:34], REST_VALUE)


def test_fade_frames_are_trimmed():
    n = 200
    lm = make_clip(n, wrist_y=_wrist(n, [(2, 70), (110, 197)]))
    lm[:3] = np.nan       # pose missing at the start
    lm[-2:] = np.nan
    luma = np.full(n, 140.0)
    luma[3:6] = [5, 10, 15]  # dark fade-in frames that still have a pose
    luma[-5:-2] = [15, 10, 5]
    assert fade_range(lm) == (3, n - 3)
    assert fade_range(lm, luma) == (6, n - 6)
    res = split_repetitions(lm, 25, brightness=luma)
    assert res.segments[0][0] >= 6 and res.segments[-1][1] <= n - 6
    assert fade_range(np.full((5, 543, 3), np.nan, np.float32)) is None


def test_take_shorter_than_minimum_is_rejected():
    # a 0.36 s blip far from one long signing run: not a repetition -> dip split of the long run
    y = _wrist(240, [(20, 29), (90, 210)], dip=(146, 152, 0.58))
    res = split_repetitions(make_clip(240, wrist_y=y), fps=25, min_len_s=0.3, min_take_s=0.5)
    assert res.method == "dip"
    assert 140 <= res.segments[0][1] <= 158
    assert all(e - s + 1 >= round(0.5 * 25) for s, e in res.segments)
