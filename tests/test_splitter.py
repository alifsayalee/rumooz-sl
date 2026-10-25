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
