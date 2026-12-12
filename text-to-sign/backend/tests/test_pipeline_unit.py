"""
Unit tests for the sign-library pipeline (backend/pipeline). Synthetic inputs, so every expected
answer is known exactly. Requirement FR-14 and the motion-quality requirements NFR-02 / NFR-03 / NFR-05.
"""
import numpy as np
import pytest

import clean_v2
import clean_v4
import retarget_v2
from retarget import qmul, qnorm

FPS = 25


def pose_track(n, right_wrist_y):
    """(n, 33, 4) image-space pose: shoulders fixed, left wrist resting, right wrist height per frame"""
    p = np.zeros((n, 33, 4), np.float32)
    p[:, :, 3] = 1.0
    p[:, 11, :2] = (0.6, 0.4)   # left shoulder (image coords, 0..1)
    p[:, 12, :2] = (0.4, 0.4)   # right shoulder
    p[:, 15, :2] = (0.65, 0.8)  # left wrist at rest
    p[:, 16, 0] = 0.35
    p[:, 16, 1] = right_wrist_y
    return p


def run(y):
    n = len(y)
    return clean_v4.find_repetitions(pose_track(n, y), (1000, 1000), np.ones(n), FPS, log=lambda *a: None)


def test_UT70_two_repetitions_with_a_pause_are_found():
    y = np.full(250, 0.8)
    y[50:100] = 0.5      # repetition 1 (2 s)
    y[140:190] = 0.5     # repetition 2 after a 1.6 s rest
    r = run(y)
    assert len(r["reps"]) == 2 and r["flags"] == []
    (a1, e1), (a2, e2) = r["reps"]
    assert abs(a1 - 50) <= 1 and abs(e1 - 100) <= 1 and abs(a2 - 140) <= 1 and abs(e2 - 190) <= 1


def test_UT71_repetitions_without_a_pause_are_split_by_motion():
    y = np.full(200, 0.8)
    ph = np.arange(120) * np.pi / 60
    y[40:160] = 0.72 - 0.3 * np.sin(ph) ** 2      # same up-and-down movement twice; hands never rest between
    r = run(y)
    assert len(r["reps"]) == 2
    assert any("split by motion" in f for f in r["flags"])
    assert abs(r["reps"][0][1] - 100) <= 3          # split at the true boundary (frame 100)


def test_UT72_no_movement_keeps_the_whole_video_and_says_so():
    r = run(np.full(120, 0.8))
    assert r["reps"] == [(r["s0"], r["s1"])]
    assert any("no movement" in f for f in r["flags"])


def rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    return np.append(np.sin(a / 2) * axis, np.cos(a / 2))


def angle(q):
    return np.degrees(2 * np.arccos(np.clip(abs(qnorm(q)[3]), 0, 1)))


def test_UT73_finger_joint_is_kept_in_human_range():
    a = np.array([1.0, 0, 0])                         # finger bone along +x, palm faces -y
    f, _ = retarget_v2.bone_axes(a)
    q = rot(f, 150)                                   # bent 150 deg: impossible for a middle joint
    lim = retarget_v2.LIMITS["Intermediate"]          # flex -5..110
    assert abs(angle(retarget_v2.limit(q, a, lim)) - 110) < 0.5
    ok = rot(f, 60)
    assert abs(angle(retarget_v2.limit(ok, a, lim)) - 60) < 0.5    # a normal bend is unchanged
    tw = rot(a, 40)                                   # twist about the finger's own axis: removed
    assert angle(retarget_v2.limit(tw, a, lim)) < 0.5


def test_UT74_single_frame_spike_removed_real_motion_kept():
    ramp = np.array([rot([0, 0, 1], 2 * i) for i in range(20)])           # smooth 2 deg/frame turn
    spiky = ramp.copy()
    spiky[10] = rot([0, 0, 1], 80)                                        # one-frame flip (MediaPipe glitch)
    out = retarget_v2.despike(spiky)
    assert angle(qmul(out[10], np.append(-ramp[10][:3], ramp[10][3]))) < 3   # back on the ramp
    clean = retarget_v2.despike(ramp)
    assert max(angle(qmul(c, np.append(-r[:3], r[3]))) for c, r in zip(clean, ramp)) < 1e-6


@pytest.mark.parametrize("deg,lo,hi,want", [(-170, -90, 195, 190), (250, -195, 90, -110), (-250, -90, 195, 110), (200, -90, 195, 200)])
def test_UT75_forearm_twist_wrapped_into_allowed_range(deg, lo, hi, want):
    got = np.degrees(retarget_v2.to_range(np.radians(deg), np.radians(lo), np.radians(hi)))
    assert abs(got - want) < 1e-6


def make_hand_raw(n=30):
    """raw landmark dict with a steady right hand at the right wrist; frame 15 is a wrong detection far away"""
    pose = pose_track(n, np.full(n, 0.6))
    hands_img = np.full((n, 2, 21, 3), np.nan, np.float32)
    hands_world = np.full((n, 2, 21, 3), np.nan, np.float32)
    shape = np.random.default_rng(0).normal(0, 0.02, (21, 3)).astype(np.float32)
    shape[0] = 0
    for t in range(n):
        hands_img[t, 1, :, :2] = pose[t, 16, :2] + shape[:, :2] * 0.3
        hands_img[t, 1, :, 2] = 0
        hands_world[t, 1] = shape
    hands_img[15, 1, :, 0] += 0.4          # 400 px = 2 shoulder widths away from the wrist
    return dict(pose_img=pose, hands_img=hands_img, hands_world=hands_world, size=np.array([1000, 1000]))


def test_UT76_hand_detected_far_from_the_arm_is_rejected():
    raw, rep = clean_v2.reject_bad_hands(make_hand_raw(), log=lambda *a: None)
    assert rep["R"]["far"] == 1 and rep["R"]["kept"] == 29
    assert np.isnan(raw["hands_img"][15, 1]).all()
    assert not np.isnan(raw["hands_img"][14, 1]).any()
