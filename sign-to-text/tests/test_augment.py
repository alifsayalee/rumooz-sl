import numpy as np

from rumooz_ml import augment as A
from rumooz_ml.landmarks import LHAND, P, RHAND, normalize


def _norm(clip):
    return normalize(clip)


def test_shapes_and_nan_preserved(clip):
    x = _norm(clip)
    x[4, LHAND] = np.nan
    rng = np.random.default_rng(0)
    for fn in (A.rotate, A.scale, A.shear, A.translate, A.limb_length):
        y = fn(x, rng)
        assert y.shape == x.shape
        assert np.isnan(y[4, LHAND]).all()


def test_mirror_twice_is_identity(clip):
    x = _norm(clip)
    assert np.allclose(A.mirror(A.mirror(x)), x, equal_nan=True)


def test_mirror_swaps_hands_and_shoulders(clip):
    x = _norm(clip)
    m = A.mirror(x)
    assert np.allclose(m[:, RHAND, 0], -x[:, LHAND, 0])
    assert np.allclose(m[:, P["l_shoulder"], 0], -x[:, P["r_shoulder"], 0])


def test_limb_length_moves_hand_with_wrist(clip):
    x = _norm(clip)
    y = A.limb_length(x, np.random.default_rng(1), lo=1.2, hi=1.2)
    shift = y[:, P["l_wrist"], :2] - x[:, P["l_wrist"], :2]
    hand_shift = y[:, LHAND, :2] - x[:, LHAND, :2]
    assert np.allclose(hand_shift, shift[:, None, :], atol=1e-5)
    assert np.allclose(y[:, P["l_shoulder"]], x[:, P["l_shoulder"]])


def test_time_warp_changes_length_keeps_missing(clip):
    x = _norm(clip)
    x[:, RHAND] = np.nan
    y = A.time_warp(x, np.random.default_rng(0), lo=2.0, hi=2.0)
    assert y.shape[0] == 30
    assert np.isnan(y[:, RHAND]).all()


def test_temporal_crop_and_drop_hands(clip):
    rng = np.random.default_rng(0)
    x = _norm(clip)
    assert 51 <= A.temporal_crop(x, rng).shape[0] <= 60
    y = A.drop_hands(x, rng, p=1.0)
    assert np.isnan(y[:, LHAND]).all() and np.isnan(y[:, RHAND]).all()


def test_random_augment_runs_many_times(clip):
    x = _norm(clip)
    rng = np.random.default_rng(42)
    for _ in range(50):
        y = A.random_augment(x, rng)
        assert y.ndim == 3 and y.shape[1:] == x.shape[1:] and y.shape[0] >= 2
