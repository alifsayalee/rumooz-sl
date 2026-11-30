import numpy as np
import pytest

from rumooz_ml.landmarks import (LHAND, N_LANDMARKS, P, empty_clip, hand_presence,
                                 load_clip, normalize, save_clip)


def test_layout_size():
    assert N_LANDMARKS == 543
    assert empty_clip(5).shape == (5, 543, 3)


def test_normalize_centres_and_scales(clip):
    n = normalize(clip)
    mid = (n[:, P["l_shoulder"], :2] + n[:, P["r_shoulder"], :2]) / 2
    width = np.linalg.norm(n[:, P["l_shoulder"], :2] - n[:, P["r_shoulder"], :2], axis=1)
    assert np.allclose(mid, 0, atol=1e-5)
    assert np.allclose(width, 1, atol=1e-5)


def test_normalize_keeps_nan(clip):
    clip[3, LHAND] = np.nan
    n = normalize(clip)
    assert np.isnan(n[3, LHAND]).all()


def test_normalize_without_shoulders_raises():
    with pytest.raises(ValueError):
        normalize(empty_clip(4))


def test_hand_presence(clip):
    clip[2, LHAND] = np.nan
    hp = hand_presence(clip)
    assert not hp[2, 0] and hp[2, 1] and hp[0, 0]


def test_save_load_roundtrip(tmp_path, clip):
    clip[1, 5] = np.nan
    save_clip(tmp_path / "a.npz", clip, {"gloss": "HELLO"})
    lm, meta = load_clip(tmp_path / "a.npz")
    assert meta["gloss"] == "HELLO"
    assert np.isnan(lm[1, 5]).all()
    assert np.allclose(lm[0, :75], clip[0, :75], atol=1e-3)
