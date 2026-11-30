import numpy as np
import pytest

from rumooz_ml import landmarks, openhands_compat as oh


def test_openhands_27_indices_match_and_are_anatomical():
    assert landmarks.OPENHANDS_27 == oh.OPENHANDS_27
    assert len(oh.OPENHANDS_27) == 27
    names = oh.OPENHANDS_27_NAMES
    assert names[:7] == ["nose", "l_eye", "r_eye", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow"]
    assert names[7] == "lh_wrist" and names[17] == "rh_wrist"
    assert sum(n.startswith("lh_") for n in names) == 10
    assert sum(n.startswith("rh_") for n in names) == 10
    # the shoulder reference points used by CenterAndScaleNormalize are 27-pt indices 3 and 4
    assert names[3] == "l_shoulder" and names[4] == "r_shoulder"


def test_edges_connect_elbow_to_matching_hand():
    edges = {tuple(e) for e in oh.OPENHANDS_27_EDGES}
    assert (5, 7) in edges   # l_elbow - lh_wrist
    assert (6, 17) in edges  # r_elbow - rh_wrist


def test_to_openhands_input_shape(clip):
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    if not oh.OPENHANDS_DIR.exists():
        pytest.skip("third_party/OpenHands not cloned")
    lm = clip.copy()
    lm[5:10, landmarks.LHAND] = np.nan  # missing hand -> zeros, never NaN, in the model input
    x = oh.to_openhands_input(lm)
    assert tuple(x.shape) == (2, lm.shape[0], 27)
    assert torch.isfinite(x).all()
