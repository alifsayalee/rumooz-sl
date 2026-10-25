import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rumooz_ml.landmarks import P, empty_clip  # noqa: E402


def make_clip(n_frames=60, shoulder_y=0.4, wrist_y=None, seed=0):
    """Synthetic raw MediaPipe-like clip: shoulders at x=0.4/0.6, y=shoulder_y,
    elbows below, wrists at wrist_y (array or scalar), hands around wrists."""
    rng = np.random.default_rng(seed)
    lm = empty_clip(n_frames)
    lm[:, :75, :] = rng.uniform(0.3, 0.7, size=(n_frames, 75, 3))
    lm[:, P["l_shoulder"], :2] = (0.6, shoulder_y)
    lm[:, P["r_shoulder"], :2] = (0.4, shoulder_y)
    lm[:, P["l_elbow"], :2] = (0.65, shoulder_y + 0.15)
    lm[:, P["r_elbow"], :2] = (0.35, shoulder_y + 0.15)
    if wrist_y is None:
        wrist_y = shoulder_y + 0.35
    wy = np.broadcast_to(np.asarray(wrist_y, dtype=np.float32), (n_frames,))
    lm[:, P["l_wrist"], 0] = 0.62
    lm[:, P["r_wrist"], 0] = 0.38
    lm[:, P["l_wrist"], 1] = wy
    lm[:, P["r_wrist"], 1] = wy
    lm[:, 75:, :] = 0.5
    return lm


@pytest.fixture
def clip():
    return make_clip()
