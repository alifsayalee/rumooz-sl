"""The plain-Python app steps (scripts/phone_reference.py) must give the same points as the training pipeline
(rumooz_ml.dataset.to_canvas + resample_time). numpy only: no torch, no data files."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import phone_reference as ref  # noqa: E402
from rumooz_ml import dataset as ds  # noqa: E402
from rumooz_ml.openhands_compat import OPENHANDS_27  # noqa: E402


def make_clip(seed: int, n: int, fps: float, jitter: bool):
    rng = np.random.default_rng(seed)
    lm = rng.uniform(0.1, 0.9, (n, 75, 2)).astype(np.float32)
    for _ in range(4):                                   # hands lost for a few frames
        a = int(rng.integers(0, n - 3))
        blk = slice(33, 54) if rng.random() < 0.5 else slice(54, 75)
        lm[a:a + int(rng.integers(1, 6)), blk] = np.nan
    if rng.random() < 0.5:                               # no pose in one frame
        lm[int(rng.integers(0, n)), :33] = np.nan
    gaps = rng.uniform(0.7 / fps, 1.6 / fps, n - 1) if jitter else np.full(n - 1, 1.0 / fps)
    times = np.concatenate([[0.0], np.cumsum(gaps)])
    return lm, times


def numpy_points(lm, times, w, h):
    xy = ds.to_canvas(np.array(lm, np.float32), w, h, ds.CANVAS_ASPECT)
    return ds.resample_time(xy, times, ds.TARGET_FPS)[:, OPENHANDS_27]


def python_points(lm, times, w, h):
    frames = [[None if not np.isfinite(p[0]) else (float(p[0]), float(p[1])) for p in fr] for fr in lm]
    rows = ref.prepare(frames, [float(t) for t in times], w, h)
    return np.asarray(ref.to_flat_float32(rows), np.float32).reshape(len(rows), 27, 2)


def test_point_list_is_the_training_one():
    assert ref.POINTS_27 == list(OPENHANDS_27)
    assert ref.TARGET_FPS == ds.TARGET_FPS and abs(ref.CANVAS_ASPECT - ds.CANVAS_ASPECT) < 1e-12


@pytest.mark.parametrize("w,h", [(1280, 720), (640, 480), (1080, 1920), (2400, 1080)])
@pytest.mark.parametrize("fps,jitter", [(25.0, False), (29.97, False), (30.0, True), (15.0, True), (60.0, True)])
def test_same_points_as_the_training_pipeline(w, h, fps, jitter):
    for seed in range(5):
        lm, times = make_clip(seed, 40 + 7 * seed, fps, jitter)
        want = numpy_points(lm, times, w, h)
        got = python_points(lm, times, w, h)
        assert got.shape == want.shape
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert float(np.nanmax(np.abs(got - want))) < 1e-6


def test_short_clips():
    lm, times = make_clip(0, 5, 30.0, True)
    for n in (1, 2):
        want = numpy_points(lm[:n], times[:n], 1080, 1920)
        got = python_points(lm[:n], times[:n], 1080, 1920)
        assert got.shape == want.shape and float(np.nanmax(np.abs(got - want))) < 1e-6


def test_flat_order_and_nan():
    rows = [[(0.1, 0.2)] + [None] * 26, [(0.3, 0.4)] * 27]
    flat = ref.to_flat_float32(rows)
    assert len(flat) == 2 * 27 * 2 and flat[:2] == [0.1, 0.2]
    assert all(np.isnan(flat[2:54])) and flat[54:56] == [0.3, 0.4]
