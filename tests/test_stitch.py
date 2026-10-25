import numpy as np

from rumooz_ml.stitch import BLANK, extract, sample_stitch, stitch, window_crops, with_rest_padding


def _c(n, v):
    return np.full((n, 4, 3), v, dtype=np.float32)


def test_stitch_raw_cuts():
    s = stitch([_c(10, 0), _c(5, 1), _c(7, 2)], ["A", "B", "C"])
    assert s.seq.shape[0] == 22
    assert s.spans == [(0, 9, "A"), (10, 14, "B"), (15, 21, "C")]
    assert s.boundaries == [10, 15]
    assert BLANK not in s.frame_labels


def test_stitch_with_transitions():
    s = stitch([_c(10, 0), _c(5, 1)], ["A", "B"], transition_frames=4)
    assert s.seq.shape[0] == 19
    assert s.frame_labels[10:14] == [BLANK] * 4
    assert 0 < s.seq[11, 0, 0] < 1  # interpolated
    assert s.spans[1] == (14, 18, "B")


def test_sample_stitch_lengths():
    rng = np.random.default_rng(0)
    pool = {"A": [_c(10, 0)], "B": [_c(8, 1), _c(9, 1)], "C": [_c(6, 2)]}
    for _ in range(20):
        s = sample_stitch(pool, rng)
        assert 2 <= len(s.spans) <= 4


def test_window_crops_zuo_style():
    s = stitch([_c(10, 0), _c(6, 1)], ["A", "B"], transition_frames=4)
    wins = window_crops(len(s.seq), s.frame_labels, s.spans, window=8, background_stride=2)
    signs = [w for w in wins if w.label != BLANK]
    assert len(signs) == 16  # one window per sign frame
    assert all((w.end - w.start + 1) == 8 for w in wins)
    assert any(w.label == BLANK for w in wins)
    w0 = signs[0]  # centred on frame 0 -> starts before the sequence
    x = extract(s.seq, w0)
    assert x.shape == (8, 4, 3) and np.isnan(x[0]).all()
    assert w0.fg_mask.sum() == 4  # frames 0..3 belong to A


def test_rest_padding_gives_background():
    s = with_rest_padding(_c(10, 3), "HELLO", 5, 5)
    assert s.frame_labels[:5] == [BLANK] * 5 and s.spans == [(5, 14, "HELLO")]
