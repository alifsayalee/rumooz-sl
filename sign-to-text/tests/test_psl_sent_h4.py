"""Stage H, part 4 (PSL_SENTENCE_PLAN.md, Addendum 74): the variants, that B and the S variants give KComposer's
examples, the group mask, the clip draw of MIX, the vote and the rank rule. Tiny and synthetic (no pack, no torch)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent import h4_data as H4  # noqa: E402
from rumooz_ml.psl_sent.features import F_LFLAG  # noqa: E402
from rumooz_ml.psl_sent.k_data import KComposer  # noqa: E402
from rumooz_ml.psl_sent.x_data import rank_of  # noqa: E402


def tiny_prepared(key, signer, token, n=40, seed=0):
    from rumooz_ml.psl_sent.pack import RawClip, prepare
    rng = np.random.default_rng(seed)
    xy = np.full((n, 75, 2), np.nan, np.float32)
    xy[:, :33] = rng.uniform(0.3, 0.7, size=(n, 33, 2))
    xy[:, 11] = (0.6, 0.4)
    xy[:, 12] = (0.4, 0.4)
    xy[:, 33:75] = rng.uniform(0.3, 0.7, size=(n, 42, 2))
    raw = RawClip(key, signer, token, "", xy, None, np.arange(n) * 40.0, 25.0, 480, 480, 0, n - 1, False)
    return prepare(raw)


def clips_of(counts: dict):
    return {t: [tiny_prepared(f"P{j}_{t}", f"P{j}", t, seed=j + 10 * i) for j in range(n)]
            for i, (t, n) in enumerate(counts.items())}


def test_variants_names_seeds():
    assert sorted(H4.VARIANTS) == ["B", "G1", "G2", "G3", "MIX", "S100", "S200", "S300"]
    assert H4.run_name("G2") == "H4_G2_front_HFAD3_27658" and H4.run_name("MIX", 20) == "H4_MIX_front_HFAD3_20"
    assert [H4.seed_of(v) for v in ("B", "G1", "S100", "S300", "MIX")] == [0, 0, 100, 300, 0]
    assert H4.pipeline_of("G3").group == "G3" and H4.pipeline_of("B").group is None
    assert H4.clip_share_of("MIX") == 0.5 and H4.clip_share_of("B") == 0.0
    assert all(m in H4.VARIANTS for ms in H4.VOTES.values() for m in ms) and all(len(m) == 4 for m in H4.VOTES.values())
    with pytest.raises(ValueError):
        H4.run_name("G9")


def test_b_and_s_examples_equal_kcomposer():
    tokens = ["a", "b", "c"]
    clips = clips_of({"a": 2, "b": 2, "c": 2})
    for v in ("B", "S100"):
        seed = H4.seed_of(v)
        k = KComposer(clips, tokens, 600, seed)
        h = H4.H4Composer(clips, tokens, 600, seed, pipeline=H4.pipeline_of(v), clip_share=H4.clip_share_of(v))
        for i in range(12):
            x, y = k.example_counted(i), h.example_counted(i)
            assert x[1:] == y[1:] and np.array_equal(x[0], y[0])


def test_group_hides_the_points_in_training_and_test():
    tokens = ["a", "b"]
    clips = clips_of({"a": 2, "b": 2})
    g = H4.H4Composer(clips, tokens, 600, 0, pipeline=H4.pipeline_of("G1"))
    for i in range(10):
        f = g.example_counted(i)[0]
        assert (f[:, F_LFLAG] == 0).all() and (f[:, 14:56] == 0).all()
    t = H4.pipeline_of("G1").test_features(clips["a"][0].seq)
    assert (t[:, F_LFLAG] == 0).all() and (t[:, 14:56] == 0).all()
    full = H4.pipeline_of("B").test_features(clips["a"][0].seq)
    assert (full[:, F_LFLAG] == 1).all()


def test_mix_draws_by_clip():
    tokens = ["one", "many"]
    clips = clips_of({"one": 1, "many": 9})
    by_word = H4.H4Composer(clips, tokens, 600, 0)
    by_clip = H4.H4Composer(clips, tokens, 600, 0, clip_share=1.0)
    mix = H4.H4Composer(clips, tokens, 600, 0, clip_share=0.5)
    n = 400
    c0 = Counter(by_word.example_counted(i)[1][0] for i in range(n))
    c1 = Counter(by_clip.example_counted(i)[1][0] for i in range(n))
    c5 = Counter(mix.example_counted(i)[1][0] for i in range(n))
    assert 0.42 < c0["many"] / n < 0.58          # a word evenly
    assert 0.85 < c1["many"] / n < 0.95          # a clip evenly: 9 of 10
    assert 0.62 < c5["many"] / n < 0.78          # half and half: 0.7
    ws = mix.word_shares()
    assert abs(ws["many"] - 0.7) < 1e-9 and abs(sum(ws.values()) - 1.0) < 1e-9
    assert len(mix.flat) == 10
    with pytest.raises(ValueError):
        H4.H4Composer(clips, tokens, 600, 0, clip_share=1.5)


def test_vote_and_ranks():
    a = np.array([[-1.0, -2.0, -3.0], [-5.0, -1.0, -1.0]], np.float32)
    b = np.array([[-4.0, -1.0, -3.0], [-1.0, -2.0, -2.0]], np.float32)
    v = H4.vote([a, b])
    assert v.dtype == np.float64 and np.allclose(v, [[-5, -3, -6], [-6, -3, -3]])
    ref = [0, 2]
    assert list(H4.ranks(v, ref)) == [2, 2]      # clip 2: a tie with the lower index 1 -> rank 2
    assert list(H4.ranks(v, ref)) == [rank_of(v[i], ref[i]) for i in range(2)]
    assert list(H4.ranks(a, [0, 1])) == [1, 1]
    with pytest.raises(ValueError):
        H4.vote([a, b[:1]])
