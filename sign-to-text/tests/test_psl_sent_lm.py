"""Word-order model (rumooz_ml/psl_sent/lm.py) and CTC prefix beam search with shallow fusion
(rumooz_ml/psl_sent/lm_decode.py). Toy data only."""
import math

import numpy as np
import pytest

from rumooz_ml.psl_sent.lm import NGramLM
from rumooz_ml.psl_sent.lm_decode import beam_search, greedy, log_softmax, prune

TOKENS = ["i", "eat", "eight", "apples", "you", "never_seen"]
TEXT = [["i", "eat", "apples"]] * 20 + [["you", "eat", "apples"]] * 5 + [["i", "eat"]] * 3 + [["eight", "apples"]]


def toy_lm():
    return NGramLM.from_sentences(TEXT, TOKENS)


def test_probabilities_sum_to_one_over_tokens_and_end():
    lm = toy_lm()
    ix = lm.index
    hists = [(lm.bos, lm.bos), (lm.bos, ix["i"]), (ix["i"], ix["eat"]), (ix["eat"], ix["apples"]),
             (ix["never_seen"], ix["eight"]), (ix["apples"], ix["never_seen"])]
    for u, v in hists:
        p = np.exp(lm.logp_vec(u, v))
        assert p[lm.bos] == 0.0
        assert p[lm.out_mask].sum() == pytest.approx(1.0, abs=1e-12)
        assert (p[lm.out_mask] > 0).all()  # the floor: even an unseen token is possible
    for v in range(lm.V1):
        assert lm.p2_vec(v)[lm.out_mask].sum() == pytest.approx(1.0, abs=1e-12)
    assert lm.p1[lm.out_mask].sum() == pytest.approx(1.0, abs=1e-12)
    # the seen continuation is the likely one
    assert lm.logp(ix["eat"], [ix["i"]]) > lm.logp(ix["eight"], [ix["i"]])


def test_save_load_round_trip(tmp_path):
    lm = toy_lm()
    f = tmp_path / "lm.npz"
    lm.save(f)
    lm2 = NGramLM.load(f)
    assert lm2.tokens == lm.tokens and lm2.sha == lm.sha
    assert (lm2.d2, lm2.d3, lm2.floor) == (lm.d2, lm.d3, lm.floor)
    for u, v in [(lm.bos, lm.bos), (lm.bos, 0), (0, 1), (5, 3)]:
        np.testing.assert_array_equal(lm2.logp_vec(u, v), lm.logp_vec(u, v))
    lm2.check_tokens(TOKENS)
    with pytest.raises(ValueError):
        lm2.check_tokens(TOKENS[::-1])


@pytest.mark.parametrize("seed", range(40))
def test_beam1_alpha0_is_greedy(seed):
    rng = np.random.default_rng(seed)
    T, V = int(rng.integers(1, 60)), len(TOKENS) + 1
    x = rng.normal(0, 2, (T, V))
    x[:, 0] += rng.uniform(0, 3)  # blank-heavy like a real CTC model
    lp = log_softmax(x)
    g = greedy(lp)
    # the best-path ("max") search with one beam reproduces greedy exactly, with or without a model at alpha 0
    assert beam_search(lp, beam=1, topk=3, mode="max") == g
    assert beam_search(lp, lm=toy_lm(), alpha=0.0, beam=1, topk=V - 1, mode="max") == g


def test_word_order_model_flips_an_ambiguous_step():
    lm = toy_lm()
    ix = {t: i + 1 for i, t in enumerate(TOKENS)}  # CTC output index = token index + 1
    V = len(TOKENS) + 1
    p = np.full((5, V), 1e-4)
    p[0, ix["i"]] = 1.0
    p[1, 0] = 1.0
    p[2, ix["eat"]], p[2, ix["eight"]] = 0.45, 0.55  # the sign looks a bit more like "eight"
    p[3, 0] = 1.0
    p[4, ix["apples"]] = 1.0
    lp = np.log(p / p.sum(1, keepdims=True))
    want = [ix["i"], ix["eat"], ix["apples"]]
    assert greedy(lp) == [ix["i"], ix["eight"], ix["apples"]]
    assert beam_search(lp, beam=8, topk=4) == greedy(lp)  # no word-order model: still "eight"
    assert beam_search(lp, lm=lm, alpha=0.5, beam=8, topk=4) == want


def test_prefix_merging_adds_paths():
    # one token "a" (index 1); two steps with P(a) = 0.4, P(blank) = 0.6
    lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    beams = beam_search(lp, beam=4, topk=1, return_beams=True)
    # "a" is reached by (a, a), (a, -), (-, a): 0.16 + 0.24 + 0.24 = 0.64; "" only by (-, -): 0.36
    assert math.exp(beams[(1,)]) == pytest.approx(0.64)
    assert math.exp(beams[()]) == pytest.approx(0.36)
    assert beam_search(lp, beam=4, topk=1) == [1]
    assert greedy(lp) == []  # the single best path says nothing
    # best-path mode does not add: "a" scores its best path only
    mx = beam_search(lp, beam=4, topk=1, mode="max", return_beams=True)
    assert math.exp(mx[(1,)]) == pytest.approx(0.24)
    # "a a" needs a blank in between: three steps a, -, a
    lp3 = np.log(np.array([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]]))
    assert beam_search(lp3, beam=4, topk=1) == [1, 1]


def test_prune_keeps_best_tokens():
    rng = np.random.default_rng(0)
    lp = log_softmax(rng.normal(size=(7, 30)))
    b, ids, vals = prune(lp, topk=5)
    np.testing.assert_array_equal(b, lp[:, 0])
    for t in range(7):
        assert set(ids[t].tolist()) == set((np.argsort(-lp[t, 1:])[:5] + 1).tolist())
        assert (np.diff(vals[t]) <= 0).all()
