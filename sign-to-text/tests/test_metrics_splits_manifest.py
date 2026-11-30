import numpy as np
import pytest

from rumooz_ml.manifest import ClipRecord, read_manifest, write_manifest
from rumooz_ml.metrics import corpus_wer, edit_counts, topk_accuracy
from rumooz_ml.splits import held_out_test, leave_one_signer_out, repetition_split


def test_wer_counts():
    c = edit_counts("A B C D".split(), "A X C D E".split())
    assert (c.sub, c.dele, c.ins, c.ref_len) == (1, 0, 1, 4)
    assert c.wer == 0.5
    c = edit_counts("A B C".split(), "A C".split())
    assert (c.sub, c.dele, c.ins) == (0, 1, 0)


def test_corpus_wer():
    tot = corpus_wer([["A", "B"], ["C"]], [["A", "B"], ["D"]])
    assert tot.errors == 1 and tot.ref_len == 3


def test_topk():
    p = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2]])
    assert topk_accuracy(p, np.array([2, 0]), k=1) == 0.5
    assert topk_accuracy(p, np.array([2, 0]), k=2) == 1.0


def _rec(i, signer, src="psl_dictionary", rep="", test="0", gloss="HELLO"):
    return ClipRecord(clip_id=f"c{i}", gloss=gloss, source=src, landmarks_path=f"x/{i}.npz",
                      signer_id=signer, repetition=rep, is_test_only=test)


def test_manifest_roundtrip(tmp_path):
    recs = [_rec(1, "s1", rep="1"), _rec(2, "s1", rep="2")]
    write_manifest(tmp_path / "m.csv", recs)
    assert read_manifest(tmp_path / "m.csv") == recs


def test_unknown_source_rejected():
    with pytest.raises(ValueError):
        _rec(1, "s1", src="youtube_random")


def test_loso_and_held_out():
    recs = [_rec(1, "a"), _rec(2, "b"), _rec(3, "c", src="own_recording", test="1")]
    folds = list(leave_one_signer_out(recs))
    assert [f[0] for f in folds] == ["a", "b", "c"]
    train, test = held_out_test(recs)
    assert train == [0, 1] and test == [2]
    recs.append(_rec(4, "c"))  # test signer leaks into training
    with pytest.raises(ValueError):
        held_out_test(recs)


def test_missing_signer_blocks_signer_splits():
    with pytest.raises(ValueError):
        list(leave_one_signer_out([_rec(1, "")]))


def test_repetition_split_with_vocab():
    recs = [_rec(1, "a", rep="1", gloss="Come"), _rec(2, "a", rep="2", gloss="Come"),
            _rec(3, "a", rep="1", gloss="Zebra")]
    assert repetition_split(recs, vocab=["COME"]) == ([0], [1])
