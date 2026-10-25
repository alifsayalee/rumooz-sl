from rumooz_ml.postprocess import UNKNOWN, OnlineDecoder, ThresholdDecoder, open_set, vote
from rumooz_ml.stitch import BLANK as B


def test_vote_needs_strict_majority():
    assert vote(["A", "A", "B"]) == "A"
    assert vote(["A", "B", B]) == B
    assert vote(["A", "A", "B", "B"]) == B


def test_online_decoder_dedups_and_drops_blank():
    preds = ["A"] * 6 + [B] * 4 + ["B"] * 6
    assert OnlineDecoder(bag_size=3).decode(preds) == ["A", "B"]


def test_online_decoder_allows_repeat_after_blank():
    preds = ["A"] * 5 + [B] * 5 + ["A"] * 5
    assert OnlineDecoder(bag_size=3).decode(preds) == ["A", "A"]


def test_online_decoder_no_repeat_without_blank():
    preds = ["A"] * 5 + ["C"] + ["A"] * 5  # one stray C, majority stays A
    assert OnlineDecoder(bag_size=3).decode(preds) == ["A"]


def test_bag_size_one_is_raw_dedup():
    assert OnlineDecoder(bag_size=1).decode(["A", "A", "B", "A"]) == ["A", "B", "A"]


def test_threshold_decoder():
    stream = [("A", 0.9), ("A", 0.8), ("A", 0.3), ("A", 0.9), ("B", 0.6), ("B", 0.4)]
    assert ThresholdDecoder(0.51).decode(stream) == ["A", "A", "B"]


def test_open_set():
    assert open_set("A", 0.2, 0.5) == UNKNOWN and open_set("A", 0.7, 0.5) == "A"
