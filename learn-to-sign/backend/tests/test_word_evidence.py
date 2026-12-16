from evaluation.word_evidence import MAX_UPPER, MIN_CONFUSED, verdict, wilson


def test_UT34_wilson_range_matches_the_abstract():
    lo, hi = wilson(3, 3)
    assert round(lo, 2) == 0.44 and hi == 1.0
    assert round(wilson(1, 3)[1], 2) == 0.79  # 1 of 3: upper end under 80% -> grading off
    assert round(wilson(2, 3)[1], 2) == 0.94  # 2 of 3: stays on


def test_UT35_untested_is_not_failed():
    # 2 of 2 from one person must keep grading: too little evidence is not evidence of a problem
    assert wilson(2, 2)[1] >= MAX_UPPER
    assert wilson(1, 2)[1] >= MAX_UPPER
    assert wilson(0, 3)[1] < MAX_UPPER
    assert MIN_CONFUSED == 2


def test_UT36_clip_verdicts_at_a_cut_off():
    clip = dict(ref="water", top=[("milk", 55.0), ("water", 30.0)], checks_ok=True)
    assert verdict(clip, 40.0) == ("try_again", "milk")
    assert verdict(clip, 60.0) == ("not_sure", "milk")
    assert verdict(dict(clip, checks_ok=False), 40.0)[0] == "checks"
    assert verdict(dict(ref="milk", top=[("milk", 99.0)], checks_ok=True), 60.0) == ("pass", "milk")
