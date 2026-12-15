from scorer.decide import NOT_SURE, PASS, TRY_AGAIN, decide

GROUPS = [{"show": "father", "tokens": ["father", "papa"]}]


def test_UT10_pass_when_first_and_sure():
    d = decide([["mother", 81.0], ["sister", 6.0]], "mother", "mother", 40.0, GROUPS)
    assert d.verdict == PASS and d.target_rank == 1


def test_UT11_not_sure_below_cut_off_even_if_first():
    d = decide([["mother", 31.0], ["sister", 29.0]], "mother", "mother", 40.0, GROUPS)
    assert d.verdict == NOT_SURE and d.target_rank == 1


def test_UT12_another_sign_is_try_again():
    d = decide([["milk", 70.0], ["tea", 10.0], ["water", 8.0]], "water", "water", 40.0, GROUPS)
    assert d.verdict == TRY_AGAIN and d.first == "milk" and d.target_rank == 3


def test_UT13_full_vocabulary_no_lesson_renormalising():
    # water is third over all signs; it must not pass even though it would win among lesson words only
    d = decide([["milk", 70.0], ["tea", 10.0], ["water", 8.0]], "water", "water", 5.0, GROUPS)
    assert d.verdict == TRY_AGAIN


def test_UT14_same_sign_labels_count_as_one():
    d = decide([["father", 64.0]], "papa", "papa", 40.0, GROUPS)
    assert d.verdict == PASS


def test_UT15_empty_answer_is_not_sure():
    assert decide([], "mother", "mother", 40.0, GROUPS).verdict == NOT_SURE
