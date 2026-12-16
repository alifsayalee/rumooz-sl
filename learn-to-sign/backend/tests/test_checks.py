from clips import clip

from scorer import checks


def test_UT01_a_sign_passes_both_checks():
    c = clip()
    assert checks.framing(c).ok
    m = checks.movement(c)
    assert m.ok, m.details
    assert m.details["sign_start"] <= 15 and m.details["sign_end"] >= 34


def test_UT02_too_short():
    assert checks.framing(clip(n=5, rise=None, hand_seen=None)).code == "too_short"


def test_UT03_no_body_in_the_picture():
    assert checks.framing(clip(body=False)).code == "no_body"


def test_UT04_no_hands_found():
    assert checks.framing(clip(hand_seen=(10, 13))).code == "no_hands"


def test_UT05_hands_seen_but_nothing_moves_is_not_a_sign():
    c = clip(rise=None, hand_seen=(0, 50))
    assert checks.framing(c).ok
    assert checks.movement(c).code == "no_motion"


def test_UT06_a_small_twitch_is_not_a_sign():
    # the wrist rises 0.2 shoulder widths: under the 0.30 the cut rule asks for
    assert checks.movement(clip(up_h=-1.3)).code == "no_motion"


def test_UT07_hands_never_down_asks_to_start_at_rest():
    # the whole clip is "up" (elbow height and above): no rest level is ever seen
    c = clip(rest_h=-0.5, up_h=0.5)
    assert checks.movement(c).code in ("no_rest_seen", "no_motion")
    assert checks.movement(c).message


def test_UT46_sitting_too_close_is_named():
    from scorer.checks import too_close
    c = clip()
    assert not too_close(c)
    c.xy75[:, 13, 1] = 1.2                      # left elbow below the picture in every frame
    assert too_close(c)


def test_UT47_a_try_is_cut_to_the_sign():
    from scorer.cut import sign_part
    part, span = sign_part(clip(n=120, rise=(50, 70), hand_seen=(45, 75)))
    assert span and span[0] <= 50 and span[1] >= 69 and part.n_frames < 120
    still = clip(rise=None)
    assert sign_part(still)[1] is None                # nothing to cut: scored whole
