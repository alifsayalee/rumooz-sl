"""scripts/psl_sent/psl_data_common.py: label cleaning, duplicate lemmas and the cut rule on synthetic clips."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("psl_data_common", ROOT / "scripts" / "psl_sent" / "psl_data_common.py")
C = importlib.util.module_from_spec(_spec)
sys.modules["psl_data_common"] = C
_spec.loader.exec_module(C)


# ---------------------------------------------------------------- labels
@pytest.mark.parametrize("label, base, sense", [
    ("bitter (taste)", "bitter", "taste"),
    ("old(age)", "old", "age"),
    ("actor/actress", "actor / actress", ""),
    ("Disposable Spoon/ Fork", "disposable spoon / fork", ""),
    ("easy-going", "easy going", ""),
    ("C++", "c++", ""),
    ("C#", "c#", ""),
    ("who?", "who", ""),
    ("Wow!", "wow", ""),
    ("Ms.", "ms", ""),
    ("F.I.R", "fir", ""),
    ("mother's name", "mother's name", ""),
    ("master?s degree", "master's degree", ""),
    ('no "U" turn', "no u turn", ""),
    ("Chandni (Saddar,Karachi)", "chandni", "saddar karachi"),
    ("stye (few days) painfull", "stye painfull", "few days"),
    ("TV (Television)", "tv", "television"),
    ("  Benson & Hedges ", "benson & hedges", ""),
])
def test_split_label(label, base, sense):
    assert C.split_label(label) == (base, sense)


def test_split_hfad_gloss():
    assert C.split_hfad_gloss("free(at-liberty)") == ("free", "at liberty")
    assert C.split_hfad_gloss("i(me)") == ("i", "me")
    assert C.split_hfad_gloss("brothers-daughter") == ("brothers daughter", "")
    assert C.split_hfad_gloss("rha(-ing-auxiliary-verb)") == ("rha", "ing auxiliary verb")
    assert C.split_hfad_gloss("10000000") == ("10000000", "")


def test_word_count_and_digits():
    assert C.n_words("actor / actress") == 2
    assert C.n_words("walaikum as salaam") == 3
    assert C.is_digits("100") and not C.is_digits("one") and not C.is_digits("")


def test_prefix_match():
    assert C.prefix_match("country", "countries")
    assert C.prefix_match("color", "colors")
    assert not C.prefix_match("maternal", "paternal")
    assert not C.prefix_match("on", "one")


def test_resolve_duplicates_never_merges():
    rows = [{"id": "1", "base": "right", "sense": "side", "category": "adjectives"},
            {"id": "2", "base": "right", "sense": "correct", "category": "adjectives"},
            {"id": "3", "base": "right", "sense": "", "category": "transport"},
            {"id": "4", "base": "turkey", "sense": "", "category": "birds"},
            {"id": "5", "base": "turkey", "sense": "", "category": "countries-continents"},
            {"id": "6", "base": "beat", "sense": "", "category": "verbs"},
            {"id": "7", "base": "beat", "sense": "", "category": "verbs"},
            {"id": "8", "base": "apple", "sense": "fruit", "category": "fruits"}]
    out = C.resolve_duplicates(rows)
    assert out["1"] == "right (side)" and out["2"] == "right (correct)" and out["3"] == "right"
    assert out["4"] == "turkey [birds]" and out["5"] == "turkey [countries-continents]"
    assert out["6"] == "beat [verbs] #6" and out["7"] == "beat [verbs] #7"
    assert out["8"] == "apple"  # a sense alone does not change a unique base
    assert len(set(out.values())) == len(rows)


# ---------------------------------------------------------------- cut rule
def make_clip(right_h, left_h=None, hand_found=None, shoulder_y=0.40, sw=0.20, width=1.0, height=1.0):
    """Clip whose wrists sit at the given heights (shoulder widths above the shoulder line, per frame).
    Hand points are present where `hand_found` is True (default: where the wrist is above -1.2)."""
    right_h = np.asarray(right_h, dtype=np.float32)
    t = len(right_h)
    left_h = np.full(t, -1.5, np.float32) if left_h is None else np.asarray(left_h, dtype=np.float32)
    lm = np.full((t, 543, 3), np.nan, dtype=np.float32)
    lm[:, :33, :] = 0.5
    lm[:, C.L_SHOULDER, :2] = (0.5 + sw / 2, shoulder_y)
    lm[:, C.R_SHOULDER, :2] = (0.5 - sw / 2, shoulder_y)
    unit_y = sw * width / height  # one shoulder width expressed in y units of the frame
    lm[:, C.L_WRIST, 0], lm[:, C.R_WRIST, 0] = 0.62, 0.38
    lm[:, C.L_WRIST, 1] = shoulder_y - left_h * unit_y
    lm[:, C.R_WRIST, 1] = shoulder_y - right_h * unit_y
    if hand_found is None:
        hand_found = np.stack([left_h > -1.2, right_h > -1.2], axis=1)
    hand_found = np.asarray(hand_found, dtype=bool)
    lm[hand_found[:, 0], C.LHAND, :] = 0.5
    lm[hand_found[:, 1], C.RHAND, :] = 0.5
    return lm


def ramp(rest, top, n_rest, n_up, n_hold):
    up = np.linspace(rest, top, n_up + 2)[1:-1]
    return np.concatenate([np.full(n_rest, rest), up, np.full(n_hold, top), up[::-1], np.full(n_rest, rest)])


def test_wrist_height_units_and_portrait_video():
    lm = make_clip(np.full(10, -1.0), width=1080, height=1920)
    h, u, share = C.wrist_heights(lm, 1080, 1920, 30.0)
    assert share == 1.0 and u == pytest.approx(0.2 * 1080, rel=1e-4)
    assert np.allclose(h[:, 1], -1.0, atol=1e-3) and np.allclose(h[:, 0], -1.5, atol=1e-3)


def test_simple_sign_is_cut_between_the_rests():
    lm = make_clip(ramp(-1.5, 0.0, 20, 6, 30))   # frames 20-25 up, 26-55 hold, 56-61 down
    r = C.segment_sign(lm, fps=25.0)
    assert r["segment_ok"] == 1 and r["reason"] == "" and r["n_runs"] == 1 and r["note"] == ""
    assert 14 <= r["sign_start"] <= 20 and 61 <= r["sign_end"] <= 67      # generous, but most rest is gone
    assert r["sign_start"] <= r["core_start"] <= 26 and 55 <= r["core_end"] <= r["sign_end"]
    assert r["rest_r"] == pytest.approx(-1.5, abs=0.05) and r["top_r"] == pytest.approx(0.0, abs=0.05)


def test_generous_cut_keeps_a_low_tail_that_the_core_cut_drops():
    main = ramp(-1.5, 0.0, 20, 6, 20)[:-20]                         # ends back at rest level
    tail = np.concatenate([np.full(3, -1.2), np.full(12, -1.25), np.full(20, -1.5)])   # low second part
    lm = make_clip(np.concatenate([main, tail]), hand_found=None)
    r = C.segment_sign(lm, fps=25.0)
    end_main = len(main) - 1
    assert r["segment_ok"] == 1
    assert r["core_end"] <= end_main
    assert r["sign_end"] >= end_main + 12        # the low tail (above the low level) is inside


def test_missing_hand_points_at_rest_do_not_matter():
    h = ramp(-1.5, -0.2, 15, 5, 20)
    lm = make_clip(h)
    assert np.isnan(lm[:10, C.RHAND, 0]).all()   # hands are not found while they hang
    r = C.segment_sign(lm, fps=25.0)
    assert r["segment_ok"] == 1 and r["sign_start"] > 5 and r["sign_end"] < len(h) - 5


def test_two_handed_union():
    right = np.concatenate([ramp(-1.5, 0.0, 10, 4, 10), np.full(30, -1.5)])
    left = np.concatenate([np.full(25, -1.5), ramp(-1.5, 0.0, 0, 4, 12), np.full(23, -1.5)])
    assert len(left) == len(right)     # right is up in frames 10-27, left in 25-44: one sign from 10 to 44
    r = C.segment_sign(make_clip(right, left), fps=25.0)
    assert r["segment_ok"] == 1 and r["n_runs"] == 1
    assert r["core_start"] <= 14 and r["core_end"] >= 40


def test_dictionary_repetitions_pick_one_and_ignore_fade_artifacts():
    rep = ramp(-1.5, 0.0, 0, 4, 20)
    h = np.concatenate([np.full(6, -0.3), np.full(20, -1.5), rep, np.full(25, -1.5), rep, np.full(20, -1.5),
                        np.full(5, -0.4)])
    found = np.zeros((len(h), 2), bool)
    found[26:26 + len(rep), 1] = True
    found[26 + len(rep) + 25:26 + 2 * len(rep) + 25, 1] = True     # no hand in the fade frames at both ends
    r = C.segment_sign(make_clip(h, hand_found=found), fps=25.0, repeats=True)
    assert r["segment_ok"] == 1 and r["n_runs"] == 2 and r["n_dropped"] == 2
    assert r["note"] == "repetition_1_of_2"
    assert 20 <= r["sign_start"] <= 27 and 26 + len(rep) - 2 <= r["sign_end"] <= 26 + len(rep) + 8
    # the same clip read as a single-sign clip keeps everything (nothing is thrown away) and says so
    r1 = C.segment_sign(make_clip(h, hand_found=found), fps=25.0, repeats=False)
    assert r1["sign_start"] == 0 and r1["sign_end"] == len(h) - 1 and "no_hand_stretch" in r1["note"]


def test_uneven_runs_are_not_decided_for_repeat_clips():
    h = np.concatenate([np.full(15, -1.5), ramp(-1.5, 0.0, 0, 3, 8), np.full(20, -1.5), ramp(-1.5, 0.0, 0, 3, 40),
                        np.full(15, -1.5)])
    r = C.segment_sign(make_clip(h), fps=25.0, repeats=True)
    assert r["segment_ok"] == 0 and r["reason"] == "uneven_runs"
    assert r["sign_start"] <= 15 and r["sign_end"] >= len(h) - 16     # first to last run


def test_two_part_sign_is_joined_on_single_sign_clips():
    h = np.concatenate([np.full(15, -1.5), ramp(-1.5, 0.0, 0, 3, 8), np.full(15, -1.5), ramp(-1.5, 0.0, 0, 3, 30),
                        np.full(15, -1.5)])
    r = C.segment_sign(make_clip(h), fps=25.0)
    assert r["segment_ok"] == 1 and r["note"] == "joined_2_runs"
    assert r["sign_start"] <= 15 and r["sign_end"] >= len(h) - 16


def test_no_decision_cases():
    assert C.segment_sign(np.zeros((0, 543, 3), np.float32))["reason"] == "empty"
    still = C.segment_sign(make_clip(np.full(40, -1.5), hand_found=np.ones((40, 2), bool)), fps=25.0)
    assert still["segment_ok"] == 0 and still["reason"] == "no_motion" and (still["sign_start"], still["sign_end"]) == (0, 39)
    nopose = make_clip(ramp(-1.5, 0.0, 10, 4, 10))
    nopose[:, :33, :] = np.nan
    assert C.segment_sign(nopose)["reason"] == "no_pose"
    nohand = C.segment_sign(make_clip(ramp(-1.5, 0.0, 10, 4, 10), hand_found=np.zeros((38, 2), bool)), fps=25.0)
    assert nohand["segment_ok"] == 0 and nohand["reason"] == "no_hand_seen"
    high = C.segment_sign(make_clip(ramp(-0.5, 0.3, 10, 4, 10), left_h=np.full(38, -0.5),
                                    hand_found=np.ones((38, 2), bool)), fps=25.0)
    assert high["segment_ok"] == 0 and high["reason"] == "no_rest_seen"


def test_clip_that_starts_with_the_hand_up_is_flagged():
    h = np.concatenate([np.full(20, 0.0), np.linspace(0.0, -1.5, 6), np.full(20, -1.5)])
    r = C.segment_sign(make_clip(h), fps=25.0)
    assert r["segment_ok"] == 1 and r["sign_start"] == 0 and "starts_up" in r["note"] and r["sign_end"] < 35


def test_runs_of():
    m = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0], bool)
    assert C.runs_of(m, 1, 1) == [(1, 2), (4, 4), (8, 10)]
    assert C.runs_of(m, 2, 1) == [(1, 4), (8, 10)]
    assert C.runs_of(m, 2, 3) == [(1, 4), (8, 10)]
    assert C.runs_of(m, 1, 2) == [(1, 2), (8, 10)]
    assert C.runs_of(np.zeros(5, bool), 3, 1) == []
