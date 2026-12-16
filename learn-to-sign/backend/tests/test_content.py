import csv
import json

from scorer.config import SIGN_TO_TEXT
from server.course import CONTENT, Course
from scorer.config import LEARNING

import importlib.util

spec = importlib.util.spec_from_file_location("build_words", LEARNING / "backend" / "scripts" / "build_words.py")
build_words = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_words)


def test_IT01_words_csv_is_up_to_date():
    """words.csv is generated: re-running the builder gives the same rows."""
    with (CONTENT / "words.csv").open(encoding="utf-8", newline="") as f:
        saved = list(csv.DictReader(f))
    fresh = [{k: str(v) for k, v in r.items()} for r in build_words.build()]
    assert saved == fresh


def test_IT02_every_lesson_word_has_a_video_and_a_model_label():
    labels = set(json.loads((SIGN_TO_TEXT / "configs/psl_sent/d_vocab.json").read_text(encoding="utf-8"))["tokens"])
    course = Course()
    for g in course.glosses():
        if not course.is_avatar(g):
            assert course.words[g]["model_label"] in labels, g


def test_IT03_lesson_words_have_several_signers_and_are_not_repeated():
    course = Course()
    assert len(course.glosses()) == len(set(course.glosses()))
    glosses = [g for g in course.glosses() if not course.is_avatar(g)]
    # at least 3 different people signed it in the training data (HFAD + its replications)
    assert all(int(course.words[g]["people_in_training"]) >= 3 for g in glosses)
    labels = [course.words[g]["model_label"] for g in glosses]
    assert len(labels) == len(set(labels)), "two lesson words teach the same sign"


def test_IT04_watch_only_videos_exist():
    course = Course()
    assert course.glosses("watch") and all(g in course.words for g in course.glosses("watch"))


def test_IT06_every_lesson_word_is_shown_and_graded_follows_the_evidence():
    course = Course()
    demo = course.as_dict(avatar=True)
    words = {w["gloss"]: w for u in demo["units"] for lesson in u["lessons"] for w in lesson["words"]}
    assert set(words) == set(course.glosses())                 # no word is dropped by a rule
    assert not words["avatar:hello"]["graded"]                 # avatar-only words are never graded
    no_avatar = course.as_dict(avatar=False)                   # and left out where the avatar is not set up
    assert not any(w["gloss"].startswith("avatar:") for u in no_avatar["units"] for l in no_avatar["units"][0]["lessons"]
                   for w in l["words"])
    assert words["rice"]["graded"] and not words["roti"]["graded"]   # word_evidence.csv at 60%: rice on, roti off
    assert words["papa"]["graded"]                              # papa shares father's row (same_sign.json)


def test_IT05_plain_word_drops_sign_list_marks():
    from server.course import plain
    assert plain("who [sentences]") == "who"
    assert plain("how [sentences] #4324") == "how"
    assert plain("i (me)") == "i (me)"
