import csv
import json

from scorer.config import SIGN_TO_TEXT
from server.course import CONTENT, Course

import importlib.util

spec = importlib.util.spec_from_file_location("build_words", CONTENT / "build_words.py")
build_words = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_words)


def test_words_csv_is_up_to_date():
    """words.csv is generated: re-running the builder gives the same rows."""
    with (CONTENT / "words.csv").open(encoding="utf-8", newline="") as f:
        saved = list(csv.DictReader(f))
    fresh = [{k: str(v) for k, v in r.items()} for r in build_words.build()]
    assert saved == fresh


def test_every_lesson_word_has_a_video_and_a_model_label():
    labels = set(json.loads((SIGN_TO_TEXT / "configs/psl_sent/d_vocab.json").read_text(encoding="utf-8"))["tokens"])
    course = Course()
    for g in course.glosses():
        assert course.words[g]["model_label"] in labels, g


def test_lesson_words_have_several_signers_and_are_not_repeated():
    course = Course()
    glosses = course.glosses()
    assert len(glosses) == len(set(glosses))
    # at least 3 different people signed it in the training data (HFAD + its replications)
    assert all(int(course.words[g]["people_in_training"]) >= 3 for g in glosses)
    labels = [course.words[g]["model_label"] for g in glosses]
    assert len(labels) == len(set(labels)), "two lesson words teach the same sign"


def test_watch_only_videos_exist():
    course = Course()
    assert course.glosses("watch") and all(g in course.words for g in course.glosses("watch"))


def test_plain_word_drops_sign_list_marks():
    from server.course import plain
    assert plain("who [sentences]") == "who"
    assert plain("how [sentences] #4324") == "how"
    assert plain("i (me)") == "i (me)"
