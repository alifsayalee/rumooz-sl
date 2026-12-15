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
        assert course.words[g]["model_label"] in labels, g


def test_IT03_lesson_words_have_several_signers_and_are_not_repeated():
    course = Course()
    glosses = course.glosses()
    assert len(glosses) == len(set(glosses))
    # at least 3 different people signed it in the training data (HFAD + its replications)
    assert all(int(course.words[g]["people_in_training"]) >= 3 for g in glosses)
    labels = [course.words[g]["model_label"] for g in glosses]
    assert len(labels) == len(set(labels)), "two lesson words teach the same sign"


def test_IT04_watch_only_videos_exist():
    course = Course()
    assert course.glosses("watch") and all(g in course.words for g in course.glosses("watch"))


def test_IT06_demo_lessons_use_only_verified_words():
    course = Course()
    demo = course.as_dict()
    glosses = [w["gloss"] for u in demo["units"] for lesson in u["lessons"] for w in lesson["words"]]
    assert glosses, "the demo has no verified words"
    assert set(glosses) <= set(course.glosses())
    assert all(course.tested[g]["result"] == "yes" for g in glosses)
    for u in demo["units"]:
        for lesson in u["lessons"]:
            assert lesson["words"], lesson["id"]


def test_IT05_plain_word_drops_sign_list_marks():
    from server.course import plain
    assert plain("who [sentences]") == "who"
    assert plain("how [sentences] #4324") == "how"
    assert plain("i (me)") == "i (me)"
