"""One full lesson, end to end: the demo course, its videos, a try of every word, feedback, review.

The recogniser here is the fake one, so a pass means the decision and the page's contract, not Ali's model.
The model numbers are in results/unseen_passes.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clips import clip
from scorer.config import LEARNING, load_settings
from scorer.recogniser import Recogniser
from server.app import create_app

FAKE = Path(__file__).with_name("fake_predictor.py")
WEB = LEARNING / "frontend"


def _settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LEARN_TRIES_DIR", str(tmp_path / "tries"))
    n = {"i": 0}

    def stamp(_fmt, *_a, **_k):
        n["i"] += 1
        return f"20261215_{n['i']:04d}"

    monkeypatch.setattr("scorer.attempt.time.strftime", stamp)
    return load_settings()


def _lesson(client):
    course = client.get("/api/course").json()
    lessons = [lesson for u in course["units"] for lesson in u["lessons"]]
    assert lessons, "the demo has no lesson"
    # words only the avatar shows (avatar:...) have no video and no recogniser label, so they are left out here;
    # they appear in the course only on a laptop where the avatar is set up
    return {**lessons[0], "words": [w for w in lessons[0]["words"] if not w["gloss"].startswith("avatar:")]}


def _wait_ready(client):
    for _ in range(50):
        if client.get("/api/status").json()["recogniser"]["state"] == "ready":
            return
        time.sleep(0.05)
    pytest.fail("the recogniser did not start")


def _answers(monkeypatch, tops):
    """The fake model answers whatever this queue says, one try at a time."""
    import scorer.attempt as attempt
    pending = list(tops)
    real_save = attempt.save_npz

    def save(made, path):
        out = real_save(made, path)
        if out.name.endswith(".sign.npz"):          # the cut sign of the same try: same answer (fake_predictor.py)
            return out
        top = pending.pop(0)
        out.with_suffix(".answer.json").write_text(json.dumps({"ok": True, "top": top}), encoding="utf-8")
        return out

    monkeypatch.setattr(attempt, "save_npz", save)


def test_ST01_the_course_opens_with_every_lesson_word(tmp_path, monkeypatch):
    s = _settings(tmp_path, monkeypatch)
    with TestClient(create_app(s, recogniser=Recogniser([sys.executable, "-I", str(FAKE)]))) as c:
        course = c.get("/api/course").json()
        assert c.get("/api/status").status_code == 200
        words = [w for u in course["units"] for lesson in u["lessons"] for w in lesson["words"]]
        assert words
        assert any(w["graded"] for w in words) and any(not w["graded"] for w in words)
        assert course["status"]


def test_ST02_one_lesson_has_a_reference_video_for_every_word(tmp_path, monkeypatch):
    s = _settings(tmp_path, monkeypatch)
    with TestClient(create_app(s, recogniser=Recogniser([sys.executable, "-I", str(FAKE)]))) as c:
        lesson = _lesson(c)
        assert lesson["title"] and lesson["words"]
        for w in lesson["words"]:
            got = c.get(f"/api/video/{w['gloss']}")
            assert got.status_code == 200, w["gloss"]
            assert got.headers["content-type"].startswith("video/")


def test_ST03_signing_every_word_of_the_lesson_returns_feedback(tmp_path, monkeypatch):
    s = _settings(tmp_path, monkeypatch)
    rec = Recogniser([sys.executable, "-I", str(FAKE)])
    with TestClient(create_app(s, recogniser=rec, points=lambda video, _s: clip())) as c:
        lesson = _lesson(c)
        _wait_ready(c)
        _answers(monkeypatch, [[[w["model_label"], 81.0]] for w in lesson["words"]])
        for w in lesson["words"]:
            r = c.post("/api/try", data={"gloss": w["gloss"]},
                       files={"video": ("try.webm", b"x", "video/webm")}).json()
            assert r["verdict"] == "pass", (w["gloss"], r)
            assert r["message"] and r["overlay"]["frames"]
            assert "first_pct" not in r["message"]


def test_ST04_a_non_sign_and_a_wrong_sign_in_the_lesson_do_not_pass(tmp_path, monkeypatch):
    s = _settings(tmp_path, monkeypatch)
    made = {"clip": clip(rise=None, hand_seen=(0, 50))}
    rec = Recogniser([sys.executable, "-I", str(FAKE)])
    with TestClient(create_app(s, recogniser=rec, points=lambda video, _s: made["clip"])) as c:
        lesson = _lesson(c)
        word = lesson["words"][0]
        still = c.post("/api/try", data={"gloss": word["gloss"]},
                       files={"video": ("try.webm", b"x", "video/webm")}).json()
        assert still["verdict"] == "no_sign" and still["message"]
        _wait_ready(c)
        other = "water" if word["model_label"] != "water" else "milk"
        _answers(monkeypatch, [[[other, 70.0]]])
        made["clip"] = clip()
        wrong = c.post("/api/try", data={"gloss": word["gloss"]},
                       files={"video": ("try.webm", b"x", "video/webm")}).json()
        assert wrong["verdict"] == "try_again", wrong
        assert wrong["message"]


def test_ST05_a_miss_in_the_lesson_is_due_for_review(tmp_path, monkeypatch):
    s = _settings(tmp_path, monkeypatch)
    with TestClient(create_app(s, recogniser=Recogniser([sys.executable, "-I", str(FAKE)]))) as c:
        gloss = _lesson(c)["words"][0]["gloss"]
    script = Path(__file__).with_name("system") / "review_step.mjs"
    run = subprocess.run([ "node", "--experimental-strip-types", str(script), gloss],
                         cwd=WEB, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
