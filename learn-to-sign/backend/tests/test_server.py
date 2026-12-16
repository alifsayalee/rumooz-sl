import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clips import clip
from scorer.config import load_settings
from scorer.recogniser import Recogniser
from server.app import create_app

FAKE = Path(__file__).with_name("fake_predictor.py")


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LEARN_TRIES_DIR", str(tmp_path / "tries"))
    monkeypatch.setenv("LEARN_HFAD_VIDEOS", str(tmp_path / "videos"))
    monkeypatch.setenv("LEARN_WORD_MODEL", str(tmp_path / "missing.pt"))
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "pk-hfad-1_mother.mp4").write_bytes(b"not really a video")
    return load_settings()


def client(settings, rec=None, made=None):
    points = (lambda video, s: made) if made is not None else (lambda video, s: clip())
    return TestClient(create_app(settings, recogniser=rec, points=points))


def send(c, gloss="mother", session="learn", person=""):
    return c.post("/api/try", data={"gloss": gloss, "session": session, "person": person},
                  files={"video": ("try.webm", b"x", "video/webm")})


def test_IT10_course_and_status(settings):
    with client(settings) as c:
        course = c.get("/api/course").json()
        words = {w["gloss"]: w for u in course["units"] for lesson in u["lessons"] for w in lesson["words"]}
        assert words and all(isinstance(w["graded"], bool) for w in words.values())
        assert isinstance(c.get("/api/status").json()["avatar"], bool)
        if "mother" in words:
            assert words["mother"]["video_available"] and words["mother"]["urdu"] == "ماں"
        if "sister" in words:
            assert not words["sister"]["video_available"]
        assert c.get("/api/status").json()["recogniser"]["state"] == "missing_model"


def test_IT11_reference_video_only_for_known_words(settings):
    with client(settings) as c:
        assert c.get("/api/video/mother").status_code == 200
        assert c.get("/api/video/sister").status_code == 404           # in the course, not downloaded
        assert c.get("/api/video/..%2F..%2Fsecret").status_code == 404


def test_IT12_try_without_model_still_runs_the_checks(settings):
    with client(settings) as c:
        r = send(c).json()
    assert r["verdict"] == "no_model" and r["checks"]["movement"]["ok"]
    assert len(r["overlay"]["frames"]) == 50 and len(r["overlay"]["frames"][20]) == 75
    log = (Path(settings.tries_dir) / "tries.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[-1])["word"] == "mother"
    assert not list(Path(settings.tries_dir).glob("*.webm")), "the video must not be kept"


def test_IT13_try_that_is_not_a_sign(settings):
    with client(settings, made=clip(rise=None, hand_seen=(0, 50))) as c:
        r = send(c).json()
    assert r["verdict"] == "no_sign" and r["message"]


def test_IT14_try_scored_by_the_model(settings, monkeypatch):
    import scorer.attempt as attempt

    real_save = attempt.save_npz

    def save_with_answer(made, path):          # the fake model answers "mother 81 %" for this try
        out = real_save(made, path)
        out.with_suffix(".answer.json").write_text(json.dumps({"ok": True, "top": [["mother", 81.0]]}))
        return out

    monkeypatch.setattr(attempt, "save_npz", save_with_answer)
    rec = Recogniser([sys.executable, "-I", str(FAKE)])
    with client(settings, rec=rec) as c:
        for _ in range(50):                     # the recogniser starts in the background
            if c.get("/api/status").json()["recogniser"]["state"] == "ready":
                break
            import time
            time.sleep(0.05)
        r = send(c).json()
    assert r["verdict"] == "pass", r
    assert r["decision"]["target_rank"] == 1


def test_IT15_unknown_word_is_refused(settings):
    with client(settings) as c:
        assert send(c, gloss="not-a-word").status_code == 404


def test_IT16_test_session_label_is_logged(settings):
    with client(settings) as c:
        assert send(c, session="nonsense").status_code == 422
        assert send(c, session="non_sign", person="wa/nia ../x").status_code == 200
    log = (Path(settings.tries_dir) / "tries.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[-1])["session"] == "non_sign"
    assert json.loads(log[-1])["person"] == "waniax"              # only letters, digits, - and _ are kept


def test_IT21_sign_to_text_names_the_sign_without_a_target(settings, monkeypatch):
    """POST /api/recognise: the same checks and model as a lesson try, and the first answer as the word."""
    import scorer.attempt as attempt
    real_save = attempt.save_npz

    def save_with_answer(made, path):          # the fake model answers "mother 91 %" for this try
        out = real_save(made, path)
        out.with_suffix(".answer.json").write_text(json.dumps({"ok": True, "top": [["mother", 91.0], ["sister", 4.0]]}))
        return out

    monkeypatch.setattr(attempt, "save_npz", save_with_answer)
    rec = Recogniser([sys.executable, "-I", str(FAKE)])
    with client(settings, rec=rec) as c:
        for _ in range(50):                     # the recogniser starts in the background
            if c.get("/api/status").json()["recogniser"]["state"] == "ready":
                break
            import time
            time.sleep(0.05)
        r = c.post("/api/recognise", files={"video": ("try.webm", b"x", "video/webm")})
        assert r.status_code == 200
        j = r.json()
        assert j["verdict"] == "word" and j["word"] == "mother" and j["urdu"] == "ماں"
        assert j["top"][0][:3] == ["mother", 91.0, "mother"]


def test_IT22_sign_to_text_words_to_try(settings):
    """GET /api/recognise/words: Ali's demo words, or an empty list when his file is not there."""
    with client(settings) as c:
        words = c.get("/api/recognise/words").json()
        assert isinstance(words, list)
        assert all(isinstance(w["word"], str) and isinstance(w["video"], bool) for w in words)
        for w in words:
            if w["video"]:
                assert c.get(f"/api/video/{w['word']}").status_code == 200


def test_IT23_links_for_a_shared_dashboard(settings):
    """GET /api/links: a dict (empty unless share_rumooz.bat has written the text-to-sign link)."""
    with client(settings) as c:
        assert isinstance(c.get("/api/links").json(), dict)
