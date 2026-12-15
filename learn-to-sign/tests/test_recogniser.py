import json
import sys
from pathlib import Path

from scorer.config import load_settings
from scorer.recogniser import Recogniser

FAKE = Path(__file__).with_name("fake_predictor.py")


def fake():
    return Recogniser([sys.executable, "-I", str(FAKE)])


def test_UT20_missing_model_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv("LEARN_WORD_MODEL", str(tmp_path / "model.pt"))
    r = Recogniser.from_settings(load_settings())
    r.start()
    assert r.status()["state"] == "missing_model" and not r.ready


def test_UT21_protocol_one_line_in_one_line_out(tmp_path):
    npz = tmp_path / "a.npz"
    npz.write_bytes(b"")
    answer = {"ok": True, "top": [["mother", 80.0]]}
    npz.with_suffix(".answer.json").write_text(json.dumps(answer), encoding="utf-8")
    r = fake()
    r.start()
    try:
        assert r.ready and r.status()["words"] == 6420
        assert r.score(npz) == answer
    finally:
        r.close()
    assert r.state == "stopped"


def test_UT22_a_server_that_dies_is_reported():
    r = Recogniser([sys.executable, "-c", "pass"])
    r.start()
    assert r.state == "failed" and "ended" in r.error
