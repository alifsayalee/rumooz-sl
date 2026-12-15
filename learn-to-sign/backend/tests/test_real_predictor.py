"""The recogniser slot with Ali's REAL answer server (sign-to-text/scripts/demo/word_predictor.py).

Needs a Python with torch (LEARN_TRAIN_PYTHON, default sign-to-text/.venv). The model file is made here
with random weights and the real 6,420-sign list, so the answers mean nothing: the test checks the
connection (start, one clip in, the answer format out), not the recognition. Skipped without torch.
"""
import json
import subprocess
from pathlib import Path

import pytest

from clips import clip
from scorer.config import SIGN_TO_TEXT, load_settings
from scorer.points import save_npz
from scorer.recogniser import Recogniser

MAKE_MODEL = """
import sys, json, torch
sys.path.insert(0, sys.argv[1])
from rumooz_ml.psl_sent.model import SignCTC
tokens = json.load(open(sys.argv[1] + '/configs/psl_sent/d_vocab.json', encoding='utf-8'))['tokens']
torch.manual_seed(0)
torch.save({'tokens': tokens, 'model_kwargs': {}, 'state_dict': SignCTC(len(tokens)).state_dict()}, sys.argv[2])
"""


def has_torch(python: Path) -> bool:
    return python.exists() and subprocess.run([str(python), "-c", "import torch"], capture_output=True).returncode == 0


def test_IT20_real_word_predictor_answers_through_the_slot(tmp_path, monkeypatch):
    python = load_settings().train_python
    if not has_torch(python):
        pytest.skip(f"no Python with torch at {python}")
    model = tmp_path / "random_model.pt"
    subprocess.run([str(python), "-c", MAKE_MODEL, str(SIGN_TO_TEXT), str(model)], check=True)
    monkeypatch.setenv("LEARN_WORD_MODEL", str(model))
    rec = Recogniser.from_settings(load_settings())
    rec.start()
    try:
        assert rec.ready, rec.error
        assert rec.status()["words"] == 6420
        answer = rec.score(save_npz(clip(), tmp_path / "try.npz"))
    finally:
        rec.close()
    assert answer["ok"], answer
    assert len(answer["top"]) == 5
    shares = [p for _, p in answer["top"]]
    assert shares == sorted(shares, reverse=True) and 0 <= shares[0] <= 100
    json.dumps(answer)
