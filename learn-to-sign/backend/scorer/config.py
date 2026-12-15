"""Where the learning module finds the files it uses.

Everything defaults to the places the team already uses in this repo, so on a laptop with
sign-to-text and text-to-sign set up nothing needs to be configured. Each path can be moved with an
environment variable (handy for tests and for a laptop where the data lives on another drive).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

LEARNING = Path(__file__).resolve().parents[2]       # learn-to-sign/ (this file is backend/scorer/config.py)
REPO = LEARNING.parent
SIGN_TO_TEXT = REPO / "sign-to-text"
TEXT_TO_SIGN = REPO / "text-to-sign"


def _path(env: str, default: Path) -> Path:
    v = os.environ.get(env)
    return Path(v) if v else default


def _first_existing(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    return paths[0]


def _python_in(venv: Path) -> Path:
    return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"


def _train_python() -> Path:
    """sign-to-text's training environment (Ali's laptop), else the small one setup_model.bat makes."""
    return _first_existing(_python_in(SIGN_TO_TEXT / ".venv"), _python_in(LEARNING / ".venv-model"))


@dataclass(frozen=True)
class Settings:
    # MediaPipe Tasks HolisticLandmarker: the exact file the training points were made with
    # (sign-to-text/docs/ml/HFAD_REP_PLAN.md: 13,683,609 bytes, SHA-256 e2dab611...50c3f8).
    task_model: Path
    # Ali's demo word model H5_MIX_front_ALL_27658 (Addendum 78). Not in git: shared outside the repo,
    # copied to learn-to-sign/models/model.pt.
    word_model: Path
    # A Python with torch; runs sign-to-text/scripts/demo/word_predictor.py.
    train_python: Path
    # Labels that are one sign (e.g. father / papa); their shares are added by word_predictor.py.
    same_sign: Path
    # HFAD reference videos, pk-hfad-1_<gloss>.mp4 (text-to-sign/backend/hfad/prepare_hfad.py puts them here).
    hfad_videos: Path
    # Points of each try (never the video). Git-ignored.
    tries_dir: Path
    # A first answer below this share (%) is "not sure". 40 is Ali's laptop-test value (kept 45 of his 48
    # signs); it is a starting point to be re-measured on learner recordings, not a tuned number.
    not_sure_pct: float = 40.0


def load_settings() -> Settings:
    return Settings(
        task_model=_path("LEARN_TASK_MODEL", SIGN_TO_TEXT / "models" / "mediapipe" / "holistic_landmarker.task"),
        word_model=_path("LEARN_WORD_MODEL", _first_existing(
            LEARNING / "models" / "model.pt",                       # where to put the file Ali shares
            SIGN_TO_TEXT / "data" / "raw" / "hfad_rep7" / "runs_h5" / "psl_sent_h5_runs" / "H5_MIX_front_ALL_27658"
            / "model.pt")),                                         # where it is on Ali's laptop
        train_python=_path("LEARN_TRAIN_PYTHON", _train_python()),
        same_sign=SIGN_TO_TEXT / "configs" / "demo" / "same_sign.json",
        hfad_videos=_path("LEARN_HFAD_VIDEOS", _first_existing(TEXT_TO_SIGN / "data" / "hfad" / "raw" / "videos",
                                                              SIGN_TO_TEXT / "data" / "raw" / "hfad")),
        tries_dir=_path("LEARN_TRIES_DIR", LEARNING / "data" / "tries"),
        not_sure_pct=float(os.environ.get("LEARN_NOT_SURE_PCT", "40")),
    )
