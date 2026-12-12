"""pytest setup for the text-to-sign backend tests. Run from text-to-sign/:  python -m pytest backend/tests -v"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import config  # noqa: E402

CLIPS_V4 = config.DATA_DIR / "clips_v4"
CLIPS_MIKO = config.DATA_DIR / "clips_v4_miko"
HFAD_CLIPS = config.DATA_DIR / "hfad" / "clips"
SCHEMA = config.SHARED_DIR / "clip.schema.json"


def need(path):
    """skip a data test when the (git-ignored) data folder is not on this computer"""
    if not Path(path).exists():
        pytest.skip(f"{path} not found - copy data/ from a teammate (README step 4)")
    return Path(path)


@pytest.fixture(scope="session")
def schema():
    return json.loads(SCHEMA.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def v4_index():
    return json.loads((need(CLIPS_V4) / "clips_index.json").read_text(encoding="utf-8"))
