"""
Central settings for the PSL avatar backend.

Every path can be overridden with an environment variable, so the (large) data
folder can live on another drive, e.g. on Windows:
    set PSL_DATA_DIR=D:\\psl_data
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # text-to-sign/
DATA_DIR = Path(os.environ.get("PSL_DATA_DIR", ROOT / "data"))

RAW_DIR = DATA_DIR / "raw" / "psl_dictionary"          # scraper output (videos + manifest)
LANDMARKS_DIR = DATA_DIR / "landmarks"                 # raw MediaPipe output, one .npz per video
CLIPS_DIR = DATA_DIR / "clips"                         # final animation clips (.json) for the frontend
DEBUG_DIR = DATA_DIR / "debug"                         # overlay videos, plots

MODELS_DIR = Path(os.environ.get("PSL_MODELS_DIR", ROOT / "backend" / "pipeline" / "models"))
SHARED_DIR = ROOT / "shared"
REST_POSE_FILE = SHARED_DIR / "rest_pose.json"         # skeleton rest pose (from tools/extract_rest_pose.py)

# ---- extraction -------------------------------------------------------------
MAX_EXTRACT_FPS = 30          # 50 fps videos are processed at 25 fps (every 2nd frame)
POSE_MODEL = "pose_landmarker_full.task"   # or pose_landmarker_heavy.task (slower, a bit more accurate)
HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_landmarker.task"        # optional; if missing, face is skipped

# ---- cleaning ---------------------------------------------------------------
CLIP_FPS = 30                 # all clips are resampled to this
MAX_GAP_FILL_S = 0.4          # fill missing-hand gaps up to this long (seconds)
SMOOTH_SIGMA_S = 0.035        # gaussian smoothing of landmarks (seconds)
FADE_BRIGHTNESS_RATIO = 0.85  # frames darker than 85% of median brightness = fade in/out

# ---- clip format --------------------------------------------------------------
CLIP_FORMAT_VERSION = 1
