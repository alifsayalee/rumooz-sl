"""
Downloads the MediaPipe model files into backend/pipeline/models/.

    python backend/pipeline/download_models.py            # pose (full), hands, face
    python backend/pipeline/download_models.py --heavy    # also the slower, more accurate pose model
"""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "pose_landmarker_full.task": f"{BASE}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "hand_landmarker.task": f"{BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": f"{BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
HEAVY = {"pose_landmarker_heavy.task":
         f"{BASE}/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", action="store_true")
    args = ap.parse_args()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    todo = {**MODELS, **(HEAVY if args.heavy else {})}
    for name, url in todo.items():
        dst = config.MODELS_DIR / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"ok      {name}")
            continue
        print(f"download {name} ...", end=" ", flush=True)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
        print(f"{dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
