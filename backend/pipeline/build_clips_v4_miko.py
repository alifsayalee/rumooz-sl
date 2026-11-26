"""
Build pipeline-v4 clips tuned for the Miko avatar (frontend/public/avatar/miko.vrm).

    python backend/pipeline/build_clips_v4_miko.py             # same options as build_clips_v4.py
    python backend/pipeline/build_clips_v4_miko.py --workers 4

Why: clips store bone rotations, so any avatar can play any clip. But the last step (contact_v3,
"hands may not pass through each other") works in metres and was tuned for Jensen. Miko has the
same body but ~1.36x bigger hands, so Jensen's clips make Miko's hands overlap much more often.

This script runs exactly the v4 pipeline (clean_v4 -> retarget_v2 -> contact_v3) with:
  * Miko's skeleton:   shared/rest_pose_miko.json  (made with backend/tools/extract_rest_pose.py)
  * contact_v3 hand sizes and distances scaled by Miko's hand size / Jensen's hand size
By default only the videos that already have a Jensen v4 clip (data/clips_v4) are built, so both
avatars have the same signs; pass --videos / --category to choose others.
Output: data/clips_v4_miko/ (+ clips_index.json, review.json). Jensen's files are not touched:
shared/rest_pose.json, data/clips_v4 and all pipeline files stay as they are.
The frontend plays these clips when the avatar is Miko and Processing is "Complete signs (v4)".
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

REST_POSE_MIKO = config.SHARED_DIR / "rest_pose_miko.json"
os.environ.setdefault("PSL_CLIPS_V4_DIR", str(config.DATA_DIR / "clips_v4_miko"))   # read by build_clips_v4
import build_clips_v4 as v4  # noqa: E402

v4.PIPELINE = "v4.0-miko"


def hand_scale(rest_file):
    """Length wrist -> middle-finger knuckle, relative to Jensen's (shared/rest_pose.json)."""
    def length(f):
        p = json.loads(Path(f).read_text())["positions"]
        return np.mean([np.linalg.norm(np.subtract(p[f"{s}MiddleProximal"], p[f"{s}Hand"])) for s in ("left", "right")])
    return float(length(rest_file) / length(config.REST_POSE_FILE))


def use_miko():
    """Point retarget + contact_v3 at Miko's skeleton and scale the hand-size settings (this process only)."""
    import contact_v3
    import retarget
    if getattr(contact_v3, "_miko", False):
        return
    retarget.Retargeter.__init__.__defaults__ = (REST_POSE_MIKO,)
    contact_v3.Body.__init__.__defaults__ = (REST_POSE_MIKO,)
    k = hand_scale(REST_POSE_MIKO)
    for name in ("NEAR", "PALM_HALF", "PALM_HALF_THICK", "FINGER_R", "PASS_DEPTH", "MAX_PUSH"):
        setattr(contact_v3, name, getattr(contact_v3, name) * k)
    contact_v3._miko = True


_build_one_jensen = v4.build_one


def build_one(npz_path, meta):
    use_miko()            # runs in each worker process
    return _build_one_jensen(npz_path, meta)


v4.build_one = build_one

if __name__ == "__main__":
    if not REST_POSE_MIKO.exists():
        sys.exit(f"missing {REST_POSE_MIKO} - run: python backend/tools/extract_rest_pose.py "
                 f"frontend/public/avatar/miko.vrm  (with the output path {REST_POSE_MIKO})")
    print(f"Miko: hands {hand_scale(REST_POSE_MIKO):.2f}x Jensen's; skeleton {REST_POSE_MIKO.name}")
    if "--videos" not in sys.argv and "--category" not in sys.argv and "--index-only" not in sys.argv:
        jensen = sorted({p.stem for p in (config.DATA_DIR / "clips_v4").glob("*/*.json")})
        if jensen:
            print(f"building the {len(jensen)} videos that have a Jensen v4 clip")
            sys.argv += ["--videos", *jensen]
    v4.main()
