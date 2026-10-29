r"""PakSign / WLPSL (Naz et al., CVIU 2025) pose JSON -> our (T, 543, 3) landmark npz.

Source (shared by Dr. Neelma Naz, 29 Oct 2026; academic use, kept private):
  data/external/paksign/raw/PakSign_Pose.zip   PSL_Pose/P{1-5}_S{1-52}_V{1-5}/image_{i:05d}_keypoints.json
  data/external/paksign/raw/PSL_LabelFile.txt  Sample_id Class Start_frame End_frame (Class = S - 1)

Each JSON frame holds MediaPipe Holistic output (paper, section 4): pose_keypoints_3d (33 x 3),
hand_left_keypoints_3d / hand_right_keypoints_3d (21 x 3), normalised x, y, z; all zeros = not
detected. No face and no pose visibility. We map pose / left hand / right hand into our layout,
zeros -> NaN, face stays NaN.

Geometry: the paper says 1920x1080 iPhone video resized to 480x480. Body proportions only match
our sources (shoulder width / torso height, shoulder width / neck height) if the coordinates are
taken as SQUARE, so meta width = height = 480 (checked 29 Oct 2026; landscape or portrait are far off).
fps = 30 (paper). Frames are numbered 0..N-1 with no gaps.

    .venv\Scripts\python -I scripts\paksign_to_npz.py
writes data/landmarks/paksign/P1_S10_V1.npz ... and manifest.csv.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import LHAND, POSE, RHAND, empty_clip  # noqa: E402
from rumooz_ml.landmarks_io import save_clip_v2, validate_clip  # noqa: E402

RAW = ROOT / "data" / "external" / "paksign" / "raw"
OUT = ROOT / "data" / "landmarks" / "paksign"
FPS, WIDTH, HEIGHT = 30.0, 480, 480

# Table 2 of the paper (S1..S52), read from the PDF page image.
SIGNS = ["afraid", "allow", "angry", "appreciate", "ask", "autumn", "baby", "bank", "book", "broken",
         "brother", "calm", "child", "children", "climb", "cloud", "cold", "comb", "come", "complete",
         "computer", "daily", "difficult", "doctor", "door", "drink", "early", "eat", "fail", "fan",
         "father", "fight", "future", "happy", "home", "knock", "nice", "night", "open", "order",
         "pass", "read", "sad", "say", "scissors", "see", "sleep", "smile", "tomorrow", "turn off",
         "turn on", "you"]
MAYBE_SAME = {"nice": "good"}  # same Urdu word (achha); needs a same-sign check before use


def to_xyz(values, n):
    a = np.asarray(values, dtype=np.float32).reshape(n, 3)
    if not a.any():
        return np.full((n, 3), np.nan, dtype=np.float32)
    return a


def wrist_match(lm, hand_sl, pose_idx):
    hw, pw = lm[:, hand_sl.start, :2], lm[:, pose_idx, :2]
    ok = ~np.isnan(hw).any(1) & ~np.isnan(pw).any(1)
    if not ok.any():
        return None
    other = 16 if pose_idx == 15 else 15
    d_same = np.linalg.norm(hw[ok] - pw[ok], axis=1)
    d_other = np.linalg.norm(hw[ok] - lm[ok, other, :2], axis=1)
    return float((d_same < d_other).mean())


def main() -> None:
    ours = {r["english_label"].strip().lower(): r["word_id"]
            for r in csv.DictReader(open(ROOT / "configs" / "selected_100.csv", encoding="utf-8"))}
    labels = {}
    for line in (RAW / "PSL_LabelFile.txt").read_text().splitlines()[1:]:
        if line.strip():
            sid, cls, *_ = line.split()
            labels[sid] = int(cls)
    z = zipfile.ZipFile(RAW / "PakSign_Pose.zip")
    frames = defaultdict(dict)
    for n in z.namelist():
        m = re.match(r"PSL_Pose/(P(\d+)_S(\d+)_V(\d+))/image_(\d+)_keypoints\.json$", n)
        if m:
            frames[m.group(1)][int(m.group(5))] = n
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in sorted(frames, key=lambda s: [int(x) for x in re.findall(r"\d+", s)]):
        p, s, v = (int(x) for x in re.match(r"P(\d+)_S(\d+)_V(\d+)", sid).groups())
        assert labels[sid] == s - 1, sid
        idx = sorted(frames[sid])
        assert idx == list(range(len(idx))), f"{sid}: frame gaps"
        lm = empty_clip(len(idx))
        for t, i in enumerate(idx):
            d = json.loads(z.read(frames[sid][i]))
            lm[t, POSE] = to_xyz(d["pose_keypoints_3d"], 33)
            lm[t, LHAND] = to_xyz(d["hand_left_keypoints_3d"], 21)
            lm[t, RHAND] = to_xyz(d["hand_right_keypoints_3d"], 21)
        T = len(lm)
        rate = {k: float((~np.isnan(lm[:, sl, 0]).all(axis=1)).mean()) for k, sl in
                (("pose_rate", POSE), ("left_hand_rate", LHAND), ("right_hand_rate", RHAND))}
        word = SIGNS[s - 1]
        meta = {"source_video": f"PakSign/{sid}", "dataset": "PakSign (WLPSL, Naz et al. 2025)",
                "fps": FPS, "n_frames": T, "width": WIDTH, "height": HEIGHT,
                "landmark_model": "MediaPipe Holistic (PakSign authors; version and complexity unknown)",
                "layout": "pose33|lhand21|rhand21|face468, NaN=missing (no face in source)",
                "signer": f"P{p}", "sign": s, "repetition": v, "english_label": word,
                **rate, "face_rate": 0.0,
                "lhand_wrist_match": wrist_match(lm, LHAND, 15), "rhand_wrist_match": wrist_match(lm, RHAND, 16)}
        out = OUT / f"{sid}.npz"
        save_clip_v2(out, lm, meta, t_ms=np.arange(T) * 1000.0 / FPS)
        assert validate_clip(out) is None, sid
        rows.append({"sample": sid, "signer": f"P{p}", "sign": s, "repetition": v, "class": s - 1,
                     "english_label": word, "our_word_id": ours.get(word, ""),
                     "maybe_our_word": MAYBE_SAME.get(word, ""), "n_frames": T,
                     **{k: round(x, 3) for k, x in rate.items()},
                     "lhand_wrist_match": meta["lhand_wrist_match"], "rhand_wrist_match": meta["rhand_wrist_match"]})
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} clips to {OUT}")


if __name__ == "__main__":
    main()
