r"""HFAD dictionary replications (sign-language-datasets, landmarks by the maintainer) -> our npz.

Source: release v0.0.4 of sign-language-translator/sign-language-datasets, one archive per
person and camera angle, e.g.
  pk-hfad-1_person205_front.landmarks-mediapipe-v1m2p3-holistic-json.zip   (788 JSON files)
Each JSON: metadata (size, description, model, ...) and frames[] with timestamp_ms,
pose_landmarks (33: x, y, z, visibility, presence), left/right_hand_landmarks (21: x, y, z),
face_landmarks (478), world landmarks, blendshapes and a segmentation mask. Coordinates are
normalised image coordinates. The maintainer ran the MediaPipe Tasks HolisticLandmarker
(model 1.2.3), which is NOT our legacy Holistic extractor.

We keep pose, both hands and the first 468 face points (the Tasks face mesh is the legacy 468
plus 10 iris points) in our (T, 543, 3) layout. A missing part (empty list) becomes NaN.
Nothing else is read: no masks, no world landmarks, no blendshapes.

    .venv\Scripts\python -I scripts\hfad_rep_to_npz.py --zip <archive.zip> --signer person205 --angle front
writes data/landmarks/hfad_rep/<signer>_<angle>/pk-hfad-1_<gloss>.npz and manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import FACE, LHAND, POSE, RHAND, empty_clip  # noqa: E402
from rumooz_ml.landmarks_io import save_clip_v2, validate_clip  # noqa: E402

NAME = re.compile(r"^(pk-hfad-1_(.+)_(person\d+)_([a-z-]+))\.landmarks-mediapipe-v1m2p3-holistic\.json$")


def xyz(points, n):
    """List of {x, y, z, ...} -> (n, 3) float32; an empty or missing list -> NaN."""
    if not points:
        return np.full((n, 3), np.nan, dtype=np.float32)
    if len(points) < n:
        raise ValueError(f"expected at least {n} points, got {len(points)}")
    return np.array([[p["x"], p["y"], p["z"]] for p in points[:n]], dtype=np.float32)


def wrist_match(lm, hand_sl, pose_idx):
    """Share of frames where this hand's wrist is nearer its own pose wrist than the other one."""
    hw, pw = lm[:, hand_sl.start, :2], lm[:, pose_idx, :2]
    ok = ~np.isnan(hw).any(1) & ~np.isnan(pw).any(1)
    if not ok.any():
        return None
    other = 16 if pose_idx == 15 else 15
    d_same = np.linalg.norm(hw[ok] - pw[ok], axis=1)
    d_other = np.linalg.norm(hw[ok] - lm[ok, other, :2], axis=1)
    return float((d_same < d_other).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--signer", required=True, help="e.g. person205 (must match the file names)")
    ap.add_argument("--angle", required=True, help="e.g. front (must match the file names)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / "data" / "landmarks" / "hfad_rep" / f"{args.signer}_{args.angle}"
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.zip)
    rows, skipped = [], []
    for info in sorted(z.infolist(), key=lambda i: i.filename):
        m = NAME.match(Path(info.filename).name)
        if not m or m.group(3) != args.signer or m.group(4) != args.angle:
            skipped.append(info.filename)
            continue
        stem, gloss = m.group(1), m.group(2)
        d = json.loads(z.read(info))
        meta_in, frames = d["metadata"], d["frames"]
        assert meta_in["description"] == stem, (meta_in["description"], stem)
        T = len(frames)
        lm = empty_clip(T)
        vis = np.full((T, 33), np.nan, dtype=np.float32)
        t_ms = np.zeros(T, dtype=np.float64)
        for t, fr in enumerate(frames):
            t_ms[t] = fr["timestamp_ms"]
            pose = fr.get("pose_landmarks") or []
            lm[t, POSE] = xyz(pose, 33)
            if pose:
                vis[t] = [p["visibility"] for p in pose[:33]]
            lm[t, LHAND] = xyz(fr.get("left_hand_landmarks"), 21)
            lm[t, RHAND] = xyz(fr.get("right_hand_landmarks"), 21)
            lm[t, FACE] = xyz(fr.get("face_landmarks"), 468)
        # timestamps are rounded to whole ms (0, 33, 67, ...), so use the whole span, not one step
        span = float(t_ms[-1] - t_ms[0]) if T > 1 else 0.0
        fps = 1000.0 * (T - 1) / span if span > 0 else float("nan")
        rate = {k: float((~np.isnan(lm[:, sl, 0]).all(axis=1)).mean()) for k, sl in
                (("pose_rate", POSE), ("left_hand_rate", LHAND), ("right_hand_rate", RHAND), ("face_rate", FACE))}
        meta = {"source_video": stem, "dataset": "HFAD dictionary replication (sign-language-datasets v0.0.4)",
                "fps": round(fps, 3), "n_frames": T,
                "width": int(meta_in["size"]["width"]), "height": int(meta_in["size"]["height"]),
                "landmark_model": f"{meta_in['model']} (MediaPipe Tasks; extracted by the dataset maintainer)",
                "layout": "pose33|lhand21|rhand21|face468 (first 468 of 478), NaN=missing",
                "signer": args.signer, "camera_angle": args.angle, "gloss": gloss, **rate,
                "lhand_wrist_match": wrist_match(lm, LHAND, 15), "rhand_wrist_match": wrist_match(lm, RHAND, 16)}
        path = out / f"pk-hfad-1_{gloss}.npz"
        save_clip_v2(path, lm, meta, vis=np.nan_to_num(vis, nan=0.0), t_ms=t_ms)
        err = validate_clip(path)
        rows.append({"file": path.name, "gloss": gloss, "signer": args.signer, "camera_angle": args.angle,
                     "n_frames": T, "fps": round(fps, 2), "duration_s": round(float(t_ms[-1] - t_ms[0]) / 1000.0, 2) if T else 0.0,
                     "width": meta["width"], "height": meta["height"],
                     **{k: round(v, 3) for k, v in rate.items()},
                     "lhand_wrist_match": meta["lhand_wrist_match"], "rhand_wrist_match": meta["rhand_wrist_match"],
                     "validate": err or "ok"})
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r["file"] for r in rows if r["validate"] != "ok"]
    print(f"wrote {len(rows)} clips to {out}; skipped {len(skipped)} entries; validate failures: {len(bad)}")
    for name in bad[:10]:
        print("  FAIL", name)


if __name__ == "__main__":
    main()
