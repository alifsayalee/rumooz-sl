"""Extract MediaPipe Holistic landmarks from videos into our (T, 543, 3) layout.

Run in .venv-extract (Python 3.11, mediapipe 0.10.21):

    .venv-extract\\Scripts\\python scripts\\extract_landmarks.py ^
        --videos data\\raw\\psl_dictionary --out data\\landmarks\\psl_dictionary --workers 2

Backends
- `legacy` (DEFAULT, M1 decision): `mp.solutions.holistic.Holistic(static_image_mode=False,
  model_complexity=2)`, every frame at the native fps. This is exactly what OpenHands used
  to make the INCLUDE pose files its checkpoints were trained on
  (third_party/OpenHands/openhands/datasets/pipelines/generate_pose.py), so our landmarks
  match the pretrained model's input distribution. Needs mediapipe <= 0.10.21
  (0.10.3x removed `mp.solutions`).
- `tasks`: the handover's original Tasks-API `HolisticLandmarker` path (needs a
  `holistic_landmarker.task` file via --model). Kept for when the phone-side model is
  decided; not used in M1.

Output per video: `.npz` with `lm` float16 (T, 543, 3), order pose 33 | left hand 21 |
right hand 21 | face 468, MediaPipe normalised coords, NaN = not detected; and `meta`
(JSON string) with fps, n_frames, versions, detection rates.
Left/right are MediaPipe's labels (the SIGNER's left/right on non-mirrored video);
`lhand_wrist_match` checks that the left-hand wrist lies near pose landmark 15 (left wrist).

M1 changes vs the handover script (see docs/ml/M1_report.md):
- added the legacy backend (default) with model_complexity=2, as OpenHands;
- frames are streamed instead of loaded all at once (720p clips x workers would not fit in 7.7 GB RAM);
- meta now also records pose / face detection rates, frame size and the hand-wrist sanity check;
- the report file is written as one JSON line per video, plus a printed summary table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rumooz_ml.landmarks import FACE, LHAND, N_FACE, POSE, RHAND, empty_clip, save_clip  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _fill(dst: np.ndarray, lms, limit: int | None = None) -> None:
    """lms: list of landmarks (tasks API) or a NormalizedLandmarkList (legacy API)."""
    if lms is None:
        return  # stays NaN = not detected
    pts = getattr(lms, "landmark", lms)
    if not len(pts):
        return
    pts = pts[:limit] if limit else pts
    dst[: len(pts)] = [(p.x, p.y, p.z) for p in pts]


def _frames(video_path: str):
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def gen():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    return fps, n_est, (w, h), gen()


def extract_video(video_path: str, backend: str = "legacy", model_path: str | None = None,
                  model_complexity: int = 2) -> tuple[np.ndarray, dict]:
    import mediapipe as mp

    fps, n_est, (w, h), frames = _frames(video_path)
    rows = []  # per-frame (543, 3) arrays
    pose_vis = []
    t0 = time.time()

    if backend == "legacy":
        holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=model_complexity)
        model_name = f"mp.solutions.holistic model_complexity={model_complexity} (mediapipe {mp.__version__})"
        process = holistic.process
    elif backend == "tasks":
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions, RunningMode

        if not model_path:
            raise ValueError("--model is required for the tasks backend")
        opts = HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path),
                                         running_mode=RunningMode.VIDEO)
        holistic = HolisticLandmarker.create_from_options(opts)
        model_name = Path(model_path).name
        counter = {"i": 0}

        def process(rgb):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = holistic.detect_for_video(image, int(round(counter["i"] * 1000.0 / fps)))
            counter["i"] += 1
            return res
    else:
        raise ValueError(backend)

    try:
        for rgb in frames:
            res = process(rgb)
            fr = empty_clip(1)[0]
            _fill(fr[POSE], res.pose_landmarks)
            _fill(fr[LHAND], res.left_hand_landmarks)
            _fill(fr[RHAND], res.right_hand_landmarks)
            _fill(fr[FACE], res.face_landmarks, limit=N_FACE)
            rows.append(fr)
            pl = res.pose_landmarks
            pts = getattr(pl, "landmark", pl) if pl is not None else None
            pose_vis.append([getattr(p, "visibility", np.nan) for p in pts] if pts else [np.nan] * 33)
    finally:
        holistic.close()

    lm = np.stack(rows) if rows else empty_clip(0)
    T = len(lm)

    def rate(sl):
        return float((~np.isnan(lm[:, sl, 0]).all(axis=1)).mean()) if T else 0.0

    # sanity: MediaPipe's left hand should sit on pose landmark 15 (left wrist), right on 16
    def wrist_match(hand_sl, pose_idx):
        hw, pw = lm[:, hand_sl.start, :2], lm[:, pose_idx, :2]
        ok = ~np.isnan(hw).any(1) & ~np.isnan(pw).any(1)
        if not ok.any():
            return None
        d_same = np.linalg.norm(hw[ok] - pw[ok], axis=1)
        other = 16 if pose_idx == 15 else 15
        d_other = np.linalg.norm(hw[ok] - lm[ok, other, :2], axis=1)
        return float((d_same < d_other).mean())

    pv = np.asarray(pose_vis, dtype=np.float32)
    meta = {
        "source_video": str(video_path).replace("\\", "/"),
        "fps": float(fps),
        "n_frames": int(T),
        "n_frames_header": n_est,
        "width": w, "height": h,
        "mediapipe_version": mp.__version__,
        "landmark_model": model_name,
        "backend": backend,
        "layout": "pose33|lhand21|rhand21|face468, NaN=missing",
        "pose_rate": rate(POSE),
        "left_hand_rate": rate(LHAND),
        "right_hand_rate": rate(RHAND),
        "face_rate": rate(FACE),
        "pose_visibility_mean": float(np.nanmean(pv)) if np.isfinite(pv).any() else None,
        "lhand_wrist_match": wrist_match(LHAND, 15),
        "rhand_wrist_match": wrist_match(RHAND, 16),
        "seconds": round(time.time() - t0, 2),
    }
    return lm, meta


def _job(args: tuple) -> dict:
    video, out, backend, model, complexity = args
    try:
        lm, meta = extract_video(video, backend, model, complexity)
        save_clip(out, lm, meta)
        return {"video": video, "out": out, "ok": True, **meta}
    except Exception as exc:  # keep going; report at the end
        return {"video": video, "out": out, "ok": False, "error": repr(exc)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="folder of videos (searched recursively)")
    ap.add_argument("--out", required=True, help="output folder for .npz files (mirrors the video tree)")
    ap.add_argument("--backend", choices=["legacy", "tasks"], default="legacy")
    ap.add_argument("--model", default=None, help="holistic_landmarker.task (tasks backend only)")
    ap.add_argument("--model-complexity", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (pilot runs)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    vids = sorted(p for p in Path(a.videos).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if a.limit:
        vids = vids[: a.limit]
    jobs = []
    for v in vids:
        out = Path(a.out) / v.relative_to(a.videos).with_suffix(".npz")
        if out.exists() and not a.overwrite:
            continue
        jobs.append((str(v), str(out), a.backend, a.model, a.model_complexity))
    print(f"{len(jobs)} videos to process ({len(vids) - len(jobs)} already done)", flush=True)

    report = []
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(_job, jobs):
                report.append(r)
                print(("ok  " if r["ok"] else "ERR ") + r["video"], flush=True)
    else:
        for j in jobs:
            r = _job(j)
            report.append(r)
            print(("ok  " if r["ok"] else "ERR ") + r["video"], flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    with (Path(a.out) / "_extraction_report.jsonl").open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in report))
    print(f"{'video':60s} {'fps':>6s} {'T':>5s} {'pose':>5s} {'lh':>5s} {'rh':>5s} {'face':>5s} {'sec':>6s}")
    for r in report:
        if r["ok"]:
            print(f"{Path(r['video']).name:60s} {r['fps']:6.2f} {r['n_frames']:5d} {r['pose_rate']:5.2f} "
                  f"{r['left_hand_rate']:5.2f} {r['right_hand_rate']:5.2f} {r['face_rate']:5.2f} {r['seconds']:6.1f}")
        else:
            print(f"{Path(r['video']).name:60s} ERROR {r['error']}")
    bad = [r for r in report if not r["ok"]]
    print(f"done: {len(report) - len(bad)} ok, {len(bad)} failed")


if __name__ == "__main__":
    main()
