"""
Step 1 of the pipeline: video -> raw MediaPipe landmarks (.npz).

For every frame (videos above 30 fps are sub-sampled, e.g. 50 fps -> 25 fps) we run:
  * Pose Landmarker  : 33 body points (image coords + 3D "world" coords in metres)
  * Hand Landmarker  : 21 points per hand (image + 3D world coords)
  * Face Landmarker  : 52 blendshapes + head transform (optional, skipped if model missing)

Hands are assigned to the signer's LEFT / RIGHT by distance to the pose wrists,
NOT by MediaPipe's "handedness" label (that label assumes a mirrored selfie
camera, while the dictionary videos are not mirrored).

Output: data/landmarks/<category>/<video-name>.npz   (one per video, resumable)

Usage:
    python backend/pipeline/extract_landmarks.py --category english-alphabet
    python backend/pipeline/extract_landmarks.py --video data/raw/psl_dictionary/videos/101-english-alphabet/134-a_v1.mp4
    python backend/pipeline/extract_landmarks.py --category english-alphabet --force   # redo existing
    python backend/pipeline/extract_landmarks.py --workers 4    # how many videos at the same time

Videos are processed in parallel (one process per video, --workers at a time). Every video is
still processed exactly as before - from the first frame, with its own fresh trackers - so the
results are the same as a one-at-a-time run, only faster.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

LEFT, RIGHT = 0, 1                     # index into the hands arrays = signer's anatomical side
POSE_WRIST = {LEFT: 15, RIGHT: 16}     # MediaPipe pose indices (anatomical left / right wrist)


# --------------------------------------------------------------------------- models
class Landmarkers:
    """Creates the three MediaPipe Tasks landmarkers in VIDEO mode (tracking across frames)."""

    def __init__(self, pose_model=config.POSE_MODEL, use_face=True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        md = config.MODELS_DIR
        need = [md / pose_model, md / config.HAND_MODEL]
        missing = [p for p in need if not p.exists()]
        if missing:
            sys.exit("Missing model file(s):\n  " + "\n  ".join(map(str, missing)) +
                     "\nRun:  python backend/pipeline/download_models.py")
        video = vision.RunningMode.VIDEO

        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(md / pose_model)),
            running_mode=video, num_poses=1,
            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(md / config.HAND_MODEL)),
            running_mode=video, num_hands=2,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3))
        self.face = None
        if use_face and (md / config.FACE_MODEL).exists():
            self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(md / config.FACE_MODEL)),
                running_mode=video, num_faces=1,
                output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        elif use_face:
            print(f"  (no {config.FACE_MODEL} found - facial expressions will be skipped)")

    def close(self):
        for m in (self.pose, self.hands, self.face):
            if m is not None:
                m.close()


# --------------------------------------------------------------------------- helpers
def assign_hands(hand_wrists_px, pose_wrists_px, max_dist_px):
    """Return {hand_detection_index: LEFT/RIGHT} by nearest pose wrist."""
    n = len(hand_wrists_px)
    if n == 0 or pose_wrists_px is None:
        return {}
    d = np.array([[np.linalg.norm(hw - pose_wrists_px[s]) for s in (LEFT, RIGHT)] for hw in hand_wrists_px])
    out = {}
    if n == 1:
        s = int(np.argmin(d[0]))
        if d[0, s] < max_dist_px:
            out[0] = s
    else:
        # best of the two possible pairings of the first two detections
        a = d[0, LEFT] + d[1, RIGHT]
        b = d[0, RIGHT] + d[1, LEFT]
        pair = {0: LEFT, 1: RIGHT} if a <= b else {0: RIGHT, 1: LEFT}
        out = {i: s for i, s in pair.items() if d[i, s] < max_dist_px}
    return out


def extract_video(path, lm, max_fps=config.MAX_EXTRACT_FPS):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(fps_src / max_fps)))

    rows = {k: [] for k in ("frame", "pose_img", "pose_world", "hands_img", "hands_world",
                            "hand_score", "face_blend", "face_matrix", "brightness")}
    blend_names = None
    nan33_4 = np.full((33, 4), np.nan, np.float32)
    idx = -1
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = lm.mp.Image(image_format=lm.mp.ImageFormat.SRGB, data=rgb)
        ts = int(round(idx * 1000.0 / fps_src))

        # pose
        pr = lm.pose.detect_for_video(img, ts)
        if pr.pose_landmarks:
            p_img = np.array([[l.x, l.y, l.z, l.visibility] for l in pr.pose_landmarks[0]], np.float32)
            p_w = np.array([[l.x, l.y, l.z, l.visibility] for l in pr.pose_world_landmarks[0]], np.float32)
        else:
            p_img, p_w = nan33_4, nan33_4

        # hands
        hr = lm.hands.detect_for_video(img, ts)
        h_img = np.full((2, 21, 3), np.nan, np.float32)
        h_w = np.full((2, 21, 3), np.nan, np.float32)
        h_sc = np.zeros(2, np.float32)
        if hr.hand_landmarks:
            pw = None
            if not np.isnan(p_img[0, 0]):
                pw = {s: p_img[POSE_WRIST[s], :2] * (width, height) for s in (LEFT, RIGHT)}
                shoulder_px = np.linalg.norm((p_img[11, :2] - p_img[12, :2]) * (width, height))
            hw = [np.array([h[0].x * width, h[0].y * height]) for h in hr.hand_landmarks]
            for i, side in assign_hands(hw, pw, max_dist_px=0.8 * shoulder_px if pw else 0).items():
                h_img[side] = [[l.x, l.y, l.z] for l in hr.hand_landmarks[i]]
                h_w[side] = [[l.x, l.y, l.z] for l in hr.hand_world_landmarks[i]]
                h_sc[side] = hr.handedness[i][0].score if hr.handedness else 1.0

        # face (optional)
        fb, fm = None, np.full((4, 4), np.nan, np.float32)
        if lm.face is not None:
            fr = lm.face.detect_for_video(img, ts)
            if fr.face_blendshapes:
                if blend_names is None:
                    blend_names = [c.category_name for c in fr.face_blendshapes[0]]
                fb = np.array([c.score for c in fr.face_blendshapes[0]], np.float32)
                if fr.facial_transformation_matrixes:
                    fm = np.asarray(fr.facial_transformation_matrixes[0], np.float32)
        rows["face_blend"].append(fb)
        rows["face_matrix"].append(fm)

        small = cv2.resize(bgr, (64, 36))
        rows["brightness"].append(float(small.mean()))
        rows["frame"].append(idx)
        rows["pose_img"].append(p_img)
        rows["pose_world"].append(p_w)
        rows["hands_img"].append(h_img)
        rows["hands_world"].append(h_w)
        rows["hand_score"].append(h_sc)
    cap.release()

    nb = len(blend_names) if blend_names else 0
    face_blend = np.array([b if b is not None else np.full(nb, np.nan, np.float32)
                           for b in rows.pop("face_blend")], np.float32).reshape(len(rows["frame"]), nb)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["face_blend"] = face_blend
    out["blend_names"] = np.array(blend_names or [], dtype=str)
    out["fps_src"] = np.float32(fps_src)
    out["stride"] = np.int32(stride)
    out["size"] = np.array([width, height], np.int32)
    return out


# --------------------------------------------------------------------------- CLI
def load_manifest():
    mf = config.RAW_DIR / "manifest.jsonl"
    if not mf.exists():
        return []
    recs = {}
    for line in mf.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("local_path"):
            r["local_path"] = r["local_path"].replace("\\", "/")
            recs[r["local_path"]] = r      # last record wins (de-duplicates re-runs)
    return list(recs.values())


def landmark_path(video_path):
    video_path = Path(video_path)
    return config.LANDMARKS_DIR / video_path.parent.name / (video_path.stem + ".npz")


def default_workers():
    """Half the logical CPUs, at most 8: leaves room for MediaPipe's own threads and the rest of the PC."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def process_one(video, pose_model, use_face):
    """Extract one video with its own fresh trackers and save the .npz. Runs in a worker process."""
    t0 = time.time()
    lm = Landmarkers(pose_model, use_face=use_face)
    try:
        data = extract_video(video, lm)
    finally:
        lm.close()
    out = landmark_path(video)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")          # write to a temp file, then rename: never a half file
    np.savez_compressed(tmp, **data, video=str(video))
    tmp.replace(out)
    n = len(data["frame"])
    hand_ok = (~np.isnan(data["hands_img"][:, :, 0, 0])).mean(axis=0)
    return (f"{Path(video).name}: {n} frames, hands found L {hand_ok[0]:.0%} "
            f"R {hand_ok[1]:.0%}, {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", help="substring of the category folder, e.g. english-alphabet")
    ap.add_argument("--video", nargs="*", help="explicit video file(s)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="re-extract even if .npz exists")
    ap.add_argument("--pose-model", default=config.POSE_MODEL)
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help=f"videos processed at the same time (default on this PC: {default_workers()}; 1 = one by one)")
    args = ap.parse_args()

    if args.video:
        videos = [Path(v) for v in args.video]
    else:
        recs = load_manifest()
        if args.category:
            recs = [r for r in recs if args.category in r["local_path"]]
        videos = [config.RAW_DIR / r["local_path"] for r in recs]
        videos = [v for v in videos if v.exists()]
    if args.limit:
        videos = videos[: args.limit]
    todo = [v for v in videos if args.force or not landmark_path(v).exists()]
    print(f"{len(videos)} videos, {len(todo)} to extract")
    if not todo:
        return

    # check the model files once here, so a missing model gives one clear message
    Landmarkers(args.pose_model, use_face=not args.no_face).close()
    workers = max(1, min(args.workers, len(todo)))
    print(f"processing with {workers} worker(s)")
    t_start = time.time()
    done = 0
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(process_one, v, args.pose_model, not args.no_face): v for v in todo}
        for fut in as_completed(futures):
            done += 1
            try:
                print(f"[{done}/{len(todo)}] {fut.result()}", flush=True)
            except Exception as e:  # keep going with the other videos
                print(f"[{done}/{len(todo)}] FAIL {futures[fut].name}: {e}", flush=True)
        pool.shutdown()
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C). Finished videos are saved; run again to continue with the rest.")
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    el = time.time() - t_start
    print(f"extracted {done} videos in {el / 60:.1f} min ({el / max(done, 1):.1f}s per video on average)")


if __name__ == "__main__":
    main()
