"""Video of one try -> body and hand points, made exactly like the recogniser's training points.

The points come from sign-to-text's own extractor settings (scripts/tasks_reextract.py, `make_options`
and `xyz`), imported, not copied, so the learning module cannot drift away from what the model was
trained on (project rule 5: training and the app use the same landmark model and version).

Layout (same as scripts/demo/webcam_word_test.py):
    xy75 (T, 75, 2)  x, y as fractions of the frame: pose 0-32 | left hand 33-53 | right hand 54-74; NaN = not found
    vis  (T, 33)     pose visibility (0 when no pose)
    t_ms (T,)        frame times in ms, rising
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SIGN_TO_TEXT

if str(SIGN_TO_TEXT / "scripts") not in sys.path:
    sys.path.insert(0, str(SIGN_TO_TEXT / "scripts"))
if str(SIGN_TO_TEXT) not in sys.path:
    sys.path.insert(0, str(SIGN_TO_TEXT))


@dataclass
class Clip:
    xy75: np.ndarray
    vis: np.ndarray
    t_ms: np.ndarray
    fps: float
    width: int
    height: int

    @property
    def n_frames(self) -> int:
        return int(self.xy75.shape[0])


def frame_times(pos_ms: list[float], fps_hint: float) -> tuple[np.ndarray, float]:
    """Frame times from the video's own time stamps; frame index / fps when those are missing or not rising.

    Browser recordings (MediaRecorder, webm) often carry no frame rate, or a wrong one, but every frame has
    a time stamp, so the stamps are preferred."""
    n = len(pos_ms)
    t = np.asarray(pos_ms, dtype=np.float64)
    if n >= 2 and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0):
        t = t - t[0]
        return t, float((n - 1) / (t[-1] / 1000.0))
    fps = fps_hint if fps_hint and 1.0 <= fps_hint <= 120.0 else 30.0
    return np.arange(n, dtype=np.float64) * 1000.0 / fps, float(fps)


def read_video(path: Path) -> tuple[list[np.ndarray], np.ndarray, float]:
    """All frames (BGR) of a video file, their times in ms and the frame rate."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open the video {Path(path).name}")
    fps_hint = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames, pos = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        pos.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    if not frames:
        raise ValueError("the video has no frames")
    t_ms, fps = frame_times(pos, fps_hint)
    return frames, t_ms, fps


def extract(frames: list[np.ndarray], t_ms: np.ndarray, fps: float, task_model: Path) -> Clip:
    """Run the HolisticLandmarker over the frames (VIDEO mode, one landmarker per clip, as in training)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarker

    import tasks_reextract as T

    n = len(frames)
    xy = np.full((n, 75, 2), np.nan, dtype=np.float32)
    vis = np.zeros((n, 33), dtype=np.float32)
    last = -1
    with HolisticLandmarker.create_from_options(T.make_options(str(task_model))) as lmk:
        for i, bgr in enumerate(frames):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            stamp = max(int(round(t_ms[i])), last + 1)          # the landmarker needs strictly rising ms
            last = stamp
            res = lmk.detect_for_video(image, stamp)
            pose = res.pose_landmarks or []
            xy[i, 0:33] = T.xyz(pose, 33)[:, :2]
            if pose:
                vis[i] = [p.visibility if p.visibility is not None else 0.0 for p in pose[:33]]
            xy[i, 33:54] = T.xyz(res.left_hand_landmarks, 21)[:, :2]
            xy[i, 54:75] = T.xyz(res.right_hand_landmarks, 21)[:, :2]
    h, w = frames[0].shape[:2]
    return Clip(xy, vis, np.asarray(t_ms, dtype=np.float64), float(fps), int(w), int(h))


def save_npz(clip: Clip, path: Path) -> Path:
    """The file format scripts/demo/word_predictor.py reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, xy75=clip.xy75, vis=clip.vis, t_ms=clip.t_ms, fps=np.float64(clip.fps),
                        width=np.int32(clip.width), height=np.int32(clip.height))
    return path


def load_npz(path: Path) -> Clip:
    with np.load(path, allow_pickle=False) as z:
        return Clip(np.asarray(z["xy75"], dtype=np.float32), np.asarray(z["vis"], dtype=np.float32),
                    np.asarray(z["t_ms"], dtype=np.float64), float(z["fps"]), int(z["width"]), int(z["height"]))


def as_overlay(clip: Clip) -> dict:
    """The points in a small JSON form for drawing over the learner's replay: per frame 75 [x, y] pairs
    (fractions of the frame, 3 decimals), null where a point was not found."""
    frames = []
    for f in clip.xy75:
        frames.append([None if not np.isfinite(p).all() else [round(float(p[0]), 3), round(float(p[1]), 3)]
                       for p in f])
    return {"t_ms": [round(float(t)) for t in clip.t_ms], "frames": frames}
