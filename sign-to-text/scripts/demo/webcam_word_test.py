"""Laptop test of the word model with a webcam (run by the EXTRACTION environment, .venv-tasks: MediaPipe, no torch).

    .venv-tasks\\Scripts\\python -I scripts\\demo\\webcam_word_test.py                 the camera
    .venv-tasks\\Scripts\\python -I scripts\\demo\\webcam_word_test.py --video X.mp4   a video file instead (a check)

Camera: stand so that head, shoulders and both hands are in the picture, hands down. Press SPACE, sign ONE word,
put the hands down again, press SPACE. The points are taken from the recorded frames with the same MediaPipe
settings as the training data (scripts/tasks_reextract.py), then scripts/demo/word_predictor.py (the training
environment, started by this script) answers. Q or Esc ends. The picture shown is mirrored for comfort; the frames
used are not. Only points are saved (data/raw/live_test/, git-ignored), never the video.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MODEL = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-x/psl_sent_x_runs/X1_p0_ALL_27658/model.pt"
TASK = ROOT / "models/mediapipe/holistic_landmarker.task"
TRAIN_PY = ROOT / ".venv/Scripts/python.exe"
OUT = ROOT / "data/raw/live_test"
MAX_SECONDS = 8.0


def options(fast: bool):
    import tasks_reextract as T
    o = T.make_options(str(TASK))
    if fast:                       # not the training settings: no masks, no blendshapes (quicker)
        o.output_face_blendshapes = False
        o.output_pose_segmentation_masks = False
    return o


def points_of(frames, t_ms, opts) -> dict:
    """frames: list of BGR pictures; t_ms: their times (rising). -> xy75 (T, 75, 2), vis (T, 33)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarker

    import tasks_reextract as T
    xy = np.full((len(frames), 75, 2), np.nan, dtype=np.float32)
    vis = np.zeros((len(frames), 33), dtype=np.float32)
    last = -1
    with HolisticLandmarker.create_from_options(opts) as lmk:
        for i, bgr in enumerate(frames):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t = max(int(round(t_ms[i])), last + 1)
            last = t
            res = lmk.detect_for_video(img, t)
            pose = res.pose_landmarks or []
            xy[i, 0:33] = T.xyz(pose, 33)[:, :2]
            if pose:
                vis[i] = [p.visibility if p.visibility is not None else 0.0 for p in pose[:33]]
            xy[i, 33:54] = T.xyz(res.left_hand_landmarks, 21)[:, :2]
            xy[i, 54:75] = T.xyz(res.right_hand_landmarks, 21)[:, :2]
            del res, img
    return {"xy75": xy, "vis": vis}


class Predictor:
    def __init__(self, model: Path, closed: Path | None):
        cmd = [str(TRAIN_PY), "-I", str(ROOT / "scripts/demo/word_predictor.py"), "--model", str(model)]
        if closed:
            cmd += ["--closed", str(closed)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.info = self._read()
        if not self.info.get("ready"):
            raise RuntimeError(f"the answer side did not start: {self.info}")

    def _read(self) -> dict:
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("the answer side ended")
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    def ask(self, path: Path) -> dict:
        self.p.stdin.write(str(path) + "\n")
        self.p.stdin.flush()
        return self._read()

    def close(self) -> None:
        try:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            self.p.kill()


def answer_clip(pred: Predictor, frames, t_ms, fps: float, opts, name: str) -> dict:
    t0 = time.time()
    pts = points_of(frames, t_ms, opts)
    h, w = frames[0].shape[:2]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.npz"
    np.savez_compressed(path, xy75=pts["xy75"], vis=pts["vis"], t_ms=np.asarray(t_ms, dtype=np.float64),
                        fps=np.float64(fps), width=np.int32(w), height=np.int32(h))
    r = pred.ask(path)
    hands = ~np.isnan(pts["xy75"][:, 33:75, 0]).reshape(len(frames), 2, 21).all(-1)
    r.update({"file": path.name, "frames": len(frames), "fps": round(fps, 1), "seconds": round(time.time() - t0, 1),
              "frames_with_a_hand": int(hands.any(1).sum()),
              "frames_with_shoulders": int((~np.isnan(pts["xy75"][:, [11, 12], 0])).all(1).sum())})
    return r


def show(r: dict) -> str:
    if not r.get("ok"):
        return f"could not answer: {r.get('error')}"
    def nm(w):                      # 'w34:old' -> 'old' (a source mark in the sign list, not part of the word)
        return w.split(":", 1)[1] if w.split(":", 1)[0] in ("w34", "cslr", "hfad", "psl") and ":" in w else w
    s = " | ".join(f"{nm(w)} {p:.0f}%" for w, p in r["top"])
    if r.get("closed_top"):
        s += "   [among the 79 best-known words: " + ", ".join(f"{nm(w)} {p:.0f}%" for w, p in r["closed_top"]) + "]"
    return s


def run_video(a, pred, opts) -> int:
    import cv2
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        print("cannot open", a.video)
        return 3
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    t_ms = [round(i * 1000.0 / fps) for i in range(len(frames))]
    r = answer_clip(pred, frames, t_ms, fps, opts, "video_" + Path(a.video).stem)
    print(f"{Path(a.video).name}: {show(r)}   ({r['frames']} frames, a hand in {r['frames_with_a_hand']}, {r['seconds']} s)")
    return 0


def run_camera(a, pred, opts) -> int:
    import cv2
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("cannot open the camera", a.camera)
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "answers.csv"
    new = not log.exists()
    lf = open(log, "a", newline="", encoding="utf-8")
    lw = csv.writer(lf)
    if new:
        lw.writerow(["time", "file", "frames", "fps", "frames_with_a_hand", "answers", "among_81"])
    rec, frames, times, last, n = False, [], [], "SPACE = start, sign one word, SPACE = stop. Q = end.", 0
    win = "Rumooz word test"
    while True:
        ok, f = cap.read()
        if not ok:
            print("the camera gave no picture")
            break
        now = time.perf_counter()
        if rec:
            frames.append(f.copy())
            times.append(now)
            if now - times[0] > MAX_SECONDS:
                rec = False
        view = cv2.flip(f, 1)
        if rec:
            cv2.circle(view, (25, 25), 10, (0, 0, 255), -1)
            cv2.putText(view, f"recording {now - times[0]:.1f} s", (45, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        for i, part in enumerate([last[j:j + 70] for j in range(0, min(len(last), 210), 70)]):
            cv2.putText(view, part, (8, view.shape[0] - 50 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(view, part, (8, view.shape[0] - 50 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, view)
        k = cv2.waitKey(1) & 0xFF
        stop_now = (not rec) and len(frames) > 0
        if k in (ord("q"), 27):
            break
        if k == 32:
            if not rec:
                rec, frames, times = True, [], []
                continue
            rec, stop_now = False, True
        if stop_now:
            if len(frames) < 8:
                last = "too short, try again (SPACE)"
            else:
                wait = view.copy()
                cv2.putText(wait, "reading the sign ...", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.imshow(win, wait)
                cv2.waitKey(1)
                t_ms = [(t - times[0]) * 1000.0 for t in times]
                fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
                n += 1
                r = answer_clip(pred, frames, t_ms, fps, opts, time.strftime("live_%Y%m%d_%H%M%S"))
                last = show(r)
                print(f"{n}. {last}   ({r['frames']} frames at {r['fps']} fps, a hand in {r['frames_with_a_hand']}, "
                      f"shoulders in {r['frames_with_shoulders']}, {r['seconds']} s)")
                lw.writerow([time.strftime("%H:%M:%S"), r.get("file"), r.get("frames"), r.get("fps"),
                             r.get("frames_with_a_hand"), json.dumps(r.get("top")), json.dumps(r.get("closed_top"))])
                lf.flush()
            frames, times = [], []
    cap.release()
    cv2.destroyAllWindows()
    lf.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None, help="answer one video file and end (a check of the pipeline)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--closed", default=str(ROOT / "configs/demo/words81.json"))
    ap.add_argument("--fast", action="store_true", help="quicker point finding (not exactly the training settings)")
    a = ap.parse_args()
    closed = Path(a.closed) if a.closed and Path(a.closed).exists() else None
    print("loading the word model ...")
    pred = Predictor(Path(a.model), closed)
    print(f"ready: {pred.info['words']} words" + (f", {pred.info['closed']} in the short list" if pred.info["closed"] else ""))
    opts = options(a.fast)
    try:
        return run_video(a, pred, opts) if a.video else run_camera(a, pred, opts)
    finally:
        pred.close()


if __name__ == "__main__":
    raise SystemExit(main())
