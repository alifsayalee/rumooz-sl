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

MODEL = ROOT / "data/raw/hfad_rep7/runs_h5/psl_sent_h5_runs/H5_MIX_front_ALL_27658/model.pt"   # Addendum 78 (Ali, 11 Dec)
OLD_MODEL = ROOT / "results/kaggle_alifsayali_rumooz-psl-sent-x/psl_sent_x_runs/X1_p0_ALL_27658/model.pt"   # until 11 Dec
TASK = ROOT / "models/mediapipe/holistic_landmarker.task"
TRAIN_PY = ROOT / ".venv/Scripts/python.exe"
OUT = ROOT / "data/raw/live_test"
MAX_SECONDS = 8.0
GROUPS = ROOT / "configs/demo/same_sign.json"   # labels that are one sign (a signer confirmed them): shares are added
NOT_SURE = 40.0            # first answer under this share (%) = "not sure". Chosen from Ali's first session (6 Dec): keeps 45 of his 48.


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
        if GROUPS.exists():
            cmd += ["--groups", str(GROUPS)]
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


def sure(r: dict) -> bool:
    """The first answer has at least NOT_SURE % of the share."""
    return bool(r.get("ok") and r.get("top") and float(r["top"][0][1]) >= NOT_SURE)


def same_sign_name(word: str) -> str:
    """'papa' -> 'father' when configs/demo/same_sign.json puts them in one group (the name that is shown)."""
    if GROUPS.exists():
        for g in json.loads(GROUPS.read_text(encoding="utf-8"))["groups"]:
            if word in g["tokens"]:
                return str(g["show"])
    return word


def show(r: dict) -> str:
    if not r.get("ok"):
        return f"could not answer: {r.get('error')}"
    def nm(w):                      # 'w34:old' -> 'old' (a source mark in the sign list, not part of the word)
        return w.split(":", 1)[1] if w.split(":", 1)[0] in ("w34", "cslr", "hfad", "psl") and ":" in w else w
    s = " | ".join(f"{nm(w)} {p:.0f}%" for w, p in r["top"])
    if not sure(r):
        s = "NOT SURE (best guesses: " + s + ")"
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


PRE_FRAMES = 10            # rest frames kept before the hands come up
QUIET_SECONDS = 0.6        # no hand for this long = the sign has ended
MIN_HAND_FRAMES = 6
REST_Y = 0.95              # a hand whose wrist is below this line (the very bottom edge) counts as resting


def base_name(w: str) -> str:
    """'w34:old' -> 'old'; 'i (me)' -> 'i'; 'noon [calendar-time]' -> 'noon'."""
    if ":" in w and w.split(":", 1)[0] in ("w34", "cslr", "hfad", "psl"):
        w = w.split(":", 1)[1]
    return w.split(" (")[0].split(" [")[0].strip().lower()


def run_live(a, pred, opts) -> int:
    """Live: the points are found on every camera frame; a sign starts when a hand comes up and ends when no hand
    has been seen for QUIET_SECONDS; the answer is shown at once. TAB = next suggested word to sign (the target),
    letters / Backspace = type a target, SPACE = start or end a sign by hand, Esc = end."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarker

    import tasks_reextract as T
    sugg = []
    sp = ROOT / "configs/demo/recommended.json"
    if sp.exists():
        sugg = json.loads(sp.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("cannot open the camera", a.camera)
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "answers_live.csv"
    new = not log.exists()
    lf = open(log, "a", newline="", encoding="utf-8")
    lw = csv.writer(lf)
    if new:
        lw.writerow(["time", "file", "target", "verdict", "frames", "fps", "frames_with_a_hand", "answers", "among_79"])
    win = "Rumooz word test (live)"
    target, si = "", -1
    rows, signing, hand_run, last_hand_t, seg_start, forced = [], False, 0, 0.0, 0, False
    last, verdict_txt = "Bring your hands up and sign one word. TAB = next suggested word. Esc = end.", ""
    n_try = n_right = n_five = n_unsure = 0
    t0 = time.perf_counter()
    last_ms, fps_show, tick = -1, 0.0, []
    print("live: TAB = next suggested word, type letters for another target, SPACE = start / end by hand, Esc = end", flush=True)
    with HolisticLandmarker.create_from_options(opts) as lmk:
        while True:
            ok, f = cap.read()
            if not ok:
                print("the camera gave no picture", flush=True)
                break
            now = time.perf_counter()
            ms = max(int(round((now - t0) * 1000.0)), last_ms + 1)
            last_ms = ms
            res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), ms)
            xy = np.full((75, 2), np.nan, dtype=np.float32)
            vis = np.zeros(33, dtype=np.float32)
            pose = res.pose_landmarks or []
            xy[0:33] = T.xyz(pose, 33)[:, :2]
            if pose:
                vis[:] = [q.visibility if q.visibility is not None else 0.0 for q in pose[:33]]
            xy[33:54] = T.xyz(res.left_hand_landmarks, 21)[:, :2]
            xy[54:75] = T.xyz(res.right_hand_landmarks, 21)[:, :2]
            del res
            hand = bool(any((not np.isnan(xy[w0, 1])) and xy[w0, 1] < REST_Y for w0 in (33, 54)))
            rows.append((xy, vis, float(ms), hand))
            tick.append(now)
            tick = tick[-20:]
            if len(tick) > 1:
                fps_show = (len(tick) - 1) / (tick[-1] - tick[0])
            end_now = False
            if not signing:
                hand_run = hand_run + 1 if hand else 0
                if hand_run >= 3:
                    signing, forced = True, False
                    seg_start = max(0, len(rows) - hand_run - PRE_FRAMES)
                    last_hand_t = now
                elif len(rows) > 60:
                    rows = rows[-40:]
            else:
                if hand:
                    last_hand_t = now
                dur = (rows[-1][2] - rows[seg_start][2]) / 1000.0
                if (not forced and now - last_hand_t >= QUIET_SECONDS) or dur > MAX_SECONDS:
                    end_now = True
            view = cv2.flip(f, 1)
            head = f"Sign: {target}" if target else "No target word (TAB = next suggested word)"
            lines_top = [head, f"{'SIGNING' if signing else 'watching'}   {fps_show:.0f} frames a second" +
                         (f"   right {n_right} of {n_try} (in first five {n_five})" if n_try else "")]
            for i, part in enumerate(lines_top):
                col = (0, 0, 255) if (i == 1 and signing) else (255, 255, 255)
                cv2.putText(view, part, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(view, part, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
            text = (verdict_txt + "  " + last).strip()
            for i, part in enumerate([text[j:j + 72] for j in range(0, min(len(text), 216), 72)]):
                cv2.putText(view, part, (8, view.shape[0] - 52 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(view, part, (8, view.shape[0] - 52 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow(win, view)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            if k == 9 and sugg:
                si = (si + 1) % len(sugg)
                target = sugg[si]["word"]
                print(f"target: {target}   {sugg[si].get('url', '')}", flush=True)
            elif k == 8:
                target = target[:-1]
            elif k == 32:
                if not signing:
                    signing, forced, seg_start, last_hand_t = True, True, max(0, len(rows) - PRE_FRAMES), now
                else:
                    end_now = True
            elif (ord("a") <= k <= ord("z")) or k in (ord("-"), ord("'")) or (ord("0") <= k <= ord("9")):
                target += " " if k == ord("-") else chr(k)
            if end_now:
                seg = rows[seg_start:]
                signing, hand_run, forced = False, 0, False
                rows = []
                n_hand = sum(1 for r in seg if r[3])
                if n_hand < MIN_HAND_FRAMES:
                    continue
                t_ms = [r[2] - seg[0][2] for r in seg]
                fps = (len(seg) - 1) / max((t_ms[-1] - t_ms[0]) / 1000.0, 1e-6)
                name = time.strftime("live_%Y%m%d_%H%M%S")
                path = OUT / f"{name}.npz"
                np.savez_compressed(path, xy75=np.stack([r[0] for r in seg]), vis=np.stack([r[1] for r in seg]),
                                    t_ms=np.asarray(t_ms, dtype=np.float64), fps=np.float64(fps),
                                    width=np.int32(f.shape[1]), height=np.int32(f.shape[0]))
                r = pred.ask(path)
                last = show(r)
                verdict = ""
                if r.get("ok") and target:
                    names = [base_name(w) for w, _ in r["top"]]
                    tg = same_sign_name(target.strip().lower())
                    n_try += 1
                    if not sure(r):
                        verdict, n_unsure = "NOT SURE", n_unsure + 1
                    elif names and names[0] == tg:
                        verdict, n_right, n_five = "RIGHT", n_right + 1, n_five + 1
                    elif tg in names:
                        verdict, n_five = "IN FIRST FIVE", n_five + 1
                    else:
                        verdict = "WRONG"
                verdict_txt = verdict
                print(f"[{time.strftime('%H:%M:%S')}] target {target or '-'} -> {verdict or '-'} | {last}   "
                      f"({len(seg)} frames at {fps:.1f} a second, a hand in {n_hand})", flush=True)
                lw.writerow([time.strftime("%H:%M:%S"), path.name, target, verdict, len(seg), round(fps, 1), n_hand,
                             json.dumps(r.get("top")), json.dumps(r.get("closed_top"))])
                lf.flush()
    cap.release()
    cv2.destroyAllWindows()
    lf.close()
    if n_try:
        print(f"score: right {n_right} of {n_try}; in the first five {n_five} of {n_try}; "
              f"not sure {n_unsure} of {n_try} (counted as not right)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None, help="answer one video file and end (a check of the pipeline)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--closed", default=str(ROOT / "configs/demo/words81.json"))
    ap.add_argument("--fast", action="store_true", help="no masks, no blendshapes (the points are the same; checked)")
    ap.add_argument("--manual", action="store_true", help="the first version: SPACE starts and stops a recording")
    a = ap.parse_args()
    closed = Path(a.closed) if a.closed and Path(a.closed).exists() else None
    print("loading the word model ...")
    pred = Predictor(Path(a.model), closed)
    print(f"ready: {pred.info['words']} words" + (f", {pred.info['closed']} in the short list" if pred.info["closed"] else ""))
    opts = options(a.fast)
    try:
        if a.video:
            return run_video(a, pred, opts)
        if a.manual:
            return run_camera(a, pred, opts)
        return run_live(a, pred, options(True))
    finally:
        pred.close()


if __name__ == "__main__":
    raise SystemExit(main())
