"""
See what MediaPipe found in a video: source video on the left, the extracted landmarks on the right.

    python backend/tools/view_landmarks.py 179-emergency-landing
    python backend/tools/view_landmarks.py 179-emergency-landing --save      # also write an .mp4
    python backend/tools/view_landmarks.py 302-stand-fan --npz data/landmarks_test/9-appliances/302-stand-fan__interp4.npz

It reads the existing files only (data/landmarks/<category>/<video>.npz + the source .mp4);
nothing is re-extracted or changed.

Right panel
  * body (pose, 33 points)   grey/white
  * signer's LEFT hand       blue      * signer's RIGHT hand   green
  * column on the far right: each hand in MediaPipe's 3D ("world") coordinates, seen from the FRONT
    and from ABOVE. From above you see depth - this is where MediaPipe flips the hand (index <-> pinky).
    Red dot = thumb tip, yellow = index tip, orange arrow = palm direction.
Timeline (bottom): blue / green = hand found, dark = missing, red tick = palm flipped >90 deg in one frame.

Keys:  space play/pause   a / d or left / right  step one frame   [ / ]  slower / faster
       o  draw the landmarks on the video too   q / Esc  quit      click the timeline to jump
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

LEFT, RIGHT = 0, 1
HAND_COL = {LEFT: (255, 140, 40), RIGHT: (60, 210, 60)}           # BGR: blue, green
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
              (23, 25), (25, 27), (24, 26), (26, 28),
              (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]
DISPLAY_H = 540
BAR_H = 120
BOX = 150          # size of the 3D hand boxes
COL_W = 2 * BOX + 18
KEYS_LEFT = {ord("a"), ord(","), 2424832, 65361}
KEYS_RIGHT = {ord("d"), ord("."), 2555904, 65363}


def find_files(name, npz=None):
    npz = Path(npz) if npz else next(iter(sorted(config.LANDMARKS_DIR.glob(f"*/{name}.npz"))), None)
    if npz is None:
        sys.exit(f"No landmark file for '{name}' in {config.LANDMARKS_DIR}")
    d = np.load(npz)
    candidates = [Path(str(d["video"]))] if "video" in d.files else []
    candidates.append(config.RAW_DIR / "videos" / npz.parent.name / f"{name}.mp4")
    candidates += list(config.RAW_DIR.glob(f"videos/*/{name}.mp4"))
    video = next((p for p in candidates if p.exists()), None)
    if video is None:
        sys.exit("Source video not found. Looked for:\n  " + "\n  ".join(map(str, candidates)))
    return npz, video


def palm_dir(hw, side):
    """Direction the palm faces, in MediaPipe camera axes (x right, y down, z away from camera)."""
    n = np.cross(hw[5] - hw[0], hw[17] - hw[0])
    n = n / max(np.linalg.norm(n), 1e-9)
    return n if side == RIGHT else -n


def palm_word(p):
    names = [("right", "left"), ("down", "up"), ("away from camera", "toward camera")]
    k = int(np.argmax(np.abs(p)))
    return names[k][0] if p[k] > 0 else names[k][1]


class Viewer:
    def __init__(self, npz, video):
        self.d = np.load(npz)
        self.name = npz.stem
        self.frames_idx = [int(f) for f in self.d["frame"]]
        self.n = len(self.frames_idx)
        W, H = (int(v) for v in self.d["size"])
        self.src_w, self.src_h = W, H
        self.fps = float(self.d["fps_src"]) / int(self.d["stride"])
        self.vw = int(round(W * DISPLAY_H / H))
        self.hands_img = self.d["hands_img"]
        self.hands_world = self.d["hands_world"]
        self.pose_img = self.d["pose_img"]
        self.score = self.d["hand_score"]
        self.found = ~np.isnan(self.hands_img[:, :, 0, 0])
        # palm flips: palm direction turns >90 deg between two consecutive frames
        self.flip = np.zeros((self.n, 2), bool)
        self.palm = np.full((self.n, 2, 3), np.nan)
        for s in (LEFT, RIGHT):
            for i in range(self.n):
                if self.found[i, s]:
                    self.palm[i, s] = palm_dir(self.hands_world[i, s], s)
                    if i and self.found[i - 1, s] and np.dot(self.palm[i, s], self.palm[i - 1, s]) < 0:
                        self.flip[i, s] = True
        self.images = self._load_frames(video)
        self.overlay = False

    def _load_frames(self, video):
        cap = cv2.VideoCapture(str(video))
        want = set(self.frames_idx)
        out, idx = {}, -1
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            if idx in want:
                out[idx] = cv2.resize(bgr, (self.vw, DISPLAY_H), interpolation=cv2.INTER_AREA)
        cap.release()
        blank = np.zeros((DISPLAY_H, self.vw, 3), np.uint8)
        return [out.get(f, blank) for f in self.frames_idx]

    # ------------------------------------------------------------------ drawing
    def _pt(self, x, y):
        return int(round(x * self.vw)), int(round(y * DISPLAY_H))

    def draw_landmarks(self, img, i, thick=2):
        P = self.pose_img[i]
        if not np.isnan(P[0, 0]):
            for a, b in POSE_EDGES:
                vis = min(P[a, 3], P[b, 3])
                col = (235, 235, 235) if vis > 0.5 else (110, 110, 110)
                cv2.line(img, self._pt(*P[a, :2]), self._pt(*P[b, :2]), col, thick, cv2.LINE_AA)
            for k in range(33):
                cv2.circle(img, self._pt(*P[k, :2]), 2, (200, 200, 200), -1, cv2.LINE_AA)
        for s in (LEFT, RIGHT):
            if not self.found[i, s]:
                continue
            h = self.hands_img[i, s]
            col = HAND_COL[s]
            for a, b in HAND_EDGES:
                cv2.line(img, self._pt(*h[a, :2]), self._pt(*h[b, :2]), col, thick, cv2.LINE_AA)
            for k in range(21):
                cv2.circle(img, self._pt(*h[k, :2]), 3, col, -1, cv2.LINE_AA)
            cv2.circle(img, self._pt(*h[4, :2]), 5, (0, 0, 255), -1, cv2.LINE_AA)        # thumb tip
            cv2.circle(img, self._pt(*h[8, :2]), 5, (0, 230, 255), -1, cv2.LINE_AA)      # index tip
            x, y = self._pt(*h[0, :2])
            cv2.putText(img, "L" if s == LEFT else "R", (x + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    def draw_hand3d(self, img, i, s, x0, y0, size):
        """Two small boxes: FRONT (x, y) and ABOVE (x, z) views of the 3D hand."""
        col = HAND_COL[s]
        for k, title in enumerate(("front", "from above")):
            bx = x0 + k * (size + 6)
            cv2.rectangle(img, (bx, y0), (bx + size, y0 + size), (70, 70, 70), 1)
            cv2.putText(img, f"{'L' if s == LEFT else 'R'} {title}", (bx + 4, y0 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            if not self.found[i, s]:
                cv2.putText(img, "missing", (bx + size // 2 - 28, y0 + size // 2), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (120, 120, 120), 1)
                continue
            w = self.hands_world[i, s] - self.hands_world[i, s].mean(axis=0)
            pts = w[:, [0, 1]] if k == 0 else w[:, [0, 2]]          # above: depth goes up/down in the box
            sc = size * 0.8 / 0.18                                   # ~18 cm fills the box
            cx, cy = bx + size // 2, y0 + size // 2 + 6
            q = lambda p: (int(cx + p[0] * sc), int(cy + p[1] * sc))  # noqa: E731
            for a, b in HAND_EDGES:
                cv2.line(img, q(pts[a]), q(pts[b]), col, 1, cv2.LINE_AA)
            cv2.circle(img, q(pts[4]), 3, (0, 0, 255), -1)
            cv2.circle(img, q(pts[8]), 3, (0, 230, 255), -1)
            p = self.palm[i, s]
            pv = p[[0, 1]] if k == 0 else p[[0, 2]]
            c0 = np.mean(pts[[0, 5, 17]], axis=0)
            cv2.arrowedLine(img, q(c0), q(c0 + pv * 0.06), (0, 140, 255), 2, cv2.LINE_AA, tipLength=0.3)
        if k == 1 and self.found[i, s]:
            cv2.putText(img, "away", (x0 + size + 6 + size - 34, y0 + size - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (120, 120, 120), 1)
            cv2.putText(img, "camera", (x0 + size + 6 + size - 46, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (120, 120, 120), 1)

    def render(self, i, speed=1.0, playing=False):
        left = self.images[i].copy()
        if self.overlay:
            self.draw_landmarks(left, i, thick=1)
        right = np.full((DISPLAY_H, self.vw, 3), 25, np.uint8)
        self.draw_landmarks(right, i)
        col = np.full((DISPLAY_H, COL_W, 3), 40, np.uint8)
        f = cv2.FONT_HERSHEY_SIMPLEX
        for row, s in enumerate((RIGHT, LEFT)):
            y0 = 44 + row * (BOX + 62)
            name = "RIGHT" if s == RIGHT else "LEFT"
            cv2.putText(col, f"{name} hand in 3D", (8, y0 - 22), f, 0.5, HAND_COL[s], 1, cv2.LINE_AA)
            if self.found[i, s]:
                cv2.putText(col, f"palm faces {palm_word(self.palm[i, s])}", (8, y0 - 6), f, 0.42,
                            (0, 0, 255) if self.flip[i, s] else (200, 200, 200), 1, cv2.LINE_AA)
            self.draw_hand3d(col, i, s, 6, y0, BOX)
        for k, (txt, c) in enumerate((("red dot = thumb tip", (0, 0, 255)), ("yellow dot = index tip", (0, 230, 255)),
                                      ("orange arrow = palm direction", (0, 140, 255)))):
            cv2.putText(col, txt, (8, DISPLAY_H - 50 + 16 * k), f, 0.4, c, 1, cv2.LINE_AA)
        cv2.putText(left, "source video", (10, 24), f, 0.6, (255, 255, 255), 2)
        cv2.putText(right, "MediaPipe landmarks", (10, 24), f, 0.6, (255, 255, 255), 2)
        top = np.hstack([left, right, col])
        bar = np.full((BAR_H, top.shape[1], 3), 245, np.uint8)
        self.draw_bar(bar, i, speed, playing)
        return np.vstack([top, bar])

    def draw_bar(self, bar, i, speed, playing):
        W = bar.shape[1]
        t = self.frames_idx[i] / float(self.d["fps_src"])
        info = f"{self.name}   frame {i + 1}/{self.n}   {t:5.2f} s   speed x{speed:g}   {'playing' if playing else 'paused'}"
        cv2.putText(bar, info, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        for k, s in enumerate((LEFT, RIGHT)):
            if self.found[i, s]:
                txt = (f"{'LEFT ' if s == LEFT else 'RIGHT'} hand: found (score {self.score[i, s]:.2f}), "
                       f"palm faces {palm_word(self.palm[i, s])}")
                if self.flip[i, s]:
                    txt += "   << PALM FLIPPED since last frame"
            else:
                txt = f"{'LEFT ' if s == LEFT else 'RIGHT'} hand: not found"
            col = (0, 0, 200) if self.flip[i, s] else ((200, 110, 30) if s == LEFT else (40, 150, 40))
            cv2.putText(bar, txt, (10, 42 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        # timeline
        x0, x1, y = 44, W - 10, 82
        for k, (txt, c) in enumerate((("L", HAND_COL[LEFT]), ("R", HAND_COL[RIGHT]), ("flip", (0, 0, 220)))):
            cv2.putText(bar, txt, (8, y + 8 + 11 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
        self.tl = (x0, x1, y - 4, y + 30)
        for j in range(self.n):
            xa = x0 + int((x1 - x0) * j / self.n)
            xb = x0 + int((x1 - x0) * (j + 1) / self.n)
            for k, s in enumerate((LEFT, RIGHT)):
                col = HAND_COL[s] if self.found[j, s] else (70, 70, 70)
                cv2.rectangle(bar, (xa, y + 11 * k), (max(xb - 1, xa), y + 11 * k + 8), col, -1)
                if self.flip[j, s]:
                    cv2.rectangle(bar, (xa, y + 22), (max(xb - 1, xa), y + 30), (0, 0, 220), -1)
        cx = x0 + int((x1 - x0) * (i + 0.5) / self.n)
        cv2.line(bar, (cx, y - 6), (cx, y + 32), (0, 0, 0), 2)

    # ------------------------------------------------------------------ modes
    def save(self, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        first = self.render(0)
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (first.shape[1], first.shape[0]))
        for i in range(self.n):
            vw.write(self.render(i, playing=True))
        vw.release()
        print(f"saved {out}")

    def run(self):
        win = f"MediaPipe landmarks - {self.name}"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        i, playing, speed = 0, True, 1.0

        def on_mouse(ev, x, y, *_):
            nonlocal i
            if ev == cv2.EVENT_LBUTTONDOWN and hasattr(self, "tl"):
                x0, x1, ya, yb = self.tl
                if x0 <= x <= x1 and DISPLAY_H + ya <= y <= DISPLAY_H + yb:
                    i = min(self.n - 1, max(0, int((x - x0) / (x1 - x0) * self.n)))
        cv2.setMouseCallback(win, on_mouse)
        while True:
            cv2.imshow(win, self.render(i, speed, playing))
            key = cv2.waitKeyEx(max(1, int(1000 / (self.fps * speed))) if playing else 30)
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                playing = not playing
            elif key in KEYS_LEFT:
                playing, i = False, max(0, i - 1)
            elif key in KEYS_RIGHT:
                playing, i = False, min(self.n - 1, i + 1)
            elif key == ord("["):
                speed = max(0.125, speed / 2)
            elif key == ord("]"):
                speed = min(4.0, speed * 2)
            elif key == ord("o"):
                self.overlay = not self.overlay
            elif playing:
                i = (i + 1) % self.n
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="video name without extension, e.g. 179-emergency-landing")
    ap.add_argument("--save", nargs="?", const="", help="write an .mp4 (default: Claude outputs/<video>_mediapipe.mp4)")
    ap.add_argument("--no-window", action="store_true", help="with --save: only write the file")
    ap.add_argument("--npz", help="show this landmark file instead (e.g. one written by test_slowdown.py)")
    args = ap.parse_args()
    npz, video = find_files(args.video, args.npz)
    print(f"landmarks: {npz}\nvideo:     {video}")
    v = Viewer(npz, video)
    print(f"{v.n} frames, hands found: left {v.found[:, 0].mean():.0%}, right {v.found[:, 1].mean():.0%}, "
          f"palm flips: left {int(v.flip[:, 0].sum())}, right {int(v.flip[:, 1].sum())}")
    if args.save is not None:
        v.save(Path(args.save) if args.save else config.ROOT / "Claude outputs" / f"{args.video}_mediapipe.mp4")
    if not args.no_window:
        v.run()


if __name__ == "__main__":
    main()
