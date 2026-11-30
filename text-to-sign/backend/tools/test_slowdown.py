"""
Experiment: does MediaPipe find more hands if the video is slowed down?

    python backend/tools/test_slowdown.py 302-stand-fan
    python backend/tools/test_slowdown.py 302-stand-fan --from 5.5 --to 6.8     # report one stretch
    python backend/tools/test_slowdown.py 302-stand-fan --save                   # keep results for the viewer

Runs MediaPipe (same models and settings as pipeline/extract_landmarks.py, which is not changed)
on the same video several ways:
  normal     every frame once (what the pipeline does for 25 fps videos)
  repeat2/4  every frame shown 2x / 4x in a row (slower time, same pictures)
  interp2/4  real slow motion: in-between frames made from the motion between two frames
             (optical flow), so the hand moves in smaller steps
Hands are assigned to the signer's left/right exactly like the pipeline (nearest pose wrist).
Reported: in how many of the ORIGINAL frames each hand was found ("real frames"), and in how many
original frame slots it was found in at least one of the frames fed for that slot ("any frame").

--save writes data/landmarks_test/<category>/<video>__<variant>.npz (original frames only), which you
can watch with:  python backend/tools/view_landmarks.py <video> --npz <that file>
Nothing in data/landmarks or data/clips is touched.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import config  # noqa: E402
from extract_landmarks import LEFT, POSE_WRIST, RIGHT, Landmarkers, assign_hands  # noqa: E402

VARIANTS = {"normal": (1, "repeat"), "repeat2": (2, "repeat"), "repeat4": (4, "repeat"),
            "interp2": (2, "interp"), "interp4": (4, "interp")}


def find_files(name):
    npz = next(iter(sorted(config.LANDMARKS_DIR.glob(f"*/{name}.npz"))), None)
    cands = []
    if npz is not None:
        d = np.load(npz)
        if "video" in d.files:
            cands.append(Path(str(d["video"])))
        cands.append(config.RAW_DIR / "videos" / npz.parent.name / f"{name}.mp4")
    cands += list(config.RAW_DIR.glob(f"videos/*/{name}.mp4"))
    video = next((p for p in cands if p.exists()), None)
    if video is None:
        sys.exit(f"source video for '{name}' not found")
    return video


def read_frames(video, max_fps=config.MAX_EXTRACT_FPS):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, int(round(fps / max_fps)))                 # same sub-sampling as the pipeline
    frames, idx = [], -1
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride == 0:
            frames.append((idx, bgr))
    cap.release()
    return frames, fps, stride


class Interpolator:
    """Makes in-between frames by following the motion between two frames (DIS optical flow)."""

    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def between(self, a, b, ts):
        ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        f_ab = self.dis.calc(ga, gb, None)
        f_ba = self.dis.calc(gb, ga, None)
        h, w = ga.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        out = []
        for t in ts:
            # backward warp: the pixel at time t comes from a (moved by t of the b->a flow) and from b
            wa = cv2.remap(a, gx + t * f_ba[..., 0], gy + t * f_ba[..., 1], cv2.INTER_LINEAR)
            wb = cv2.remap(b, gx + (1 - t) * f_ab[..., 0], gy + (1 - t) * f_ab[..., 1], cv2.INTER_LINEAR)
            out.append(cv2.addWeighted(wa, 1 - t, wb, t, 0))
        return out


def run_variant(frames, fps_src, stride, factor, mode, size):
    """Feed the frames to fresh MediaPipe trackers. Returns per original frame:
    found_real (n,2), found_any (n,2), and the landmarks of the real frames."""
    lm = Landmarkers(use_face=False)
    mp = lm.mp
    W, H = size
    n = len(frames)
    found_real = np.zeros((n, 2), bool)
    found_any = np.zeros((n, 2), bool)
    pose_img = np.full((n, 33, 4), np.nan, np.float32)
    pose_world = np.full((n, 33, 4), np.nan, np.float32)
    hands_img = np.full((n, 2, 21, 3), np.nan, np.float32)
    hands_world = np.full((n, 2, 21, 3), np.nan, np.float32)
    hand_score = np.zeros((n, 2), np.float32)
    interp = Interpolator() if mode == "interp" else None
    dt_ms = 1000.0 * stride / fps_src / factor                 # slowed-down time between fed frames
    step = 0
    for i, (_, bgr) in enumerate(frames):
        if factor == 1:
            subs = [bgr]
        elif mode == "repeat":
            subs = [bgr] * factor
        else:
            nxt = frames[i + 1][1] if i + 1 < n else bgr
            subs = [bgr] + interp.between(bgr, nxt, [k / factor for k in range(1, factor)])
        for k, img_bgr in enumerate(subs):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            ts = int(round(step * dt_ms))
            step += 1
            pr = lm.pose.detect_for_video(img, ts)
            hr = lm.hands.detect_for_video(img, ts)
            pw = None
            if pr.pose_landmarks:
                p = np.array([[l.x, l.y, l.z, l.visibility] for l in pr.pose_landmarks[0]], np.float32)
                pw = {s: p[POSE_WRIST[s], :2] * (W, H) for s in (LEFT, RIGHT)}
                shoulder_px = np.linalg.norm((p[11, :2] - p[12, :2]) * (W, H))
                if k == 0:
                    pose_img[i] = p
                    pose_world[i] = [[l.x, l.y, l.z, l.visibility] for l in pr.pose_world_landmarks[0]]
            if hr.hand_landmarks and pw:
                hw = [np.array([h[0].x * W, h[0].y * H]) for h in hr.hand_landmarks]
                for j, side in assign_hands(hw, pw, max_dist_px=0.8 * shoulder_px).items():
                    found_any[i, side] = True
                    if k == 0:
                        found_real[i, side] = True
                        hands_img[i, side] = [[l.x, l.y, l.z] for l in hr.hand_landmarks[j]]
                        hands_world[i, side] = [[l.x, l.y, l.z] for l in hr.hand_world_landmarks[j]]
                        hand_score[i, side] = hr.handedness[j][0].score if hr.handedness else 1.0
    lm.close()
    return found_real, found_any, dict(pose_img=pose_img, pose_world=pose_world, hands_img=hands_img,
                                       hands_world=hands_world, hand_score=hand_score)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="video name without extension, e.g. 302-stand-fan")
    ap.add_argument("--from", dest="t0", type=float, help="report this stretch only: start (s)")
    ap.add_argument("--to", dest="t1", type=float, help="... end (s)")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--save", action="store_true", help="keep each variant's landmarks for the viewer")
    args = ap.parse_args()

    video = find_files(args.video)
    frames, fps_src, stride = read_frames(video)
    H, W = frames[0][1].shape[:2]
    t = np.array([f for f, _ in frames]) / fps_src
    sel = np.ones(len(frames), bool)
    if args.t0 is not None:
        sel &= t >= args.t0
    if args.t1 is not None:
        sel &= t <= args.t1
    print(f"{video.name}: {len(frames)} frames at {fps_src / stride:g} fps, {W}x{H}; "
          f"reporting {sel.sum()} frames ({t[sel][0]:.2f}-{t[sel][-1]:.2f} s)\n")
    print("%-9s %8s %20s %20s %8s" % ("variant", "frames", "LEFT hand found", "RIGHT hand found", "time"))
    print("%-9s %8s %20s %20s" % ("", "fed", "real / any frame", "real / any frame"))
    for name in args.variants:
        factor, mode = VARIANTS[name]
        t_start = time.time()
        real, anyf, data = run_variant(frames, fps_src, stride, factor, mode, (W, H))
        r, a = real[sel].mean(axis=0), anyf[sel].mean(axis=0)
        print("%-9s %8d %9.0f%% / %4.0f%% %10.0f%% / %4.0f%% %7.0fs" % (
            name, len(frames) * factor, 100 * r[0], 100 * a[0], 100 * r[1], 100 * a[1], time.time() - t_start), flush=True)
        if args.save:
            cat = video.parent.name
            out = config.DATA_DIR / "landmarks_test" / cat / f"{args.video}__{name}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            small = [cv2.resize(b, (64, 36)).mean() for _, b in frames]
            np.savez_compressed(out, frame=np.array([f for f, _ in frames]), brightness=np.array(small),
                                fps_src=np.float32(fps_src), stride=np.int32(stride), size=np.array([W, H]),
                                face_blend=np.zeros((len(frames), 0), np.float32),
                                face_matrix=np.full((len(frames), 4, 4), np.nan, np.float32),
                                blend_names=np.array([], dtype=str), video=str(video), **data)
            print(f"          saved {out}")


if __name__ == "__main__":
    main()
