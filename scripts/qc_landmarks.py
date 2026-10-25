"""Visual QC for extracted landmarks: contact sheets, motion plots, OpenHands-27 check.

Run in .venv (needs opencv-python + matplotlib):

    .venv\\Scripts\\python scripts\\qc_landmarks.py --npz data\\landmarks\\psl_dictionary --out data\\qc\\m1

For every .npz (searched recursively) it writes
  <stem>_contact.png   12 evenly spaced frames with pose (upper body) + both hands drawn
                       (signer's LEFT hand = orange, RIGHT hand = cyan; MediaPipe labels)
  <stem>_motion.png    over the whole clip: detection flags (pose / left / right hand),
                       wrist height above the shoulder line and wrist speed (shoulder widths),
                       plus the repetition split from rumooz_ml.splitter (its activity h(t),
                       threshold and the fade-trimmed range)
  <stem>_oh27.png      (first video, or --oh27-all) one frame with OpenHands' 27 points drawn,
                       numbered 0..26 with names, plus the 27-point graph edges
The video path is read from the npz meta (`source_video`). Per-frame brightness for the
splitter's fade trimming comes from the npz `luma` array (v2 files) or, if absent, from the video.
`--motion-only` skips the contact sheets and OpenHands-27 frames.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import LHAND, POSE, RHAND, P, hand_presence, load_clip  # noqa: E402
from rumooz_ml.openhands_compat import OPENHANDS_27, OPENHANDS_27_EDGES, OPENHANDS_27_NAMES  # noqa: E402
from rumooz_ml.landmarks_io import load_extras, video_luma  # noqa: E402
from rumooz_ml.splitter import split_repetitions  # noqa: E402

# MediaPipe connection lists (copied so this script does not need mediapipe).
POSE_UPPER = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13),
              (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
              (16, 22), (18, 20), (11, 23), (12, 24), (23, 24)]
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
C_POSE, C_LH, C_RH = (60, 220, 60), (0, 140, 255), (255, 220, 0)  # BGR: green, orange, cyan


def read_frames(path: str, idx: list[int]) -> dict[int, np.ndarray]:
    import cv2

    want, out = set(idx), {}
    cap = cv2.VideoCapture(path)
    i = 0
    while want - out.keys():
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = fr
        i += 1
    cap.release()
    return out


def _px(pt, w, h):
    return int(round(pt[0] * w)), int(round(pt[1] * h))


def draw_skeleton(img, fr_lm, thick=2):
    import cv2

    h, w = img.shape[:2]

    def lines(pts, conns, col, r):
        for a, b in conns:
            if not (np.isnan(pts[a, :2]).any() or np.isnan(pts[b, :2]).any()):
                cv2.line(img, _px(pts[a], w, h), _px(pts[b], w, h), col, thick, cv2.LINE_AA)
        for p in pts:
            if not np.isnan(p[:2]).any():
                cv2.circle(img, _px(p, w, h), r, col, -1, cv2.LINE_AA)

    lines(fr_lm[POSE], POSE_UPPER, C_POSE, 3)
    lines(fr_lm[LHAND], HAND, C_LH, 2)
    lines(fr_lm[RHAND], HAND, C_RH, 2)
    for sl, col, txt in [(LHAND, C_LH, "L"), (RHAND, C_RH, "R")]:
        wr = fr_lm[sl.start]
        if not np.isnan(wr[:2]).any():
            x, y = _px(wr, w, h)
            cv2.putText(img, txt, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, txt, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    return img


def contact_sheet(lm, meta, out_png, n=12, cols=4):
    import cv2

    T = len(lm)
    idx = sorted(set(np.linspace(0, T - 1, n).round().astype(int).tolist()))
    frames = read_frames(meta["source_video"], idx)
    pres = hand_presence(lm)
    tiles = []
    for i in idx:
        img = draw_skeleton(frames[i].copy(), lm[i], thick=3)
        flags = f"#{i}  t={i / meta['fps']:.2f}s  pose:{int(not np.isnan(lm[i, 0, 0]))} L:{int(pres[i, 0])} R:{int(pres[i, 1])}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
        cv2.putText(img, flags, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        tw = 480
        tiles.append(cv2.resize(img, (tw, int(img.shape[0] * tw / img.shape[1])), interpolation=cv2.INTER_AREA))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)])
    head = np.full((50, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{Path(meta['source_video']).name}  {T} frames @ {meta['fps']:.2f} fps  "
                      f"(orange = signer's LEFT hand, cyan = RIGHT hand, MediaPipe labels)",
                (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_png), np.vstack([head, grid]))


def frame_brightness(npz_path, meta, n_frames):
    """Per-frame mean grey level: npz `luma` if stored, else read from the video; None if unavailable."""
    ex = load_extras(npz_path)
    if "luma" in ex and len(ex["luma"]) == n_frames:
        return ex["luma"].astype(np.float32)
    src = meta.get("source_video")
    if src and Path(src).exists():
        try:
            b = video_luma(src)
            return b if len(b) == n_frames else None
        except Exception as exc:  # noqa: BLE001
            print("brightness from video failed:", exc)
    return None


def motion_plot(lm, meta, out_png, brightness=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps, T = meta["fps"], len(lm)
    t = np.arange(T) / fps
    ls, rs = lm[:, P["l_shoulder"], :2], lm[:, P["r_shoulder"], :2]
    sw = np.nanmedian(np.linalg.norm(ls - rs, axis=1))
    mid_y = np.nanmean((ls[:, 1] + rs[:, 1]) / 2)
    pres = hand_presence(lm)
    pose_ok = ~np.isnan(lm[:, POSE, 0]).all(1)

    def height(i):  # wrist height above shoulder line, shoulder widths (up = positive)
        return (mid_y - lm[:, i, 1]) / sw

    def speed(i):
        xy = lm[:, i, :2] / sw
        v = np.linalg.norm(np.diff(xy, axis=0), axis=1) * fps
        v = np.concatenate([[np.nan], v])
        k = 5
        vs = np.convolve(np.nan_to_num(v), np.ones(k) / k, mode="same")
        vs[np.isnan(v)] = np.nan
        return vs

    try:
        sr = split_repetitions(lm, fps, brightness=brightness)
    except Exception as exc:  # noqa: BLE001
        sr = None
        print("splitter failed:", exc)

    fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True,
                           gridspec_kw={"height_ratios": [1, 2, 2]})
    ax[0].fill_between(t, 2, 2 + 0.8 * pose_ok, step="mid", color="tab:green", label="pose")
    ax[0].fill_between(t, 1, 1 + 0.8 * pres[:, 0], step="mid", color="tab:orange", label="left hand")
    ax[0].fill_between(t, 0, 0.8 * pres[:, 1], step="mid", color="tab:cyan", label="right hand")
    ax[0].set_yticks([0.4, 1.4, 2.4], ["right hand", "left hand", "pose"])
    ax[0].set_title(f"{Path(meta['source_video']).name}: detection flags  "
                    f"(pose {meta['pose_rate']:.0%}, L {meta['left_hand_rate']:.0%}, R {meta['right_hand_rate']:.0%})")
    ax[1].plot(t, height(P["l_wrist"]), color="tab:orange", label="left wrist (pose 15)")
    ax[1].plot(t, height(P["r_wrist"]), color="tab:cyan", label="right wrist (pose 16)")
    if sr is not None:
        ax[1].plot(t, sr.activity, color="k", lw=1, ls="--", label="splitter activity h(t)")
        ax[1].axhline(sr.threshold, color="grey", lw=0.8, ls=":", label=f"threshold {sr.threshold:g}")
        if sr.valid_range is not None:  # grey out the fade frames the splitter excluded
            lo, hi = sr.valid_range
            for a in ax:
                a.axvspan(t[0], lo / fps, color="0.6", alpha=0.35, zorder=0)
                a.axvspan(hi / fps, t[-1], color="0.6", alpha=0.35, zorder=0)
        for k, (s, e) in enumerate(sr.segments):
            for a in ax:
                a.axvspan(s / fps, e / fps, color=["#d0e8ff", "#ffe0c0", "#e0ffe0"][k % 3], alpha=0.5, zorder=0)
        ax[1].text(0.01, 0.95, f"splitter: {sr.method}, segments {sr.segments}", transform=ax[1].transAxes,
                   va="top", fontsize=9)
    ax[1].set_ylabel("wrist height above\nshoulder line (sw)")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[2].plot(t, speed(P["l_wrist"]), color="tab:orange", label="left wrist")
    ax[2].plot(t, speed(P["r_wrist"]), color="tab:cyan", label="right wrist")
    ax[2].set_ylabel("wrist speed\n(shoulder widths / s)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return sr


def oh27_frame(lm, meta, out_png):
    import cv2

    pres = hand_presence(lm)
    both = np.where(pres.all(1) & ~np.isnan(lm[:, 0, 0]))[0]
    if len(both):
        i = int(both[len(both) // 2])
    else:
        i = int(np.argmax(pres.sum(1)))
    img = read_frames(meta["source_video"], [i])[i]
    h, w = img.shape[:2]
    pts = lm[i, :75][OPENHANDS_27]  # (27, 3)
    for a, b in OPENHANDS_27_EDGES:
        if not (np.isnan(pts[a, :2]).any() or np.isnan(pts[b, :2]).any()):
            cv2.line(img, _px(pts[a], w, h), _px(pts[b], w, h), (200, 200, 200), 1, cv2.LINE_AA)
    for k, p in enumerate(pts):
        if np.isnan(p[:2]).any():
            continue
        col = C_POSE if k < 7 else (C_LH if k < 17 else C_RH)
        x, y = _px(p, w, h)
        cv2.circle(img, (x, y), 4, col, -1, cv2.LINE_AA)
        cv2.putText(img, str(k), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, str(k), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    # crop to the signer (bounding box of the 27 points, padded), then upscale for legibility
    ok = ~np.isnan(pts[:, 0])
    x0, y0 = np.nanmin(pts[ok, :2], 0)
    x1, y1 = np.nanmax(pts[ok, :2], 0)
    pad = 0.08
    X0, Y0 = max(0, int((x0 - pad) * w)), max(0, int((y0 - pad) * h))
    X1, Y1 = min(w, int((x1 + pad) * w)), min(h, int((y1 + pad) * h))
    crop = img[Y0:Y1, X0:X1]
    scale = 900 / crop.shape[0]
    crop = cv2.resize(crop, (int(crop.shape[1] * scale), 900), interpolation=cv2.INTER_CUBIC)
    # legend panel
    leg = np.full((900, 420, 3), 255, np.uint8)
    cv2.putText(leg, f"OpenHands 27 pts, frame #{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    for k, (src, name) in enumerate(zip(OPENHANDS_27, OPENHANDS_27_NAMES)):
        col = C_POSE if k < 7 else (C_LH if k < 17 else C_RH)
        cv2.putText(leg, f"{k:2d}  idx{src:3d}  {name}", (10, 60 + k * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    tuple(int(c * 0.7) for c in col), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_png), np.hstack([crop, leg]))
    return i


def anatomy_checks(lm) -> dict:
    """Numeric sanity checks of the 27-point mapping on real data (medians over frames)."""
    pts = lm[:, :75][:, OPENHANDS_27, :2]
    med = lambda a: float(np.nanmedian(a))  # noqa: E731
    return {
        # non-mirrored, facing camera: signer's left shoulder appears on image RIGHT (larger x)
        "l_shoulder_x_minus_r_shoulder_x": med(pts[:, 3, 0] - pts[:, 4, 0]),
        "l_eye_x_minus_r_eye_x": med(pts[:, 1, 0] - pts[:, 2, 0]),
        "eyes_above_shoulders": med(pts[:, 3, 1] - pts[:, 1, 1]) > 0,
        "nose_between_shoulders": bool(med(pts[:, 4, 0]) < med(pts[:, 0, 0]) < med(pts[:, 3, 0])),
        # hand wrist (27-pt 7 / 17) vs pose wrists (15 / 16): left hand must sit on the left arm
        "lh_wrist_to_pose_lwrist": med(np.linalg.norm(pts[:, 7] - lm[:, 15, :2], axis=1)),
        "lh_wrist_to_pose_rwrist": med(np.linalg.norm(pts[:, 7] - lm[:, 16, :2], axis=1)),
        "rh_wrist_to_pose_rwrist": med(np.linalg.norm(pts[:, 17] - lm[:, 16, :2], axis=1)),
        "rh_wrist_to_pose_lwrist": med(np.linalg.norm(pts[:, 17] - lm[:, 15, :2], axis=1)),
        # elbow -> wrist chain: 27-pt 5 (l_elbow) closer to 7 (lh wrist) than to 17 (rh wrist)
        "l_elbow_to_lh_wrist": med(np.linalg.norm(pts[:, 5] - pts[:, 7], axis=1)),
        "l_elbow_to_rh_wrist": med(np.linalg.norm(pts[:, 5] - pts[:, 17], axis=1)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, help=".npz file or folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--oh27-all", action="store_true")
    ap.add_argument("--motion-only", action="store_true", help="only the motion plots (+ qc_summary.json)")
    a = ap.parse_args()
    src = Path(a.npz)
    files = sorted(src.rglob("*.npz")) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for n, f in enumerate(files):
        lm, meta = load_clip(f)
        stem = f.stem
        if not a.motion_only:
            contact_sheet(lm, meta, out / f"{stem}_contact.png")
        sr = motion_plot(lm, meta, out / f"{stem}_motion.png", frame_brightness(f, meta, len(lm)))
        row = {"npz": str(f), "fps": meta["fps"], "n_frames": meta["n_frames"],
               "duration_s": round(meta["n_frames"] / meta["fps"], 2),
               "pose_rate": meta["pose_rate"], "left_hand_rate": meta["left_hand_rate"],
               "right_hand_rate": meta["right_hand_rate"], "face_rate": meta.get("face_rate"),
               "split_method": sr.method if sr else None, "segments": sr.segments if sr else None,
               "split_threshold": sr.threshold if sr else None,
               "valid_range": sr.valid_range if sr else None,
               "anatomy": anatomy_checks(lm)}
        if not a.motion_only and (n == 0 or a.oh27_all):
            row["oh27_frame"] = oh27_frame(lm, meta, out / f"{stem}_oh27.png")
        summary.append(row)
        print(json.dumps(row, indent=1, default=str))
    (out / "qc_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
