r"""How far are the points of the text-to-sign extractor from ours, on the same videos?

Three MediaPipe set-ups exist in the team:
  legacy    ours, first:      mp.solutions.holistic, model_complexity=2, mediapipe 0.10.21
  tasks     the common one:   Tasks HolisticLandmarker 1.2.3, HFAD maintainer's settings
  separate  text-to-sign's:   Tasks PoseLandmarker (full) + HandLandmarker, hands put on the signer's left /
                              right by distance to the pose wrists (text-to-sign/backend/pipeline/extract_landmarks.py)

Input: the 100 dictionary videos of configs/test_pairs_100.csv. For each video
  ours legacy : data/landmarks/psl_dictionary/<cat>/<stem>.npz
  ours tasks  : data/landmarks/tasks/psl_dictionary/<cat>/<stem>.npz
  separate    : <separate_root>/<cat>/<stem>.npz   (made by running the text-to-sign script on the same videos)

The separate extractor skips frames of videos above 30 fps (its `frame` array holds the frame numbers it
kept); all comparisons use exactly those frames. Distances are in pixels of the video and also in shoulder
widths (median shoulder width of the clip from the tasks file).

    .venv\Scripts\python -I scripts\analysis\extractor_compare_separate.py <separate_root> <out_dir>
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BODY = [0, 11, 12, 13, 14, 15, 16, 23, 24]   # nose, shoulders, elbows, wrists, hips
LH, RH = slice(33, 54), slice(54, 75)


def load_ours(p: Path):
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return z["lm"].astype(np.float32), meta


def px(a, b, wh):
    """per-point pixel distance; NaN where either is missing. a, b: (..., 2) in 0..1."""
    return np.linalg.norm((a - b) * wh, axis=-1)


def med(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def pct(x, q):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else None


def compare(a_pose, a_l, a_r, b_pose, b_l, b_r, wh, sw):
    """a, b: pose (T,33,2), hands (T,21,2). Returns per-frame numbers."""
    out = {}
    out["body_px"] = px(a_pose[:, BODY], b_pose[:, BODY], wh)                 # (T, 9)
    for name, x, y in (("left", a_l, b_l), ("right", a_r, b_r)):
        fa, fb = np.isfinite(x[:, 0, 0]), np.isfinite(y[:, 0, 0])
        out[f"{name}_found_a"], out[f"{name}_found_b"] = fa, fb
        d = px(x, y, wh).mean(axis=1)                                         # mean over 21 points, per frame
        out[f"{name}_px"] = np.where(fa & fb, d, np.nan)
    # side swap: a's left hand lies on b's right hand (and not on b's left)
    for name, x, same, other in (("left", a_l, b_l, b_r), ("right", a_r, b_r, b_l)):
        ds = px(x[:, 0], same[:, 0], wh)
        do = px(x[:, 0], other[:, 0], wh)
        fa = np.isfinite(x[:, 0, 0])
        # counted only when a has the hand and b has it on some side
        has_b = np.isfinite(ds) | np.isfinite(do)
        swapped = fa & has_b & (np.nan_to_num(do, nan=np.inf) < np.nan_to_num(ds, nan=np.inf))
        out[f"{name}_swap"] = swapped
        out[f"{name}_swap_base"] = fa & has_b
    out["sw"] = sw
    return out


def main() -> None:
    sep_root, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(csv.DictReader(open(ROOT / "configs" / "test_pairs_100.csv", encoding="utf-8", newline="")))
    acc = {k: {} for k in ("separate_vs_tasks", "separate_vs_legacy", "tasks_vs_legacy")}
    rows = []
    missing = 0
    for r in pairs:
        rel = Path(r["psl_path"]).relative_to("data/raw/psl_dictionary")
        leg_p = ROOT / "data/landmarks/psl_dictionary" / rel.with_suffix(".npz")
        tsk_p = ROOT / "data/landmarks/tasks/psl_dictionary" / rel.with_suffix(".npz")
        sep_p = sep_root / rel.parent.name / (rel.stem + ".npz")
        if not (leg_p.exists() and tsk_p.exists() and sep_p.exists()):
            missing += 1
            continue
        leg, lmeta = load_ours(leg_p)
        tsk, tmeta = load_ours(tsk_p)
        s = np.load(sep_p, allow_pickle=False)
        fr = s["frame"].astype(int)
        w, h = (int(v) for v in s["size"])
        wh = np.array([w, h], np.float32)
        T = min(len(leg), len(tsk))
        keep = fr < T
        fr = fr[keep]
        sp = s["pose_img"][keep][:, :, :2].astype(np.float32)
        sl = s["hands_img"][keep][:, 0, :, :2].astype(np.float32)
        sr = s["hands_img"][keep][:, 1, :, :2].astype(np.float32)
        sw = med(px(tsk[:, 11, :2], tsk[:, 12, :2], wh))
        sets = {
            "separate_vs_tasks": (sp, sl, sr, tsk[fr][:, :33, :2], tsk[fr][:, LH, :2], tsk[fr][:, RH, :2]),
            "separate_vs_legacy": (sp, sl, sr, leg[fr][:, :33, :2], leg[fr][:, LH, :2], leg[fr][:, RH, :2]),
            "tasks_vs_legacy": (tsk[fr][:, :33, :2], tsk[fr][:, LH, :2], tsk[fr][:, RH, :2],
                                leg[fr][:, :33, :2], leg[fr][:, LH, :2], leg[fr][:, RH, :2]),
        }
        row = {"video": str(rel).replace("\\", "/"), "width": w, "height": h, "fps_src": float(s["fps_src"]),
               "stride": int(s["stride"]), "frames_separate": int(len(fr)), "frames_ours": int(len(tsk)),
               "shoulder_px": round(sw, 1) if sw else None, "ours_size": f"{tmeta.get('width')}x{tmeta.get('height')}"}
        for name, args in sets.items():
            c = compare(*args, wh, sw)
            a = acc[name]
            for k, v in c.items():
                if k == "sw":
                    continue
                a.setdefault(k, []).append(np.asarray(v).reshape(len(fr), -1) if k == "body_px" else np.asarray(v))
            a.setdefault("body_sw", []).append(c["body_px"] / sw if sw else c["body_px"] * np.nan)
            a.setdefault("hand_sw", []).append(np.concatenate([c["left_px"], c["right_px"]]) / sw if sw else np.array([np.nan]))
            row[f"{name}__body_px_median"] = med(c["body_px"])
            row[f"{name}__hand_px_median"] = med(np.concatenate([c["left_px"], c["right_px"]]))
        rows.append(row)

    summary = {"videos_compared": len(rows), "videos_missing_a_file": missing, "sets": {}}
    for name, a in acc.items():
        if not a:
            continue
        body = np.concatenate([x.ravel() for x in a["body_px"]])
        hands = np.concatenate([np.concatenate(a["left_px"]), np.concatenate(a["right_px"])])
        d = {
            "body_px_median": med(body), "body_px_p90": pct(body, 90),
            "body_shoulder_widths_median": med(np.concatenate([x.ravel() for x in a["body_sw"]])),
            "hand_px_median": med(hands), "hand_px_p90": pct(hands, 90),
            "hand_shoulder_widths_median": med(np.concatenate(a["hand_sw"])),
            "frames": int(sum(len(x) for x in a["left_found_a"])),
        }
        for side in ("left", "right"):
            fa = np.concatenate(a[f"{side}_found_a"])
            fb = np.concatenate(a[f"{side}_found_b"])
            d[f"{side}_found_first"] = float(fa.mean())
            d[f"{side}_found_second"] = float(fb.mean())
            d[f"{side}_found_only_first"] = float((fa & ~fb).mean())
            d[f"{side}_found_only_second"] = float((~fa & fb).mean())
            sb = np.concatenate(a[f"{side}_swap_base"])
            d[f"{side}_on_other_side_share"] = float(np.concatenate(a[f"{side}_swap"]).sum() / max(sb.sum(), 1))
        summary["sets"][name] = d
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if rows:
        with open(out_dir / "per_video.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
