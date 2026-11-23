r"""Legacy Holistic vs Tasks HolisticLandmarker on the SAME videos: descriptive point comparison (no model,
no accuracy).

    .venv-tasks\Scripts\python -I scripts\analysis\tasks_vs_legacy.py

Reads data/landmarks/tasks/_tasks_reextract_report.csv (written by scripts/tasks_reextract.py) and, per
set (hfad, psl_dictionary, hassan), compares every Tasks npz with its legacy npz:
  - share of frames with pose / left hand / right hand found (legacy, Tasks, both);
  - left/right labels vs the pose wrists: a hand counts as "agreeing" when its wrist (hand point 0) is nearer
    the pose wrist of the same side (15 = left, 16 = right) than the other one; done with each extractor's
    own pose and, for the Tasks hands, also with the LEGACY pose (an independent check of the convention);
  - signer orientation: share of frames where pose 11 (BlazePose "left shoulder") lies at larger image x
    than pose 12, i.e. the labels follow the person, not the image (front camera, not mirrored);
  - point agreement where both found the point: distance in pixels and in shoulder widths (per-clip median
    legacy shoulder width in pixels); median and 90th percentile pooled over all point-frames, for pose
    upper body (0-16), left hand (21) and right hand (21);
  - timing per clip from the report, and the legacy file's own "seconds" for reference;
  - t_ms of the Tasks file vs the legacy timing (legacy t_ms, or i/fps when the legacy file has none).
Writes data/qc/tasks_reextract/stats.json and per_clip.csv, and 3 contact sheets
(sheet_<set>_<name>.png, git-ignored: they show signers): legacy (top) and Tasks (bottom), same 6 frames.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import LHAND, POSE, RHAND  # noqa: E402

REPORT = ROOT / "data" / "landmarks" / "tasks" / "_tasks_reextract_report.csv"
OUT = ROOT / "data" / "qc" / "tasks_reextract"
UPPER = list(range(0, 17))
PARTS = {"pose_upper(0-16)": UPPER, "left_hand": list(range(LHAND.start, LHAND.stop)),
         "right_hand": list(range(RHAND.start, RHAND.stop))}
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def load(p: Path) -> dict:
    with np.load(p, allow_pickle=False) as z:
        return {"lm": z["lm"].astype(np.float32), "meta": json.loads(str(z["meta"])),
                "t_ms": z["t_ms"].astype(np.float64) if "t_ms" in z.files else None}


def found(lm, sl):
    return ~np.isnan(lm[:, sl, 0]).all(axis=1)


def side_agree(hand_lm, pose_lm, hand_sl, own, other):
    """Bool per frame (only frames with this hand and both pose wrists): hand wrist nearer own pose wrist."""
    hw = hand_lm[:, hand_sl.start, :2]
    po, pt = pose_lm[:, own, :2], pose_lm[:, other, :2]
    ok = np.isfinite(hw).all(1) & np.isfinite(po).all(1) & np.isfinite(pt).all(1)
    return (np.linalg.norm(hw - po, axis=1) < np.linalg.norm(hw - pt, axis=1))[ok]


def px(lm, w, h):
    out = lm[..., :2].copy()
    out[..., 0] *= w
    out[..., 1] *= h
    return out


def q(a, p):
    return round(float(np.percentile(a, p)), 3) if len(a) else None


def compare_set(rows: list[dict]) -> tuple[dict, list[dict]]:
    acc = {k: [] for k in ("pose_L", "pose_T", "pose_B", "lh_L", "lh_T", "lh_B", "rh_L", "rh_T", "rh_B")}
    agree = {k: [] for k in ("L_left_own", "L_right_own", "T_left_own", "T_right_own",
                             "T_left_vs_legacy_pose", "T_right_vs_legacy_pose", "T_vs_L_left_same_hand",
                             "T_vs_L_right_same_hand", "L_shoulder_order", "T_shoulder_order")}
    dist_px = {k: [] for k in PARTS}
    dist_sw = {k: [] for k in PARTS}
    per_clip, tdev = [], []
    for r in rows:
        L, Tk = load(ROOT / r["legacy_npz"]), load(ROOT / r["out"])
        a, b = L["lm"], Tk["lm"]
        if a.shape != b.shape:
            per_clip.append({"set": r["set"], "file": r["out"], "note": f"shape {a.shape} vs {b.shape}, skipped"})
            continue
        w, h = int(L["meta"]["width"]), int(L["meta"]["height"])
        fps = float(L["meta"]["fps"])
        for tag, sl in (("pose", POSE), ("lh", LHAND), ("rh", RHAND)):
            fa, fb = found(a, sl), found(b, sl)
            acc[f"{tag}_L"].append(fa)
            acc[f"{tag}_T"].append(fb)
            acc[f"{tag}_B"].append(fa & fb)
        agree["L_left_own"].append(side_agree(a, a, LHAND, 15, 16))
        agree["L_right_own"].append(side_agree(a, a, RHAND, 16, 15))
        agree["T_left_own"].append(side_agree(b, b, LHAND, 15, 16))
        agree["T_right_own"].append(side_agree(b, b, RHAND, 16, 15))
        agree["T_left_vs_legacy_pose"].append(side_agree(b, a, LHAND, 15, 16))
        agree["T_right_vs_legacy_pose"].append(side_agree(b, a, RHAND, 16, 15))
        # Tasks hand vs legacy hands, frames where legacy has both hands and Tasks has this hand
        for tag, own, oth in (("left", LHAND, RHAND), ("right", RHAND, LHAND)):
            tw, lo, lt = b[:, own.start, :2], a[:, own.start, :2], a[:, oth.start, :2]
            ok = np.isfinite(tw).all(1) & np.isfinite(lo).all(1) & np.isfinite(lt).all(1)
            agree[f"T_vs_L_{tag}_same_hand"].append(
                (np.linalg.norm(tw - lo, axis=1) < np.linalg.norm(tw - lt, axis=1))[ok])
        for tag, x in (("L", a), ("T", b)):
            ok = np.isfinite(x[:, [11, 12], 0]).all(1)
            agree[f"{tag}_shoulder_order"].append((x[ok, 11, 0] > x[ok, 12, 0]))
        pa, pb = px(a, w, h), px(b, w, h)
        sw = float(np.nanmedian(np.linalg.norm(pa[:, 11] - pa[:, 12], axis=1)))
        clip = {"set": r["set"], "file": Path(r["out"]).name, "T": len(a), "width": w, "height": h,
                "shoulder_width_px": round(sw, 1), "seconds": float(r["seconds"]), "ms_per_frame": float(r["ms_per_frame"]),
                "legacy_seconds": L["meta"].get("seconds")}
        for part, idx in PARTS.items():
            d = np.linalg.norm(pa[:, idx] - pb[:, idx], axis=-1).ravel()
            d = d[np.isfinite(d)]
            dist_px[part].append(d)
            dist_sw[part].append(d / sw)
            clip[f"{part}_median_sw"] = q(d / sw, 50)
            clip[f"{part}_p90_sw"] = q(d / sw, 90)
        for tag, sl in (("pose", POSE), ("lh", LHAND), ("rh", RHAND)):
            clip[f"{tag}_rate_L"] = round(float(found(a, sl).mean()), 3)
            clip[f"{tag}_rate_T"] = round(float(found(b, sl).mean()), 3)
        ref = L["t_ms"] if L["t_ms"] is not None else np.arange(len(a)) * 1000.0 / fps
        tdev.append(float(np.abs(Tk["t_ms"] - ref).max()) if len(a) else 0.0)
        per_clip.append(clip)

    def share(lst):
        x = np.concatenate(lst) if lst else np.array([])
        return round(float(x.mean()), 4) if len(x) else None

    def n(lst):
        return int(sum(len(x) for x in lst))

    clips = [c for c in per_clip if "seconds" in c]
    out = {
        "n_clips": len(clips), "n_frames": n(acc["pose_L"]),
        "frames_found": {k: share(v) for k, v in acc.items()},
        "lr_agreement": {k: {"share": share(v), "n_frames": n(v)} for k, v in agree.items()},
        "point_distance_px": {p: {"median": q(np.concatenate(v), 50), "p90": q(np.concatenate(v), 90),
                                  "n_points": int(sum(map(len, v)))} for p, v in dist_px.items()},
        "point_distance_shoulder_widths": {p: {"median": q(np.concatenate(v), 50), "p90": q(np.concatenate(v), 90)}
                                           for p, v in dist_sw.items()},
        "timing": {"total_s": round(sum(c["seconds"] for c in clips), 1),
                   "per_clip_s_median": q([c["seconds"] for c in clips], 50),
                   "per_clip_s_max": q([c["seconds"] for c in clips], 100),
                   "ms_per_frame_median": q([c["ms_per_frame"] for c in clips], 50),
                   "legacy_per_clip_s_median": q([c["legacy_seconds"] for c in clips if c["legacy_seconds"]], 50),
                   "frame_sizes": sorted({f"{c['width']}x{c['height']}" for c in clips})},
        "t_ms_max_abs_diff_vs_legacy_timing_ms": round(max(tdev), 3) if tdev else None,
    }
    return out, per_clip


def grab(video: Path, frames: list[int]) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(video))
    got, i = {}, 0
    while i <= max(frames):
        if not cap.grab():
            break
        if i in frames:
            got[i] = cap.retrieve()[1]
        i += 1
    cap.release()
    return got


def draw(fr, lm, f, label):
    import cv2

    img = fr.copy()
    h, w = img.shape[:2]
    lw = max(2, w // 400)

    def pt(j):
        x, y = lm[f, j, :2]
        return None if not np.isfinite([x, y]).all() else (int(x * w), int(y * h))
    for a, b in POSE_EDGES:
        pa, pb = pt(a), pt(b)
        if pa and pb:
            cv2.line(img, pa, pb, (255, 255, 0), lw + 1)
    for base, col in ((33, (0, 255, 0)), (54, (0, 0, 255))):
        for a, b in HAND_EDGES:
            pa, pb = pt(base + a), pt(base + b)
            if pa and pb:
                cv2.line(img, pa, pb, col, lw)
    for j, col in ((15, (0, 255, 0)), (16, (0, 0, 255))):  # pose wrists, filled, in the hand colour
        p = pt(j)
        if p:
            cv2.circle(img, p, lw * 3, col, -1)
            cv2.circle(img, p, lw * 3, (0, 0, 0), 1)
    cw = 360
    ch = int(round(h * cw / w))
    c = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
    lh = "L" if np.isfinite(lm[f, 33:54, 0]).any() else "-"
    rh = "R" if np.isfinite(lm[f, 54:75, 0]).any() else "-"
    cv2.rectangle(c, (0, ch - 24), (cw, ch), (0, 0, 0), -1)
    cv2.putText(c, f"{label} f{f} hands {lh}{rh}", (5, ch - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)
    return c


def sheet(r: dict, rng: tuple[int, int], why: str) -> Path:
    import cv2

    L, Tk = load(ROOT / r["legacy_npz"]), load(ROOT / r["out"])
    s, e = rng
    want = sorted({int(round(s + (e - s) * (k + 0.5) / 6)) for k in range(6)})
    got = grab(ROOT / r["video"], want)
    top = np.concatenate([draw(got[f], L["lm"], f, "legacy") for f in want if f in got], axis=1)
    bot = np.concatenate([draw(got[f], Tk["lm"], f, "Tasks") for f in want if f in got], axis=1)
    head = np.full((30, top.shape[1], 3), 20, np.uint8)
    cv2.putText(head, f"{r['set']} {Path(r['out']).name} frames {s}-{e} ({why}). Top legacy Holistic, bottom Tasks. "
                f"Green = left hand / pose wrist 15, red = right / 16", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 220, 255), 1, cv2.LINE_AA)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"sheet_{r['set']}_{Path(r['out']).stem}.png"
    cv2.imwrite(str(p), np.concatenate([head, top, bot], axis=0))
    return p


def main() -> None:
    with open(REPORT, newline="", encoding="utf-8") as f:
        rep = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    last = {}
    for r in rep:  # latest row per output file
        last[r["out"]] = r
    by_set: dict[str, list[dict]] = {}
    for r in last.values():
        by_set.setdefault(r["set"], []).append(r)
    stats, all_clips = {}, []
    for s, rows in by_set.items():
        stats[s], pc = compare_set(rows)
        all_clips += pc
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    keys = sorted({k for c in all_clips for k in c}, key=lambda k: (k not in ("set", "file"), k))
    with open(OUT / "per_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_clips)
    print(json.dumps(stats, indent=1))

    # contact sheets: hfad = clip with the median right-hand P90 disagreement, psl_dictionary = same rule on the
    # first take (configs/st_pair.csv), hassan = clip with the WORST right-hand P90 disagreement (active range)
    def pick(s, worst=False):
        cs = [c for c in all_clips if c["set"] == s and c.get("right_hand_p90_sw") is not None]
        cs.sort(key=lambda c: c["right_hand_p90_sw"])
        c = cs[-1] if worst else cs[len(cs) // 2]
        return next(r for r in by_set[s] if Path(r["out"]).name == c["file"]), c["right_hand_p90_sw"]

    with open(ROOT / "configs" / "st_pair.csv", newline="", encoding="utf-8") as f:
        st = list(csv.DictReader(f))
    with open(ROOT / "configs" / "hassan_test_pairs.csv", newline="", encoding="utf-8") as f:
        hz = {Path(r["npz_path"]).name: r for r in csv.DictReader(f)}
    if "hfad" in by_set:
        r, v = pick("hfad")
        print(sheet(r, (0, int(r["T"]) - 1), f"median right-hand P90 {v} sw"))
    if "psl_dictionary" in by_set:
        r, v = pick("psl_dictionary")
        take = next(x for x in st if r["legacy_npz"].endswith(x["npz_path"]))
        print(sheet(r, (int(take["start_frame"]), int(take["end_frame"])), f"median right-hand P90 {v} sw, take 1"))
    if "hassan" in by_set:
        r, v = pick("hassan", worst=True)
        hp = hz[Path(r["out"]).name]
        print(sheet(r, (int(hp["start_frame"]), int(hp["end_frame"])), f"worst right-hand P90 {v} sw, active range"))


if __name__ == "__main__":
    main()
