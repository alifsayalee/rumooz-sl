"""
Non-functional measurements over the WHOLE built sign library (every clip, not a sample).

    python backend/tests/library_metrics.py                 # data/clips_v4 (Jensen), all clips
    python backend/tests/library_metrics.py --clips data/clips_v4_miko --rest shared/rest_pose_miko.json --hand-scale 1.36
    python backend/tests/library_metrics.py --overlap-sample 0   # hand overlap on every clip (slow)

Writes tests/results/library_metrics_<folder>.json and prints a summary. Used by test cases
TC-NF-02 .. TC-NF-07 (see tests/README.md). MediaPipe is not needed: only the finished clips are read.

What is measured (inside each clip's active part, the part that is actually signed):
  glitch steps   a bone (forearm, wrist, finger) rotates more than 45 deg between two frames (1/30 s)
                 = over 1350 deg/s, faster than any real joint moves while signing
  finger range   finger joint outside the human range used by retarget_v2.LIMITS (+10 deg flex,
                 +15 deg spread margin, twist > 30 deg) - same rule as tools/try_v2.metrics()
  hand overlap   deepest point where one avatar hand passes into the other (contact_v3.contact_report)
  complete sign  the two repetitions found in the dictionary video have similar length (<= 25% apart)
                 and the kept part of the video covers one whole repetition
  size, length   clip file size and duration
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import config  # noqa: E402
import retarget_v2  # noqa: E402
from retarget import Retargeter  # noqa: E402

GLITCH_DEG = 45
GROUP_SUFFIXES = ("LowerArm", "Hand", "Proximal", "Intermediate", "Distal", "Metacarpal")
SEGS = ("Proximal", "Intermediate", "Distal")

_rest = None
_body = None
_args = None


def _init(rest_file, hand_scale):
    global _rest, _body
    _rest = Retargeter(rest_file).rest
    import contact_v3
    if hand_scale != 1.0:
        for k in ("NEAR", "PALM_HALF", "PALM_HALF_THICK", "FINGER_R", "PASS_DEPTH", "MAX_PUSH"):
            setattr(contact_v3, k, getattr(contact_v3, k) * hand_scale)
    _body = contact_v3.Body(rest_file)


def finger_out_of_range(Q, a, lim):
    """vectorised version of the rule in tools/try_v2.metrics(): True per frame when outside human range"""
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    xyz, w = Q[:, :3], Q[:, 3]
    s = np.linalg.norm(xyz, axis=1)
    ang = 2 * np.arctan2(s, w)
    r = np.where(s[:, None] > 1e-9, xyz / np.maximum(s, 1e-9)[:, None] * ang[:, None], 0.0)
    f, n = retarget_v2.bone_axes(a)
    flex, spread = np.degrees(r @ f), np.degrees(r @ n)
    # twist about the bone axis (swing-twist), as retarget.twist + retarget_v2.twist_angle
    p = (xyz @ a)
    tw = np.degrees(np.abs(2 * np.arctan2(p, w)))
    tw = np.where(np.hypot(p, w) < 1e-9, 0.0, tw)
    return (flex < lim[0] - 10) | (flex > lim[1] + 10) | (spread < lim[2] - 15) | (spread > lim[3] + 15) | (tw > 30)


def measure(path_and_overlap):
    path, do_overlap = path_and_overlap
    p = Path(path)
    c = json.loads(p.read_text(encoding="utf-8"))
    a0, a1 = c["active"]
    steps = glitches = 0
    max_step = 0.0
    fpose = fbad = 0
    for b, arr in c["tracks"].items():
        if not b.endswith(GROUP_SUFFIXES):
            continue
        Q = np.asarray(arr, dtype=float).reshape(-1, 4)[a0:a1 + 1]
        if len(Q) < 2:
            continue
        d = np.degrees(2 * np.arccos(np.clip(np.abs((Q[1:] * Q[:-1]).sum(1)), 0, 1)))
        steps += len(d)
        glitches += int((d > GLITCH_DEG).sum())
        max_step = max(max_step, float(d.max()))
        seg = next((k for k in SEGS if b.endswith(k)), None)
        if seg and "Thumb" not in b and b in _rest:
            bad = finger_out_of_range(Q, _rest[b], retarget_v2.LIMITS[seg])
            fpose += len(bad)
            fbad += int(bad.sum())
    reps = c.get("repetitions_s") or []
    rep_ok = None
    covers = None
    if len(reps) >= 2:
        l1, l2 = reps[0][1] - reps[0][0], reps[1][1] - reps[1][0]
        rep_ok = abs(l1 - l2) / max(l1, l2, 1e-6) <= 0.25
    sr = c.get("source_range_s")
    if sr and reps:
        covers = any(sr[0] <= r[0] + 0.05 and sr[1] >= r[1] - 0.05 for r in reps)
    out = {
        "file": p.parent.name + "/" + p.name, "english": c.get("english"), "category": c.get("category"),
        "frames": c["frames"], "seconds": round(c["frames"] / c["fps"], 3), "bytes": p.stat().st_size,
        "steps": steps, "glitches": glitches, "max_step_deg": round(max_step, 1),
        "finger_frames": fpose, "finger_bad": fbad,
        "hand_coverage": (c.get("quality") or {}).get("hand_coverage"),
        "reps_found": (c.get("quality") or {}).get("reps_found"),
        "reps_similar": rep_ok, "covers_whole_rep": covers, "flags": c.get("flags") or [],
    }
    if do_overlap:
        import contact_v3
        T = {b: np.asarray(v, dtype=float).reshape(-1, 4) for b, v in c["tracks"].items()}
        sides, _ = contact_v3.decide_sides(_body, T, c["frames"])
        pen = contact_v3.contact_report(_body, T, c["frames"], sides)
        out["overlap_max_cm"] = round(100 * float(pen.max()), 2)
        out["overlap_frames_over_1cm"] = int((pen > 0.01).sum())
    return out


def pct(a, b):
    return round(100.0 * a / max(b, 1), 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", default=str(config.DATA_DIR / "clips_v4"))
    ap.add_argument("--rest", default=str(config.REST_POSE_FILE))
    ap.add_argument("--hand-scale", type=float, default=1.0, help="Miko: 1.36 (bigger hands)")
    ap.add_argument("--overlap-sample", type=int, default=500, help="clips checked for hand overlap; 0 = all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    clips_dir = Path(args.clips).resolve()
    files = sorted(str(f) for f in clips_dir.glob("*/*.json"))
    rng = random.Random(args.seed)
    ov = set(files) if args.overlap_sample <= 0 else set(rng.sample(files, min(args.overlap_sample, len(files))))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.rest, args.hand_scale)) as ex:
        rows = []
        for r in ex.map(measure, [(f, f in ov) for f in files], chunksize=8):
            rows.append(r)
            if len(rows) % 500 == 0:
                print(f"  {len(rows)}/{len(files)} clips measured ({time.time() - t0:.0f} s)", flush=True)
    el = time.time() - t0

    n = len(rows)
    steps = sum(r["steps"] for r in rows)
    gl = sum(r["glitches"] for r in rows)
    ff = sum(r["finger_frames"] for r in rows)
    fb = sum(r["finger_bad"] for r in rows)
    rs = [r for r in rows if r["reps_similar"] is not None]
    cv = [r for r in rows if r["covers_whole_rep"] is not None]
    ovr = [r for r in rows if "overlap_max_cm" in r]
    hc = np.array([r["hand_coverage"] for r in rows if r["hand_coverage"] is not None])
    secs = np.array([r["seconds"] for r in rows])
    kb = np.array([r["bytes"] for r in rows]) / 1024
    summary = {
        "clips_dir": clips_dir.name, "clips": n, "measured_at": time.strftime("%Y-%m-%d %H:%M"),
        "seconds_taken": round(el, 1),
        "glitch_steps": gl, "bone_steps": steps, "glitch_step_pct": pct(gl, steps),
        "clips_with_any_glitch": sum(r["glitches"] > 0 for r in rows),
        "finger_frames_out_of_range": fb, "finger_frames": ff, "finger_out_of_range_pct": pct(fb, ff),
        "repetitions_similar_pct": pct(sum(r["reps_similar"] for r in rs), len(rs)), "repetitions_checked": len(rs),
        "kept_whole_repetition_pct": pct(sum(r["covers_whole_rep"] for r in cv), len(cv)),
        "hand_coverage_median": round(float(np.median(hc)), 3) if len(hc) else None,
        "clips_hand_coverage_below_60pct": int((hc < 0.6).sum()),
        "clip_seconds_median": round(float(np.median(secs)), 2), "clip_seconds_p95": round(float(np.percentile(secs, 95)), 2),
        "clip_kb_median": round(float(np.median(kb)), 1), "clip_kb_p95": round(float(np.percentile(kb, 95)), 1),
        "overlap_clips_checked": len(ovr), "overlap_seed": args.seed,
        "overlap_clips_over_1cm": sum(r["overlap_max_cm"] > 1.0 for r in ovr),
        "overlap_clips_over_1cm_pct": pct(sum(r["overlap_max_cm"] > 1.0 for r in ovr), len(ovr)),
        "overlap_frames_over_1cm": sum(r["overlap_frames_over_1cm"] for r in ovr),
        "overlap_worst_cm": max((r["overlap_max_cm"] for r in ovr), default=None),
        "clips_flagged_review": sum(any("review" in f for f in r["flags"]) for r in rows),
    }
    out = Path(args.out) if args.out else config.ROOT / "tests" / "results" / f"library_metrics_{clips_dir.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    worst = sorted(rows, key=lambda r: (-r["glitches"], -r.get("overlap_max_cm", 0)))[:25]
    out.write_text(json.dumps({"summary": summary, "worst_25": worst}, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k:34s} {v}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
