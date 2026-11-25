"""
EXPERIMENT (v2): build ONE sign with the original pipeline and with the v2 fixes, and compare.

    python backend/tools/try_v2.py 179-emergency-landing

Writes  data/clips/_v2/<category>/<video>.json           v2, same repetition as the original
        data/clips/_v2/<category>/<video>_ownrep.json    v2, repetition chosen by v2
        data/clips/_v2/<category>/<video>_original.json  original pipeline (rebuilt, for comparison)
        data/clips/_v2/<category>/<video>_report.json    the numbers printed below
The real clip in data/clips/<category>/ is not touched.
The _v2 folder is one level deeper than normal clips, so build_clips.py / clips_index.json ignore it.
View both side by side:  npm run dev  ->  http://localhost:5173/compare_v2.html?clip=<category>/<video>.json

Delete this file, pipeline/clean_v2.py, pipeline/retarget_v2.py, frontend/compare_v2.html,
frontend/src/compare_v2.tsx and data/clips/_v2 to undo the experiment.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import config  # noqa: E402
import clean as clean_v1  # noqa: E402
import clean_v2  # noqa: E402
import retarget as retarget_v1  # noqa: E402
import retarget_v2  # noqa: E402
from extract_landmarks import load_manifest  # noqa: E402

GROUPS = {"forearm": ("LowerArm",), "wrist": ("Hand",),
          "fingers": ("Proximal", "Intermediate", "Distal", "Metacarpal")}


def group_of(b):
    for g, keys in GROUPS.items():
        if any(b.endswith(k) for k in keys):
            return g
    return None


def metrics(clip):
    """Counts of physically implausible motion inside the active part of a clip."""
    a0, a1 = clip["active"]
    rt = retarget_v1.Retargeter()
    out = {g: {"steps": 0, "jumps_over_45deg": 0, "spikes": 0} for g in GROUPS}
    bad_pose = 0
    pose_frames = 0
    for b, arr in clip["tracks"].items():
        g = group_of(b)
        if not g:
            continue
        Q = np.array(arr).reshape(-1, 4)[a0:a1 + 1]
        if len(Q) < 3:
            continue
        d = np.degrees(2 * np.arccos(np.clip(np.abs((Q[1:] * Q[:-1]).sum(1)), 0, 1)))
        skip = np.degrees(2 * np.arccos(np.clip(np.abs((Q[2:] * Q[:-2]).sum(1)), 0, 1)))
        out[g]["steps"] += len(d)
        out[g]["jumps_over_45deg"] += int((d > 45).sum())
        # spike = goes away >25 deg and comes straight back
        out[g]["spikes"] += int(((d[:-1] > 25) & (d[1:] > 25) & (skip < 0.5 * np.minimum(d[:-1], d[1:]))).sum())
        if g == "fingers" and "Thumb" not in b:
            seg = next(k for k in ("Proximal", "Intermediate", "Distal") if b.endswith(k))
            lim = retarget_v2.LIMITS[seg]
            a = rt.rest[b]
            f, n = retarget_v2.bone_axes(a)
            for q in Q:
                r = retarget_v2.rotvec(q)
                flex, spread = np.degrees(np.dot(r, f)), np.degrees(np.dot(r, n))
                tw = np.degrees(abs(retarget_v2.twist_angle(q, a)))
                pose_frames += 1
                bad_pose += (flex < lim[0] - 10 or flex > lim[1] + 10 or spread < lim[2] - 15
                             or spread > lim[3] + 15 or tw > 30)
    for g in out:
        s = out[g]["steps"]
        out[g]["jumps_pct"] = round(100 * out[g]["jumps_over_45deg"] / max(s, 1), 2)
    out["finger_poses_outside_human_range_pct"] = round(100 * bad_pose / max(pose_frames, 1), 1)
    return out


PER_FRAME = ("frame", "pose_img", "pose_world", "hands_img", "hands_world", "hand_score",
             "face_blend", "face_matrix", "brightness")


def crop_raw(raw, t0, t1, margin=0.4):
    """Keep only the raw frames between t0 and t1 seconds (+ margin), i.e. one repetition."""
    t = np.asarray(raw["frame"], float) / float(raw["fps_src"])
    keep = (t >= t0 - margin) & (t <= t1 + margin)
    out = dict(raw)
    for k in PER_FRAME:
        out[k] = raw[k][keep]
    return out


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "179-emergency-landing"
    npz = next(config.LANDMARKS_DIR.glob(f"*/{stem}.npz"))
    r = {Path(m["local_path"]).stem: m for m in load_manifest()}.get(stem, {})
    meta = {"id": stem, "gloss": r.get("gloss") or stem.split("-", 1)[-1], "english": r.get("english"),
            "urdu": r.get("urdu"), "roman_urdu": r.get("roman_urdu"), "category": r.get("category"),
            "variant": r.get("variant", 1), "handshape": r.get("handshape_dominant"),
            "source_video": r.get("video_url")}
    raw = dict(np.load(npz))

    print("ORIGINAL pipeline")
    c1 = clean_v1.clean(dict(raw))
    clip1 = retarget_v1.build_clip(c1, meta)
    print("V2 pipeline, same repetition as the original (fair comparison)")
    c2 = clean_v2.clean(crop_raw(raw, *c1["source_range_s"]))
    clip2 = retarget_v2.build_clip(c2, meta)
    print("V2 pipeline, choosing the repetition itself")
    c3 = clean_v2.clean(dict(raw))
    clip3 = retarget_v2.build_clip(c3, meta)

    m1, m2, m3 = metrics(clip1), metrics(clip2), metrics(clip3)
    print("\n%-36s %9s %12s %12s" % ("inside the sign (active part)", "original", "v2 same rep", "v2 own rep"))
    for g in GROUPS:
        print("%-36s %8.2f%% %11.2f%% %11.2f%%" % (f"{g}: steps rotating >45deg/frame",
              m1[g]["jumps_pct"], m2[g]["jumps_pct"], m3[g]["jumps_pct"]))
        print("%-36s %9d %12d %12d" % (f"{g}: jump-and-back spikes", m1[g]["spikes"], m2[g]["spikes"], m3[g]["spikes"]))
    k = "finger_poses_outside_human_range_pct"
    print("%-36s %8.1f%% %11.1f%% %11.1f%%" % ("finger poses outside human range", m1[k], m2[k], m3[k]))
    print("%-36s %9s %12s %12s" % ("source part of video (s)", c1["source_range_s"], c2["source_range_s"], c3["source_range_s"]))
    print("v2 same rep:", json.dumps(clip2["experiment"]))
    print("v2 own rep :", json.dumps(clip3["experiment"]))

    out = config.CLIPS_DIR / "_v2" / npz.parent.name / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clip2, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out.parent / f"{stem}_original.json").write_text(
        json.dumps(clip1, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out.parent / f"{stem}_ownrep.json").write_text(
        json.dumps(clip3, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out.parent / f"{stem}_report.json").write_text(json.dumps(
        {"original": m1, "v2_same_rep": m2, "v2_own_rep": m3,
         "source_range_s": {"original": c1["source_range_s"], "v2_same_rep": c2["source_range_s"],
                            "v2_own_rep": c3["source_range_s"]},
         "experiment": {"v2_same_rep": clip2["experiment"], "v2_own_rep": clip3["experiment"]}}, indent=1),
        encoding="utf-8")
    print(f"\nwrote {out}")
    print(f"open  http://localhost:5173/compare_v2.html?clip={npz.parent.name}/{stem}.json")


if __name__ == "__main__":
    main()
