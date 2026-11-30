"""
EXPERIMENT (v3) = v2 + hands that cover each other + hands that must not pass through each other.

    python backend/tools/try_v3.py 179-emergency-landing

Writes  data/clips/_v2/<category>/<video>_v3.json        (same repetition as the original)
        data/clips/_v2/<category>/<video>_v3_report.json
        and refreshes <video>.json / <video>_original.json (v2 and original) for the compare page.
View:   http://localhost:5173/compare_v2.html?clip=<category>/<video>.json&v2=_v3

Delete this file and pipeline/contact_v3.py to undo v3 (v2 keeps working without them).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import try_v2 as t2  # noqa: E402  (also sets up the import paths)
import clean as clean_v1  # noqa: E402
import clean_v2  # noqa: E402
import config  # noqa: E402
import contact_v3  # noqa: E402
import retarget as retarget_v1  # noqa: E402
import retarget_v2  # noqa: E402
from extract_landmarks import load_manifest  # noqa: E402


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "179-emergency-landing"
    npz = next(config.LANDMARKS_DIR.glob(f"*/{stem}.npz"))
    r = {Path(m["local_path"]).stem: m for m in load_manifest()}.get(stem, {})
    meta = {"id": stem, "gloss": r.get("gloss") or stem.split("-", 1)[-1], "english": r.get("english"),
            "urdu": r.get("urdu"), "roman_urdu": r.get("roman_urdu"), "category": r.get("category"),
            "variant": r.get("variant", 1), "handshape": r.get("handshape_dominant"),
            "source_video": r.get("video_url")}
    raw = dict(np.load(npz))

    print("ORIGINAL")
    c1 = clean_v1.clean(dict(raw))
    clip1 = retarget_v1.build_clip(c1, meta)
    print("V2 / V3 (same repetition as the original)")
    c2 = clean_v2.clean(t2.crop_raw(raw, *c1["source_range_s"]))
    clip2 = retarget_v2.build_clip(c2, meta)
    clip3a = retarget_v2.build_clip(c2, meta, occlusion_hold=True)
    print("    contact: ", end="")
    clip3, rep = contact_v3.resolve(clip3a)
    print(json.dumps(rep))

    # contact numbers for all three, measured the same way
    def overlap(clip):
        body = contact_v3.Body()
        n = clip["frames"]
        T = {b: np.array(v).reshape(-1, 4) for b, v in clip["tracks"].items()}
        sides, near = contact_v3.decide_sides(body, T, n)
        p = contact_v3.contact_report(body, T, n, sides)
        return round(100 * p.max(), 1), int((p > 0.005).sum()), int(near.sum())

    ms = [t2.metrics(c) for c in (clip1, clip2, clip3)]
    ov = [overlap(c) for c in (clip1, clip2, clip3)]
    print("\n%-38s %9s %9s %9s" % ("", "original", "v2", "v3"))
    for g in t2.GROUPS:
        print("%-38s %8.2f%% %8.2f%% %8.2f%%" % (f"{g}: steps >45deg/frame", *[m[g]["jumps_pct"] for m in ms]))
    k = "finger_poses_outside_human_range_pct"
    print("%-38s %8.1f%% %8.1f%% %8.1f%%" % ("finger poses outside human range", *[m[k] for m in ms]))
    print("%-38s %9d %9d %9d" % ("frames with palms closer than 16 cm", *[o[2] for o in ov]))
    print("%-38s %9.1f %9.1f %9.1f" % ("deepest hand-through-hand (cm)", *[o[0] for o in ov]))
    print("%-38s %9d %9d %9d" % ("frames with hands through >5 mm", *[o[1] for o in ov]))
    print("v3 info:", json.dumps({k: v for k, v in clip3["experiment"].items() if k != "rejected"}))

    out = config.CLIPS_DIR / "_v2" / npz.parent.name
    out.mkdir(parents=True, exist_ok=True)
    w = lambda name, obj: (out / name).write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")),  # noqa: E731
                                                  encoding="utf-8")
    w(f"{stem}.json", clip2)
    w(f"{stem}_original.json", clip1)
    w(f"{stem}_v3.json", clip3)
    (out / f"{stem}_v3_report.json").write_text(json.dumps(
        {"labels": ["original", "v2", "v3"], "motion": ms,
         "contact": [{"deepest_cm": o[0], "frames_over_5mm": o[1], "close_frames": o[2]} for o in ov],
         "v3": clip3["experiment"]}, indent=1), encoding="utf-8")
    print(f"\nopen  http://localhost:5173/compare_v2.html?clip={npz.parent.name}/{stem}.json&v2=_v3")


if __name__ == "__main__":
    main()
