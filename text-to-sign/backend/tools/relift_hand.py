"""
Fix ONE sign whose hand MediaPipe tracked badly in 3D, by rebuilding that hand's 3D shape from its 2D
image landmarks (which are reliable) and a known palm direction. Then rebuild that sign's clips.

    python backend/tools/relift_hand.py 72-verbs/5315-want --hand right --palm body            # preview only
    python backend/tools/relift_hand.py 72-verbs/5315-want --hand right --palm body --write    # replace the clips

Why: when the back of the hand faces the camera (palm on the chest, e.g. WANT), MediaPipe's depth (z)
for the hand is unreliable. For WANT its finger direction pointed ~60 deg towards the camera and the palm
normal flipped side every few frames, so 41 of 105 right-hand frames were rejected as impossible and
the avatar's hand stuck out, palm down, with a twisted forearm.

How:
  * x, y of every hand point come from the image (hands_img), converted to metres with one scale per
    video (median 3D palm length / median 2D palm length).
  * The knuckles and wrist lie in one plane facing the camera (z = 0): the palm faces the body (--palm
    body) or the camera (--palm camera).
  * Each finger and thumb bone keeps its real 3D length (median over the video). What the 2D image does
    not show of that length is depth, and it goes towards the palm side (fingers curl into the palm).
  * Hand-orientation prior: index knuckle on the thumb side, so the palm normal follows from the 2D
    image alone (no front/back flip possible).
Everything else (pose, other hand, face) is unchanged; the normal v4 pipeline then runs on the result.

Outputs: data/landmarks_relift/<category>/<video>.npz always. With --write: data/clips_v4/...json and
data/clips_v4_miko/...json are rebuilt from it (the old clips are kept in data/clips_backup/), the
clips_index.json entries are updated, and the clip notes what was fixed ("fixes").
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import config  # noqa: E402

SIDE = {"left": 0, "right": 1}
PALM = [0, 5, 9, 13, 17]


def relift(raw, side, palm="body"):
    """returns (new raw dict, report). Only hands_world[:, side] changes."""
    hi = raw["hands_img"].astype(np.float64)
    hw = raw["hands_world"].astype(np.float64)
    W, H = (float(v) for v in raw["size"])
    ok = ~np.isnan(hi[:, side, 0, 0])
    P2 = hi[:, side, :, :2] * (W, H)                                  # pixels
    # one scale for the whole video: 3D palm length (wrist -> middle knuckle) / 2D palm length
    l3 = np.linalg.norm(hw[ok, side, 9] - hw[ok, side, 0], axis=1)
    l2 = np.linalg.norm(P2[ok, 9] - P2[ok, 0], axis=1)
    scale = float(np.median(l3) / np.percentile(l2, 75))             # 75th pct: frames where the palm is flat-on
    # true bone lengths (median of MediaPipe's 3D, which is fine for lengths)
    bone = {}
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4)] + [(k, k + 1) for c in (5, 9, 13, 17) for k in (c, c + 1, c + 2)]
    for a, b in pairs:
        bone[(a, b)] = float(np.median(np.linalg.norm(hw[ok, side, b] - hw[ok, side, a], axis=1)))
    sign = 1.0 if palm == "body" else -1.0                           # MediaPipe z: + = away from the camera
    out = hw.copy()
    for i in np.where(ok)[0]:
        p = np.zeros((21, 3))
        p[:, :2] = (P2[i] - P2[i].mean(axis=0)) * scale              # centred like MediaPipe's world points
        # flat palm (wrist + knuckles at z=0), bones keep their length: missing length = depth to palm side
        for a, b in pairs:
            if b in PALM:
                continue
            d2 = np.linalg.norm(p[b, :2] - p[a, :2])
            p[b, 2] = p[a, 2] + sign * np.sqrt(max(bone[(a, b)] ** 2 - d2 ** 2, 0.0))
        out[i, side] = p
    raw = dict(raw)
    raw["hands_world"] = out.astype(np.float32)
    # report: how much MediaPipe's fingers pointed into the camera, before / after
    def tilt(h):
        f = h[:, 9] - h[:, 0]
        return float(np.degrees(np.median(np.arcsin(np.clip(np.abs(f[:, 2]) / np.linalg.norm(f, axis=1), 0, 1)))))
    return raw, {"frames": int(ok.sum()), "scale_m_per_px": round(scale, 6),
                 "palm_tilt_to_camera_deg": {"before": round(tilt(hw[ok, side]), 1), "after": round(tilt(out[ok, side]), 1)}}


def build(raw, meta, miko=False):
    """the normal v4 pipeline (clean_v4 -> retarget_v2 occlusion_hold -> contact_v3), as build_clips_v4.py"""
    import clean_v4
    import contact_v3
    import retarget_v2
    if miko:
        import build_clips_v4_miko as m
        m.use_miko()
    quiet = lambda *a, **k: None  # noqa: E731
    c = clean_v4.clean(dict(raw), log=quiet)
    clip = retarget_v2.build_clip(c, meta, occlusion_hold=True)
    clip, rep = contact_v3.resolve(clip)
    clip["pipeline"] = "v4.0-miko" if miko else "v4.0"
    clip["repetitions_s"] = c["rep_ranges_s"]
    clip["flags"] = c["flags"]
    return json.loads(json.dumps(clip, default=float)), c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="<category>/<video>, e.g. 72-verbs/5315-want")
    ap.add_argument("--hand", choices=SIDE, default="right", help="signer's hand to rebuild")
    ap.add_argument("--palm", choices=["body", "camera"], default="body", help="which way the palm faces")
    ap.add_argument("--write", action="store_true", help="replace this sign's clips (old ones backed up)")
    ap.add_argument("--out", default=None, help="preview: write the rebuilt clips here instead")
    args = ap.parse_args()

    npz = config.LANDMARKS_DIR / f"{args.video}.npz"
    raw, rep = relift(dict(np.load(npz)), SIDE[args.hand], args.palm)
    fixed = config.DATA_DIR / "landmarks_relift" / f"{args.video}.npz"
    fixed.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fixed, **raw)
    print(f"{args.video}: {args.hand} hand rebuilt from 2D in {rep['frames']} frames; "
          f"finger direction tilted to the camera {rep['palm_tilt_to_camera_deg']['before']} deg -> "
          f"{rep['palm_tilt_to_camera_deg']['after']} deg  -> {fixed}")

    note = f"{args.hand} hand rebuilt from 2D landmarks, palm towards the {args.palm} (backend/tools/relift_hand.py)"
    for folder, miko in (("clips_v4", False), ("clips_v4_miko", True)):
        old_path = config.DATA_DIR / folder / f"{args.video}.json"
        old = json.loads(old_path.read_text(encoding="utf-8"))
        meta = {k: old.get(k) for k in ("id", "gloss", "english", "urdu", "roman_urdu", "category", "variant",
                                         "handshape", "source_video")}
        clip, c = build(raw, meta, miko)
        clip["fixes"] = [note]
        r = clip["experiment"]["rejected"][args.hand[0].upper()]
        print(f"  {folder}: {clip['frames']} frames, hand frames kept {r['kept']}/{r['detected']} "
              f"(before: {old['experiment']['rejected'][args.hand[0].upper()]['kept']}), "
              f"hand coverage {old['quality']['hand_coverage']:.2f} -> {clip['quality']['hand_coverage']:.2f}, "
              f"forearm twist {old['experiment'][f'{args.hand}_twist_deg_range']} -> {clip['experiment'][f'{args.hand}_twist_deg_range']}")
        if args.out:
            dst = Path(args.out) / folder / f"{args.video}.json"
        elif args.write:
            bak = config.DATA_DIR / "clips_backup" / folder / f"{args.video}.json"
            bak.parent.mkdir(parents=True, exist_ok=True)
            if not bak.exists():
                shutil.copy2(old_path, bak)
            dst = old_path
        else:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(clip, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        if args.write and not args.out:
            ip = config.DATA_DIR / folder / "clips_index.json"
            index = json.loads(ip.read_text(encoding="utf-8"))
            for es in index.values():
                for e in es:
                    if e["file"] == f"{args.video}.json":
                        e["frames"], e["quality"] = clip["frames"], clip.get("quality")
            ip.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"    -> {dst}")


if __name__ == "__main__":
    main()
