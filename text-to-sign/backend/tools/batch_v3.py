"""
EXPERIMENT: run original / v2 / v3 on many videos and compare.

    python backend/tools/batch_v3.py                      # default mix: 10 random + 10 most flicker + 10 most hand contact
    python backend/tools/batch_v3.py --random 20 --flicker 0 --contact 0
    python backend/tools/batch_v3.py --category 2-adverbs  # every video of a category
    python backend/tools/batch_v3.py --videos 5604-fearful 179-emergency-landing
    python backend/tools/batch_v3.py --limit 10            # stop after 10 new videos (run again to continue)
    python backend/tools/batch_v3.py --force               # redo videos already done

Resumable: the chosen list is saved in data/clips/_v2/batch_selection.json and finished videos are
skipped. Use --new-selection to pick a fresh mix.
Writes   data/clips/_v2/<category>/<video>{.json,_original.json,_v3.json}   (clips for the compare page)
         data/clips/_v2/batch_summary.json                                  (per video, read by the page)
         Claude outputs/v3_batch_summary.csv                                (open in Excel)
Compare: http://localhost:5173/compare_v2.html  -> pick a video from the "video" list
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import try_v2 as t2  # noqa: E402  (sets up import paths)
import clean as clean_v1  # noqa: E402
import clean_v2  # noqa: E402
import config  # noqa: E402
import contact_v3  # noqa: E402
import retarget as retarget_v1  # noqa: E402
import retarget_v2  # noqa: E402
from extract_landmarks import load_manifest  # noqa: E402

PIPELINE = "v3.6"      # bump when the v2/v3 code changes, so finished videos are redone
OUT = config.CLIPS_DIR / "_v2"
SEL_FILE = OUT / "batch_selection.json"
SUM_FILE = OUT / "batch_summary.json"
CSV_FILE = config.ROOT / "Claude outputs" / "v3_batch_summary.csv"


# --------------------------------------------------------------------------- choosing videos
def scan(npz):
    """Cheap per-video numbers used to choose videos: palm flips and closest hand contact."""
    d = np.load(npz)
    hw = d["hands_world"]
    flips = 0
    for s in (0, 1):
        n = np.cross(hw[:, s, 5] - hw[:, s, 0], hw[:, s, 17] - hw[:, s, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        ok = ~np.isnan(n[1:, 0]) & ~np.isnan(n[:-1, 0])
        flips += int((((n[1:] * n[:-1]).sum(1) < -0.5) & ok).sum())
    P = d["pose_world"][..., :3]
    sh = np.nanmedian(np.linalg.norm(P[:, 11] - P[:, 12], axis=1))
    gap = np.linalg.norm(P[:, [15, 17, 19]].mean(1) - P[:, [16, 18, 20]].mean(1), axis=1) / sh
    close = int((np.nan_to_num(gap, nan=9) < 0.45).sum())
    return flips, close


def choose(args):
    files = [p for p in sorted(config.LANDMARKS_DIR.glob("*/*.npz")) if not p.name.endswith(".tmp.npz")]
    if args.videos:
        want = set(args.videos)
        return [{"stem": p.stem, "group": "chosen"} for p in files if p.stem in want]
    if args.category:
        return [{"stem": p.stem, "group": p.parent.name} for p in files if args.category in p.parent.name]
    words = [p for p in files if "alphabet" not in p.parent.name]
    print(f"scanning {len(words)} videos to choose a mix...")
    info = {p.stem: scan(p) for p in words}
    picked, out = set(), []
    def take(stems, k, group):
        for s in stems:
            if k <= 0:
                break
            if s not in picked:
                picked.add(s)
                out.append({"stem": s, "group": group})
                k -= 1
    take(sorted(info, key=lambda s: -info[s][0]), args.flicker, "most flicker")
    take(sorted(info, key=lambda s: -info[s][1]), args.contact, "hands touch")
    rnd = list(info)
    random.Random(args.seed).shuffle(rnd)
    take(rnd, args.random, "random")
    return out


# --------------------------------------------------------------------------- measuring
def palm_follow_cm(clip, cleaned):
    """Mean distance (cm) between the avatar's palms and the signer's palms (pose points, relative to
    the shoulders, scaled to the avatar's size) inside the active part. Large = hands drifted away."""
    body = contact_v3.Body()
    T = {b: np.array(v).reshape(-1, 4) for b, v in clip["tracks"].items()}
    P = cleaned["pose_world"][..., :3] * retarget_v1.MP2VRM
    sh_s = np.nanmedian(np.linalg.norm(P[:, 11] - P[:, 12], axis=1))
    sh_a = np.linalg.norm(body.P["leftUpperArm"] - body.P["rightUpperArm"])
    a0, a1 = clip["active"]
    errs = []
    for i in range(a0, min(a1 + 1, clip["frames"])):
        X, _ = body.fk(T, i)
        mid_a = (X["leftUpperArm"] + X["rightUpperArm"]) / 2
        mid_s = (P[i, 11] + P[i, 12]) / 2
        for s, idx in (("left", [15, 17, 19]), ("right", [16, 18, 20])):
            sig = (P[i, idx].mean(0) - mid_s) * sh_a / sh_s
            if not np.isnan(sig).any():
                errs.append(np.linalg.norm((contact_v3.palm_centre(X, s) - mid_a) - sig))
    return round(100 * float(np.mean(errs)), 1) if errs else None


def overlap(clip):
    body = contact_v3.Body()
    T = {b: np.array(v).reshape(-1, 4) for b, v in clip["tracks"].items()}
    sides, near = contact_v3.decide_sides(body, T, clip["frames"])
    p = contact_v3.contact_report(body, T, clip["frames"], sides)
    return round(100 * p.max(), 1), int((p > 0.005).sum())


def glitch_pct(m):
    """All forearm + wrist + finger steps that rotate >45 deg in one frame, as % of steps."""
    j = sum(m[g]["jumps_over_45deg"] for g in t2.GROUPS)
    s = sum(m[g]["steps"] for g in t2.GROUPS)
    return round(100 * j / max(s, 1), 2)


def run_one(stem, meta_by):
    npz = next(config.LANDMARKS_DIR.glob(f"*/{stem}.npz"))
    r = meta_by.get(stem, {})
    meta = {"id": stem, "gloss": r.get("gloss") or stem.split("-", 1)[-1], "english": r.get("english"),
            "urdu": r.get("urdu"), "roman_urdu": r.get("roman_urdu"), "category": r.get("category"),
            "variant": r.get("variant", 1), "handshape": r.get("handshape_dominant"),
            "source_video": r.get("video_url")}
    raw = dict(np.load(npz))
    quiet = lambda *a, **k: None  # noqa: E731
    c1 = clean_v1.clean(dict(raw), log=quiet)
    clip1 = retarget_v1.build_clip(c1, meta)
    c2 = clean_v2.clean(t2.crop_raw(raw, *c1["source_range_s"]), log=quiet)
    clip2 = retarget_v2.build_clip(c2, meta)
    clip3, rep = contact_v3.resolve(retarget_v2.build_clip(c2, meta, occlusion_hold=True))

    folder = OUT / npz.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    for suffix, c in (("", clip2), ("_original", clip1), ("_v3", clip3)):
        (folder / f"{stem}{suffix}.json").write_text(json.dumps(c, ensure_ascii=False, separators=(",", ":")),
                                                      encoding="utf-8")
    m = [t2.metrics(c) for c in (clip1, clip2, clip3)]
    ov = [overlap(c) for c in (clip1, clip2, clip3)]
    k = "finger_poses_outside_human_range_pct"
    return {
        "file": f"{npz.parent.name}/{stem}.json", "stem": stem, "category": npz.parent.name,
        "english": meta["english"] or meta["gloss"],
        "glitch_pct": [glitch_pct(x) for x in m],
        "finger_out_of_range_pct": [x[k] for x in m],
        "overlap_cm": [o[0] for o in ov],
        "overlap_frames": [o[1] for o in ov],
        "palm_follow_cm": [palm_follow_cm(clip1, c1), palm_follow_cm(clip2, c2), palm_follow_cm(clip3, c2)],
        "hidden_hand_dropped": clip3["experiment"].get("hidden_hand_detections_dropped"),
        "wrist_push_cm": rep["max_wrist_push_cm"],
        "hand_coverage": [clip1["quality"]["hand_coverage"], clip2["quality"]["hand_coverage"]],
    }


# --------------------------------------------------------------------------- report
def write_reports(summary, selection):
    order = {s["stem"]: (i, s["group"]) for i, s in enumerate(selection)}
    rows = sorted(summary.values(), key=lambda r: order.get(r["stem"], (9999, ""))[0])
    for r in rows:
        r["group"] = order.get(r["stem"], (0, r.get("group", "")))[1]
    SUM_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    CSV_FILE.parent.mkdir(exist_ok=True)
    with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "word", "group",
                    "glitch % original", "glitch % v2", "glitch % v3",
                    "finger out-of-range % original", "v2", "v3",
                    "hand overlap cm original", "v2", "v3",
                    "overlap frames >5mm original", "v2", "v3",
                    "palm follow error cm original", "v2", "v3",
                    "hidden-hand detections dropped (L/R)", "max wrist push cm"])
        for r in rows:
            hd = r["hidden_hand_dropped"] or {}
            w.writerow([r["stem"], r["english"], r["group"], *r["glitch_pct"], *r["finger_out_of_range_pct"],
                        *r["overlap_cm"], *r["overlap_frames"], *r["palm_follow_cm"],
                        f"{hd.get('left', 0)}/{hd.get('right', 0)}", r["wrist_push_cm"]])
    return rows


def print_totals(rows):
    if not rows:
        return
    A = lambda key, i: np.array([r[key][i] for r in rows if r[key][i] is not None], float)  # noqa: E731
    print(f"\n{len(rows)} videos                         original        v2        v3")
    print("avg glitch steps (%%)             %9.2f %9.2f %9.2f" % tuple(A("glitch_pct", i).mean() for i in range(3)))
    print("videos with any glitch            %9d %9d %9d" % tuple((A("glitch_pct", i) > 0).sum() for i in range(3)))
    print("avg finger poses out of range (%%)%9.1f %9.1f %9.1f" % tuple(A("finger_out_of_range_pct", i).mean() for i in range(3)))
    print("videos with hands through >1 cm   %9d %9d %9d" % tuple((A("overlap_cm", i) > 1.0).sum() for i in range(3)))
    print("worst hand overlap (cm)           %9.1f %9.1f %9.1f" % tuple(A("overlap_cm", i).max() for i in range(3)))
    print("avg palm follow error (cm)        %9.1f %9.1f %9.1f" % tuple(A("palm_follow_cm", i).mean() for i in range(3)))
    print("worst palm follow error (cm)      %9.1f %9.1f %9.1f" % tuple(A("palm_follow_cm", i).max() for i in range(3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--category")
    ap.add_argument("--random", type=int, default=10)
    ap.add_argument("--flicker", type=int, default=10)
    ap.add_argument("--contact", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many new videos")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--new-selection", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    explicit = bool(args.videos or args.category)
    if explicit or args.new_selection or not SEL_FILE.exists():
        selection = choose(args)
        if not explicit:
            SEL_FILE.write_text(json.dumps(selection, indent=1), encoding="utf-8")
    else:
        selection = json.loads(SEL_FILE.read_text(encoding="utf-8"))
    summary = {r["stem"]: r for r in json.loads(SUM_FILE.read_text(encoding="utf-8"))} if SUM_FILE.exists() else {}
    meta_by = {Path(m["local_path"]).stem: m for m in load_manifest()}

    todo = [s for s in selection if args.force or summary.get(s["stem"], {}).get("pipeline") != PIPELINE]
    print(f"{len(selection)} videos selected, {len(todo)} to do")
    done = 0
    for s in todo:
        if args.limit and done >= args.limit:
            break
        t0 = time.time()
        try:
            row = run_one(s["stem"], meta_by)
            row["group"] = s["group"]
            row["pipeline"] = PIPELINE
            summary[s["stem"]] = row
            print(f"[{done + 1}/{len(todo)}] {s['stem']:<40} glitch {row['glitch_pct'][0]:.2f}->{row['glitch_pct'][2]:.2f}%  "
                  f"overlap {row['overlap_cm'][0]}->{row['overlap_cm'][2]} cm  follow {row['palm_follow_cm'][0]}->"
                  f"{row['palm_follow_cm'][2]} cm  ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # keep going
            print(f"[{done + 1}/{len(todo)}] {s['stem']}: FAILED {type(e).__name__}: {e}", flush=True)
        done += 1
        write_reports(summary, selection)
    rows = write_reports(summary, selection)
    sel = {s["stem"] for s in selection}
    print_totals([r for r in rows if r["stem"] in sel])
    print(f"\nsummary: {CSV_FILE}\ncompare: http://localhost:5173/compare_v2.html  (pick a video from the list)")


if __name__ == "__main__":
    main()
