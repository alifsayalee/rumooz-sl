"""
Build avatar clips for every video with the LATEST pipeline (v3) into their own folder.

    python backend/pipeline/build_clips_v3.py                      # every video that has landmarks
    python backend/pipeline/build_clips_v3.py --category 3-airport # one category
    python backend/pipeline/build_clips_v3.py --force              # rebuild clips that already exist
    python backend/pipeline/build_clips_v3.py --workers 4          # videos processed at the same time
    python backend/pipeline/build_clips_v3.py --index-only         # only rebuild clips_index.json

Output:  data/clips_v3/<category>/<video>.json  +  data/clips_v3/clips_index.json
         (same clip format as data/clips, so the same player can play them)
The v1 clips in data/clips are not touched. Uses the existing landmark files (data/landmarks);
MediaPipe is not run again. Resumable: finished videos are skipped unless --force.

v3 per video (the version measured on the 30-video batch, pipeline "v3.6"):
  1. the original clean.py chooses which of the two repetitions to use (same as v1)
  2. clean_v2: impossible hand detections are removed, then gaps filled / smoothed
  3. retarget_v2 (occlusion_hold): rotations, joint limits, continuous forearm twist, hand gaps
     filled in rotation space, a hand hidden behind the other hand keeps its pose
  4. contact_v3: hands may not pass through each other (wrists pushed apart, max 5 cm)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

PIPELINE = "v3.6"
CLIPS_V3_DIR = Path(os.environ.get("PSL_CLIPS_V3_DIR", config.DATA_DIR / "clips_v3"))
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


def clip_path(npz):
    return CLIPS_V3_DIR / npz.parent.name / (npz.stem + ".json")


def build_one(npz_path, meta):
    """Runs in a worker process. Returns a one-line summary."""
    import clean as clean_v1
    import clean_v2
    import contact_v3
    import retarget_v2
    quiet = lambda *a, **k: None  # noqa: E731
    t0 = time.time()
    npz = Path(npz_path)
    raw = dict(np.load(npz))
    c1 = clean_v1.clean(dict(raw), log=quiet)                       # 1. repetition choice as in v1
    c2 = clean_v2.clean(crop_raw(raw, *c1["source_range_s"]), log=quiet)   # 2.
    clip = retarget_v2.build_clip(c2, meta, occlusion_hold=True)     # 3.
    clip, rep = contact_v3.resolve(clip)                              # 4.
    clip["pipeline"] = PIPELINE
    clip["quality"]["reps_found"] = c1["reps_found"]                 # repetitions in the whole video
    out = clip_path(npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(clip, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")
    tmp.replace(out)
    rej = clip["experiment"].get("rejected") or {}
    dropped = sum(r["detected"] - r["kept"] for r in rej.values()) if rej else 0
    return (f"{npz.name}: {clip['frames']} frames, {dropped} bad hand frames removed, hand overlap "
            f"{rep['max_overlap_cm']['before']}->{rep['max_overlap_cm']['after']} cm, {time.time() - t0:.1f}s")


def rebuild_index():
    index = {}
    for f in sorted(CLIPS_V3_DIR.glob("*/*.json")):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if c.get("format") != "psl-avatar-clip":
            continue
        key = c.get("gloss") or f.stem
        index.setdefault(key, []).append({
            "file": f.relative_to(CLIPS_V3_DIR).as_posix(),
            "english": c.get("english"), "urdu": c.get("urdu"), "category": c.get("category"),
            "variant": c.get("variant"), "frames": c["frames"], "quality": c.get("quality"),
        })
    out = CLIPS_V3_DIR / "clips_index.json"
    CLIPS_V3_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"index: {len(index)} words, {sum(len(v) for v in index.values())} clips -> {out}")


def main():
    from extract_landmarks import load_manifest
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", help="substring of the category folder, e.g. 3-airport")
    ap.add_argument("--videos", nargs="*", help="only these videos (names without extension)")
    ap.add_argument("--force", action="store_true", help="rebuild clips that already exist")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--limit", type=int, default=0, help="stop after this many videos (run again to continue)")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()

    if args.index_only:
        rebuild_index()
        return
    meta_by_video = {Path(r["local_path"]).stem: r for r in load_manifest()}
    npzs = sorted(config.LANDMARKS_DIR.glob(f"*{args.category or ''}*/*.npz"))
    npzs = [p for p in npzs if not p.name.endswith(".tmp.npz")]
    if args.videos:
        npzs = [p for p in npzs if p.stem in set(args.videos)]
    todo = [p for p in npzs if args.force or not clip_path(p).exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(npzs)} landmark files, {len(todo)} to build with pipeline {PIPELINE} -> {CLIPS_V3_DIR}")
    jobs = []
    for p in todo:
        r = meta_by_video.get(p.stem, {})
        meta = {"id": p.stem, "gloss": r.get("gloss") or p.stem.split("-", 1)[-1].split("_v")[0],
                "english": r.get("english"), "urdu": r.get("urdu"), "roman_urdu": r.get("roman_urdu"),
                "category": r.get("category"), "variant": r.get("variant", 1),
                "handshape": r.get("handshape_dominant"), "source_video": r.get("video_url")}
        jobs.append((str(p), meta))

    t_start, done, failed = time.time(), 0, []
    if jobs:
        workers = max(1, min(args.workers, len(jobs)))
        print(f"using {workers} worker(s)")
        pool = ProcessPoolExecutor(max_workers=workers)
        try:
            futs = {pool.submit(build_one, p, m): p for p, m in jobs}
            for fut in as_completed(futs):
                done += 1
                try:
                    print(f"[{done}/{len(jobs)}] {fut.result()}", flush=True)
                except Exception as e:  # keep going with the rest
                    failed.append(Path(futs[fut]).name)
                    print(f"[{done}/{len(jobs)}] FAIL {Path(futs[fut]).name}: {type(e).__name__}: {e}", flush=True)
            pool.shutdown()
        except KeyboardInterrupt:
            print("\nStopped (Ctrl+C). Finished clips are saved; run again to continue.")
            pool.shutdown(wait=False, cancel_futures=True)
            rebuild_index()
            raise
        el = time.time() - t_start
        print(f"built {done - len(failed)} clips in {el / 60:.1f} min ({el / max(done, 1):.1f}s each)"
              + (f", {len(failed)} failed: {', '.join(failed)}" if failed else ""))
    rebuild_index()


if __name__ == "__main__":
    main()
