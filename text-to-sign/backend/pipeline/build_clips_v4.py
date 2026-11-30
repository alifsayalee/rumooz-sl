"""
Build avatar clips for every video with pipeline v4 into their own folder.

    python backend/pipeline/build_clips_v4.py                      # every video that has landmarks
    python backend/pipeline/build_clips_v4.py --category 3-airport # one category
    python backend/pipeline/build_clips_v4.py --force              # rebuild clips that already exist
    python backend/pipeline/build_clips_v4.py --workers 4
    python backend/pipeline/build_clips_v4.py --index-only         # only rebuild clips_index.json + review.json

Output:  data/clips_v4/<category>/<video>.json + clips_index.json + review.json (clips worth a look)
Same clip format as data/clips and data/clips_v3. Those folders are not touched. Uses the existing
landmark files (MediaPipe is not run again). Resumable: finished videos are skipped unless --force.

v4 = v3 with complete signs:
  1. clean_v4: impossible hand detections removed (as v2); the two repetitions are found from the
     pauses between them (hands dropped back to rest), and one WHOLE repetition is kept
  2. retarget_v2 (occlusion_hold): rotations, joint limits, continuous forearm twist, hand gaps
     filled in rotation space, a hand hidden behind the other hand keeps its pose
  3. contact_v3: hands may not pass through each other (wrists pushed apart, max 5 cm)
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

PIPELINE = "v4.0"
CLIPS_V4_DIR = Path(os.environ.get("PSL_CLIPS_V4_DIR", config.DATA_DIR / "clips_v4"))
def clip_path(npz):
    return CLIPS_V4_DIR / npz.parent.name / (npz.stem + ".json")


def build_one(npz_path, meta):
    """Runs in a worker process. Returns a one-line summary."""
    import clean_v4
    import contact_v3
    import retarget_v2
    quiet = lambda *a, **k: None  # noqa: E731
    t0 = time.time()
    npz = Path(npz_path)
    raw = dict(np.load(npz))
    c = clean_v4.clean(raw, log=quiet)                                # 1. whole repetition
    clip = retarget_v2.build_clip(c, meta, occlusion_hold=True)       # 2.
    clip, rep = contact_v3.resolve(clip)                              # 3.
    clip["pipeline"] = PIPELINE
    clip["repetitions_s"] = c["rep_ranges_s"]
    clip["flags"] = c["flags"]
    out = clip_path(npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(clip, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")
    tmp.replace(out)
    rej = clip["experiment"].get("rejected") or {}
    dropped = sum(r["detected"] - r["kept"] for r in rej.values()) if rej else 0
    note = f"  [{'; '.join(c['flags'])}]" if c["flags"] else ""
    return (f"{npz.name}: {clip['frames'] / clip['fps']:.1f}s clip, {dropped} bad hand frames removed, hand overlap "
            f"{rep['max_overlap_cm']['before']}->{rep['max_overlap_cm']['after']} cm, {time.time() - t0:.1f}s{note}")


def rebuild_index():
    index, review = {}, []
    for f in sorted(CLIPS_V4_DIR.glob("*/*.json")):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if c.get("format") != "psl-avatar-clip":
            continue
        key = c.get("gloss") or f.stem
        index.setdefault(key, []).append({
            "file": f.relative_to(CLIPS_V4_DIR).as_posix(),
            "english": c.get("english"), "urdu": c.get("urdu"), "category": c.get("category"),
            "variant": c.get("variant"), "frames": c["frames"], "quality": c.get("quality"),
        })
        if c.get("flags"):
            review.append({"file": f.relative_to(CLIPS_V4_DIR).as_posix(), "english": c.get("english"),
                           "repetitions_s": c.get("repetitions_s"), "used_s": c.get("source_range_s"),
                           "flags": c["flags"]})
    out = CLIPS_V4_DIR / "clips_index.json"
    CLIPS_V4_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (CLIPS_V4_DIR / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"index: {len(index)} words, {sum(len(v) for v in index.values())} clips -> {out}")
    print(f"review.json: {len(review)} clips with notes ({sum('review' in ' '.join(r['flags']) for r in review)} marked review)")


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
    print(f"{len(npzs)} landmark files, {len(todo)} to build with pipeline {PIPELINE} -> {CLIPS_V4_DIR}")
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
