"""
Step 1 for HFAD: video -> MediaPipe landmarks (.npz), using the main pipeline's extractor unchanged.

    python backend/hfad/extract_hfad.py                  # all 788 videos (resumable)
    python backend/hfad/extract_hfad.py --words give friend "i(me)" not
    python backend/hfad/extract_hfad.py --category "HFAD"   # exact category from the manifest
    python backend/hfad/extract_hfad.py --limit 20 --workers 4

Output: data/hfad/landmarks/<word>.npz  (never data/landmarks)
HFAD videos are 640x480, 25 fps, about 2 s each, so this is ~3x faster per video than psl.org.pk.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import hfad_config as H
import config  # noqa: E402  (main pipeline settings: model files, fps limit)


def landmark_path(rec):
    return H.LANDMARKS_DIR / f"{rec['id']}.npz"


def process_one(video, out, pose_model, use_face):
    from extract_landmarks import Landmarkers, extract_video      # main pipeline, unchanged
    t0 = time.time()
    lm = Landmarkers(pose_model, use_face=use_face)
    try:
        data = extract_video(video, lm)
    finally:
        lm.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data, video=str(video))
    tmp.replace(out)
    hand_ok = (~np.isnan(data["hands_img"][:, :, 0, 0])).mean(axis=0)
    return f"{out.stem}: {len(data['frame'])} frames, hands found L {hand_ok[0]:.0%} R {hand_ok[1]:.0%}, {time.time() - t0:.1f}s"


def main():
    from extract_landmarks import Landmarkers, default_workers
    from prepare_hfad import load_manifest
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--words", nargs="*", help="video ids (file name without pk-hfad-1_ and .mp4)")
    ap.add_argument("--category", help="only this manifest category, e.g. HFAD, HFAD Numbers")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pose-model", default=config.POSE_MODEL)
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--workers", type=int, default=default_workers())
    args = ap.parse_args()

    recs = load_manifest()
    if args.words:
        want = set(args.words)
        recs = [r for r in recs if r["id"] in want]
        missing = want - {r["id"] for r in recs}
        if missing:
            print(f"not in manifest: {', '.join(sorted(missing))}")
    if args.category:
        recs = [r for r in recs if r["category"] == args.category]
    recs = [r for r in recs if (H.HFAD_DIR / r["local_path"]).exists()]
    todo = [r for r in recs if args.force or not landmark_path(r).exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(recs)} videos, {len(todo)} to extract -> {H.LANDMARKS_DIR}")
    if not todo:
        return
    Landmarkers(args.pose_model, use_face=not args.no_face).close()     # one clear message if models are missing
    workers = max(1, min(args.workers, len(todo)))
    print(f"processing with {workers} worker(s)")
    t_start, done = time.time(), 0
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = {pool.submit(process_one, str(H.HFAD_DIR / r["local_path"]), str(landmark_path(r)),
                            args.pose_model, not args.no_face): r for r in todo}
        for fut in as_completed(futs):
            done += 1
            try:
                print(f"[{done}/{len(todo)}] {fut.result()}", flush=True)
            except Exception as e:
                print(f"[{done}/{len(todo)}] FAIL {futs[fut]['id']}: {e}", flush=True)
        pool.shutdown()
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C). Finished videos are saved; run again to continue.")
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    el = time.time() - t_start
    print(f"extracted {done} videos in {el / 60:.1f} min ({el / max(done, 1):.1f}s per video)")


if __name__ == "__main__":
    main()
