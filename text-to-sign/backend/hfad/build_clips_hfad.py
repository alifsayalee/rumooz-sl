"""
Step 2 for HFAD: landmarks -> avatar clips, in their own folder.

    python backend/hfad/build_clips_hfad.py               # every HFAD video that has landmarks
    python backend/hfad/build_clips_hfad.py --words give friend
    python backend/hfad/build_clips_hfad.py --force       # rebuild existing clips
    python backend/hfad/build_clips_hfad.py --index-only

Output: data/hfad/clips/hfad/<word>.json + data/hfad/clips/clips_index.json + review.json
Same clip format as data/clips_v4 (the frontend player can play them). Steps:
  1. clean_hfad   one performance per video (NOT two repetitions like psl.org.pk)
  2. retarget_v2  (occlusion_hold)  - main pipeline, unchanged
  3. contact_v3   hands may not pass through each other - main pipeline, unchanged
Every clip records source "hfad" and the CC BY 4.0 licence.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import hfad_config as H

PIPELINE = "hfad-v1 (clean_hfad + retarget_v2 + contact_v3)"


def clip_path(word_id):
    return H.CLIPS_DIR / H.CLIP_SUBDIR / f"{word_id}.json"


def build_one(npz_path, meta):
    import clean_hfad
    import contact_v3
    import retarget_v2
    quiet = lambda *a, **k: None  # noqa: E731
    t0 = time.time()
    raw = dict(np.load(npz_path))
    c = clean_hfad.clean(raw, log=quiet)
    clip = retarget_v2.build_clip(c, meta, occlusion_hold=True)
    clip, rep = contact_v3.resolve(clip)
    clip["pipeline"] = PIPELINE
    clip["repetitions_s"] = c["rep_ranges_s"]
    clip["flags"] = c["flags"]
    out = clip_path(meta["id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(clip, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")
    tmp.replace(out)
    note = f"  [{'; '.join(c['flags'])}]" if c["flags"] else ""
    return (f"{meta['id']}: {clip['frames'] / clip['fps']:.1f}s clip from {c['source_range_s']}, hand coverage "
            f"{c['hand_coverage']:.0%}, hand overlap {rep['max_overlap_cm']['before']}->{rep['max_overlap_cm']['after']}"
            f" cm, {time.time() - t0:.1f}s{note}")


def rebuild_index():
    index, review = {}, []
    for f in sorted((H.CLIPS_DIR / H.CLIP_SUBDIR).glob("*.json")):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if c.get("format") != "psl-avatar-clip":
            continue
        rel = f.relative_to(H.CLIPS_DIR).as_posix()
        index.setdefault(c.get("gloss") or f.stem, []).append({
            "file": rel, "english": c.get("english"), "urdu": c.get("urdu"), "category": c.get("category"),
            "variant": c.get("variant"), "frames": c["frames"], "quality": c.get("quality"), "source": H.SOURCE,
        })
        if c.get("flags"):
            review.append({"file": rel, "english": c.get("english"), "used_s": c.get("source_range_s"),
                           "flags": c["flags"]})
    H.CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    (H.CLIPS_DIR / "clips_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (H.CLIPS_DIR / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"index: {len(index)} signs -> {H.CLIPS_DIR / 'clips_index.json'}")
    print(f"review.json: {len(review)} clips worth a look")


def main():
    from prepare_hfad import load_manifest
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--words", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()
    if args.index_only:
        rebuild_index()
        return

    recs = {r["id"]: r for r in load_manifest()}
    ids = [i for i in recs if (H.LANDMARKS_DIR / f"{i}.npz").exists()]
    if args.words:
        ids = [i for i in ids if i in set(args.words)]
    todo = [i for i in ids if args.force or not clip_path(i).exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(ids)} landmark files, {len(todo)} to build with {PIPELINE} -> {H.CLIPS_DIR}")
    jobs = []
    for i in todo:
        r = recs[i]
        meta = {"id": i, "gloss": r["gloss"], "english": r["english"], "urdu": r["urdu"], "roman_urdu": None,
                "category": r["category"], "variant": 1, "handshape": None,
                "source": H.SOURCE, "source_video": r["label"] + ".mp4", "license": H.LICENSE}
        jobs.append((str(H.LANDMARKS_DIR / f"{i}.npz"), meta))

    failed, done, t_start = [], 0, time.time()
    if jobs:
        pool = ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs))))
        try:
            futs = {pool.submit(build_one, p, m): m["id"] for p, m in jobs}
            for fut in as_completed(futs):
                done += 1
                try:
                    print(f"[{done}/{len(jobs)}] {fut.result()}", flush=True)
                except Exception as e:
                    failed.append(futs[fut])
                    print(f"[{done}/{len(jobs)}] FAIL {futs[fut]}: {type(e).__name__}: {e}", flush=True)
            pool.shutdown()
        except KeyboardInterrupt:
            print("\nStopped (Ctrl+C). Finished clips are saved; run again to continue.")
            pool.shutdown(wait=False, cancel_futures=True)
            rebuild_index()
            raise
        el = time.time() - t_start
        print(f"built {done - len(failed)} clips in {el / 60:.1f} min" + (f", {len(failed)} failed: {', '.join(failed)}" if failed else ""))
    rebuild_index()


if __name__ == "__main__":
    main()
