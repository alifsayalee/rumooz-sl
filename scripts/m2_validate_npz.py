r"""M2: validate every landmark npz against its source video (run in .venv; do it when extraction is finished).

Checks: loads, `lm` is float16 with shape (T, 543, 3), T matches the video's frame count (decoded count,
tolerance --tol frames), meta present. Lists problems; with --delete removes the broken npz (so that
`m2_extract_queue.py` re-extracts just those). Files younger than --min-age seconds are skipped (may still
be mid-write, writes are not atomic).

    .venv\Scripts\python scripts\m2_validate_npz.py [--delete] [--decode]
--decode counts frames by decoding (slow, exact); default uses the header frame count recorded in meta
(`n_frames_header`) and cv2's CAP_PROP_FRAME_COUNT.
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def video_frames(path: Path, decode: bool) -> int:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not decode:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return n
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--tol", type=int, default=3)
    ap.add_argument("--min-age", type=float, default=120)
    ap.add_argument("--roots", nargs="*", default=["data/landmarks/hfad", "data/landmarks/psl_dictionary"])
    a = ap.parse_args()
    bad, ok, skipped = [], 0, 0
    for r in a.roots:
        for p in sorted((ROOT / r).rglob("*.npz")):
            if time.time() - p.stat().st_mtime < a.min_age:
                skipped += 1
                continue
            why = None
            try:
                z = np.load(p, allow_pickle=False)
                lm = z["lm"]
                meta = json.loads(str(z["meta"]))
                if lm.dtype != np.float16:
                    why = f"dtype {lm.dtype}"
                elif lm.ndim != 3 or lm.shape[1:] != (543, 3):
                    why = f"shape {lm.shape}"
                else:
                    vid = meta.get("source_video", "")
                    vp = Path(vid) if Path(vid).is_absolute() else ROOT / vid
                    if not vp.exists():
                        why = f"source video missing {vid}"
                    else:
                        nv = video_frames(vp, a.decode)
                        if abs(nv - lm.shape[0]) > a.tol:
                            why = f"T={lm.shape[0]} vs video {nv} frames"
                        elif meta.get("n_frames") != lm.shape[0]:
                            why = f"meta n_frames {meta.get('n_frames')} != T {lm.shape[0]}"
            except (zipfile.BadZipFile, EOFError, OSError, ValueError, KeyError) as e:
                why = f"unreadable: {e!r}"
            if why:
                bad.append((p, why))
            else:
                ok += 1
    print(f"ok {ok}, problems {len(bad)}, skipped (too new) {skipped}")
    for p, why in bad:
        print("BAD", p.relative_to(ROOT).as_posix(), why)
        if a.delete:
            p.unlink()
            print("  deleted; re-run scripts/m2_extract_queue.py to redo it")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
