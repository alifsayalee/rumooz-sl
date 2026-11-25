"""
Runs the whole pipeline: videos -> landmarks -> clean -> retarget -> data/clips/*.json

    python backend/pipeline/build_clips.py --category english-alphabet
    python backend/pipeline/build_clips.py --category english-alphabet --force   # rebuild clips

Landmark extraction is skipped for videos that already have a .npz (slow step),
so after changing clean.py / retarget.py a rebuild only takes seconds.
Writes data/clips/clips_index.json (word -> clip files) for the frontend.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from clean import clean  # noqa: E402
from extract_landmarks import landmark_path, load_manifest  # noqa: E402
from retarget import build_clip  # noqa: E402


def clip_path(npz):
    return config.CLIPS_DIR / npz.parent.name / (npz.stem + ".json")


def rebuild_index():
    index = {}
    for f in sorted(config.CLIPS_DIR.glob("*/*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        key = c.get("gloss") or f.stem
        index.setdefault(key, []).append({
            "file": f.relative_to(config.CLIPS_DIR).as_posix(),
            "english": c.get("english"), "urdu": c.get("urdu"), "category": c.get("category"),
            "variant": c.get("variant"), "frames": c["frames"], "quality": c.get("quality"),
        })
    out = config.CLIPS_DIR / "clips_index.json"
    out.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"index: {len(index)} words -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", help="substring of the category folder, e.g. english-alphabet")
    ap.add_argument("--force", action="store_true", help="rebuild clips that already exist")
    ap.add_argument("--no-extract", action="store_true", help="only use existing landmark files")
    ap.add_argument("--workers", type=int, help="videos extracted at the same time (default: auto)")
    args = ap.parse_args()

    if not args.no_extract:
        cmd = [sys.executable, str(Path(__file__).parent / "extract_landmarks.py")]
        if args.category:
            cmd += ["--category", args.category]
        if args.workers:
            cmd += ["--workers", str(args.workers)]
        subprocess.run(cmd, check=False)

    meta_by_video = {Path(r["local_path"]).stem: r for r in load_manifest()}
    npzs = sorted(config.LANDMARKS_DIR.glob(f"*{args.category or ''}*/*.npz"))
    npzs = [p for p in npzs if not p.name.endswith(".tmp.npz")]
    print(f"{len(npzs)} landmark files")
    for p in npzs:
        out = clip_path(p)
        if out.exists() and not args.force:
            continue
        print(p.name)
        try:
            cleaned = clean(dict(np.load(p)), log=print)
            r = meta_by_video.get(p.stem, {})
            meta = {
                "id": p.stem,
                "gloss": r.get("gloss") or p.stem.split("-", 1)[-1].split("_v")[0],
                "english": r.get("english"), "urdu": r.get("urdu"), "roman_urdu": r.get("roman_urdu"),
                "category": r.get("category"), "variant": r.get("variant", 1),
                "handshape": r.get("handshape_dominant"), "source_video": r.get("video_url"),
            }
            clip = build_clip(cleaned, meta)
        except Exception as e:
            print(f"    FAIL: {e}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(clip, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"    -> {out.name}  {clip['frames']} frames, {len(clip['tracks'])} bones, "
              f"{out.stat().st_size / 1024:.0f} KB")
    rebuild_index()


if __name__ == "__main__":
    main()
