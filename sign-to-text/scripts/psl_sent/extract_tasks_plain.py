r"""Common extractor (MediaPipe Tasks HolisticLandmarker, HFAD maintainer's settings) on a folder of videos
that have NO legacy twin (new downloads, team recordings).

It reuses `make_options` and `extract` of scripts/tasks_reextract.py unchanged, so the landmark model, its
options, the frame loop and the mapping into our layout are identical. The only difference from
tasks_reextract.py: there is no legacy file to copy the time base from, so `t_ms` is the time stamp given to
the model, round(frame_index * 1000 / fps).

    .venv-tasks\Scripts\python -I scripts\psl_sent\extract_tasks_plain.py --videos <dir> --out <dir> [--limit N]

Single process, one video at a time; resumable (valid outputs are skipped); atomic writes.
Report: <out>/_tasks_plain_report.csv, one row per video.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import tasks_reextract as tr  # noqa: E402
from rumooz_ml.landmarks import FACE, LHAND, POSE, RHAND  # noqa: E402
from rumooz_ml.landmarks_io import save_clip_v2, validate_clip  # noqa: E402

FIELDS = ["finished_at", "video", "out", "status", "error", "T", "fps", "width", "height", "pose_rate",
          "left_hand_rate", "right_hand_rate", "face_rate", "seconds", "ms_per_frame"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=str(tr.DEFAULT_MODEL))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--signer", default="", help="written to meta as signer_id when given")
    ap.add_argument("--shard", default="0/1", help="k/n: take every n-th video starting at k (parallel processes)")
    ap.add_argument("--deadline", type=float, default=0.0,
                    help="unix time; no new video is started after it (clean stop on a time-limited machine)")
    a = ap.parse_args()

    import cv2
    import mediapipe as mp

    vroot, oroot = Path(a.videos).resolve(), Path(a.out).resolve()
    videos = sorted(p for p in vroot.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi"})
    if a.limit:
        videos = videos[: a.limit]
    shard_k, shard_n = (int(x) for x in a.shard.split("/"))
    videos = videos[shard_k::shard_n]
    model = Path(a.model)
    sha = tr.sha256(model)
    options = tr.make_options(str(model))
    print(f"{len(videos)} videos; mediapipe {mp.__version__}, opencv {cv2.__version__}, model sha256 {sha}", flush=True)
    oroot.mkdir(parents=True, exist_ok=True)
    report = oroot / ("_tasks_plain_report.csv" if shard_n == 1 else f"_tasks_plain_report_{shard_k}of{shard_n}.csv")
    new = not report.exists() or report.stat().st_size == 0
    with open(report, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for k, v in enumerate(videos, 1):
            if a.deadline and time.time() > a.deadline:
                print(f"deadline reached before video {k} of {len(videos)}: stopping cleanly", flush=True)
                break
            out = oroot / v.relative_to(vroot).with_suffix(".npz")
            row = {"video": str(v.relative_to(vroot)).replace("\\", "/"), "out": str(out.relative_to(oroot)).replace("\\", "/")}
            if out.exists() and validate_clip(out) is None:
                print(f"[{k}/{len(videos)}] skip (valid) {row['out']}", flush=True)
                continue
            try:
                r = tr.extract(v, options)
                lm, T = r["lm"], len(r["lm"])
                if T == 0:
                    raise ValueError("no frames decoded")
                if len(r["sizes"]) != 1:
                    raise ValueError(f"frame size changes inside the video: {r['sizes']}")
                width, height = r["sizes"][0]
                rates = {n: float((~np.isnan(lm[:, sl, 0]).all(axis=1)).mean()) for n, sl in
                         (("pose_rate", POSE), ("left_hand_rate", LHAND), ("right_hand_rate", RHAND), ("face_rate", FACE))}
                meta = {
                    "source_video": row["video"], "width": int(width), "height": int(height), "fps": r["fps"],
                    "n_frames": T, "mediapipe_version": mp.__version__, "opencv_version": cv2.__version__,
                    "landmark_model": f"MediaPipe Tasks HolisticLandmarker, {model.name} (sha256 {sha}), mediapipe "
                                      f"{mp.__version__}, settings of the HFAD maintainer's snippet; extracted by us",
                    "backend": "tasks_holistic_landmarker",
                    "layout": "pose33|lhand21|rhand21|face468 (first 468 of 478), NaN=missing",
                    "extras": ["vis", "t_ms", "luma"],
                    "vis_note": "pose visibility, 0 when no pose",
                    "t_ms_note": "timestamp passed to detect_for_video: round(i*1000/fps); no legacy twin",
                    **rates, "seconds": round(r["seconds"], 2),
                }
                if a.signer:
                    meta["signer_id"] = a.signer
                out.parent.mkdir(parents=True, exist_ok=True)
                save_clip_v2(out, lm, meta, vis=r["vis"], t_ms=r["t_ms"], luma=np.clip(np.rint(r["luma"]), 0, 255).astype(np.uint8))
                why = validate_clip(out)
                row.update({"status": "ok" if why is None else f"invalid: {why}", "T": T, "fps": r["fps"], "width": width,
                            "height": height, **{n: round(x, 4) for n, x in rates.items()},
                            "seconds": round(r["seconds"], 2), "ms_per_frame": round(1000 * r["seconds"] / T, 1)})
                print(f"[{k}/{len(videos)}] ok {row['out']} T={T} {width}x{height} pose {rates['pose_rate']:.2f} "
                      f"L {rates['left_hand_rate']:.2f} R {rates['right_hand_rate']:.2f} {r['seconds']:.1f}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                row.update({"status": "error", "error": repr(exc)})
                print(f"[{k}/{len(videos)}] ERROR {row['video']}: {exc!r}", flush=True)
            w.writerow({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row})
            f.flush()
            os.fsync(f.fileno())


if __name__ == "__main__":
    main()
