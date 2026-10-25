r"""Extract MediaPipe Holistic landmarks from videos into our (T, 543, 3) layout (v2: robust runner).

Run in .venv-extract (Python 3.11, mediapipe 0.10.21):

    .venv-extract\Scripts\python scripts\extract_landmarks_v2.py ^
        --videos data\raw\psl_dictionary --out data\landmarks\psl_dictionary --workers 2

Same landmarks as scripts/extract_landmarks.py (legacy Holistic, model_complexity=2, every
frame at native fps; `--backend tasks` for the Tasks API). What v2 changes:
- atomic writes: each .npz goes to `<name>.npz.tmp` first, then `os.replace` (a crash or a
  kill never leaves a truncated file under the final name);
- resume validates existing files with np.load (lm float16 (T, 543, 3), meta JSON, n_frames,
  optional arrays) instead of only checking that they exist; broken files are redone;
- the report is a CSV (`_extraction_report_v2.csv` in --out), appended and flushed one row
  per video as soon as it finishes, so a crash loses nothing already done;
- the process pool uses submit / as_completed; if a worker dies (BrokenProcessPool, e.g. a
  native crash or out-of-memory) the pool is restarted and the in-flight videos are retried
  (each at most --max-attempts times);
- extra OPTIONAL arrays in every file (old keys and format unchanged, so old readers work):
    vis   float16 (T, 33)  pose landmark visibility, NaN when no pose
    t_ms  float64 (T,)     frame timestamp from OpenCV CAP_PROP_POS_MSEC
    luma  uint8   (T,)     mean grey level of the frame (fade / dark-frame detection)
  meta gains "format_version": 2. Loaders must treat the extras as optional
  (rumooz_ml.landmarks_io.load_extras); see docs/ml/specs/data_format.md.

`--workers 0` runs in this process (no pool; easier to debug).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rumooz_ml.landmarks import FACE, LHAND, N_FACE, POSE, RHAND, empty_clip  # noqa: E402
from rumooz_ml.landmarks_io import save_clip_v2, validate_clip  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
REPORT_NAME = "_extraction_report_v2.csv"
REPORT_FIELDS = ["finished_at", "video", "out", "status", "attempts", "error", "fps", "n_frames",
                 "n_frames_header", "pose_rate", "left_hand_rate", "right_hand_rate", "face_rate",
                 "pose_visibility_mean", "lhand_wrist_match", "rhand_wrist_match", "t_ms_monotonic",
                 "mediapipe_version", "backend", "seconds"]


def _fill(dst: np.ndarray, lms, limit: int | None = None) -> None:
    """lms: list of landmarks (tasks API) or a NormalizedLandmarkList (legacy API)."""
    if lms is None:
        return  # stays NaN = not detected
    pts = getattr(lms, "landmark", lms)
    if not len(pts):
        return
    pts = pts[:limit] if limit else pts
    dst[: len(pts)] = [(p.x, p.y, p.z) for p in pts]


def frame_arrays(res) -> tuple[np.ndarray, np.ndarray]:
    """One Holistic result -> ((543, 3) landmarks, (33,) pose visibility); NaN = missing."""
    fr = empty_clip(1)[0]
    _fill(fr[POSE], res.pose_landmarks)
    _fill(fr[LHAND], res.left_hand_landmarks)
    _fill(fr[RHAND], res.right_hand_landmarks)
    _fill(fr[FACE], res.face_landmarks, limit=N_FACE)
    vis = np.full(33, np.nan, dtype=np.float32)
    pl = res.pose_landmarks
    pts = getattr(pl, "landmark", pl) if pl is not None else None
    if pts:
        vis[: len(pts)] = [getattr(p, "visibility", np.nan) for p in pts][:33]
    return fr, vis


def _frames(video_path: str):
    """fps, header frame count, (w, h), generator of (rgb, t_ms, luma)."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def gen():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                luma = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t_ms, luma
        finally:
            cap.release()

    return fps, n_est, (w, h), gen()


def extract_video(video_path: str, backend: str = "legacy", model_path: str | None = None,
                  model_complexity: int = 2) -> tuple[np.ndarray, dict, dict]:
    """Returns (lm (T, 543, 3), meta, extras {vis, t_ms, luma})."""
    import mediapipe as mp

    fps, n_est, (w, h), frames = _frames(video_path)
    rows, vis_rows, t_ms, luma = [], [], [], []
    t0 = time.time()

    if backend == "legacy":
        holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=model_complexity)
        model_name = f"mp.solutions.holistic model_complexity={model_complexity} (mediapipe {mp.__version__})"
        process = holistic.process
    elif backend == "tasks":
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions, RunningMode

        if not model_path:
            raise ValueError("--model is required for the tasks backend")
        opts = HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path),
                                         running_mode=RunningMode.VIDEO)
        holistic = HolisticLandmarker.create_from_options(opts)
        model_name = Path(model_path).name
        counter = {"i": 0}

        def process(rgb):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = holistic.detect_for_video(image, int(round(counter["i"] * 1000.0 / fps)))
            counter["i"] += 1
            return res
    else:
        raise ValueError(backend)

    try:
        for rgb, ts, lu in frames:
            fr, vis = frame_arrays(process(rgb))
            rows.append(fr)
            vis_rows.append(vis)
            t_ms.append(ts)
            luma.append(lu)
    finally:
        holistic.close()

    lm = np.stack(rows) if rows else empty_clip(0)
    T = len(lm)
    pv = np.asarray(vis_rows, dtype=np.float32).reshape(T, 33)
    t_arr = np.asarray(t_ms, dtype=np.float64)

    def rate(sl):
        return float((~np.isnan(lm[:, sl, 0]).all(axis=1)).mean()) if T else 0.0

    # sanity: MediaPipe's left hand should sit on pose landmark 15 (left wrist), right on 16
    def wrist_match(hand_sl, pose_idx):
        hw, pw = lm[:, hand_sl.start, :2], lm[:, pose_idx, :2]
        ok = ~np.isnan(hw).any(1) & ~np.isnan(pw).any(1)
        if not ok.any():
            return None
        d_same = np.linalg.norm(hw[ok] - pw[ok], axis=1)
        other = 16 if pose_idx == 15 else 15
        d_other = np.linalg.norm(hw[ok] - lm[ok, other, :2], axis=1)
        return float((d_same < d_other).mean())

    meta = {
        "source_video": str(video_path).replace("\\", "/"),
        "fps": float(fps),
        "n_frames": int(T),
        "n_frames_header": n_est,
        "width": w, "height": h,
        "mediapipe_version": mp.__version__,
        "landmark_model": model_name,
        "backend": backend,
        "layout": "pose33|lhand21|rhand21|face468, NaN=missing",
        "format_version": 2,
        "extras": ["vis", "t_ms", "luma"],
        "pose_rate": rate(POSE),
        "left_hand_rate": rate(LHAND),
        "right_hand_rate": rate(RHAND),
        "face_rate": rate(FACE),
        "pose_visibility_mean": float(np.nanmean(pv)) if np.isfinite(pv).any() else None,
        "lhand_wrist_match": wrist_match(LHAND, 15),
        "rhand_wrist_match": wrist_match(RHAND, 16),
        "t_ms_monotonic": bool(np.all(np.diff(t_arr) > 0)) if T > 1 else None,
        "seconds": round(time.time() - t0, 2),
    }
    return lm, meta, {"vis": pv, "t_ms": t_arr, "luma": np.asarray(luma, dtype=np.float32)}


def _job(args: tuple) -> dict:
    video, out, backend, model, complexity = args
    try:
        lm, meta, ex = extract_video(video, backend, model, complexity)
        save_clip_v2(out, lm, meta, **ex)
        return {"video": video, "out": out, "status": "ok", **meta}
    except Exception as exc:  # keep going; reported per video
        return {"video": video, "out": out, "status": "error", "error": repr(exc)}


class Report:
    """CSV report, one row appended and flushed per finished video."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        self._f = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=REPORT_FIELDS, extrasaction="ignore")
        if new:
            self._w.writeheader()
            self._f.flush()

    def write(self, row: dict) -> None:
        self._w.writerow({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row})
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run_jobs(jobs: list[tuple], workers: int, on_result: Callable[[dict], None],
             job_fn: Callable[[tuple], dict] = _job, max_attempts: int = 3,
             max_tasks_per_child: int | None = None, log=print) -> int:
    """Run `job_fn` over `jobs` (job[0] = video, job[1] = out), calling `on_result` per finished video.

    workers <= 0: in this process. Otherwise a process pool fed with submit(); at most
    `workers` jobs are in flight. If the pool breaks, it is replaced and every job that was
    in flight is retried (attempt counter + 1); after `max_attempts` it is reported as
    status "crashed". Returns the number of pool restarts.
    """
    if workers <= 0:
        for j in jobs:
            on_result({**job_fn(j), "attempts": 1})
        return 0

    pending = list(jobs)[::-1]  # pop() from the end = original order
    attempts: dict[str, int] = {}
    restarts = 0
    while pending:
        kw = {"max_tasks_per_child": max_tasks_per_child} if max_tasks_per_child else {}
        ex = ProcessPoolExecutor(workers, **kw)
        inflight: dict = {}
        broken = False
        try:
            while pending or inflight:
                while pending and len(inflight) < workers:
                    j = pending.pop()
                    attempts[j[0]] = attempts.get(j[0], 0) + 1
                    inflight[ex.submit(job_fn, j)] = j
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fut in done:
                    j = inflight.pop(fut)
                    try:
                        r = fut.result()
                    except BrokenProcessPool:
                        inflight[fut] = j  # handled below with the rest of the in-flight jobs
                        raise
                    except Exception as exc:  # noqa: BLE001  (job_fn should not raise, but be safe)
                        r = {"video": j[0], "out": j[1], "status": "error", "error": repr(exc)}
                    on_result({**r, "attempts": attempts[j[0]]})
        except BrokenProcessPool:
            broken = True
        finally:
            ex.shutdown(wait=not broken, cancel_futures=True)
        if broken:
            restarts += 1
            lost = []
            for fut, j in inflight.items():  # a job may have finished just before the break
                if fut.done() and not fut.cancelled() and fut.exception() is None:
                    on_result({**fut.result(), "attempts": attempts[j[0]]})
                else:
                    lost.append(j)
            log(f"process pool broke (restart {restarts}); retrying {len(lost)} in-flight video(s)")
            for j in lost:
                if attempts[j[0]] >= max_attempts:
                    on_result({"video": j[0], "out": j[1], "status": "crashed", "attempts": attempts[j[0]],
                               "error": "worker process died (BrokenProcessPool)"})
                else:
                    pending.append(j)
    return restarts


def plan_jobs(videos_root: Path, out_root: Path, backend: str, model: str | None, complexity: int,
              overwrite: bool = False, limit: int = 0, log=print) -> tuple[list[tuple], int, int]:
    """(jobs, n_valid_skipped, n_invalid_redone). Existing outputs are validated, not just stat'ed."""
    vids = sorted(p for p in Path(videos_root).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if limit:
        vids = vids[:limit]
    jobs, skipped, redo = [], 0, 0
    for v in vids:
        out = Path(out_root) / v.relative_to(videos_root).with_suffix(".npz")
        if out.exists() and not overwrite:
            why = validate_clip(out)
            if why is None:
                skipped += 1
                continue
            log(f"redo (existing file invalid: {why}): {out}")
            redo += 1
        jobs.append((str(v), str(out), backend, model, complexity))
    return jobs, skipped, redo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="folder of videos (searched recursively)")
    ap.add_argument("--out", required=True, help="output folder for .npz files (mirrors the video tree)")
    ap.add_argument("--backend", choices=["legacy", "tasks"], default="legacy")
    ap.add_argument("--model", default=None, help="holistic_landmarker.task (tasks backend only)")
    ap.add_argument("--model-complexity", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1, help="pool size; 0 = run in this process")
    ap.add_argument("--max-attempts", type=int, default=3, help="per video, counting pool crashes")
    ap.add_argument("--max-tasks-per-child", type=int, default=0,
                    help="recycle each worker after N videos (0 = never; caps memory growth)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (pilot runs)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    jobs, skipped, redo = plan_jobs(Path(a.videos), Path(a.out), a.backend, a.model, a.model_complexity,
                                    a.overwrite, a.limit)
    print(f"{len(jobs)} videos to process ({skipped} already done and valid, {redo} invalid -> redo)", flush=True)

    counts = {"ok": 0, "error": 0, "crashed": 0}
    with Report(Path(a.out) / REPORT_NAME) as rep:
        def on_result(r: dict) -> None:
            rep.write(r)
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            if r["status"] == "ok":
                print(f"ok   {Path(r['video']).name:50s} T={r['n_frames']:5d} pose {r['pose_rate']:.2f} "
                      f"L {r['left_hand_rate']:.2f} R {r['right_hand_rate']:.2f} {r['seconds']:6.1f}s", flush=True)
            else:
                print(f"{r['status'].upper():5s}{r['video']}  {r.get('error', '')}", flush=True)

        restarts = run_jobs(jobs, a.workers, on_result, max_attempts=a.max_attempts,
                            max_tasks_per_child=a.max_tasks_per_child or None)
    print(f"done: {counts['ok']} ok, {counts['error']} failed, {counts['crashed']} crashed, "
          f"{restarts} pool restart(s); report -> {Path(a.out) / REPORT_NAME}")


if __name__ == "__main__":
    main()
