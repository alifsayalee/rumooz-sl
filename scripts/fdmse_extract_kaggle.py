r"""FDMSE-ISL (RKMVERI), one camera view -> our (T, 543, 3) landmark npz, on a private Kaggle CPU kernel.

The videos are never stored: each clip is range-read from the zip on the FDMSE server, turned
into landmarks and deleted. Only landmark files leave the kernel (private output). FDMSE
agreement: academic, non-commercial, no redistribution; the access key is never printed, logged
or committed (log() masks it; this template holds only a placeholder).

Landmarks match scripts/extract_landmarks_v2.py: legacy Holistic, model_complexity=2,
mediapipe 0.10.21 on Python 3.11 (same as .venv-extract), npz format v2 (lm, meta, vis, t_ms,
luma). One deviation: FDMSE is 60 fps, so only every FRAME_STEP-th frame is processed
(60 -> 30 fps, like a phone camera). meta["fps"] is the processed rate and t_ms is kept, so
dataset.prepare_clip resamples to 25 fps exactly as for every other source.

This file is a template. D:\tools\kaggle_fdmse_extract\make_kernels.py (outside the repo) fills
KEY / SIGNERS / LIMIT / KEEP_SAMPLE into a private kernel copy. The kernel first builds a
Python 3.11 venv with uv, then re-runs this file inside it (FDMSE_STAGE=run).

Outputs in /kaggle/working:
  fdmse_<view>_<signer>.tar   one npz per clip (s0001_f_w000001.npz ...)
  report.csv                  one row per clip (status, rates, seconds)
  qc/*.jpg                    a few frames with the landmarks drawn, for eyeball QC
  summary.json                counts, speed, versions
"""
import csv
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

KEY = "__FDMSE_KEY__"
SIGNERS = __SIGNERS__
LIMIT = __LIMIT__  # 0 = every clip; N > 0 = first N clips per signer (speed test)
KEEP_SAMPLE = __KEEP_SAMPLE__  # speed test only: keep one source clip for a local same-pipeline check
VIEW = "front"
FRAME_STEP = 2
MAX_HOURS = 11.0
QC_EVERY = 400  # one overlay picture every N clips per signer
URL = "https://cs.rkmvu.ac.in:5050/isl-dataset/file?key=" + KEY
WORK = Path("/kaggle/working")
TMP = Path("/tmp/fdmse_clips")
VENV = Path("/tmp/mpenv")
T_START = time.time()
N_LANDMARKS, N_FACE = 543, 468
POSE, LHAND, RHAND, FACE = slice(0, 33), slice(33, 54), slice(54, 75), slice(75, 543)


def log(*a):
    print(time.strftime("%H:%M:%S"), " ".join(str(x) for x in a).replace(KEY, "<KEY>"), flush=True)


# ---------------------------------------------------------------- stage 1: environment
def bootstrap():
    py = VENV / "bin" / "python"
    log("system python", sys.version.split()[0], "cpus", os.cpu_count())
    if not py.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run([sys.executable, "-m", "uv", "venv", "-q", str(VENV), "--python", "3.11"], check=True)
        subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", str(py),
                        "mediapipe==0.10.21", "numpy==1.26.4", "opencv-contrib-python==4.11.0.86",
                        "requests"], check=True)
    me = Path(globals().get("__file__") or sys.argv[0]).resolve()
    log("re-running", me.name, "in the 3.11 venv")
    rc = subprocess.run([str(py), str(me)], env={**os.environ, "FDMSE_STAGE": "run"}).returncode
    if rc:
        raise SystemExit(rc)


# ---------------------------------------------------------------- stage 2: landmarks (worker processes)
def _fill(dst, lms, limit=None):
    if lms is None:
        return  # stays NaN = not detected
    pts = getattr(lms, "landmark", lms)
    if not len(pts):
        return
    pts = pts[:limit] if limit else pts
    dst[: len(pts)] = [(p.x, p.y, p.z) for p in pts]


def _draw_qc(frame, fr, path, title):
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    img = frame.copy()
    for sl, color in ((POSE, (0, 255, 0)), (LHAND, (0, 0, 255)), (RHAND, (255, 0, 0))):
        for x, y, _ in fr[sl]:
            if np.isfinite(x):
                cv2.circle(img, (int(x * w), int(y * h)), 4, color, -1)
    img = cv2.resize(img, (w * 480 // h, 480))
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "pose green | LEFT hand red | RIGHT hand blue", (8, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def extract_clip(src, out, qc_path):
    """One clip -> npz v2 at `out`; deletes `src`. Returns a report row."""
    import cv2
    import mediapipe as mp
    import numpy as np

    t0 = time.time()
    row = {"clip": Path(src).stem, "status": "error"}
    try:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise IOError("cannot open")
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = FRAME_STEP if fps >= 50 else 1  # only thin 60 fps clips
        qc_at = max(n_est // step // 2, 0)
        holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=2)
        rows, vis_rows, t_ms, luma = [], [], [], []
        i = 0
        try:
            while cap.grab():
                keep = i % step == 0
                i += 1
                if not keep:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                luma.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()))
                res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                fr = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
                _fill(fr[POSE], res.pose_landmarks)
                _fill(fr[LHAND], res.left_hand_landmarks)
                _fill(fr[RHAND], res.right_hand_landmarks)
                _fill(fr[FACE], res.face_landmarks, limit=N_FACE)
                vis = np.full(33, np.nan, dtype=np.float32)
                pl = res.pose_landmarks
                pts = getattr(pl, "landmark", pl) if pl is not None else None
                if pts:
                    vis[: len(pts)] = [getattr(p, "visibility", np.nan) for p in pts][:33]
                if qc_path and len(rows) == qc_at:
                    _draw_qc(frame, fr, qc_path, Path(src).stem)
                rows.append(fr)
                vis_rows.append(vis)
        finally:
            holistic.close()
            cap.release()

        lm = np.stack(rows) if rows else np.full((0, N_LANDMARKS, 3), np.nan, dtype=np.float32)
        T = len(lm)
        t_arr = np.asarray(t_ms, dtype=np.float64)
        pv = np.asarray(vis_rows, dtype=np.float32).reshape(T, 33)

        def rate(sl):
            return float((~np.isnan(lm[:, sl, 0]).all(axis=1)).mean()) if T else 0.0

        def wrist_match(hand_sl, pose_idx):  # MediaPipe's left hand should sit on pose 15, right on 16
            hw, pw = lm[:, hand_sl.start, :2], lm[:, pose_idx, :2]
            ok = ~np.isnan(hw).any(1) & ~np.isnan(pw).any(1)
            if not ok.any():
                return None
            other = 16 if pose_idx == 15 else 15
            d_same = np.linalg.norm(hw[ok] - pw[ok], axis=1)
            d_other = np.linalg.norm(hw[ok] - lm[ok, other, :2], axis=1)
            return float((d_same < d_other).mean())

        meta = {
            "source_video": "FDMSE-ISL/" + Path(src).name,
            "fps": float(fps) / step,
            "native_fps": float(fps),
            "frame_step": step,
            "n_frames": int(T),
            "n_frames_header": n_est,
            "width": w, "height": h,
            "mediapipe_version": mp.__version__,
            "landmark_model": f"mp.solutions.holistic model_complexity=2 (mediapipe {mp.__version__})",
            "backend": "legacy",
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
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as f:  # file object: numpy does not append ".npz"
            np.savez_compressed(f, lm=lm.astype(np.float16), meta=json.dumps(meta),
                                vis=pv.astype(np.float16), t_ms=t_arr,
                                luma=np.clip(np.round(np.asarray(luma)), 0, 255).astype(np.uint8))
        os.replace(tmp, out)
        row.update(status="ok", **{k: meta[k] for k in (
            "n_frames", "n_frames_header", "pose_rate", "left_hand_rate", "right_hand_rate", "face_rate",
            "lhand_wrist_match", "rhand_wrist_match", "t_ms_monotonic", "seconds")})
    except Exception as exc:  # keep going; reported per clip
        row["error"] = repr(exc)[:300]
    finally:
        if not (KEEP_SAMPLE and row["clip"].endswith("w000001")):
            Path(src).unlink(missing_ok=True)
    return row


# ---------------------------------------------------------------- stage 2: download + orchestration
def run():
    import requests
    import urllib3

    urllib3.disable_warnings()
    S = requests.Session()
    S.verify = False  # self-signed certificate; FDMSE's own instructions use --no-check-certificate

    class HTTPFile(io.RawIOBase):
        def __init__(self, size):
            self.size, self.pos = size, 0

        def seekable(self):
            return True

        def readable(self):
            return True

        def tell(self):
            return self.pos

        def seek(self, off, whence=0):
            self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
            return self.pos

        def readinto(self, b):
            n = len(b)
            if n == 0 or self.pos >= self.size:
                return 0
            end = min(self.pos + n, self.size) - 1
            last = None
            for attempt in range(8):
                try:
                    r = S.get(URL, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=180)
                    if r.status_code != 206:
                        raise IOError(f"HTTP {r.status_code}")
                    data = r.content
                    break
                except Exception as e:
                    last = e
                    log("range retry", attempt, type(e).__name__, str(e)[:80])
                    time.sleep(min(10 * (attempt + 1), 60))
            else:
                raise IOError(f"range read failed: {last!r}")
            b[: len(data)] = data
            self.pos += len(data)
            return len(data)

    import multiprocessing

    import mediapipe as mp

    log("run stage python", sys.version.split()[0], "mediapipe", mp.__version__, "cpus", os.cpu_count())
    # model_complexity=2 downloads the heavy pose model on first use: do it once here, not in 4 workers at once
    mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=2).close()
    head = S.head(URL, timeout=90)
    if head.status_code != 200:
        raise SystemExit(f"FDMSE server answered HTTP {head.status_code} (key expired?)")
    size = int(head.headers["Content-Length"])
    z = zipfile.ZipFile(io.BufferedReader(HTTPFile(size), buffer_size=1 << 20))
    by_signer = {s: [] for s in SIGNERS}
    for i in z.infolist():
        p = i.filename.split("/")
        if len(p) == 5 and p[1] == "data" and p[2] in by_signer and p[3] == VIEW and p[4].endswith(".mp4"):
            by_signer[p[2]].append(i)
    todo = []
    for s in SIGNERS:
        items = sorted(by_signer[s], key=lambda i: i.filename)
        todo += items[:LIMIT] if LIMIT else items
    todo.sort(key=lambda i: i.header_offset)
    log("clips to do", len(todo), {s: len(v) for s, v in by_signer.items()})

    TMP.mkdir(parents=True, exist_ok=True)
    (WORK / "qc").mkdir(parents=True, exist_ok=True)
    workers = os.cpu_count() or 4
    q = queue.Queue(maxsize=3 * workers)
    stop = threading.Event()
    dl = {"bytes": 0, "fail": 0}

    def downloader():
        consecutive = 0
        for info in todo:
            if stop.is_set():
                break
            dst = TMP / Path(info.filename).name
            try:
                dst.write_bytes(z.read(info))  # zipfile checks the CRC
                dl["bytes"] += info.file_size
                consecutive = 0
                q.put(("ok", info.filename, str(dst)))
            except Exception as e:
                consecutive += 1
                dl["fail"] += 1
                q.put(("fail", info.filename, repr(e)[:200].replace(KEY, "<KEY>")))
                if consecutive >= 20:
                    log("20 downloads failed in a row: stopping (server down or key expired?)")
                    break
        q.put(None)

    threading.Thread(target=downloader, daemon=True).start()
    report = open(WORK / "report.csv", "w", newline="")
    fields = ["clip", "status", "error", "n_frames", "n_frames_header", "pose_rate", "left_hand_rate",
              "right_hand_rate", "face_rate", "lhand_wrist_match", "rhand_wrist_match", "t_ms_monotonic", "seconds"]
    wr = csv.DictWriter(report, fieldnames=fields, extrasaction="ignore")
    wr.writeheader()
    counts = {"ok": 0, "error": 0, "download_fail": 0}
    per_signer_n = {s: 0 for s in SIGNERS}
    t_run = time.time()
    ctx = multiprocessing.get_context("spawn")  # the downloader thread is running: never fork
    pool = ProcessPoolExecutor(workers, mp_context=ctx)
    inflight = {}
    producer_done = False
    n_done = 0

    def submit(name, path):
        signer = name.split("/")[2]
        k = per_signer_n[signer]
        per_signer_n[signer] += 1
        stem = Path(name).stem
        qc = str(WORK / "qc" / f"{stem}.jpg") if k % QC_EVERY == 0 else None
        out = str(WORK / "npz" / signer / f"{stem}.npz")
        inflight[pool.submit(extract_clip, path, out, qc)] = (name, path, out, qc)

    while True:
        while len(inflight) < 2 * workers and not producer_done:
            item = q.get()
            if item is None:
                producer_done = True
                break
            if item[0] == "fail":
                counts["download_fail"] += 1
                wr.writerow({"clip": Path(item[1]).stem, "status": "download_fail", "error": item[2]})
                continue
            submit(item[1], item[2])
        if not inflight:
            break
        done, _ = wait(inflight, return_when=FIRST_COMPLETED)
        for f in done:
            name, path, out, qc = inflight.pop(f)
            try:
                row = f.result()
            except BrokenProcessPool:  # a worker died natively: restart the pool, retry what was in flight
                log("worker pool broke; restarting")
                pending = [inflight.pop(g) for g in list(inflight)] + [(name, path, out, qc)]
                pool = ProcessPoolExecutor(workers, mp_context=ctx)
                for n_, p_, o_, q_ in pending:
                    if Path(p_).exists():
                        inflight[pool.submit(extract_clip, p_, o_, q_)] = (n_, p_, o_, q_)
                break
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            wr.writerow(row)
            n_done += 1
            if n_done % 100 == 0 or n_done in (10, 30):
                report.flush()
                el = time.time() - t_run
                rate = n_done / el * 3600
                left = len(todo) - n_done
                log(f"progress {n_done}/{len(todo)} | {rate:.0f} clips/h | ETA {left / max(rate, 1e-9):.1f} h"
                    f" | downloaded {dl['bytes'] / 1e9:.2f} GB | {counts}")
        if time.time() - T_START > MAX_HOURS * 3600 and not stop.is_set():
            log("time limit reached: finishing the clips in flight, then packing")
            stop.set()
            while not producer_done:  # drain and delete queued clips
                item = q.get()
                if item is None:
                    producer_done = True
                elif item[0] == "ok":
                    Path(item[2]).unlink(missing_ok=True)
    pool.shutdown()
    report.close()

    for s in SIGNERS:  # one tar per signer; npz are already compressed
        d = WORK / "npz" / s
        if d.exists():
            with tarfile.open(WORK / f"fdmse_{VIEW}_{s}.tar", "w") as tf:
                for p in sorted(d.glob("*.npz")):
                    tf.add(p, arcname=f"{s}/{p.name}")
            for p in d.glob("*"):
                p.unlink()
            d.rmdir()
    if KEEP_SAMPLE:
        (WORK / "sample").mkdir(exist_ok=True)
        for p in TMP.glob("*w000001.mp4"):
            shutil.move(str(p), WORK / "sample" / p.name)  # /tmp and /kaggle/working are different disks
    el = time.time() - t_run
    summary = {"signers": SIGNERS, "view": VIEW, "limit": LIMIT, "frame_step": FRAME_STEP, "workers": workers,
               "clips_planned": len(todo), "counts": counts, "hours": round(el / 3600, 3),
               "clips_per_hour": round(n_done / el * 3600, 1) if el else None,
               "downloaded_GB": round(dl["bytes"] / 1e9, 3), "stopped_early": stop.is_set(),
               "python": sys.version.split()[0], "mediapipe": mp.__version__}
    (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
    log("DONE", json.dumps(summary))


if __name__ == "__main__":
    if os.environ.get("FDMSE_STAGE") == "run":
        run()
    else:
        bootstrap()
