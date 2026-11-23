r"""Re-extract our own videos with the MediaPipe Tasks HolisticLandmarker, using the HFAD dataset
maintainer's settings, into data/landmarks/tasks/<set>/... (mirrors the legacy tree).

Purpose: measure what the extractor alone changes. The maintainer's person205 landmarks were made with
the Tasks HolisticLandmarker (his metadata: "MediapipeHolisticLandmarker:1.2.3"); ours with the legacy
mp.solutions.holistic (model_complexity=2, mediapipe 0.10.21). Running his extractor on OUR videos gives
the same video in both versions.

Run in .venv-tasks (Python 3.12, mediapipe 1.2.3, opencv-contrib-python 4.11.0.86 = the OpenCV of
.venv-extract, so frame decoding matches the legacy files):

    .venv-tasks\Scripts\python -I scripts\tasks_reextract.py --sets hfad psl_dictionary hassan

His settings, reproduced as written in his snippet (scripts/extract_landmarks_v2.py --backend tasks does
NOT set them all, so this is a separate script):
  HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=<holistic_landmarker.task>),
      running_mode=VIDEO, min_face_detection_confidence=0.5, min_pose_detection_confidence=0.5,
      output_face_blendshapes=True, output_pose_segmentation_masks=True)
  one landmarker per video (context manager), cv2.VideoCapture, BGR->RGB, mp.Image(SRGB),
  timestamp_ms = round(frame_index * 1000 / fps), fps = CAP_PROP_FPS or 30.0, every frame.
Blendshapes and masks are computed (to keep the graph identical) but not stored.

Mapping into our layout = scripts/hfad_rep_to_npz.py (how his JSON was converted): pose 33 | left hand 21 |
right hand 21 | first 468 of the 478 face points, NaN for a missing part, pose visibility in `vis` (0 when
no pose, as in hfad_rep_to_npz). Time base = the legacy twin's (apply_time_base): `t_ms` copied exactly
from the legacy npz when it has one, otherwise no `t_ms` (the loader then uses frame index / fps, as for the
legacy file), so legacy and Tasks files of a clip differ only in the landmarks. The timestamps passed to
detect_for_video are still his round(frame_index*1000/fps). `--retime` rewrites existing outputs this way
without re-extracting (lm, vis, luma byte-identical):
    .venv-tasks\Scripts\python -I scripts\tasks_reextract.py --retime
Meta fields that are not about the landmark model (width, height, fps, n_frames, source_video, signer
fields ...) are copied from the legacy npz; `luma` is copied when the legacy file has it.

Frame identity with the legacy file is checked per video: decoded frame count T must equal the legacy T,
the decoded frame size must equal the legacy width x height, and when the legacy file has `luma`, the
mean grey level of every decoded frame is compared with it (report column luma_max_abs_diff).

Single process, one video at a time (low RAM). Resumable: valid existing outputs are skipped.
Report: data/landmarks/tasks/_tasks_reextract_report.csv (one row per video, appended and flushed).
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import FACE, LHAND, POSE, RHAND, empty_clip  # noqa: E402
from rumooz_ml.landmarks_io import save_clip_v2, validate_clip  # noqa: E402

OUT_ROOT = ROOT / "data" / "landmarks" / "tasks"
LEGACY_ROOT = ROOT / "data" / "landmarks"
DEFAULT_MODEL = ROOT / "models" / "mediapipe" / "holistic_landmarker.task"
REPORT = OUT_ROOT / "_tasks_reextract_report.csv"
FIELDS = ["finished_at", "set", "video", "legacy_npz", "out", "status", "error", "T", "T_legacy", "T_match",
          "size_match", "luma_max_abs_diff", "fps", "pose_rate", "left_hand_rate", "right_hand_rate", "face_rate",
          "lhand_wrist_match", "rhand_wrist_match", "seconds", "ms_per_frame", "peak_working_set_mb", "validate"]

# meta keys that describe the legacy extraction; everything else is copied from the legacy npz
LEGACY_EXTRACTOR_KEYS = {"mediapipe_version", "landmark_model", "backend", "layout", "format_version", "extras",
                         "pose_rate", "left_hand_rate", "right_hand_rate", "face_rate", "pose_visibility_mean",
                         "lhand_wrist_match", "rhand_wrist_match", "t_ms_monotonic", "seconds"}


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plan(sets: list[str], out_root: Path = OUT_ROOT) -> list[dict]:
    """(set, video, legacy npz, out npz) for every video of the requested sets, de-duplicated, CSV order."""
    jobs, seen = [], set()
    pairs = read_csv(ROOT / "configs" / "test_pairs_100.csv")
    for s in sets:
        if s == "hfad":
            rows = [(r["hfad_path"], LEGACY_ROOT / "hfad" / (Path(r["hfad_path"]).stem + ".npz")) for r in pairs]
        elif s == "psl_dictionary":
            rows = []
            for r in pairs:
                rel = Path(r["psl_path"]).relative_to("data/raw/psl_dictionary")
                rows.append((r["psl_path"], LEGACY_ROOT / "psl_dictionary" / rel.with_suffix(".npz")))
        elif s == "hassan":
            rows = [(r["clip_path"], ROOT / r["npz_path"]) for r in read_csv(ROOT / "configs" / "hassan_test_pairs.csv")]
        else:
            raise ValueError(s)
        for video, legacy in rows:
            if (s, video) in seen:
                continue
            seen.add((s, video))
            rel = legacy.relative_to(LEGACY_ROOT)  # e.g. hfad/x.npz, psl_dictionary/3-airport/x.npz
            jobs.append({"set": s, "video": ROOT / video, "legacy": legacy, "out": Path(out_root) / rel})
    return jobs


def xyz(points, n):
    """List of landmarks -> (n, 3) float32; None / empty -> NaN (same rule as hfad_rep_to_npz.xyz)."""
    if not points:
        return np.full((n, 3), np.nan, dtype=np.float32)
    if len(points) < n:
        raise ValueError(f"expected at least {n} points, got {len(points)}")
    return np.array([[p.x, p.y, p.z] for p in points[:n]], dtype=np.float32)


def wrist_match(lm, hand_sl, pose_idx):
    """Share of frames where this hand's wrist is nearer its own pose wrist than the other one."""
    hw, pw = lm[:, hand_sl.start, :2], lm[:, pose_idx, :2]
    ok = ~np.isnan(hw).any(1) & ~np.isnan(pw).any(1)
    if not ok.any():
        return None
    other = 16 if pose_idx == 15 else 15
    d_same = np.linalg.norm(hw[ok] - pw[ok], axis=1)
    d_other = np.linalg.norm(hw[ok] - lm[ok, other, :2], axis=1)
    return float((d_same < d_other).mean())


def peak_working_set_mb() -> float | None:
    """Peak working set of this process (Windows); None elsewhere."""
    if os.name != "nt":
        return None

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return round(c.PeakWorkingSetSize / 2**20, 1)


def make_options(model_path: str):
    """His HolisticLandmarkerOptions, verbatim except for the model path."""
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
    from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarkerOptions

    return HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionTaskRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_pose_detection_confidence=0.5,
        output_face_blendshapes=True,
        output_pose_segmentation_masks=True,
    )


def extract(video: Path, options) -> dict:
    """His parse_video_file + extract_mediapipe_results loop, mapped frame by frame into our layout."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python.vision.holistic_landmarker import HolisticLandmarker

    rows, vis_rows, ts_rows, luma_rows = [], [], [], []
    sizes = set()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t0 = time.time()
    try:
        with HolisticLandmarker.create_from_options(options) as landmarker:
            frame_index = 0
            while cap.isOpened():
                ok, bgr_frame = cap.read()
                if not ok:
                    break
                small = cv2.resize(bgr_frame, (160, 90), interpolation=cv2.INTER_AREA)  # same as the legacy luma
                luma_rows.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()))
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = round((frame_index * 1000.0) / fps)
                frame_index += 1
                res = landmarker.detect_for_video(mp_image, timestamp_ms)
                sizes.add((mp_image.width, mp_image.height))
                fr = empty_clip(1)[0]
                pose = res.pose_landmarks or []
                fr[POSE] = xyz(pose, 33)
                vis = np.zeros(33, dtype=np.float32)  # hfad_rep_to_npz: nan_to_num(vis, nan=0.0)
                if pose:
                    vis[:] = [p.visibility if p.visibility is not None else 0.0 for p in pose[:33]]
                fr[LHAND] = xyz(res.left_hand_landmarks, 21)
                fr[RHAND] = xyz(res.right_hand_landmarks, 21)
                fr[FACE] = xyz(res.face_landmarks, 468)
                rows.append(fr)
                vis_rows.append(vis)
                ts_rows.append(timestamp_ms)
                del res, mp_image
    finally:
        cap.release()
    T = len(rows)
    lm = np.stack(rows) if rows else empty_clip(0)
    return {"lm": lm, "vis": np.asarray(vis_rows, dtype=np.float32).reshape(T, 33),
            "t_ms": np.asarray(ts_rows, dtype=np.float64), "luma": np.asarray(luma_rows, dtype=np.float32),
            "fps": float(fps), "sizes": sorted(sizes), "seconds": time.time() - t0}


def legacy_info(path: Path) -> tuple[dict, int, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        T = int(z["lm"].shape[0])
        luma = z["luma"].copy() if "luma" in z.files else None
    return meta, T, luma


def apply_time_base(meta: dict, legacy_t_ms: np.ndarray | None, has_luma: bool) -> tuple[dict, np.ndarray | None]:
    """Time base = the legacy twin's, so legacy and Tasks files differ only in landmarks: the loader resamples by
    t_ms when present, else by frame index / fps. Legacy has t_ms -> copy it exactly; legacy has none -> store none.
    (The timestamps passed to detect_for_video are still round(i*1000/fps), see tasks_settings.)"""
    meta = dict(meta)
    meta.pop("t_ms_note", None)
    meta["extras"] = ["vis"] + (["t_ms"] if legacy_t_ms is not None else []) + (["luma"] if has_luma else [])
    meta["time_base"] = ("t_ms copied exactly from the legacy npz" if legacy_t_ms is not None else
                         "legacy npz has no t_ms, so none stored (loader uses frame index / fps, as for the legacy file)")
    return meta, (None if legacy_t_ms is None else np.asarray(legacy_t_ms, dtype=np.float64).copy())


def legacy_t_ms(path: Path) -> np.ndarray | None:
    with np.load(path, allow_pickle=False) as z:
        return z["t_ms"].copy() if "t_ms" in z.files else None


def retime(jobs: list[dict]) -> None:
    """Rewrite existing Tasks npz in place with the legacy time base (no re-extraction); lm, vis, luma unchanged."""
    n_ok = 0
    for j in jobs:
        with np.load(j["out"], allow_pickle=False) as z:
            d = {k: z[k].copy() for k in z.files}
        meta = json.loads(str(d["meta"]))
        meta, t_ms = apply_time_base(meta, legacy_t_ms(j["legacy"]), "luma" in d)
        lm = d["lm"]
        assert lm.dtype == np.float16
        save_clip_v2(j["out"], lm, meta, vis=d.get("vis"), t_ms=t_ms, luma=d.get("luma"))
        with np.load(j["out"], allow_pickle=False) as z:  # landmarks and extras must be byte-identical
            for k in ("lm", "vis", "luma"):
                if k in d:
                    assert z[k].dtype == d[k].dtype and z[k].tobytes() == d[k].tobytes(), (j["out"], k)
        why = validate_clip(j["out"])
        if why:
            print("INVALID", j["out"], why)
        else:
            n_ok += 1
    print(f"retimed {n_ok}/{len(jobs)} files")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["hfad", "psl_dictionary", "hassan"],
                    choices=["hfad", "psl_dictionary", "hassan"])
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out-root", default=str(OUT_ROOT), help="output root (default data/landmarks/tasks)")
    ap.add_argument("--retime", action="store_true",
                    help="no extraction: rewrite existing outputs with the legacy time base (see apply_time_base)")
    a = ap.parse_args()
    out_root = Path(a.out_root).resolve()
    report = out_root / REPORT.name
    if a.retime:
        jobs = plan(a.sets, out_root)
        retime(jobs[: a.limit] if a.limit else jobs)
        return

    import cv2
    import mediapipe as mp

    model = Path(a.model)
    model_sha = sha256(model)
    options = make_options(str(model))
    settings = {"running_mode": "VIDEO", "min_face_detection_confidence": 0.5,
                "min_pose_detection_confidence": 0.5, "output_face_blendshapes": True,
                "output_pose_segmentation_masks": True, "other_options": "library defaults",
                "timestamp_ms": "round(frame_index*1000/fps), fps = CAP_PROP_FPS or 30.0",
                "landmarker": "one per video", "frames": "every frame, cv2.VideoCapture, BGR->RGB, mp.Image SRGB"}
    model_desc = (f"MediaPipe Tasks HolisticLandmarker, {model.name} (float16, from mediapipe-models "
                  f"holistic_landmarker/float16/latest; sha256 {model_sha}), mediapipe {mp.__version__}, "
                  f"settings of the HFAD maintainer's snippet; extracted by us")

    jobs = plan(a.sets, out_root)
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{len(jobs)} videos; mediapipe {mp.__version__}, opencv {cv2.__version__}, model sha256 {model_sha}",
          flush=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    new = not report.exists() or report.stat().st_size == 0
    with open(report, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for k, j in enumerate(jobs, 1):
            row = {"set": j["set"], "video": str(j["video"].relative_to(ROOT)).replace("\\", "/"),
                   "legacy_npz": str(j["legacy"].relative_to(ROOT)).replace("\\", "/"),
                   "out": str(j["out"].relative_to(ROOT)).replace("\\", "/")}
            if j["out"].exists() and not a.overwrite and validate_clip(j["out"]) is None:
                print(f"[{k}/{len(jobs)}] skip (valid) {row['out']}", flush=True)
                continue
            try:
                lmeta, T_leg, leg_luma = legacy_info(j["legacy"])
                src = str(lmeta.get("source_video", "")).replace("\\", "/")
                if not src.endswith(row["video"]):
                    raise ValueError(f"legacy source_video {src!r} is not {row['video']!r}")
                r = extract(j["video"], options)
                lm, T = r["lm"], len(r["lm"])
                size_ok = r["sizes"] == [(int(lmeta["width"]), int(lmeta["height"]))]
                luma_diff = (float(np.abs(r["luma"] - leg_luma.astype(np.float32)).max())
                             if leg_luma is not None and len(leg_luma) == T else None)
                rates = {k2: float((~np.isnan(lm[:, sl, 0]).all(axis=1)).mean()) if T else 0.0 for k2, sl in
                         (("pose_rate", POSE), ("left_hand_rate", LHAND), ("right_hand_rate", RHAND),
                          ("face_rate", FACE))}
                meta = {k2: v for k2, v in lmeta.items() if k2 not in LEGACY_EXTRACTOR_KEYS}
                meta.update({
                    "n_frames": T,
                    "mediapipe_version": mp.__version__,
                    "opencv_version": cv2.__version__,
                    "landmark_model": model_desc,
                    "backend": "tasks_holistic_landmarker",
                    "tasks_settings": settings,
                    "layout": "pose33|lhand21|rhand21|face468 (first 468 of 478), NaN=missing",
                    "format_version": 2,
                    "extras": ["vis", "t_ms"] + (["luma"] if leg_luma is not None else []),
                    "vis_note": "pose visibility, 0 when no pose (as scripts/hfad_rep_to_npz.py)",
                    "t_ms_note": "timestamp passed to detect_for_video: round(i*1000/fps)",
                    "luma_note": "copied from the legacy npz" if leg_luma is not None else None,
                    "legacy_npz": row["legacy_npz"],
                    "legacy_n_frames": T_leg,
                    "frame_size_match_legacy": size_ok,
                    "luma_max_abs_diff_vs_legacy": luma_diff,
                    **rates,
                    "lhand_wrist_match": wrist_match(lm, LHAND, 15),
                    "rhand_wrist_match": wrist_match(lm, RHAND, 16),
                    "seconds": round(r["seconds"], 2),
                })
                if abs(r["fps"] - float(lmeta.get("fps", r["fps"]))) > 1e-6:
                    meta["fps_decoded"] = r["fps"]
                luma = leg_luma if (leg_luma is not None and len(leg_luma) == T) else None
                leg_t = legacy_t_ms(j["legacy"])
                if leg_t is not None and len(leg_t) != T:
                    raise ValueError(f"legacy t_ms has {len(leg_t)} entries, T = {T}")
                meta, t_ms = apply_time_base(meta, leg_t, luma is not None)
                save_clip_v2(j["out"], lm, meta, vis=r["vis"], t_ms=t_ms, luma=luma)
                why = validate_clip(j["out"])
                row.update({"status": "ok", "T": T, "T_legacy": T_leg, "T_match": T == T_leg, "size_match": size_ok,
                            "luma_max_abs_diff": luma_diff, "fps": r["fps"], **{k2: round(v, 4) for k2, v in rates.items()},
                            "lhand_wrist_match": meta["lhand_wrist_match"], "rhand_wrist_match": meta["rhand_wrist_match"],
                            "seconds": round(r["seconds"], 2), "ms_per_frame": round(1000 * r["seconds"] / max(T, 1), 1),
                            "peak_working_set_mb": peak_working_set_mb(), "validate": why or "ok"})
                print(f"[{k}/{len(jobs)}] ok {row['out']} T={T} (legacy {T_leg}) pose {rates['pose_rate']:.2f} "
                      f"L {rates['left_hand_rate']:.2f} R {rates['right_hand_rate']:.2f} {r['seconds']:.1f}s", flush=True)
            except Exception as exc:  # noqa: BLE001  keep going; reported per video
                row.update({"status": "error", "error": repr(exc)})
                print(f"[{k}/{len(jobs)}] ERROR {row['video']}: {exc!r}", flush=True)
            w.writerow({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row})
            f.flush()
            os.fsync(f.fileno())


if __name__ == "__main__":
    main()
