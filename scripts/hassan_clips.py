r"""Hassan test set: cut matched word segments, extract landmarks, find the active signing, QC (run in .venv).

Steps (each can be run alone, in this order):
  cut       configs/hassan_test_pairs.csv -> data/raw/hassan/clips/<seg_id>.mp4, caption_start -> caption_end,
            frame-exact (sequential OpenCV decode piped into ffmpeg from imageio-ffmpeg: H.264 CRF 14, native fps,
            video only)
  extract   runs scripts/extract_landmarks_v2.py in .venv-extract (MediaPipe Holistic legacy, complexity 2,
            every frame) -> data/landmarks/hassan/<seg_id>.npz, (T, 543, 3) float16, NaN = missing
  finalize  adds signer_id = "hassan" and provenance to every npz meta; validates shape / dtype; finds the active
            signing (rumooz_ml.hassan.active_range, rest pose = median over all Hassan clips); writes
            start_frame / end_frame (inclusive, inside the clip npz) and start / end (video seconds) into
            configs/hassan_test_pairs.csv, active_start_s / active_end_s into configs/hassan_segments.csv,
            detection rates into data/qc/hassan/landmarks_qc.json
  sheets    skeleton-overlay contact sheets for 5 clips -> data/qc/hassan/landmarks/<seg_id>.jpg

Usage: .venv\Scripts\python scripts\hassan_clips.py [cut] [extract] [finalize] [sheets]   (default: all four)
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.hassan import active_range, rest_distance, rest_reference, wrist_rel  # noqa: E402
from rumooz_ml.landmarks_io import atomic_savez, validate_clip  # noqa: E402

PAIRS = ROOT / "configs" / "hassan_test_pairs.csv"
SEGS = ROOT / "configs" / "hassan_segments.csv"
CLIPS = ROOT / "data" / "raw" / "hassan" / "clips"
LMS = ROOT / "data" / "landmarks" / "hassan"
QC = ROOT / "data" / "qc" / "hassan"
INDEX = ROOT / "data" / "raw" / "hassan" / "hassan_index.csv"
PICK = "first"  # each caption segment shows the sign ~twice: keep the first repetition (one take, like HFAD)


def read(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(p: Path, rows: list[dict]) -> None:
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cut() -> None:
    """Frame-exact cuts. The downloaded files are MPEG-TS streams (YouTube HLS) named .mp4, where ffmpeg's -ss
    seeking is off by up to ~1.5 s; so each source is decoded sequentially with OpenCV (the same frame indexing as
    scripts/hassan_segment.py: frame i is at i / fps) and frames round(start*fps) .. round(end*fps)-1 are piped
    as raw video into ffmpeg (libx264 CRF 14, native fps)."""
    import cv2
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    CLIPS.mkdir(parents=True, exist_ok=True)
    todo: dict[str, list[dict]] = {}
    fps_of = {r["video_id"]: float(r["fps"]) for r in read(INDEX)}
    for r in read(PAIRS):
        out = CLIPS / f"{r['seg_id']}.mp4"
        fps = fps_of[r["video_id"]]
        want = int(round(float(r["caption_end"]) * fps)) - int(round(float(r["caption_start"]) * fps))
        if out.exists() and out.stat().st_size > 0:
            c = cv2.VideoCapture(str(out))
            n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
            c.release()
            if abs(n - want) <= 1:
                continue
            print(f"re-cut {out.name}: {n} frames on disk, segment has {want} (segment times changed)")
            out.unlink()
            (LMS / f"{r['seg_id']}.npz").unlink(missing_ok=True)  # stale landmarks of the old cut
        todo.setdefault(r["video_id"], []).append(r)
    keep = {r["seg_id"] for r in read(PAIRS)}
    for f in [*CLIPS.glob("*.mp4"), *LMS.glob("*.npz")]:  # segments no longer matched (ids are regenerated)
        if f.stem.split(".")[0] not in keep:
            print("remove unmatched", f.name)
            f.unlink()
    for vid, rows in todo.items():
        cap = cv2.VideoCapture(str(ROOT / "data" / "raw" / "hassan" / f"{vid}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        jobs = sorted(((int(round(float(r["caption_start"]) * fps)), int(round(float(r["caption_end"]) * fps)), r)
                       for r in rows), key=lambda x: x[0])
        open_procs: dict[str, tuple] = {}
        i, last = 0, max(b for _, b, _ in jobs)
        while i < last:
            ok, fr = cap.read()
            if not ok:
                break
            for a, b, r in jobs:
                if a <= i < b:
                    sid = r["seg_id"]
                    if sid not in open_procs:
                        h, w = fr.shape[:2]
                        tmp = CLIPS / f"{sid}.tmp.mp4"
                        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                               "-r", f"{fps:g}", "-i", "-", "-an", "-c:v", "libx264", "-crf", "14", "-preset", "medium",
                               "-pix_fmt", "yuv420p", str(tmp)]
                        open_procs[sid] = (subprocess.Popen(cmd, stdin=subprocess.PIPE), tmp, 0)
                    proc, tmp, n = open_procs[sid]
                    proc.stdin.write(fr.tobytes())
                    open_procs[sid] = (proc, tmp, n + 1)
                elif i == b and r["seg_id"] in open_procs:
                    _finish(open_procs.pop(r["seg_id"]), r["seg_id"])
            i += 1
        for sid in list(open_procs):
            _finish(open_procs.pop(sid), sid)
        cap.release()


def _finish(item, sid: str) -> None:
    proc, tmp, n = item
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {sid}")
    os.replace(tmp, CLIPS / f"{sid}.mp4")
    print("cut", sid, n, "frames", flush=True)


def extract() -> None:
    py = ROOT / ".venv-extract" / "Scripts" / "python.exe"
    subprocess.run([str(py), str(ROOT / "scripts" / "extract_landmarks_v2.py"), "--videos", str(CLIPS),
                    "--out", str(LMS), "--workers", "2"], check=True, cwd=str(ROOT))


def _load(p: Path):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def finalize() -> dict:
    pairs = read(PAIRS)
    segs = read(SEGS)
    seg_by = {s["seg_id"]: s for s in segs}
    index = {r["video_id"]: r for r in read(INDEX)}
    data, problems = {}, []
    for r in pairs:
        p = ROOT / r["npz_path"]
        why = validate_clip(p) if p.exists() else "missing"
        if why:
            problems.append(f"{r['word_id']} {p.name}: {why}")
            continue
        d = _load(p)
        meta = json.loads(str(d["meta"]))
        if meta.get("signer_id") != "hassan":
            meta.update({"signer_id": "hassan", "source": "hassan_youtube", "is_test_only": "1",
                         "youtube_id": r["video_id"], "youtube_title": index[r["video_id"]]["title"],
                         "caption_text": r["hassan_caption"], "word_id": r["word_id"],
                         "clip_start_s_in_video": float(r["caption_start"]),
                         "clip_end_s_in_video": float(r["caption_end"]),
                         "permission": "used with the creator's permission (Hassan Ahmad); video kept local only"})
            d["meta"] = np.array(json.dumps(meta))
            atomic_savez(p, **d)
        lm = d["lm"].astype(np.float32)
        assert d["lm"].dtype == np.float16 and lm.ndim == 3 and lm.shape[1:] == (543, 3), (p, d["lm"].shape)
        data[r["word_id"]] = (lm, meta)
    fps_of = {w: float(m["fps"]) for w, (_, m) in data.items()}
    ref = rest_reference([wrist_rel(lm, fps_of[w]) for w, (lm, _) in data.items()])
    qc = {"n_pairs": len(pairs), "n_npz_ok": len(data), "problems": problems,
          "rest_reference_shoulder_widths": ref.round(3).tolist(), "pick": PICK, "clips": {}}
    for r in pairs:
        if r["word_id"] not in data:
            continue
        lm, meta = data[r["word_id"]]
        fps = fps_of[r["word_id"]]
        s, e, method, n_runs = active_range(lm, fps, rest_ref=ref, pick=PICK)
        a0 = float(r["caption_start"])
        r["start_frame"], r["end_frame"] = str(s), str(e)
        r["start"], r["end"] = f"{a0 + s / fps:.3f}", f"{a0 + (e + 1) / fps:.3f}"
        sg = seg_by.get(r["seg_id"])
        if sg is not None:
            sg["active_start_s"], sg["active_end_s"], sg["active_method"] = r["start"], r["end"], method
        act = lm[s:e + 1]

        def rate(sl, x=act):
            return round(float((~np.isnan(x[:, sl, 0]).all(axis=1)).mean()), 3) if len(x) else 0.0

        hands = np.concatenate([act[:, 33:75, :2]], axis=1)
        fin = np.isfinite(hands).all(axis=2)
        inside = ((hands >= 0) & (hands <= 1)).all(axis=2)
        qc["clips"][r["word_id"]] = {
            "seg_id": r["seg_id"], "caption": r["hassan_caption"], "T": int(len(lm)), "fps": fps,
            "active": [s, e], "active_s": round((e - s + 1) / fps, 2), "method": method, "n_active_runs": n_runs,
            "pose_rate": rate(slice(0, 33), lm), "lhand_rate": rate(slice(33, 54), lm),
            "rhand_rate": rate(slice(54, 75), lm), "face_rate": rate(slice(75, 543), lm),
            "active_lhand_rate": rate(slice(33, 54)), "active_rhand_rate": rate(slice(54, 75)),
            "active_any_hand_rate": round(float(((~np.isnan(act[:, 33:54, 0]).all(1)) |
                                                 (~np.isnan(act[:, 54:75, 0]).all(1))).mean()), 3) if len(act) else 0.0,
            "hand_points_inside_frame": round(float(inside[fin].mean()), 4) if fin.any() else None,
            "max_rest_distance": round(float(rest_distance(lm, fps, ref).max()), 2),
        }
    write(PAIRS, pairs)
    write(SEGS, segs)
    c = qc["clips"].values()
    if c:
        qc["summary"] = {k: round(float(np.mean([x[k] for x in c])), 3) for k in
                         ("pose_rate", "lhand_rate", "rhand_rate", "face_rate", "active_lhand_rate",
                          "active_rhand_rate", "active_any_hand_rate", "active_s")}
        qc["summary"]["methods"] = {m: sum(x["method"] == m for x in c) for m in {x["method"] for x in c}}
        qc["summary"]["multi_run_clips"] = sum(x["n_active_runs"] > 1 for x in c)
    (QC).mkdir(parents=True, exist_ok=True)
    (QC / "landmarks_qc.json").write_text(json.dumps(qc, indent=1), encoding="utf-8")
    print(json.dumps(qc.get("summary", {}), indent=1), "\nproblems:", problems)
    return qc


# BlazePose upper body + hand skeletons for the overlay
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def sheets(n: int = 5) -> None:
    import cv2

    pairs = [r for r in read(PAIRS) if r["start_frame"]]
    if not pairs:
        print("no finalized pairs")
        return
    pick = [pairs[int(i)] for i in np.linspace(0, len(pairs) - 1, min(n, len(pairs)))]
    out_dir = QC / "landmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in pick:
        lm = _load(ROOT / r["npz_path"])["lm"].astype(np.float32)
        s, e = int(r["start_frame"]), int(r["end_frame"])
        want = [int(round(s + (e - s) * (k + 0.5) / 6)) for k in range(6)]
        cap = cv2.VideoCapture(str(ROOT / r["clip_path"]))
        got, i = {}, 0
        while i <= max(want):
            if not cap.grab():
                break
            if i in want:
                got[i] = cap.retrieve()[1]
            i += 1
        cap.release()
        cells = []
        for f in want:
            fr = got.get(f)
            if fr is None:
                continue
            h, w = fr.shape[:2]

            def pt(j):
                x, y = lm[f, j, :2]
                return None if not np.isfinite([x, y]).all() else (int(x * w), int(y * h))
            for a, b in POSE_EDGES:
                pa, pb = pt(a), pt(b)
                if pa and pb:
                    cv2.line(fr, pa, pb, (255, 255, 0), 4)
            for base, col in ((33, (0, 255, 0)), (54, (0, 0, 255))):
                for a, b in HAND_EDGES:
                    pa, pb = pt(base + a), pt(base + b)
                    if pa and pb:
                        cv2.line(fr, pa, pb, col, 3)
            c = cv2.resize(fr, (480, 270), interpolation=cv2.INTER_AREA)
            lh = "L" if np.isfinite(lm[f, 33:54, 0]).any() else "-"
            rh = "R" if np.isfinite(lm[f, 54:75, 0]).any() else "-"
            cv2.putText(c, f"f{f} hands {lh}{rh}", (6, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cells.append(c)
        img = np.concatenate([np.concatenate(cells[:3], axis=1), np.concatenate(cells[3:6], axis=1)], axis=0)
        head = np.full((36, img.shape[1], 3), 20, np.uint8)
        cv2.putText(head, f"{r['word_id']} {r['english_label']} <- '{r['hassan_caption']}'  active f{s}-{e}  "
                    f"(green = signer's left hand, red = right)", (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 220, 255), 1, cv2.LINE_AA)
        op = out_dir / f"{r['seg_id']}.jpg"
        cv2.imwrite(str(op), np.concatenate([head, img], axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(op)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["cut", "extract", "finalize", "sheets"]
    for st in steps:
        {"cut": cut, "extract": extract, "finalize": finalize, "sheets": sheets}[st]()
