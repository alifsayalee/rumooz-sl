"""M2: resumable landmark extraction queue (HFAD test clips first, then psl.org.pk clips).

Run in .venv-extract (Python 3.11, mediapipe 0.10.21 legacy Holistic, model_complexity=2):

    .venv-extract\\Scripts\\python scripts\\m2_extract_queue.py --workers 3

Uses extract_landmarks.extract_video / landmarks.save_clip unchanged. Skips videos whose .npz already
exists, so it can be killed and restarted. Appends one row per finished video to
data/landmarks/extract_log.csv (written by the parent process only, so no write races).

Job order: matched HFAD clips (configs/test_pairs_100.csv, hfad_path) -> psl.org.pk clips of
configs/selected_100.csv (paths from data/manifests/psl_dictionary_index.csv).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

LOG_FIELDS = ["finished_at", "group", "file", "npz", "ok", "frames", "fps", "width", "height", "pose_rate",
              "left_hand_rate", "right_hand_rate", "face_rate", "lh_plus_rh", "low_hands_flag",
              "lhand_wrist_match", "rhand_wrist_match", "seconds", "error"]


def build_jobs(data: Path) -> list[tuple[str, str, str]]:
    """[(group, video_path, npz_path)] in priority order."""
    jobs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    pairs = ROOT / "configs" / "test_pairs_100.csv"
    if pairs.exists():
        for r in csv.DictReader(open(pairs, newline="", encoding="utf-8")):
            hp = (r.get("hfad_path") or "").strip()
            if not hp or hp in seen:
                continue
            seen.add(hp)
            v = ROOT / hp
            rel = v.relative_to(data / "raw" / "hfad").with_suffix(".npz")
            jobs.append(("hfad", str(v), str(data / "landmarks" / "hfad" / rel)))
    sel = {r["word_id"] for r in csv.DictReader(open(ROOT / "configs" / "selected_100.csv", newline="", encoding="utf-8"))}
    idx = csv.DictReader(open(data / "manifests" / "psl_dictionary_index.csv", newline="", encoding="utf-8"))
    for r in idx:
        if r["word_id"] in sel and r.get("local_path"):
            v = data / r["local_path"]
            if not v.exists() or str(v) in seen:
                continue
            seen.add(str(v))
            rel = v.relative_to(data / "raw" / "psl_dictionary").with_suffix(".npz")
            jobs.append(("psl", str(v), str(data / "landmarks" / "psl_dictionary" / rel)))
    return jobs


def run_one(job: tuple[str, str, str], complexity: int) -> dict:
    from extract_landmarks import extract_video  # heavy import (mediapipe) only inside the worker
    from rumooz_ml.landmarks import save_clip

    group, video, out = job
    try:
        lm, meta = extract_video(video, "legacy", None, complexity)
        save_clip(out, lm, meta)  # npz appears only after a complete extraction
        return {"group": group, "file": video, "npz": out, "ok": 1, **meta}
    except Exception as exc:  # keep going
        return {"group": group, "file": video, "npz": out, "ok": 0, "error": repr(exc)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--model-complexity", type=int, default=2)
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--log", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.workers > 3:
        ap.error("do not exceed 3 workers (7.7 GB RAM)")
    data = Path(a.data_root)
    log = Path(a.log) if a.log else data / "landmarks" / "extract_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)

    jobs = [j for j in build_jobs(data) if not Path(j[2]).exists()]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{time.strftime('%F %T')} {len(jobs)} videos to extract", flush=True)
    new = not log.exists()
    f = open(log, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
        f.flush()

    def record(r: dict) -> None:
        row = {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "group": r["group"],
               "file": Path(r["file"]).relative_to(data).as_posix(),
               "npz": Path(r["npz"]).relative_to(data).as_posix(), "ok": r["ok"], "error": r.get("error", "")}
        if r["ok"]:
            lh, rh = r["left_hand_rate"], r["right_hand_rate"]
            row.update(frames=r["n_frames"], fps=round(r["fps"], 3), width=r["width"], height=r["height"],
                       pose_rate=round(r["pose_rate"], 3), left_hand_rate=round(lh, 3),
                       right_hand_rate=round(rh, 3), face_rate=round(r["face_rate"], 3),
                       lh_plus_rh=round(lh + rh, 3), low_hands_flag=int(lh + rh < 0.20),
                       lhand_wrist_match=r.get("lhand_wrist_match"), rhand_wrist_match=r.get("rhand_wrist_match"),
                       seconds=r["seconds"])
        w.writerow(row)
        f.flush()
        print(f"{time.strftime('%T')} {'ok ' if r['ok'] else 'ERR'} {row['file']}", flush=True)

    # Submit lazily in priority order: ProcessPoolExecutor.map-like ordering, but log as soon as each finishes.
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, j, a.model_complexity) for j in jobs]
        for fu in as_completed(futs):
            record(fu.result())
    print(f"{time.strftime('%F %T')} queue finished", flush=True)


if __name__ == "__main__":
    main()
