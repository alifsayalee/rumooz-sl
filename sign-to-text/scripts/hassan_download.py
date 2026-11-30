r"""Download Hassan Ahmad's PSL vocabulary videos (video only, best resolution).

Permission: the creator (Hassan Ahmad, YouTube @HassanAhmad7x) gave the team permission to
use these videos for the FYP. Videos stay LOCAL ONLY in data/raw/hassan/ (gitignored); never
upload them to GitHub or Kaggle. Landmarks may go into the private Kaggle dataset.

One video at a time; resumable (skips files already present). Writes
data/raw/hassan/hassan_index.csv (video_id, topic, title, width, height, fps, duration_s,
n_frames, bytes, local_path, url, downloaded_at).

Usage:  .venv\Scripts\python scripts/hassan_download.py [--only ID ...]
Needs:  yt-dlp (+ yt-dlp-ejs and node for YouTube's JS challenge), opencv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "hassan"

# (video_id, topic). ASL alphabet (HBp3ZHyzJmY) and the Urdu/English alphabet videos are skipped.
VIDEOS = [
    ("NkrBTZl0vG8", "family"),
    ("ZSrNnUIB6jQ", "colors"),
    ("9cS3RpxvRRY", "numbers_1_20"),
    ("N_VDs-Vy6oo", "numbers_100_trillion"),
    ("F-VUhO8c7Qo", "week_days"),
    ("p7tkjqLvSds", "calendar_time_unit"),
    ("YdlxIOQgmdM", "months"),
    ("ft7M3_zfuDk", "time_duration"),
    ("cMVHUIseenw", "weather"),
    ("YyUS7Aw9aiA", "basic_words_1"),
    ("ahwB77lchB0", "basic_words_2"),
    ("HSkpYka6Jfo", "office_workplace"),
    ("kaWIv_seNoE", "fruit"),
    ("IhdFfOJeWnw", "vegetable_1"),
    ("u5rmVpqgzDs", "transportation"),
    ("Qw5aj9Y0k8U", "sport"),
    ("SbdCPKdGJ34", "social_media"),
    ("ifxZ6knxCk0", "pakistan_city_1"),
    ("1EGZBpO4MWI", "pakistan_city_2"),
    ("XGwle5z4ny0", "mens_salon"),
    ("hBYeoVz-Gg4", "countries"),
    ("G7VFpc_mf5s", "covid19"),
]

FIELDS = ["video_id", "topic", "title", "width", "height", "fps", "duration_s", "n_frames",
          "vcodec", "format_id", "bytes", "local_path", "url", "downloaded_at"]


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"width": w, "height": h, "fps": round(fps, 3), "n_frames": n,
            "duration_s": round(n / fps, 2) if fps else ""}


def main() -> None:
    import yt_dlp

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    idx_path = OUT / "hassan_index.csv"
    rows = {}
    if idx_path.exists():
        rows = {r["video_id"]: r for r in csv.DictReader(idx_path.open(encoding="utf-8"))}

    for vid, topic in VIDEOS:
        if args.only and vid not in args.only:
            continue
        dest = OUT / f"{vid}.mp4"
        info = None
        if not dest.exists():
            opts = {
                # best resolution, H.264 preferred (OpenCV/MediaPipe decode it reliably), video only
                "format": "bv*[vcodec^=avc1]/bv*",
                "format_sort": ["res", "fps", "tbr"],
                "outtmpl": str(OUT / f"{vid}.%(ext)s"),
                "js_runtimes": {"node": {}},
                "quiet": True, "no_warnings": True, "noprogress": True,
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=True)
            got = list(OUT.glob(f"{vid}.*"))
            if dest not in got and got:
                got[0].rename(dest)
            time.sleep(2)
        elif vid in rows:
            continue
        if info is None:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True,
                                   "js_runtimes": {"node": {}}}) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
        p = probe(dest)
        rows[vid] = {
            "video_id": vid, "topic": topic, "title": info.get("title", ""),
            **p, "vcodec": info.get("vcodec", ""), "format_id": info.get("format_id", ""),
            "bytes": dest.stat().st_size, "local_path": f"raw/hassan/{vid}.mp4",
            "url": f"https://www.youtube.com/watch?v={vid}",
            "downloaded_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        print(vid, topic, p, rows[vid]["title"], flush=True)
        with idx_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
            for v, _ in VIDEOS:
                if v in rows:
                    w.writerow({k: rows[v].get(k, "") for k in FIELDS})


if __name__ == "__main__":
    main()
