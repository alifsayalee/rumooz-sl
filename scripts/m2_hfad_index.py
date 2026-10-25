"""M2: build data/manifests/hfad_index.csv from data/raw/hfad/*.mp4 (run in .venv)."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.crawl import probe_video, sha256_file  # noqa: E402

data = ROOT / "data"
rows = []
for p in sorted((data / "raw" / "hfad").glob("*.mp4")):
    info = probe_video(p)
    stem = p.stem
    gloss = stem[len("pk-hfad-1_"):] if stem.startswith("pk-hfad-1_") else stem
    rows.append({"gloss": gloss, "path": p.relative_to(data).as_posix(), "duration_s": info.get("duration_s", ""),
                 "fps": info.get("fps", ""), "n_frames": info.get("n_frames", ""),
                 "resolution": f"{info.get('width')}x{info.get('height')}", "width": info.get("width"),
                 "height": info.get("height"), "bytes": p.stat().st_size, "signer_id": "hfad_m1",
                 "source": "hfad_lahore", "release": "sign-language-translator/sign-language-datasets v0.0.3"})
out = data / "manifests" / "hfad_index.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
import collections
print(len(rows), "clips ->", out)
print(collections.Counter(r["resolution"] for r in rows).most_common(5))
print(collections.Counter(r["fps"] for r in rows).most_common(5))
d = [float(r["duration_s"]) for r in rows if r["duration_s"] != ""]
print("duration s: min %.2f mean %.2f max %.2f" % (min(d), sum(d) / len(d), max(d)))
