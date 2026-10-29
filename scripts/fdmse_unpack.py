r"""Unpack the FDMSE-ISL front-view landmark tars (scripts/fdmse_extract_kaggle.py) and check every file.

    .venv\Scripts\python -I scripts\fdmse_unpack.py

Reads   data/external/fdmse_isl/landmarks_front/fdmse_front_s00XX.tar (+ report_s00XX.csv)
        data/external/fdmse_isl/meta/metadata.csv (FDMSE's own word label and train/val/test split per video)
Writes  data/landmarks/fdmse_front/s00XX/s00XX_f_wNNNNNN.npz (all git-ignored; FDMSE data never leaves D:)
        data/landmarks/fdmse_front/manifest.csv   one row per clip: signer, word code, label, split, frames, hand rates
Every npz is checked with rumooz_ml.landmarks_io.validate_clip; the script stops on the first bad file or count mismatch.
"""
from __future__ import annotations

import csv
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks_io import validate_clip  # noqa: E402

SRC = ROOT / "data" / "external" / "fdmse_isl" / "landmarks_front"
META = ROOT / "data" / "external" / "fdmse_isl" / "meta" / "metadata.csv"
OUT = ROOT / "data" / "landmarks" / "fdmse_front"
SIGNERS = [f"s{i:04d}" for i in range(1, 21)]


def main() -> None:
    meta = {}
    with open(META, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[Path(r["video_name"]).stem] = (r["class"], r["split"])
    rows, per_signer = [], {}
    for s in SIGNERS:
        tar = SRC / f"fdmse_front_{s}.tar"
        report = {r["clip"]: r for r in csv.DictReader(open(SRC / f"report_{s}.csv", encoding="utf-8"))}
        with tarfile.open(tar) as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".npz")]
            assert all(m.name.startswith(f"{s}/") and "/" not in m.name[len(s) + 1:] for m in members), s
            tf.extractall(OUT, members=members, filter="data")
        n_ok = sum(r["status"] == "ok" for r in report.values())
        assert len(members) == n_ok == len(report), (s, len(members), n_ok, len(report))
        for m in members:
            p = OUT / m.name
            bad = validate_clip(p)
            if bad:
                raise SystemExit(f"{p}: {bad}")
            stem = p.stem
            label, split = meta.get(stem, ("", ""))
            r = report[stem]
            rows.append({"signer": s, "clip": stem, "word_code": stem.split("_")[-1], "label": label, "split": split,
                         "npz_path": f"fdmse_front/{s}/{p.name}", "n_frames": r["n_frames"],
                         "pose_rate": r["pose_rate"], "left_hand_rate": r["left_hand_rate"],
                         "right_hand_rate": r["right_hand_rate"]})
        per_signer[s] = len(members)
        print(f"{s}: {len(members)} clips unpacked and valid", flush=True)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    no_label = sum(1 for r in rows if not r["label"])
    print(f"total {len(rows)} clips, {len({r['word_code'] for r in rows})} word codes, "
          f"{len({r['label'] for r in rows if r['label']})} labels, {no_label} clips without a metadata label; "
          f"splits {dict(Counter(r['split'] for r in rows))}")


if __name__ == "__main__":
    main()
