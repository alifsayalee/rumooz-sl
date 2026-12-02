r"""Stage B point pack: every row of the stage-B clip index, frame range applied, resampled to 25 fps, 49 points
only, float16, written streaming (rumooz_ml/psl_sent/b_packing.py). Readable with rumooz_ml.psl_sent.pack.PointsPack.

    .venv\Scripts\python -I scripts\psl_sent\b_pack.py                       (all rows of the index)
    .venv\Scripts\python -I scripts\psl_sent\b_pack.py --limit 50 --out <tmp>.npz

Writes kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz and next to it <name>_manifest.csv: one line per SOURCE
FILE (or zip member) with its SHA-256, the rows and frames taken from it. The pack's `info` holds the SHA-256 of
the clip index it was made from. Sources are read one at a time (a source with two repetitions is read once).
Per clip: key = clip_id, signer = person, gloss = lemma (single signs) or '', sign_start / sign_end relative to the
stored clip, segment_ok = 0 when the row is flagged segment_not_ok / rep_cut_unsure / reps_unclear, extra columns source, label, lemma, group, repetition, flags, file_start, file_end.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent.b_data import NOT_OK_FLAGS  # noqa: E402
from rumooz_ml.psl_sent.b_io import SourceReader  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25, to25  # noqa: E402

OUT = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"


def segment_ok_of(flags: str) -> bool:
    """False when the row's cut is not trusted (segment_not_ok, rep_cut_unsure, reps_unclear): such a clip is
    then used whole at inner joins, as stage A2 does with segment_ok = 0."""
    names = {f.split(":")[0] for f in str(flags).split(";") if f}
    return not (names & set(NOT_OK_FLAGS))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data/manifests/psl_b_clip_index.csv"))
    ap.add_argument("--out", default=str(ROOT / OUT))
    ap.add_argument("--work", default=None, help="folder for the temporary .npy files (default: next to --out)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (a check)")
    a = ap.parse_args(argv)
    with open(a.index, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]
    total = sum(int(r["end"]) - int(r["start"]) + 1 for r in rows)
    out = Path(a.out)
    work = Path(a.work) if a.work else out.with_name(out.stem + "_work")
    print(f"{len(rows)} clips, {total} source frames -> {out} (resampled to 25 fps)", flush=True)
    w = StreamingPackWriter(out, work)
    manifest: dict[str, dict] = {}
    cur_spec, pts = None, None
    with SourceReader(ROOT) as reader:
        for i, r in enumerate(rows):
            spec = r["npz"]
            if spec != cur_spec:
                pts, cur_spec = reader.load(spec), spec
            a0, a1 = int(r["start"]), int(r["end"])
            if pts.n_frames != int(r["n_frames_file"]) or not (0 <= a0 <= a1 < pts.n_frames):
                raise SystemExit(f"{r['clip_id']}: file has {pts.n_frames} frames, index says {r['n_frames_file']} "
                                 f"and range {a0}..{a1} (stale index: re-run b_clip_index.py)")
            m = manifest.setdefault(spec, {"sha256": pts.sha256, "rows": 0, "frames": 0})
            m["rows"] += 1
            m["frames"] += a1 - a0 + 1
            xy, vis, t25, src_t = resample_raw_25(
                pts.xy75[a0:a1 + 1], None if pts.vis is None else pts.vis[a0:a1 + 1],
                None if pts.t_ms is None else pts.t_ms[a0:a1 + 1], float(r["fps"]))
            n25 = len(xy)
            s25 = to25(src_t, int(r["sign_start"]) - a0, n25)
            e25 = to25(src_t, int(r["sign_end"]) - a0, n25)
            w.add(xy, vis, t25,
                  key=r["clip_id"], signer=r["person"], gloss=r["lemma"], src_path=spec, fps=25.0,
                  width=int(float(r["width"])), height=int(float(r["height"])),
                  sign_start=s25, sign_end=max(s25, e25), segment_ok=segment_ok_of(r["flags"]),
                  source=r["source"], label=r["label"], lemma=r["lemma"], group=r["group"],
                  repetition=int(r["repetition"] or 0), flags=r["flags"], file_start=a0, file_end=a1,
                  src_sha256=pts.sha256)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1} clips", flush=True)
    info = w.close({"stage": "B", "index": Path(a.index).name, "index_sha256": sha256_file(Path(a.index)),
                    "limit": a.limit, "n_sources": len(manifest)})
    man = out.with_name(out.stem + "_manifest.csv")
    with open(man, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "sha256", "rows", "frames"])
        for spec, m in manifest.items():
            wr.writerow([spec, m["sha256"], m["rows"], m["frames"]])
    print(f"packed {info['n_clips']} clips, {info['n_frames']} frames at 25 fps, {out.stat().st_size / 1e6:.1f} MB, "
          f"sha256 {sha256_file(out)}; manifest {man}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
