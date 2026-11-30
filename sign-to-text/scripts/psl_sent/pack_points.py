r"""Pack the stage-A points (3 people x 788 entries) into ONE file for Kaggle, one clip at a time.

    .venv\Scripts\python -I scripts\psl_sent\pack_points.py                 (all 2,364 files; refuses if incomplete)
    .venv\Scripts\python -I scripts\psl_sent\pack_points.py --sample 30 --out <tmp>.npz   (quick check)

Per clip it keeps: x, y in the 75 pose + hand layout (float16, NaN = missing) with ONLY the 49 points of the
plan filled (every other index NaN, done in pack.write_pack), the visibility of the 7 used body points, the time
stamps (or fps), width, height, and the cut range from the clip index (sign_start, sign_end, segment_ok).
No face points. Writes kaggle_upload/psl_sent/psl_sent_points_v1.npz and a manifest CSV with the SHA-256 of
every source file. Every point file is opened with np.load(allow_pickle=False). The clip index row must
exist and agree on n_frames (else the index is stale: re-run build_clip_index.py first).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent import schema as S  # noqa: E402
from rumooz_ml.psl_sent.folds import read_hfad_glosses  # noqa: E402
from rumooz_ml.psl_sent.pack import RawClip, write_pack  # noqa: E402

MANIFEST_COLS = ["key", "signer", "gloss", "src_path", "bytes", "sha256", "n_frames", "fps", "width", "height",
                 "has_vis", "has_t", "sign_start", "sign_end", "segment_ok", "index_row"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_index(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r[S.CI_ID]: r for r in csv.DictReader(f)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / S.PACK_PATH))
    ap.add_argument("--manifest", default=None, help="default: <out without .npz>_manifest.csv")
    ap.add_argument("--clip-index", default=str(ROOT / S.CLIP_INDEX))
    ap.add_argument("--sample", type=int, default=0, help="pack only this many files (round robin over people)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    man_path = Path(a.manifest) if a.manifest else out.with_name(out.stem + "_manifest.csv")
    glosses = read_hfad_glosses(ROOT)
    index = read_index(Path(a.clip_index))
    present = {s: [g for g in glosses if (ROOT / S.clip_relpath(s, g)).exists()] for s in S.SIGNERS}
    for s in S.SIGNERS:
        print(f"{s}: {len(present[s])} of {len(glosses)} files present")
    if a.sample <= 0:
        missing = {s: len(glosses) - len(present[s]) for s in S.SIGNERS if len(present[s]) != len(glosses)}
        if missing:
            print(f"REFUSED: not every file is there yet {missing}; use --sample N for a check")
            return 2
        todo = [(s, g) for s in S.SIGNERS for g in glosses]
    else:
        todo, k = [], 0
        while len(todo) < a.sample and any(k < len(present[s]) for s in S.SIGNERS):
            for s in S.SIGNERS:
                if k < len(present[s]) and len(todo) < a.sample:
                    todo.append((s, present[s][k]))
            k += 1
    rows = []
    problems = []

    def records():
        for s, g in todo:
            rel = S.clip_relpath(s, g)
            p = ROOT / rel
            data = p.read_bytes()
            digest = sha256_bytes(data)
            del data
            with np.load(p, allow_pickle=False) as z:
                lm = z["lm"]
                xy = np.asarray(lm[:, :75, :2], dtype=np.float32)
                vis = np.asarray(z["vis"], dtype=np.float32) if "vis" in z.files else None
                t_ms = np.asarray(z["t_ms"], dtype=np.float64) if "t_ms" in z.files else None
                meta = json.loads(str(z["meta"]))
            t = xy.shape[0]
            key = S.clip_key(s, g)
            row = index.get(key)
            width = int(meta.get("width") or (row or {}).get("width") or 0)
            height = int(meta.get("height") or (row or {}).get("height") or 0)
            fps = float(meta.get("fps") or (row or {}).get("fps") or 25.0)
            if width <= 0 or height <= 0:
                raise ValueError(f"{rel}: no width / height")
            if row is None:
                if a.sample <= 0:
                    raise ValueError(f"{key}: no row in the clip index (re-run build_clip_index.py)")
                problems.append(f"{key}: no index row, packed WHOLE (segment_ok 0)")
                st, en, ok = 0, t - 1, 0
            else:
                if int(row[S.CI_NFRAMES]) != t:
                    raise ValueError(f"{key}: clip index n_frames {row[S.CI_NFRAMES]} != file {t} (stale index)")
                st, en, ok = int(row[S.CI_START]), int(row[S.CI_END]), int(row[S.CI_OK])
            rows.append({"key": key, "signer": s, "gloss": g, "src_path": rel, "bytes": p.stat().st_size,
                         "sha256": digest, "n_frames": t, "fps": fps, "width": width, "height": height,
                         "has_vis": int(vis is not None), "has_t": int(t_ms is not None), "sign_start": st,
                         "sign_end": en, "segment_ok": ok, "index_row": int(row is not None)})
            yield RawClip(key, s, g, rel, xy, vis, t_ms, fps, width, height, st, en, bool(ok))

    ci = Path(a.clip_index)
    info = {"plan": "docs/ml/PSL_SENTENCE_PLAN.md v2 stage A", "sample": a.sample,
            "clip_index": str(ci.relative_to(ROOT)) if ci.is_relative_to(ROOT) else str(ci),
            "clip_index_sha256": hashlib.sha256(ci.read_bytes()).hexdigest() if ci.exists() else None}
    info = write_pack(out, records(), info)
    man_path.parent.mkdir(parents=True, exist_ok=True)
    with open(man_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    pack_hash = h.hexdigest()
    print(f"packed {info['n_clips']} clips, {info['n_frames']} frames -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB, sha256 {pack_hash})")
    print(f"manifest {man_path}")
    for p in problems[:20]:
        print("NOTE", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
