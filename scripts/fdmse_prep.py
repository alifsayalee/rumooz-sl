r"""FDMSE-ISL front-view landmarks -> prepared ST-GCN input in the SAME format as scripts/asl_prep.py /
scripts/include_prep.py, for J2 (GISLR + INCLUDE + FDMSE joint pretraining, docs/ml/FDMSE_PRETRAIN_PLAN.md).

    .venv\Scripts\python -I scripts\fdmse_prep.py [--out data/landmarks/fdmse_prep] [--limit N]    # local CPU

Input: data/landmarks/fdmse_front/ (scripts/fdmse_unpack.py: s00XX/*.npz + manifest.csv with FDMSE's own label and
split per clip). Every clip goes through `dataset.prepare_clip` with the m3/m4 loader settings (16:9 canvas from the
1200 x 950 frame, 25 fps from t_ms, no gap filling, OpenHands PoseSelect(27) + CenterAndScaleNormalize, missing
points at (-3.78, -2.94)); clips longer than --max-frames are subsampled as in asl_prep.py. Stored as recorded (X0)
and mirrored (X1, asl_data.mirror_lm), float16, one chunk per signer. Output stays under data/landmarks/ (git-ignored):
FDMSE data is research-only, no redistribution; only these derived points go to a PRIVATE Kaggle dataset.

Split (signer-independent): FDMSE's own validation signers (split 'val' in the manifest: s0003, s0015) -> `split` 1;
the other 18 signers (FDMSE train + test) -> 0. The manifest says "split": "official", the existing
asl_pretrain.py code path.

Handedness ("mirror": "none"): as on INCLUDE the upper body is in frame, so the GISLR frame-count rule fails; the
wrist-travel rule is measured on every clip and the script stops if any signer's travel-rule left-dominant share
is above 0.5 (on 150 clips per signer, 30 Oct 2026: 0.07-0.23 for all 20).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml import asl_data as asl  # noqa: E402
from rumooz_ml import dataset as ds  # noqa: E402

LOADER = dict(target_fps=25.0, max_gap_s=0.0, canvas_aspect=16 / 9, missing_xy=(-3.78, -2.94))  # = asl_prep LOADER
MANIFEST = "fdmse_prep_manifest.json"
CHUNK_FMT = "fdmse_prep_{}.npz"
SRC = ROOT / "data" / "landmarks" / "fdmse_front"


def wrist_travel(lm: np.ndarray, wrist: int) -> float:
    """Path length of a hand's wrist point over the frames where that hand is detected (image units)."""
    p = lm[:, wrist, :2]
    p = p[~np.isnan(p).any(-1)]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum()) if len(p) > 1 else 0.0


def prep_one(path: Path, max_frames: int) -> dict:
    cfg = ds.LoaderConfig(**LOADER)
    d = ds.load_npz(path)
    lm, meta = d["lm"], d["meta"]
    w, h, fps = int(meta["width"]), int(meta["height"]), float(meta["fps"])
    nl = int((~np.isnan(lm[:, 33:54, 0]).all(1)).sum())
    nr = int((~np.isnan(lm[:, 54:75, 0]).all(1)).sum())
    tl, trv = wrist_travel(lm, 33), wrist_travel(lm, 54)   # hand-block wrists (left 33, right 54)
    x0, _ = ds.prepare_clip(lm, fps, w, h, t_ms=d["t_ms"], cfg=cfg)
    x1, _ = ds.prepare_clip(asl.mirror_lm(lm), fps, w, h, t_ms=d["t_ms"], cfg=cfg)
    x0, x1 = x0.numpy(), x1.numpy()
    if max_frames and x0.shape[1] > max_frames:
        idx = np.round(np.linspace(0, x0.shape[1] - 1, max_frames)).astype(int)
        x0, x1 = x0[:, idx], x1[:, idx]
    return {"x0": x0.astype(np.float16), "x1": x1.astype(np.float16), "nl": nl, "nr": nr, "tl": tl, "tr": trv,
            "nraw": len(lm)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(SRC), help="folder with manifest.csv and s00XX/*.npz")
    ap.add_argument("--out", default=str(ROOT / "data" / "landmarks" / "fdmse_prep"))
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--limit", type=int, help="only the first N clips of each signer (tests)")
    a = ap.parse_args(argv)

    t0 = time.time()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "fdmse_prep.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    with open(src / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    codes = sorted({r["word_code"] for r in rows})
    label_of = {}
    for r in rows:
        if label_of.setdefault(r["word_code"], r["label"]) != r["label"]:
            raise SystemExit(f"word code {r['word_code']} has two labels")
    classes = [label_of[c] for c in codes]
    cid = {c: i for i, c in enumerate(codes)}
    by_signer = defaultdict(list)
    for r in rows:
        by_signer[r["signer"]].append(r)
    split_of = {}
    for s, rs in by_signer.items():
        splits = {r["split"] for r in rs}
        if len(splits) != 1:
            raise SystemExit(f"signer {s} spans FDMSE splits {splits}: the split would not be signer-independent")
        split_of[s] = 1 if splits == {"val"} else 0
    val_signers = sorted(s for s, f in split_of.items() if f == 1)
    log(f"=== fdmse_prep: {len(rows)} clips, {len(by_signer)} signers, {len(classes)} classes; "
        f"validation signers {val_signers}")

    chunks, errors, hand, lens_all, n_done = [], [], {}, [], 0
    for s in sorted(by_signer):
        rs = sorted(by_signer[s], key=lambda r: r["clip"])[:a.limit or None]
        recs = []
        for r in rs:
            try:
                rec = prep_one(src / Path(r["npz_path"]).relative_to("fdmse_front"), a.max_frames)
            except Exception as e:  # reported, never silently dropped
                errors.append({"clip": r["clip"], "error": f"{type(e).__name__}: {e}"})
                continue
            rec.update({"y": cid[r["word_code"]], "file": r["clip"]})
            recs.append(rec)
        n_done += len(rs)
        tl = np.array([r["tl"] for r in recs])
        trv = np.array([r["tr"] for r in recs])
        nl = np.array([r["nl"] for r in recs])
        nr = np.array([r["nr"] for r in recs])
        hand[s] = {"n": len(recs), "travel_rule_left_dominant_share": round(float((tl > trv).mean()), 4),
                   "frame_rule_left_dominant_share": round(float((nl > nr).mean()), 4), "mirrored": False}
        el = time.time() - t0
        log(f"[prep] {s}: {len(recs)} clips, travel-rule left share {hand[s]['travel_rule_left_dominant_share']:.2f}, "
            f"frame-rule left share {hand[s]['frame_rule_left_dominant_share']:.2f}; {n_done} clips in {el:.0f} s")
        if hand[s]["travel_rule_left_dominant_share"] > 0.5:
            raise SystemExit(f"{s} looks left-dominant by wrist travel: decide its mirroring before training")
        chunk = out / CHUNK_FMT.format(s)
        tmp = chunk.with_name(chunk.stem + ".tmp.npz")
        np.savez(tmp, idx=np.arange(len(recs), dtype=np.int64), y=np.array([r["y"] for r in recs], dtype=np.int16),
                 pid=np.array([s] * len(recs)), lens=np.array([r["x0"].shape[1] for r in recs], dtype=np.int32),
                 nl=nl.astype(np.int32), nr=nr.astype(np.int32),
                 nraw=np.array([r["nraw"] for r in recs], dtype=np.int32),
                 split=np.full(len(recs), split_of[s], dtype=np.int8),
                 X0=np.concatenate([r["x0"].transpose(1, 0, 2) for r in recs]),
                 X1=np.concatenate([r["x1"].transpose(1, 0, 2) for r in recs]),
                 files=np.array([r["file"] for r in recs]))
        os.replace(tmp, chunk)
        chunks.append(chunk.name)
        lens_all += [r["x0"].shape[1] for r in recs]
        del recs

    lens = np.array(lens_all)
    n_val = sum(hand[s]["n"] for s in val_signers)
    manifest = {"complete": not a.limit and not errors, "source": "FDMSE-ISL front view (derived landmarks; research "
                "only, no redistribution)", "tag": "fdmse", "chunks": chunks, "classes": classes, "word_codes": codes,
                "n_sequences": int(len(lens)), "n_train": int(len(lens) - n_val), "n_val": int(n_val),
                "split": "official", "split_note": f"FDMSE's own validation signers {val_signers}; the other "
                f"{len(by_signer) - len(val_signers)} signers (FDMSE train + test) train", "val_signers": val_signers,
                "errors": errors[:50], "n_errors": len(errors),
                "mirror": "none", "mirror_reason": "upper body in frame: the frame-count handedness rule fails; by "
                "wrist travel every signer is right-dominant", "handedness": hand, "loader": LOADER,
                "max_frames": a.max_frames, "frames": {"mean": float(lens.mean()), "median": float(np.median(lens)),
                                                       "p95": float(np.percentile(lens, 95)), "max": int(lens.max())},
                "prep_seconds": round(time.time() - t0, 1), "limit": a.limit}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    summary = (f"# FDMSE-ISL preparation\n\n- {len(lens)} clips ({manifest['n_train']} train / {n_val} validation "
               f"(signers {', '.join(val_signers)})), {len(classes)} classes, {len(errors)} errors\n"
               f"- frames at 25 fps: mean {lens.mean():.1f}, median {np.median(lens):.0f}, p95 "
               f"{np.percentile(lens, 95):.0f}, max {lens.max()}\n"
               f"- handedness: travel-rule left share per signer "
               f"{min(h['travel_rule_left_dominant_share'] for h in hand.values()):.2f}-"
               f"{max(h['travel_rule_left_dominant_share'] for h in hand.values()):.2f} -> not mirrored\n"
               f"- {time.time() - t0:.0f} s\n")
    (out / "summary.md").write_text(summary, encoding="utf-8")
    log(summary)
    return 0 if manifest["complete"] or a.limit else 1


if __name__ == "__main__":
    sys.exit(main())
