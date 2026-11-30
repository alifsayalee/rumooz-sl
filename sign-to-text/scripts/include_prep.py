"""INCLUDE (ISL) pose pickles -> prepared ST-GCN input in the SAME format as scripts/asl_prep.py, for M6 control C-ISL
(pretraining from scratch on INCLUDE with exactly the GISLR recipe of scripts/asl_pretrain.py) and the joint
ASL+ISL pretraining (J).

    .venv\\Scripts\\python scripts\\include_prep.py --out results/include_prep          # local, CPU, ~1 min

Source: OpenHands' preprocessed INCLUDE pose pickles (Zenodo 6674324, data/external/openhands_poses/INCLUDE/:
Pose_Signs/<category>/<word>/<video>.pkl + Train_Test_Split/{train,test}_include.csv). The pickles store
x * vid_shape[0] and y * vid_shape[1] with vid_shape = (1080, 1920) (x times the frame HEIGHT, y times the WIDTH;
see rumooz_ml/dataset.py). Exactly as scripts/train_include_sanity.py (`normalised`, which reproduced 91% with the
released include_stgcn): 0 -> NaN, x / 1080, y / 1920 -> image-normalised, then `dataset.prepare_clip` with the
m3/m4 loader settings (16:9 canvas from 1920 x 1080 = no-op, 25 fps (INCLUDE's rate, a no-op), no gap filling,
OpenHands PoseSelect(27) + CenterAndScaleNormalize, missing points at (-3.78, -2.94)), clips longer than
--max-frames subsampled as in asl_prep.py. Stored as recorded (X0) and mirrored (X1, asl_data.mirror_lm), like GISLR.

Split: INCLUDE has no signer ids (7 signers, not in the CSVs), so the dataset's OWN train / test split is used
(train_include.csv / test_include.csv; the 'Second (Number)' rows are skipped, as OpenHands does). The chunk
carries `split` (0 = train, 1 = val) and the manifest `"split": "official"`; asl_pretrain.py then uses it instead
of a signer split. NB: this split is not signer-independent (same signers in train and test).

Handedness (`"mirror": "none"` in the manifest, which asl_pretrain.py applies to this source whatever --mirror
says). The GISLR rule (more frames with the left hand than the right -> left-dominant) does not work on INCLUDE:
the camera frames the whole upper body, so the resting non-dominant hand is visible (and detected) in most frames
while the moving dominant hand drops out more often. Measured on all clips (`handedness` in the manifest): by frame
counts most clips look 'left-dominant', but by wrist travel (the reviewer's right-dominance measure) about 83% of
clips are right-dominant, and no recording session (video-number block) has a left-travel majority, i.e. there is
no left-handed or mirrored signer to canonicalise. Signer ids are not available, so the decision is made for the
dataset as a whole: not mirrored.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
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
MANIFEST = "include_prep_manifest.json"
CHUNK_FMT = "include_prep_chunk_{:03d}.npz"
INCLUDE_FPS = 25.0
INCLUDE_ROOT = ROOT / "data" / "external" / "openhands_poses" / "INCLUDE"


def norm_word(s: str) -> str:
    """train_include.csv writes '1.Dog', test_include.csv '1. Dog': match ignoring whitespace and case."""
    return re.sub(r"\s+", "", s).lower()


def read_split(csv_path: Path, root: Path) -> tuple[list[tuple[Path, str, str]], int]:
    """-> [(pickle path, Word, FilePath)], number of skipped 'Second (Number)' rows."""
    out, skipped = [], 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if "/Second (Number)/" in "/" + r["FilePath"].replace("\\", "/"):
                skipped += 1
                continue
            out.append(((root / r["FilePath"]).with_suffix(".pkl"), r["Word"], r["FilePath"]))
    return out, skipped


def pickle_to_lm(path: Path) -> tuple[np.ndarray, int, int]:
    """OpenHands INCLUDE pickle -> (T, 75, 3) image-normalised landmarks (NaN = missing), width, height."""
    with open(path, "rb") as f:
        d = ds._safe_pickle_load(f)
    kps = np.asarray(d["keypoints"], dtype=np.float32)
    if kps.ndim != 3 or kps.shape[1] != 75:
        raise ValueError(f"{path}: expected (T, 75, C) keypoints, got {kps.shape}")
    h, w = d.get("vid_shape", (1080, 1920))
    lm = np.zeros((len(kps), 75, 3), dtype=np.float32)
    lm[..., :2] = kps[..., :2]
    lm[(kps[..., :2] == 0).all(-1)] = np.nan
    lm[..., 0] /= h   # stored x * vid_shape[0] (= H), see the module docstring
    lm[..., 1] /= w   # stored y * vid_shape[1] (= W)
    return lm, int(w), int(h)


def wrist_travel(lm: np.ndarray, wrist: int) -> float:
    """Path length of a hand's wrist point over the frames where that hand is detected (image units)."""
    p = lm[:, wrist, :2]
    p = p[~np.isnan(p).any(-1)]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum()) if len(p) > 1 else 0.0


def prep_one(path: Path, max_frames: int) -> dict:
    cfg = ds.LoaderConfig(**LOADER)
    lm, w, h = pickle_to_lm(path)
    nl = int((~np.isnan(lm[:, 33:54, 0]).all(1)).sum())
    nr = int((~np.isnan(lm[:, 54:75, 0]).all(1)).sum())
    tl, trv = wrist_travel(lm, 33), wrist_travel(lm, 54)   # hand-block wrists (left 33, right 54)
    x0, _ = ds.prepare_clip(lm, INCLUDE_FPS, w, h, cfg=cfg)
    x1, _ = ds.prepare_clip(asl.mirror_lm(lm), INCLUDE_FPS, w, h, cfg=cfg)
    x0, x1 = x0.numpy(), x1.numpy()
    if max_frames and x0.shape[1] > max_frames:
        idx = np.round(np.linspace(0, x0.shape[1] - 1, max_frames)).astype(int)
        x0, x1 = x0[:, idx], x1[:, idx]
    return {"x0": x0.astype(np.float16), "x1": x1.astype(np.float16), "nl": nl, "nr": nr, "tl": tl, "tr": trv,
            "nraw": len(lm)}


def handedness_report(recs: list[dict]) -> dict:
    """Frame-count rule (GISLR) vs wrist-travel rule, overall and per block of 250 video numbers (sessions)."""
    nl = np.array([r["nl"] for r in recs])
    nr = np.array([r["nr"] for r in recs])
    tl = np.array([r["tl"] for r in recs])
    tr = np.array([r["tr"] for r in recs])
    blocks = defaultdict(list)
    for r in recs:
        m = re.search(r"(\d+)", Path(r["file"]).stem)
        blocks[(int(m.group(1)) // 250) * 250 if m else -1].append(r["tl"] > r["tr"])
    per_block = {str(k): {"n": len(v), "left_travel_share": round(float(np.mean(v)), 3)} for k, v in sorted(blocks.items())}
    return {"n": len(recs),
            "frame_rule_left_dominant_share": round(float((nl > nr).mean()), 4),
            "frame_rule_right_dominant_share": round(float((nr > nl).mean()), 4),
            "travel_rule_left_dominant_share": round(float((tl > tr).mean()), 4),
            "max_block_left_travel_share": max(v["left_travel_share"] for v in per_block.values()),
            "per_video_number_block": per_block}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-root", default=str(INCLUDE_ROOT), help="folder with Pose_Signs/ and Train_Test_Split/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--limit", type=int, help="only the first N clips of each split (tests)")
    a = ap.parse_args(argv)

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "include_prep.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    from rumooz_ml import openhands_compat as oh

    root = Path(a.include_root)
    split_dir, pose_dir = root / "Train_Test_Split", root / "Pose_Signs"
    classes = oh.include_class_names(split_dir / "train_include.csv")   # = the released checkpoints' class order
    cid = {norm_word(c): i for i, c in enumerate(classes)}
    if len(cid) != len(classes):
        raise SystemExit("INCLUDE class names collide after whitespace normalisation")
    items, skipped = [], {}
    for flag, name in ((0, "train_include.csv"), (1, "test_include.csv")):
        rows, skipped[name] = read_split(split_dir / name, pose_dir)
        if a.limit:
            rows = rows[:a.limit]
        items += [(p, w, fp, flag) for p, w, fp in rows]
    unknown = sorted({w for _, w, _, _ in items if norm_word(w) not in cid})
    if unknown:
        raise SystemExit(f"test words not in the train classes: {unknown[:10]}")
    missing = [str(p) for p, *_ in items if not p.exists()]
    items = [it for it in items if it[0].exists()]
    log(f"=== include_prep: {len(classes)} classes; {len(items)} clips ({sum(f == 0 for *_, f in items)} train / "
        f"{sum(f == 1 for *_, f in items)} test); skipped 'Second (Number)': {skipped}; pickles missing: {len(missing)}")

    recs, errors = [], []
    for k, (p, w, fp, flag) in enumerate(items):
        try:
            r = prep_one(p, a.max_frames)
        except Exception as e:  # reported, never silently dropped
            errors.append({"path": fp, "error": f"{type(e).__name__}: {e}"})
            continue
        r.update({"y": cid[norm_word(w)], "split": flag, "file": fp})
        recs.append(r)
        if (k + 1) % 500 == 0 or k + 1 == len(items):
            el = time.time() - t0
            log(f"[prep] {k + 1}/{len(items)} clips ({(k + 1) / el:.1f}/s), ETA {(len(items) - k - 1) / ((k + 1) / el):.0f} s")
    if not recs:
        raise SystemExit("no clip prepared")

    hand = handedness_report(recs)
    log(f"[hands] frame rule: left-dominant {hand['frame_rule_left_dominant_share']:.2f}; wrist-travel rule: "
        f"left-dominant {hand['travel_rule_left_dominant_share']:.2f} (max per session block "
        f"{hand['max_block_left_travel_share']:.2f}) -> not mirrored")
    chunk = out / CHUNK_FMT.format(0)
    tmp = chunk.with_name(chunk.stem + ".tmp.npz")
    np.savez(tmp, idx=np.arange(len(recs), dtype=np.int64), y=np.array([r["y"] for r in recs], dtype=np.int16),
             pid=np.array(["include"] * len(recs)), lens=np.array([r["x0"].shape[1] for r in recs], dtype=np.int32),
             nl=np.array([r["nl"] for r in recs], dtype=np.int32), nr=np.array([r["nr"] for r in recs], dtype=np.int32),
             nraw=np.array([r["nraw"] for r in recs], dtype=np.int32),
             split=np.array([r["split"] for r in recs], dtype=np.int8),
             X0=np.concatenate([r["x0"].transpose(1, 0, 2) for r in recs]),
             X1=np.concatenate([r["x1"].transpose(1, 0, 2) for r in recs]),
             files=np.array([r["file"] for r in recs]), errors=json.dumps(errors))
    os.replace(tmp, chunk)
    lens = np.array([r["x0"].shape[1] for r in recs])
    manifest = {"complete": True, "source": "INCLUDE (ISL), OpenHands pose pickles (Zenodo 6674324)",
                "chunks": [chunk.name], "classes": classes, "n_sequences": len(recs),
                "n_train": int(sum(r["split"] == 0 for r in recs)), "n_val": int(sum(r["split"] == 1 for r in recs)),
                "split": "official", "split_note": "train_include.csv / test_include.csv (not signer-independent: "
                "INCLUDE has no signer ids)", "skipped_second_number": skipped, "n_missing_files": len(missing),
                "missing_examples": missing[:20], "errors": errors[:50], "n_errors": len(errors),
                "mirror": "none", "mirror_reason": "whole upper body in frame: the frame-count handedness rule fails; "
                "by wrist travel most clips are right-dominant and no session block has a left majority",
                "handedness": hand, "loader": LOADER, "include_fps": INCLUDE_FPS, "frame": [1920, 1080],
                "coordinates": "pickle x / vid_shape[0], y / vid_shape[1] (as scripts/train_include_sanity.py)",
                "max_frames": a.max_frames, "frames": {"median": float(np.median(lens)), "p95": float(np.percentile(lens, 95)),
                                                       "max": int(lens.max())},
                "prep_seconds": round(time.time() - t0, 1), "limit": a.limit}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    summary = (f"# INCLUDE preparation\n\n- {len(recs)} clips ({manifest['n_train']} train / {manifest['n_val']} test, "
               f"official split), {len(classes)} classes, {len(errors)} errors, {len(missing)} pickles missing\n"
               f"- frames median {np.median(lens):.0f}, p95 {np.percentile(lens, 95):.0f}\n"
               f"- handedness: frame rule left {hand['frame_rule_left_dominant_share']:.2f}, wrist-travel rule left "
               f"{hand['travel_rule_left_dominant_share']:.2f}, max session block {hand['max_block_left_travel_share']:.2f}"
               f" -> not mirrored\n- {time.time() - t0:.0f} s\n")
    (out / "summary.md").write_text(summary, encoding="utf-8")
    log(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
