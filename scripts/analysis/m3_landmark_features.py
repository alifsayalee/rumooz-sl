"""Per-word landmark features of the PSL training takes and the HFAD test clip (read-only).

    .venv\\Scripts\\python scripts\\analysis\\m3_landmark_features.py

Reads the packaged landmark files that the Kaggle runs used (kaggle_upload/rumooz-psl-landmarks; same body/hand
rows as data/landmarks, face rows NaN'd) and the repo's splitter, and writes results/analysis_m3/word_features.csv:

  psl_w/h/fps, psl_split_method, psl_take_diff, psl_duplicate_take, psl_frames_take1/2,
  psl_lh / psl_rh        fraction of take frames with the left / right hand detected (mean of the two takes)
  psl_two_hand_motion    left-hand path length / right-hand path length (both wrists from the pose, in shoulder
                         widths; ~0 = one-handed, ~1 = both hands move equally)
  psl_dom                which hand moves more (R / L)
  psl_shoulder_w         shoulder width as a fraction of the 16:9 canvas width (how big the signer is in frame)
  hfad_*                 the same for the HFAD clip, plus
  hfad_wrist_below       fraction of frames with at least one pose wrist below the bottom edge (y > 1): hands
                         out of the picture
  hfad_no_hand           fraction of frames with neither hand detected
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rumooz_ml import dataset as ds  # noqa: E402

LM = ROOT / "kaggle_upload/rumooz-psl-landmarks"
OUT = ROOT / "results/analysis_m3"
L_SH, R_SH, L_WR, R_WR = 11, 12, 15, 16


def path_len(xy: np.ndarray) -> float:
    """Sum of frame-to-frame displacements of one point (T, 2), NaN steps skipped."""
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return float(np.nansum(d))


def clip_features(lm: np.ndarray, w: int, h: int, s: int | None = None, e: int | None = None) -> dict:
    xy = ds.to_canvas(lm[:, :75, :2], w, h)  # 16:9-equivalent coordinates, like the loader
    raw_y = lm[:, :75, 1]
    s = 0 if s is None else s
    e = len(xy) - 1 if e is None else e
    xy, raw_y = xy[s:e + 1], raw_y[s:e + 1]
    lh, rh = ds.hand_rates(xy)
    sw = np.nanmedian(np.linalg.norm(xy[:, L_SH] - xy[:, R_SH], axis=1))
    lw = path_len(xy[:, L_WR]) / sw if sw > 0 else np.nan
    rw = path_len(xy[:, R_WR]) / sw if sw > 0 else np.nan
    lhand = ~np.isnan(xy[:, 33:54, 0]).all(1)
    rhand = ~np.isnan(xy[:, 54:75, 0]).all(1)
    below = (raw_y[:, [L_WR, R_WR]] > 1.0).any(1)
    return {"frames": len(xy), "lh": lh, "rh": rh, "shoulder_w": float(sw),
            "two_hand_motion": float(min(lw, rw) / max(lw, rw)) if max(lw, rw) > 0 else np.nan,
            "dom": "R" if rw >= lw else "L", "wrist_below": float(below.mean()),
            "no_hand": float((~lhand & ~rhand).mean())}


def main() -> None:
    pairs = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", LM)
    rows = []
    for r in pairs:
        segs, method, d = ds.dictionary_takes(Path(r["psl_npz"]))
        w, h, fps = ds.geometry(d["meta"], "psl_dictionary")
        diff = ds.take_difference(d["lm"], segs)
        takes = [clip_features(d["lm"], w, h, a, b) for a, b in segs]
        row = {"word_id": r["word_id"], "label": r["label"], "psl_w": w, "psl_h": h, "psl_fps": round(fps, 2),
               "psl_split_method": method, "psl_n_takes": len(segs), "psl_take_diff": round(diff, 5),
               "psl_duplicate_take": int(diff < ds.DUPLICATE_TAKE_TOL)}
        for i, t in enumerate(takes[:2], 1):
            row[f"psl_frames_take{i}"] = t["frames"]
        for k in ("lh", "rh", "shoulder_w", "two_hand_motion", "wrist_below", "no_hand"):
            row[f"psl_{k}"] = round(float(np.nanmean([t[k] for t in takes])), 4)
        row["psl_dom"] = takes[0]["dom"]
        dh = ds.load_npz(Path(r["hfad_npz"]))
        hw, hh, hfps = ds.geometry(dh["meta"], "hfad")
        f = clip_features(dh["lm"], hw, hh)
        row.update({"hfad_w": hw, "hfad_h": hh, "hfad_fps": hfps})
        for k, v in f.items():
            row[f"hfad_{k}"] = round(v, 4) if isinstance(v, float) else v
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "word_features.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    a = lambda k: np.array([float(x[k]) for x in rows])
    print(f"{len(rows)} words -> {OUT / 'word_features.csv'}")
    for k in ("lh", "rh", "shoulder_w", "two_hand_motion", "wrist_below", "no_hand"):
        print(f"  {k:16s} PSL mean {np.nanmean(a('psl_' + k)):.3f}   HFAD mean {np.nanmean(a('hfad_' + k)):.3f}")
    print("  PSL geometry:", sorted({(x['psl_w'], x['psl_h'], x['psl_fps']) for x in rows}))
    print("  split methods:", {m: [x['word_id'] for x in rows if x['psl_split_method'] == m] for m in ('midpoint', 'dip')})
    print("  dominant hand PSL/HFAD:", {k: sum(1 for x in rows if (x['psl_dom'], x['hfad_dom']) == k)
                                        for k in [("R", "R"), ("R", "L"), ("L", "R"), ("L", "L")]})


if __name__ == "__main__":
    main()
