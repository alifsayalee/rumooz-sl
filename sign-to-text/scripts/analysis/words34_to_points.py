r"""Trial: turn the csv files of the 34-signer word set into point files of our common layout.

Source: data/raw/psl_words_34signers/repo/Data/word_model_data/<word>/<Person_xxx>/sample_NN_original.csv
(130 columns: x and y of body points 0..22 and of both hands; already centred and scaled by its authors).

What this does, and what it ASSUMES (nothing here is stated by the source):
  - a hand or body point whose x and y are both exactly 0 in a frame is taken as "not found" (NaN);
  - the picture is taken as portrait 9:16 (meta width 720, height 1280): the nose-to-shoulder height over the
    shoulder width is 0.354 in these files and 0.59 to 0.60 in ours, which fits x and y in raw picture units
    of a 9:16 picture (0.354 / 0.5625 = 0.63);
  - they are shifted and scaled, the same way for every file, into the 0..1 picture so that our missing rule
    (outside the picture = missing) does not fire; our features re-centre and re-scale on the shoulders anyway;
  - the frame rate is taken as --fps (default 30).

    .venv\Scripts\python -I scripts\analysis\words34_to_points.py <word_model_data> <out dir> [--fps 30] [--check]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import LHAND, N_LANDMARKS, RHAND  # noqa: E402
from rumooz_ml.landmarks_io import save_clip_v2  # noqa: E402

SCALE, SHIFT = 0.25, 0.5        # same for every file: picture = SHIFT + SCALE * source


def read_csv(path: Path) -> np.ndarray:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    arr = np.array([[float(v) if v not in ("", "nan", "NaN") else np.nan for v in r] for r in rows[1:]],
                   dtype=np.float64)
    lm = np.full((len(arr), N_LANDMARKS, 3), np.nan, dtype=np.float32)
    if len(hdr) != 130 or not hdr[46].startswith("right_hand_0") or not hdr[88].startswith("left_hand_0"):
        raise ValueError(f"unexpected header in {path}")
    # Read by POSITION, not by header name. The authors' script (Model/WordsTraining/XY_seq_AugmentedExtraction.py)
    # collects the body points in ascending landmark order 0..22 but names the columns in another order
    # (0..13, 15, 17, 19, 21, 14, 16, 18, 20, 22), so the names after pose_13 are wrong. It takes the hands from
    # MediaPipe Hands, whose "Right" / "Left" label assumes a mirrored picture: the block named right_hand lies at
    # the signer's LEFT wrist (body point 15) and the block named left_hand at the RIGHT wrist (16). Checked on
    # the files: with this reading the hand wrists sit on the body wrists.
    for name, first_col, base, n in (("pose", 0, 0, 23), ("named_right", 46, LHAND.start, 21),
                                     ("named_left", 88, RHAND.start, 21)):
        for j in range(n):
            x, y = arr[:, first_col + 2 * j], arr[:, first_col + 2 * j + 1]
            gone = (x == 0) & (y == 0) | np.isnan(x) | np.isnan(y)
            lm[:, base + j, 0] = np.where(gone, np.nan, x)
            lm[:, base + j, 1] = np.where(gone, np.nan, y)
            lm[:, base + j, 2] = np.where(gone, np.nan, 0.0)
    return lm


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    fps = float(sys.argv[sys.argv.index("--fps") + 1]) if "--fps" in sys.argv else 30.0
    files = sorted(src.rglob("*_original.csv"))
    if "--check" in sys.argv:
        files = files[::60]
    lo, hi, ratios, n_out = [], [], [], 0
    for k, f in enumerate(files):
        word, person = f.parts[-3], f.parts[-2]
        lm = read_csv(f)
        xy = lm[:, :75, :2]
        lo.append(np.nanmin(xy))
        hi.append(np.nanmax(xy))
        ls, rs, nose = lm[:, 11, :2], lm[:, 12, :2], lm[:, 0, :2]
        sw = np.nanmedian(np.linalg.norm(ls - rs, axis=-1))
        up = np.nanmedian(((ls + rs) / 2 - nose)[:, 1])
        ratios.append((sw, up / sw))
        if "--check" in sys.argv:
            continue
        pic = lm.copy()
        pic[..., :2] = SHIFT + SCALE * pic[..., :2]
        n_out += int(((pic[:, :75, :2] < 0) | (pic[:, :75, :2] > 1)).any())
        meta = {"source": "psl_words_34signers", "source_file": "/".join(f.parts[-3:]), "word": word,
                "signer_id": f"w34_{person}", "fps": fps, "width": 720, "height": 1280, "n_frames": len(lm),
                "layout": "pose33|lhand21|rhand21|face468, NaN=missing; only pose 0..22 and hands are filled",
                "note": "converted from the authors' centred csv; fps and isotropy are assumptions"}
        dst = out / word / f"{person}_{f.stem.replace('_original', '')}.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        save_clip_v2(dst, pic, meta)
        if k % 500 == 0:
            print(k, "of", len(files), flush=True)
    r = np.array(ratios)
    print(f"files {len(files)} | value range {min(lo):.3f} .. {max(hi):.3f} | shoulder width median {np.median(r[:, 0]):.3f} "
          f"(5%..95%: {np.percentile(r[:, 0], 5):.3f}..{np.percentile(r[:, 0], 95):.3f}) | "
          f"(shoulder mid - nose) / shoulder width median {np.median(r[:, 1]):.3f} "
          f"(5%..95%: {np.percentile(r[:, 1], 5):.3f}..{np.percentile(r[:, 1], 95):.3f}) | files with a point outside 0..1: {n_out}")
    print(json.dumps({"scale": SCALE, "shift": SHIFT, "fps": fps}))


if __name__ == "__main__":
    main()
