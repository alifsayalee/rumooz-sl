"""Input statistics after the shared pipeline: GISLR (pretraining) vs PSL takes (training) vs HFAD / Hassan (test).

    .venv\\Scripts\\python scripts\\analysis\\m4_inputs.py

All numbers are computed on the normalised (2, T, 27) tensors the networks see (OpenHands 27 points, shoulder-centred,
scaled by the shoulder width, missing points at (-3.78, -2.94)):
  GISLR   the 950-sequence probe chunk prepared on Kaggle by scripts/asl_prep.py (random 1% of all 94,477), with
          the per-signer mirror decision of the real pretraining (results/kaggle_rumooz-m4-asl-pretrain/.../data_report.json)
  PSL     the 200 dictionary takes, HFAD the 100 test clips (packaged landmarks, M3 / M4 loader)
  Hassan  the 41 clips (data/landmarks/hassan, same loader)
Checks the 3:4 portrait choice (eye-to-shoulder height in shoulder widths should match across sources), the
handedness canonicalisation (dominant = right-hand block), hand missingness, clip length and how low the hands go.
Output: results/analysis_review_m4m5/inputs.md + inputs.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rumooz_ml import dataset as ds  # noqa: E402
from rumooz_ml import extra_tests as xt  # noqa: E402

OUT = ROOT / "results/analysis_review_m4m5"
SPOT = (-3.78, -2.94)


def clip_stats(x: np.ndarray) -> dict:
    """x (2, T, 27) normalised."""
    miss = (np.abs(x[0] - SPOT[0]) < 1e-2) & (np.abs(x[1] - SPOT[1]) < 1e-2)  # GISLR chunks are float16
    lh_m = miss[:, 7:17].all(1)
    rh_m = miss[:, 17:27].all(1)
    eyes_ok = ~miss[:, 1] & ~miss[:, 2]
    eye_h = (x[1, :, 3:5].mean(1) - x[1, :, 1:3].mean(1))[eyes_ok]
    # lowest present hand point per frame (y grows downwards)
    hy = np.where(miss[:, 7:27], np.nan, x[1, :, 7:27])
    low = np.nanmax(hy, axis=1) if (~miss[:, 7:27]).any() else np.array([np.nan])
    # dominant hand by motion of the hand wrists (27-pt 7 = left wrist, 17 = right wrist)
    def path(i):
        p = np.where(miss[:, i][:, None], np.nan, x[:, :, i].T)
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        return float(np.nansum(d))
    return {"T": x.shape[1], "lh_missing": float(lh_m.mean()), "rh_missing": float(rh_m.mean()),
            "both_missing": float((lh_m & rh_m).mean()), "eye_height": float(np.median(eye_h)) if len(eye_h) else np.nan,
            "low_hand_y": float(np.nanmedian(low)) if np.isfinite(low).any() else np.nan,
            "right_dominant": float(path(17) >= path(7)) if (path(17) + path(7)) > 0 else np.nan,
            "start_no_hand": float((lh_m & rh_m)[:3].all())}


def summarize(name: str, xs: list[np.ndarray]) -> dict:
    st = [clip_stats(np.asarray(x, dtype=np.float32)) for x in xs]
    g = lambda k: np.array([s[k] for s in st], float)  # noqa: E731
    return {"source": name, "n": len(st), "frames_median": float(np.median(g("T"))),
            "frames_iqr": f"{np.percentile(g('T'), 25):.0f}-{np.percentile(g('T'), 75):.0f}",
            "right_hand_missing": float(np.nanmean(g("rh_missing"))), "left_hand_missing": float(np.nanmean(g("lh_missing"))),
            "both_missing": float(np.nanmean(g("both_missing"))), "eye_to_shoulder_height": float(np.nanmedian(g("eye_height"))),
            "lowest_hand_point_y_median": float(np.nanmedian(g("low_hand_y"))),
            "right_dominant_share": float(np.nanmean(g("right_dominant"))), "clips_starting_without_hands": float(np.nanmean(g("start_no_hand")))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads((ROOT / "results/kaggle_rumooz-m4-asl-pretrain/asl_pretrain/data_report.json").read_text(encoding="utf-8"))
    mirrored = {p for p, v in rep["signers"].items() if v["mirrored"]}
    with np.load(ROOT / "results/kaggle_rumooz-m4-asl-probe/asl_probe/asl_prep_chunk_000.npz", allow_pickle=False) as z:
        lens, pid, X0, X1 = z["lens"], z["pid"], z["X0"].astype(np.float32), z["X1"].astype(np.float32)
    offs = np.concatenate([[0], np.cumsum(lens)])
    g_raw, g_can = [], []
    for j in range(len(lens)):
        a = X0[offs[j]:offs[j + 1]].transpose(1, 0, 2)
        b = X1[offs[j]:offs[j + 1]].transpose(1, 0, 2)
        g_raw.append(a)
        g_can.append(b if str(pid[j]) in mirrored else a)
    cfg = ds.LoaderConfig(target_fps=25.0, max_gap_s=0.0, canvas_aspect=1.7777778, missing_xy=SPOT)
    pairs = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", ROOT / "kaggle_upload/rumooz-psl-landmarks")
    pool, test, _ = ds.build_examples(pairs, cfg, log=lambda *a: None)
    hs = xt.load_test_set({"name": "hassan", "pairs_csv": "configs/hassan_test_pairs.csv", "source": "hassan"}, ROOT,
                          ROOT / "data/landmarks", cfg, log=lambda *a: None)["examples"]
    rows = [summarize("GISLR as recorded (probe 950)", g_raw), summarize("GISLR canonicalised (as pretrained)", g_can),
            summarize("PSL dictionary takes (200)", [e.x.numpy() for e in pool]),
            summarize("HFAD test (100)", [e.x.numpy() for e in test]), summarize("Hassan test (41)", [e.x.numpy() for e in hs])]
    with open(OUT / "inputs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = ["# Network inputs after the shared pipeline (normalised 27 points; shoulder widths)", "",
         "Generated by `scripts/analysis/m4_inputs.py`. Missing = at the fixed spot. 'eye-to-shoulder height' checks the "
         "GISLR 3:4 portrait choice (a wrong frame shape would stretch it). 'lowest hand point' = median over clips of the "
         "median over frames of the lowest detected hand point (y grows downwards; how low the hands are while visible). "
         "'right-dominant' = right wrist travels further than the left.", "",
         "| source | n | frames median (IQR) | right hand missing | left hand missing | both missing | eye-to-shoulder height | "
         "lowest hand point y | right-dominant | clips starting with no hand |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['source']} | {r['n']} | {r['frames_median']:.0f} ({r['frames_iqr']}) | {r['right_hand_missing']:.2f} | "
                 f"{r['left_hand_missing']:.2f} | {r['both_missing']:.2f} | {r['eye_to_shoulder_height']:.2f} | "
                 f"{r['lowest_hand_point_y_median']:.2f} | {r['right_dominant_share']:.2f} | {r['clips_starting_without_hands']:.2f} |")
    (OUT / "inputs.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
