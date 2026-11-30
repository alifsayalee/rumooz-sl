r"""Eyeball QC and descriptive point statistics for an HFAD replication set (no model, no scores).

    .venv\Scripts\python -I scripts\analysis\hfad_rep_qc.py --rep data\landmarks\hfad_rep\person205_front

Writes to data/qc/hfad_rep/<set>/ (git-ignored pictures):
  sheet_<n>.png   for some of our 100 words: the replication signer (top) and our existing HFAD
                  clip of the same gloss (bottom), 6 evenly spaced frames each, drawn in pixels
  stats.json      body proportions, dominant hand, missing-hand share, jitter; for the
                  replication set and for our existing HFAD clips of the same glosses
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rumooz_ml.landmarks import LHAND, RHAND  # noqa: E402

POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]


def load(path):
    with np.load(path, allow_pickle=False) as z:
        lm = z["lm"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
    return lm, meta


def px(lm, meta):
    out = lm[..., :2].copy()
    out[..., 0] *= meta["width"]
    out[..., 1] *= meta["height"]
    return out


def clip_stats(lm, meta):
    p = px(lm, meta)
    ls, rs, lh, rh = p[:, 11], p[:, 12], p[:, 23], p[:, 24]
    sw = np.nanmedian(np.linalg.norm(ls - rs, axis=1))
    torso = np.nanmedian(np.linalg.norm((ls + rs) / 2 - (lh + rh) / 2, axis=1))
    neck = np.nanmedian(np.linalg.norm((ls + rs) / 2 - p[:, 0], axis=1))
    lw, rw = p[:, 15] / sw, p[:, 16] / sw
    ltrav = np.nansum(np.linalg.norm(np.diff(lw, axis=0), axis=1))
    rtrav = np.nansum(np.linalg.norm(np.diff(rw, axis=0), axis=1))
    lmiss = float(np.isnan(lm[:, LHAND, 0]).all(axis=1).mean())
    rmiss = float(np.isnan(lm[:, RHAND, 0]).all(axis=1).mean())
    tips = p[:, RHAND][:, [4, 8, 12, 16, 20]] / sw  # right-hand fingertips
    acc = np.diff(tips, n=2, axis=0)
    jitter = float(np.nanmedian(np.linalg.norm(acc, axis=-1))) if len(tips) > 2 and np.isfinite(acc).any() else float("nan")
    return {"sw_over_torso": float(sw / torso), "sw_over_neck": float(sw / neck),
            "sw_over_width": float(sw / meta["width"]), "left_travel_share": float(ltrav / (ltrav + rtrav + 1e-9)),
            "left_missing": lmiss, "right_missing": rmiss, "right_tip_jitter": jitter,
            "elbow_y_r": float(np.nanmedian((p[:, 14, 1] - (ls[:, 1] + rs[:, 1]) / 2) / sw)),
            "n_frames": int(len(lm)), "fps": float(meta.get("fps", float("nan")))}


def summary(rows):
    keys = [k for k in rows[0] if k != "gloss"]
    return {k: round(float(np.nanmedian([r[k] for r in rows])), 4) for k in keys} | {"n_clips": len(rows)}


def draw(ax, p, lm_ok):
    for a, b in POSE_EDGES:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color="0.35", lw=1.2)
    for sl, col in ((LHAND, "tab:orange"), (RHAND, "tab:cyan")):
        h = p[sl]
        if np.isfinite(h).all():
            for a, b in HAND_EDGES:
                ax.plot([h[a, 0], h[b, 0]], [h[a, 1], h[b, 1]], color=col, lw=1.0)
    ax.scatter(p[[0, 11, 12, 13, 14, 15, 16], 0], p[[0, 11, 12, 13, 14, 15, 16], 1], s=6, color="k")


def sheet(pairs, out, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2 * len(pairs), n, figsize=(n * 1.5, len(pairs) * 4.4))
    for i, (gloss, new, old) in enumerate(pairs):
        for j, (path, tag) in enumerate(((new, "replication"), (old, "existing HFAD"))):
            lm, meta = load(path)
            p = px(lm, meta)
            idx = np.linspace(0, len(lm) - 1, n + 2).round().astype(int)[1:-1]
            for k, t in enumerate(idx):
                ax = axes[2 * i + j, k]
                draw(ax, p[t], lm[t])
                # show the upper body only: from above the head to the hips, in this clip's pixels
                sh = np.nanmedian(p[:, [11, 12]], axis=(0, 1))
                sw = np.nanmedian(np.linalg.norm(p[:, 11] - p[:, 12], axis=1))
                ax.set_xlim(sh[0] - 1.8 * sw, sh[0] + 1.8 * sw)
                ax.set_ylim(sh[1] + 2.6 * sw, sh[1] - 1.6 * sw)
                ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                if k == 0:
                    ax.set_ylabel(f"{gloss}\n{tag}", fontsize=7)
                ax.set_title(f"f{t}", fontsize=6)
    fig.suptitle("orange = signer's LEFT hand, cyan = RIGHT hand (MediaPipe labels)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True)
    ap.add_argument("--old", default=str(ROOT / "data" / "landmarks" / "hfad"))
    ap.add_argument("--sheets", type=int, default=3, help="number of sheets, 4 words each")
    args = ap.parse_args()
    rep, old = Path(args.rep), Path(args.old)
    out = ROOT / "data" / "qc" / "hfad_rep" / rep.name
    out.mkdir(parents=True, exist_ok=True)

    pairs100 = list(csv.DictReader(open(ROOT / "configs" / "test_pairs_100.csv", encoding="utf-8")))
    glosses = [r["hfad_gloss"] for r in pairs100 if r["hfad_gloss"]]
    have = [(g, rep / f"pk-hfad-1_{g}.npz", old / f"pk-hfad-1_{g}.npz") for g in glosses]
    missing_new = [g for g, n, _ in have if not n.exists()]
    missing_old = [g for g, _, o in have if not o.exists()]
    both = [(g, n, o) for g, n, o in have if n.exists() and o.exists()]

    new_rows, old_rows = [], []
    for g, n, o in both:
        new_rows.append({"gloss": g, **clip_stats(*load(n))})
        old_rows.append({"gloss": g, **clip_stats(*load(o))})
    all_rows = [{"gloss": p.stem, **clip_stats(*load(p))} for p in sorted(rep.glob("*.npz"))]
    res = {"our_100_words_with_gloss": len(glosses), "found_in_replication": len(glosses) - len(missing_new),
           "missing_in_replication": missing_new, "missing_in_existing_hfad": missing_old,
           "replication_on_our_words": summary(new_rows), "existing_hfad_on_our_words": summary(old_rows),
           "replication_all_clips": summary(all_rows),
           "left_dominant_clips_replication": int(sum(r["left_travel_share"] > 0.5 for r in all_rows)),
           "left_dominant_clips_existing_on_our_words": int(sum(r["left_travel_share"] > 0.5 for r in old_rows))}
    (out / "stats.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    step = max(1, len(both) // (4 * args.sheets))
    chosen = both[::step][:4 * args.sheets]
    for s in range(args.sheets):
        part = chosen[4 * s:4 * s + 4]
        if part:
            sheet(part, out / f"sheet_{s + 1}.png")
    print("sheets in", out)


if __name__ == "__main__":
    main()
