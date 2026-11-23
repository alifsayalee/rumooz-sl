r"""By-eye check of the pose repair (plan docs/ml/HFAD_REP12_PLAN.md section 9a, section 9 item 10): one picture per
clip with the original points and the repaired points. Stick figures only (no video, no face mesh).

Top row: x of the two shoulders and of the two hand wrists over time, original and repaired (bad frames shaded).
Rows 2 and 3: stick figures at 7 frames around the clip's longest bad run, original above, repaired below.
Left side of the signer = orange, right side = blue.

Writes PNG files under data/qc/hfad_rep12/<person>_<angle>/repair/ (git-ignored; never commit them).

usage: .venv\Scripts\python -I scripts\analysis\rep12_repair_sheets.py --signer person255 --angle front --gloss chaudhary wait dog
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import rep12_glitch_sets as gs  # noqa: E402
import rep12_swap_check as sc  # noqa: E402

L, R = "#e08a1e", "#1f77b4"
POSE_EDGES = [(11, 12, "k"), (11, 13, L), (13, 15, L), (12, 14, R), (14, 16, R), (0, 11, "0.6"), (0, 12, "0.6")]
HAND_TIPS = [0, 4, 8, 12, 16, 20]


def figure(ax, px, t, title):
    for a, b, c in POSE_EDGES:
        if np.isfinite(px[t, a, 0]) and np.isfinite(px[t, b, 0]):
            ax.plot(px[t, [a, b], 0], px[t, [a, b], 1], color=c, lw=2)
    ax.scatter(px[t, 11, 0], px[t, 11, 1], color=L, s=30, zorder=3)
    ax.scatter(px[t, 12, 0], px[t, 12, 1], color=R, s=30, zorder=3)
    for off, c in ((33, L), (54, R)):
        h = px[t, off:off + 21]
        if np.isfinite(h[0, 0]):
            ax.scatter(h[HAND_TIPS, 0], h[HAND_TIPS, 1], color=c, s=8, zorder=3)
            for tip in HAND_TIPS[1:]:
                ax.plot(h[[0, tip], 0], h[[0, tip], 1], color=c, lw=0.8)
    ax.set_title(title, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True)
    ap.add_argument("--angle", default="front")
    ap.add_argument("--gloss", nargs="+", required=True)
    a = ap.parse_args()
    tag = f"{a.signer}_{a.angle}"
    out = ROOT / "data" / "qc" / "hfad_rep12" / tag / "repair"
    out.mkdir(parents=True, exist_ok=True)
    for g in a.gloss:
        name = f"pk-hfad-1_{g}.npz"
        lm0, meta = gs.load(gs.LM / "hfad_rep" / tag / name)
        lm1, _ = gs.load(gs.LM / "hfad_rep_fixed" / tag / name)
        w, h = float(meta["width"]), float(meta["height"])
        _, glitch, swapped, _ = sc.masks(lm0, w, h)
        bad = glitch | swapped
        runs = gs.runs(bad)
        px0, px1 = lm0[:, :75, :2] * np.array([w, h]), lm1[:, :75, :2] * np.array([w, h])
        fig = plt.figure(figsize=(15, 9))
        gsp = fig.add_gridspec(3, 7, height_ratios=[1.1, 1.4, 1.4])
        ax = fig.add_subplot(gsp[0, :])
        for (s, e) in runs:
            ax.axvspan(s - 0.5, e + 0.5, color="0.85")
        for idx, c, lab in ((11, L, "left shoulder"), (12, R, "right shoulder"), (33, L, "left hand"), (54, R, "right hand")):
            ls = "-" if idx < 33 else ":"
            ax.plot(px0[:, idx, 0], color=c, ls=ls, lw=1, alpha=0.45)
            ax.plot(px1[:, idx, 0], color=c, ls=ls, lw=1.8, label=lab + " (repaired, thick)")
        ax.set_title(f"{tag} / {g}: x position over time. Thin = original, thick = repaired, grey = bad frames "
                     f"({int(bad.sum())} of {len(bad)}: {int(glitch.sum())} collapsed, {int(swapped.sum())} swapped)",
                     fontsize=10)
        ax.set_xlabel("frame")
        ax.legend(fontsize=7, ncol=4, loc="upper right")
        s, e = max(runs, key=lambda r: r[1] - r[0]) if runs else (0, 0)
        pick = sorted(set(np.clip(np.linspace(s - 2, e + 2, 7).round().astype(int), 0, len(bad) - 1).tolist()))
        lo = np.nanmin(px1[:, :, :], axis=(0, 1))
        hi = np.nanmax(px1[:, :, :], axis=(0, 1))
        for j, t in enumerate(pick):
            for row, px, lab in ((1, px0, "original"), (2, px1, "repaired")):
                axx = fig.add_subplot(gsp[row, j])
                figure(axx, px, t, f"{lab} f{t}" + (" BAD" if bad[t] else ""))
                axx.set_xlim(lo[0] - 40, hi[0] + 40)
                axx.set_ylim(hi[1] + 40, lo[1] - 40)
        fig.tight_layout()
        fig.savefig(out / f"repair_{g}.png", dpi=80)
        plt.close(fig)
        print("wrote", out / f"repair_{g}.png", "bad runs", runs)


if __name__ == "__main__":
    main()
