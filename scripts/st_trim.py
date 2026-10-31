r"""Cut each Spreadthesign clip to its signing part (label-free), like the dictionary takes and Hassan's clips.

    .venv\Scripts\python -I scripts\st_trim.py [--qc data/qc/spreadthesign/trim.png]

Rule: rumooz_ml.hassan.active_range (wrist distance from the signer's rest pose, adaptive threshold, pick "span",
no padding: PAD_S = 0 brings the rest-frame share to the dictionary takes' level, 9.3% vs 11.5%, where Hassan's
0.15 s would leave 28%). A cut keeping under MIN_KEEP = 40% of the clip falls back to the whole clip (low signs,
whose hands stay near the rest pose: here, new). With the rest pose pooled over all clips of the same Spreadthesign signer (`signer` column), as
scripts/hassan_clips.py does for Hassan. Writes start_frame / end_frame (inclusive) into
configs/spreadthesign_select.csv and prints the share of "rest frames" (both wrists below the elbows) before and
after, against our dictionary take 1 (configs/st_dup_takes.csv). Uses no test data.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.dataset import load_npz  # noqa: E402
from rumooz_ml.hassan import active_range, rest_distance, rest_reference, wrist_rel  # noqa: E402

LM = ROOT / "data" / "landmarks"
SELECT = ROOT / "configs" / "spreadthesign_select.csv"
PAD_S = 0.0
MIN_KEEP = 0.4


def rest_share(lm: np.ndarray) -> float:
    """Share of frames with both wrists below their elbows (pose; frames without pose count as rest)."""
    wl, wr, el, er = lm[:, 15, 1], lm[:, 16, 1], lm[:, 13, 1], lm[:, 14, 1]
    with np.errstate(invalid="ignore"):
        up = (wl < el) | (wr < er)
    return float(1 - np.nan_to_num(up.astype(float)).mean()) if len(lm) else float("nan")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qc", default=None, help="write a QC figure (activity curve + chosen range per clip)")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(SELECT, encoding="utf-8")))
    fields = list(rows[0].keys()) + [k for k in ("start_frame", "end_frame") if k not in rows[0]]
    clips = {r["word_id"]: load_npz(LM / r["npz_path"]) for r in rows if r["npz_path"]}
    fps = {w: float(d["meta"].get("fps") or 25.0) for w, d in clips.items()}
    refs = {}
    for s in sorted({r["signer"] for r in rows if r["npz_path"]}):
        refs[s] = rest_reference([wrist_rel(clips[r["word_id"]]["lm"], fps[r["word_id"]]) for r in rows
                                  if r["npz_path"] and r["signer"] == s])
    before, after, cut, qc = [], [], [], []
    for r in rows:
        if not r["npz_path"]:
            r["start_frame"] = r["end_frame"] = ""
            continue
        lm = clips[r["word_id"]]["lm"].astype(np.float32)
        s, e, method, n = active_range(lm, fps[r["word_id"]], rest_ref=refs[r["signer"]], pick="span", pad_s=PAD_S)
        if (e - s + 1) < MIN_KEEP * len(lm):
            s, e, method = 0, len(lm) - 1, "whole_fallback"
        r["start_frame"], r["end_frame"] = s, e
        before.append(rest_share(lm))
        after.append(rest_share(lm[s:e + 1]))
        cut.append((len(lm), e - s + 1, method))
        qc.append((r["english_label"], rest_distance(lm, fps[r["word_id"]], refs[r["signer"]]), s, e))
    with open(SELECT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    dict_share = []
    for r in csv.DictReader(open(ROOT / "configs" / "st_dup_takes.csv", encoding="utf-8")):
        lm = load_npz(LM / r["npz_path"])["lm"].astype(np.float32)
        dict_share.append(rest_share(lm[int(r["start_frame"]):int(r["end_frame"]) + 1]))
    print(f"clips: {len(cut)}; methods: { {m: sum(c[2] == m for c in cut) for m in {c[2] for c in cut}} }")
    print(f"frames kept: median {np.median([c[1] / c[0] for c in cut]):.0%} (min {min(c[1] / c[0] for c in cut):.0%}); "
          f"kept length median {np.median([c[1] for c in cut]):.0f} frames (min {min(c[1] for c in cut)})")
    print(f"rest-frame share: ST whole {np.mean(before):.1%} -> ST cut {np.mean(after):.1%}; "
          f"dictionary take 1 {np.mean(dict_share):.1%}")
    if a.qc:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(qc)
        cols = 10
        fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(20, 2 * ((n + cols - 1) // cols)))
        for ax, (lab, d, s, e) in zip(axs.flat, qc):
            ax.plot(d, lw=1)
            ax.axvspan(s, e, color="tab:green", alpha=0.25)
            ax.set_title(lab, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        fig.tight_layout()
        Path(a.qc).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.qc, dpi=70)
        print(f"QC figure: {a.qc}")


if __name__ == "__main__":
    main()
