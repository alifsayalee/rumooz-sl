r"""Same-sign review sheets for person205 against our TRAINING form (PSL dictionary take 1) of each of the 100 words,
with the existing HFAD clip for reference. Pictures only, plus path distances as a second opinion. No model.

    .venv\Scripts\python -I scripts\analysis\hfad_rep_identity_review_sheets.py

Per word, 3 rows drawn the same way (pixel coordinates, upper body cropped around the shoulders):
  dictionary take 1 (frame range from configs/st_dup_takes.csv), person205 (active part of the whole clip),
  HFAD (active part of the whole clip); 6 frames evenly spaced over the active part + a zoom on the dominant hand
  at the middle active frame. "Active" = frames where a pose wrist is higher than 1.1 shoulder widths below the
  shoulder line (pixels); whole clip if none.
Distances (framing-matched path measure of hfad_rep_identity_signs.py; same 1.596 cut):
  person205 vs dictionary take 1, HFAD vs dictionary take 1, person205 vs HFAD.
Writes data/qc/hfad_rep/identity/review/review_<nn>.png (4 words each) and
results/analysis_hfad_rep/identity/review_distances.csv.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import hfad_rep_identity_signs as hs  # noqa: E402
import signer_variation as sv  # noqa: E402
from rumooz_ml import dataset as ds  # noqa: E402

LM = ROOT / "data" / "landmarks"
OUT = ROOT / "results" / "analysis_hfad_rep" / "identity"
QC = ROOT / "data" / "qc" / "hfad_rep" / "identity" / "review"
THR = 1.596   # framing cut used in hfad_rep_identity_signs.py (5th pct of HFAD frame bottom - 0.1)
POSE_EDGES = hs.POSE_EDGES
HAND_EDGES = hs.HAND_EDGES


def active_range(p):
    sh_y = np.nanmedian((p[:, 11, 1] + p[:, 12, 1]) / 2)
    sw = np.nanmedian(np.linalg.norm(p[:, 11] - p[:, 12], axis=1))
    wy = np.nanmin(p[:, [15, 16], 1], axis=1)
    act = np.where(wy < sh_y + 1.1 * sw)[0]
    return (int(act[0]), int(act[-1])) if len(act) >= 3 else (0, len(p) - 1)


def dominant(p, lm, s, e):
    trav = []
    for i in (15, 16):
        q = p[s:e + 1, i]
        q = q[np.isfinite(q).all(1)]
        trav.append(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() if len(q) > 1 else 0)
    return (slice(33, 54), 15) if trav[0] > trav[1] else (slice(54, 75), 16)


def draw_body(ax, q):
    for a, b in POSE_EDGES:
        ax.plot([q[a, 0], q[b, 0]], [q[a, 1], q[b, 1]], color="0.4", lw=1.0)
    for sl, col in ((slice(33, 54), "tab:orange"), (slice(54, 75), "tab:cyan")):
        h = q[sl]
        if np.isfinite(h).all():
            for a, b in HAND_EDGES:
                ax.plot([h[a, 0], h[b, 0]], [h[a, 1], h[b, 1]], color=col, lw=0.9)
    ax.scatter(q[[0, 11, 12, 13, 14, 15, 16], 0], q[[0, 11, 12, 13, 14, 15, 16], 1], s=4, color="k")


def row(axes, lm, meta, rng, tag, label, n=6):
    p = lm[:, :75, :2] * np.array([meta["width"], meta["height"]], dtype=np.float32)
    s, e = rng if rng else (0, len(p) - 1)
    a0, a1 = active_range(p[s:e + 1])
    a0, a1 = s + a0, s + a1
    idx = np.linspace(a0, a1, n).round().astype(int)
    sh = np.nanmedian(p[s:e + 1, [11, 12]], axis=(0, 1))
    sw = np.nanmedian(np.linalg.norm(p[s:e + 1, 11] - p[s:e + 1, 12], axis=1))
    for k, t in enumerate(idx):
        ax = axes[k]
        draw_body(ax, p[t])
        ax.set_xlim(sh[0] - 1.8 * sw, sh[0] + 1.8 * sw)
        ax.set_ylim(sh[1] + 2.0 * sw, sh[1] - 1.6 * sw)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"f{t - s}", fontsize=5, pad=1)
        if k == 0:
            ax.set_ylabel(f"{label}\n{tag}", fontsize=6)
    # zoom on the dominant hand near the middle of the active part
    sl, _ = dominant(p, lm, a0, a1)
    ax = axes[n]
    ax.set_xticks([]); ax.set_yticks([])
    ok = [t for t in range(a0, a1 + 1) if np.isfinite(p[t, sl]).all()]
    if ok:
        t = ok[len(ok) // 2]
        draw_body(ax, p[t])
        c = p[t, sl].mean(0)
        r = 0.45 * sw
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] + r, c[1] - r)
        ax.set_aspect("equal")
        ax.set_title(f"hand f{t - s}", fontsize=5, pad=1)
    else:
        ax.set_title("no hand", fontsize=5, pad=1)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    QC.mkdir(parents=True, exist_ok=True)
    pairs = list(csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8")))
    takes = {r["word_id"]: r for r in csv.DictReader(open(ROOT / "configs/st_dup_takes.csv", encoding="utf-8"))}
    dist_rows = []
    words = [r for r in pairs if r["word_id"] in takes]
    print("words with take ranges", len(words), flush=True)
    for s in range(0, len(words), 4):
        part = words[s:s + 4]
        fig, axes = plt.subplots(3 * len(part), 7, figsize=(7 * 1.55, 3 * len(part) * 1.62))
        axes = np.atleast_2d(axes)
        for i, r in enumerate(part):
            w, g = r["word_id"], r["hfad_gloss"]
            t = takes[w]
            dn = LM / t["npz_path"]
            pn = LM / "hfad_rep/person205_front" / f"pk-hfad-1_{g}.npz"
            hn = LM / "hfad" / f"pk-hfad-1_{g}.npz"
            label = f"{w} {r['english_label']}"
            recs = {}
            for j, (path, rng, tag) in enumerate(((dn, (int(t["start_frame"]), int(t["end_frame"])), "dict take1"),
                                                  (pn, None, "person205"), (hn, None, "HFAD"))):
                d = ds.load_npz(path)
                row(axes[3 * i + j], d["lm"], d["meta"], rng, tag, label)
                src = "psl_dictionary" if j == 0 else "hfad"
                ww, hh, fps = ds.geometry(d["meta"], src)
                st, en = rng if rng else (None, None)
                rec = hs.clip_record(hs.prep(d["lm"], fps, ww, hh, d["t_ms"], st, en))
                hs.add_matched(rec, THR)
                recs[tag] = rec
                del d
            def dist(a, b):
                A, B = recs[a]["stm"], recs[b]["stm"]
                return round(float(sv.dtw_batch(A["path"][None], B["path"][None])[0]), 3) if A and B else ""
            dist_rows.append({"word_id": w, "english_label": r["english_label"], "hfad_gloss": g,
                              "path_p205_vs_dict_take1": dist("person205", "dict take1"),
                              "path_hfad_vs_dict_take1": dist("HFAD", "dict take1"),
                              "path_p205_vs_hfad": dist("person205", "HFAD"), "sheet": s // 4 + 1})
        fig.suptitle("rows per word: dictionary take 1 / person205 / HFAD. orange = signer's LEFT hand, cyan = RIGHT "
                     "(MediaPipe labels). last column = zoom on the dominant hand", fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.99))
        fig.savefig(QC / f"review_{s // 4 + 1:02d}.png", dpi=92)
        plt.close(fig)
        print("sheet", s // 4 + 1, flush=True)
    with open(OUT / "review_distances.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(dist_rows[0]))
        wr.writeheader()
        wr.writerows(dist_rows)


if __name__ == "__main__":
    main()
