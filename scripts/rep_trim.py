r"""Cut each person205 training clip to its signing part (label-free), with the Spreadthesign rule
(docs/ml/HFAD_REP_PLAN.md §5; docs/ml/SPREADTHESIGN_FT_PLAN.md §2).

    .venv\Scripts\python -I scripts\rep_trim.py [--qc data/qc/hfad_rep/trim]

Rule (imported, not copied): rumooz_ml.hassan.active_range with the rest pose pooled over the signer (the 100 person205
clips of our words; rest_reference over their wrist_rel, as scripts/st_trim.py pools per Spreadthesign signer),
pick "span", no padding (st_trim.PAD_S = 0), and a cut keeping under 40% of the clip (st_trim.MIN_KEEP) falls back
to the whole clip. Plan §5: the points are first put on the pixel grid (x * width, y * height; person205's video
is upright 1080 x 1920), because the rule measures wrist travel in units of a mostly horizontal shoulder width, so
in image-normalised units vertical travel would weigh only 1080 / 1920 of horizontal travel. The cut is used by the
training lists and by the descriptive test set p205_cut; the test set p205 stays whole, like hfad.

Writes configs/rep_select.csv: one row per our word (configs/test_pairs_100.csv order) with the person205 file,
start_frame / end_frame (inclusive), the method, the share of frames kept, the rest-frame share (st_trim.rest_share:
both wrists below the elbows) of the whole and the cut clip, `same_sign` (the Stage 0 flag against the dictionary,
`flag_vs_dictionary` of results/analysis_hfad_rep/identity/p205_same_sign.csv: same / variant / different; the script
stops if a word has none) and `hands` (plan §6: "two" if, in the
word's LEGACY dictionary take 1 (configs/st_dup_takes.csv), the less-moving pose wrist travels at least half as far as
the more-moving one, path length in shoulder widths on the pixel grid; else "one"; the two path lengths are written
as dict_path_left / dict_path_right). Prints the shares next to our dictionary
take 1 (configs/st_dup_takes.csv), computed the same way as the Spreadthesign plan's 11.5%. Uses no test data and no
model.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rep_common as rc  # noqa: E402
from rumooz_ml.dataset import load_npz  # noqa: E402
from rumooz_ml.hassan import active_range, adaptive_threshold, rest_distance, rest_reference, wrist_rel  # noqa: E402

_spec = importlib.util.spec_from_file_location("st_trim", ROOT / "scripts" / "st_trim.py")
st_trim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st_trim)
rest_share, PAD_S = st_trim.rest_share, st_trim.PAD_S
assert st_trim.MIN_KEEP == rc.MIN_KEEP and PAD_S == 0.0

FIELDS = ["word_id", "english_label", "hfad_gloss", "npz_path", "signer", "n_frames", "fps", "width", "height",
          "start_frame", "end_frame", "method", "kept_share", "rest_share_whole", "rest_share_cut", "same_sign",
          "hands", "dict_path_left", "dict_path_right"]


def pixels(lm: np.ndarray, meta: dict) -> np.ndarray:
    """Image-normalised (x, y) -> pixel coordinates (x * width, y * height); z and NaNs unchanged."""
    w, h = float(meta["width"]), float(meta["height"])
    out = np.array(lm, dtype=np.float64, copy=True)
    out[..., 0] *= w
    out[..., 1] *= h
    return out


def wrist_paths(lm_px: np.ndarray) -> tuple[float, float]:
    """Path length of the left / right pose wrist (landmarks 15 / 16), in shoulder widths (median over the frames of
    the distance between the pose shoulders 11 / 12), summed over consecutive frames where the wrist is found."""
    sw = np.linalg.norm(lm_px[:, 11, :2] - lm_px[:, 12, :2], axis=1)
    sw = float(np.nanmedian(sw)) if np.isfinite(sw).any() else float("nan")
    out = []
    for k in (15, 16):
        step = np.linalg.norm(np.diff(lm_px[:, k, :2], axis=0), axis=1)
        out.append(float(np.nansum(step)) / sw)
    return out[0], out[1]


def hands_of_word() -> dict[str, tuple[str, float, float]]:
    """word_id -> ("one" | "two", left path, right path) from the legacy dictionary take 1 (plan §6)."""
    out = {}
    for r in rc.read_rows("configs/st_dup_takes.csv"):
        d = load_npz(rc.LANDMARKS / r["npz_path"])
        lm = pixels(d["lm"], d["meta"])[int(r["start_frame"]):int(r["end_frame"]) + 1]
        pl, pr = wrist_paths(lm)
        out[r["word_id"]] = ("two" if min(pl, pr) >= rc.TWO_HANDED_RATIO * max(pl, pr) else "one", pl, pr)
    return out


def p205_path(gloss: str) -> str:
    return f"{rc.P205_DIR}/pk-hfad-1_{gloss}.npz"


def cut_all(lm_root: Path = rc.LANDMARKS) -> tuple[list[dict], list[tuple]]:
    """-> (select rows, QC tuples). Fails loudly if a word's person205 file is missing."""
    pairs = rc.read_rows("configs/test_pairs_100.csv")
    assert len(pairs) == 100, len(pairs)
    missing = [p205_path(r["hfad_gloss"]) for r in pairs if not (lm_root / p205_path(r["hfad_gloss"])).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} person205 files missing under {lm_root}: {missing[:5]}")
    clips = {r["word_id"]: load_npz(lm_root / p205_path(r["hfad_gloss"])) for r in pairs}
    fps = {w: float(d["meta"]["fps"]) for w, d in clips.items()}
    px = {w: pixels(d["lm"], d["meta"]) for w, d in clips.items()}
    ref = rest_reference([wrist_rel(px[w], fps[w]) for w in clips])   # pooled over the signer, pixel grid
    hands = hands_of_word()
    rows, qc = [], []
    for r in pairs:
        w = r["word_id"]
        lm = px[w]
        s, e, method, _ = active_range(lm, fps[w], rest_ref=ref, pick="span", pad_s=PAD_S)
        if (e - s + 1) < rc.MIN_KEEP * len(lm):
            s, e, method = 0, len(lm) - 1, "whole_fallback"
        rows.append({"word_id": w, "english_label": r["english_label"], "hfad_gloss": r["hfad_gloss"],
                     "npz_path": p205_path(r["hfad_gloss"]), "signer": "person205", "n_frames": len(lm),
                     "fps": round(fps[w], 3),
                     "width": clips[w]["meta"]["width"], "height": clips[w]["meta"]["height"], "start_frame": s, "end_frame": e, "method": method,
                     "kept_share": round((e - s + 1) / len(lm), 4), "rest_share_whole": round(rest_share(lm), 4),
                     "rest_share_cut": round(rest_share(lm[s:e + 1]), 4), "same_sign": rc.SAME_SIGN_DEFAULT,
                     "hands": hands[w][0], "dict_path_left": round(hands[w][1], 3),
                     "dict_path_right": round(hands[w][2], 3)})
        d = rest_distance(lm, fps[w], ref)
        k = np.ones(5) / 5
        ds = np.convolve(np.pad(d, (2, 2), mode="edge"), k, mode="valid") if len(d) >= 5 else d
        qc.append((r["english_label"], d, ds, adaptive_threshold(ds), s, e, method))
    return rows, qc


def dictionary_take1_share(lm_root: Path = rc.LANDMARKS) -> float:
    """Mean rest-frame share of our dictionary take 1 (configs/st_dup_takes.csv), exactly as st_trim.py prints it."""
    out = []
    for r in rc.read_rows("configs/st_dup_takes.csv"):
        lm = load_npz(lm_root / r["npz_path"])["lm"].astype(np.float32)
        out.append(rest_share(lm[int(r["start_frame"]):int(r["end_frame"]) + 1]))
    return float(np.mean(out))


def same_sign_flags(path: Path = rc.SAME_SIGN_CSV) -> dict[str, str]:
    """word_id -> Stage 0 flag against the dictionary; fails loudly on a missing word or an unknown value."""
    if not path.is_file():
        raise SystemExit(f"Stage 0 same-sign flags not found: {path}")
    flags = {r["word_id"]: (r.get(rc.SAME_SIGN_COL) or "").strip() for r in rc.read_rows(path)}
    words = [r["word_id"] for r in rc.read_rows("configs/test_pairs_100.csv")]
    bad = [w for w in words if flags.get(w) not in rc.SAME_SIGN_VALUES]
    if bad:
        raise SystemExit(f"{len(bad)} words without a valid {rc.SAME_SIGN_COL} in {path.name}: {bad[:5]}")
    return flags


def write_select(rows: list[dict], path: Path = rc.SELECT) -> None:
    flags = same_sign_flags()
    for r in rows:
        r["same_sign"] = flags[r["word_id"]]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def plot(qc: list[tuple], folder: Path, per_sheet: int = 25) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for k in range(0, len(qc), per_sheet):
        chunk = qc[k:k + per_sheet]
        cols = 5
        fig, axs = plt.subplots((len(chunk) + cols - 1) // cols, cols, figsize=(16, 2.4 * ((len(chunk) + cols - 1) // cols)))
        for ax, (lab, d, ds, thr, s, e, method) in zip(axs.flat, chunk):
            ax.plot(d, lw=0.8, color="0.6")
            ax.plot(ds, lw=1.2, color="tab:blue")
            ax.axhline(thr, color="tab:red", lw=0.8, ls="--")
            ax.axvspan(s, e, color="tab:green", alpha=0.25)
            ax.set_title(f"{lab} [{s}-{e}/{len(d) - 1}] {method}", fontsize=8)
            ax.tick_params(labelsize=6)
        for ax in list(axs.flat)[len(chunk):]:
            ax.axis("off")
        fig.suptitle("person205 (pixel grid): wrist distance from the pooled rest pose (grey raw, blue smoothed), red = threshold, "
                     "green = kept", fontsize=9)
        fig.tight_layout()
        p = folder / f"trim_{k // per_sheet + 1:02d}.png"
        fig.savefig(p, dpi=80)
        plt.close(fig)
        out.append(p)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qc", default=None, help="folder for the activity plots (under data/qc/, git-ignored)")
    a = ap.parse_args(argv)
    rows, qc = cut_all()
    write_select(rows)
    meth = {m: sum(r["method"] == m for r in rows) for m in sorted({r["method"] for r in rows})}
    kept = [r["kept_share"] for r in rows]
    klen = [r["end_frame"] - r["start_frame"] + 1 for r in rows]
    print(f"{rc.SELECT.relative_to(ROOT)}: {len(rows)} words; methods {meth}; whole-clip fallbacks: "
          f"{[r['english_label'] for r in rows if r['method'] == 'whole_fallback']}")
    print(f"same_sign (Stage 0, vs dictionary): { {f: sum(r['same_sign'] == f for r in rows) for f in rc.SAME_SIGN_VALUES} }")
    print(f"hands (legacy dictionary take 1): {sum(r['hands'] == 'two' for r in rows)} two-handed, "
          f"{sum(r['hands'] == 'one' for r in rows)} one-handed")
    print(f"frames kept: median {np.median(kept):.0%} (min {min(kept):.0%}); kept length median {np.median(klen):.0f} "
          f"frames (min {min(klen)}) at ~30 fps = {np.median(klen) / 30:.2f} s")
    print(f"rest-frame share: person205 whole {np.mean([r['rest_share_whole'] for r in rows]):.1%} -> cut "
          f"{np.mean([r['rest_share_cut'] for r in rows]):.1%}; dictionary take 1 {dictionary_take1_share():.1%}")
    if a.qc:
        for p in plot(qc, Path(a.qc)):
            print(f"QC figure: {p}")


if __name__ == "__main__":
    main()
