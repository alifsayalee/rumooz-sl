r"""Runbook step 9 (plan docs/ml/HFAD_REP12_PLAN.md §5, §9 item 8): cut each of a TRAIN replication signer's 100 clips
(our words) to its signing part, with person205's rule. Label-free; no model.

    .venv\Scripts\python -I scripts\rep12_trim.py --signer person255 --angle front --root data\landmarks\hfad_rep_fixed
    .venv\Scripts\python -I scripts\rep12_trim.py --signer person205 --angle front --selftest

--root: the folder holding <person>_<angle>/. Default data/landmarks/hfad_rep (as converted, kept so the person205
self-test reads what it always read). Plan v3 §9a: the cut of a TRAIN signer is made on the repaired copies,
data/landmarks/hfad_rep_fixed (scripts/rep12_fix_glitches.py); npz_path in the select CSV then names that folder.

Rule = scripts/rep_trim.py's (its helpers are imported, not copied; its main() is never called):
rumooz_ml.hassan.active_range on the pixel grid (x * width, y * height), rest pose pooled over THIS signer's 100
clips (rest_reference over their wrist_rel), pick "span", no padding (st_trim.PAD_S = 0), and a cut keeping under
40% of the clip (rep_common.MIN_KEEP) falls back to the whole clip. `hands` = one / two from our legacy dictionary
take 1 (rep_trim.hands_of_word, signer-independent). `same_sign` = the reviewer's flag from
results/analysis_hfad_rep12/<person>_<angle>/same_sign_flags.csv when the word was looked at, else "unreviewed"
(plan §5: flags only split results; no word is dropped).
Clips are loaded one at a time (two passes: rest pose, then the cut).

Writes configs/rep12_select_<person>_<angle>.csv (columns of configs/rep_select.csv + auto_distance),
results/analysis_hfad_rep12/<person>_<angle>/trim_summary.json, and activity sheets
data/qc/hfad_rep12/<person>_<angle>/trim/trim_<nn>.png (look at every one: runbook step 9).
--selftest (person205 only): writes nothing under configs/; compares the ranges with the frozen
configs/rep_select.csv and writes selftest_trim_vs_rep_select.csv + selftest_trim_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rep12_common as rc  # noqa: E402
import rep_common as rpc  # noqa: E402  (person205 plan constants: MIN_KEEP)
import rep_trim as rt  # noqa: E402  (definitions only; its main() is never called)
from rumooz_ml.dataset import load_npz  # noqa: E402
from rumooz_ml.hassan import active_range, adaptive_threshold, rest_distance, rest_reference, wrist_rel  # noqa: E402

MIN_KEEP = rpc.MIN_KEEP          # 0.4
PAD_S = rt.PAD_S                 # 0.0
FIELDS = rt.FIELDS + ["auto_distance"]
assert MIN_KEEP == 0.4 and PAD_S == 0.0


def rest_pose(paths: list[Path]) -> np.ndarray:
    """Pass 1: the signer's pooled rest pose (2, 2), one clip in memory at a time."""
    rels = []
    for p in paths:
        d = load_npz(p)
        px = rt.pixels(d["lm"], d["meta"])
        rels.append(wrist_rel(px, float(d["meta"]["fps"])))
        del d, px
    return rest_reference(rels)


def cut_one(path: Path, ref: np.ndarray) -> tuple[dict, tuple]:
    """Pass 2 for one clip -> (numbers, QC tuple without the label)."""
    d = load_npz(path)
    fps = float(d["meta"]["fps"])
    lm = rt.pixels(d["lm"], d["meta"])
    s, e, method, _ = active_range(lm, fps, rest_ref=ref, pick="span", pad_s=PAD_S)
    if (e - s + 1) < MIN_KEEP * len(lm):
        s, e, method = 0, len(lm) - 1, "whole_fallback"
    num = {"n_frames": len(lm), "fps": round(fps, 3), "width": d["meta"]["width"], "height": d["meta"]["height"],
           "start_frame": s, "end_frame": e, "method": method, "kept_share": round((e - s + 1) / len(lm), 4),
           "rest_share_whole": round(rt.rest_share(lm), 4), "rest_share_cut": round(rt.rest_share(lm[s:e + 1]), 4)}
    dist = rest_distance(lm, fps, ref)
    k = np.ones(5) / 5
    dsm = np.convolve(np.pad(dist, (2, 2), mode="edge"), k, mode="valid") if len(dist) >= 5 else dist
    del d, lm
    return num, (dist, dsm, adaptive_threshold(dsm), s, e, method)


def flags_of(person: str, angle: str) -> dict[str, tuple[str, str]]:
    """word_id -> (same_sign, auto_distance) from the reviewer's flags file, if any. auto_distance is taken from
    same_sign_distances.csv when that file exists (it is rewritten when the distances are run again, for example on
    the repaired copies of §9a, while the flags file is never overwritten), else from the flags file."""
    p = rc.out_dir(person, angle, make=False) / "same_sign_flags.csv"
    dist_csv = rc.out_dir(person, angle, make=False) / "same_sign_distances.csv"
    dist = {r["word_id"]: r.get("auto_distance", "") for r in rc.read_rows(dist_csv)} if dist_csv.is_file() else {}
    out = {}
    if p.is_file():
        for r in rc.read_rows(p):
            rev = (r.get("reviewed_by_eye") or "").strip().lower() == "yes"
            fl = (r.get("flag") or "").strip().lower()
            out[r["word_id"]] = (fl if rev and fl in rc.SAME_SIGN_VALUES else "unreviewed",
                                 dist.get(r["word_id"], r.get("auto_distance", "")))
    return out


def cut_all(person: str, angle: str, root: Path = rc.REP_ROOT) -> tuple[list[dict], list[tuple]]:
    """root: the folder that holds <person>_<angle>/ (hfad_rep/ = as converted; hfad_rep_fixed/ = repaired, §9a)."""
    pairs = rc.pairs()
    paths = [rc.clip_path(person, angle, r["hfad_gloss"], root) for r in pairs]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} clips missing: {missing[:5]}")
    ref = rest_pose(paths)
    hands = rt.hands_of_word()
    flags = flags_of(person, angle)
    rows, qc = [], []
    for r, p in zip(pairs, paths):
        w = r["word_id"]
        num, q = cut_one(p, ref)
        fl, ad = flags.get(w, ("unreviewed", ""))
        rows.append({"word_id": w, "english_label": r["english_label"], "hfad_gloss": r["hfad_gloss"],
                     "npz_path": p.relative_to(rc.LANDMARKS).as_posix(), "signer": person, **num, "same_sign": fl,
                     "hands": hands[w][0], "dict_path_left": round(hands[w][1], 3),
                     "dict_path_right": round(hands[w][2], 3), "auto_distance": ad})
        qc.append((r["english_label"], *q))
    return rows, qc


def summary(rows: list[dict], label: str, dict_share: float | None) -> dict:
    kept = [r["kept_share"] for r in rows]
    fb = [f"{r['word_id']}:{r['english_label']}" for r in rows if r["method"] == "whole_fallback"]
    out = {"signer": label, "words": len(rows),
           "methods": {m: sum(r["method"] == m for r in rows) for m in sorted({r["method"] for r in rows})},
           "whole_clip_fallbacks": len(fb), "fallback_words": fb,
           "kept_share_median": round(float(np.median(kept)), 4), "kept_share_min": round(float(min(kept)), 4),
           "frames_kept_total_share": round(sum(r["end_frame"] - r["start_frame"] + 1 for r in rows)
                                            / sum(r["n_frames"] for r in rows), 4),
           "kept_frames_median": float(np.median([r["end_frame"] - r["start_frame"] + 1 for r in rows])),
           "rest_share_whole_mean": round(float(np.mean([r["rest_share_whole"] for r in rows])), 4),
           "rest_share_cut_mean": round(float(np.mean([r["rest_share_cut"] for r in rows])), 4),
           "same_sign": {f: sum(r["same_sign"] == f for r in rows) for f in (*rc.SAME_SIGN_VALUES, "unreviewed")},
           "hands": {h: sum(r["hands"] == h for r in rows) for h in ("one", "two")}}
    if dict_share is not None:
        out["dictionary_take1_rest_share_mean"] = round(dict_share, 4)
    return out


def compare_select(rows: list[dict], frozen: Path = rc.P205_SELECT) -> tuple[list[dict], dict]:
    ref = {r["word_id"]: r for r in rc.read_rows(frozen)}
    out, n_diff = [], 0
    keys = ("npz_path", "n_frames", "start_frame", "end_frame", "method", "kept_share", "rest_share_whole",
            "rest_share_cut", "hands")
    for r in rows:
        f = ref.get(r["word_id"], {})
        diff = [k for k in keys if str(f.get(k, "")) != str(r[k])]
        n_diff += bool(diff)
        out.append({"word_id": r["word_id"], "english_label": r["english_label"],
                    "frozen_start": f.get("start_frame", ""), "new_start": r["start_frame"],
                    "frozen_end": f.get("end_frame", ""), "new_end": r["end_frame"],
                    "frozen_method": f.get("method", ""), "new_method": r["method"], "differs_in": ";".join(diff)})
    same_range = sum(1 for x in out if str(x["frozen_start"]) == str(x["new_start"]) and str(x["frozen_end"]) == str(x["new_end"]))
    return out, {"words": len(rows), "words_in_frozen": len(ref), "same_start_and_end": same_range,
                 "words_with_any_difference": n_diff, "compared_columns": list(keys)}


def plot(qc: list[tuple], folder: Path, label: str, per_sheet: int = 25) -> list[Path]:
    """Activity sheets as rep_trim.plot draws them, with this signer's name in the title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = []
    for k in range(0, len(qc), per_sheet):
        chunk = qc[k:k + per_sheet]
        cols = 5
        nr = (len(chunk) + cols - 1) // cols
        fig, axs = plt.subplots(nr, cols, figsize=(16, 2.4 * nr))
        for ax, (lab, d, dsm, thr, s, e, method) in zip(np.atleast_1d(axs).flat, chunk):
            ax.plot(d, lw=0.8, color="0.6")
            ax.plot(dsm, lw=1.2, color="tab:blue")
            ax.axhline(thr, color="tab:red", lw=0.8, ls="--")
            ax.axvspan(s, e, color="tab:green", alpha=0.25)
            ax.set_title(f"{lab} [{s}-{e}/{len(d) - 1}] {method}", fontsize=8)
            ax.tick_params(labelsize=6)
        for ax in list(np.atleast_1d(axs).flat)[len(chunk):]:
            ax.axis("off")
        fig.suptitle(f"{label} (pixel grid): wrist distance from the pooled rest pose (grey raw, blue smoothed), "
                     "red = threshold, green = kept", fontsize=9)
        fig.tight_layout()
        p = rc.assert_writable(folder / f"trim_{k // per_sheet + 1:02d}.png")
        fig.savefig(p, dpi=80)
        plt.close(fig)
        out.append(p)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True)
    ap.add_argument("--angle", default="front")
    ap.add_argument("--selftest", action="store_true", help="person205 only: compare with configs/rep_select.csv")
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing configs/rep12_select_<...>.csv")
    ap.add_argument("--root", default=None,
                    help="folder holding <person>_<angle>/ (default data/landmarks/hfad_rep; the plan's cut uses "
                         "the repaired copies: data/landmarks/hfad_rep_fixed, §9a)")
    a = ap.parse_args(argv)
    label = rc.tag(a.signer, a.angle)
    root = Path(a.root).resolve() if a.root else rc.REP_ROOT
    if not rc.is_converted(a.signer, a.angle, root):
        raise SystemExit(f"{label}: not converted yet under {root}")
    if a.selftest:
        if label != "person205_front":
            raise SystemExit("--selftest is for person205_front only")
    else:
        role = rc.role_of(a.signer)
        if role != "TRAIN":
            raise SystemExit(f"{a.signer} is {role}: TEST clips stay whole (plan §5); nothing to cut")
        sel = rc.select_csv(a.signer, a.angle)
        if sel.exists() and not a.force:
            raise SystemExit(f"{sel} exists; pass --force to overwrite")
    rows, qc = cut_all(a.signer, a.angle, root)
    out = rc.out_dir(a.signer, a.angle)
    if a.selftest:
        rc.write_csv(out / "selftest_rep12_select.csv", rows, FIELDS)
        cmp_rows, st = compare_select(rows)
        rc.write_csv(out / "selftest_trim_vs_rep_select.csv", cmp_rows)
        summ = summary(rows, label, None) | {"selftest_vs_frozen_rep_select": st}
        (out / "selftest_trim_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    else:
        rc.write_csv(sel, rows, FIELDS)
        summ = summary(rows, label, rt.dictionary_take1_share())
        summ["select_csv"] = sel.relative_to(ROOT).as_posix()
        summ["clips_from"] = root.relative_to(ROOT).as_posix() if root.is_relative_to(ROOT) else str(root)
        if not a.no_sheets:
            summ["trim_sheets"] = [p.relative_to(ROOT).as_posix() for p in plot(qc, rc.qc_dir(a.signer, a.angle, "trim"), label)]
        (out / "trim_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
