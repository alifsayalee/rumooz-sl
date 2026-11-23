r"""Runbook step 8 (plan docs/ml/HFAD_REP12_PLAN.md §9 item 7, decision D9): does a new replication signer make each of
our 100 words the same way as our TRAINING form (PSL dictionary take 1)? Points only, no model.

    .venv\Scripts\python -I scripts\analysis\rep12_same_sign.py distances --signer person255 --angle front --root data\landmarks\hfad_rep_fixed
    .venv\Scripts\python -I scripts\analysis\rep12_same_sign.py check --signer person255 --angle front
    .venv\Scripts\python -I scripts\analysis\rep12_same_sign.py distances --signer person205 --angle front --selftest

distances: the automatic path distance of hfad_rep_identity_review_sheets.py (imported, not copied): numpy twin of the
  model's input frame (hfad_rep_identity_signs.prep / clip_record), framing match with the same 1.596 cut
  (add_matched), dominant-wrist path resampled to 32 steps, DTW cost per step in shoulder widths
  (signer_variation.dtw_batch). Pairs per word: this signer's whole clip vs dictionary take 1 (frame range from
  configs/st_dup_takes.csv) = auto_distance; also this signer vs HFAD-old and HFAD-old vs dictionary take 1, for
  scale. Rank 1 = most distant. Writes same_sign_distances.csv (ranked) and, if it does not exist yet, the flags
  template same_sign_flags.csv (columns word_id, english_label, auto_distance, auto_rank, flag, reviewed_by_eye,
  note; flag empty, reviewed_by_eye = no). An existing flags file is never overwritten.
  --selftest (person205 only): compares with results/analysis_hfad_rep/identity/review_distances.csv and writes
  selftest_same_sign_vs_published.csv; the flags template is not written.
check: reads the filled flags file and refuses a word that is missing or unknown, a flag outside
  same / variant / different on a word marked reviewed_by_eye = yes, or a flag on a word not looked at. Needs all
  100 words looked at for a TEST signer and at least the 10 most distant for a TRAIN signer (D9). Writes
  same_sign_summary.json (counts; for a TEST signer the clean subset = words flagged same).
Distance bands (Signer_Variation_Findings, as used for person205): same person twice 0.10-0.17, two people same
sign 0.26-0.37, different signs 0.40-0.64. They are a second opinion, not a verdict.
All files go to results/analysis_hfad_rep12/<person>_<angle>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import hfad_rep_identity_review_sheets as rsh  # noqa: E402  (definitions only; its main() is never called)
import hfad_rep_identity_signs as hs  # noqa: E402  (definitions only)
import rep12_common as rc  # noqa: E402
import signer_variation as sv  # noqa: E402
from rumooz_ml import dataset as ds  # noqa: E402

LM = rc.LANDMARKS
THR = rsh.THR            # 1.596, the framing cut of the person205 scripts
TOP_TRAIN = 10           # D9: TRAIN signers, by eye on the 10 most distant words


def record(path: Path, source: str, rng=None) -> dict:
    """One clip -> the record of hfad_rep_identity_signs (framing-matched), loaded and dropped at once."""
    d = ds.load_npz(path)
    ww, hh, fps = ds.geometry(d["meta"], source)
    st, en = rng if rng else (None, None)
    rec = hs.clip_record(hs.prep(d["lm"], fps, ww, hh, d["t_ms"], st, en))
    hs.add_matched(rec, THR)
    del d
    return rec


def path_dist(a: dict, b: dict):
    A, B = a["stm"], b["stm"]
    return round(float(sv.dtw_batch(A["path"][None], B["path"][None])[0]), 3) if A and B else ""


def distances(person: str, angle: str, root: Path = rc.REP_ROOT) -> list[dict]:
    """root: the folder holding <person>_<angle>/ (hfad_rep/ as converted; hfad_rep_fixed/ repaired, plan §9a)."""
    takes = {r["word_id"]: r for r in rc.read_rows(rc.TAKES_CSV)}
    rows = []
    for n, r in enumerate(rc.pairs()):
        w, g = r["word_id"], r["hfad_gloss"]
        sp = rc.clip_path(person, angle, g, root)
        if not sp.is_file():
            raise SystemExit(f"missing clip {sp}")
        t = takes.get(w)
        rec_s = record(sp, "hfad")
        rec_h = record(LM / "hfad" / f"pk-hfad-1_{g}.npz", "hfad")
        rec_d = record(LM / t["npz_path"], "psl_dictionary", (int(t["start_frame"]), int(t["end_frame"]))) if t else None
        rows.append({"word_id": w, "english_label": r["english_label"], "hfad_gloss": g,
                     "auto_distance": path_dist(rec_s, rec_d) if rec_d else "",
                     "path_signer_vs_hfad": path_dist(rec_s, rec_h),
                     "path_hfad_vs_dict_take1": path_dist(rec_h, rec_d) if rec_d else "",
                     "mirrored_signer": int(rec_s["mirrored"])})
        if n % 20 == 0:
            print("word", n, w, rows[-1]["auto_distance"], flush=True)
    scored = sorted([x for x in rows if x["auto_distance"] != ""], key=lambda x: -x["auto_distance"])
    for k, x in enumerate(scored):
        x["auto_rank"] = k + 1
    for x in rows:
        x.setdefault("auto_rank", "")
        d = x["auto_distance"]
        x["band"] = ("" if d == "" else "<=0.17 same-person level" if d <= 0.17 else
                     "0.17-0.40 two-people level" if d < 0.40 else ">=0.40 different-sign level")
    return sorted(rows, key=lambda x: (x["auto_rank"] == "", x["auto_rank"] or 0))


def flags_template(rows: list[dict]) -> list[dict]:
    order = {r["word_id"]: k for k, r in enumerate(rc.pairs())}
    out = [{"word_id": r["word_id"], "english_label": r["english_label"], "auto_distance": r["auto_distance"],
            "auto_rank": r["auto_rank"], "flag": "", "reviewed_by_eye": "no", "note": ""} for r in rows]
    return sorted(out, key=lambda r: order[r["word_id"]])


def selftest(rows: list[dict]) -> tuple[list[dict], dict]:
    pub = {r["word_id"]: r for r in rc.read_rows(rc.P205_REVIEW_DISTANCES)}
    out, md, mh = [], 0.0, 0.0
    for r in rows:
        p = pub.get(r["word_id"], {})
        a, b = p.get("path_p205_vs_dict_take1", ""), r["auto_distance"]
        c, d = p.get("path_p205_vs_hfad", ""), r["path_signer_vs_hfad"]
        dd = abs(float(a) - b) if a != "" and b != "" else None
        dh = abs(float(c) - d) if c != "" and d != "" else None
        md, mh = max(md, dd or 0), max(mh, dh or 0)
        out.append({"word_id": r["word_id"], "published_vs_dict": a, "new_vs_dict": b,
                    "abs_diff_vs_dict": "" if dd is None else round(dd, 4), "published_vs_hfad": c, "new_vs_hfad": d,
                    "abs_diff_vs_hfad": "" if dh is None else round(dh, 4)})
    def same(x, k_pub, k_new, k_diff):   # equal number, or blank (no distance) in both
        return x[k_diff] == 0 or (str(x[k_pub]) == "" and str(x[k_new]) == "")
    n_eq = sum(1 for x in out if same(x, "published_vs_dict", "new_vs_dict", "abs_diff_vs_dict")
               and same(x, "published_vs_hfad", "new_vs_hfad", "abs_diff_vs_hfad"))
    return out, {"words": len(out), "words_equal_both_distances_or_both_blank": n_eq,
                 "largest_abs_diff_vs_dict": round(md, 4),
                 "largest_abs_diff_vs_hfad": round(mh, 4)}


def read_flags(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"flags file not found: {path}")
    return rc.read_rows(path)


def check_flags(flags: list[dict], role: str, top: int = TOP_TRAIN) -> dict:
    """Refuse a bad flags file (SystemExit); else the summary."""
    words = {r["word_id"]: r for r in rc.pairs()}
    seen = [f["word_id"].strip() for f in flags]
    dup = [w for w, c in Counter(seen).items() if c > 1]
    unknown = sorted(set(seen) - set(words))
    missing = sorted(set(words) - set(seen))
    if dup or unknown or missing:
        raise SystemExit(f"flags file: duplicate {dup[:5]}, unknown {unknown[:5]}, missing {missing[:5]}")
    bad = []
    for f in flags:
        rev = (f.get("reviewed_by_eye") or "").strip().lower()
        fl = (f.get("flag") or "").strip().lower()
        if rev not in ("yes", "no"):
            bad.append(f"{f['word_id']}: reviewed_by_eye {rev!r}")
        elif rev == "yes" and fl not in rc.SAME_SIGN_VALUES:
            bad.append(f"{f['word_id']}: flag {fl!r} on a reviewed word")
        elif rev == "no" and fl:
            bad.append(f"{f['word_id']}: flag {fl!r} on a word not looked at")
    if bad:
        raise SystemExit(f"flags file: {len(bad)} bad rows, e.g. {bad[:5]}")
    reviewed = [f for f in flags if f["reviewed_by_eye"].strip().lower() == "yes"]
    need = (set(words) if role == "TEST" else
            {f["word_id"] for f in flags if str(f.get("auto_rank", "")).strip() and int(f["auto_rank"]) <= top})
    not_done = sorted(need - {f["word_id"] for f in reviewed})
    if not_done:
        raise SystemExit(f"{role} signer: {len(not_done)} words that must be looked at are not: {not_done[:10]}")
    cnt = Counter(f["flag"].strip().lower() for f in reviewed)
    dis = []
    for f in reviewed:
        d = f.get("auto_distance", "")
        if d in ("", None):
            continue
        d = float(d)
        if f["flag"].strip().lower() == "same" and d > 0.40:
            dis.append(f"{f['word_id']} {f['english_label']}: same by eye, distance {d:.2f} > 0.40")
        elif f["flag"].strip().lower() != "same" and d <= 0.20:
            dis.append(f"{f['word_id']} {f['english_label']}: {f['flag']} by eye, distance {d:.2f} <= 0.20")
    out = {"role": role, "reviewed_by_eye": len(reviewed), "counts_reviewed": dict(cnt),
           "not_reviewed": 100 - len(reviewed), "eye_vs_distance_disagreements": dis,
           "reviewer_note": "flags from skeleton drawings only; the reviewer is not PSL-fluent"}
    if role == "TEST":
        out["clean_subset"] = [f["word_id"] for f in reviewed if f["flag"].strip().lower() == "same"]
        out["clean_subset_size"] = len(out["clean_subset"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("distances", "check"))
    ap.add_argument("--signer", required=True)
    ap.add_argument("--angle", default="front")
    ap.add_argument("--selftest", action="store_true", help="person205 only: compare with the published distances")
    ap.add_argument("--flags", default=None, help="flags CSV (default: same_sign_flags.csv in the output folder)")
    ap.add_argument("--root", default=None,
                    help="folder holding <person>_<angle>/ (default data/landmarks/hfad_rep; plan v3 §9a: use the "
                         "repaired copies, data/landmarks/hfad_rep_fixed)")
    a = ap.parse_args(argv)
    label = rc.tag(a.signer, a.angle)
    out = rc.out_dir(a.signer, a.angle)
    flags_path = Path(a.flags) if a.flags else out / "same_sign_flags.csv"
    if a.command == "check":
        summ = check_flags(read_flags(flags_path), rc.role_of(a.signer))
        (out / "same_sign_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        print(json.dumps(summ, indent=1))
        return
    root = Path(a.root).resolve() if a.root else rc.REP_ROOT
    if not rc.is_converted(a.signer, a.angle, root):
        raise SystemExit(f"{label}: not converted yet under {root}")
    if a.selftest and label != "person205_front":
        raise SystemExit("--selftest is for person205_front only")
    rows = distances(a.signer, a.angle, root)
    pre = "selftest_" if a.selftest else ""
    rc.write_csv(out / f"{pre}same_sign_distances.csv", rows)
    d = np.array([r["auto_distance"] for r in rows if r["auto_distance"] != ""], float)
    summ = {"signer": label, "clips_from": root.relative_to(ROOT).as_posix() if root.is_relative_to(ROOT) else str(root),
            "words_scored": int(len(d)),
            "auto_distance_quantiles": {f"p{q}": round(float(np.percentile(d, q)), 3) for q in (0, 10, 25, 50, 75, 90, 100)},
            "share_le_0.17": round(float((d <= 0.17).mean()), 3), "share_0.17_0.40": round(float(((d > 0.17) & (d < 0.40)).mean()), 3),
            "share_ge_0.40": round(float((d >= 0.40).mean()), 3),
            "top10_most_distant": [f"{r['word_id']}:{r['english_label']}:{r['auto_distance']}" for r in rows[:10]]}
    if a.selftest:
        cmp_rows, st = selftest(rows)
        rc.write_csv(out / "selftest_same_sign_vs_published.csv", cmp_rows)
        summ["selftest_vs_published"] = st
    elif not flags_path.exists():
        rc.write_csv(flags_path, flags_template(rows), rc.FLAG_FIELDS)
        print("flags template written:", flags_path)
    else:
        print("flags file exists, left as it is:", flags_path)
    (out / f"{pre}same_sign_distances_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
