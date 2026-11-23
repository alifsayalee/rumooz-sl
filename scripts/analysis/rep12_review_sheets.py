r"""Runbook step 8: skeleton review sheets for a chosen list of words of one new replication signer. Pictures only;
no model. The flags are then typed by the reviewer into same_sign_flags.csv (written by rep12_same_sign.py).

    .venv\Scripts\python -I scripts\analysis\rep12_review_sheets.py --signer person255 --angle front --top 10 --nearest 5
    .venv\Scripts\python -I scripts\analysis\rep12_review_sheets.py --signer person255 --angle front --words 162,421
    .venv\Scripts\python -I scripts\analysis\rep12_review_sheets.py --signer person255 --angle front --all

Per word, 3 rows drawn exactly as hfad_rep_identity_review_sheets.py draws them (its `row` function is imported):
  dictionary take 1 (our training form; frame range from configs/st_dup_takes.csv) / this signer (whole clip) /
  HFAD-old (whole clip, for reference); 6 frames evenly spread over the active part + a zoom on the dominant hand.
  Orange = the signer's LEFT hand, cyan = RIGHT (MediaPipe labels).
--top N / --nearest N pick words by auto_rank from same_sign_distances.csv (run rep12_same_sign.py distances first).
Sheets (4 words each) go to data/qc/hfad_rep12/<person>_<angle>/review/<name>_<nn>.png (git-ignored: show a person's
skeleton; never commit or push them). The list of words per sheet goes to
results/analysis_hfad_rep12/<person>_<angle>/review_sheets_index.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import hfad_rep_identity_review_sheets as rsh  # noqa: E402  (definitions only; its main() is never called)
import rep12_common as rc  # noqa: E402
from rumooz_ml import dataset as ds  # noqa: E402

LM = rc.LANDMARKS


def choose(dist_rows: list[dict], words: list[str] | None, top: int, nearest: int, all_: bool) -> list[tuple[str, str]]:
    """-> [(word_id, why)] in drawing order: most distant first, then the nearest, then any named word."""
    ranked = [r for r in dist_rows if str(r.get("auto_rank", "")).strip()]
    ranked.sort(key=lambda r: int(r["auto_rank"]))
    out: list[tuple[str, str]] = []
    if all_:
        out = [(r["word_id"], "all") for r in ranked]
    else:
        out += [(r["word_id"], "most distant") for r in ranked[:top]]
        if nearest:
            out += [(r["word_id"], "nearest") for r in ranked[::-1][:nearest]]
    for w in words or []:
        out.append((w, "named"))
    seen, uniq = set(), []
    for w, why in out:
        if w not in seen:
            seen.add(w)
            uniq.append((w, why))
    return uniq


def draw(person: str, angle: str, chosen: list[tuple[str, str]], dist: dict, name: str, per_sheet: int = 4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = {r["word_id"]: r for r in rc.pairs()}
    takes = {r["word_id"]: r for r in rc.read_rows(rc.TAKES_CSV)}
    qc = rc.qc_dir(person, angle, "review")
    index, files = [], []
    lab = rc.tag(person, angle)
    for s in range(0, len(chosen), per_sheet):
        part = chosen[s:s + per_sheet]
        fig, axes = plt.subplots(3 * len(part), 7, figsize=(7 * 1.55, 3 * len(part) * 1.62))
        axes = np.atleast_2d(axes)
        k = s // per_sheet + 1
        for i, (w, why) in enumerate(part):
            r = pairs[w]
            g = r["hfad_gloss"]
            t = takes[w]
            dr = dist.get(w, {})
            label = f"{w} {r['english_label']}\nd={dr.get('auto_distance', '?')} r={dr.get('auto_rank', '?')}"
            for j, (path, rng, tg) in enumerate(((LM / t["npz_path"], (int(t["start_frame"]), int(t["end_frame"])),
                                                  "dict take1"),
                                                 (rc.clip_path(person, angle, g), None, person),
                                                 (LM / "hfad" / f"pk-hfad-1_{g}.npz", None, "HFAD-old"))):
                d = ds.load_npz(path)
                rsh.row(axes[3 * i + j], d["lm"], d["meta"], rng, tg, label)
                del d
            index.append({"sheet": f"{name}_{k:02d}.png", "row_block": i + 1, "word_id": w,
                          "english_label": r["english_label"], "why": why,
                          "auto_distance": dr.get("auto_distance", ""), "auto_rank": dr.get("auto_rank", "")})
        fig.suptitle(f"rows per word: dictionary take 1 / {lab} / HFAD-old. orange = signer's LEFT hand, cyan = RIGHT "
                     "(MediaPipe labels). last column = zoom on the dominant hand. d = auto path distance to take 1, "
                     "r = rank (1 = most distant)", fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.99))
        out = rc.assert_writable(qc / f"{name}_{k:02d}.png")
        fig.savefig(out, dpi=92)
        plt.close(fig)
        files.append(out)
        print("sheet", out, flush=True)
    return index, files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True)
    ap.add_argument("--angle", default="front")
    ap.add_argument("--words", default="", help="comma-separated word_ids to draw")
    ap.add_argument("--top", type=int, default=0, help="draw the N most distant words")
    ap.add_argument("--nearest", type=int, default=0, help="draw the N nearest words")
    ap.add_argument("--all", action="store_true", help="draw all 100 words (a TEST signer: D9)")
    ap.add_argument("--name", default="review", help="file name stem of the sheets")
    a = ap.parse_args(argv)
    if not rc.is_converted(a.signer, a.angle):
        raise SystemExit(f"{rc.tag(a.signer, a.angle)}: not converted yet")
    out = rc.out_dir(a.signer, a.angle)
    dpath = out / "same_sign_distances.csv"
    dist_rows = rc.read_rows(dpath) if dpath.is_file() else []
    if (a.top or a.nearest or a.all) and not dist_rows:
        raise SystemExit(f"{dpath} not found: run rep12_same_sign.py distances first")
    words = [w.strip() for w in a.words.split(",") if w.strip()]
    known = {r["word_id"] for r in rc.pairs()}
    bad = [w for w in words if w not in known]
    if bad:
        raise SystemExit(f"unknown word_ids: {bad}")
    chosen = choose(dist_rows, words, a.top, a.nearest, a.all)
    if not chosen:
        raise SystemExit("no words chosen: give --words, --top, --nearest or --all")
    index, _ = draw(a.signer, a.angle, chosen, {r["word_id"]: r for r in dist_rows}, a.name)
    ip = out / "review_sheets_index.csv"
    old = [r for r in rc.read_rows(ip) if not r["sheet"].startswith(f"{a.name}_")] if ip.is_file() else []
    rc.write_csv(ip, old + index, list(index[0]))
    print("index", ip)


if __name__ == "__main__":
    main()
