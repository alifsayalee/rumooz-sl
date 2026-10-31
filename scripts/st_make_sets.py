r"""Training lists for the Spreadthesign experiment (docs/ml/SPREADTHESIGN_FT_PLAN.md).

    .venv\Scripts\python -I scripts\st_make_sets.py

Reads configs/spreadthesign_select.csv (one row per our word: the chosen Spreadthesign PSL clip, or none, and the
pre-registered same-sign flag) and writes
  configs/st_dup_takes.csv   + 1 clip per word: the first of the word's 2-shot dictionary takes again (arm `dup`)
  configs/st_train.csv       + 1 clip per word: the Spreadthesign clip (cut to its signing part by scripts/st_trim.py)
                             if `use` = yes, else that same dictionary take
                             (arm `st`; every word gets exactly one extra clip in both arms, so class weight and step
                             count match)
  configs/st_pair.csv        2 clips per word, with no k-shot draw (arm `pair`, shots 0): take 1 + take 2; words whose
                             2-shot draw is deduplicated to one take get take 1 twice
  configs/st_mix.csv         2 clips per word (arm `mix`, shots 0): take 1 + the Spreadthesign clip where `use` = yes,
                             else exactly `pair`'s two clips, so `mix` and `pair` differ only in the second clip of the
                             ST words
Columns: word_id, english_label, npz_path, start_frame, end_frame, signer (start/end empty = whole clip).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.dataset import build_examples, read_pairs, read_split_overrides, select_shots  # noqa: E402

LM = ROOT / "data" / "landmarks"
FIELDS = ["word_id", "english_label", "npz_path", "start_frame", "end_frame", "signer"]
SELECT = ROOT / "configs" / "spreadthesign_select.csv"


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{path.relative_to(ROOT)}: {len(rows)} clips")


def grid_takes() -> dict[str, list[dict]]:
    """word_id -> its 2-shot dictionary takes in draw order (same splitter, overrides and dedupe as the grid)."""
    pairs = read_pairs(ROOT / "configs" / "test_pairs_100.csv", LM)
    pool, _, _ = build_examples(pairs, with_test=False, log=lambda *a: None,
                                split_overrides=read_split_overrides(ROOT / "configs" / "split_overrides.csv"))
    takes = select_shots(pool, 2, seed=0, dedupe_duplicate_takes=True)
    for seed in (1, 2):   # 2 takes per word: every seed picks the same ones
        assert [(e.npz, e.start) for e in select_shots(pool, 2, seed, True)] == [(e.npz, e.start) for e in takes]
    out: dict[str, list[dict]] = {}
    for e in takes:
        out.setdefault(e.word_id, []).append({"word_id": e.word_id, "english_label": e.label,
                                              "npz_path": e.npz.relative_to(LM).as_posix(),
                                              "start_frame": e.start, "end_frame": e.end, "signer": "dictionary"})
    assert len(out) == 100 and all(1 <= len(v) <= 2 for v in out.values()), len(out)
    return out


def main() -> None:
    takes = grid_takes()
    dup = {w: t[0] for w, t in takes.items()}
    sel = {r["word_id"]: r for r in csv.DictReader(open(SELECT, encoding="utf-8"))}
    assert set(sel) == set(dup), sorted(set(sel) ^ set(dup))
    st, pair, mix = [], [], []
    for wid in sorted(dup, key=int):
        r = sel[wid]
        second = takes[wid][1] if len(takes[wid]) == 2 else dup[wid]
        pair += [dup[wid], second]
        if r["use"] == "yes":
            assert (LM / r["npz_path"]).exists(), r["npz_path"]
            row = {"word_id": wid, "english_label": r["english_label"], "npz_path": r["npz_path"],
                   "start_frame": int(r["start_frame"]), "end_frame": int(r["end_frame"]), "signer": r["signer"]}
            st.append(row)
            mix += [dup[wid], row]
        else:
            assert r["use"] == "no", r
            st.append(dup[wid])
            mix += [dup[wid], second]
    write(ROOT / "configs" / "st_dup_takes.csv", [dup[w] for w in sorted(dup, key=int)])
    write(ROOT / "configs" / "st_train.csv", st)
    write(ROOT / "configs" / "st_pair.csv", pair)
    write(ROOT / "configs" / "st_mix.csv", mix)
    print(f"words with one dictionary take after dedupe: {sorted(t[0]['english_label'] for t in takes.values() if len(t) == 1)}")
    print(f"Spreadthesign clips used: {sum(r['use'] == 'yes' for r in sel.values())} of 100 words")


if __name__ == "__main__":
    main()
