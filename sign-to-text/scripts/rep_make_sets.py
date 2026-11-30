r"""Training and test lists of the person205 experiment (docs/ml/HFAD_REP_PLAN.md §3, §5), all in the pairs_csv
contract (word_id, english_label, npz_path, start_frame, end_frame, signer; start / end empty = whole clip).

    .venv\Scripts\python -I scripts\rep_make_sets.py

Training lists (extra_train of the grid; scripts/rep_common.py ARMS):
  configs/rep_train.csv     + 1 clip per word: the person205 clip cut by scripts/rep_trim.py (arm `rep`; 2-shot + it)
  configs/rep_pair_t.csv    2 per word: configs/st_pair.csv with every path mapped to its Tasks re-extraction
                            (tasks/<legacy path>, same start / end; arm `pair_t`, shots 0)
  configs/rep_dup_t.csv     3 per word: rep_pair_t's two + its take 1 again (arm `dup_t`, shots 0)
  configs/rep_rep_t.csv     3 per word: rep_pair_t's two + the cut person205 clip (arm `rep_t`, shots 0)
  (`dup` and `pair` use configs/st_dup_takes.csv and configs/st_pair.csv unchanged.)
Test lists (eval.extra_test_sets of the grid; `hfad` itself is the grid's test_on, configs/test_pairs_100.csv):
  configs/rep_test_hfad_t.csv    HFAD-old's 100 whole clips, Tasks points (tasks/hfad/...)
  configs/rep_test_hassan_t.csv  configs/hassan_test_pairs.csv, Tasks points (tasks/hassan/...), same start / end
  configs/rep_test_p205.csv      the 100 person205 clips, WHOLE (like hfad)
  configs/rep_test_p205_cut.csv  the same clips cut with the rep_trim.py range (descriptive only, plan §3)
The Tasks lists are built from the legacy lists by path mapping, never by re-splitting. Every Tasks file must exist
and keep the legacy file's frame indexing (rep_common.twin_problems: same frame count, width, height, fps and
timestamps): the script checks each one and writes no Tasks list if any is missing or differs. Uses no model and no score.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rep_common as rc  # noqa: E402

FIELDS = ["word_id", "english_label", "npz_path", "start_frame", "end_frame", "signer"]


def write(path: str, rows: list[dict]) -> None:
    with open(ROOT / path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} clips")


def by_word(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["word_id"], []).append(r)
    return out


def row(r: dict, npz: str | None = None, signer: str | None = None, whole: bool = False) -> dict:
    return {"word_id": r["word_id"], "english_label": r["english_label"], "npz_path": npz or rc.rel_npz(r["npz_path"]),
            "start_frame": "" if whole else r["start_frame"], "end_frame": "" if whole else r["end_frame"],
            "signer": signer or r.get("signer", "")}


def tasks_row(r: dict, signer: str | None = None) -> dict:
    return row(r, rc.to_tasks(r["npz_path"]), signer)


def non_tasks_lists() -> dict[str, list[dict]]:
    sel = rc.read_rows(rc.SELECT)
    assert len(sel) == 100 and len({r["word_id"] for r in sel}) == 100, len(sel)
    for r in sel:
        assert (rc.LANDMARKS / r["npz_path"]).is_file(), r["npz_path"]
        assert 0 <= int(r["start_frame"]) <= int(r["end_frame"]) < int(r["n_frames"]), r
    train = [row(r, signer="person205") for r in sorted(sel, key=lambda r: int(r["word_id"]))]
    p205 = [row(r, signer="person205", whole=True) for r in sel]          # test_pairs_100 order, whole clips
    p205_cut = [row(r, signer="person205") for r in sel]                  # the same clips, cut as for training
    return {"configs/rep_train.csv": train, "configs/rep_test_p205.csv": p205, "configs/rep_test_p205_cut.csv": p205_cut}


def tasks_lists() -> dict[str, list[dict]]:
    pair = by_word(rc.read_rows("configs/st_pair.csv"))
    dup = {r["word_id"]: r for r in rc.read_rows("configs/st_dup_takes.csv")}
    rep = {r["word_id"]: r for r in rc.read_rows("configs/rep_train.csv")}
    assert set(pair) == set(dup) == set(rep) and len(pair) == 100
    pair_t, dup_t, rep_t = [], [], []
    for w in sorted(pair, key=int):
        assert len(pair[w]) == 2 and rc.rel_npz(pair[w][0]["npz_path"]) == rc.rel_npz(dup[w]["npz_path"])             and (pair[w][0]["start_frame"], pair[w][0]["end_frame"]) == (dup[w]["start_frame"], dup[w]["end_frame"]), w
        two = [tasks_row(r) for r in pair[w]]                    # take 1 + take 2 (deduplicated words: take 1 twice)
        pair_t += two
        dup_t += two + [tasks_row(dup[w])]                      # + take 1 again
        rep_t += two + [row(rep[w])]                            # + the cut person205 clip
    hassan_t = [tasks_row(r, "hassan") for r in rc.read_rows("configs/hassan_test_pairs.csv")]
    hfad_t = [tasks_row(dict(r, signer="hfad_m1")) for r in rc.test_rows("hfad")]
    return {"configs/rep_pair_t.csv": pair_t, "configs/rep_dup_t.csv": dup_t, "configs/rep_rep_t.csv": rep_t,
            "configs/rep_test_hfad_t.csv": hfad_t, "configs/rep_test_hassan_t.csv": hassan_t}


def main() -> None:
    base = non_tasks_lists()
    for k, v in base.items():
        write(k, v)
    tl = tasks_lists()
    need = [r["npz_path"] for rs in tl.values() for r in rs if r["npz_path"].startswith(rc.TASKS_DIR + "/")]
    bad = rc.twin_problems(need)
    if bad:
        print(f"\nERROR: {len(bad)} Tasks files missing or not frame-aligned with the legacy files "
              f"(no Tasks list written):", file=sys.stderr)
        for b in bad[:20]:
            print("  " + b, file=sys.stderr)
        raise SystemExit(1)
    for k, v in tl.items():
        write(k, v)
    print(f"Tasks files used: {len(set(need))} (all present, frame indexing = legacy)")


if __name__ == "__main__":
    main()
