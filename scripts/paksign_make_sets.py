r"""Write the frozen PakSign test / training lists of docs/ml/PAKSIGN_TEST_PLAN.md (pairs CSV format).

    .venv\Scripts\python -I scripts\paksign_make_sets.py

Reads configs/paksign_words.csv (decision == use) and data/landmarks/paksign/manifest.csv; writes
  configs/paksign_test.csv               every PakSign clip of the used words, all 5 signers, whole clips
  configs/paksign_train_minus_P{k}.csv   the same clips without signer Pk (Version B, leave-one-signer-out)
  configs/paksign_dup_takes.csv          the used words' 2-shot dictionary takes, repeated to ~20 clips per word
                                         (pak_dup: same extra steps and class weight as the LOSO arms)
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
SIGNERS = ["P1", "P2", "P3", "P4", "P5"]
DUP_PER_WORD = 20
FIELDS = ["word_id", "english_label", "npz_path", "start_frame", "end_frame", "signer"]


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def main() -> None:
    words = [r for r in csv.DictReader(open(ROOT / "configs" / "paksign_words.csv", encoding="utf-8"))
             if r["decision"] == "use"]
    by_sign = {int(r["paksign_sign"]): r for r in words}
    man = list(csv.DictReader(open(LM / "paksign" / "manifest.csv", encoding="utf-8")))
    test = [{"word_id": by_sign[int(m["sign"])]["our_word_id"], "english_label": by_sign[int(m["sign"])]["english_label"],
             "npz_path": f"paksign/{m['sample']}.npz", "start_frame": "", "end_frame": "", "signer": m["signer"]}
            for m in man if int(m["sign"]) in by_sign]
    write(ROOT / "configs" / "paksign_test.csv", test)
    for p in SIGNERS:
        write(ROOT / "configs" / f"paksign_train_minus_{p}.csv", [r for r in test if r["signer"] != p])

    # the 2-shot takes the grid trains on (same splitter, overrides and dedupe as m6_joint_grid.yaml)
    ids = {r["our_word_id"] for r in words}
    pairs = [r for r in read_pairs(ROOT / "configs" / "test_pairs_100.csv", LM) if str(r["word_id"]) in ids]
    pool, _, _ = build_examples(pairs, with_test=False, log=lambda *a: None,
                                split_overrides=read_split_overrides(ROOT / "configs" / "split_overrides.csv"))
    takes = select_shots(pool, 2, seed=0, dedupe_duplicate_takes=True)
    for seed in (1, 2):  # 2 of 2 takes: the pick must not depend on the seed
        assert [(e.npz, e.start) for e in select_shots(pool, 2, seed, True)] == [(e.npz, e.start) for e in takes]
    dup = []
    for wid in sorted(ids):
        tk = [e for e in takes if e.word_id == wid]
        assert tk, wid
        for i in range(DUP_PER_WORD):
            e = tk[i % len(tk)]
            dup.append({"word_id": wid, "english_label": e.label,
                        "npz_path": e.npz.relative_to(LM).as_posix(), "start_frame": e.start, "end_frame": e.end,
                        "signer": "dictionary"})
    write(ROOT / "configs" / "paksign_dup_takes.csv", dup)


if __name__ == "__main__":
    main()
