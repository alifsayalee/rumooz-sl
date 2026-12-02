r"""Stage B fixed lists (PSL_SENTENCE_PLAN.md, Addendum 7 v2, B.3), written before any training.

    .venv\Scripts\python -I scripts\psl_sent\b_make_test_lists.py [--pair-sample 200000]

Reads the stage-B pack's small columns (kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz), configs/psl_sent/
cslr_glosses.csv and configs/psl_sent/b_vocab.json. Writes configs/psl_sent/b_folds/:
  b_sets.json    per held-out set (R1, R2, R3): held-out sentences, training sentences, new words (checked against
                 the plan's lists: the script stops if they differ), the 14 labels and the banned runs
  b_test2.json   test 2: 20 % of the clips of each of the 14 sentences (round, at least 1), seed 20261202; a run
                 uses the lists of its 11 training sentences
  b_test5.json   test 5: 300 dictionary words (seed 20261203) whose video split cleanly into two repetitions and
                 that are not a word of any CSLR label: their SECOND repetition is held out of every training run
  b_pairs.json   (with --pair-sample N) in N written sentences of the writer (seed 0, the training vocabulary):
                 how many were dropped by the ban, and the counts of the allowed word pairs of the 14 labels
The test-5 list depends on the dictionary clips in the pack: write it again (and freeze it) once every chunk is in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_data import (B_FOLDS, F_SETS, F_TEST2, F_TEST5, PLAN_NEW_WORDS, SETS, TEST2_SEED,  # noqa: E402
                                       TEST2_SHARE, TEST5_N, TEST5_SEED, BanRuns, banned_runs, held_out,
                                       load_vocab_tokens, new_words, pack_columns, read_cslr, training_sentences)

PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(ROOT / PACK))
    ap.add_argument("--out", default=str(ROOT / B_FOLDS))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--pair-sample", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cs = read_cslr(ROOT)
    cols = pack_columns(a.pack)
    runs = banned_runs(cs)
    sets = {"labels": {n: list(s.tokens) for n, s in cs.items()},
            "banned_runs": sorted(" ".join(r) for r in runs), "sets": {}, "pack_sha256": sha256(Path(a.pack))}
    for r in SETS:
        nw = new_words(cs, r)
        allw = sorted({w for v in nw.values() for w in v})
        if set(allw) != PLAN_NEW_WORDS[r]:
            raise SystemExit(f"new words of {r} from the label file {allw} differ from the plan {sorted(PLAN_NEW_WORDS[r])}")
        sets["sets"][r] = {"held_out": held_out(cs, r), "training": training_sentences(cs, r),
                           "new_words": allw, "new_words_per_sentence": {str(k): v for k, v in nw.items()}}
        print(f"{r}: held out {held_out(cs, r)}, new words {allw}")
    (out / F_SETS).write_text(json.dumps(sets, indent=1), encoding="utf-8")
    # ---- test 2
    by_sent = defaultdict(list)
    for k, s, g in zip(cols["key"], cols["source"], cols["group"]):
        if str(s) == "cslr":
            by_sent[int(str(g).split(":")[1])].append(str(k))
    rng = np.random.default_rng(TEST2_SEED)
    t2 = {"seed": TEST2_SEED, "share": TEST2_SHARE, "clips": {}}
    for no in sorted(by_sent):
        ids = sorted(by_sent[no])
        n = max(1, int(round(TEST2_SHARE * len(ids))))
        t2["clips"][str(no)] = sorted(ids[i] for i in rng.choice(len(ids), n, replace=False))
    (out / F_TEST2).write_text(json.dumps(t2, indent=1), encoding="utf-8")
    print("test 2:", {k: len(v) for k, v in t2["clips"].items()})
    # ---- test 5
    label_words = {t for s in cs.values() for t in s.tokens}
    vids = defaultdict(dict)
    for k, s, lem, g, rep in zip(cols["key"], cols["source"], cols["lemma"], cols["group"], cols["repetition"]):
        if str(s) == "dict":
            vids[str(g)][int(rep)] = (str(k), str(lem))
    by_lemma = {}
    for g in sorted(vids):
        reps = vids[g]
        if set(reps) == {1, 2}:
            lem = reps[2][1]
            if lem not in label_words and lem not in by_lemma:
                by_lemma[lem] = {"lemma": lem, "group": g, "clip_id": reps[2][0], "kept_in_training": reps[1][0]}
    cand = sorted(by_lemma)
    rng = np.random.default_rng(TEST5_SEED)
    pick = sorted(cand[i] for i in rng.choice(len(cand), min(TEST5_N, len(cand)), replace=False)) if cand else []
    t5 = {"seed": TEST5_SEED, "n_wanted": TEST5_N, "n": len(pick), "candidates": len(cand),
          "items": [by_lemma[l] for l in pick]}
    (out / F_TEST5).write_text(json.dumps(t5, indent=1), encoding="utf-8")
    print(f"test 5: {len(pick)} of {TEST5_N} wanted (candidates {len(cand)})"
          + ("" if len(pick) == TEST5_N else "  NOT ENOUGH DICTIONARY WORDS YET: write the lists again when all chunks are in"))
    # ---- pair counts in written sentences
    if a.pair_sample:
        from b_sentence_pool import make_pool, pair_counts
        toks = load_vocab_tokens(ROOT, a.vocab)
        lemmas = {t for t in toks if not t.startswith("cslr:")}
        sents, info = make_pool(0, lemmas, BanRuns(runs), a.pair_sample, log=print)
        pairs = []
        for s in cs.values():
            for i in range(len(s.tokens) - 1):
                p = tuple(s.tokens[i:i + 2])
                if p not in runs and p not in pairs:
                    pairs.append(p)
        res = {"sample": len(sents), **info, "allowed_pair_counts": pair_counts(sents, pairs)}
        (out / "b_pairs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
