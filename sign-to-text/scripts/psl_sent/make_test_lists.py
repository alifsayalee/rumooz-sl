r"""Write the fixed fold files of stage A (PSL_SENTENCE_PLAN.md v2, sections 3 and 9) into configs/psl_sent/folds/.

    .venv\Scripts\python -I scripts\psl_sent\make_test_lists.py

Reads only: data/manifests/hfad_index.csv, data/raw/slt_parallel_texts/pk-sentence-mapping.json and the
sentence file (data/sentences/psl_sentences_hfad_v0.jsonl). It opens no point file.

Writes:
  vocab.json                 the 775 single signs (output index = position + 1; 0 = CTC blank)
  banned_sequences.json      the 10 real sign sequences (training never emits them)
  real_sentences.json        the 13 real sentence entries, with their sign lists where known
  fold<k>_forbidden.txt      key <TAB> path of every file training must never open (test person + 39 real clips)
  fold<k>_tests.json         test 1 (10 real sentences of the test person), the 3 unscored ones, test 3
                             (775 single signs, whole clips), test 4 (20 real sentences of the training people)
  fold<k>_test2.jsonl        test 2: 1,000 written-order + 1,000 random-order sentences of the test person
  contained_runs.json        per real test sentence: training sentences that contain it as a run of signs
  lists_manifest.json        SHA-256 of every input and output, sentence-file counts
Without the sentence file everything except test 2 and contained_runs.json is written, and the exit code is 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent import schema as S  # noqa: E402
from rumooz_ml.psl_sent.compose import contained_runs, load_sentences  # noqa: E402
from rumooz_ml.psl_sent.folds import (BanList, banned_sequences, read_hfad_glosses, read_real_sentences,  # noqa: E402
                                      train_signers, vocabulary, write_guard_files)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def test_lists(fold: int, vocab, real) -> dict:
    test = S.FOLD_TEST_SIGNER[fold]
    out = {"fold": fold, "fold_name": S.FOLD_NAME[fold], "test_signer": test,
           "train_signers": train_signers(fold), "test1": [], "test1_unscored": [], "test3": [], "test4": []}
    for r in real:
        k = S.clip_key(test, r.gloss)
        if r.components:
            out["test1"].append({"id": k, "key": k, "signer": test, "ref": r.components})
        else:
            out["test1_unscored"].append({"id": k, "key": k, "signer": test, "ref": None})
    for g in vocab:
        k = S.clip_key(test, g)
        out["test3"].append({"id": k, "key": k, "signer": test, "ref": [g]})
    for s in train_signers(fold):
        for r in real:
            if r.components:
                k = S.clip_key(s, r.gloss)
                out["test4"].append({"id": k, "key": k, "signer": s, "ref": r.components})
    return out


def test2_sentences(sentences, vocab, seed: int, n: int):
    """The same written / random lists for every fold (only the person differs)."""
    uniq = list(dict.fromkeys(sentences))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(uniq), size=n, replace=len(uniq) < n)
    written = [list(uniq[i]) for i in idx]
    rand = []
    for w in written:                       # random order: random signs, same length as its written partner
        j = rng.choice(len(vocab), size=len(w), replace=False)
        rand.append([vocab[i] for i in j])
    return written, rand


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / S.FOLDS_DIR))
    ap.add_argument("--sentences", default=str(ROOT / S.SENTENCES))
    ap.add_argument("--seed", type=int, default=S.TEST2_SEED)
    ap.add_argument("--n2", type=int, default=S.TEST2_N)
    a = ap.parse_args(argv)
    out = Path(a.out)
    glosses = read_hfad_glosses(ROOT)
    real = read_real_sentences(ROOT)
    vocab = vocabulary(glosses, real)
    banned = banned_sequences(real)
    print(f"HFAD glosses {len(glosses)}, real sentences {len(real)} ({len(banned)} with a sign list), "
          f"vocabulary {len(vocab)}")
    if len(glosses) != S.N_ENTRIES or len(real) != 13 or len(banned) != 10 or len(vocab) != 775:
        print("WARNING: counts differ from the plan (788 / 13 / 10 / 775)")
    written = write_guard_files(out, glosses, real)
    for fold in S.FOLD_TEST_SIGNER:
        t = test_lists(fold, vocab, real)
        p = out / S.f_tests(fold)
        p.write_text(json.dumps(t, indent=1), encoding="utf-8")
        written[f"tests{fold}"] = p
        print(f"fold {fold} ({S.FOLD_TEST_SIGNER[fold]}): test1 {len(t['test1'])}, unscored {len(t['test1_unscored'])}, "
              f"test3 {len(t['test3'])}, test4 {len(t['test4'])}")
    manifest = {"inputs": {}, "outputs": {}, "test2_seed": a.seed, "test2_n_per_kind": a.n2}
    for rel in (S.HFAD_INDEX, S.SENTENCE_MAPPING):
        manifest["inputs"][rel] = sha256(ROOT / rel)
    sent_path = Path(a.sentences)
    code = 0
    if sent_path.exists():
        manifest["inputs"][str(sent_path)] = sha256(sent_path)
        ban = BanList(banned)
        sentences, counts = load_sentences(sent_path, vocab, ban)
        manifest["sentence_counts"] = counts
        print(f"sentences: {counts['lines']} lines, kept {counts['kept']}, dropped: no sign {counts['no_sign']}, "
              f"length {counts['bad_length']}, banned {counts['banned']}")
        if not sentences:
            print("ERROR: no usable sentence")
            return 1
        w, r = test2_sentences(sentences, vocab, a.seed, a.n2)
        for fold in S.FOLD_TEST_SIGNER:
            test = S.FOLD_TEST_SIGNER[fold]
            p = out / S.f_test2(fold)
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                for kind, lst in (("written", w), ("random", r)):
                    for i, gl in enumerate(lst):
                        f.write(json.dumps({"id": f"{kind[0]}{i:04d}", "kind": kind, "signer": test, "ref": gl,
                                            "keys": [S.clip_key(test, g) for g in gl]}) + "\n")
            written[f"test2_{fold}"] = p
        cr = {" ".join(b): contained_runs(sentences, b) for b in banned}
        p = out / S.F_CONTAINED
        p.write_text(json.dumps({"note": "training sentences (after filtering, duplicates counted) that contain "
                                         "each real test sentence as a run of signs; reported, not acted on",
                                 "counts": cr}, indent=1), encoding="utf-8")
        written["contained"] = p
        print("contained runs:", cr)
    else:
        print(f"TEST 2 NOT WRITTEN: sentence file {sent_path} does not exist yet")
        code = 2
    for name, p in written.items():
        manifest["outputs"][Path(p).name] = sha256(Path(p))
    (out / S.F_LISTS_MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {len(written)} files to {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
