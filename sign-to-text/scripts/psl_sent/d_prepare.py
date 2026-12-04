r"""Stage D lists (PSL_SENTENCE_PLAN.md, Addendum 15, D.2 and D.3), written before any stage-D training.

    .venv\Scripts\python -I scripts\psl_sent\d_prepare.py

Reads only file and folder NAMES (no point file is opened):
  W34 words and persons  D:\tools\rumooz_night\words34\points\<word>\Person_0xx_sample_NN.npz  (--w34)
  WLPSL words            data/raw/wlpsl/WLPSL/Videos/<word>/  (--wlpsl-videos; the folders the videos come from)
  the stage-C sign list  configs/psl_sent/b_vocab.json (not changed)
Writes:
  configs/psl_sent/d_words.csv     every W34 word and every WLPSL word: source_set, word, token, kind, reason (D.2)
  configs/psl_sent/d_vocab.json    b_vocab.json with the w34: outputs appended (same format, old indices unchanged)
  configs/psl_sent/d_signers.json  D.3: Person_009 training; the other 33 sorted, shuffled with
                                   numpy default_rng(20261204) (Generator.permutation), first 8 = test signers;
                                   clips per signer, words per signer, words without a test-signer clip
Prints the counts. Refuses (exit 2) when a file exists already and --force is not given.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.psl_sent.b_data import sha256_file  # noqa: E402
from rumooz_ml.psl_sent.d_data import (D_SIGNERS, D_VOCAB, D_WORDS, SRC_W34, SRC_WLPSL, d_vocab_doc,  # noqa: E402
                                       person_of_file, split_signers, word_rows, write_words)

W34_DIR = r"D:\tools\rumooz_night\words34\points"
WLPSL_VIDEOS = "data/raw/wlpsl/WLPSL/Videos"


def w34_files(d: Path) -> list[tuple[str, str]]:
    """(word, file name) of every W34 point file."""
    return sorted((p.parent.name, p.name) for p in d.glob("*/*.npz"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w34", default=W34_DIR)
    ap.add_argument("--wlpsl-videos", default=str(ROOT / WLPSL_VIDEOS))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--out-words", default=str(ROOT / D_WORDS))
    ap.add_argument("--out-vocab", default=str(ROOT / D_VOCAB))
    ap.add_argument("--out-signers", default=str(ROOT / D_SIGNERS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    outs = [Path(a.out_words), Path(a.out_vocab), Path(a.out_signers)]
    if any(p.exists() for p in outs) and not a.force:
        print(f"REFUSED: {[str(p) for p in outs if p.exists()]} exist (add --force to write them again)")
        return 2
    files = w34_files(Path(a.w34))
    if not files:
        print(f"REFUSED: no W34 point file under {a.w34}")
        return 2
    wl_words = sorted(p.name for p in Path(a.wlpsl_videos).iterdir() if p.is_dir())
    b = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    w34_words = sorted({w for w, _ in files})
    rows = word_rows(b["tokens"], w34_words, wl_words)
    tok = {r["word"]: r["token"] for r in rows if r["source_set"] == SRC_W34}

    # D.3
    persons = Counter(person_of_file(f) for _, f in files)
    sp = split_signers(persons)
    test = set(sp["test"])
    words_of = defaultdict(set)
    for w, f in files:
        words_of[person_of_file(f)].add(w)
    test_clips = sum(persons[p] for p in sp["test"])
    words_with_test = {w for p in sp["test"] for w in words_of[p]}
    words_with_train = {w for p in sp["training"] for w in words_of[p]}
    sp.update({
        "rule": "PSL_SENTENCE_PLAN.md Addendum 15, D.3: Person_009 always training; the other persons sorted by name, "
                "order = numpy.random.default_rng(20261204).permutation(33) of that sorted list; first 8 = test",
        "source": str(a.w34), "n_files": len(files), "n_persons": len(persons),
        "clips_per_signer": dict(sorted(persons.items())),
        "words_per_signer": {p: len(words_of[p]) for p in sorted(persons)},
        "test_clips": test_clips, "training_clips": len(files) - test_clips,
        "words_without_test_signer_clip": sorted(set(w34_words) - words_with_test),
        "words_without_training_signer_clip": sorted(set(w34_words) - words_with_train),
    })
    # clips per output token, training / test signers (recorded in d_vocab.json)
    per_tok = defaultdict(lambda: {"training": 0, "test": 0})
    for w, f in files:
        per_tok[tok[w]]["test" if person_of_file(f) in test else "training"] += 1
    doc = d_vocab_doc(b, sha256_file(a.vocab), rows, {t: per_tok[t] for t in sorted(per_tok)})
    write_words(a.out_words, rows)
    Path(a.out_vocab).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    Path(a.out_signers).write_text(json.dumps(sp, indent=1), encoding="utf-8")

    kinds = Counter((r["source_set"], r["kind"]) for r in rows)
    print(f"W34: {len(w34_words)} words, {len(files)} files, {len(persons)} persons | shared {kinds[(SRC_W34, 'shared')]}, "
          f"own {kinds[(SRC_W34, 'own')]}")
    print("  own outputs:", [(r["word"], r["reason"]) for r in rows if r["source_set"] == SRC_W34 and r["kind"] == "own"])
    print(f"WLPSL: {len(wl_words)} words | shared {kinds[(SRC_WLPSL, 'shared')]}, left out {kinds[(SRC_WLPSL, 'left_out')]}")
    print("  left out:", [(r["word"], r["reason"]) for r in rows if r["source_set"] == SRC_WLPSL and r["kind"] == "left_out"])
    print(f"sign list: {len(b['tokens'])} -> {doc['n_tokens']} tokens (+{len(doc['stage_d']['w34_tokens'])})")
    print(f"test signers {sp['test']} ({test_clips} clips); training {len(sp['training'])} signers "
          f"({sp['training_clips']} clips); words without a test-signer clip: {sp['words_without_test_signer_clip']}")
    for p in outs:
        print(f"wrote {p} sha256 {sha256_file(p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
