r"""Stage B written sentences from the sentence writer (scripts/psl_sent/sentences.py, not edited), restricted to
the lemmas that have a training clip, with the ban on the 14 real labels (Addendum 7 v2, B.3).

`make_pool(seed, lemmas, ban, n)` draws from sentences.iter_sentences(seed, vocabulary=<restricted>) until n
sentences are kept. A sentence is dropped (and counted) when it contains a banned run, or a lemma without a clip.
Files the writer reads at run time (all relative to the repo root; sent_common.ROOT / sent_vocab.ROOT = the
folder two levels above this script):
  data/manifests/psl_word_table.csv, data/manifests/psl_full_index.csv, data/manifests/hfad_index.csv,
  data/raw/slt_parallel_texts/pk-dictionary-mapping.json, configs/match_table_psl_hfad_signspeak.csv
(sentences.py's own BanList and test CSV are used only by its command-line main, not by iter_sentences).
Standard library only (sentences.py, sent_common.py, sent_lexicon.py, sent_vocab.py).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sent_vocab as sv  # noqa: E402
import sentences as st  # noqa: E402

WRITER_FILES = ("data/manifests/psl_word_table.csv", "data/manifests/psl_full_index.csv",
                "data/manifests/hfad_index.csv", "data/raw/slt_parallel_texts/pk-dictionary-mapping.json",
                "configs/match_table_psl_hfad_signspeak.csv")
WRITER_CODE = ("scripts/psl_sent/sentences.py", "scripts/psl_sent/sent_common.py", "scripts/psl_sent/sent_lexicon.py",
               "scripts/psl_sent/sent_vocab.py")


def restricted_vocab(lemmas: set):
    v = sv.load_vocab()
    v.entries = {k: e for k, e in v.entries.items() if e["lemma"] in lemmas}
    return v


def make_pool(seed, lemmas: set, ban, n: int, max_draws: int | None = None, log=print):
    """-> (list of lemma tuples, counts). ban: b_data.BanRuns."""
    vocab = restricted_vocab(lemmas)
    it = st.iter_sentences(f"b-{seed}", vocabulary=vocab)
    out, counts, banned_by = [], Counter(), Counter()
    max_draws = max_draws or 20 * n
    while len(out) < n and counts["drawn"] < max_draws:
        rec = next(it)
        counts["drawn"] += 1
        seq = tuple(rec["lemmas"])
        if any(t not in lemmas for t in seq):
            counts["dropped_no_clip"] += 1
            continue
        r = ban.find(seq)
        if r is not None:
            counts["dropped_banned_run"] += 1
            banned_by[" ".join(r)] += 1
            continue
        out.append(seq)
        if log and len(out) % 20000 == 0:
            log(f"  sentence pool: {len(out)} of {n}")
    counts["kept"] = len(out)
    return out, {"counts": dict(counts), "banned_runs_hit": dict(banned_by), "vocabulary_entries": len(vocab)}


def pair_counts(sentences, pairs) -> dict:
    c = Counter()
    want = set(pairs)
    for s in sentences:
        for i in range(len(s) - 1):
            p = (s[i], s[i + 1])
            if p in want:
                c[" ".join(p)] += 1
    return {" ".join(p): c.get(" ".join(p), 0) for p in pairs}
