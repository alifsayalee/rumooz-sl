r"""Stage B written sentences, built ONCE per seed on the laptop and shipped as a file (Addendum 7 v2, review item 9).

    .venv\Scripts\python -I scripts\psl_sent\b_sentence_pool.py [--seeds 0 1] [--n 100000]

Draws from the sentence writer (scripts/psl_sent/sentences.py, not edited): iter_sentences("b-<seed>", vocabulary =
the writer's word-table vocabulary restricted to the lemmas that have a single-sign clip usable inside a sentence in
the stage-B pack; lemmas go through b_data.alias, so `me` is i (me)). It refuses unless the writer's vocabulary mode
is "word_table". A sentence is dropped (and counted) when it contains a banned run (the 14 CSLR labels, also without
their leading `what`, expanded over the synonyms) or equals an HFAD real sentence (b_data.make_ban), or has a lemma
without such a clip. Writes configs/psl_sent/b_pools/b_pool_seed<k>.json.gz: the sentences plus the SHA-256 of the
vocabulary file, the pack and the clip index they were made for; b_train_run.py refuses a pool made for other files.
It also writes b_pairs.json: the counts of the allowed word pairs of the 14 labels over all seeds' sentences
(2 x 100,000 = 200,000 written sentences).

Files the writer reads at run time (relative to the repo root; sent_common.ROOT / sent_vocab.ROOT = two levels above
this script): data/manifests/psl_word_table.csv, data/manifests/psl_full_index.csv, data/manifests/hfad_index.csv,
data/raw/slt_parallel_texts/pk-dictionary-mapping.json, configs/match_table_psl_hfad_signspeak.csv. Standard library
only (sentences.py, sent_common.py, sent_lexicon.py, sent_vocab.py).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import sent_vocab as sv  # noqa: E402
import sentences as st  # noqa: E402

from rumooz_ml.psl_sent.b_data import (WHOLE_VIDEO_FLAGS, alias, make_ban, pack_columns, read_cslr,  # noqa: E402
                                       sha256_file)

POOL_DIR = "configs/psl_sent/b_pools"
PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
VOCAB = "configs/psl_sent/b_vocab.json"
WRITER_FILES = ("data/manifests/psl_word_table.csv", "data/manifests/psl_full_index.csv",
                "data/manifests/hfad_index.csv", "data/raw/slt_parallel_texts/pk-dictionary-mapping.json",
                "configs/match_table_psl_hfad_signspeak.csv")
WRITER_CODE = ("scripts/psl_sent/sentences.py", "scripts/psl_sent/sent_common.py", "scripts/psl_sent/sent_lexicon.py",
               "scripts/psl_sent/sent_vocab.py")


def pool_path(pool_dir: str | Path, seed: int) -> Path:
    return Path(pool_dir) / f"b_pool_seed{seed}.json.gz"


def restricted_vocab(lemmas: set):
    v = sv.load_vocab()
    if v.mode != "word_table":
        raise SystemExit(f"REFUSED: the writer's vocabulary is in mode {v.mode!r}, not 'word_table'")
    keep = {}
    for k, e in v.entries.items():
        lem = alias(e["lemma"])
        if lem in lemmas:
            keep[k] = dict(e, lemma=lem)
    v.entries = keep
    return v


def make_pool(seed, lemmas: set, ban, n: int, max_draws: int | None = None, log=print):
    """-> (list of lemma tuples, info). ban: b_data.BanRuns (runs + exact)."""
    vocab = restricted_vocab(lemmas)
    it = st.iter_sentences(f"b-{seed}", vocabulary=vocab)
    out, counts, banned_by = [], Counter(), Counter()
    max_draws = max_draws or 20 * n
    while len(out) < n and counts["drawn"] < max_draws:
        rec = next(it)
        counts["drawn"] += 1
        seq = tuple(alias(t) for t in rec["lemmas"])
        if any(t not in lemmas for t in seq):
            counts["dropped_no_clip"] += 1
            continue
        r = ban.find(seq)
        if r is not None:
            counts["dropped_banned"] += 1
            banned_by[" ".join(r)] += 1
            continue
        out.append(seq)
        if log and len(out) % 20000 == 0:
            log(f"  seed {seed}: {len(out)} of {n}")
    counts["kept"] = len(out)
    return out, {"counts": dict(counts), "banned_hit": dict(banned_by), "vocabulary_entries": len(vocab)}


def pair_counts(sentences, pairs) -> dict:
    c = Counter()
    want = set(pairs)
    for s in sentences:
        for i in range(len(s) - 1):
            if (s[i], s[i + 1]) in want:
                c[(s[i], s[i + 1])] += 1
    return {" ".join(p): c.get(p, 0) for p in pairs}


def sentence_lemmas(cols: dict, tokens: set) -> set:
    """Lemmas with at least one single-sign clip usable inside a sentence (not a whole un-split video)."""
    out = set()
    for s, lem, fl in zip(cols["source"], cols["lemma"], cols["flags"]):
        names = {f.split(":")[0] for f in str(fl).split(";") if f}
        if str(s) in ("dict", "hfad") and str(lem) in tokens and not (names & set(WHOLE_VIDEO_FLAGS)):
            out.add(str(lem))
    return out


def read_pool(path: str | Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--pack", default=str(ROOT / PACK))
    ap.add_argument("--vocab", default=str(ROOT / VOCAB))
    ap.add_argument("--out", default=str(ROOT / POOL_DIR))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(a.vocab, encoding="utf-8") as f:
        tokens = {t for t in json.load(f)["tokens"] if not t.startswith("cslr:")}
    cols = pack_columns(a.pack)
    lemmas = sentence_lemmas(cols, tokens)
    ban = make_ban(ROOT)
    head = {"vocab_sha256": sha256_file(a.vocab), "pack_sha256": sha256_file(a.pack),
            "index_sha256": cols["info"].get("index_sha256"), "n_lemmas": len(lemmas),
            "writer_files": {p: sha256_file(ROOT / p) for p in WRITER_FILES},
            "writer_code": {p: sha256_file(ROOT / p) for p in WRITER_CODE}}
    all_sents = []
    for seed in a.seeds:
        t0 = time.time()
        sents, info = make_pool(seed, lemmas, ban, a.n)
        secs = round(time.time() - t0, 1)
        if len(sents) < a.n:
            print(f"REFUSED: seed {seed}: only {len(sents)} of {a.n} sentences in {info['counts']['drawn']} draws")
            return 2
        doc = dict(head, seed=seed, n=len(sents), seconds=secs, **info, sentences=[list(s) for s in sents])
        p = pool_path(out, seed)
        with gzip.GzipFile(p, "wb", mtime=0) as f:
            f.write(json.dumps(doc).encode("utf-8"))
        print(f"seed {seed}: {len(sents)} sentences in {secs} s, {info['counts']} -> {p} ({p.stat().st_size / 1e6:.1f} MB)")
        all_sents += sents
    runs = make_ban(ROOT).runs
    pairs = []
    for s in read_cslr(ROOT).values():
        for i in range(len(s.tokens) - 1):
            pr = tuple(s.tokens[i:i + 2])
            if pr not in runs and pr not in pairs and not any(t.startswith("cslr:") for t in pr):
                pairs.append(pr)
    res = {"sentences": len(all_sents), "seeds": a.seeds, "allowed_pair_counts": pair_counts(all_sents, pairs)}
    (out / "b_pairs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("allowed pairs of the labels in", len(all_sents), "written sentences:", res["allowed_pair_counts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
