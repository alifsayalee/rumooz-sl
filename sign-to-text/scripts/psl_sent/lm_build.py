r"""Build the word-order model (trigram, rumooz_ml/psl_sent/lm.py) from the written sentences.

    .venv\Scripts\python -I scripts\psl_sent\lm_build.py [--text data/sentences/psl_sentences_v0.jsonl] \
        [--vocab configs/psl_sent/b_vocab.json] [--out data/sentences/psl_lm_v0.npz]

Text: ONLY data/sentences/psl_sentences_v0.jsonl (the generated text written before any ban), field `lemmas`.
Not the training pools of configs/psl_sent/b_pools or c_pools (the 14 real test sentences were taken out of those
on purpose, which would make the model punish exactly those sentences), and never a test label file.
A sentence with a lemma outside the model's token list is left out (counted and printed).
Every 100th line (line number % 100 == 99) is held back: it is not counted, and the perplexity is measured on it.
Reads the vocabulary file only. Writes one .npz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_data import load_vocab_tokens  # noqa: E402
from rumooz_ml.psl_sent.lm import NGramLM  # noqa: E402

HELD_MOD, HELD_REM = 100, 99


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=str(ROOT / "data/sentences/psl_sentences_v0.jsonl"))
    ap.add_argument("--vocab", default=None, help="default configs/psl_sent/b_vocab.json")
    ap.add_argument("--out", default=str(ROOT / "data/sentences/psl_lm_v0.npz"))
    ap.add_argument("--floor", type=float, default=0.01)
    a = ap.parse_args(argv)
    t0 = time.time()
    tokens = load_vocab_tokens(ROOT, a.vocab)
    idx = {t: i for i, t in enumerate(tokens)}
    held: list[tuple] = []
    st = {"lines": 0, "train": 0, "oov": 0, "held_oov": 0}
    oov_words: Counter = Counter()

    def stream():
        """Yields the counted sentences as index lists (streamed: the file is ~190 MB)."""
        with open(a.text, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                st["lines"] += 1
                lem = json.loads(line)["lemmas"]
                ids = [idx.get(t) for t in lem]
                is_held = i % HELD_MOD == HELD_REM
                if None in ids:
                    oov_words.update(t for t in lem if t not in idx)
                    st["held_oov" if is_held else "oov"] += 1
                    continue
                if is_held:
                    held.append(tuple(lem))
                else:
                    st["train"] += 1
                    yield ids

    meta = {"text": Path(a.text).name, "held_rule": f"line % {HELD_MOD} == {HELD_REM}",
            "built": time.strftime("%Y-%m-%d %H:%M")}
    from rumooz_ml.psl_sent.lm import count_ngrams
    uni, bk, bc, tk, tc = count_ngrams(stream(), len(tokens))
    n_left = st["oov"] + st["held_oov"]
    print(f"text: {st['lines']:,} sentences; left out for a word outside the token list: {n_left:,} "
          f"({100 * n_left / st['lines']:.2f} %), {len(oov_words)} such words, most common "
          f"{oov_words.most_common(6)}")
    print(f"counted: {st['train']:,} sentences; held back (every {HELD_MOD}th line): {len(held):,} usable "
          f"(+{st['held_oov']} left out)")
    meta.update({"sentences_counted": st["train"], "held_back": len(held), "left_out_oov": n_left})
    lm = NGramLM(tokens, uni, bk, bc, tk, tc, floor=a.floor, meta=meta)
    used = int((lm.uni[: lm.V] > 0).sum())
    print(f"counts: {int(lm.uni.sum()):,} words incl. </s>; token types seen {used:,} of {lm.V:,}; "
          f"bigram types {len(lm.bi_keys):,}; trigram types {len(lm.tri_keys):,}; "
          f"discounts D2 {lm.d2:.3f}, D3 {lm.d3:.3f}; floor {lm.floor}")
    # perplexity on the held-back lines (each word and the end symbol)
    tot, n = 0.0, 0
    for s in held:
        tot += lm.sentence_logp([lm.index[t] for t in s])
        n += len(s) + 1
    ppl = math.exp(-tot / n)
    lm.meta["heldout_perplexity"] = ppl
    lm.meta["heldout_words"] = n
    # reference: unigram-only perplexity on the same lines
    with np.errstate(divide="ignore"):
        lp1 = np.log(lm.p1)
    u = -sum(lp1[lm.index[t]] for s in held for t in s) - len(held) * lp1[lm.eos]
    print(f"held-back perplexity: trigram {ppl:.2f}, unigram only {math.exp(u / n):.2f} ({n:,} words incl. </s>)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    lm.save(a.out)
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s; "
          f"token list sha256 {lm.sha[:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
