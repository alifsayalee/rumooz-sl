"""A word-order model (trigram) over the CTC model's own token list, for shallow fusion at decoding time.

Symbols: the model's tokens keep their positions 0 .. V-1 (output index of the CTC head minus 1); V = sentence
start <s> (history only, never predicted), V + 1 = sentence end </s>. Every history is padded with two <s>.

Smoothing (interpolated absolute discounting, fixed, documented):
    P1(w)       = (1 - floor) * c(w) / N + floor / (V + 1)                (uniform floor over tokens + </s>)
    P2(w | v)   = (c(v w) - D2)+ / c(v .) + D2 * n(v .) / c(v .) * P1(w)    (P1 when c(v .) = 0)
    P3(w | u v) = (c(u v w) - D3)+ / c(u v .) + D3 * n(u v .) / c(u v .) * P2(w | v)   (P2 when c(u v .) = 0)
c = counts in the text, n(h .) = number of different words seen after history h, D = Ney's estimate
n1 / (n1 + 2 n2) of each order (n1, n2 = number of different n-grams seen once / twice), stored in the file.
Each level sums to 1 over the V tokens plus </s> (the tests check it).

File: one .npz (no pickle) with the token list, its SHA-256, unigram counts and the sorted bigram / trigram keys
(key = ((u * (V + 2)) + v) * (V + 2) + w as int64) with their counts.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

BOS, EOS = "<s>", "</s>"


def token_hash(tokens: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(tokens), ensure_ascii=False).encode("utf-8")).hexdigest()


def ney_discount(counts: np.ndarray) -> float:
    n1 = int((counts == 1).sum())
    n2 = int((counts == 2).sum())
    if n1 == 0:
        return 0.5
    return float(min(max(n1 / (n1 + 2 * n2), 0.05), 0.95))


def count_ngrams(sentences: Iterable[Sequence[int]], n_tokens: int):
    """sentences: token index lists (0 .. n_tokens-1). -> (unigram counts (V+2,), bigram keys, counts,
    trigram keys, counts), keys sorted and unique."""
    V1 = n_tokens + 2
    bos, eos = n_tokens, n_tokens + 1
    import array
    flat = array.array("q")
    for s in sentences:
        flat.extend((bos, bos))
        flat.extend(s)
        flat.append(eos)
    a = np.frombuffer(flat, dtype=np.int64) if len(flat) else np.zeros(0, np.int64)
    pos = np.nonzero(a != bos)[0]
    w, v, u = a[pos], a[pos - 1], a[pos - 2]
    uni = np.bincount(w, minlength=V1).astype(np.int64)
    bk, bc = np.unique(v * V1 + w, return_counts=True)
    tk, tc = np.unique((u * V1 + v) * V1 + w, return_counts=True)
    return uni, bk.astype(np.int64), bc.astype(np.int64), tk.astype(np.int64), tc.astype(np.int64)


class NGramLM:
    def __init__(self, tokens: Sequence[str], uni: np.ndarray, bi_keys: np.ndarray, bi_counts: np.ndarray,
                 tri_keys: np.ndarray, tri_counts: np.ndarray, d2: float | None = None, d3: float | None = None,
                 floor: float = 0.01, meta: dict | None = None, cache_size: int = 2048):
        self.tokens = list(tokens)
        self.V = len(self.tokens)
        self.V1 = self.V + 2
        self.bos, self.eos = self.V, self.V + 1
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.uni = np.asarray(uni, np.int64)
        self.bi_keys, self.bi_counts = np.asarray(bi_keys, np.int64), np.asarray(bi_counts, np.int64)
        self.tri_keys, self.tri_counts = np.asarray(tri_keys, np.int64), np.asarray(tri_counts, np.int64)
        self.d2 = ney_discount(self.bi_counts) if d2 is None else float(d2)
        self.d3 = ney_discount(self.tri_counts) if d3 is None else float(d3)
        self.floor = float(floor)
        self.meta = dict(meta or {})
        self.sha = token_hash(self.tokens)
        out = np.ones(self.V1, bool)
        out[self.bos] = False
        self.out_mask = out  # tokens + </s>: the space the probabilities sum to 1 over
        c = self.uni.astype(np.float64) * out
        n = c.sum()
        p1 = np.zeros(self.V1)
        p1[out] = self.floor / out.sum() + ((1 - self.floor) * c[out] / n if n > 0 else (1 - self.floor) / out.sum())
        self.p1 = p1
        self._p2: OrderedDict = OrderedDict()
        self._lp3: OrderedDict = OrderedDict()
        self.cache_size = cache_size

    # ------------------------------------------------------------------ building
    @classmethod
    def from_sentences(cls, sentences: Iterable[Sequence[str]], tokens: Sequence[str], floor: float = 0.01,
                       meta: dict | None = None) -> "NGramLM":
        """Sentences of token strings; a sentence with a word outside `tokens` must be removed by the caller
        (raises KeyError)."""
        idx = {t: i for i, t in enumerate(tokens)}
        uni, bk, bc, tk, tc = count_ngrams(([idx[t] for t in s] for s in sentences), len(tokens))
        return cls(tokens, uni, bk, bc, tk, tc, floor=floor, meta=meta)

    # ------------------------------------------------------------------ probabilities
    def _slice(self, keys, counts, h):
        lo = np.searchsorted(keys, h * self.V1)
        hi = np.searchsorted(keys, (h + 1) * self.V1)
        return keys[lo:hi] - h * self.V1, counts[lo:hi]

    def p2_vec(self, v: int) -> np.ndarray:
        p = self._p2.get(v)
        if p is not None:
            self._p2.move_to_end(v)
            return p
        w, c = self._slice(self.bi_keys, self.bi_counts, v)
        if len(c) == 0:
            p = self.p1
        else:
            tot = float(c.sum())
            p = self.p1 * (self.d2 * len(c) / tot)
            p[w] += (c - self.d2) / tot
        self._p2[v] = p
        if len(self._p2) > self.cache_size:
            self._p2.popitem(last=False)
        return p

    def p3_vec(self, u: int, v: int) -> np.ndarray:
        p2 = self.p2_vec(v)
        w, c = self._slice(self.tri_keys, self.tri_counts, u * self.V1 + v)
        if len(c) == 0:
            return p2
        tot = float(c.sum())
        p = p2 * (self.d3 * len(c) / tot)
        p[w] += (c - self.d3) / tot
        return p

    def logp_vec(self, u: int, v: int) -> np.ndarray:
        """log P(w | u v) for every w (index V = <s> gets -inf). Cached."""
        key = (u, v)
        lp = self._lp3.get(key)
        if lp is not None:
            self._lp3.move_to_end(key)
            return lp
        with np.errstate(divide="ignore"):
            lp = np.log(self.p3_vec(u, v))
        self._lp3[key] = lp
        if len(self._lp3) > self.cache_size:
            self._lp3.popitem(last=False)
        return lp

    def history(self, prev: Sequence[int]) -> tuple[int, int]:
        h = [self.bos, self.bos] + list(prev[-2:])
        return h[-2], h[-1]

    def logp(self, nxt: int, prev: Sequence[int] = ()) -> float:
        """log P(next | the words before it in the sentence); next may be self.eos."""
        return float(self.logp_vec(*self.history(prev))[nxt])

    def sentence_logp(self, ids: Sequence[int]) -> float:
        s, prev = 0.0, []
        for w in list(ids) + [self.eos]:
            s += self.logp(w, prev)
            prev.append(w)
        return s

    # ------------------------------------------------------------------ file
    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, tokens=np.array(self.tokens), token_sha256=np.array(self.sha),
                            uni=self.uni, bi_keys=self.bi_keys, bi_counts=self.bi_counts.astype(np.int32),
                            tri_keys=self.tri_keys, tri_counts=self.tri_counts.astype(np.int32),
                            d2=np.array(self.d2), d3=np.array(self.d3), floor=np.array(self.floor),
                            meta=np.array(json.dumps(self.meta, ensure_ascii=False)))

    @classmethod
    def load(cls, path: str | Path) -> "NGramLM":
        with np.load(path, allow_pickle=False) as z:
            tokens = [str(t) for t in z["tokens"]]
            lm = cls(tokens, z["uni"], z["bi_keys"], z["bi_counts"].astype(np.int64), z["tri_keys"],
                     z["tri_counts"].astype(np.int64), d2=float(z["d2"]), d3=float(z["d3"]),
                     floor=float(z["floor"]), meta=json.loads(str(z["meta"])))
            stored = str(z["token_sha256"])
        if stored != lm.sha:
            raise ValueError(f"{path}: token list hash in the file does not match its tokens")
        return lm

    def check_tokens(self, tokens: Sequence[str]) -> None:
        if token_hash(tokens) != self.sha:
            raise ValueError("the word-order model was built for another token list")
