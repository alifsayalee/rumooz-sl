"""CTC prefix beam search with shallow fusion of the word-order model (rumooz_ml/psl_sent/lm.py). Pure numpy /
Python, one clip at a time, over the (T, V+1) log-probabilities of the CTC head (index 0 = blank, index i = token
i-1 of the model's token list, which is also the word-order model's index i-1).

    score(prefix) = log P_ctc(prefix) + alpha * log P_lm(prefix) + beta * len(prefix)
At the end, alpha * log P_lm(</s> | last two words) is added before the best prefix is chosen.

Pruning: at every step only the `topk` most likely tokens (plus blank) are possible; every other token is treated
as impossible at that step (also for the "same sign continues" path). `prune()` does this once, so the same
pruned clip can be decoded many times (tuning).

mode "sum" (default, the usual prefix beam search): the probabilities of all paths that give the same prefix are
added. mode "max": only the best path of each prefix counts; with beam 1 and alpha 0 this is exactly the greedy
best-path reading (the greedy path is the best path, so its prefix always ranks first). With "sum", beam 1 may
differ from greedy, because a prefix's merged probability can beat the single best path.
"""
from __future__ import annotations

import heapq
import math
from typing import Sequence

import numpy as np

NEG = float("-inf")


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def prune(logprobs: np.ndarray, topk: int = 20, blank: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T, V+1) log-probabilities -> (blank (T,), ids (T, k) best non-blank output indices, best first,
    vals (T, k) their log-probabilities)."""
    lp = np.asarray(logprobs)
    assert blank == 0, "only blank = 0"
    nb = lp[:, 1:]
    k = min(topk, nb.shape[1])
    part = np.argpartition(-nb, k - 1, axis=1)[:, :k]
    v = np.take_along_axis(nb, part, 1)
    order = np.argsort(-v, axis=1, kind="stable")
    ids = np.take_along_axis(part, order, 1) + 1
    vals = np.take_along_axis(v, order, 1)
    return lp[:, 0].astype(np.float64), ids.astype(np.int64), vals.astype(np.float64)


def greedy(logprobs: np.ndarray, blank: int = 0) -> list[int]:
    best = np.asarray(logprobs).argmax(-1)
    out, prev = [], None
    for i in best.tolist():
        if i != prev and i != blank:
            out.append(i)
        prev = i
    return out


def _lae(a: float, b: float) -> float:
    if a == NEG:
        return b
    if b == NEG:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def beam_search(logprobs: np.ndarray | None = None, *, pruned=None, lm=None, alpha: float = 0.0, beta: float = 0.0,
                beam: int = 8, topk: int = 20, mode: str = "sum", return_beams: bool = False):
    """Best output index sequence (1 .. V) for one clip. Give `logprobs` (T, V+1) or `pruned` (from prune()).
    return_beams: instead, {prefix tuple: log P_ctc(prefix)} of the final beams (for checks)."""
    if pruned is None:
        pruned = prune(logprobs, topk)
    blank_lp, ids, vals = pruned
    if mode == "sum":
        add = _lae
    elif mode == "max":
        add = max
    else:
        raise ValueError(mode)
    use_lm = lm is not None and alpha != 0.0
    lms: dict = {(): 0.0}  # prefix -> log P_lm(prefix) (without the end symbol)

    def lm_vec(prefix):
        h = (lm.bos, lm.bos) + tuple(i - 1 for i in prefix[-2:])
        return lm.logp_vec(h[-2], h[-1])  # cached inside the model

    beams: dict = {(): [0.0, NEG]}  # prefix -> [log P ending in blank, log P ending in its last token]
    T = len(blank_lp)
    for t in range(T):
        b_lp = float(blank_lp[t])
        cids = ids[t].tolist()
        cvals = vals[t].tolist()
        val_of = dict(zip(cids, cvals))
        nxt: dict = {}
        for prefix, (pb, pnb) in beams.items():
            ptot = add(pb, pnb)
            e = nxt.get(prefix)
            if e is None:
                e = nxt[prefix] = [NEG, NEG]
            e[0] = add(e[0], ptot + b_lp)
            last = prefix[-1] if prefix else None
            if last is not None:
                v = val_of.get(last)
                if v is not None:
                    e[1] = add(e[1], pnb + v)
            vec = lm_vec(prefix) if use_lm else None
            for c, v in zip(cids, cvals):
                np_ = prefix + (c,)
                e2 = nxt.get(np_)
                if e2 is None:
                    e2 = nxt[np_] = [NEG, NEG]
                e2[1] = add(e2[1], (pb if c == last else ptot) + v)
                if use_lm and np_ not in lms:
                    lms[np_] = lms[prefix] + float(vec[c - 1])
        def score(item):
            p, (b, nb) = item
            s = add(b, nb) + beta * len(p)
            return s + alpha * lms[p] if use_lm else s

        beams = dict(heapq.nlargest(beam, nxt.items(), key=score))
    if return_beams:
        return {p: add(b, nb) for p, (b, nb) in beams.items()}
    best, best_s = (), NEG
    for p, (b, nb) in beams.items():
        s = add(b, nb) + beta * len(p)
        if use_lm:
            s += alpha * (lms[p] + float(lm_vec(p)[lm.eos]))
        if s > best_s or best_s == NEG:
            best, best_s = p, s
    return list(best)


def to_tokens(out: Sequence[int], tokens: Sequence[str]) -> list[str]:
    return [tokens[i - 1] for i in out]
