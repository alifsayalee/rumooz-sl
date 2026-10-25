"""Evaluation metrics.

WER (word error rate) = (substitutions + deletions + insertions) / reference
length, the standard continuous-SLR metric (Zuo et al. report it; our
proposal targets <=40% minimum / 30% target). Can exceed 100%.

Note: Rastgoo et al. 2026 report "accuracy" and average softmax, NOT WER.
Do not compare their numbers with ours.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class EditCounts:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    ref_len: int = 0

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def wer(self) -> float:
        return self.errors / self.ref_len if self.ref_len else float("nan")

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(self.sub + other.sub, self.dele + other.dele,
                          self.ins + other.ins, self.ref_len + other.ref_len)


def edit_counts(ref: Sequence[str], hyp: Sequence[str]) -> EditCounts:
    """Levenshtein alignment with a substitution/deletion/insertion breakdown."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, sub, del, ins)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            c_sub, c_del, c_ins = dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1]
            options = [
                (c_sub[0] + 1, c_sub[1] + 1, c_sub[2], c_sub[3]),
                (c_del[0] + 1, c_del[1], c_del[2] + 1, c_del[3]),
                (c_ins[0] + 1, c_ins[1], c_ins[2], c_ins[3] + 1),
            ]
            dp[i][j] = min(options)
    _, s, d, ins = dp[n][m]
    return EditCounts(s, d, ins, n)


def corpus_wer(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]]) -> EditCounts:
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps must have the same length")
    total = EditCounts()
    for r, h in zip(refs, hyps):
        total = total + edit_counts(r, h)
    return total


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    """probs: (N, C) scores; y: (N,) integer labels."""
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in topk[i] for i in range(len(y))]))
