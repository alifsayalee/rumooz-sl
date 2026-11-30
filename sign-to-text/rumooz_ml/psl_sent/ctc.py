"""Greedy CTC decoding without torch: best output per step, then repeats merged and 'nothing' (blank) removed."""
from __future__ import annotations

from typing import Iterable, Sequence


def collapse(ids: Iterable[int], blank: int = 0) -> list[int]:
    """[0, 3, 3, 0, 3, 5, 5, 0] -> [3, 3, 5]: repeats merge unless a blank separates them."""
    out, prev = [], None
    for i in ids:
        i = int(i)
        if i != prev and i != blank:
            out.append(i)
        prev = i
    return out


def ids_to_glosses(ids: Sequence[int], vocab: Sequence[str]) -> list[str]:
    """Output index k (k >= 1) -> vocab[k - 1]."""
    return [vocab[i - 1] for i in ids]
