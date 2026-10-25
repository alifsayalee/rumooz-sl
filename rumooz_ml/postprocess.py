"""Turn per-window predictions into a clean sign sequence (live, online).

OnlineDecoder  = Zuo, Wei & Mak 2024, Algorithm 2 (appendix A.2):
    keep the last B window predictions ("voting bag"); output the class that
    appears MORE than B/2 times, else BLANK; drop BLANK; do not repeat the
    previous output unless a BLANK vote came in between.
    Paper defaults: window W=16, stride S=1, bag B=7. B=1 means "no
    post-processing" (their WER rose from ~22% to ~55-57%).

ThresholdDecoder = Rastgoo, Kiani & Escalera 2026:
    accept a window only if its softmax max >= 0.51, collapse consecutive
    duplicates. Without post-processing their false detections rose
    ~30x on ASLLRP (260 -> 8,990).

open_set() = idea from Hamza & Wali 2023: if the model is not confident,
    answer UNKNOWN instead of guessing (they rejected 8 of 10 unseen signs).
    Tune the threshold on validation data, never on the test set.
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Iterable, Sequence

from .stitch import BLANK

UNKNOWN = "<unknown>"


def vote(bag: Sequence[str], blank: str = BLANK) -> str:
    """Majority vote: a class must appear in more than half of the bag."""
    if not bag:
        return blank
    label, count = Counter(bag).most_common(1)[0]
    return label if count > len(bag) / 2 else blank


class OnlineDecoder:
    def __init__(self, bag_size: int = 7, blank: str = BLANK):
        if bag_size < 1:
            raise ValueError("bag_size must be >= 1")
        self.bag_size = bag_size
        self.blank = blank
        self.reset()

    def reset(self) -> None:
        self.raw: deque[str] = deque()
        self.temp = self.blank
        self.output: list[str] = [self.blank]

    def push(self, pred: str) -> str | None:
        """Feed one window prediction; returns a newly emitted sign or None."""
        self.raw.append(pred)
        emitted = None
        if len(self.raw) == self.bag_size:
            pv = vote(self.raw, self.blank)
            if pv != self.blank and (pv != self.output[-1] or self.temp == self.blank):
                self.output.append(pv)
                emitted = pv
            self.temp = pv
            self.raw.popleft()
        return emitted

    def decode(self, preds: Iterable[str]) -> list[str]:
        self.reset()
        for p in preds:
            self.push(p)
        return self.output[1:]


class ThresholdDecoder:
    def __init__(self, threshold: float = 0.51, blank: str = BLANK):
        self.threshold = threshold
        self.blank = blank
        self.reset()

    def reset(self) -> None:
        self.prev = self.blank
        self.output: list[str] = []

    def push(self, label: str, prob: float) -> str | None:
        cur = label if (prob >= self.threshold and label != self.blank) else self.blank
        emitted = None
        if cur != self.blank and cur != self.prev:
            self.output.append(cur)
            emitted = cur
        self.prev = cur
        return emitted

    def decode(self, preds: Iterable[tuple[str, float]]) -> list[str]:
        self.reset()
        for label, prob in preds:
            self.push(label, prob)
        return list(self.output)


def open_set(label: str, prob: float, threshold: float) -> str:
    return label if prob >= threshold else UNKNOWN
