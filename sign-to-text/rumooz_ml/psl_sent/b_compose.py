"""Stage B training examples (PSL_SENTENCE_PLAN.md, Addendum 7 v2, B.4), pure numpy.

Reuses stage A's building blocks by import (compose.compose with the tight joins of stage A2, the augmentation
functions, features.to_features); stage A / A2 code is not changed.

B0 = written sentence : single sign : random-order sequence = 3 : 1 : 1. Written sentences come from a pool made
     by the sentence writer (`scripts/psl_sent/sentences.py`, iter_sentences) for the run; every sign of a
     sequence gets a clip drawn at random among that lemma's training clips (any person, any repetition; no
     "one person per sentence" rule); inner boundaries use the tight cuts (tight.py), the first clip keeps its
     start and the last its end; a one-sign example is the whole clip. A dictionary video that did not split
     into two repetitions (one clip, flag reps_unclear) is used only as a single-sign example.
B1 = 3 examples in 10 are real CSLR training clips (a training sentence drawn uniformly, then one of its training
     clips): the whole clip, ONE speed factor 0.8 to 1.25, no cutting and no joins; the other 7 in 10 as B0.
Every example gets the stage-A augmentation with mirror for 1 example in 4. Written and random-order sequences
that contain one of the 14 real labels (or a label without its leading `what`) as an unbroken run are never
emitted: random draws are drawn again, and BanRuns.check raises on anything that slips through. Every random
number comes from default_rng([seed, phase, example number]), so an example does not depend on loader workers.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

import numpy as np

from .b_data import BanRuns
from .compose import AUG, augment_example, aug_speed, compose
from .features import to_features

B_AUG = replace(AUG, p_mirror=0.25)
REAL_SPEED = (0.8, 1.25)
MIX_B0 = (0.6, 0.2, 0.2)          # written, single, random order
REAL_SHARE_B1 = 0.3
RANDOM_LEN = (1, 8)


class BComposer:
    MAX_TRIES = 200

    def __init__(self, arm: str, clips_by_lemma: dict[str, list], tight: dict, sentences: Sequence[tuple],
                 ban: BanRuns, tokens: Sequence[str], max_len: int, seed: int,
                 real_clips: dict[int, list] | None = None, real_labels: dict[int, tuple] | None = None, cfg=B_AUG,
                 whole_video_keys: Iterable[str] = ()):
        """whole_video_keys: clips of dictionary videos that did not split into two repetitions (one clip holds
        both): used as single-sign examples only, never inside a stitched or random-order sequence."""
        if arm not in ("B0", "B1"):
            raise ValueError(arm)
        if arm == "B1" and not real_clips:
            raise ValueError("arm B1 needs real training clips")
        if arm == "B0" and real_clips:
            raise ValueError("arm B0 never sees a real clip")
        self.arm, self.tight, self.ban, self.cfg = arm, tight, ban, cfg
        whole = set(whole_video_keys)
        self.clips = {k: list(v) for k, v in clips_by_lemma.items() if v}
        self.lemmas = sorted(self.clips)
        self.multi = {k: [c for c in v if c.key not in whole] for k, v in self.clips.items()}
        self.multi = {k: v for k, v in self.multi.items() if v}
        self.multi_lemmas = sorted(self.multi)
        self.sentences = [tuple(s) for s in sentences]
        for s in self.sentences:
            ban.check(s)
            missing = [t for t in s if t not in self.multi]
            if missing:
                raise ValueError(f"written sentence with a lemma that has no clip usable in a sentence: {missing}")
        if not self.sentences:
            raise ValueError("no written sentence")
        self.tidx = {t: i + 1 for i, t in enumerate(tokens)}
        self.real = {int(k): list(v) for k, v in (real_clips or {}).items() if v}
        self.real_sents = sorted(self.real)
        self.real_labels = {int(k): tuple(v) for k, v in (real_labels or {}).items()}
        self.max_len, self.seed = int(max_len), int(seed)

    # ---- choices
    def _random_seq(self, rng) -> list[str]:
        while True:
            n = int(rng.integers(RANDOM_LEN[0], RANDOM_LEN[1] + 1))
            idx = rng.choice(len(self.multi_lemmas), size=min(n, len(self.multi_lemmas)), replace=False)
            seq = [self.multi_lemmas[i] for i in idx]
            if self.ban.find(seq) is None:
                return seq

    def _stitched(self, rng, kind: str):
        if kind == "written":
            seq = list(self.sentences[int(rng.integers(len(self.sentences)))])
        elif kind == "single":
            seq = [self.lemmas[int(rng.integers(len(self.lemmas)))]]
        else:
            seq = self._random_seq(rng)
        self.ban.check(seq)
        pool = self.clips if kind == "single" else self.multi
        clips = [pool[t][int(rng.integers(len(pool[t])))] for t in seq]
        return compose(clips, "tight_smooth", rng, self.cfg, self.tight), seq

    def _real(self, rng):
        no = self.real_sents[int(rng.integers(len(self.real_sents)))]
        clip = self.real[no][int(rng.integers(len(self.real[no])))]
        seq = aug_speed(clip.seq.slice(0, len(clip.seq) - 1), float(rng.uniform(*REAL_SPEED)))
        return augment_example(seq, rng, self.cfg), list(self.real_labels[no])

    def choose_kind(self, rng) -> str:
        if self.arm == "B1" and rng.random() < REAL_SHARE_B1:
            return "real"
        u = rng.random()
        return "written" if u < MIX_B0[0] else ("single" if u < MIX_B0[0] + MIX_B0[1] else "random")

    def example_counted(self, i: int, phase: int = 0):
        """-> features (T, 191), label tokens, kind, number of draws thrown away for being too long."""
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            kind = self.choose_kind(rng)
            seq, toks = self._real(rng) if kind == "real" else self._stitched(rng, kind)
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), toks, kind, k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")

    def example(self, i: int, phase: int = 0):
        f, t, kind, _ = self.example_counted(i, phase)
        return f, t, kind

    def labels(self, toks: Sequence[str]) -> list[int]:
        return [self.tidx[t] for t in toks]
