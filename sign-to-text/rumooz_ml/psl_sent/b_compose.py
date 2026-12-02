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
     clips); the other 7 in 10 as B0. Since Addendum 10 (Ali, 3 Dec 2026: "augment it a lot") a real example is
     varied strongly, so that the 407 or so real clips do not come back the same way a few hundred times:
       - time warp: the clip is cut into 1 to 4 stretches, each with its own speed 0.7 to 1.45;
       - 1 in 2 is that clip alone ("real");
       - 1 in 4 is TWO real clips of two different training sentences, joined like stitched signs, label = both
         labels one after the other ("real_pair");
       - 1 in 4 is the real clip with 1 or 2 stitched single signs before or after it, label extended by those
         signs ("real_plus");
       - then a width / height stretch of up to 12 % each, and the whole-example augmentation with wider
         settings (REAL_AUG: size 0.75 to 1.25, rotation up to 15 degrees, shift up to 0.3 shoulder widths,
         jitter 0.015, a hand hidden in 4 of 10).
     A pair or an extended label that contains the label of a HELD-OUT sentence as a run (with or without its
     leading `what`, over the synonyms) is never emitted: it falls back to the clip alone.
Every example gets the stage-A augmentation with mirror for 1 example in 4. Written and random-order sequences
that contain one of the 14 real labels (or a label without its leading `what`) as an unbroken run are never
emitted: random draws are drawn again, and BanRuns.check raises on anything that slips through. Every random
number comes from default_rng([seed, phase, example number]), so an example does not depend on loader workers.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

import numpy as np

from .b_data import BanRuns, expand_synonyms
from .compose import AUG, augment_example, aug_speed, compose, cut_tight_for_position, join_raw, join_smooth
from .features import PointSeq, to_features

B_AUG = replace(AUG, p_mirror=0.25)
# real clips (Addendum 10): wider whole-example augmentation, time warp, pairs, real clip + stitched signs
REAL_AUG = replace(B_AUG, size=(0.75, 1.25), rot_deg=15.0, shift=0.3, jitter_sd=0.015, p_hide_hand=0.4)
REAL_SPEED = (0.7, 1.45)          # per stretch of the time warp
REAL_WARP_STRETCHES = (1, 4)      # both included
REAL_WARP_MIN_FRAMES = 8          # at most one stretch per this many frames (fewer stretches for a short clip)
REAL_STRETCH_XY = 0.12            # width and height each scaled by 1 +- this
REAL_KINDS = (0.5, 0.25, 0.25)    # the clip alone, two real clips joined, the clip plus stitched signs
REAL_EXTRA_SIGNS = (1, 2)         # both included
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
        # the labels of the sentences this run does NOT train on (held out), with and without the leading `what`,
        # over the synonyms: a joined real example must never contain one of them as a run. (The full ban cannot
        # be used here: it also holds the labels of the training sentences themselves.)
        held_runs = set()
        for no, lab in self.real_labels.items():
            if no in self.real or not lab:
                continue
            for r in [lab] + ([lab[1:]] if lab[0] == "what" and len(lab) > 1 else []):
                held_runs |= expand_synonyms(tuple(r))
        self.held_ban = BanRuns(held_runs)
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

    @staticmethod
    def _warp(rng, seq: PointSeq) -> PointSeq:
        """Time warp: 1 to 4 stretches of the clip, each with its own speed (the stretches stay in order)."""
        n = len(seq)
        k = int(rng.integers(REAL_WARP_STRETCHES[0], REAL_WARP_STRETCHES[1] + 1))
        k = max(1, min(k, n // REAL_WARP_MIN_FRAMES))
        cuts = sorted(int(c) for c in rng.choice(np.arange(1, n), size=k - 1, replace=False)) if k > 1 else []
        bounds = [0, *cuts, n]
        factors = rng.uniform(*REAL_SPEED, size=k)
        parts = [aug_speed(seq.slice(a, b - 1), float(f)) for a, b, f in zip(bounds[:-1], bounds[1:], factors)]
        return join_raw(parts)

    def _real_clip(self, rng, no: int) -> PointSeq:
        clip = self.real[no][int(rng.integers(len(self.real[no])))]
        return self._warp(rng, clip.seq.slice(0, len(clip.seq) - 1))

    def _real(self, rng):
        """-> (points, label tokens, kind): 'real', 'real_pair' or 'real_plus' (see the module text)."""
        no = self.real_sents[int(rng.integers(len(self.real_sents)))]
        seq = self._real_clip(rng, no)
        toks = list(self.real_labels[no])
        kind = "real"
        u = rng.random()
        if u >= REAL_KINDS[0] and u < REAL_KINDS[0] + REAL_KINDS[1] and len(self.real_sents) > 1:
            others = [m for m in self.real_sents if m != no]
            no2 = others[int(rng.integers(len(others)))]
            seq2 = self._real_clip(rng, no2)
            both = toks + list(self.real_labels[no2])
            if self.held_ban.find(both) is None:
                seq, toks, kind = join_smooth([seq, seq2]), both, "real_pair"
        elif u >= REAL_KINDS[0] + REAL_KINDS[1] and self.multi_lemmas:
            n_extra = int(rng.integers(REAL_EXTRA_SIGNS[0], REAL_EXTRA_SIGNS[1] + 1))
            idx = rng.choice(len(self.multi_lemmas), size=min(n_extra, len(self.multi_lemmas)), replace=False)
            extra = [self.multi_lemmas[i] for i in idx]
            before = bool(rng.random() < 0.5)
            clips = [self.multi[t][int(rng.integers(len(self.multi[t])))] for t in extra]
            speeds = rng.uniform(*self.cfg.speed, size=len(clips))
            new = (extra + toks) if before else (toks + extra)
            if self.held_ban.find(new) is None:
                n = len(clips) + 1                      # the real clip counts as one element of the sequence
                first = 0 if before else 1
                parts = [aug_speed(cut_tight_for_position(c, first + j, n, self.tight[c.key]), float(f))
                         for j, (c, f) in enumerate(zip(clips, speeds))]
                seq = join_smooth(parts + [seq]) if before else join_smooth([seq] + parts)
                toks, kind = new, "real_plus"
        sx, sy = rng.uniform(1.0 - REAL_STRETCH_XY, 1.0 + REAL_STRETCH_XY, size=2)
        seq = PointSeq((seq.xy * np.array([sx, sy], dtype=np.float32)).astype(np.float32), seq.found.copy())
        return augment_example(seq, rng, REAL_AUG), toks, kind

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
            if kind == "real":
                seq, toks, kind = self._real(rng)
            else:
                seq, toks = self._stitched(rng, kind)
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), toks, kind, k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")

    def example(self, i: int, phase: int = 0):
        f, t, kind, _ = self.example_counted(i, phase)
        return f, t, kind

    def labels(self, toks: Sequence[str]) -> list[int]:
        return [self.tidx[t] for t in toks]
