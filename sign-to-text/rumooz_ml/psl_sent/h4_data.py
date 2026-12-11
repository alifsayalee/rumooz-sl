"""Stage H, part 4 (PSL_SENTENCE_PLAN.md, Addendum 74): variations of the stage-H word model `H1_front_HFAD3`.

A variant changes ONE thing of that run (6,420 outputs, start P0_pre, 27,658 steps, the five new HFAD people's front
clips added, hfad_m1 / person205 / person255 held out):
  B           nothing (a repeat with the same seed; it has the full score lists the votes need);
  G1, G2, G3  the model sees one group of points only (stage L's mask_group: right hand + body, left hand + body,
              both hands without the body), in training after the variation and on every test clip;
  S100..S300  all points, the training seed + 100 / 200 / 300;
  MIX         how an example's clip is drawn: with probability CLIP_SHARE evenly among ALL training clips (so a word
              with many clips is drawn more often), otherwise as before (a word evenly, then one of its clips).
Votes add the one-sign log-scores of four models per test clip (stage V's rule): groups = B + G1 + G2 + G3,
seeds = B + S100 + S200 + S300.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .compose import compose
from .l_data import LComposer, LPipeline

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 74"
ARM, HELD, STEPS = "front", "HFAD3", 27658
CLIP_SHARE = 0.5
VARIANTS = {
    "B": {},
    "G1": {"group": "G1"}, "G2": {"group": "G2"}, "G3": {"group": "G3"},
    "S100": {"seed_add": 100}, "S200": {"seed_add": 200}, "S300": {"seed_add": 300},
    "MIX": {"clip_share": CLIP_SHARE},
}
VOTES = {"groups": ("B", "G1", "G2", "G3"), "seeds": ("B", "S100", "S200", "S300")}
SCORE_TESTS = ("heldout", "w34_test", "test5")      # the tests whose full score lists a run writes


def check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; one of {sorted(VARIANTS)}")


def run_name(variant: str, steps: int = STEPS) -> str:
    check_variant(variant)
    return f"H4_{variant}_{ARM}_{HELD}_{int(steps)}"


def pipeline_of(variant: str) -> LPipeline:
    check_variant(variant)
    return LPipeline(group=VARIANTS[variant].get("group"))


def clip_share_of(variant: str) -> float:
    check_variant(variant)
    return float(VARIANTS[variant].get("clip_share", 0.0))


def seed_of(variant: str, base: int = 0) -> int:
    check_variant(variant)
    return int(base) + int(VARIANTS[variant].get("seed_add", 0))


class H4Composer(LComposer):
    """LComposer (variation 'k') with one more way to draw the clip. clip_share = 0: every random number is drawn as
    in KComposer, so with LPipeline() the examples equal KComposer's. clip_share > 0: one more random number first;
    below clip_share the clip is one of `flat` (all training clips, tokens sorted, each token's clips in their
    order), drawn evenly; otherwise the word is drawn evenly and then one of its clips, as before."""

    def __init__(self, clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                 forbidden_keys: Iterable[str] = (), pipeline: LPipeline = LPipeline(), clip_share: float = 0.0):
        super().__init__(clips_by_token, tokens, max_len, seed, forbidden_keys, pipeline=pipeline, variation="k")
        if not 0.0 <= clip_share <= 1.0:
            raise ValueError(f"clip_share {clip_share}")
        self.clip_share = float(clip_share)
        self.flat = [(t, j) for t in self.single_tokens for j in range(len(self.clips[t]))]

    def word_shares(self) -> dict[str, float]:
        """token -> the share of the examples whose clip is of this token (before the too-long re-draws)."""
        n_w, n_c = len(self.single_tokens), len(self.flat)
        return {t: (1.0 - self.clip_share) / n_w + self.clip_share * len(self.clips[t]) / n_c
                for t in self.single_tokens}

    def example_counted(self, i: int, phase: int = 0):
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            if self.clip_share > 0.0 and rng.random() < self.clip_share:
                t, j = self.flat[int(rng.integers(len(self.flat)))]
                c = self.clips[t][j]
            else:
                t = self.single_tokens[int(rng.integers(len(self.single_tokens)))]
                cl = self.clips[t]
                c = cl[int(rng.integers(len(cl)))]
            seq = compose([c], "tight_smooth", rng, self.cfg, {c.key: None})
            kind = "single"
            if rng.random() < self.strong_share:
                seq = self.strong_variation(rng, seq)
                kind = "single+strong"
            if 2 <= len(seq) <= self.max_len:
                return self.pipe.features(self.pipe.post(seq)), [t], kind, k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")


def vote(mats: Sequence[np.ndarray]) -> np.ndarray:
    """The sum of the members' score lists (clips x signs), in float64. All members must have the same shape."""
    if not mats or any(m.shape != mats[0].shape for m in mats):
        raise ValueError("vote members differ in shape")
    out = np.zeros(mats[0].shape, np.float64)
    for m in mats:
        out += m.astype(np.float64)
    return out


def ranks(scores: np.ndarray, ref_idx: Sequence[int]) -> np.ndarray:
    """1-based rank of each clip's reference, x_data.rank_of's rule: 1 + the signs with a higher score + the signs
    of a lower index with the same score."""
    s = np.asarray(scores, np.float64)
    ri = np.asarray(ref_idx)
    ref = s[np.arange(len(s)), ri]
    tie = ((s == ref[:, None]) & (np.arange(s.shape[1])[None, :] < ri[:, None])).sum(axis=1)
    return 1 + (s > ref[:, None]).sum(axis=1) + tie
