"""Plan section 4: cutting, joining, who signs, augmentation, the example mix and the arm recipes (numpy).

Everything here works on point sequences (features.PointSeq: normalised xy + found flags), i.e. on the points
BEFORE the feature vector is made, so that every augmentation that hides a point also clears its flag.

One training example (arm recipes, `TrainComposer.example`):
  1. choose the sign sequence:   W one sign | R 1..6 signs in random order | S/SM: 1 in 5 one sign,
     1 in 5 random order (1..8 signs), 3 in 5 a written sentence from the sentence file;
     a random draw that equals a banned real sequence is drawn again; the final sequence is checked by
     BanList.check (raises);
  2. who signs: half of the examples one training person for all signs, half a person per sign;
  3. clips: W and R whole clips; S cut to the signing part, except that the first clip keeps its start and
     the last keeps its end (a one-sign example is therefore whole); clips the cut rule could not decide whole;
  4. speed 0.7..1.4 per sign;
  5. join: W/R raw cuts; S 2..8 straight-line in-between frames (more when the hands are far apart);
  6. whole-example augmentation (bottom crop, mirror, tracker faults, hidden hand, size, rotation, shift,
     jitter), in that order;
  7. features.to_features.
Every random choice comes from one numpy Generator seeded by (seed, phase, example number), so an example
is the same whatever the number of loader workers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from . import schema as S
from .features import (BODY, BODY_MIRROR, FEAT_DIM, HAND_FEATURE_COLS, HAND_WRIST, HANDS, L_SH, LHAND, L_WR, R_SH,
                       RHAND, R_WR, PointSeq, resample, to_features)
from .folds import BanList

ARMS = ("W", "R", "S", "SM", "S2", "S2M")
SENTENCE_ARMS = ("S", "SM", "S2", "S2M")      # arms that use the sentence file and the S example mix
TIGHT_ARMS = ("S2", "S2M")                     # stage A2: tight cuts at inner boundaries (Addendum 4)


# ------------------------------------------------------------------ augmentation settings (fixed by the plan)
@dataclass(frozen=True)
class AugConfig:
    speed: tuple = (0.7, 1.4)          # per sign; factor > 1 = faster (fewer frames)
    size: tuple = (0.85, 1.15)
    rot_deg: float = 10.0
    shift: float = 0.2                 # shoulder widths, x and y, uniform +-   (plan: "shift", size open)
    jitter_sd: float = 0.01            # shoulder widths, per point and frame    (plan: "small jitter")
    p_hide_hand: float = 0.3           # (plan: "a hand hidden for a stretch of frames")
    hide_len: tuple = (5, 25)          # frames at 25 fps, both included
    p_mirror: float = 0.1
    p_collapse: float = 0.05           # "rarely": shoulders collapse to their midpoint
    collapse_len: tuple = (1, 8)
    p_swap: float = 0.05               # "rarely": the two hands swapped
    swap_len: tuple = (2, 6)
    p_crop: float = 0.5
    crop_edge: tuple = (0.8, 2.5)      # shoulder widths below the shoulder line


AUG = AugConfig()


# ------------------------------------------------------------------ cutting and joining
def cut_for_position(clip, pos: int, n: int) -> PointSeq:
    """The part of a single-sign clip used at position `pos` of an n-sign sentence (arm S, test 2)."""
    seq = clip.seq
    last = len(seq) - 1
    if not clip.cut_ok or n == 1:
        return seq.slice(0, last)
    a = 0 if pos == 0 else clip.cut_start
    b = last if pos == n - 1 else clip.cut_end
    return seq.slice(a, b)


def cut_tight_for_position(clip, pos: int, n: int, tight: tuple | None) -> PointSeq:
    """Stage A2 (arms S2, S2M): as cut_for_position, but an INNER boundary uses the clip's tight cut
    (`tight` = (start, end) in 25 fps frames, None when the clip fell back to its existing cut).
    First clip: [clip start, tight end]; middle: [tight start, tight end]; last: [tight start, clip end].
    A one-sign example and a clip the cut rule could not decide stay whole, as in stage A."""
    if tight is None or not clip.cut_ok or n == 1:
        return cut_for_position(clip, pos, n)
    seq = clip.seq
    last = len(seq) - 1
    a = 0 if pos == 0 else tight[0]
    b = last if pos == n - 1 else tight[1]
    return seq.slice(a, b)


def _hand_wrists(seq: PointSeq, t: int) -> list[tuple[np.ndarray | None]]:
    out = []
    for h, bw in ((LHAND, L_WR), (RHAND, R_WR)):
        hs = seq.found[t, h]
        if hs.all():
            out.append(seq.xy[t, h][HAND_WRIST])
        elif seq.found[t, bw]:
            out.append(seq.xy[t, bw])
        else:
            out.append(None)
    return out


def n_between(a: PointSeq, b: PointSeq) -> int:
    """2..8 in-between frames: 2 + 3 per shoulder width the hands travel (largest of the two hands)."""
    if len(a) == 0 or len(b) == 0:
        return 2
    d = 0.0
    for pa, pb in zip(_hand_wrists(a, len(a) - 1), _hand_wrists(b, 0)):
        if pa is not None and pb is not None:
            d = max(d, float(np.linalg.norm(pb - pa)))
    return int(np.clip(2 + int(round(3.0 * d)), 2, 8))


def between_frames(a: PointSeq, b: PointSeq, n: int) -> PointSeq:
    """n frames moving every point found at BOTH ends in a straight line; anything else stays missing."""
    xa, fa = a.xy[-1], a.found[-1]
    xb, fb = b.xy[0], b.found[0]
    both = fa & fb
    for h in HANDS:                      # a hand missing at either end stays missing (whole hand)
        both[h] = both[h].all()
    w = (np.arange(1, n + 1, dtype=np.float32) / (n + 1))[:, None, None]
    xy = (1.0 - w) * xa[None] + w * xb[None]
    found = np.repeat(both[None], n, axis=0)
    xy = np.where(found[..., None], xy, 0.0).astype(np.float32)
    return PointSeq(xy, found)


def join_smooth(parts: Sequence[PointSeq]) -> PointSeq:
    xs, fs = [], []
    for k, p in enumerate(parts):
        if k > 0 and len(parts[k - 1]) and len(p):
            m = between_frames(parts[k - 1], p, n_between(parts[k - 1], p))
            xs.append(m.xy)
            fs.append(m.found)
        xs.append(p.xy)
        fs.append(p.found)
    return PointSeq(np.concatenate(xs), np.concatenate(fs))


def join_raw(parts: Sequence[PointSeq]) -> PointSeq:
    return PointSeq(np.concatenate([p.xy for p in parts]), np.concatenate([p.found for p in parts]))


# ------------------------------------------------------------------ augmentations (each returns a new PointSeq)
def aug_speed(seq: PointSeq, factor: float) -> PointSeq:
    n = len(seq)
    if n < 2:
        return seq.copy()
    src = np.arange(n, dtype=np.float64)
    m = max(2, int(round((n - 1) / factor)) + 1)
    dst = np.linspace(0.0, n - 1, m)
    xy, f = resample(seq.xy, seq.found, src, dst)
    return PointSeq(xy, f)


def aug_bottom_crop(seq: PointSeq, edge: float) -> PointSeq:
    """Virtual lower picture edge `edge` shoulder widths below the shoulder line (y = 0, y points down).

    Every body point below the edge becomes missing; a hand becomes missing when its wrist is below it.
    """
    out = seq.copy()
    below = out.xy[..., 1] > edge                     # (T, 49)
    out.found[:, BODY] &= ~below[:, BODY]
    for h in HANDS:
        wrist_below = below[:, h][:, HAND_WRIST]
        out.found[wrist_below, h] = False
    out.xy[~out.found] = 0.0
    return out


def aug_mirror(seq: PointSeq) -> PointSeq:
    xy = seq.xy.copy()
    f = seq.found.copy()
    xy[..., 0] = -xy[..., 0]
    xy[:, BODY] = xy[:, BODY][:, BODY_MIRROR]
    f[:, BODY] = f[:, BODY][:, BODY_MIRROR]
    l_xy, l_f = xy[:, LHAND].copy(), f[:, LHAND].copy()
    xy[:, LHAND], f[:, LHAND] = xy[:, RHAND], f[:, RHAND]
    xy[:, RHAND], f[:, RHAND] = l_xy, l_f
    xy[~f] = 0.0
    return PointSeq(xy, f)


def _stretch(rng: np.random.Generator, n: int, lo: int, hi: int) -> tuple[int, int]:
    length = int(min(n, rng.integers(lo, hi + 1)))
    start = int(rng.integers(0, max(1, n - length + 1)))
    return start, start + length


def aug_shoulder_collapse(seq: PointSeq, rng: np.random.Generator, lo: int = 1, hi: int = 8) -> PointSeq:
    """Tracker fault: both shoulders reported at their midpoint for lo..hi frames (still flagged found)."""
    out = seq.copy()
    a, b = _stretch(rng, len(out), lo, hi)
    ok = out.found[a:b, L_SH] & out.found[a:b, R_SH]
    mid = (out.xy[a:b, L_SH] + out.xy[a:b, R_SH]) / 2.0
    for p in (L_SH, R_SH):
        out.xy[a:b, p] = np.where(ok[:, None], mid, out.xy[a:b, p])
    return out


def aug_hand_swap(seq: PointSeq, rng: np.random.Generator, lo: int = 2, hi: int = 6) -> PointSeq:
    """Tracker fault: the two hands swapped (points and flags) for lo..hi frames."""
    out = seq.copy()
    a, b = _stretch(rng, len(out), lo, hi)
    l_xy, l_f = out.xy[a:b, LHAND].copy(), out.found[a:b, LHAND].copy()
    out.xy[a:b, LHAND], out.found[a:b, LHAND] = out.xy[a:b, RHAND], out.found[a:b, RHAND]
    out.xy[a:b, RHAND], out.found[a:b, RHAND] = l_xy, l_f
    return out


def aug_hide_hand(seq: PointSeq, rng: np.random.Generator, lo: int, hi: int) -> PointSeq:
    out = seq.copy()
    h = HANDS[int(rng.integers(0, 2))]
    a, b = _stretch(rng, len(out), lo, hi)
    out.found[a:b, h] = False
    out.xy[a:b, h] = 0.0
    return out


def aug_affine(seq: PointSeq, size: float, deg: float, shift: np.ndarray) -> PointSeq:
    a = np.deg2rad(deg)
    m = (size * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])).astype(np.float32)
    xy = seq.xy @ m.T + shift.astype(np.float32)
    xy = np.where(seq.found[..., None], xy, 0.0).astype(np.float32)
    return PointSeq(xy, seq.found.copy())


def aug_jitter(seq: PointSeq, rng: np.random.Generator, sd: float) -> PointSeq:
    xy = seq.xy + rng.normal(0.0, sd, size=seq.xy.shape).astype(np.float32)
    xy = np.where(seq.found[..., None], xy, 0.0).astype(np.float32)
    return PointSeq(xy, seq.found.copy())


def augment_example(seq: PointSeq, rng: np.random.Generator, cfg: AugConfig = AUG) -> PointSeq:
    """Step 6: whole-example augmentation. The coin flips, crop edge, size, angle and shift are always drawn;
    the jitter is always drawn last; the stretches of the faults and of the hidden hand are drawn only when used, so
    the stream is deterministic for a seed but does depend on earlier outcomes."""
    u = rng.random(5)
    crop_edge = rng.uniform(*cfg.crop_edge)
    size = rng.uniform(*cfg.size)
    deg = rng.uniform(-cfg.rot_deg, cfg.rot_deg)
    shift = rng.uniform(-cfg.shift, cfg.shift, size=2)
    out = seq
    if u[0] < cfg.p_crop:
        out = aug_bottom_crop(out, crop_edge)
    if u[1] < cfg.p_mirror:
        out = aug_mirror(out)
    if u[2] < cfg.p_collapse:
        out = aug_shoulder_collapse(out, rng, *cfg.collapse_len)
    if u[3] < cfg.p_swap:
        out = aug_hand_swap(out, rng, *cfg.swap_len)
    if u[4] < cfg.p_hide_hand:
        out = aug_hide_hand(out, rng, *cfg.hide_len)
    out = aug_affine(out, size, deg, shift)
    out = aug_jitter(out, rng, cfg.jitter_sd)
    return out


# ------------------------------------------------------------------ sentences
def _sentence_glosses(obj: dict) -> list[str]:
    for k in S.SENT_GLOSS_FIELDS:
        if k in obj:
            v = obj[k]
            return list(v) if isinstance(v, list) else str(v).split()
    raise KeyError(f"no gloss list in sentence line (looked for {S.SENT_GLOSS_FIELDS}); keys {sorted(obj)}")


def load_sentences(path: str | Path, vocab: Sequence[str], ban: BanList) -> tuple[list[tuple[str, ...]], dict]:
    """Written sentences usable for training: every gloss has a sign, length 1..8, not a banned sequence.

    Returns (sentences, counts). A sentence with a word that has no sign is DROPPED (plan section 4) and
    counted; the words are listed in counts['no_sign_words'].
    """
    vs = set(vocab)
    out, counts = [], {"lines": 0, "no_sign": 0, "bad_length": 0, "banned": 0, "kept": 0}
    missing: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            counts["lines"] += 1
            gl = _sentence_glosses(json.loads(line))
            bad = [g for g in gl if g not in vs]
            if bad:
                counts["no_sign"] += 1
                for g in bad:
                    missing[g] = missing.get(g, 0) + 1
                continue
            if not 1 <= len(gl) <= 8:
                counts["bad_length"] += 1
                continue
            if ban.is_banned(gl):
                counts["banned"] += 1
                continue
            out.append(tuple(gl))
    counts["kept"] = len(out)
    counts["no_sign_words"] = dict(sorted(missing.items(), key=lambda kv: -kv[1]))
    return out, counts


def contained_runs(sentences: Sequence[Sequence[str]], target: Sequence[str]) -> int:
    """How many sentences contain `target` as a run of consecutive signs (reported, not acted on)."""
    t = tuple(target)
    n = len(t)
    return sum(1 for s in sentences if any(tuple(s[i:i + n]) == t for i in range(len(s) - n + 1)))


# ------------------------------------------------------------------ composing
def compose(clips: Sequence, mode: str, rng: np.random.Generator | None, cfg: AugConfig = AUG,
            tight: dict | None = None) -> PointSeq:
    """Join prepared clips. mode 'whole_raw' (W, R), 'cut_smooth' (S, SM, test 2) or 'tight_smooth' (S2, S2M:
    `tight` maps clip key -> (start, end) 25 fps frames or None). rng None = no augmentation."""
    n = len(clips)
    if mode == "whole_raw":
        parts = [c.seq.slice(0, len(c.seq) - 1) for c in clips]
    elif mode == "cut_smooth":
        parts = [cut_for_position(c, k, n) for k, c in enumerate(clips)]
    elif mode == "tight_smooth":
        if tight is None:
            raise ValueError("mode 'tight_smooth' needs the tight cuts")
        parts = [cut_tight_for_position(c, k, n, tight[c.key]) for k, c in enumerate(clips)]
    else:
        raise ValueError(mode)
    if rng is not None:
        factors = rng.uniform(*cfg.speed, size=n)
        parts = [aug_speed(p, float(f)) for p, f in zip(parts, factors)]
    seq = join_raw(parts) if mode == "whole_raw" else join_smooth(parts)
    if rng is not None:
        seq = augment_example(seq, rng, cfg)
    return seq


def compose_test_sentence(clips: Sequence) -> np.ndarray:
    """Test 2: cut and joined as in arm S, no augmentation -> features."""
    return to_features(compose(clips, "cut_smooth", None))


class TrainComposer:
    """Training examples of one arm for one fold. `pool` is a folds.TrainPool (guarded)."""

    MAX_TRIES = 200

    def __init__(self, arm: str, pool, ban: BanList, sentences: Sequence[Sequence[str]] | None,
                 max_len: int, seed: int, cfg: AugConfig = AUG, tight: dict | None = None):
        if arm not in ARMS:
            raise ValueError(arm)
        if arm in SENTENCE_ARMS and not sentences:
            raise ValueError("arm S needs written sentences")
        if arm in TIGHT_ARMS and tight is None:
            raise ValueError(f"arm {arm} needs the tight cuts (tight.tight_cuts_for_pool)")
        self.tight = tight
        self.mode = "whole_raw" if arm in ("W", "R") else ("tight_smooth" if arm in TIGHT_ARMS else "cut_smooth")
        self.arm, self.pool, self.ban = arm, pool, ban
        self.vocab = list(pool.vocab)
        self.gidx = {g: i + 1 for i, g in enumerate(self.vocab)}
        self.sentences = [tuple(s) for s in (sentences or [])]
        for s in self.sentences:
            ban.check(s)
        self.max_len, self.seed, self.cfg = int(max_len), int(seed), cfg
        self.signers = list(pool.signers)

    def _random_seq(self, rng, lo: int, hi: int) -> list[str]:
        while True:
            n = int(rng.integers(lo, hi + 1))
            idx = rng.choice(len(self.vocab), size=min(n, len(self.vocab)), replace=False)
            seq = [self.vocab[i] for i in idx]
            if not self.ban.is_banned(seq):
                return seq

    def choose_glosses(self, rng) -> list[str]:
        if self.arm == "W":
            return [self.vocab[int(rng.integers(len(self.vocab)))]]
        if self.arm == "R":
            return self._random_seq(rng, 1, 6)
        u = rng.random()
        if u < 0.2:
            return [self.vocab[int(rng.integers(len(self.vocab)))]]
        if u < 0.4:
            return self._random_seq(rng, 1, 8)
        return list(self.sentences[int(rng.integers(len(self.sentences)))])

    def choose_signers(self, rng, n: int) -> list[str]:
        one = rng.random() < 0.5
        if one:
            s = self.signers[int(rng.integers(len(self.signers)))]
            return [s] * n
        return [self.signers[int(i)] for i in rng.integers(len(self.signers), size=n)]

    def example(self, i: int, phase: int = 0) -> tuple[np.ndarray, list[str]]:
        """Example number i of this run (phase 0 = CTC training, 1 = masked pre-training)."""
        feats, glosses, _ = self.example_counted(i, phase)
        return feats, glosses

    def example_counted(self, i: int, phase: int = 0) -> tuple[np.ndarray, list[str], int]:
        """As `example`, plus how many draws were thrown away for being longer than max_len (or < 2 frames)."""
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            glosses = self.choose_glosses(rng)
            self.ban.check(glosses)
            signers = self.choose_signers(rng, len(glosses))
            clips = [self.pool.get(g, s) for g, s in zip(glosses, signers)]
            seq = compose(clips, self.mode, rng, self.cfg, self.tight)
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), glosses, k
        raise RuntimeError(f"could not make an example of at most {self.max_len} frames in {self.MAX_TRIES} tries")

    def labels(self, glosses: Sequence[str]) -> list[int]:
        return [self.gidx[g] for g in glosses]


# ------------------------------------------------------------------ masked pre-training (arm SM)
def pretrain_mask(t: int, rng: np.random.Generator, frac: float = 0.3, lo: int = 5, hi: int = 15,
                  hand_stretches: tuple = (1, 2)) -> np.ndarray:
    """(t, 191) bool: True = hidden. At least `frac` of the frames hidden in stretches of lo..hi frames, plus
    1..2 stretches of lo..hi frames in which one whole hand (points, hand-relative copy and flag) is hidden."""
    m = np.zeros((t, FEAT_DIM), dtype=bool)
    if t == 0:
        return m
    frames = np.zeros(t, dtype=bool)
    target = int(np.ceil(frac * t))
    while frames.sum() < target:
        a, b = _stretch(rng, t, lo, hi)
        frames[a:b] = True
    m[frames] = True
    for _ in range(int(rng.integers(hand_stretches[0], hand_stretches[1] + 1))):
        cols = HAND_FEATURE_COLS[int(rng.integers(0, 2))]
        a, b = _stretch(rng, t, lo, hi)
        m[a:b, cols] = True
    return m
