"""Stage D (PSL_SENTENCE_PLAN.md, Addendum 15, D.4): arms D0 and D1 on set ALL, and test 9 (D.6). Pure numpy.
Stage C code (c_compose.CComposer, b_compose.BComposer) is reused by inheritance and not changed.

D0 = C1 on set ALL (0.20 real as B1, 0.25 piece_seq, 0.25 piece_mix, 0.30 stitched as B0) + many signers:
  wherever an example needs a DICTIONARY clip of a token that has W34 clips of TRAINING signers (kinds written,
  single, random, and the dictionary words inside piece_mix: _clip_for), it takes, with probability 0.5, a W34
  clip instead: a training signer drawn uniformly among the signers that have clips of that token, then one of
  that signer's clips uniformly; otherwise the dictionary clip exactly as C1 draws it. A token with W34 clips but
  no dictionary clip usable at that place (every `w34:` output) always takes a W34 clip. The `w34:` outputs are
  added to the tokens of kind single and to those of kind random-order; they never occur in written sentences
  (checked). W34 clips are cut like dictionary clips (tight cut at inner joins, whole as a single sign).
  The real-clip kinds (real, real_pair, real_plus) are made exactly as B1 / C1 make them (no W34 clip in them).
D1 = D0 + with probability 0.5 per example the strong variation of Addendum 10 (the existing implementation:
  BComposer._warp time warp of 1 to 4 stretches at 0.7 to 1.45, then CComposer._finish = width / height stretch
  of up to 12 % and augment_example(..., REAL_AUG)), ONE draw for the whole stitched example, applied after it is
  built, for kinds written, single, random, piece_seq, piece_mix; never for real / real_pair / real_plus. Such an
  example's kind is reported as '<kind>+strong'.
D2 = D1 + sentence speed (Addendum 16): in kinds written, random and piece_mix (not single, not the real word
  pieces, not the real-clip kinds) every dictionary or W34 clip, right after it is cut to its place in the
  sentence (cut_tight_for_position), is shortened in time to r times its length (shorten: round(r * n) frames,
  never below 6 frames and never lengthened; resampled with features.resample as aug_speed does for the
  Addendum 10 time warp), r drawn per clip log-uniformly in [0.25, 1.0]. Everything after that is as in D1 (the
  stage-A per-sign speed 0.7 to 1.4, join, whole-example augmentation, then the D1 variation with chance 0.5).

LEAK RULE (D.3): no clip of a test signer can be drawn. DComposer raises ForbiddenClipError at construction when
a W34 clip of a test signer (by its signer, its key's person or the forbidden list) is handed to it; the training
script also reads the extra pack through a guard that refuses every test-signer clip and every WLPSL clip.

Test 9 (build_test9): 300 sequences of 2 to 4 different outputs, each built from the W34 clips of ONE test signer
(a signer drawn uniformly, then the outputs among that signer's, then a clip per output among that signer's
clips), no variation and no speed change, cut by position like stitched sentences (tight cut at inner joins,
first keeps its start, last its end) and joined with join_smooth as test 6 joins its pieces; a draw that holds a
banned run (the 14 labels, with / without `what`, synonyms) is skipped as in test 6. Seed 20261204.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .b_data import ForbiddenClipError
from .c_compose import PIECE_IN_MIX, CComposer
from .compose import aug_speed, augment_example, compose, cut_tight_for_position, join_smooth
from .d_data import W34_PREFIX
from .features import PointSeq, resample, to_features

D_ARMS = ("D0", "D1", "D2")
W34_SHARE = 0.5                      # chance that a needed dictionary clip becomes a W34 clip
STRONG_SHARE = 0.5                   # D1 / D2: chance of the Addendum 10 variation on a stitched example
# Addendum 17: not piece_seq / piece_mix; they already carry the Addendum 10 variation since stage C (C.2)
STRONG_KINDS = ("written", "single", "random")
REAL_KINDS = ("real", "real_pair", "real_plus")
SPEED_KINDS = ("written", "random", "piece_mix")     # D2 (Addendum 16): kinds whose dictionary / W34 clips are shortened
SPEED_R = (0.25, 1.0)                # D2: r log-uniform in this range (median 0.5)
MIN_SHORT_FRAMES = 6                 # D2: no clip is shortened below this many frames
TEST9_SEED, TEST9_N, TEST9_LEN = 20261204, 300, (2, 4)


def draw_r(rng) -> float:
    """D2: r log-uniform in SPEED_R."""
    return float(np.exp(rng.uniform(np.log(SPEED_R[0]), np.log(SPEED_R[1]))))


def shorten(seq: PointSeq, r: float, min_frames: int = MIN_SHORT_FRAMES) -> PointSeq:
    """D2: the clip shortened in time to r times its length (round(r * n) frames, at least min_frames, never
    longer than it was), resampled as aug_speed / the Addendum 10 time warp resample (features.resample: flags
    from the nearer frame, a point interpolated where found in both frames)."""
    n = len(seq)
    m = max(int(round(r * n)), min(min_frames, n))
    if m >= n:
        return seq.copy()
    xy, f = resample(seq.xy, seq.found, np.arange(n, dtype=np.float64), np.linspace(0.0, n - 1, m))
    return PointSeq(xy, f)


def person_of_key(key: str) -> str:
    """'w34/<word>/Person_012_sample_03' -> 'Person_012'."""
    return key.rsplit("/", 1)[-1].split("_sample")[0]


class DComposer(CComposer):
    """Arm D0 or D1. Arguments of CComposer plus:
    w34_clips: token -> signer -> [prepared clips] of TRAINING signers only; w34_tight: clip key -> tight cut (25
    fps frames) or None; test_signers: signer ids (pack column, `w34_Person_xxx`) and / or persons (`Person_xxx`)
    that must never be drawn; w34_forbidden: extra-pack keys the run must not train on."""

    def __init__(self, arm: str, clips_by_lemma: dict, tight: dict, sentences: Sequence[tuple], ban, tokens,
                 max_len: int, seed: int, real_clips: dict, real_labels: dict, pieces, forbidden_keys,
                 w34_clips: dict[str, dict[str, list]], w34_tight: dict, test_signers: Iterable[str],
                 w34_forbidden: Iterable[str] = (), cfg=None, whole_video_keys: Iterable[str] = ()):
        if arm not in D_ARMS:
            raise ValueError(arm)
        for s in sentences:
            bad = [t for t in s if str(t).startswith(W34_PREFIX)]
            if bad:
                raise ValueError(f"a written sentence holds a w34: output {bad}: they never occur in written sentences")
        super().__init__(clips_by_lemma, tight, sentences, ban, tokens, max_len, seed, real_clips=real_clips,
                         real_labels=real_labels, pieces=pieces, forbidden_keys=forbidden_keys, cfg=cfg,
                         whole_video_keys=whole_video_keys)
        self.arm = arm
        self.strong = arm in ("D1", "D2")
        self.sentence_speed = arm == "D2"
        self.r_log = None                       # set to a list to record (r, frames before, frames after)
        test = set(test_signers)
        test |= {f"w34_{p}" for p in list(test)} | {p[4:] for p in list(test) if p.startswith("w34_")}
        bad_keys = set(w34_forbidden) | set(forbidden_keys)
        self.w34: dict[str, dict[str, list]] = {}
        for tok, by_signer in w34_clips.items():
            if tok not in self.tidx:
                raise ValueError(f"W34 token {tok!r} is not an output token")
            for sg, cl in by_signer.items():
                for c in cl:
                    if sg in test or c.signer in test or person_of_key(c.key) in test:
                        raise ForbiddenClipError(f"W34 clip {c.key} is of a test signer ({c.signer})")
                    if c.key in bad_keys:
                        raise ForbiddenClipError(f"W34 clip {c.key} is on the run's forbidden list")
                    if c.signer != sg:
                        raise ValueError(f"W34 clip {c.key} filed under signer {sg}, its signer is {c.signer}")
                    if c.key not in w34_tight:
                        raise ValueError(f"W34 clip {c.key} has no tight-cut entry")
                if cl:
                    self.w34.setdefault(tok, {})[sg] = list(cl)
        self.test_signers = frozenset(test)
        self.w34_signers = {t: sorted(v) for t, v in self.w34.items()}
        self.tight = dict(self.tight)
        self.tight.update(w34_tight)
        self.single_tokens = sorted(set(self.lemmas) | set(self.w34))
        self.random_tokens = sorted(set(self.multi_lemmas) | set(self.w34))
        self.usage = {"dict": 0, "dict_w34_word": 0, "w34": 0, "w34_forced": 0}   # this process only (diagnostics)

    # ---- the clip of one token
    def _clip_for(self, rng, t: str, single: bool):
        """-> (clip, came from W34). single: the token is a one-sign example (whole-video dictionary clips allowed)."""
        pool = self.clips if single else self.multi
        has_dict = t in pool
        if t in self.w34 and (not has_dict or rng.random() < W34_SHARE):
            sgs = self.w34_signers[t]
            cl = self.w34[t][sgs[int(rng.integers(len(sgs)))]]
            self.usage["w34" if has_dict else "w34_forced"] += 1
            return cl[int(rng.integers(len(cl)))], True
        if not has_dict:
            raise KeyError(f"token {t!r} has neither a dictionary nor a W34 training clip")
        self.usage["dict_w34_word" if t in self.w34 else "dict"] += 1
        return pool[t][int(rng.integers(len(pool[t])))], False

    def _random_seq_d(self, rng) -> list[str]:
        for _ in range(self.MAX_TRIES * 50):
            n = int(rng.integers(1, 9))
            idx = rng.choice(len(self.random_tokens), size=min(n, len(self.random_tokens)), replace=False)
            seq = [self.random_tokens[i] for i in idx]
            if self.ban.find(seq) is None:
                return seq
        raise RuntimeError("no random-order sequence without a banned run")

    def _stitched(self, rng, kind: str):
        if kind == "written":
            seq = list(self.sentences[int(rng.integers(len(self.sentences)))])
        elif kind == "single":
            seq = [self.single_tokens[int(rng.integers(len(self.single_tokens)))]]
        else:
            seq = self._random_seq_d(rng)
        self.ban.check(seq)
        clips = [self._clip_for(rng, t, kind == "single")[0] for t in seq]
        if not (self.sentence_speed and kind in SPEED_KINDS):
            return compose(clips, "tight_smooth", rng, self.cfg, self.tight), seq
        # D2: compose(..., "tight_smooth", rng, cfg) with every clip shortened right after it is cut
        n = len(clips)
        parts = [self._short(rng, cut_tight_for_position(c, k, n, self.tight[c.key])) for k, c in enumerate(clips)]
        factors = rng.uniform(*self.cfg.speed, size=n)
        parts = [aug_speed(p, float(f)) for p, f in zip(parts, factors)]
        return augment_example(join_smooth(parts), rng, self.cfg), seq

    def _short(self, rng, part: PointSeq) -> PointSeq:
        """D2: shorten one cut dictionary / W34 clip (r drawn here)."""
        r = draw_r(rng)
        out = shorten(part, r)
        if self.r_log is not None:
            self.r_log.append((r, len(part), len(out)))
        return out

    def _piece_mix_example(self, rng):
        """As CComposer._piece_mix_example; every word that is not a real piece goes through _clip_for (and, arm
        D2, is shortened after its cut; real pieces never are)."""
        s = list(self.sentences[int(self.mix_index[int(rng.integers(len(self.mix_index)))])])
        self.ban.check(s)
        n = len(s)
        parts = []
        for j, t in enumerate(s):
            if t in self.pieces and rng.random() < PIECE_IN_MIX:
                parts.append(self._piece_seq_of(self._draw_piece(rng, t)))
            else:
                c, _ = self._clip_for(rng, t, False)
                part = cut_tight_for_position(c, j, n, self.tight[c.key])
                parts.append(self._short(rng, part) if self.sentence_speed else part)
        speeds = rng.uniform(*self.cfg.speed, size=n)
        parts = [aug_speed(p, float(f)) for p, f in zip(parts, speeds)]
        return join_smooth(parts), s

    # ---- D1
    def strong_variation(self, rng, seq: PointSeq) -> PointSeq:
        """Addendum 10's variation of real clips (existing code), once on the whole example."""
        return self._finish(rng, self._warp(rng, seq))

    def example_counted(self, i: int, phase: int = 0):
        """-> features (T, 191), label tokens, kind ('+strong' when D1 varied it), draws thrown away (too long)."""
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            kind = self.choose_kind(rng)
            if kind == "real":
                seq, toks, kind = self._real(rng)
            elif kind == "piece_seq":
                seq, toks = self._piece_seq(rng)
            elif kind == "piece_mix":
                seq, toks = self._piece_mix(rng)
            else:
                seq, toks = self._stitched(rng, kind)
            if self.strong and kind in STRONG_KINDS and rng.random() < STRONG_SHARE:
                seq = self.strong_variation(rng, seq)
                kind = kind + "+strong"
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), toks, kind, k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")

    def w34_summary(self) -> dict:
        n = {t: sum(len(v) for v in by.values()) for t, by in self.w34.items()}
        return {"tokens": len(self.w34), "own_tokens": sorted(t for t in self.w34 if t.startswith(W34_PREFIX)),
                "clips": int(sum(n.values())), "signers": len({s for by in self.w34.values() for s in by}),
                "clips_per_token": dict(sorted(n.items())),
                "tokens_without_dictionary_clip": sorted(t for t in self.w34 if t not in self.clips)}


# ------------------------------------------------------------------ test 9
def build_test9(clips: dict[str, dict[str, list]], tight: dict, ban, n: int = TEST9_N,
                seed: int = TEST9_SEED) -> list[dict]:
    """clips: TEST signer -> token -> prepared W34 clips; tight: clip key -> tight cut or None.
    -> [{'id', 'ref', 'seq', 'signer', 'clips'}] (see the module text)."""
    signers = sorted(s for s, by in clips.items() if sum(1 for v in by.values() if v) >= 2)
    if not signers:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n * 1000):
        if len(out) >= n:
            break
        sg = signers[int(rng.integers(len(signers)))]
        words = sorted(t for t, v in clips[sg].items() if v)
        k = int(rng.integers(TEST9_LEN[0], TEST9_LEN[1] + 1))
        idx = rng.choice(len(words), size=min(k, len(words)), replace=False)
        ws = [words[i] for i in idx]
        if ban.find(ws) is not None:
            continue
        cs = [clips[sg][w][int(rng.integers(len(clips[sg][w])))] for w in ws]
        parts = [cut_tight_for_position(c, j, len(cs), tight[c.key]) for j, c in enumerate(cs)]
        out.append({"id": f"test9/{len(out):03d}:{sg}:" + "+".join(c.key for c in cs), "ref": ws,
                    "seq": join_smooth(parts), "signer": sg, "clips": [c.key for c in cs]})
    return out
