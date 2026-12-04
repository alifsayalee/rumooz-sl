"""Stage S (PSL_SENTENCE_PLAN.md, Addendum 21, S.2): run S1's composer. Pure numpy. Stage D code
(d_compose.DComposer, arm D1) is reused and not changed; run S0 is arm D1 itself (a plain DComposer).

S1 = arm D1 with one more kind, `sent_real`, at share 0.10 of all examples, taken from the kind `written` (D1's
  written share is 0.30 x 0.6 = 0.18; it becomes 0.08; every other share is unchanged). Implemented in
  choose_kind: D1's draw is made unchanged; when it gives `written`, a second draw turns it into `sent_real` with
  chance 0.10 / 0.18.
  A `sent_real` example: one T clip drawn uniformly among ALL T clips (both repetitions of every T sentence),
  whole (the prepared clip from its first to its last frame), label = its draft label (s_split.json). It gets the
  whole-example augmentation that every stitched example of D1 gets (augment_example with the composer's cfg,
  B_AUG: mirror 1 in 4 ...), then, with chance 0.5 (STRONG_SHARE), the Addendum 10 strong variation exactly as
  D1 gives it to its stitched kinds (DComposer.strong_variation: time warp of 1 to 4 stretches at 0.7 to 1.45,
  width / height stretch up to 12 %, augment_example(..., REAL_AUG)); such an example's kind is 'sent_real+strong'.
  No ban is applied to the label (it is a real clip's own label, like the CSLR real clips).

LEAK RULE (S.1): only T clips can be drawn. SComposer raises ForbiddenClipError at construction when a clip that
is not a T clip of the split (by key AND by sentence id), or a clip on the run's forbidden list, is handed to it.
The training script reads the pack through a guard whose forbidden list is stage D's list (every psl.org.pk clip
forbidden) minus exactly the T clips.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .b_compose import MIX_B0
from .b_data import ForbiddenClipError
from .c_compose import C_SHARES
from .compose import augment_example
from .d_compose import STRONG_KINDS, STRONG_SHARE, DComposer
from .features import to_features
from .s_data import sentence_of_key

S_ARMS = ("S0", "S1")
SENT_REAL = "sent_real"
SENT_REAL_SHARE = 0.10
WRITTEN_SHARE_D1 = C_SHARES[3] * MIX_B0[0]          # 0.18: the share of `written` in arm D1
P_SENT_REAL_OF_WRITTEN = SENT_REAL_SHARE / WRITTEN_SHARE_D1


class SComposer(DComposer):
    """Run S1: a built arm-D1 DComposer (`base`, taken over as it is: the same clips, sentence lists, tight cuts,
    W34 clips, pieces, seed) plus the T clips.

    sent_clips: sentence id -> prepared T clips; sent_labels: sentence id -> label tokens; t_keys: every T clip key
    of the split; t_ids: the T sentence ids of the split; forbidden_keys: the run's forbidden list (must not hold a
    T clip; every other psl.org.pk clip must be on it)."""

    def __init__(self, base: DComposer, sent_clips: dict[str, list], sent_labels: dict[str, tuple],
                 t_keys: Iterable[str], t_ids: Iterable[str], forbidden_keys: Iterable[str]):
        if not isinstance(base, DComposer) or base.arm != "D1":
            raise ValueError("run S1 is built on an arm-D1 DComposer")
        self.__dict__.update(base.__dict__)
        t_keys, t_ids, forbidden = set(t_keys), {str(s) for s in t_ids}, set(forbidden_keys)
        if t_keys & forbidden:
            raise ForbiddenClipError(f"T clips are on the run's forbidden list: {sorted(t_keys & forbidden)[:3]}")
        self.sent: dict[str, list] = {}
        self.sent_labels: dict[str, tuple] = {}
        for sid, cl in sent_clips.items():
            sid = str(sid)
            if sid not in t_ids:
                raise ForbiddenClipError(f"sentence {sid} is not a T sentence of the split")
            lab = tuple(sent_labels[sid])
            miss = [t for t in lab if t not in self.tidx]
            if len(lab) < 2 or miss:
                raise ValueError(f"T sentence {sid}: label {list(lab)} (not in the sign list: {miss})")
            for c in cl:
                if c.key in forbidden or c.key not in t_keys or not c.key.startswith("fesf/") \
                        or sentence_of_key(c.key) != sid:
                    raise ForbiddenClipError(f"clip {c.key} is not a T clip of sentence {sid}")
            if cl:
                self.sent[sid] = list(cl)
                self.sent_labels[sid] = lab
        if not self.sent:
            raise ValueError("run S1 needs T clips")
        # one flat list: a T clip is drawn uniformly among all T clips
        self.sent_flat = [(sid, i) for sid in sorted(self.sent, key=int) for i in range(len(self.sent[sid]))]
        self.arm = "S1"

    def choose_kind(self, rng) -> str:
        k = super().choose_kind(rng)
        if k == "written" and rng.random() < P_SENT_REAL_OF_WRITTEN:
            return SENT_REAL
        return k

    def _sent_real(self, rng):
        sid, i = self.sent_flat[int(rng.integers(len(self.sent_flat)))]
        c = self.sent[sid][i]
        seq = c.seq.slice(0, len(c.seq) - 1)
        return augment_example(seq, rng, self.cfg), list(self.sent_labels[sid]), c.key

    def example_counted(self, i: int, phase: int = 0):
        """As DComposer.example_counted (arm D1), plus the kind sent_real."""
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            kind = self.choose_kind(rng)
            if kind == SENT_REAL:
                seq, toks, _ = self._sent_real(rng)
                if rng.random() < STRONG_SHARE:
                    seq = self.strong_variation(rng, seq)
                    kind = kind + "+strong"
            else:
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

    def sent_summary(self) -> dict:
        n = [len(c.seq) for cl in self.sent.values() for c in cl]
        return {"sentences": len(self.sent), "clips": len(self.sent_flat),
                "label_signs": int(sum(len(v) for v in self.sent_labels.values())),
                "frames_min": int(min(n)), "frames_median": float(np.median(n)), "frames_max": int(max(n)),
                "clips_over_max_len": int(sum(1 for x in n if x > self.max_len)),
                "share_sent_real": SENT_REAL_SHARE, "p_sent_real_of_written": P_SENT_REAL_OF_WRITTEN}
