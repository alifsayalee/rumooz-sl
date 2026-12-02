"""Stage B: split a video that shows a sign (or a sentence) TWICE into its two repetitions (pure numpy).

The cut rule itself is the data helper's `segment_sign` (scripts/psl_sent/psl_data_common.py, not edited);
it is passed in as `segment_fn` so this module has no path tricks. `segment_fn(lm, fps, width, height,
repeats=...)` returns a dict with `runs` (raised stretches, inclusive frames), `sign_start`, `sign_end`,
`segment_ok`, `reason`, `note`.

Dictionary videos (`split_dictionary`): with `repeats=True` the rule gives the raised stretches. Exactly two
stretches of similar length (shortest >= REP_RATIO x longest) = a clean split: the video is cut in the middle
of the rest between them, and each half is cut again by the same rule on its own (one clip at a time), giving
that repetition's signing part. Anything else -> ONE row, the whole signing part, flagged `reps_unclear`.

Sentence videos (`split_sentence`, psl.org.pk sentences): the hands may drop between the signs of one
sentence, so the raised stretches are put into two groups at the LONGEST rest gap between them; the split is
clean when both groups last similarly long (shorter >= REP_RATIO x longer). Otherwise one row, `reps_unclear`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

REP_RATIO = 0.5


@dataclass
class Piece:
    start: int              # extent of the clip inside the file (inclusive): rest around the repetition included
    end: int
    sign_start: int         # signing part inside the file (inclusive)
    sign_end: int
    repetition: int         # 1, 2, or 0 = the whole video as one row
    flags: list = field(default_factory=list)


def _sub_cut(lm, a, b, fps, width, height, segment_fn, repeats=True):
    seg = segment_fn(lm[a:b + 1], fps, width, height, repeats=repeats)
    flags = []
    if not seg.get("segment_ok"):
        flags.append("rep_cut_unsure:" + (seg.get("reason") or "?"))
    for n in str(seg.get("note") or "").split(";"):
        if n in ("starts_up", "ends_up"):
            flags.append(n)
    return a + int(seg["sign_start"]), a + int(seg["sign_end"]), flags


def _two_pieces(lm, runs, t, fps, width, height, segment_fn, sub_repeats=True):
    """Cut at the middle of the rest between the end of group 1 and the start of group 2; each half is cut
    again by the rule (repeats=True for a dictionary half: one sign; False for a sentence half: first to last
    raised stretch)."""
    (a1, b1), (a2, b2) = runs
    mid = (b1 + a2) // 2
    out = []
    for k, (lo, hi) in enumerate(((0, mid), (mid + 1, t - 1)), start=1):
        s, e, flags = _sub_cut(lm, lo, hi, fps, width, height, segment_fn, repeats=sub_repeats)
        out.append(Piece(lo, hi, s, e, k, flags))
    return out


def _whole(seg, t, flags):
    """One row: the whole signing part = from the first to the last raised stretch (the rule may have picked
    just one repetition of several), widened as the rule widened it; the whole clip when the rule found none."""
    reason = seg.get("reason") or ""
    fl = list(flags) + ([f"rule:{reason}"] if reason else [])
    runs = seg.get("runs") or []
    if seg.get("segment_ok") or reason == "uneven_runs":
        a, b = int(seg["sign_start"]), int(seg["sign_end"])
        if runs:
            a, b = min(a, int(runs[0][0])), max(b, int(runs[-1][1]))
        return [Piece(0, t - 1, a, b, 0, fl)]
    return [Piece(0, t - 1, 0, t - 1, 0, fl)]


def split_dictionary(lm: np.ndarray, fps: float, width: float, height: float,
                     segment_fn: Callable) -> tuple[list[Piece], dict]:
    """Two rows for a clean two-repetition video, else one row flagged reps_unclear."""
    t = int(len(lm))
    seg = segment_fn(lm, fps, width, height, repeats=True)
    runs = [tuple(r) for r in seg.get("runs") or []]
    lens = [b - a + 1 for a, b in runs]
    info = {"n_runs": len(runs), "runs": runs, "rule_reason": seg.get("reason") or "", "rule_note": seg.get("note") or ""}
    if len(runs) == 2 and min(lens) >= REP_RATIO * max(lens):
        info["clean"] = True
        return _two_pieces(lm, runs, t, fps, width, height, segment_fn), info
    info["clean"] = False
    return _whole(seg, t, ["reps_unclear", f"n_runs:{len(runs)}"]), info


def group_by_longest_gap(runs: list[tuple[int, int]]) -> list[tuple[int, int]] | None:
    """Two groups of runs split at the longest gap: [(start of group 1, end of group 1), (start 2, end 2)]."""
    if len(runs) < 2:
        return None
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    g = int(np.argmax(gaps))
    return [(runs[0][0], runs[g][1]), (runs[g + 1][0], runs[-1][1])]


def split_sentence(lm: np.ndarray, fps: float, width: float, height: float,
                   segment_fn: Callable) -> tuple[list[Piece], dict]:
    t = int(len(lm))
    seg = segment_fn(lm, fps, width, height, repeats=True)
    runs = [tuple(r) for r in seg.get("runs") or []]
    info = {"n_runs": len(runs), "runs": runs, "rule_reason": seg.get("reason") or "", "rule_note": seg.get("note") or ""}
    groups = group_by_longest_gap(runs)
    if groups:
        lens = [b - a + 1 for a, b in groups]
        if min(lens) >= REP_RATIO * max(lens):
            info["clean"] = True
            pieces = _two_pieces(lm, groups, t, fps, width, height, segment_fn, sub_repeats=False)
            # inside one repetition of a sentence the hands may go down between signs: keep first..last run
            for p, (ga, gb) in zip(pieces, groups):
                p.sign_start, p.sign_end = min(p.sign_start, ga), max(p.sign_end, gb)
            return pieces, info
    info["clean"] = False
    return _whole(seg, t, ["reps_unclear", f"n_runs:{len(runs)}"]), info


def overlap_share(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Overlap of two intervals divided by the length of the LONGER one (0..1): > 0.5 means the overlap covers
    more than half of each interval."""
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    inter = max(0.0, hi - lo)
    longer = max(a[1] - a[0], b[1] - b[0])
    return inter / longer if longer > 0 else 0.0
