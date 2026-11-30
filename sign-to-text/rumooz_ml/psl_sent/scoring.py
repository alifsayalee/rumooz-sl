"""Plan section 6: strict / lenient WER, reference lines, paired bootstrap, seed check, "X beats Y" (numpy).

All WER counting goes through rumooz_ml.metrics (edit_counts / corpus_wer); nothing is re-implemented here.
Comparisons use exact fractions of integer error counts, so a tie is a tie.
"""
from __future__ import annotations

import csv
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from rumooz_ml.metrics import EditCounts, corpus_wer, edit_counts

from . import schema as S

REFERENCE_LINES = (
    ("always 'that aaia(came)'", ("that", "aaia(came)")),
    ("always 'that'", ("that",)),
    ("silent", ()),
)
BEAT_MIN_POOLED = Fraction(10, 100)      # 10 WER points
SEED_MAX_DIFF = Fraction(10, 100)        # 10 WER points
N_BOOT = 10_000
BOOT_SEED = 0


# ------------------------------------------------------------------ families (lenient WER)
def load_families(path: str | Path = S.REPO / S.FAMILIES) -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as f:
        return {r[S.FAM_GLOSS]: r[S.FAM_FAMILY] for r in csv.DictReader(f)}


def map_families(seq: Sequence[str], families: Mapping[str, str] | None) -> list[str]:
    """Lenient counting: a gloss in the table becomes 'family:<name>'; any other gloss stays itself."""
    if not families:
        return list(seq)
    return [("family:" + families[g]) if g in families else g for g in seq]


def wer(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]],
        families: Mapping[str, str] | None = None) -> EditCounts:
    return corpus_wer([map_families(r, families) for r in refs], [map_families(h, families) for h in hyps])


def per_clip(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]],
             families: Mapping[str, str] | None = None) -> list[EditCounts]:
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps must have the same length")
    return [edit_counts(map_families(r, families), map_families(h, families)) for r, h in zip(refs, hyps)]


def reference_lines(refs: Sequence[Sequence[str]], families: Mapping[str, str] | None = None) -> dict[str, EditCounts]:
    return {name: wer(refs, [list(ans)] * len(refs), families) for name, ans in REFERENCE_LINES}


def exact_share(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]],
                families: Mapping[str, str] | None = None) -> tuple[int, int]:
    """Test 3: number of clips whose output is exactly the right sign and nothing else, and the clip count."""
    ok = sum(1 for r, h in zip(refs, hyps) if map_families(h, families) == map_families(r, families))
    return ok, len(refs)


def frac(c: EditCounts) -> Fraction:
    return Fraction(c.errors, c.ref_len) if c.ref_len else Fraction(0)


# ------------------------------------------------------------------ paired bootstrap over clips
def paired_bootstrap(err_x: Sequence[int], err_y: Sequence[int], ref_len: Sequence[int],
                     n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """95% range of pooled WER_X - WER_Y when whole clips are resampled with replacement (paired)."""
    ex, ey, rl = (np.asarray(a, dtype=np.int64) for a in (err_x, err_y, ref_len))
    n = len(rl)
    if not (len(ex) == len(ey) == n) or n == 0:
        raise ValueError("need the same, non-zero number of clips")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for a in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - a), n))
        r = rl[idx].sum(1)
        diffs[a:a + len(idx)] = (ex[idx].sum(1) - ey[idx].sum(1)) / np.maximum(r, 1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"observed": float((ex.sum() - ey.sum()) / rl.sum()), "lo": float(lo), "hi": float(hi),
            "n_boot": n_boot, "seed": seed, "n_clips": n}


# ------------------------------------------------------------------ decision rules
def beats(fold_x: Mapping[int, EditCounts], fold_y: Mapping[int, EditCounts],
          clips_x: Sequence[EditCounts], clips_y: Sequence[EditCounts],
          n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """'Arm X beats arm Y' (plan section 6): X's WER is lower in ALL folds (a tie is not lower), AND the
    pooled difference is at least 10 points, AND the paired bootstrap 95% range of WER_X - WER_Y lies
    entirely below 0. `clips_*` are the per-clip counts in the same clip order for both arms."""
    folds = sorted(fold_x)
    if sorted(fold_y) != folds:
        raise ValueError("arms cover different folds")
    lower_all = all(frac(fold_x[k]) < frac(fold_y[k]) for k in folds)
    px = sum(clips_x, EditCounts())
    py = sum(clips_y, EditCounts())
    if px.ref_len != py.ref_len:
        raise ValueError("clip lists differ")
    pooled_diff = Fraction(py.errors - px.errors, px.ref_len)      # positive = X better
    big_enough = pooled_diff >= BEAT_MIN_POOLED
    boot = paired_bootstrap([c.errors for c in clips_x], [c.errors for c in clips_y],
                            [c.ref_len for c in clips_x], n_boot, seed)
    boot_ok = boot["hi"] < 0.0
    return {"beats": bool(lower_all and big_enough and boot_ok), "lower_in_all_folds": lower_all,
            "pooled_diff_points": float(pooled_diff * 100), "pooled_diff_at_least_10": big_enough,
            "bootstrap": boot, "bootstrap_excludes_0": boot_ok}


def seed_check(seed0: EditCounts, seed1: EditCounts) -> dict:
    """The two seeds of arm S on fold 1: a difference of 10 points or more makes every comparison 'cannot tell'."""
    d = abs(frac(seed0) - frac(seed1))
    return {"diff_points": float(d * 100), "passed": d < SEED_MAX_DIFF}


def verdict(x: str, y: str, result: dict, seed_ok: bool) -> str:
    if not seed_ok:
        return f"cannot tell (seed check failed): {x} vs {y}"
    if result["beats"]:
        return f"{x} beats {y}"
    return f"cannot tell with 30 clips whether {x} beats {y}"
