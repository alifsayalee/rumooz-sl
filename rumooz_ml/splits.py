"""Train/test splits.

THE RULE: every number we report must come from people the model never saw
in training (signer-independent). Repetition splits (rep 1 train, rep 2
test) are ONLY for reproducing Hamza & Wali's baseline, and must be labelled
"same signer, same video" whenever they are shown.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

from .manifest import ClipRecord


def load_vocab(path: str | Path) -> list[str]:
    """One gloss per line; '#' starts a comment."""
    words = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            words.append(line)
    return words


def _require_signers(records: Sequence[ClipRecord]) -> None:
    missing = [r.clip_id for r in records if not r.signer_id]
    if missing:
        raise ValueError(f"{len(missing)} clips have no signer_id (e.g. {missing[:3]}); "
                         "label signers before making signer-independent splits")


def leave_one_signer_out(records: Sequence[ClipRecord]) -> Iterator[tuple[str, list[int], list[int]]]:
    """Yields (held_out_signer, train_indices, test_indices)."""
    _require_signers(records)
    for s in sorted({r.signer_id for r in records}):
        train = [i for i, r in enumerate(records) if r.signer_id != s and r.is_test_only != "1"]
        test = [i for i, r in enumerate(records) if r.signer_id == s]
        yield s, train, test


def held_out_test(records: Sequence[ClipRecord]) -> tuple[list[int], list[int]]:
    """Main protocol: train on everything not marked test-only, test on the
    `is_test_only == "1"` clips (our own recordings of new people).
    Fails if any test signer also appears in training."""
    _require_signers(records)
    train = [i for i, r in enumerate(records) if r.is_test_only != "1"]
    test = [i for i, r in enumerate(records) if r.is_test_only == "1"]
    overlap = {records[i].signer_id for i in train} & {records[i].signer_id for i in test}
    if overlap:
        raise ValueError(f"signer(s) {sorted(overlap)} appear in both train and test")
    return train, test


def repetition_split(records: Sequence[ClipRecord], vocab: Sequence[str] | None = None) -> tuple[list[int], list[int]]:
    """Hamza & Wali style: repetition 1 -> train, repetition 2 -> test.
    SAME SIGNER, SAME VIDEO. Baseline reproduction only."""
    keep = set(g.upper() for g in vocab) if vocab else None
    train, test = [], []
    for i, r in enumerate(records):
        if r.source != "psl_dictionary" or (keep is not None and r.gloss.upper() not in keep):
            continue
        if r.repetition == "1":
            train.append(i)
        elif r.repetition == "2":
            test.append(i)
    return train, test
