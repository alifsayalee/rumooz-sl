"""Plan sections 3 and 9: the three leave-one-person-out folds and the two leak guards (pure numpy / stdlib).

- Fold k holds out schema.FOLD_TEST_SIGNER[k] and trains on the single-sign clips of the other two people.
- Forbidden in training (per fold, written to a file first): every clip of the test person and all 39 real
  sentence clips (13 sentence entries x 3 people). `FoldGuard.check` RAISES ForbiddenFileError for any of them.
- The 10 real sign sequences are written to a file; `BanList.check` RAISES BannedSequenceError when the
  training code is about to emit one of them.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from . import schema as S


class ForbiddenFileError(RuntimeError):
    pass


class BannedSequenceError(RuntimeError):
    pass


# ------------------------------------------------------------------ reading the inputs
def read_hfad_glosses(repo: Path = S.REPO) -> list[str]:
    with open(Path(repo) / S.HFAD_INDEX, encoding="utf-8", newline="") as f:
        glosses = [r[S.HFAD_INDEX_GLOSS] for r in csv.DictReader(f)]
    if len(set(glosses)) != len(glosses):
        raise ValueError("duplicate glosses in hfad_index.csv")
    return glosses


@dataclass
class RealSentence:
    gloss: str                       # the entry's own gloss (file pk-hfad-1_<gloss>.npz)
    components: list[str] | None     # true sign sequence, None for the 3 without a sign list


def read_real_sentences(repo: Path = S.REPO) -> list[RealSentence]:
    with open(Path(repo) / S.SENTENCE_MAPPING, encoding="utf-8") as f:
        blocks = json.load(f)
    out = []
    for blk in blocks:
        for e in blk["mapping"]:
            lab = e[S.MAPPING_LABEL]
            if not lab.startswith(S.FILE_PREFIX):
                raise ValueError(f"unexpected label {lab!r}")
            comps = e.get(S.MAPPING_COMPONENTS)
            comps = [c[len(S.FILE_PREFIX):] if c.startswith(S.FILE_PREFIX) else c for c in comps] if comps else None
            out.append(RealSentence(lab[len(S.FILE_PREFIX):], comps))
    return out


def vocabulary(glosses: Sequence[str], real: Sequence[RealSentence]) -> list[str]:
    """The single signs: every HFAD gloss that is not a real sentence entry, in hfad_index order."""
    sent = {r.gloss for r in real}
    return [g for g in glosses if g not in sent]


def banned_sequences(real: Sequence[RealSentence]) -> list[list[str]]:
    return [list(r.components) for r in real if r.components]


def train_signers(fold: int) -> list[str]:
    test = S.FOLD_TEST_SIGNER[fold]
    return [s for s in S.SIGNERS if s != test]


def forbidden_entries(fold: int, glosses: Sequence[str], real: Sequence[RealSentence]) -> list[tuple[str, str]]:
    """(clip key, file path relative to the repo) of every file training must never open in this fold."""
    test = S.FOLD_TEST_SIGNER[fold]
    out, seen = [], set()
    for g in glosses:
        k = S.clip_key(test, g)
        out.append((k, S.clip_relpath(test, g)))
        seen.add(k)
    for r in real:
        for s in S.SIGNERS:
            k = S.clip_key(s, r.gloss)
            if k not in seen:
                out.append((k, S.clip_relpath(s, r.gloss)))
                seen.add(k)
    return out


def _norm_path(p: str) -> str:
    return str(p).replace("\\", "/").strip().lower()


# ------------------------------------------------------------------ guards
class FoldGuard:
    def __init__(self, entries: Iterable[tuple[str, str]], fold: int | None = None):
        entries = list(entries)
        self.fold = fold
        self.keys = {k for k, _ in entries}
        self.paths = {_norm_path(p) for _, p in entries}
        self.names = {_norm_path(p).rsplit("/", 2)[-2] + "/" + _norm_path(p).rsplit("/", 1)[-1] for _, p in entries}
        if not self.keys:
            raise ValueError("empty forbidden list")

    @classmethod
    def from_file(cls, path: str | Path, fold: int | None = None) -> "FoldGuard":
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                k, p = line.split("\t")
                rows.append((k, p))
        return cls(rows, fold)

    def is_forbidden(self, key: str | None = None, path: str | None = None) -> bool:
        if key is not None and key in self.keys:
            return True
        if path is not None:
            n = _norm_path(path)
            if n in self.paths or any(n.endswith("/" + q) for q in self.paths):
                return True
            tail = "/".join(n.rsplit("/", 2)[-2:])
            if tail in self.names:
                return True
        return False

    def check(self, key: str | None = None, path: str | None = None) -> None:
        if self.is_forbidden(key, path):
            raise ForbiddenFileError(f"training refuses a forbidden file (fold {self.fold}): key={key} path={path}")


class BanList:
    def __init__(self, seqs: Iterable[Sequence[str]]):
        self.seqs = {tuple(s) for s in seqs}
        if not self.seqs:
            raise ValueError("empty ban list")

    @classmethod
    def from_file(cls, path: str | Path) -> "BanList":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["sequences"])

    def is_banned(self, seq: Sequence[str]) -> bool:
        return tuple(seq) in self.seqs

    def check(self, seq: Sequence[str]) -> None:
        if self.is_banned(seq):
            raise BannedSequenceError(f"refusing to emit a real test sign sequence: {' '.join(seq)}")


# ------------------------------------------------------------------ files in configs/psl_sent/folds
def write_guard_files(out_dir: str | Path, glosses: Sequence[str], real: Sequence[RealSentence]) -> dict:
    """vocab.json, banned_sequences.json, real_sentences.json and fold<k>_forbidden.txt (k = 1, 2, 3)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = vocabulary(glosses, real)
    written = {}
    p = out_dir / S.F_VOCAB
    p.write_text(json.dumps({"blank_index": 0, "glosses": vocab,
                             "note": "output index = position in glosses + 1; 0 = CTC blank"}, indent=1),
                 encoding="utf-8")
    written["vocab"] = p
    p = out_dir / S.F_BANNED
    p.write_text(json.dumps({"sequences": banned_sequences(real),
                             "note": "the 10 real HFAD sign sequences: training never emits them"}, indent=1),
                 encoding="utf-8")
    written["banned"] = p
    p = out_dir / S.F_REAL
    p.write_text(json.dumps([{"gloss": r.gloss, "components": r.components} for r in real], indent=1),
                 encoding="utf-8")
    written["real"] = p
    for fold in S.FOLD_TEST_SIGNER:
        p = out_dir / S.f_forbidden(fold)
        rows = forbidden_entries(fold, glosses, real)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# fold {fold}: test person {S.FOLD_TEST_SIGNER[fold]}; {len(rows)} files training must never open\n")
            for k, path in rows:
                f.write(f"{k}\t{path}\n")
        written[f"forbidden{fold}"] = p
    return written


def load_vocab(folds_dir: str | Path) -> list[str]:
    with open(Path(folds_dir) / S.F_VOCAB, encoding="utf-8") as f:
        return list(json.load(f)["glosses"])


# ------------------------------------------------------------------ training pool (the guarded loader)
class TrainPool:
    """Prepared single-sign clips of the two training people of a fold.

    Every clip is read through a guarded PointsPack (raises for a forbidden file) and the pool itself
    refuses the test person and any gloss outside the vocabulary.
    """

    def __init__(self, pack, guard: FoldGuard, fold: int, vocab: Sequence[str]):
        from .pack import prepare
        if pack.guard is None:
            raise ValueError("TrainPool needs a guarded PointsPack")
        self.fold = fold
        self.signers = train_signers(fold)
        self.vocab = list(vocab)
        self.clips = {}
        self.width_cases = {}
        for g in self.vocab:
            for s in self.signers:
                key = S.clip_key(s, g)
                guard.check(key=key, path=pack.path_of(key) if key in pack else None)
                if key not in pack:
                    raise KeyError(f"training clip missing from the pack: {key}")
                c = prepare(pack.raw(key))
                self.clips[(g, s)] = c
                self.width_cases[key] = c.prepared.width_case

    def get(self, gloss: str, signer: str):
        if signer not in self.signers:
            raise ForbiddenFileError(f"signer {signer} is not a training person of fold {self.fold}")
        return self.clips[(gloss, signer)]
