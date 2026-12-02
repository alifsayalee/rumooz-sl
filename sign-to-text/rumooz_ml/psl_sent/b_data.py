"""Stage B data side (PSL_SENTENCE_PLAN.md, Addendum 7 v2, B.3): CSLR labels, held-out sets, new words, banned
runs, the training guard and the pack's per-clip columns. Pure numpy / stdlib.

Files (relative to the repo root):
  configs/psl_sent/cslr_glosses.csv          sentence_no, folder, english, readme_sign_order, lemmas, held_out_in, note
  configs/psl_sent/b_vocab.json              output tokens (b_vocab.py)
  configs/psl_sent/b_folds/b_sets.json       held-out sets, their training sentences, new words, banned runs
  configs/psl_sent/b_folds/b_test2.json      test 2: held-out clips (20 % per sentence, fixed seed)
  configs/psl_sent/b_folds/b_test5.json      test 5: 300 dictionary words, their held-out second repetition
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import schema as S
from .b_labels import is_cslr_only, parse_label_tokens

CSLR_GLOSSES = "configs/psl_sent/cslr_glosses.csv"
B_VOCAB = "configs/psl_sent/b_vocab.json"
B_FOLDS = "configs/psl_sent/b_folds"
F_SETS, F_TEST2, F_TEST5 = "b_sets.json", "b_test2.json", "b_test5.json"
SETS = ("R1", "R2", "R3")
DISPUTED = (14,)                       # sentence 14's label is disputed: reported apart inside R3
# Addendum 7 v2, B.3: the new words of each set as written in the plan (checked against the label file)
PLAN_NEW_WORDS = {"R1": {"tv", "see", "english", "speak", "know", "hungry"},
                  "R2": {"door", "shut", "house", "come", "understand"},
                  "R3": {"ready", "water", "go", "school"}}
TEST2_SEED, TEST2_SHARE = 20261202, 0.20
TEST5_SEED, TEST5_N = 20261203, 300
SINGLE_SOURCES = ("dict", "hfad")
# Addendum 7 v2: "me" and "I" are both i (me). The clip index gives the HFAD sign `me` the lemma i (me); the
# sentence writer's lemmas are mapped the same way. The ban is expanded over SYNONYMS (also the letter `i`, so a
# letter sign cannot stand in for i (me) inside a banned run).
LEMMA_ALIASES = {"me": "i (me)"}
SYNONYMS = {"i (me)": ("me", "i")}
WHOLE_VIDEO_FLAGS = ("reps_unclear",)                      # a dictionary video that did not split: single signs only
NOT_OK_FLAGS = ("segment_not_ok", "rep_cut_unsure", "reps_unclear")


class RefusedError(RuntimeError):
    """An input check at run start failed (exit code 2)."""


def alias(lemma: str) -> str:
    return LEMMA_ALIASES.get(lemma, lemma)


class ForbiddenClipError(RuntimeError):
    pass


class BannedRunError(RuntimeError):
    pass


@dataclass(frozen=True)
class CslrSentence:
    no: int
    folder: str
    english: str
    tokens: tuple
    held_out_in: str


def read_cslr(root: Path = S.REPO) -> dict[int, CslrSentence]:
    with open(Path(root) / CSLR_GLOSSES, encoding="utf-8", newline="") as f:
        out = {}
        for r in csv.DictReader(f):
            no = int(r["sentence_no"])
            out[no] = CslrSentence(no, r["folder"], r["english"], tuple(parse_label_tokens(r["lemmas"])),
                                   (r.get("held_out_in") or "").strip())
    return out


def held_out(cs: dict[int, CslrSentence], rset: str) -> list[int]:
    return sorted(n for n, s in cs.items() if s.held_out_in == rset)


def training_sentences(cs: dict[int, CslrSentence], rset: str | None) -> list[int]:
    """The real training sentences of a B1 run on set rset (all 14 minus the three held out)."""
    out = set(held_out(cs, rset)) if rset else set(cs)
    return sorted(n for n in cs if n not in out) if rset else []


def new_words(cs: dict[int, CslrSentence], rset: str) -> dict[int, list[str]]:
    """Per held-out sentence: its words that are in no training label of the set (cslr: tokens excluded)."""
    train = {t for n in training_sentences(cs, rset) for t in cs[n].tokens}
    return {n: sorted({t for t in cs[n].tokens if t not in train and not is_cslr_only(t)})
            for n in held_out(cs, rset)}


def expand_synonyms(run: tuple, synonyms: dict = SYNONYMS) -> set[tuple]:
    """Every spelling of a run with each token replaced by any of its synonyms."""
    out = {()}
    for t in run:
        alts = (t,) + tuple(synonyms.get(t, ()))
        out = {o + (a,) for o in out for a in alts}
    return out


def banned_runs(cs: dict[int, CslrSentence], synonyms: dict = SYNONYMS) -> set[tuple]:
    """All 14 labels, and each label without its leading `what` (Addendum 7 v2, B.3), each expanded over the
    synonym table (`me house come`, `i house come` ... are banned with `i (me) house come`)."""
    runs = set()
    for s in cs.values():
        base = [tuple(s.tokens)]
        if s.tokens and s.tokens[0] == "what" and len(s.tokens) > 1:
            base.append(tuple(s.tokens[1:]))
        for r in base:
            runs |= expand_synonyms(r, synonyms)
    return runs


def banned_exact_hfad(root: Path = S.REPO) -> set[tuple]:
    """Lemma sequences of the 10 HFAD real sentences with a sign list: banned as WHOLE sequences only (as in
    stage A), with the lemma aliases applied."""
    from .folds import read_real_sentences
    lem = {}
    with open(Path(root) / "data/manifests/psl_word_table.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            lem[r["sign_id"]] = r["lemma"]
    out = set()
    for r in read_real_sentences(root):
        if r.components:
            out.add(tuple(alias(lem[f"hfad:{c}"]) for c in r.components))
    return out


def contains_run(seq: Sequence[str], runs: Iterable[tuple]) -> tuple | None:
    """The first banned run found inside seq as an unbroken run, else None."""
    seq = tuple(seq)
    for r in runs:
        n = len(r)
        for i in range(len(seq) - n + 1):
            if seq[i:i + n] == r:
                return r
    return None


class BanRuns:
    """runs: banned as an unbroken run anywhere in a sequence; exact: banned as the whole sequence."""

    def __init__(self, runs: Iterable[tuple], exact: Iterable[tuple] = ()):
        self.runs = {tuple(r) for r in runs}
        self.exact = {tuple(r) for r in exact}
        self.by_first: dict[str, list[tuple]] = {}
        for r in self.runs:
            self.by_first.setdefault(r[0], []).append(r)

    def find(self, seq: Sequence[str]) -> tuple | None:
        seq = tuple(seq)
        if seq in self.exact:
            return seq
        for i, t in enumerate(seq):
            for r in self.by_first.get(t, ()):
                if seq[i:i + len(r)] == r:
                    return r
        return None

    def check(self, seq: Sequence[str]) -> None:
        r = self.find(seq)
        if r is not None:
            raise BannedRunError(f"refusing to emit a sequence that contains the real label run {' '.join(r)!r}")


class BGuard:
    """Training refuses every clip on the forbidden set (raises ForbiddenClipError)."""

    def __init__(self, forbidden: Iterable[str], why: dict | None = None):
        self.forbidden = set(forbidden)
        self.why = why or {}

    def check(self, key: str | None = None, path: str | None = None) -> None:     # pack.PointsPack calls this
        if key in self.forbidden:
            raise ForbiddenClipError(f"training refuses held-out clip {key} ({self.why.get(key, 'held out')})")


# ------------------------------------------------------------------ pack columns (small arrays only)
def pack_columns(path: str | Path) -> dict[str, np.ndarray]:
    """The per-clip string / number columns of a stage-B pack, without loading the points."""
    cols = {}
    with np.load(path, allow_pickle=False) as z:
        for k in ("key", "signer", "gloss", "source", "label", "lemma", "group", "repetition", "flags", "offsets",
                  "segment_ok"):
            cols[k] = z[k]
        cols["info"] = json.loads(str(z["info"]))
    return cols


def load_vocab_tokens(root: Path = S.REPO, path: str | None = None) -> list[str]:
    with open(Path(path) if path else Path(root) / B_VOCAB, encoding="utf-8") as f:
        return list(json.load(f)["tokens"])


def read_folds(folds_dir: str | Path) -> tuple[dict, dict, dict]:
    d = Path(folds_dir)
    sets = json.loads((d / F_SETS).read_text(encoding="utf-8"))
    t2 = json.loads((d / F_TEST2).read_text(encoding="utf-8"))
    t5 = json.loads((d / F_TEST5).read_text(encoding="utf-8"))
    return sets, t2, t5


def make_ban(root: Path = S.REPO) -> BanRuns:
    """The stage-B ban: runs of the 14 CSLR labels (with synonyms) + the exact HFAD real sentences."""
    return BanRuns(banned_runs(read_cslr(root)), banned_exact_hfad(root))


def sha256_file(p: str | Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_run_inputs(points: str | Path, vocab_path: str | Path, cols: dict, sets: dict, test2: dict,
                     test5: dict) -> list[str]:
    """Reasons to refuse a run at its start (Addendum 7 v2 review): stale lists, stale vocabulary, gate."""
    bad = []
    if sets.get("pack_sha256") != sha256_file(points):
        bad.append("b_sets.json was made from another pack (pack_sha256 differs): run b_make_test_lists.py again")
    keys = {str(k) for k in cols["key"]}
    miss2 = [k for ids in test2["clips"].values() for k in ids if k not in keys]
    miss5 = [it["clip_id"] for it in test5["items"] if it["clip_id"] not in keys]
    if miss2:
        bad.append(f"{len(miss2)} test-2 clip ids are not in the pack (e.g. {miss2[0]})")
    if miss5:
        bad.append(f"{len(miss5)} test-5 clip ids are not in the pack (e.g. {miss5[0]})")
    with open(vocab_path, encoding="utf-8") as f:
        v = json.load(f)
    if v.get("index_sha256") != cols["info"].get("index_sha256"):
        bad.append("b_vocab.json and the pack were made from different clip indexes (index_sha256 differs)")
    if not (v.get("freeze_gate") or {}).get("passed"):
        bad.append("freeze gate not passed: some CSLR label lemma has no single-sign clip "
                   f"{(v.get('freeze_gate') or {}).get('label_lemmas_without_single_sign_clip')}")
    return bad


def forbidden_for_run(cols: dict, arm: str, rset: str | None, sets: dict, test2: dict, test5: dict) -> dict[str, str]:
    """clip key -> reason, for every clip a training run of (arm, rset) must never load. Raises RefusedError
    when a listed held-out clip is not in the pack (a stale list must never let held-out clips into training)."""
    why: dict[str, str] = {}
    keys, src, grp = cols["key"], cols["source"], cols["group"]
    have = {str(k) for k in keys}
    listed = [k for ids in test2["clips"].values() for k in ids] + [it["clip_id"] for it in test5["items"]]
    missing = [k for k in listed if k not in have]
    if missing:
        raise RefusedError(f"{len(missing)} held-out clip ids of the lists are not in the pack (e.g. {missing[0]})")
    held = set(sets["sets"][rset]["held_out"]) if rset else set()
    for k, s, g in zip(keys, src, grp):
        k, s, g = str(k), str(s), str(g)
        if s == "hfad_sentence":
            why[k] = "HFAD real sentence (test 4)"
        elif s == "fesf":
            why[k] = "psl.org.pk sentence (test 3)"
        elif s == "cslr":
            no = int(g.split(":")[1])
            if arm == "B0":
                why[k] = "real sentence (arm B0 never sees one)"
            elif no in held:
                why[k] = f"held-out sentence {no} of {rset} (test 1)"
    for no, ids in test2["clips"].items():
        if arm == "B1" and int(no) not in held:
            for k in ids:
                why[k] = f"test 2 clip of sentence {no}"
    for it in test5["items"]:
        why[it["clip_id"]] = f"test 5: second repetition of {it['lemma']}"
    return why
