"""Stage C (PSL_SENTENCE_PLAN.md, Addendum 12): arm C1, real word pieces mixed into new sentences; set ALL;
test 6. Pure numpy. Stage B code (b_compose.BComposer) is reused by inheritance and not changed, so arms B0 and
B1 make exactly the examples they made before.

Word pieces: data/manifests/psl_c_pieces.csv (scripts/psl_sent/c_transfer.py), one row per word of a real CSLR
clip, frames `start`..`end` (both included) of the PREPARED clip (pack.prepare(pack.raw(clip_id)).seq, 25 fps).
Only rows with ok == 1 are used (a clip is all-ok or not at all).

C1 = with these chances (one draw per example):
  0.20  a real example exactly as arm B1 makes it (BComposer._real: 'real' / 'real_pair' / 'real_plus');
  0.25  'piece_seq': 1 to 6 DIFFERENT words that have training pieces, in random order; per word one piece drawn
        at random among that word's training pieces (any clip); each piece its own speed 0.7 to 1.4; joined
        with join_smooth; label = the words. Redrawn when it contains a held-out label as a run (held_ban) or
        is exactly a training label (so that this kind really makes new sentences);
  0.25  'piece_mix': a written sentence of the pool that contains at least one piece word (indexed once; when
        there is none, any sentence); each piece word is a real piece (used whole, at any position) with
        chance 0.7, every other word a dictionary / HFAD clip cut by position (cut_tight_for_position) as in
        stitched sentences; every part gets its own speed from cfg.speed; joined with join_smooth;
  0.30  a stitched example exactly as arm B0 makes it (written / single / random 0.6 / 0.2 / 0.2).
'piece_seq' and 'piece_mix' then get the width / height stretch and augment_example(..., REAL_AUG), like real
examples. Every random number comes from default_rng([seed, phase, example number]).

LEAK RULES: pieces come ONLY from the run's real training clips (the clips arm B1 trains on: sentences of the
set's training list, clips not in test 2); a piece of any other clip raises ForbiddenClipError at construction
(also when its clip is on the run's forbidden list). The written pool is already clean of all 14 labels.

Test 6 (build_test6): 300 sequences of 2 to 5 different words in random order, every piece from the run's TEST-2
clips (ok rows only), no augmentation, no speed change, joined with join_smooth; a draw that contains one of the
14 labels (with or without its leading `what`, over the synonyms) as a run is skipped. Seed 20261203.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .b_compose import MIX_B0, REAL_AUG, REAL_STRETCH_XY, BComposer
from .b_data import BanRuns, ForbiddenClipError
from .compose import aug_speed, augment_example, cut_tight_for_position, join_smooth
from .features import PointSeq, frame_times, grid_25, to_features

PIECES = "data/manifests/psl_c_pieces.csv"
C_SHARES = (0.20, 0.25, 0.25, 0.30)      # real (as B1), piece_seq, piece_mix, stitched (as B0)
PIECE_SEQ_LEN = (1, 6)                    # both included
PIECE_IN_MIX = 0.7                        # chance that a piece word of a mixed sentence is a real piece
TEST6_SEED, TEST6_N, TEST6_LEN = 20261203, 300, (2, 5)
ALL = "ALL"


@dataclass(frozen=True)
class Piece:
    clip_id: str
    sentence: int
    pos: int
    lemma: str
    start: int
    end: int

    @property
    def pid(self) -> str:
        return f"{self.clip_id}@{self.start}-{self.end}"


# ------------------------------------------------------------------ reading and checking the pieces file
def read_piece_rows(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ok_pieces(rows: Iterable[dict]) -> list[Piece]:
    """The usable pieces (ok == 1), in file order."""
    return [Piece(r["clip_id"], int(r["sentence"]), int(r["pos"]), r["lemma"], int(r["start"]), int(r["end"]))
            for r in rows if str(r["ok"]).strip() == "1"]


def prepared_lengths(points: str | Path) -> dict[str, int]:
    """clip key -> number of frames of pack.prepare(pack.raw(key)).seq, computed from the time stamps only (no
    points are read): the prepared clip is the 25 fps grid over the clip's frame times (features.prepare_clip)."""
    with np.load(points, allow_pickle=False) as z:
        keys, offs, t_ms, has_t, fps = z["key"], z["offsets"], z["t_ms"], z["has_t"], z["fps"]
    out = {}
    for i, k in enumerate(keys):
        a, b = int(offs[i]), int(offs[i + 1])
        n = b - a
        out[str(k)] = 0 if n == 0 else len(grid_25(frame_times(n, t_ms[a:b] if has_t[i] else None, float(fps[i]))))
    return out


def check_piece_rows(rows: list[dict], lengths: dict[str, int], groups: dict[str, str],
                     labels: dict[int, tuple]) -> list[str]:
    """Reasons to refuse a run (exit 2): a clip not in the pack, a clip of another sentence or source, a frame
    count that is not the prepared clip's (the file was made from another pack), a usable row outside its clip,
    a word that is not the label's word at that position. Rows with ok == 0 are only checked for their clip."""
    bad = []
    for r in rows:
        k = r["clip_id"]
        if k not in lengths:
            bad.append(f"pieces file: clip {k} is not in the pack")
            continue
        no = int(r["sentence"])
        if groups.get(k) != f"cslr:{no}":
            bad.append(f"pieces file: clip {k} is not a CSLR clip of sentence {no} (group {groups.get(k)})")
            continue
        n = lengths[k]
        if int(r["n_frames"]) != n:
            bad.append(f"pieces file: clip {k} has {r['n_frames']} frames in the file, {n} prepared frames in the pack")
            continue
        if str(r["ok"]).strip() != "1":
            continue
        a, b, pos = int(r["start"]), int(r["end"]), int(r["pos"])
        if not 0 <= a <= b < n:
            bad.append(f"pieces file: piece {k} {r['lemma']} frames {a}..{b} outside the clip (0..{n - 1})")
        lab = labels.get(no, ())
        if int(r["n_tokens"]) != len(lab) or not 0 <= pos < len(lab) or lab[pos] != r["lemma"]:
            bad.append(f"pieces file: {k} word {pos} is {r['lemma']!r}, the label of sentence {no} is {list(lab)}")
    return bad


def sets_with_all(sets: dict, labels: dict[int, tuple]) -> dict:
    """A copy of b_sets.json's content with set ALL added: nothing held out, all 14 sentences trained on (the
    test-2 clips stay out through b_data.forbidden_for_run, which reads b_test2.json). The file is not changed."""
    out = dict(sets)
    out["sets"] = dict(sets["sets"])
    out["sets"][ALL] = {"held_out": [], "training": sorted(int(n) for n in labels), "new_words": [],
                        "new_words_per_sentence": {}}
    return out


# ------------------------------------------------------------------ arm C1
class CComposer(BComposer):
    """Arm C1. Same arguments as BComposer (arm B1's real clips and labels) plus:
    pieces: Piece rows (ok only) of the run's TRAINING clips; forbidden_keys: every clip key the run must not
    train on (b_data.forbidden_for_run). Raises ForbiddenClipError for a piece of any other clip."""

    def __init__(self, clips_by_lemma: dict[str, list], tight: dict, sentences: Sequence[tuple], ban: BanRuns,
                 tokens: Sequence[str], max_len: int, seed: int, real_clips: dict[int, list],
                 real_labels: dict[int, tuple], pieces: Sequence[Piece], forbidden_keys: Iterable[str], cfg=None,
                 whole_video_keys: Iterable[str] = ()):
        kw = {} if cfg is None else {"cfg": cfg}
        super().__init__("B1", clips_by_lemma, tight, sentences, ban, tokens, max_len, seed, real_clips=real_clips,
                         real_labels=real_labels, whole_video_keys=whole_video_keys, **kw)
        self.arm = "C1"
        forbidden = set(forbidden_keys)
        by_key = {}
        for no, cl in self.real.items():
            for c in cl:
                if c.key in forbidden:
                    raise ForbiddenClipError(f"real training clip {c.key} is on the run's forbidden list")
                by_key[c.key] = (no, c)
        self.piece_clips = by_key
        self.pieces: dict[str, list[Piece]] = {}
        for p in pieces:
            if p.clip_id in forbidden or p.clip_id not in by_key:
                raise ForbiddenClipError(f"piece {p.pid} ({p.lemma}) is not from a real training clip of this run")
            no, c = by_key[p.clip_id]
            if p.sentence != no:
                raise ForbiddenClipError(f"piece {p.pid} says sentence {p.sentence}, its clip is of sentence {no}")
            if not 0 <= p.start <= p.end < len(c.seq):
                raise ValueError(f"piece {p.pid} outside its clip (0..{len(c.seq) - 1})")
            if p.lemma not in self.tidx:
                raise ValueError(f"piece word {p.lemma!r} is not an output token")
            self.pieces.setdefault(p.lemma, []).append(p)
        if not self.pieces:
            raise ValueError("arm C1 needs word pieces of the training clips")
        self.piece_words = sorted(self.pieces)
        self.train_labels = {tuple(self.real_labels[n]) for n in self.real_sents}
        pw = set(self.piece_words)
        # pool sentences that hold at least one piece word, indexed once (numpy: small to send to loader workers)
        idx = [i for i, s in enumerate(self.sentences) if any(t in pw for t in s)]
        self.mix_index = np.asarray(idx if idx else range(len(self.sentences)), dtype=np.int64)
        self.mix_has_piece_word = bool(idx)

    # ---- pieces
    def _piece_seq_of(self, p: Piece) -> PointSeq:
        return self.piece_clips[p.clip_id][1].seq.slice(p.start, p.end)

    def _draw_piece(self, rng, word: str) -> Piece:
        ps = self.pieces[word]
        return ps[int(rng.integers(len(ps)))]

    def _finish(self, rng, seq: PointSeq) -> PointSeq:
        """The width / height stretch and the strong whole-example augmentation of real examples."""
        sx, sy = rng.uniform(1.0 - REAL_STRETCH_XY, 1.0 + REAL_STRETCH_XY, size=2)
        seq = PointSeq((seq.xy * np.array([sx, sy], dtype=np.float32)).astype(np.float32), seq.found.copy())
        return augment_example(seq, rng, REAL_AUG)

    def _piece_words_draw(self, rng) -> list[str]:
        for _ in range(self.MAX_TRIES):
            n = int(rng.integers(PIECE_SEQ_LEN[0], PIECE_SEQ_LEN[1] + 1))
            idx = rng.choice(len(self.piece_words), size=min(n, len(self.piece_words)), replace=False)
            words = [self.piece_words[i] for i in idx]
            # also never exactly one of the HFAD real sentences (test 4), which the stage-B ban blocks as whole
            # sequences (review of 3 Dec: `you come` and `i (me) come` could come out otherwise)
            if (self.held_ban.find(words) is None and tuple(words) not in self.train_labels
                    and tuple(words) not in self.ban.exact):
                return words
        raise RuntimeError(f"no piece sentence without a held-out run / training label in {self.MAX_TRIES} draws")

    def _piece_seq_example(self, rng):
        """-> (points before the whole-example augmentation, label tokens)."""
        words = self._piece_words_draw(rng)
        pieces = [self._draw_piece(rng, w) for w in words]
        speeds = rng.uniform(*self.cfg.speed, size=len(pieces))
        parts = [aug_speed(self._piece_seq_of(p), float(f)) for p, f in zip(pieces, speeds)]
        return join_smooth(parts), words

    def _piece_mix_example(self, rng):
        """-> (points before the whole-example augmentation, label tokens)."""
        s = list(self.sentences[int(self.mix_index[int(rng.integers(len(self.mix_index)))])])
        self.ban.check(s)
        n = len(s)
        parts = []
        for j, t in enumerate(s):
            if t in self.pieces and rng.random() < PIECE_IN_MIX:
                parts.append(self._piece_seq_of(self._draw_piece(rng, t)))         # a real piece: used whole
            else:
                c = self.multi[t][int(rng.integers(len(self.multi[t])))]
                parts.append(cut_tight_for_position(c, j, n, self.tight[c.key]))
        speeds = rng.uniform(*self.cfg.speed, size=n)
        parts = [aug_speed(p, float(f)) for p, f in zip(parts, speeds)]
        return join_smooth(parts), s

    def _piece_seq(self, rng):
        seq, toks = self._piece_seq_example(rng)
        return self._finish(rng, seq), toks

    def _piece_mix(self, rng):
        seq, toks = self._piece_mix_example(rng)
        return self._finish(rng, seq), toks

    # ---- the mix
    def choose_kind(self, rng) -> str:
        u = rng.random()
        if u < C_SHARES[0]:
            return "real"
        if u < C_SHARES[0] + C_SHARES[1]:
            return "piece_seq"
        if u < C_SHARES[0] + C_SHARES[1] + C_SHARES[2]:
            return "piece_mix"
        v = rng.random()
        return "written" if v < MIX_B0[0] else ("single" if v < MIX_B0[0] + MIX_B0[1] else "random")

    def example_counted(self, i: int, phase: int = 0):
        """-> features (T, 191), label tokens, kind, number of draws thrown away for being too long."""
        rng =np.random.default_rng([self.seed, phase, int(i)])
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
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), toks, kind, k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")

    def piece_counts(self) -> dict[str, int]:
        return {w: len(self.pieces[w]) for w in self.piece_words}


# ------------------------------------------------------------------ test 6
def build_test6(pieces: Sequence[Piece], clips: dict, ban: BanRuns, n: int = TEST6_N,
                seed: int = TEST6_SEED) -> list[dict]:
    """pieces: ok pieces of the run's TEST-2 clips; clips: clip key -> prepared clip (pack.prepare). Returns
    [{'id', 'ref', 'seq' (PointSeq), 'pieces'}]: n sequences of 2 to 5 different words in random order, a piece
    per word drawn among that word's pieces, no augmentation, no speed change, joined with join_smooth; a draw
    containing a banned run (the 14 labels, with / without `what`, synonyms) is skipped. [] when fewer than 2
    words have pieces."""
    by_word: dict[str, list[Piece]] = {}
    for p in pieces:
        by_word.setdefault(p.lemma, []).append(p)
    words = sorted(by_word)
    if len(words) < 2:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n * 1000):
        if len(out) >= n:
            break
        k = int(rng.integers(TEST6_LEN[0], TEST6_LEN[1] + 1))
        idx = rng.choice(len(words), size=min(k, len(words)), replace=False)
        ws = [words[i] for i in idx]
        if ban.find(ws) is not None:
            continue
        ps = [by_word[w][int(rng.integers(len(by_word[w])))] for w in ws]
        seq = join_smooth([clips[p.clip_id].seq.slice(p.start, p.end) for p in ps])
        out.append({"id": f"test6/{len(out):03d}:" + "+".join(p.pid for p in ps), "ref": ws, "seq": seq,
                    "pieces": [p.pid for p in ps]})
    return out


def run_test2_keys(sets: dict, test2: dict, rset: str | None) -> set[str]:
    """The run's test-2 clips: those of its training sentences (all 14 for set ALL and for arm B0)."""
    held = set(sets["sets"][rset]["held_out"]) if rset else set()
    return {k for no, ids in test2["clips"].items() if int(no) not in held for k in ids}


def piece_summary(counts: dict[str, int]) -> dict:
    v = sorted(counts.values())
    return {"words": len(v), "pieces": int(sum(v)), "min": v[0] if v else 0,
            "median": float(np.median(v)) if v else 0.0, "max": v[-1] if v else 0}
