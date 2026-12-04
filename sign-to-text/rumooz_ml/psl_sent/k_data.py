"""Stage K, the PakSign baseline (PSL_SENTENCE_PLAN.md, Addendum 20.2). Pure numpy / python (no torch).

PakSign (Naz et al., CVIU 260, 2025): 52 signs, 5 signers (P1..P5), 1,279 clips, point files converted on 29 Oct
(data/landmarks/paksign/<sample>.npz: `lm` (T, 543, 3) float16, NaN = missing, `meta` JSON, `t_ms`; manifest.csv in
the same folder). PRIVATE data (academic use, on request from its author): everything stays local / private.

  read_manifest      the clip list (one row per clip) and the 52 output tokens (english_label, in sign order 1..52)
  make_splits        the fixed splits of 20.2, written once to configs/psl_sent/k_splits.json:
                       R  5 random 80:20 splits (seeds 0..4), drawn WITHIN every sign so every sign is in both parts
                       V  seed 0 only: a quarter of R0's training part set aside (validation), drawn within every sign;
                          the pilot runs train on R0 train minus V and are tested on V (choosing the length)
                       S  leave one signer out: 5 folds, test = every clip of one signer, training = the other four
  check_splits       every rule above, as a list of problems ([] = fine)
  one_sign_scores    the CTC log-likelihood of every ONE-sign label [k] for one clip (the answer of 20.2: the sign
                     whose one-sign label scores highest); top_k_signs
  choose_length      the pilot rule of 20.2: best validation accuracy, a tie goes to the shorter length
  KComposer          training examples: the per-clip variation arm D1 gives to the kind `single` (d_compose.DComposer
                     with kind single, W34 not involved), nothing new

Split arithmetic (written down as a choice; the plan says "80 % training and 20 % test, drawn within every sign"):
the number of test clips is ceil(0.2 * N) (as scikit-learn's train_test_split does: 256 of 1,279); every sign first
gets floor(0.2 * n_sign) test clips, the rest go one each to the signs with the largest remainder (ties broken by
the split's random generator); within a sign the test clips are the first ones of a random permutation of its
clips. The validation quarter is drawn the same way from R0's training part (ceil(0.25 * 1,023) = 256). Random
generators: R seed s -> numpy default_rng([SEED_BASE, s]); V -> default_rng([SEED_BASE, 0, 1]).
"""
from __future__ import annotations

import csv
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .b_compose import B_AUG, BComposer
from .b_data import ForbiddenClipError
from .c_compose import CComposer
from .compose import compose
from .d_compose import STRONG_SHARE, DComposer
from .features import to_features

PAKSIGN_DIR = "data/landmarks/paksign"
SPLITS = "configs/psl_sent/k_splits.json"
PACK = "kaggle_upload/psl_sent_k/psl_sent_k_points_v1.npz"
SOURCE = "paksign"
N_CLIPS, N_SIGNS, SIGNERS = 1279, 52, ("P1", "P2", "P3", "P4", "P5")
R_SEEDS = (0, 1, 2, 3, 4)
TEST_FRAC = Fraction(1, 5)
VAL_FRAC = Fraction(1, 4)
SEED_BASE = 20261204
PILOT_STEPS = (1500, 3000, 6000)
PROTOCOLS = ("R", "S", "V")


class SplitError(ValueError):
    pass


# ------------------------------------------------------------------ the clip list
def natural_key(sample: str, signer: str, sign: int, repetition: int) -> tuple:
    return (int(signer.lstrip("P")), int(sign), int(repetition), sample)


def read_manifest(path: str | Path) -> tuple[list[dict], list[str]]:
    """manifest.csv -> (clips sorted by signer, sign, repetition; tokens of signs 1..52).
    A clip: {'id', 'signer', 'sign', 'repetition', 'token', 'n_frames'}. Raises SplitError on an inconsistent file."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    clips, label_of = [], {}
    for r in rows:
        sign = int(r["sign"])
        lab = r["english_label"].strip()
        if label_of.setdefault(sign, lab) != lab:
            raise SplitError(f"sign {sign} has two labels: {label_of[sign]!r} and {lab!r}")
        if int(r["class"]) != sign - 1:
            raise SplitError(f"{r['sample']}: class {r['class']} is not sign - 1 ({sign - 1})")
        clips.append({"id": r["sample"], "signer": r["signer"], "sign": sign, "repetition": int(r["repetition"]),
                      "token": lab, "n_frames": int(r["n_frames"])})
    if sorted(label_of) != list(range(1, len(label_of) + 1)):
        raise SplitError(f"signs are not numbered 1..{len(label_of)}")
    tokens = [label_of[s] for s in sorted(label_of)]
    if len(set(tokens)) != len(tokens):
        raise SplitError("two signs share an english_label")
    if len({c["id"] for c in clips}) != len(clips):
        raise SplitError("a sample id occurs twice")
    clips.sort(key=lambda c: natural_key(c["id"], c["signer"], c["sign"], c["repetition"]))
    return clips, tokens


# ------------------------------------------------------------------ stratified draws
def stratified_draw(ids_by_sign: dict[int, list[str]], frac: Fraction, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """(kept, drawn): `drawn` holds ceil(frac * N) clips, every sign floor(frac * n) plus at most one of the
    remainder (largest remainder first, ties by rng); within a sign a random permutation. Every sign keeps at least
    one clip in both parts (raises otherwise)."""
    signs = sorted(ids_by_sign)
    n_all = sum(len(ids_by_sign[s]) for s in signs)
    n_draw = math.ceil(frac * n_all)
    base = {s: math.floor(frac * len(ids_by_sign[s])) for s in signs}
    rem = {s: frac * len(ids_by_sign[s]) - base[s] for s in signs}
    left = n_draw - sum(base.values())
    tie = rng.permutation(len(signs))
    order = sorted(range(len(signs)), key=lambda i: (-rem[signs[i]], int(tie[i])))
    for i in order[:left]:
        base[signs[i]] += 1
    kept, drawn = [], []
    for s in signs:
        ids = sorted(ids_by_sign[s])
        k = base[s]
        if not 1 <= k <= len(ids) - 1:
            raise SplitError(f"sign {s}: {k} of {len(ids)} clips drawn; both parts need at least one")
        perm = rng.permutation(len(ids))
        drawn += [ids[j] for j in perm[:k]]
        kept += [ids[j] for j in perm[k:]]
    return kept, drawn


def _by_sign(clips: Iterable[dict], only: set | None = None) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for c in clips:
        if only is None or c["id"] in only:
            out.setdefault(c["sign"], []).append(c["id"])
    return out


def make_splits(clips: Sequence[dict], tokens: Sequence[str], source: dict | None = None) -> dict:
    """The splits of 20.2 (see the module text). Lists are in the clip order of `clips`."""
    order = {c["id"]: i for i, c in enumerate(clips)}

    def srt(ids):
        return sorted(ids, key=order.__getitem__)

    out = {"version": 1, "plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 20.2", "made_by": "rumooz_ml/psl_sent/k_data.py",
           "seed_base": SEED_BASE, "test_frac": str(TEST_FRAC), "val_frac": str(VAL_FRAC), "source": source or {},
           "tokens": list(tokens), "n_clips": len(clips),
           "clips": {c["id"]: {"signer": c["signer"], "sign": c["sign"], "repetition": c["repetition"],
                               "token": c["token"]} for c in clips},
           "R": {}, "V": {}, "S": {}}
    for s in R_SEEDS:
        train, test = stratified_draw(_by_sign(clips), TEST_FRAC, np.random.default_rng([SEED_BASE, s]))
        out["R"][str(s)] = {"train": srt(train), "test": srt(test)}
    r0 = set(out["R"]["0"]["train"])
    vtrain, vtest = stratified_draw(_by_sign(clips, r0), VAL_FRAC, np.random.default_rng([SEED_BASE, 0, 1]))
    out["V"] = {"from": "R seed 0 training part", "train": srt(vtrain), "test": srt(vtest)}
    for p in sorted({c["signer"] for c in clips}, key=lambda x: int(x.lstrip("P"))):
        out["S"][p] = {"train": [c["id"] for c in clips if c["signer"] != p],
                       "test": [c["id"] for c in clips if c["signer"] == p]}
    return out


def write_splits(splits: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(splits, indent=1, ensure_ascii=False) + "\n")


def read_splits(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def folds_of(protocol: str) -> tuple[str, ...]:
    return {"R": tuple(str(s) for s in R_SEEDS), "S": SIGNERS, "V": ("0",)}[protocol]


def split_parts(splits: dict, protocol: str, fold: str) -> tuple[list[str], list[str]]:
    """(training ids, test ids) of a run. protocol R: fold = seed '0'..'4'; S: 'P1'..'P5'; V: '0' (the pilot)."""
    if protocol == "V":
        if str(fold) != "0":
            raise SplitError("protocol V exists for seed 0 only")
        part = splits["V"]
    elif protocol in ("R", "S"):
        if str(fold) not in splits[protocol]:
            raise SplitError(f"protocol {protocol} has no fold {fold!r}")
        part = splits[protocol][str(fold)]
    else:
        raise SplitError(f"unknown protocol {protocol!r}")
    return list(part["train"]), list(part["test"])


def check_splits(splits: dict) -> list[str]:
    """Every rule of 20.2 on a splits dict; [] = fine."""
    bad = []
    clips = splits["clips"]
    every = set(clips)
    n_tok = len(splits["tokens"])
    signs_all = {c["sign"] for c in clips.values()}
    if signs_all != set(range(1, n_tok + 1)):
        bad.append("the clips' signs are not 1..len(tokens)")

    def signs(ids):
        return {clips[i]["sign"] for i in ids}

    def check_pair(name, train, test, universe):
        tr, te = set(train), set(test)
        if len(tr) != len(train) or len(te) != len(test):
            bad.append(f"{name}: a clip listed twice")
        if tr & te:
            bad.append(f"{name}: {len(tr & te)} clips in both parts")
        if tr | te != universe:
            bad.append(f"{name}: training + test is not the expected set of clips")
        return tr, te

    for s in R_SEEDS:
        part = splits["R"].get(str(s))
        if part is None:
            bad.append(f"R{s} missing")
            continue
        tr, te = check_pair(f"R{s}", part["train"], part["test"], every)
        if signs(tr) != signs_all or signs(te) != signs_all:
            bad.append(f"R{s}: a sign is missing from one part")
        if len(te) != math.ceil(TEST_FRAC * len(every)):
            bad.append(f"R{s}: {len(te)} test clips, expected {math.ceil(TEST_FRAC * len(every))}")
        for sg in signs_all:
            n = sum(1 for c in clips.values() if c["sign"] == sg)
            k = sum(1 for i in te if clips[i]["sign"] == sg)
            if not math.floor(TEST_FRAC * n) <= k <= math.floor(TEST_FRAC * n) + 1:
                bad.append(f"R{s}: sign {sg} has {k} of {n} clips in the test part (not stratified)")
    if "0" in splits["R"]:
        r0 = set(splits["R"]["0"]["train"])
        v = splits["V"]
        tr, te = check_pair("V", v["train"], v["test"], r0)
        if not (tr | te) <= r0:
            bad.append("V: a clip outside R0's training part")
        if signs(tr) != signs_all or signs(te) != signs_all:
            bad.append("V: a sign is missing from one part")
        if len(te) != math.ceil(VAL_FRAC * len(r0)):
            bad.append(f"V: {len(te)} validation clips, expected {math.ceil(VAL_FRAC * len(r0))}")
    signers = {c["signer"] for c in clips.values()}
    if set(splits["S"]) != signers:
        bad.append("S: the folds are not one per signer")
    for p, part in splits["S"].items():
        tr, te = check_pair(f"S{p}", part["train"], part["test"], every)
        if {clips[i]["signer"] for i in te} != {p} or {i for i in every if clips[i]["signer"] == p} != te:
            bad.append(f"S{p}: the test part is not exactly signer {p}'s clips")
        if p in {clips[i]["signer"] for i in tr}:
            bad.append(f"S{p}: signer {p} in the training part")
    return bad


# ------------------------------------------------------------------ the answer: one-sign CTC scores
def one_sign_scores(logp: np.ndarray, blank: int = 0) -> np.ndarray:
    """logp (T, K + 1): log-probabilities per output step (index `blank` = blank, the others = signs 1..K in order).
    -> (K,) the CTC log-likelihood of the one-sign label [k] for every sign k: the sum over all paths
    blank* k+ blank* (one block of k, any blanks around it), computed by the CTC forward pass with the three states
    (blanks before, k, blanks after) for all signs at once. T = 0 -> all -inf."""
    lp = np.asarray(logp, dtype=np.float64)
    t_len, width = lp.shape
    signs = [j for j in range(width) if j != blank]
    if t_len == 0:
        return np.full(len(signs), -np.inf)
    lb = lp[:, blank]
    lk = lp[:, signs]
    a0 = lb[0]
    a1 = lk[0].copy()
    a2 = np.full(len(signs), -np.inf)
    for t in range(1, t_len):
        a2 = np.logaddexp(a1, a2) + lb[t]
        a1 = np.logaddexp(a0, a1) + lk[t]
        a0 = a0 + lb[t]
    return np.logaddexp(a1, a2)


def top_k_signs(scores: np.ndarray, k: int = 5) -> list[int]:
    """Indices (0-based, into the sign list) of the k best scores, best first; a tie goes to the lower index."""
    s = np.asarray(scores, dtype=np.float64)
    order = sorted(range(len(s)), key=lambda i: (-s[i], i))
    return order[:k]


# ------------------------------------------------------------------ the pilot rule
def choose_length(acc_by_steps: dict[int, float]) -> int:
    """20.2: the length with the best validation accuracy; a tie goes to the shorter."""
    if not acc_by_steps:
        raise ValueError("no pilot result")
    best = max(acc_by_steps.values())
    return min(int(s) for s, v in acc_by_steps.items() if v == best)


# ------------------------------------------------------------------ training examples (arm D1, kind `single`)
class KComposer:
    """One-sign training examples of PakSign clips, varied as d_compose.DComposer (arm D1) varies the kind `single`:
      1. a sign drawn uniformly among the training signs, then one of its training clips uniformly (D1 single);
      2. compose([clip], 'tight_smooth', rng, B_AUG, ...): one clip = the WHOLE clip, speed 0.7..1.4, then
         augment_example with B_AUG (stage A's augmentation, mirror 1 in 4), as every D1 stitched example;
      3. with probability d_compose.STRONG_SHARE (0.5) the strong variation of Addendum 10, the existing functions
         DComposer.strong_variation = CComposer._finish(BComposer._warp(...)) (time warp 1..4 stretches at 0.7..1.45,
         width / height stretch up to 12 %, augment_example(REAL_AUG)); kind 'single+strong';
      4. an example outside 2..max_len frames is drawn again (MAX_TRIES).
    Every random number comes from default_rng([seed, phase, example number]) (as every stage).
    clips_by_token: token -> prepared clips (pack.prepare) of the TRAINING part only. Raises ForbiddenClipError
    (b_data) for a clip whose key is in `forbidden_keys` (the run's test clips)."""

    MAX_TRIES = 200

    def __init__(self, clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                 forbidden_keys: Iterable[str] = ()):
        self.cfg, self.strong_share = B_AUG, STRONG_SHARE
        bad = set(forbidden_keys)
        self.tidx = {t: i + 1 for i, t in enumerate(tokens)}
        self.clips = {}
        for t, cl in clips_by_token.items():
            if t not in self.tidx:
                raise ValueError(f"token {t!r} is not an output token")
            for c in cl:
                if c.key in bad:
                    raise ForbiddenClipError(f"training refuses test clip {c.key}")
            if cl:
                self.clips[t] = list(cl)
        if not self.clips:
            raise ValueError("no training clip")
        self.single_tokens = sorted(self.clips)
        self.max_len, self.seed = int(max_len), int(seed)

    # the existing functions, called on this object (DComposer.strong_variation calls self._finish and self._warp)
    @staticmethod
    def _warp(rng, seq):
        return BComposer._warp(rng, seq)

    def _finish(self, rng, seq):
        return CComposer._finish(self, rng, seq)

    def strong_variation(self, rng, seq):
        return DComposer.strong_variation(self, rng, seq)

    def example_counted(self, i: int, phase: int = 0):
        """-> features (T, 191), [token], kind ('single' or 'single+strong'), draws thrown away (too long)."""
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            t = self.single_tokens[int(rng.integers(len(self.single_tokens)))]
            cl = self.clips[t]
            c = cl[int(rng.integers(len(cl)))]
            seq = compose([c], "tight_smooth", rng, self.cfg, {c.key: None})
            kind = "single"
            if rng.random() < self.strong_share:
                seq = self.strong_variation(rng, seq)
                kind = "single+strong"
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), [t], kind, k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")

    def labels(self, toks: Sequence[str]) -> list[int]:
        return [self.tidx[t] for t in toks]
