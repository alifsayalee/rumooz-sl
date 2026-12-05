"""Stage Y (PSL_SENTENCE_PLAN.md, Addendum 39 Y.1 / Y.4 / Y.5 and Addendum 41): can made-up signers stand in for real
ones? Pure numpy / python (no torch). Stages B, D, K and W are the frozen base (k_data.KComposer, the W34 rows of the
extra pack via w_data, the C1_ALL_seed0 start model of stage W arm c1); this file only says which runs exist, which clips
a run may read, how the signer statistics are measured and how a made-up clip is made.

The set-up (W34 only: the 26 training signers and 8 test signers of d_signers.json)
  words     the 81 W34 words (sorted) = the 81 outputs (+ blank). The ELIGIBLE words are those with 8 to 12 training
            signers (79); the others ("j" and "z", one training signer each) keep all their clips in every arm and
            are in neither half.
  halves    the 79 eligible words, sorted, permuted once with numpy default_rng(20261207); the first 40 = half A, the
            other 39 = half B. Cut A: half A is poor, half B rich; cut B the other way round.
  signers   cut c, seed s: rng = default_rng([20261207, CUT_INDEX[c], s]) with CUT_INDEX A -> 0, B -> 1 (the addendum
            writes "cut"; a generator seed needs a number). For every poor word in SORTED order: the one signer is
            drawn evenly among the word's training signers (sorted by name), then, from the same generator and BEFORE
            the next word, the second signer (arm real2) evenly among the others (sorted). The document
            configs/psl_sent/y_cut.json (cut_doc) holds, per (cut, seed), the poor words, the rich words, the one signer
            and the second signer of every poor word; every run rebuilds it from its inputs and refuses when it differs.
  training  rich words: every training-signer clip; poor words: the clips of the one signer (arm real2: also the
            second signer's); j and z: every training-signer clip. Every other key of the extra pack (the 8 test
            signers, WLPSL, the other training signers' poor-word clips) is on the guard's forbidden list.
  test      every W34 clip of the 8 test signers, each marked poor / rich / other for that run (test signers have no
            j / z clip, so "other" is empty in practice).
  runs      8 arms x 2 cuts x 3 seeds = 48 runs of 3,000 steps; training seed = s; start C1_ALL_seed0 (a new output layer
            of 81 + blank, as stage W arm c1); examples = YComposer (= KComposer, with stage K's variation always).

The signer statistics (ONLY from the run's RICH-word training clips; the 8 test signers are never read for them)
  A clip is prepared as for the model; its sign part = [cut_start, cut_end] when the cut rule decided it AND it has at
  least MIN_T (8) frames, else the whole clip (as scripts/analysis/psl_signer_drift.py; see sign_range). The sign part
  is resampled to L = 32 time steps with features.resample (straight-line between the two neighbouring frames when the
  point is found in both, else the nearer frame; the found flag is the nearer frame's). A time step is described by 51
  channels of (x, y), NaN where the point is missing (part_path):
    0..6   the 7 body points (unit shoulder width)
    7, 8   where the left / right hand is: its wrist point (hand point 0)
    9..29  left hand shape  = (hand minus wrist) / hand size (features.hand_relative; unit hand size)
    30..50 right hand shape
  Per (rich word, signer): the mean path over the signer's clips (nanmean). A signer with fewer than MIN_RICH_WORDS (3)
  rich words in the run is left out of the statistics completely (his clips enter no word mean, he is no donor and has
  no offset). Reason (a choice the addendum leaves open, made on the TRAINING signers only): with one or two words a
  constant offset cannot be told apart from that word's shift; and Person_014 (10 clips of 3 words, portrait 720 x 1280
  video with a constant raw shoulder width of 0.25) has 2 rich words in cut A and 1 in cut B and offsets of about 190 %
  of shoulder width at the arms and hands, which would move the word means of his words by about 20 % and the noise
  sizes about fivefold. His clips stay training clips as in every arm.
  Per rich word: the mean of its signers' paths, only where at least MIN_WORD_SIGNERS (3) signers have a value (else
  NaN). difference = path minus word mean.
    offset[p]      the mean of p's differences over all his rich words and time steps (needs >= MIN_T values, else NaN)
    shift[w, p]    the time-mean of p's difference in w (needs >= MIN_T time steps), minus offset[p]
    shape[w, p]    difference minus its time-mean (changes over time, mean zero over the valid steps)
  Signers WITH statistics = the training signers with rich-word clips of at least 3 rich words in the run
  (YStats.persons); their rich words with a path = YStats.donor_words. Sizes for the control arm `noise` (per channel and coordinate, RMS):
    swap   of offset[q] - offset[p] over all ordered pairs p != q with both known (what `offset` adds)
    shift  of shift[w, p] over all (w, p);   shape  of shape[w, p, t] over all (w, p, t)

How a made-up clip is made (a poor-word clip of real signer s0; donor d drawn evenly among the OTHER signers with
statistics; d's rich word w drawn evenly among d's donor_words; a drawn evenly in -0.6 .. 0.6). The draws are made in
this order for EVERY made-up arm (donor, word, a, then noise numbers for `noise` only), so that arms of the same run
seed use the same donors for the same example number.
  constant (all frames of the clip, inside and outside the sign part):
    offset arm: offset[d] - offset[s0] per channel; a channel where either is unknown gets no change (also when s0 has
                no rich-word clip at all: then this term is zero for every channel)
    shift arm:  + shift[w, d] (unknown -> no change)
  shape (path, all): shape[w, d] (32 steps) stretched linearly over the clip's sign part and multiplied by a fade
    envelope min(1, u / 0.15, (1 - u) / 0.15), u = 0..1 over the sign part (the first and last sign frame get none);
    nothing outside the sign part; unknown steps -> no change.
  noise:  constant = normal numbers per channel and coordinate with sd sqrt(swap^2 + shift^2); shape = sum over k = 1, 2,
    3 of c_k cos(pi k (t + 0.5) / 32) (the three slowest cosine waves of 32 steps, each of mean zero) with c_k normal of
    sd size_shape * sqrt(2 / 3), so the expected mean square over time is size_shape^2; then stretched and faded as the
    shape of `path`. Not taken from a person.
  applied (apply_delta): body point = + its channel; a hand = hand + shape change * hand size (the hand minus its wrist
    is changed in hand-size units: the hand is built again around its wrist; the shape change of the wrist itself is
    0) + its wrist channel (the whole hand moves rigidly). Points the tracker did not give stay missing (and 0).
  warp (warp, all): the sign part is replayed along u + (a / 2 pi) sin(2 pi u) (features.resample at the bent times;
    same number of frames, the first and last frame kept, monotone because |a| < 1); frames outside unchanged.
  all = path, then warp (the shape is laid on the clip's own timing, then the timing is bent).
In the six made-up arms ONE coin per example of a POOR word: probability 0.5 the real clip as it is, else a made-up
version; rich words (and j, z) are never changed; arms base and real2 draw exactly as KComposer.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .b_data import ForbiddenClipError
from .compose import compose
from .d_compose import person_of_key
from .d_data import SRC_W34
from .features import LHAND, RHAND, PointSeq, Prepared, hand_relative, resample, to_features
from .k_data import KComposer
from .pack import Clip
from .w_data import C1_MODEL, C1_MODEL_SHA256, check_w34_inputs, read_json, same_doc, sha256_file  # noqa: F401

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 41"
Y_CUT = "configs/psl_sent/y_cut.json"
STEPS = 3000
ARMS = ("base", "offset", "shift", "path", "warp", "all", "noise", "real2")
MADE_ARMS = ("offset", "shift", "path", "warp", "all", "noise")
CUTS = ("A", "B")
CUT_INDEX = {"A": 0, "B": 1}
SEEDS = (0, 1, 2)
CUT_SEED = 20261207
ELIGIBLE = (8, 12)                    # training signers of a word for it to be in the halves
N_ELIGIBLE, N_HALF_A, N_HALF_B, N_WORDS = 79, 40, 39, 81
KEPT_WORDS = ("j", "z")
N_RUNS = 48
MADE_SHARE = 0.5
FADE = 0.15
WARP_MAX = 0.6
L = 32
MIN_T = 8
MIN_WORD_SIGNERS = 3
MIN_RICH_WORDS = 3                    # a signer enters the statistics only with at least 3 rich words (see the text)
TOP_K = 10
HELP_POINTS = 3.0
KINDS = ("poor", "rich", "other")

# the 51 channels of a described time step
N_CH = 51
CH_BODY = slice(0, 7)
CH_LWRIST, CH_RWRIST = 7, 8
CH_LSHAPE = slice(9, 30)
CH_RSHAPE = slice(30, 51)
HAND_CH = ((LHAND, CH_LWRIST, CH_LSHAPE), (RHAND, CH_RWRIST, CH_RSHAPE))
PART_CH = {"body": list(range(0, 7)), "hand place": [CH_LWRIST, CH_RWRIST], "hand shape": list(range(9, 51))}


# ------------------------------------------------------------------ the runs
def check_spec(arm, cut, seed) -> None:
    """Raises ValueError for a combination that is not a stage-Y run."""
    if str(arm) not in ARMS:
        raise ValueError(f"arm {arm!r} not in {ARMS}")
    if str(cut) not in CUTS:
        raise ValueError(f"cut {cut!r} not in {CUTS}")
    try:
        s = int(seed)
    except (TypeError, ValueError) as e:
        raise ValueError(f"seed {seed!r} is not a number") from e
    if s not in SEEDS or str(seed).strip() != str(s):
        raise ValueError(f"seed {seed!r} not in {SEEDS}")


def run_name(arm, cut, seed, steps) -> str:
    return f"Y1_{arm}_c{cut}_s{int(seed)}_{int(steps)}"


def all_runs(steps: int = STEPS) -> list[tuple]:
    """The 48 runs in grid order: seed by seed, cut A then B, the 8 arms side by side (so a cut-off session leaves whole
    (cut, seed) groups). (arm, cut, seed, steps)."""
    return [(arm, cut, s, int(steps)) for s in SEEDS for cut in CUTS for arm in ARMS]


def run_seed(arm, cut, seed) -> int:
    """The training seed of a run: s (the same for every arm of a (cut, s) pair)."""
    return int(seed)


def cut_key(cut, seed) -> str:
    return f"{cut}_s{int(seed)}"


# ------------------------------------------------------------------ the cut and the signers (no points read)
def training_signers_per_word(rows: Iterable[dict], training: Iterable[str], words: Sequence[str]) -> dict[str, list]:
    """word -> the training signers (sorted) with at least one W34 clip of it (every word of `words`)."""
    tr = set(training)
    have: dict[str, set] = {w: set() for w in words}
    for r in rows:
        if r["source"] == SRC_W34 and r["person"] in tr:
            have.setdefault(r["word"], set()).add(r["person"])
    return {w: sorted(have.get(w, ())) for w in words}


def eligible_words(per_word: dict[str, list]) -> tuple[list[str], list[str]]:
    """(words with 8 to 12 training signers, the other words), both sorted."""
    lo, hi = ELIGIBLE
    el = sorted(w for w, ps in per_word.items() if lo <= len(ps) <= hi)
    return el, sorted(w for w in per_word if w not in set(el))


def draw_halves(words: Sequence[str], seed: int = CUT_SEED, n_a: int = N_HALF_A) -> tuple[list[str], list[str]]:
    """The sorted words permuted with default_rng(seed); the first n_a = half A, the rest = half B (in the order drawn)."""
    ws = sorted(words)
    perm = np.random.default_rng(seed).permutation(len(ws))
    drawn = [ws[int(i)] for i in perm]
    return drawn[:n_a], drawn[n_a:]


def poor_rich(half_a: Sequence[str], half_b: Sequence[str], cut: str) -> tuple[list[str], list[str]]:
    """(poor words, rich words), both sorted: cut A -> half A poor; cut B -> half B poor."""
    if cut not in CUTS:
        raise ValueError(f"cut {cut!r} not in {CUTS}")
    a, b = sorted(half_a), sorted(half_b)
    return (a, b) if cut == "A" else (b, a)


def draw_signers(poor: Sequence[str], per_word: dict[str, list], cut: str, seed: int) -> tuple[dict, dict]:
    """(one signer, second signer) per poor word: default_rng([20261207, CUT_INDEX[cut], seed]); for every poor word in
    sorted order the one signer evenly among its training signers (sorted), then the second evenly among the others."""
    rng = np.random.default_rng([CUT_SEED, CUT_INDEX[cut], int(seed)])
    one, second = {}, {}
    for w in sorted(poor):
        cand = sorted(per_word[w])
        if len(cand) < 2:
            raise ValueError(f"poor word {w!r} has {len(cand)} training signers; two are needed")
        i = int(rng.integers(len(cand)))
        one[w] = cand[i]
        rest = cand[:i] + cand[i + 1:]
        second[w] = rest[int(rng.integers(len(rest)))]
    return one, second


def cut_doc(signers: dict, rows: list[dict], sources: dict | None = None) -> dict:
    """The stage-Y document (configs/psl_sent/y_cut.json). signers = d_signers.json; rows = w_data.w34_rows."""
    training, test = list(signers["training"]), list(signers["test"])
    if set(training) & set(test):
        raise ValueError("a signer is both a training and a test signer in d_signers.json")
    w34 = [r for r in rows if r["source"] == SRC_W34]
    words = sorted({r["word"] for r in w34})
    per_word = training_signers_per_word(w34, training, words)
    el, kept = eligible_words(per_word)
    half_a, half_b = draw_halves(el)
    runs = {}
    for cut in CUTS:
        poor, rich = poor_rich(half_a, half_b, cut)
        for s in SEEDS:
            one, second = draw_signers(poor, per_word, cut, s)
            runs[cut_key(cut, s)] = {"cut": cut, "seed": s, "poor_words": poor, "rich_words": rich,
                                     "one_signer": one, "second_signer": second}
    tested: dict[str, int] = {}
    for r in w34:
        if r["person"] in set(test):
            tested[r["word"]] = tested.get(r["word"], 0) + 1
    return {"version": 1, "plan": PLAN, "made_by": "rumooz_ml/psl_sent/y_data.py cut_doc",
            "rule": ("the W34 words with 8 to 12 training signers (d_signers.json), sorted, permuted with "
                     "numpy.random.default_rng(20261207): the first 40 = half A, the other 39 = half B; cut A: half A "
                     "poor, half B rich; cut B the other way round. Words outside 8..12 (j, z) keep all their clips. "
                     "Cut c, seed s: default_rng([20261207, 0 for A / 1 for B, s]); for every poor word in sorted order "
                     "the one signer evenly among its training signers (sorted), then the second signer (arm real2) "
                     "evenly among the others."),
            "cut_seed": CUT_SEED, "cut_index": dict(CUT_INDEX), "seeds": list(SEEDS), "sources": dict(sources or {}),
            "training_signers": sorted(training), "test_signers": test, "words": words,
            "training_signers_per_word": per_word, "eligible_words": el, "kept_words": kept,
            "half_A": half_a, "half_B": half_b, "test_clips_per_word": dict(sorted(tested.items())),
            "runs": runs}


def check_cut(doc: dict) -> list[str]:
    """Problems ([] = fine): 81 words, 79 eligible (8 to 12 training signers), kept = j and z, halves of 40 and 39 that
    are apart and together the 79, every (cut, seed): poor = its half, rich = the other, a one and a second signer per
    poor word who are different training signers with a clip of it, no test signer anywhere."""
    bad = []
    pw = doc.get("training_signers_per_word", {})
    el, kept = list(doc.get("eligible_words", [])), list(doc.get("kept_words", []))
    a, b = list(doc.get("half_A", [])), list(doc.get("half_B", []))
    test = set(doc.get("test_signers", []))
    if len(doc.get("words", [])) != N_WORDS:
        bad.append(f"{len(doc.get('words', []))} words, expected {N_WORDS}")
    if len(el) != N_ELIGIBLE:
        bad.append(f"{len(el)} eligible words, expected {N_ELIGIBLE}")
    if tuple(kept) != KEPT_WORDS:
        bad.append(f"kept words {kept}, expected {list(KEPT_WORDS)}")
    if any(not ELIGIBLE[0] <= len(pw.get(w, [])) <= ELIGIBLE[1] for w in el):
        bad.append("an eligible word has fewer than 8 or more than 12 training signers")
    if len(a) != N_HALF_A or len(b) != N_HALF_B:
        bad.append(f"halves of {len(a)} and {len(b)} words, expected {N_HALF_A} + {N_HALF_B}")
    if set(a) & set(b) or set(a) | set(b) != set(el) or len(set(a)) != len(a) or len(set(b)) != len(b):
        bad.append("the halves are not the eligible words cut in two")
    if any(set(ps) & test for ps in pw.values()):
        bad.append("a test signer among the training signers of a word")
    for cut in CUTS:
        for s in SEEDS:
            r = doc.get("runs", {}).get(cut_key(cut, s))
            if r is None:
                bad.append(f"run {cut_key(cut, s)} missing")
                continue
            poor, rich = poor_rich(a, b, cut)
            if r["poor_words"] != poor or r["rich_words"] != rich:
                bad.append(f"{cut_key(cut, s)}: poor / rich words are not the halves")
            if set(r["one_signer"]) != set(poor) or set(r["second_signer"]) != set(poor):
                bad.append(f"{cut_key(cut, s)}: not one and one second signer per poor word")
                continue
            for w in poor:
                o, t = r["one_signer"][w], r["second_signer"][w]
                if o == t or o not in pw.get(w, []) or t not in pw.get(w, []) or {o, t} & test:
                    bad.append(f"{cut_key(cut, s)} {w}: signers {o}, {t} are not two different training signers of it")
    return bad


def cut_doc_from(extra: str | Path, signers_path: str | Path, signers: dict, rows: list[dict]) -> dict:
    return cut_doc(signers, rows, {"extra_pack_sha256": sha256_file(extra),
                                   "d_signers_sha256": sha256_file(signers_path)})


# ------------------------------------------------------------------ what one run may read (no points read)
def y_plan(doc: dict, rows: list[dict], arm: str, cut: str, seed) -> dict:
    """What one stage-Y run may train on:
      train_ids   rich words + j / z: every training-signer clip; poor words: the one signer's clips (real2: and the
                  second signer's)
      test_ids    every W34 clip of the 8 test signers; test_kind clip -> poor / rich / other
      out_tokens  the 81 words;  target / test_target clip -> word
      forbidden   every other key of the extra pack (test signers, WLPSL, the other signers' poor-word clips)
      allowed     word -> the training signers whose clips of it may be read;  n_train_signers word -> how many
    Raises ForbiddenClipError when a training clip is a test signer's or a test clip (a broken document)."""
    check_spec(arm, cut, seed)
    run = doc["runs"][cut_key(cut, seed)]
    poor, rich, kept = list(run["poor_words"]), list(run["rich_words"]), list(doc["kept_words"])
    training, test = set(doc["training_signers"]), set(doc["test_signers"])
    pw = doc["training_signers_per_word"]
    allowed: dict[str, set] = {w: set(pw[w]) for w in rich + kept}
    for w in poor:
        allowed[w] = {run["one_signer"][w]} | ({run["second_signer"][w]} if arm == "real2" else set())
    if any(ps & test for ps in allowed.values()):
        raise ForbiddenClipError("a test signer is allowed in training")
    w34 = [r for r in rows if r["source"] == SRC_W34]
    train = [r["key"] for r in w34 if r["person"] in training and r["person"] in allowed.get(r["word"], ())]
    test_ids = [r["key"] for r in w34 if r["person"] in test]
    target = {r["key"]: r["word"] for r in w34}
    person = {r["key"]: r["person"] for r in w34}
    tset = set(test_ids)
    bad = [k for k in train if person_of_key(k) in test or k in tset]
    if bad:
        raise ForbiddenClipError(f"training refuses {len(bad)} test-signer clips, e.g. {bad[0]}")
    forbidden = {r["key"] for r in rows} - set(train)
    got: dict[str, set] = {}
    for k in train:
        got.setdefault(target[k], set()).add(person[k])
    for w in poor:
        if got.get(w, set()) != allowed[w]:
            raise ForbiddenClipError(f"poor word {w}: training signers {sorted(got.get(w, set()))}, "
                                     f"expected {sorted(allowed[w])}")
    pset, rset = set(poor), set(rich)
    kind = {k: ("poor" if target[k] in pset else "rich" if target[k] in rset else "other") for k in test_ids}
    return {"arm": arm, "cut": cut, "seed": int(seed), "train_ids": train, "test_ids": test_ids,
            "out_tokens": list(doc["words"]), "target": {k: target[k] for k in train},
            "test_target": {k: target[k] for k in test_ids}, "test_person": {k: person[k] for k in test_ids},
            "test_kind": kind, "forbidden": forbidden, "poor_words": poor, "rich_words": rich, "kept_words": kept,
            "one_signer": dict(run["one_signer"]), "second_signer": dict(run["second_signer"]),
            "allowed": {w: sorted(v) for w, v in allowed.items()},
            "n_train_signers": {w: len(got.get(w, ())) for w in doc["words"]}}


def check_tests_apart(train_ids: Iterable[str], test_ids: Iterable[str]) -> None:
    """Raises ForbiddenClipError when a test clip is also a training clip."""
    both = sorted(set(train_ids) & set(test_ids))
    if both:
        raise ForbiddenClipError(f"{len(both)} test clips are training clips, e.g. {both[0]}")


def plan_counts(plan: dict, rows: list[dict] | None = None) -> dict:
    """Counts of a plan (no points): training clips per kind of word, test clips per kind, signers with a rich-word
    clip, signers with statistics (rich-word clips of >= MIN_RICH_WORDS words: the donors), the one signers (of the
    poor words) without statistics (their offset term is zero)."""
    tk = plan["test_kind"]
    pset, rset = set(plan["poor_words"]), set(plan["rich_words"])
    tr = plan["train_ids"]
    rich_words_of: dict[str, set] = {}
    for k in tr:
        if plan["target"][k] in rset:
            rich_words_of.setdefault(person_of_key(k), set()).add(plan["target"][k])
    rich_persons = sorted(rich_words_of)
    with_stats = sorted(p for p, ws in rich_words_of.items() if len(ws) >= MIN_RICH_WORDS)
    return {"training_clips": len(tr),
            "training_clips_poor": sum(1 for k in tr if plan["target"][k] in pset),
            "training_clips_rich": sum(1 for k in tr if plan["target"][k] in rset),
            "training_clips_other": sum(1 for k in tr if plan["target"][k] not in pset | rset),
            "poor_words": len(pset), "rich_words": len(rset), "kept_words": list(plan["kept_words"]),
            "test_clips": {k: sum(1 for v in tk.values() if v == k) for k in KINDS},
            "test_words": {k: len({plan["test_target"][c] for c, v in tk.items() if v == k}) for k in KINDS},
            "signers_with_rich_clips": len(rich_persons),
            "signers_with_statistics": len(with_stats),
            "left_out_of_statistics": {p: len(ws) for p, ws in sorted(rich_words_of.items()) if p not in with_stats},
            "one_signers_without_statistics": sorted({p for p in plan["one_signer"].values() if p not in with_stats}),
            "forbidden_clips": len(plan["forbidden"])}


# ------------------------------------------------------------------ the signer statistics (pure)
def sign_range(clip) -> tuple[int, int]:
    """The sign part of a prepared clip (25 fps frames, both included): the cut when the cut rule decided it and it has
    at least MIN_T frames, else the whole clip (as psl_signer_drift.py)."""
    n = len(clip.seq)
    if clip.cut_ok and 0 <= clip.cut_start <= clip.cut_end <= n - 1 and clip.cut_end - clip.cut_start + 1 >= MIN_T:
        return int(clip.cut_start), int(clip.cut_end)
    return 0, max(0, n - 1)


def part_path(seq: PointSeq, a: int, b: int, n: int = L) -> np.ndarray:
    """(n, 51, 2) float64: frames a..b resampled to n steps (features.resample: straight line where found at both
    neighbours); channels body 7 | left wrist | right wrist | left shape 21 | right shape 21; NaN where missing."""
    part = seq.slice(a, b)
    m = len(part)
    out = np.full((n, N_CH, 2), np.nan)
    if m == 0:
        return out
    xy, f = resample(part.xy, part.found, np.arange(m, dtype=np.float64), np.linspace(0.0, m - 1, n))
    xy = xy.astype(np.float64)
    body = xy[:, 0:7]
    out[:, CH_BODY] = np.where(f[:, 0:7, None], body, np.nan)
    for hs, wch, sch in HAND_CH:
        hf = f[:, hs].all(axis=1)
        h = xy[:, hs]
        out[hf, wch] = h[hf, 0]
        rel = hand_relative(h, hf).astype(np.float64)
        size = np.linalg.norm(h - h[:, 0:1], axis=-1).max(axis=-1)
        ok = hf & (size > 1e-4)
        out[ok, sch] = rel[ok]
    return out


@dataclass
class YStats:
    """Signer statistics of one run (rich words only). Arrays per channel (51, 2); shape (L, 51, 2); NaN = unknown."""
    words: list
    persons: list                                   # signers with statistics (>= 1 rich word with a path)
    donor_words: dict                               # person -> sorted rich words with a path
    offset: dict                                    # person -> (51, 2)
    shift: dict                                     # (word, person) -> (51, 2)
    shape: dict                                     # (word, person) -> (L, 51, 2)
    sizes: dict = field(default_factory=dict)       # 'swap' / 'shift' / 'shape' -> (51, 2), 0 where unknown
    left_out: dict = field(default_factory=dict)    # person -> his number of rich words (< MIN_RICH_WORDS)

    def summary(self) -> dict:
        def part_mean(arr):
            return {p: float(np.mean(arr[ch])) for p, ch in PART_CH.items()}
        return {"rich_words": len(self.words), "signers_with_statistics": len(self.persons),
                "signers": list(self.persons), "left_out_fewer_than_min_rich_words": dict(self.left_out),
                "min_rich_words": MIN_RICH_WORDS, "word_signer_pairs": len(self.shape),
                "rms_sizes_by_part": {k: part_mean(v) for k, v in self.sizes.items()}}


def _nanmean_n(x: np.ndarray, axis, min_n: int) -> np.ndarray:
    """nanmean over `axis` (x of (..., 2), validity from the x coordinate), NaN where fewer than min_n values."""
    valid = ~np.isnan(x[..., 0])
    cnt = valid.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nansum(x, axis=axis) / np.maximum(cnt, 1)[..., None]
    m[cnt < min_n] = np.nan
    return m


def signer_stats(paths: dict, min_words: int = MIN_RICH_WORDS) -> YStats:
    """paths: (rich word, person) -> list of (L, 51, 2) clip paths (part_path). -> YStats (see the module text).
    A signer with fewer than `min_words` rich words is left out completely (his clips enter no word mean)."""
    n_words: dict[str, int] = {}
    for (w, p), lst in paths.items():
        if lst:
            n_words[p] = n_words.get(p, 0) + 1
    left_out = sorted(p for p, n in n_words.items() if n < min_words)
    pair = {}
    for (w, p), lst in paths.items():
        if lst and p not in left_out:
            pair[(w, p)] = _nanmean_n(np.stack(lst), 0, 1)
    words = sorted({w for w, _ in pair})
    persons = sorted({p for _, p in pair})
    mean = {}
    for w in words:
        st = np.stack([v for (ww, _), v in pair.items() if ww == w])
        mean[w] = _nanmean_n(st, 0, MIN_WORD_SIGNERS)
    diff = {(w, p): v - mean[w] for (w, p), v in pair.items()}
    offset = {}
    for p in persons:
        st = np.stack([d for (w, pp), d in diff.items() if pp == p])           # (nw, L, 51, 2)
        offset[p] = _nanmean_n(st.reshape(-1, N_CH, 2), 0, MIN_T)
    shift, shape = {}, {}
    for (w, p), d in diff.items():
        tm = _nanmean_n(d, 0, MIN_T)                                           # (51, 2)
        shift[(w, p)] = tm - offset[p]
        shape[(w, p)] = d - tm[None]
    donor_words = {p: sorted(w for (w, pp) in pair if pp == p) for p in persons}
    sizes = {}
    offs = np.stack([offset[p] for p in persons]) if persons else np.full((0, N_CH, 2), np.nan)
    dd = offs[:, None] - offs[None, :]                                          # (P, P, 51, 2)
    eye = np.eye(len(persons), dtype=bool)
    dd[eye] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # an all-NaN channel (a hand never seen) -> size 0
        sizes["swap"] = np.sqrt(np.nan_to_num(np.nanmean((dd ** 2).reshape(-1, N_CH, 2), axis=0)))
        sh = np.stack(list(shift.values())) if shift else np.full((0, N_CH, 2), np.nan)
        sizes["shift"] = np.sqrt(np.nan_to_num(np.nanmean(sh ** 2, axis=0)))
        sp = np.stack(list(shape.values())).reshape(-1, N_CH, 2) if shape else np.full((0, N_CH, 2), np.nan)
        sizes["shape"] = np.sqrt(np.nan_to_num(np.nanmean(sp ** 2, axis=0)))
    return YStats(words, persons, donor_words, offset, shift, shape, sizes,
                  {p: n_words[p] for p in left_out})


def stats_from_clips(clips_by_word: dict, rich_words: Iterable[str], person_of=person_of_key) -> YStats:
    """The run's statistics from its prepared training clips: ONLY the clips of `rich_words` are looked at (the clips of
    every other word, poor words included, are skipped before anything is read from them)."""
    rset = set(rich_words)
    paths: dict = {}
    for w in sorted(clips_by_word):
        if w not in rset:
            continue
        for c in clips_by_word[w]:
            a, b = sign_range(c)
            paths.setdefault((w, person_of(c.key)), []).append(part_path(c.seq, a, b))
    return signer_stats(paths)


# ------------------------------------------------------------------ the transforms (pure)
def stretch(arr: np.ndarray, m: int) -> np.ndarray:
    """(L, ...) -> (m, ...) by straight lines over u = 0..1; NaN -> 0 first (unknown = no change)."""
    a = np.nan_to_num(np.asarray(arr, dtype=np.float64))
    n = a.shape[0]
    if m <= 0:
        return np.zeros((0,) + a.shape[1:])
    if m == 1 or n == 1:
        return np.repeat(a[:1], m, axis=0)
    pos = np.linspace(0.0, n - 1, m)
    i0 = np.clip(np.floor(pos).astype(int), 0, n - 2)
    w = (pos - i0)[(...,) + (None,) * (a.ndim - 1)]
    return (1.0 - w) * a[i0] + w * a[i0 + 1]


def fade_envelope(m: int, fade: float = FADE) -> np.ndarray:
    """min(1, u / fade, (1 - u) / fade) for u = 0..1 over m frames (0 at both ends)."""
    if m <= 1:
        return np.zeros(m)
    u = np.linspace(0.0, 1.0, m)
    return np.clip(np.minimum(u / fade, (1.0 - u) / fade), 0.0, 1.0)


def frame_delta(n_frames: int, a: int, b: int, const: np.ndarray | None = None,
                shape: np.ndarray | None = None, fade: float = FADE) -> np.ndarray:
    """(n_frames, 51, 2): `const` on every frame of the clip; `shape` (L, 51, 2) stretched over frames a..b with the
    fade envelope; nothing of the shape outside a..b. NaN in either = no change."""
    d = np.zeros((n_frames, N_CH, 2))
    if const is not None:
        d += np.nan_to_num(np.asarray(const, dtype=np.float64))[None]
    if shape is not None and b >= a and n_frames:
        m = b - a + 1
        d[a:b + 1] += fade_envelope(m, fade)[:, None, None] * stretch(shape, m)
    return d


def apply_delta(seq: PointSeq, d: np.ndarray) -> PointSeq:
    """Apply per-frame channel changes (n, 51, 2): body points one by one; a hand: its shape change (hand-size units,
    the wrist's own shape change forced to 0) rebuilt around its wrist (+ change * hand size), then moved as a whole by
    its wrist channel. Missing points stay missing (and 0); a hand with size ~0 only moves."""
    f = seq.found
    xy = seq.xy.astype(np.float64).copy()
    xy[:, 0:7] += np.where(f[:, 0:7, None], d[:, CH_BODY], 0.0)
    for hs, wch, sch in HAND_CH:
        hf = f[:, hs].all(axis=1)
        h = xy[:, hs]
        size = np.linalg.norm(h - h[:, 0:1], axis=-1).max(axis=-1)
        ok = hf & (size > 1e-4)
        ds = d[:, sch].copy()
        ds[:, 0] = 0.0
        h = h + np.where(ok[:, None, None], ds * size[:, None, None], 0.0)
        h = h + np.where(hf[:, None, None], d[:, wch][:, None, :], 0.0)
        xy[:, hs] = h
    xy[~f] = 0.0
    return PointSeq(xy.astype(np.float32), f.copy())


def warp_positions(m: int, amp: float) -> np.ndarray:
    """Source positions (0..m-1) of the m frames of a sign part replayed along u + (amp / 2 pi) sin(2 pi u)."""
    if m <= 1:
        return np.zeros(m)
    u = np.linspace(0.0, 1.0, m)
    g = u + (amp / (2.0 * np.pi)) * np.sin(2.0 * np.pi * u)
    pos = g * (m - 1)
    pos[0], pos[-1] = 0.0, float(m - 1)
    return pos


def warp_seq(seq: PointSeq, a: int, b: int, amp: float) -> PointSeq:
    """The sign part a..b replayed along the bent time line (features.resample); same length; outside unchanged."""
    m = b - a + 1
    out = seq.copy()
    if m < 3 or amp == 0.0:
        return out
    part = seq.slice(a, b)
    xy, f = resample(part.xy, part.found, np.arange(m, dtype=np.float64), warp_positions(m, amp))
    out.xy[a:b + 1] = xy
    out.found[a:b + 1] = f
    out.xy[~out.found] = 0.0
    return out


def swap_offset(stats: YStats, s0: str, d: str) -> np.ndarray:
    """offset[d] - offset[s0] (51, 2); NaN (= no change) where either is unknown, everywhere when s0 has none."""
    od = stats.offset.get(d)
    o0 = stats.offset.get(s0)
    if od is None or o0 is None:
        return np.full((N_CH, 2), np.nan)
    return od - o0


def noise_const(rng: np.random.Generator, sizes: dict) -> np.ndarray:
    """(51, 2) normal numbers of sd sqrt(swap^2 + shift^2) per channel and coordinate."""
    sd = np.sqrt(sizes["swap"] ** 2 + sizes["shift"] ** 2)
    return rng.normal(0.0, 1.0, size=(N_CH, 2)) * sd


def cosine_waves(n: int = L, k_max: int = 3) -> np.ndarray:
    """(k_max, n): cos(pi k (t + 0.5) / n), k = 1..k_max (each of mean zero over the n steps)."""
    t = np.arange(n, dtype=np.float64)
    return np.stack([np.cos(np.pi * k * (t + 0.5) / n) for k in range(1, k_max + 1)])


def noise_shape(rng: np.random.Generator, sizes: dict, n: int = L) -> np.ndarray:
    """(n, 51, 2): sum over the three slowest cosine waves of normal coefficients of sd size_shape * sqrt(2 / 3)
    (expected mean square over time = size_shape^2)."""
    c = rng.normal(0.0, 1.0, size=(3, N_CH, 2)) * (sizes["shape"] * np.sqrt(2.0 / 3.0))[None]
    return np.einsum("kt,kcx->tcx", cosine_waves(n), c)


def made_up_seq(seq: PointSeq, a: int, b: int, arm: str, stats: YStats | None, s0: str, d: str, w: str,
                amp: float, rng: np.random.Generator | None = None) -> PointSeq:
    """The made-up version of a clip's points for one arm (see the module text). `rng` is used by `noise` only."""
    n = len(seq)
    if arm == "warp":
        return warp_seq(seq, a, b, amp)
    if arm == "noise":
        return apply_delta(seq, frame_delta(n, a, b, noise_const(rng, stats.sizes), noise_shape(rng, stats.sizes)))
    if arm not in ("offset", "shift", "path", "all"):
        raise ValueError(f"arm {arm!r} makes no made-up clip")
    const = np.nan_to_num(swap_offset(stats, s0, d))
    shape = None
    if arm in ("shift", "path", "all"):
        const = const + np.nan_to_num(stats.shift.get((w, d), np.full((N_CH, 2), np.nan)))
    if arm in ("path", "all"):
        shape = stats.shape.get((w, d))
    out = apply_delta(seq, frame_delta(n, a, b, const, shape))
    if arm == "all":
        out = warp_seq(out, a, b, amp)
    return out


def with_seq(clip: Clip, seq: PointSeq) -> Clip:
    """A copy of a prepared clip with other points (same key, signer, word, cut)."""
    return Clip(clip.key, clip.signer, clip.gloss, Prepared(seq, clip.prepared.src_t, clip.prepared.width_case),
                clip.cut_start, clip.cut_end, clip.cut_ok)


# ------------------------------------------------------------------ the examples
class YComposer(KComposer):
    """Stage Y: one example = a word drawn evenly over the training words (the 81), then one of its training clips
    evenly, exactly as KComposer; in a made-up arm, for a POOR word one coin (MADE_SHARE): the real clip as it is, or a
    made-up version (YComposer.made_up: donor evenly among the OTHER signers with statistics, then one of the donor's
    rich words evenly, then a, then the noise numbers); then KComposer's compose / variation unchanged. Arms base and
    real2 draw exactly as KComposer. Every random number from default_rng([seed, phase, example number]).
    kind = 'real:single[+strong]' or '<arm>:single[+strong]' (a made-up example). Raises ForbiddenClipError for a
    forbidden clip, or statistics that hold a poor word."""

    def __init__(self, clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                 forbidden_keys: Iterable[str] = (), arm: str = "base", poor_words: Iterable[str] = (),
                 stats: YStats | None = None, share: float = MADE_SHARE, person_of=person_of_key):
        super().__init__(clips_by_token, tokens, max_len, seed, forbidden_keys)
        if arm not in ARMS:
            raise ValueError(f"arm {arm!r} not in {ARMS}")
        self.arm, self.poor, self.share, self.stats, self.person_of = arm, set(poor_words), float(share), stats, person_of
        if arm in MADE_ARMS:
            if stats is None or len(stats.persons) < 2:
                raise ValueError(f"arm {arm} needs signer statistics of at least two signers")
            if self.poor & set(stats.words):
                raise ForbiddenClipError(f"the statistics hold poor words: {sorted(self.poor & set(stats.words))[:3]}")
            if not self.poor <= set(self.clips):
                raise ValueError(f"poor words without a training clip: {sorted(self.poor - set(self.clips))[:3]}")

    def donors(self, s0: str) -> list[str]:
        return [p for p in self.stats.persons if p != s0]

    def made_up(self, c: Clip, rng: np.random.Generator) -> tuple[Clip, dict]:
        s0 = self.person_of(c.key)
        ds = self.donors(s0)
        d = ds[int(rng.integers(len(ds)))]
        ws = self.stats.donor_words[d]
        w = ws[int(rng.integers(len(ws)))]
        amp = float(rng.uniform(-WARP_MAX, WARP_MAX))
        a, b = sign_range(c)
        seq = made_up_seq(c.seq, a, b, self.arm, self.stats, s0, d, w, amp, rng)
        return with_seq(c, seq), {"s0": s0, "donor": d, "word": w, "a": amp}

    def example_counted(self, i: int, phase: int = 0):
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            t = self.single_tokens[int(rng.integers(len(self.single_tokens)))]
            cl = self.clips[t]
            c = cl[int(rng.integers(len(cl)))]
            src = "real"
            if self.arm in MADE_ARMS and t in self.poor and rng.random() < self.share:
                c, _ = self.made_up(c, rng)
                src = self.arm
            seq = compose([c], "tight_smooth", rng, self.cfg, {c.key: None})
            kind = "single"
            if rng.random() < self.strong_share:
                seq = self.strong_variation(rng, seq)
                kind = "single+strong"
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), [t], f"{src}:{kind}", k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")


# ------------------------------------------------------------------ scoring one test clip
def order_of(scores: np.ndarray) -> np.ndarray:
    """Indices best first; a tie goes to the lower index (as k_data.top_k_signs)."""
    s = np.asarray(scores, dtype=np.float64)
    return np.lexsort((np.arange(len(s)), -s))


def rank_of(scores: np.ndarray, ref: int) -> int:
    """1-based rank of index `ref` in the order of order_of."""
    s = np.asarray(scores, dtype=np.float64)
    return int(np.sum(s > s[ref]) + np.sum(s[:ref] == s[ref])) + 1


def clip_answer(scores: np.ndarray, tokens: Sequence[str], ref_i: int, k: int = TOP_K) -> dict:
    """What a decoded row stores for one test clip: top-k tokens and scores, the rank of the reference among all
    outputs (1-based)."""
    top = order_of(scores)[:k]
    return {"top10": [tokens[int(i)] for i in top], "top10_scores": [round(float(scores[int(i)]), 4) for i in top],
            "rank": rank_of(scores, ref_i)}


def block(rows: Sequence[dict]) -> dict:
    """Counts and percentages of decoded rows: top-1 and top-5 among the 81 outputs."""
    n = len(rows)
    t1 = sum(1 for r in rows if int(r["rank"]) == 1)
    t5 = sum(1 for r in rows if int(r["rank"]) <= 5)
    return {"n": n, "top1": t1, "top1_pct": None if not n else 100.0 * t1 / n,
            "top5": t5, "top5_pct": None if not n else 100.0 * t5 / n}


def kind_blocks(rows: Sequence[dict]) -> dict:
    """block per kind of word (poor / rich / other) and for all rows."""
    out = {k: block([r for r in rows if r.get("kind") == k]) for k in KINDS}
    out["all"] = block(rows)
    return out


def reading(diff, points: float = HELP_POINTS, up: str = "helps", down: str = "hurts",
            between: str = "no difference"):
    if diff is None:
        return None
    return up if diff >= points else (down if diff <= -points else between)


def read_json_file(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
