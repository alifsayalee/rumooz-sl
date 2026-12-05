"""Stage X (PSL_SENTENCE_PLAN.md, Addendum 37): how many words can a new person get right? Pure numpy / python (no
torch). Stages B, D, K and W are the frozen base: the stage-D guard of arm D1 on set ALL (b_data.forbidden_for_run,
d_data.extra_forbidden), stage K's examples (k_data.KComposer) and its answer (k_data.one_sign_scores); this file only
says which runs exist, which clips a run may read, which clips each test set holds, and how a test clip is scored.

X.1 the big word model, tested on a person it never saw (part 'x1', 27,658 steps, seed 0):
  outputs   all 6,420 tokens of configs/psl_sent/d_vocab.json (+ blank)
  arms      p0 (the encoder of P0_pre, a new output layer) | scratch (a new SignCTC)
  held out  hfad_m1, person205, person255 (both arms), ALL (arm p0 only: nobody held out, model.pt saved) and HFAD3
            (arm p0 only, Addendum 38: all three HFAD signers held out, so that their words have at most the
            dictionary signer in training; test heldout = the word clips of all three)
  training  D1_ALL's single-sign clips (own_word_clips: the stage-B pack's dict / hfad clips whose lemma is a token
            and that the stage-D guard does not refuse, plus the W34 clips of the 26 training signers) MINUS every clip
            of the held-out HFAD signer. A word drawn evenly over the words that have a clip, then one of its clips
            (KComposer). Guarded packs: the stage-B pack refuses the stage-D forbidden clips, every clip of the held-out
            signer (words AND sentences) and every other clip that is not one of the run's training clips; the extra
            pack refuses the W34 test signers and WLPSL. PakSign is never opened before training ends.
  tests     heldout (the held-out signer's word clips), w34_test (the 853 clips of the 8 W34 test signers), paksign
            (the PakSign clips whose word is a token: 1,081), wlpsl (the WLPSL clips with a token: 208), test5 (the 300
            kept-out second repetitions of b_test5.json)

X.2 does getting used to new people carry over to unrecorded words? (part 'x2', 3,000 steps, seed k - 1 of fold Pk)
  halves    the 44 PakSign words that are tokens, sorted, permuted once with numpy default_rng(20261206); the first 22 =
            half A, the other 22 = half B (configs/psl_sent/x_halves.json, rebuilt and compared by every run)
  runs      fold P1..P5 (the held-out PakSign signer) x the trained half A | B
  model     D1_ALL_seed0_8N WHOLE (encoder and its 6,420 outputs)
  training  XMixComposer: with probability 0.5 a PakSign clip of the trained half from the four training signers (word
            drawn evenly over the 22 words, then a clip), else an own word clip exactly as in X.1's ALL run (word drawn
            evenly over all words with a clip, then a clip). The PakSign pack refuses every clip that is not (training
            signer AND trained-half word).
  tests     T1 signer Pk, trained half; T2 signer Pk, other half; T3 the four training signers, other half; w34_test.
            Decoded BEFORE (the start model) and AFTER training.

A run is (part, a, b, steps): x1 -> a = arm, b = held-out signer or ALL; x2 -> a = fold, b = half.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .b_data import ForbiddenClipError
from .compose import compose
from .d_compose import person_of_key
from .d_data import SRC_W34, SRC_WLPSL, signer_id
from .features import to_features
from .k_data import KComposer

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 37"        # (run HFAD3: Addendum 38; x_halves.json quotes this line)
X_HALVES = "configs/psl_sent/x_halves.json"
P0_MODEL = "results/kaggle_alifsayali_rumooz-psl-sent-p/psl_sent_p_runs/P0_pre/model.pt"
P0_MODEL_SHA256 = "66b83df6d73d9f8db877c9ece9e5cece6a4f0353db760ed84ee5d298115ab9f2"
PARTS = ("x1", "x2")
X1_STEPS, X2_STEPS = 27658, 3000
X1_SEED = 0
X1_ARMS = ("p0", "scratch")
HFAD_SIGNERS = ("hfad_m1", "person205", "person255")
ALL = "ALL"
HFAD3 = "HFAD3"                     # Addendum 38: all three HFAD signers held out at once (arm p0 only)
X2_FOLDS = ("P1", "P2", "P3", "P4", "P5")
HALVES = ("A", "B")
HALVES_SEED = 20261206
N_PAKSIGN_WORDS, N_HALF = 44, 22
X2_SHARE = 0.5
N_RUNS = 18
X1_TESTS = ("heldout", "w34_test", "paksign", "wlpsl", "test5")
X2_TESTS = ("T1", "T2", "T3", "w34_test")
SINGLE_SOURCES = ("dict", "hfad")
DICT_PERSON = "psl_dict"
PEOPLE_BINS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3+", 3, None))
TOP_K = 10
HELP_POINTS = 3.0


# ------------------------------------------------------------------ the runs
def check_spec(part: str, a, b) -> None:
    """Raises ValueError for a combination that is not a stage-X run."""
    a, b = str(a), str(b)
    if part == "x1":
        if a not in X1_ARMS:
            raise ValueError(f"x1: arm {a!r} not in {X1_ARMS}")
        if b not in HFAD_SIGNERS + (ALL, HFAD3):
            raise ValueError(f"x1: held-out signer {b!r} not in {HFAD_SIGNERS + (ALL, HFAD3)}")
        if b in (ALL, HFAD3) and a != "p0":
            raise ValueError(f"x1: the {b} run exists for arm p0 only")
        return
    if part == "x2":
        if a not in X2_FOLDS:
            raise ValueError(f"x2: fold {a!r} not in {X2_FOLDS}")
        if b not in HALVES:
            raise ValueError(f"x2: half {b!r} not in {HALVES}")
        return
    raise ValueError(f"unknown part {part!r}; known {PARTS}")


def run_name(part: str, a, b, steps: int) -> str:
    if part == "x1":
        return f"X1_{a}_{b}_{int(steps)}"
    return f"X2_D1_{a}_{b}_{int(steps)}"


def steps_of(part: str) -> int:
    return X1_STEPS if part == "x1" else X2_STEPS


def all_runs(x1_steps: int = X1_STEPS, x2_steps: int = X2_STEPS) -> list[tuple]:
    """The 18 runs in grid order: the 10 X.2 runs (fold by fold, half A then B), then X.1 with ALL first, then HFAD3
    (all three HFAD signers held out), then the held-out signers (hfad_m1, person205, person255), arm p0 then scratch.
    (part, a, b, steps), a and b strings."""
    out = [("x2", f, h, int(x2_steps)) for f in X2_FOLDS for h in HALVES]
    out.append(("x1", "p0", ALL, int(x1_steps)))
    out.append(("x1", "p0", HFAD3, int(x1_steps)))
    for s in HFAD_SIGNERS:
        for arm in X1_ARMS:
            out.append(("x1", arm, s, int(x1_steps)))
    return out


def saves_model(part: str, a, b) -> bool:
    """Only X.1's ALL run (the big word model itself) saves model.pt."""
    return part == "x1" and str(b) == ALL


def run_seed(part: str, a, b) -> int:
    """x1: 0 (as D1_ALL_seed0 and P0_pre); x2 fold Pk: k - 1 (stage K's seed of protocol S fold Pk)."""
    if part == "x1":
        return X1_SEED
    return int(str(a).lstrip("P")) - 1


# ------------------------------------------------------------------ the two halves of the PakSign words
def paksign_words(sp: dict, tokens: Sequence[str]) -> list[str]:
    """The PakSign words (k_splits.json tokens of the clips) that are tokens of the sign list, sorted."""
    tok = set(tokens)
    return sorted({c["token"] for c in sp["clips"].values() if c["token"] in tok})


def draw_halves(words: Sequence[str], seed: int = HALVES_SEED) -> tuple[list[str], list[str]]:
    """A permutation of the sorted words with numpy default_rng(seed); the first half = A, the rest = B (both in the
    order drawn)."""
    ws = sorted(words)
    perm = np.random.default_rng(seed).permutation(len(ws))
    drawn = [ws[int(i)] for i in perm]
    n = len(ws) // 2
    return drawn[:n], drawn[n:]


def halves_doc(sp: dict, tokens: Sequence[str], sources: dict | None = None) -> dict:
    words = paksign_words(sp, tokens)
    a, b = draw_halves(words)
    return {"version": 1, "plan": PLAN + ", X.2", "made_by": "rumooz_ml/psl_sent/x_data.py halves_doc",
            "rule": ("the PakSign words (k_splits.json) that are tokens of d_vocab.json, sorted, then "
                     "numpy.random.default_rng(20261206).permutation(44); the first 22 = half A, the other 22 = half B"),
            "seed": HALVES_SEED, "sources": dict(sources or {}), "words": words, "A": a, "B": b}


def check_halves(doc: dict) -> list[str]:
    """Problems ([] = fine): 44 words, 22 + 22, no word in both, together the 44."""
    bad = []
    a, b, w = list(doc.get("A", [])), list(doc.get("B", [])), list(doc.get("words", []))
    if len(w) != N_PAKSIGN_WORDS:
        bad.append(f"{len(w)} PakSign words, expected {N_PAKSIGN_WORDS}")
    if len(a) != N_HALF or len(b) != N_HALF:
        bad.append(f"halves of {len(a)} and {len(b)} words, expected {N_HALF} + {N_HALF}")
    if set(a) & set(b):
        bad.append(f"words in both halves: {sorted(set(a) & set(b))}")
    if set(a) | set(b) != set(w) or len(set(a)) != len(a) or len(set(b)) != len(b):
        bad.append("the halves are not the 44 words")
    return bad


def same_doc(x: dict, y: dict) -> bool:
    return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)


def trained_and_other(doc: dict, half: str) -> tuple[list[str], list[str]]:
    if half not in HALVES:
        raise ValueError(f"half {half!r} not in {HALVES}")
    other = "B" if half == "A" else "A"
    return list(doc[half]), list(doc[other])


# ------------------------------------------------------------------ D1_ALL's single-sign clips (no points read)
def own_word_clips(bcols: dict, erows: list[dict], d_why: dict, ewhy: dict, tokens: Sequence[str]) -> list[dict]:
    """Every single-sign clip that d_train_run.build gives arm D1 on set ALL, in pack order:
      stage-B pack  source dict / hfad, lemma a token, key not in the stage-D guard (d_why)
      extra pack    source w34, key not in d_data.extra_forbidden (ewhy): the 26 training signers; token = lemma
    -> [{'key', 'pack' ('points' | 'extra'), 'source', 'token', 'person'}]; person = the signer column for dict
    (psl_dict) and hfad, Person_XXX (from the key) for W34."""
    tok = set(tokens)
    out = []
    for k, s, lem, sg in zip(bcols["key"], bcols["source"], bcols["lemma"], bcols["signer"]):
        k, s, lem, sg = str(k), str(s), str(lem), str(sg)
        if k in d_why:
            continue
        if s in SINGLE_SOURCES and lem in tok:
            out.append({"key": k, "pack": "points", "source": s, "token": lem, "person": sg})
    for r in erows:
        if r["source"] != SRC_W34 or r["key"] in ewhy:
            continue
        if r["lemma"] not in tok:
            raise ValueError(f"W34 clip {r['key']} has token {r['lemma']!r} outside the sign list")
        out.append({"key": r["key"], "pack": "extra", "source": SRC_W34, "token": r["lemma"],
                    "person": person_of_key(r["key"])})
    return out


def people_per_word(rows: Iterable[dict]) -> dict[str, int]:
    """token -> number of different people among the given training clips."""
    have: dict[str, set] = {}
    for r in rows:
        have.setdefault(r["token"], set()).add((r["source"] if r["source"] == SRC_W34 else "pts", r["person"]))
    return {t: len(v) for t, v in have.items()}


def people_bin(n: int) -> str:
    for lab, lo, hi in PEOPLE_BINS:
        if n >= lo and (hi is None or n <= hi):
            return lab
    raise ValueError(n)


def signer_keys(bcols: dict, signer: str) -> list[str]:
    """Every stage-B pack clip of an HFAD signer (word clips AND hfad_sentence clips): by the signer column or by the
    key's folder."""
    return [str(k) for k, sg in zip(bcols["key"], bcols["signer"])
            if str(sg) == signer or str(k).startswith(signer + "/")]


def held_signers(held: str) -> tuple[str, ...]:
    """The HFAD signers an X.1 run holds out: ALL -> nobody, HFAD3 -> all three, else the one named."""
    if held == ALL:
        return ()
    if held == HFAD3:
        return HFAD_SIGNERS
    if held not in HFAD_SIGNERS:
        raise ValueError(f"unknown HFAD signer {held!r}")
    return (held,)


def points_forbidden(bcols: dict, d_why: dict, train_keys: Iterable[str], held: Sequence[str] = ()) -> dict[str, str]:
    """The stage-B pack's guard of a stage-X run: the stage-D guard (d_why), every clip of the held-out signers, and
    every other clip that is not one of the run's training clips (sentence clips, fesf, other words)."""
    why = dict(d_why)
    for h in held:
        for k in signer_keys(bcols, h):
            why[k] = f"held-out HFAD signer {h} (stage X.1)" + (f"; {d_why[k]}" if k in d_why else "")
    keep = set(train_keys)
    for k in bcols["key"]:
        k = str(k)
        if k not in keep and k not in why:
            why[k] = "not a single-sign training clip of this stage-X run"
    bad = keep & set(why)
    if bad:
        raise ForbiddenClipError(f"{len(bad)} training clips are forbidden, e.g. {sorted(bad)[0]}")
    return why


def x1_plan(own: list[dict], bcols: dict, d_why: dict, ewhy: dict, held: str) -> dict:
    """What one X.1 run may train on (no points read):
      train            own word clips minus every clip of the held-out signer (held = ALL: nobody held out)
      forbidden_points the stage-B pack's guard (points_forbidden)
      forbidden_extra  the extra pack's guard (d_data.extra_forbidden: the W34 test signers and WLPSL)
      people           token -> different training people of this run"""
    hs = held_signers(held)
    out_keys = {k for h in hs for k in signer_keys(bcols, h)}
    train = [r for r in own if not (r["pack"] == "points" and (r["key"] in out_keys or r["person"] in hs))]
    fb = points_forbidden(bcols, d_why, [r["key"] for r in train if r["pack"] == "points"], hs)
    fe = dict(ewhy)
    bad = [r["key"] for r in train if (r["pack"] == "points" and r["key"] in fb) or (r["pack"] == "extra" and r["key"] in fe)]
    if bad:
        raise ForbiddenClipError(f"training refuses {len(bad)} forbidden clips, e.g. {bad[0]}")
    return {"held_out": held, "train": train, "forbidden_points": fb, "forbidden_extra": fe,
            "people": people_per_word(train)}


def x2_plan(own: list[dict], sp: dict, doc: dict, fold: str, half: str) -> dict:
    """What one X.2 run may train on (no points read):
      train            the own word clips (X.1's ALL run)
      pak_train        PakSign clips of the four training signers whose word is in the trained half
      forbidden_paksign every other PakSign clip (the held-out signer, the other half, words outside the sign list)"""
    if fold not in X2_FOLDS:
        raise ValueError(f"unknown fold {fold!r}")
    trained, other = trained_and_other(doc, half)
    tset, oset = set(trained), set(other)
    pak_train, forb = [], {}
    for k, c in sp["clips"].items():
        if c["signer"] == fold:
            forb[k] = f"PakSign held-out signer {fold}"
        elif c["token"] in oset:
            forb[k] = f"PakSign word of the other half ({c['token']})"
        elif c["token"] not in tset:
            forb[k] = f"PakSign word not in the sign list ({c['token']})"
        else:
            pak_train.append(k)
    bad = [k for k in pak_train if k in forb or sp["clips"][k]["signer"] == fold or sp["clips"][k]["token"] in oset]
    if bad:
        raise ForbiddenClipError(f"training refuses {len(bad)} PakSign clips, e.g. {bad[0]}")
    return {"fold": fold, "half": half, "trained_words": trained, "other_words": other, "train": list(own),
            "pak_train": pak_train, "pak_target": {k: sp["clips"][k]["token"] for k in pak_train},
            "forbidden_paksign": forb}


# ------------------------------------------------------------------ the test sets (no points read)
def item(test: str, key: str, pack: str, ref: str, signer: str, person: str, word: str | None = None) -> dict:
    return {"test": test, "id": key, "pack": pack, "ref": ref, "signer": signer, "person": person,
            "word": word if word is not None else ref}


def w34_test_items(erows: list[dict], signers: dict) -> list[dict]:
    """Every W34 clip of the 8 test signers (853), extra pack order; ref = the clip's token (d_words.csv)."""
    test = {signer_id(p) for p in signers["test"]}
    return [item("w34_test", r["key"], "extra", r["lemma"], r["signer"], person_of_key(r["key"]),
                 r["group"].split(":", 1)[1])
            for r in erows if r["source"] == SRC_W34 and r["signer"] in test]


def x1_tests(bcols: dict, erows: list[dict], signers: dict, t5: dict, sp: dict, tokens: Sequence[str],
             held: str) -> dict[str, list[dict]]:
    """The test sets of an X.1 run (each in a fixed order): heldout (not for ALL), w34_test, paksign, wlpsl, test5."""
    tok = set(tokens)
    out: dict[str, list[dict]] = {}
    hs = held_signers(held)
    if hs:
        out["heldout"] = [item("heldout", str(k), "points", str(lem), str(sg), str(sg))
                          for k, s, lem, sg in zip(bcols["key"], bcols["source"], bcols["lemma"], bcols["signer"])
                          if str(s) == "hfad" and str(sg) in hs and str(lem) in tok]
    out["w34_test"] = w34_test_items(erows, signers)
    out["paksign"] = [item("paksign", k, "k_points", c["token"], c["signer"], c["signer"])
                      for k, c in sp["clips"].items() if c["token"] in tok]
    out["wlpsl"] = [item("wlpsl", r["key"], "extra", r["lemma"], r["signer"], r["signer"], r["group"].split(":", 1)[1])
                    for r in erows if r["source"] == SRC_WLPSL and r["lemma"]]
    out["test5"] = [item("test5", it["clip_id"], "points", it["lemma"], DICT_PERSON, DICT_PERSON)
                    for it in t5["items"]]
    for name, items in out.items():
        miss = [it["ref"] for it in items if it["ref"] not in tok]
        if miss:
            raise ValueError(f"test {name}: references outside the sign list, e.g. {miss[0]}")
    return out


def x2_tests(sp: dict, erows: list[dict], signers: dict, doc: dict, fold: str, half: str) -> dict[str, list[dict]]:
    trained, other = trained_and_other(doc, half)
    tset, oset = set(trained), set(other)
    clips = sp["clips"]
    out = {"T1": [item("T1", k, "k_points", c["token"], c["signer"], c["signer"]) for k, c in clips.items()
                  if c["signer"] == fold and c["token"] in tset],
           "T2": [item("T2", k, "k_points", c["token"], c["signer"], c["signer"]) for k, c in clips.items()
                  if c["signer"] == fold and c["token"] in oset],
           "T3": [item("T3", k, "k_points", c["token"], c["signer"], c["signer"]) for k, c in clips.items()
                  if c["signer"] != fold and c["token"] in oset],
           "w34_test": w34_test_items(erows, signers)}
    return out


def closed_sets(tests: dict[str, list[dict]], part: str, doc: dict | None = None) -> dict[str, list[str]]:
    """The words a test set's closed answer may choose among, from the FULL test set: x1 every test set's own words;
    x2 T1 / T2 / T3 the 44 PakSign words (Addendum 37, X.2), w34_test its own words."""
    out = {}
    for name, items in tests.items():
        if part == "x2" and name in ("T1", "T2", "T3"):
            out[name] = sorted(doc["words"])
        else:
            out[name] = sorted({it["ref"] for it in items})
    return out


def check_tests_apart(train_keys: Iterable[str], tests: dict[str, list[dict]]) -> None:
    """Raises ForbiddenClipError when a test clip is also a training clip."""
    tk = set(train_keys)
    for name, items in tests.items():
        both = [it["id"] for it in items if it["id"] in tk]
        if both:
            raise ForbiddenClipError(f"test {name}: {len(both)} clips are training clips, e.g. {both[0]}")


# ------------------------------------------------------------------ X.2's examples
class XMixComposer(KComposer):
    """X.2: ONE coin per example: with probability `share` a PakSign example (a word drawn evenly over the PakSign
    training words, then one of its clips evenly), else an own example exactly as KComposer draws it (a word drawn
    evenly over the own words, then a clip). Then stage K's compose / variation unchanged. Draw order: coin, word,
    clip, compose, variation. kind = 'paksign:single[+strong]' or 'own:single[+strong]'. Raises ForbiddenClipError for
    a clip whose key is forbidden or that is in both pools."""

    def __init__(self, own_by_token: dict[str, list], pak_by_token: dict[str, list], tokens: Sequence[str],
                 max_len: int, seed: int, forbidden_keys: Iterable[str] = (), share: float = X2_SHARE):
        bad = set(forbidden_keys)
        super().__init__(own_by_token, tokens, max_len, seed, bad)
        own = {c.key for cl in self.clips.values() for c in cl}
        self.pak: dict[str, list] = {}
        for t, cl in pak_by_token.items():
            if t not in self.tidx:
                raise ValueError(f"token {t!r} is not an output token")
            for c in cl:
                if c.key in bad:
                    raise ForbiddenClipError(f"training refuses forbidden PakSign clip {c.key}")
                if c.key in own:
                    raise ForbiddenClipError(f"PakSign clip {c.key} is also an own clip")
            if cl:
                self.pak[t] = list(cl)
        if not self.pak:
            raise ValueError("no PakSign training clip")
        self.pak_tokens = sorted(self.pak)
        self.share = float(share)

    def example_counted(self, i: int, phase: int = 0):
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            if rng.random() < self.share:
                src, toks, pool = "paksign", self.pak_tokens, self.pak
            else:
                src, toks, pool = "own", self.single_tokens, self.clips
            t = toks[int(rng.integers(len(toks)))]
            cl = pool[t]
            c = cl[int(rng.integers(len(cl)))]
            seq = compose([c], "tight_smooth", rng, self.cfg, {c.key: None})
            kind = "single"
            if rng.random() < self.strong_share:
                seq = self.strong_variation(rng, seq)
                kind = "single+strong"
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), [t], f"{src}:{kind}", k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")


# ------------------------------------------------------------------ scoring one test clip (from its scores)
def order_of(scores: np.ndarray) -> np.ndarray:
    """Indices best first; a tie goes to the lower index (as k_data.top_k_signs)."""
    s = np.asarray(scores, dtype=np.float64)
    return np.lexsort((np.arange(len(s)), -s))


def rank_of(scores: np.ndarray, ref: int) -> int:
    """1-based rank of index `ref` in the order of order_of."""
    s = np.asarray(scores, dtype=np.float64)
    return int(np.sum(s > s[ref]) + np.sum(s[:ref] == s[ref])) + 1


def closed_best(scores: np.ndarray, allowed: Sequence[int]) -> int:
    """The best index among `allowed` (a tie goes to the lower index)."""
    s = np.asarray(scores, dtype=np.float64)
    return int(min(allowed, key=lambda j: (-s[j], j)))


def clip_answer(scores: np.ndarray, tokens: Sequence[str], ref_i: int, closed_idx: Sequence[int],
                extra_closed: dict[str, Sequence[int]] | None = None, k: int = TOP_K) -> dict:
    """What a decoded row stores for one test clip: top-k tokens and scores, the rank of the reference (index ref_i;
    1-based, among all outputs) and the closed answer (best among `closed_idx`); extra_closed name -> indices adds
    '<name>' answers."""
    top = order_of(scores)[:k]
    out = {"top10": [tokens[int(i)] for i in top], "top10_scores": [round(float(scores[int(i)]), 4) for i in top],
           "rank": rank_of(scores, ref_i), "closed_top1": tokens[closed_best(scores, closed_idx)]}
    for name, ix in (extra_closed or {}).items():
        out[name] = tokens[closed_best(scores, ix)]
    return out


def block(rows: Sequence[dict], closed_key: str = "closed_top1") -> dict:
    """Counts and percentages of a list of decoded rows: top-1 / top-5 among all outputs, closed top-1."""
    n = len(rows)
    t1 = sum(1 for r in rows if int(r["rank"]) == 1)
    t5 = sum(1 for r in rows if int(r["rank"]) <= 5)
    cc = sum(1 for r in rows if r.get(closed_key) == r["ref"])

    def p(x):
        return None if not n else 100.0 * x / n
    return {"n": n, "top1": t1, "top1_pct": p(t1), "top5": t5, "top5_pct": p(t5), "closed": cc, "closed_pct": p(cc)}


def reading(diff, points: float, up: str, down: str, between: str = "no difference"):
    if diff is None:
        return None
    return up if diff >= points else (down if diff <= -points else between)


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json_file(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def halves_doc_from(splits: str | Path, d_vocab: str | Path) -> dict:
    """The halves document from k_splits.json and d_vocab.json (what x_halves.json must hold)."""
    sp = json.loads(Path(splits).read_text(encoding="utf-8"))
    tokens = json.loads(Path(d_vocab).read_text(encoding="utf-8"))["tokens"]
    return halves_doc(sp, tokens, {"k_splits_sha256": sha256_file(splits), "d_vocab_sha256": sha256_file(d_vocab)})
