"""Stage W (PSL_SENTENCE_PLAN.md, Addendum 31): a word model beyond the PakSign paper. Pure numpy / python (no torch).
Stage K (k_data.KComposer, the guarded pack, protocol S) and stage D (d_data: the W34 signers and words, the extra pack)
are the frozen base; nothing of them is changed.

W.1, the signer curve (exp `curve`):
  data       the 34-signer word set W34 in the stage-D extra pack (keys w34/<word>/Person_XXX_sample_NN, signer
             w34_Person_XXX); its 248 WLPSL clips are never read
  outputs    one per W34 word (81, sorted by name) + blank
  signers    the 26 training signers of d_signers.json, SORTED by name, put in the order
             numpy.random.default_rng([CURVE_SEED_BASE, order_seed]).permutation(26) (order seeds 0, 1, 2); a run takes
             the first n (so the n signers of one order are nested: n = 2 holds the n = 1 signer)
  runs       n = 1, 2, 4, 8 for order seeds 0, 1, 2 and n = 16, 26 for order seed 0: 14 per arm (scratch, c1), 28
  training   every W34 clip of the n signers; examples = k_data.KComposer (a word drawn evenly among the words those n
             signers have, then one of its training clips evenly; stage K's variation = what arm D1 gives the kind
             `single`); every other clip of the extra pack (the 8 test signers, the other training signers, WLPSL) is
             on the guard's forbidden list
  test       every W34 clip of the 8 test signers (853 clips, 79 words), read after training
  signer count  per word, the number of the run's n signers with at least one clip of that word (0 = the word was
             never trained, so it cannot be right)
  The fixed orders and every run's signers and per-word signer counts are written to configs/psl_sent/w_curve.json
  (curve_doc); every run rebuilds the document from its inputs and refuses when the file differs.

W.2, PakSign with the rest of our word data (exp `paksign_plus`):
  stage K's arm K1 on protocol S (five folds, test = one whole PakSign signer), except that each training example,
  with probability PLUS_SHARE (0.5), comes from an OTHER source: the example's sign is drawn evenly over the PakSign
  signs as stage K draws it, then (one coin per example) a clip drawn evenly among the other-source clips of that word:
    dict / hfad  clips of the stage-B pack (sources `dict` and `hfad`; not `hfad_sentence`, `cslr`, `fesf`) whose
                 sign-list entry equals the PakSign label in lower case, exactly (no bracket stripping, no alias)
    w34          W34 clips of the 26 TRAINING signers whose word equals the PakSign label in lower case (never a test
                 signer's clip)
  A word without an other-source clip always takes a PakSign clip. Every clip is used whole (a one-sign example: the
  way d_compose.DComposer makes the kind `single`, n = 1 -> the whole clip; KComposer does the same). The lists are
  written to configs/psl_sent/w_paksign_plus.json (plus_doc); every run rebuilds and compares.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .b_data import ForbiddenClipError
from .compose import compose
from .d_data import SRC_W34, SRC_WLPSL, extra_rows, signer_id
from .d_compose import person_of_key
from .features import to_features
from .k_data import KComposer

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 31"
W_CURVE = "configs/psl_sent/w_curve.json"
W_PLUS = "configs/psl_sent/w_paksign_plus.json"
C1_MODEL = "results/kaggle_alifsayali_rumooz-psl-sent-c/psl_sent_c_runs/C1_ALL_seed0/model.pt"
C1_MODEL_SHA256 = "121521d18f7dd1257ae983a8c18dfe491b4f7f940348f583d26b9fa72a35c855"
STEPS = 3000
CURVE_SEED_BASE = 20261205
ORDER_SEEDS = (0, 1, 2)
CURVE_NS = (1, 2, 4, 8, 16, 26)
CURVE_RUNS = tuple([(n, o) for n in (1, 2, 4, 8) for o in ORDER_SEEDS] + [(16, 0), (26, 0)])
CURVE_ARMS = ("scratch", "c1")
PLUS_ARMS = ("K1",)
PLUS_SHARE = 0.5
PLUS_POINT_SOURCES = ("dict", "hfad")
PLUS_FOLDS = ("P1", "P2", "P3", "P4", "P5")
EXPS = ("curve", "paksign_plus")
N_TEST_CLIPS, N_TEST_WORDS, N_WORDS = 853, 79, 81
# the signer-count bins of the W.1 reading: (label, lowest, highest or None)
BINS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-8", 5, 8), ("9+", 9, None))


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bin_of(count: int) -> str:
    for lab, lo, hi in BINS:
        if count >= lo and (hi is None or count <= hi):
            return lab
    raise ValueError(f"no bin for {count}")


# ------------------------------------------------------------------ the W34 rows of the extra pack
def w34_rows(ecols: dict) -> list[dict]:
    """The extra pack's rows (d_data.extra_rows) with 'word' (from the group w34:<word> / wlpsl:<word>) and 'person'
    (Person_XXX for W34 rows)."""
    out = []
    for r in extra_rows(ecols):
        r = dict(r)
        r["word"] = r["group"].split(":", 1)[1]
        r["person"] = r["signer"][len("w34_"):] if r["source"] == SRC_W34 else None
        out.append(r)
    return out


def signer_counts(rows: Iterable[dict], persons: Iterable[str], words: Sequence[str]) -> dict[str, int]:
    """word -> how many of `persons` have at least one W34 clip of that word (every word of `words`, 0 included)."""
    ps = set(persons)
    have: dict[str, set] = {w: set() for w in words}
    for r in rows:
        if r["source"] == SRC_W34 and r["person"] in ps:
            have.setdefault(r["word"], set()).add(r["person"])
    return {w: len(have.get(w, ())) for w in words}


# ------------------------------------------------------------------ W.1: the signer orders and the runs
def signer_order(training: Sequence[str], order_seed: int, seed_base: int = CURVE_SEED_BASE) -> list[str]:
    """The training signers SORTED by name, then permuted with default_rng([seed_base, order_seed])."""
    ps = sorted(set(training))
    perm = np.random.default_rng([seed_base, int(order_seed)]).permutation(len(ps))
    return [ps[int(i)] for i in perm]


def curve_key(n: int, order_seed: int) -> str:
    return f"n{int(n):02d}_o{int(order_seed)}"


def curve_doc(signers: dict, rows: list[dict], sources: dict | None = None) -> dict:
    """The W.1 document (configs/psl_sent/w_curve.json): orders, and per run its signers, clips and per-word signer
    counts. signers = d_signers.json; rows = w34_rows of the extra pack."""
    training, test = list(signers["training"]), list(signers["test"])
    if set(training) & set(test):
        raise ValueError("a signer is both a training and a test signer in d_signers.json")
    w34 = [r for r in rows if r["source"] == SRC_W34]
    words = sorted({r["word"] for r in w34})
    tested = [r for r in w34 if r["person"] in set(test)]
    orders = {str(o): signer_order(training, o) for o in ORDER_SEEDS}
    runs = {}
    for n, o in CURVE_RUNS:
        ps = orders[str(o)][:n]
        mine = [r for r in w34 if r["person"] in set(ps)]
        cnt = signer_counts(w34, ps, words)
        runs[curve_key(n, o)] = {
            "n": n, "order_seed": o, "signers": list(ps), "clips": len(mine),
            "words_with_clips": sum(1 for v in cnt.values() if v > 0),
            "clips_per_signer": {p: sum(1 for r in mine if r["person"] == p) for p in ps},
            "signer_count": cnt}
    per_word_test = {}
    for r in tested:
        per_word_test[r["word"]] = per_word_test.get(r["word"], 0) + 1
    return {"version": 1, "plan": PLAN + ", W.1", "made_by": "rumooz_ml/psl_sent/w_data.py curve_doc",
            "rule": ("the 26 training signers of d_signers.json sorted by name, ordered by "
                     "numpy.random.default_rng([20261205, order_seed]).permutation(26); a run takes the first n. "
                     "signer_count = for every W34 word, how many of the run's n signers have at least one clip of it."),
            "seed_base": CURVE_SEED_BASE, "order_seeds": list(ORDER_SEEDS),
            "runs_spec": [list(x) for x in CURVE_RUNS], "sources": dict(sources or {}),
            "training_signers": sorted(training), "test_signers": test, "words": words,
            "test": {"clips": len(tested), "words": len(per_word_test),
                     "clips_per_word": dict(sorted(per_word_test.items())),
                     "clips_per_signer": {p: sum(1 for r in tested if r["person"] == p) for p in test}},
            "orders": orders, "runs": runs}


def curve_plan(doc: dict, rows: list[dict], n: int, order_seed: int) -> dict:
    """What one W.1 run may train on (no points read):
      train_ids  every W34 clip of the run's n signers      test_ids  every W34 clip of the test signers
      out_tokens the 81 words (index i + 1; 0 = blank)        target    clip id -> word
      forbidden  every other key of the extra pack (test signers, the other training signers, WLPSL)
      signer_count  word -> number of the n signers with a clip of it
    Raises ForbiddenClipError when a training clip is a test signer's (a broken document)."""
    key = curve_key(n, order_seed)
    if key not in doc["runs"]:
        raise ValueError(f"run n = {n}, order seed {order_seed} is not a W.1 run")
    run = doc["runs"][key]
    ps, test = set(run["signers"]), set(doc["test_signers"])
    if ps & test:
        raise ForbiddenClipError(f"test signers among the training signers: {sorted(ps & test)}")
    train = [r["key"] for r in rows if r["source"] == SRC_W34 and r["person"] in ps]
    test_ids = [r["key"] for r in rows if r["source"] == SRC_W34 and r["person"] in test]
    target = {r["key"]: r["word"] for r in rows if r["source"] == SRC_W34}
    forbidden = {r["key"] for r in rows} - set(train)
    tset = set(test_ids)
    bad = [k for k in train if person_of_key(k) in test or k in tset]
    if bad:
        raise ForbiddenClipError(f"training refuses {len(bad)} test-signer clips, e.g. {bad[0]}")
    signer_of = {r["key"]: r["person"] for r in rows if r["source"] == SRC_W34}
    return {"train_ids": train, "test_ids": test_ids, "out_tokens": list(doc["words"]),
            "target": {k: target[k] for k in train}, "test_target": {k: target[k] for k in test_ids},
            "test_person": {k: signer_of[k] for k in test_ids}, "forbidden": forbidden,
            "signers": list(run["signers"]), "signer_count": dict(run["signer_count"])}


# ------------------------------------------------------------------ W.2: the other-source clips per PakSign word
def plus_doc(paksign_tokens: Sequence[str], bcols: dict, rows: list[dict], signers: dict,
             sources: dict | None = None) -> dict:
    """The W.2 document (configs/psl_sent/w_paksign_plus.json). bcols = b_data.pack_columns of the stage-B pack
    (key, source, lemma, signer); rows = w34_rows of the extra pack; signers = d_signers.json."""
    training, test = set(signers["training"]), set(signers["test"])
    by_entry: dict[str, dict[str, list[str]]] = {}
    hfad_signers: dict[str, set] = {}
    for k, s, lem, sg in zip(bcols["key"], bcols["source"], bcols["lemma"], bcols["signer"]):
        s = str(s)
        if s in PLUS_POINT_SOURCES:
            e = str(lem).lower()
            by_entry.setdefault(e, {}).setdefault(s, []).append(str(k))
            if s == "hfad":
                hfad_signers.setdefault(e, set()).add(str(sg))
    by_word: dict[str, list[str]] = {}
    for r in rows:
        if r["source"] == SRC_W34 and r["person"] in training and r["person"] not in test:
            by_word.setdefault(r["word"].lower(), []).append(r["key"])
    words = {}
    tot = {"dict": 0, "hfad": 0, "w34": 0}
    for t in paksign_tokens:
        lo = str(t).lower()
        ent = by_entry.get(lo, {})
        d = {"dict": sorted(ent.get("dict", [])), "hfad": sorted(ent.get("hfad", [])), "w34": sorted(by_word.get(lo, []))}
        cnt = {s: len(v) for s, v in d.items()}
        cnt["total"] = sum(cnt.values())
        for s in tot:
            tot[s] += cnt[s]
        words[str(t)] = {"sign_list_entry": lo if (d["dict"] or d["hfad"]) else None,
                         "w34_word": lo if d["w34"] else None, "hfad_signers": len(hfad_signers.get(lo, ())),
                         "counts": cnt, **d}
    w = words.values()
    summary = {"paksign_words": len(words),
               "words_with_other_clips": sum(1 for v in w if v["counts"]["total"] > 0),
               "words_with_dict_or_hfad": sum(1 for v in w if v["counts"]["dict"] + v["counts"]["hfad"] > 0),
               "words_with_dict": sum(1 for v in w if v["counts"]["dict"] > 0),
               "words_with_hfad": sum(1 for v in w if v["counts"]["hfad"] > 0),
               "words_with_three_hfad_signers": sum(1 for v in w if v["hfad_signers"] >= 3),
               "words_with_w34": sum(1 for v in w if v["counts"]["w34"] > 0),
               "w34_words": sorted(t for t, v in words.items() if v["counts"]["w34"] > 0),
               "words_without_other_clips": sorted(t for t, v in words.items() if v["counts"]["total"] == 0),
               "words_without_sign_list_entry": sorted(t for t, v in words.items() if v["sign_list_entry"] is None),
               "clips": dict(tot, total=sum(tot.values()))}
    return {"version": 1, "plan": PLAN + ", W.2", "made_by": "rumooz_ml/psl_sent/w_data.py plus_doc",
            "rule": ("other-source clips of a PakSign word: stage-B pack clips of sources dict / hfad whose sign-list "
                     "entry equals the PakSign label in lower case exactly, and W34 clips of the 26 training signers "
                     "whose word equals it; W34 test signers never. With probability 0.5 per example (one coin) an "
                     "example of a word that has such clips takes one of them, drawn evenly among all of them."),
            "share": PLUS_SHARE, "sources": dict(sources or {}), "test_signers_never": sorted(test),
            "summary": summary, "words": words}


def plus_clip_lists(doc: dict) -> dict[str, list[tuple[str, str]]]:
    """PakSign token -> [(source, key)] of its other-source clips (dict, hfad, w34; in the document's order)."""
    return {t: [(s, k) for s in ("dict", "hfad", "w34") for k in v[s]] for t, v in doc["words"].items()}


def check_plus_lists(doc: dict, paksign_keys: Iterable[str], test_persons: Iterable[str]) -> list[str]:
    """Problems ([] = fine): an other-source key that is a PakSign clip, a W34 test signer's clip, a W34 key under
    dict / hfad (or the reverse), or a key listed twice."""
    pk, tp = set(paksign_keys), set(test_persons)
    bad, seen = [], set()
    for t, lst in plus_clip_lists(doc).items():
        for s, k in lst:
            if k in pk:
                bad.append(f"{t}: {k} is a PakSign clip")
            if k in seen:
                bad.append(f"{t}: {k} listed twice")
            seen.add(k)
            is_w34 = k.startswith("w34/")
            if (s == "w34") != is_w34:
                bad.append(f"{t}: {k} listed under {s}")
            if is_w34 and person_of_key(k) in tp:
                bad.append(f"{t}: {k} is a W34 test signer's clip")
            if k.startswith("wlpsl/"):
                bad.append(f"{t}: {k} is a WLPSL clip")
    return bad


class WPlusComposer(KComposer):
    """W.2: stage K's KComposer (the sign drawn evenly over the PakSign training signs, stage K's variation), with ONE
    coin per example: with probability `share`, if the sign has other-source clips, a clip drawn evenly among them
    instead of a PakSign clip. Draw order per example: sign, coin, clip, then exactly stage K's compose / variation.
    other_by_token: token -> [(source, prepared clip)]. Raises ForbiddenClipError for an other-source clip that is
    forbidden, is a PakSign training clip, or is a W34 clip of a test person. kind = '<source>:single[+strong]'
    with source paksign / dict / hfad / w34."""

    def __init__(self, clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                 forbidden_keys: Iterable[str] = (), other_by_token: dict | None = None,
                 test_persons: Iterable[str] = (), share: float = PLUS_SHARE):
        bad = set(forbidden_keys)
        super().__init__(clips_by_token, tokens, max_len, seed, bad)
        own = {c.key for cl in self.clips.values() for c in cl}
        tp = set(test_persons) | {signer_id(p) for p in test_persons}
        self.other: dict[str, list] = {}
        for t, lst in (other_by_token or {}).items():
            if t not in self.tidx:
                raise ValueError(f"token {t!r} is not an output token")
            for src, c in lst:
                if c.key in bad:
                    raise ForbiddenClipError(f"training refuses forbidden other-source clip {c.key}")
                if c.key in own:
                    raise ForbiddenClipError(f"other-source clip {c.key} is a PakSign clip")
                if src == SRC_W34 and (person_of_key(c.key) in tp or c.signer in tp):
                    raise ForbiddenClipError(f"W34 clip {c.key} is of a test signer")
                if c.key.startswith(SRC_WLPSL + "/"):
                    raise ForbiddenClipError(f"WLPSL clip {c.key} in training")
            if lst:
                self.other[t] = list(lst)
        self.share = float(share)

    def example_counted(self, i: int, phase: int = 0):
        rng = np.random.default_rng([self.seed, phase, int(i)])
        for k in range(self.MAX_TRIES):
            t = self.single_tokens[int(rng.integers(len(self.single_tokens)))]
            coin = rng.random()
            if coin < self.share and t in self.other:
                src, c = self.other[t][int(rng.integers(len(self.other[t])))]
            else:
                cl = self.clips[t]
                src, c = "paksign", cl[int(rng.integers(len(cl)))]
            seq = compose([c], "tight_smooth", rng, self.cfg, {c.key: None})
            kind = "single"
            if rng.random() < self.strong_share:
                seq = self.strong_variation(rng, seq)
                kind = "single+strong"
            if 2 <= len(seq) <= self.max_len:
                return to_features(seq), [t], f"{src}:{kind}", k
        raise RuntimeError(f"no example of at most {self.max_len} frames in {self.MAX_TRIES} tries")


# ------------------------------------------------------------------ the documents from the files (no points read)
def read_json(path: str | Path) -> dict:
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_w34_inputs(extra: str | Path, signers_path: str | Path, words_path: str | Path) -> tuple[dict, list, list]:
    """Stage D's checks of its inputs: d_signers.json is the D.3 split of its own persons, the extra pack was made from
    these d_words.csv / d_signers.json, every row's flags and token agree (d_data.check_extra_pack).
    -> (signers, w34_rows, problems)."""
    from .b_data import pack_columns
    from .d_data import check_extra_pack, read_words, split_signers
    problems = []
    for p in (extra, signers_path, words_path):
        if not Path(p).exists():
            return {}, [], [f"{p} missing"]
    signers = read_json(signers_path)
    again = split_signers(signers.get("clips_per_signer", {}))
    if again["test"] != signers.get("test") or again["training"] != signers.get("training"):
        problems.append("d_signers.json is not the D.3 split of its own persons")
    ecols = pack_columns(extra)
    info = ecols["info"]
    if info.get("words_sha256") != sha256_file(words_path) or info.get("signers_sha256") != sha256_file(signers_path):
        problems.append("the extra pack was made from another d_words.csv or d_signers.json")
    rows = w34_rows(ecols)
    problems += check_extra_pack([{k: v for k, v in r.items() if k not in ("word", "person")} for r in rows],
                                 signers, read_words(words_path))[:5]
    return signers, rows, problems


def curve_doc_from(extra: str | Path, signers_path: str | Path, signers: dict, rows: list[dict]) -> dict:
    return curve_doc(signers, rows, {"extra_pack_sha256": sha256_file(extra),
                                     "d_signers_sha256": sha256_file(signers_path)})


def plus_doc_from(points: str | Path, extra: str | Path, splits: str | Path, signers: dict, rows: list[dict]) -> dict:
    """The W.2 document from the stage-B pack's columns (no points), the extra pack rows and k_splits.json's tokens."""
    from .b_data import pack_columns
    bcols = pack_columns(points)
    tokens = read_json(splits)["tokens"]
    return plus_doc(tokens, bcols, rows, signers, {"points_sha256": sha256_file(points),
                                                   "extra_pack_sha256": sha256_file(extra),
                                                   "k_splits_sha256": sha256_file(splits)})


def same_doc(a: dict, b: dict) -> bool:
    import json
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ------------------------------------------------------------------ runs
def check_spec(exp: str, arm: str, a: str, b: str) -> None:
    """curve: arm scratch | c1, a = n, b = order seed (a W.1 run); paksign_plus: arm K1, a = 'S', b = P1..P5."""
    if exp == "curve":
        if arm not in CURVE_ARMS:
            raise ValueError(f"curve: arm {arm!r} not in {CURVE_ARMS}")
        if (int(a), int(b)) not in CURVE_RUNS:
            raise ValueError(f"curve: n = {a}, order seed {b} is not a W.1 run")
    elif exp == "paksign_plus":
        if arm not in PLUS_ARMS or a != "S" or b not in PLUS_FOLDS:
            raise ValueError(f"paksign_plus: arm K1, protocol S, fold P1..P5; not {arm} {a} {b}")
    else:
        raise ValueError(f"unknown experiment {exp!r}")


def run_name(exp: str, arm: str, a: str, b: str, steps: int) -> str:
    if exp == "curve":
        return f"W1_{arm}_n{int(a):02d}_o{int(b)}_{int(steps)}"
    return f"W2_K1plus_{a}_{b}_{int(steps)}"


def all_runs(steps: int = STEPS) -> list[tuple]:
    """The 33 runs in grid order (one shared queue): the 5 W.2 runs, then W.1 from the largest n down, arms side by
    side. (exp, arm, a, b, steps)."""
    out = [("paksign_plus", "K1", "S", f, int(steps)) for f in PLUS_FOLDS]
    for n, o in sorted(CURVE_RUNS, key=lambda x: (-x[0], x[1])):
        for arm in CURVE_ARMS:
            out.append(("curve", arm, str(n), str(o), int(steps)))
    return out


def plus_seed(fold: str) -> int:
    """Stage K's run seed of protocol S fold Pk: k - 1."""
    return int(str(fold).lstrip("P")) - 1
