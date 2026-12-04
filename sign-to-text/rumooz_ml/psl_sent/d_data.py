"""Stage D data side (PSL_SENTENCE_PLAN.md, Addendum 15): the word mapping of D.2, the test signers of D.3, the
grown sign list, and the reading / checking of the extra point pack (W34 and WLPSL clips). Pure numpy / stdlib.

Files (relative to the repo root):
  configs/psl_sent/d_words.csv        source_set, word, token, kind (shared | own | left_out), reason
  configs/psl_sent/d_signers.json     the W34 test / training signers (D.3)
  configs/psl_sent/d_vocab.json       b_vocab.json with the `w34:<word>` outputs APPENDED (old indices unchanged)
  kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz   every W34 clip and every WLPSL clip (stage-B pack format)

D.2 (the rule of scripts/analysis/words34_score.py, taken over as it is): the BASE NAME of a sign-list entry is
the entry with a leading `cslr:` removed and every round bracket `( ... )` removed, lower case. A word is given
the dictionary output when exactly one entry has the word's base name (or, when none has, the base name of its
alias: color = colour, grey = gray, eggs = egg, lentils = lentil, hard-of-hearing = hard of hearing). Otherwise a
W34 word gets its own output `w34:<word>` and a WLPSL word is left out of test 8.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

D_WORDS = "configs/psl_sent/d_words.csv"
D_SIGNERS = "configs/psl_sent/d_signers.json"
D_VOCAB = "configs/psl_sent/d_vocab.json"
EXTRA_PACK = "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
W34_PREFIX = "w34:"
W34_ALIAS = {"color": "colour", "grey": "gray", "hard-of-hearing": "hard of hearing", "eggs": "egg",
             "lentils": "lentil"}
SIGNER_SEED = 20261204
N_TEST_SIGNERS = 8
ALWAYS_TRAINING = "Person_009"
WORD_COLS = ["source_set", "word", "token", "kind", "reason"]
SRC_W34, SRC_WLPSL = "w34", "wlpsl"
FLAG_TEST, FLAG_TRAIN = "w34_test_signer", "w34_training_signer"
FLAG_WLPSL = "wlpsl_test_only"


# ------------------------------------------------------------------ D.2 word mapping
def base_name(token: str) -> str:
    """words34_score.py: `cslr:` dropped, round brackets dropped, stripped, lower case."""
    return re.sub(r"\s*\(.*?\)", "", token.replace("cslr:", "")).strip().lower()


def base_index(tokens: Sequence[str]) -> dict[str, list[str]]:
    base: dict[str, list[str]] = defaultdict(list)
    for t in tokens:
        base[base_name(str(t))].append(str(t))
    return dict(base)


def candidates(word: str, base: dict[str, list[str]]) -> list[str]:
    """As words34_score.py: the entries with the word's base name, else those of its alias."""
    return list(base.get(word) or base.get(W34_ALIAS.get(word, "")) or [])


def map_word(source_set: str, word: str, base: dict[str, list[str]]) -> dict:
    c = candidates(word, base)
    via = "" if base.get(word) else (f" (via alias {W34_ALIAS[word]!r})" if word in W34_ALIAS and c else "")
    if len(c) == 1:
        return {"source_set": source_set, "word": word, "token": c[0], "kind": "shared",
                "reason": f"exactly one entry: {c[0]}{via}"}
    why = "no entry" if not c else f"{len(c)} entries: " + " | ".join(c) + via
    if source_set == SRC_W34:
        return {"source_set": source_set, "word": word, "token": W34_PREFIX + word, "kind": "own", "reason": why}
    return {"source_set": source_set, "word": word, "token": "", "kind": "left_out", "reason": why}


def word_rows(tokens: Sequence[str], w34_words: Iterable[str], wlpsl_words: Iterable[str]) -> list[dict]:
    base = base_index(tokens)
    rows = [map_word(SRC_W34, w, base) for w in sorted(set(w34_words))]
    rows += [map_word(SRC_WLPSL, w, base) for w in sorted(set(wlpsl_words))]
    return rows


def write_words(path: str | Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=WORD_COLS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in WORD_COLS})


def read_words(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def w34_token_of(rows: list[dict]) -> dict[str, str]:
    """W34 word -> its output token (shared or own)."""
    return {r["word"]: r["token"] for r in rows if r["source_set"] == SRC_W34}


def wlpsl_token_of(rows: list[dict]) -> dict[str, str]:
    """WLPSL word -> its output token, only for words with exactly one entry (test 8)."""
    return {r["word"]: r["token"] for r in rows if r["source_set"] == SRC_WLPSL and r["kind"] == "shared"}


def own_tokens(rows: list[dict]) -> list[str]:
    return sorted(r["token"] for r in rows if r["source_set"] == SRC_W34 and r["kind"] == "own")


# ------------------------------------------------------------------ the grown sign list
def d_vocab_doc(b_vocab: dict, b_vocab_sha256: str, rows: list[dict], w34_counts: dict | None = None) -> dict:
    """b_vocab.json's content with the `w34:` outputs appended at the end (old indices unchanged)."""
    new = own_tokens(rows)
    old = list(b_vocab["tokens"])
    clash = [t for t in new if t in old]
    if clash:
        raise ValueError(f"own outputs already in the sign list: {clash}")
    doc = dict(b_vocab)
    doc["tokens"] = old + new
    doc["n_tokens"] = len(doc["tokens"])
    doc["note"] = (str(b_vocab.get("note", "")) + " Stage D (Addendum 15, D.2): the w34: outputs are appended at the "
                   "end; every older token keeps its index.").strip()
    counts = dict(b_vocab.get("counts", {}))
    for t in new:
        counts[t] = {"dict": 0, "hfad": 0}
    doc["counts"] = counts
    kinds = dict(b_vocab.get("tokens_by_word_table_kind", {}))
    kinds["w34_own"] = len(new)
    doc["tokens_by_word_table_kind"] = kinds
    doc["stage_d"] = {"base_vocab_file": "b_vocab.json", "base_vocab_sha256": b_vocab_sha256,
                      "n_base_tokens": len(old), "w34_tokens": new,
                      "shared_tokens": sorted({r["token"] for r in rows if r["source_set"] == SRC_W34
                                               and r["kind"] == "shared"}),
                      "w34_clips_per_token": w34_counts or {}}
    return doc


def check_d_vocab(d_tokens: Sequence[str], b_tokens: Sequence[str]) -> list[str]:
    bad = []
    if list(d_tokens[:len(b_tokens)]) != list(b_tokens):
        bad.append("d_vocab.json does not start with the stage-C sign list in the same order (old indices changed)")
    extra = list(d_tokens[len(b_tokens):])
    if any(not t.startswith(W34_PREFIX) for t in extra):
        bad.append(f"d_vocab.json adds tokens that are not w34: outputs: {[t for t in extra if not t.startswith(W34_PREFIX)][:5]}")
    if len(set(d_tokens)) != len(d_tokens):
        bad.append("d_vocab.json holds a token twice")
    return bad


# ------------------------------------------------------------------ D.3 test signers
def person_of_file(name: str) -> str:
    """'Person_012_sample_03.npz' -> 'Person_012'."""
    return name.split("_sample")[0]


def split_signers(persons: Iterable[str], seed: int = SIGNER_SEED, n_test: int = N_TEST_SIGNERS,
                  always: str = ALWAYS_TRAINING) -> dict:
    """D.3: `always` is a training signer; the others sorted by name, shuffled with default_rng(seed)
    (Generator.permutation of the sorted list); the first n_test are the test signers."""
    ps = sorted(set(persons))
    if always not in ps:
        raise ValueError(f"{always} is not among the persons")
    others = [p for p in ps if p != always]
    shuffled = [others[i] for i in np.random.default_rng(seed).permutation(len(others))]
    test = shuffled[:n_test]
    return {"seed": seed, "always_training": always, "others_sorted": others, "shuffled": shuffled,
            "test": test, "training": sorted([always] + shuffled[n_test:])}


def signer_id(person: str) -> str:
    """The pack's signer column for a W34 person."""
    return f"w34_{person}"


def read_signers(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ the extra pack
def w34_key(word: str, stem: str) -> str:
    return f"w34/{word}/{stem}"


def wlpsl_key(word: str, stem: str) -> str:
    return f"wlpsl/{word}/{stem}"


def extra_rows(cols: dict) -> list[dict]:
    """The extra pack's per-clip columns as dicts (key, source, signer, lemma, group, flags, segment_ok)."""
    out = []
    for i, k in enumerate(cols["key"]):
        out.append({"key": str(k), "source": str(cols["source"][i]), "signer": str(cols["signer"][i]),
                    "lemma": str(cols["lemma"][i]), "group": str(cols["group"][i]), "flags": str(cols["flags"][i]),
                    "segment_ok": int(cols["segment_ok"][i])})
    return out


def flag_names(flags: str) -> set[str]:
    return {f.split(":")[0] for f in str(flags).split(";") if f}


def check_extra_pack(rows: list[dict], signers: dict, words: list[dict]) -> list[str]:
    """Reasons to refuse a run (exit 2): a W34 row whose test / training flag disagrees with d_signers.json, a
    signer in neither list, a W34 token that is not the one of d_words.csv, a WLPSL row without its test-only flag."""
    bad = []
    test = {signer_id(p) for p in signers["test"]}
    train = {signer_id(p) for p in signers["training"]}
    tok = w34_token_of(words)
    wtok = wlpsl_token_of(words)
    for r in rows:
        fl = flag_names(r["flags"])
        if r["source"] == SRC_W34:
            word = r["group"].split(":", 1)[1]
            if r["signer"] in test:
                want = FLAG_TEST
            elif r["signer"] in train:
                want = FLAG_TRAIN
            else:
                bad.append(f"extra pack: {r['key']} has signer {r['signer']} in neither list of d_signers.json")
                continue
            if want not in fl or ({FLAG_TEST, FLAG_TRAIN} - {want}) & fl:
                bad.append(f"extra pack: {r['key']} is not flagged {want} (flags {r['flags']})")
            if tok.get(word) != r["lemma"]:
                bad.append(f"extra pack: {r['key']} has token {r['lemma']!r}, d_words.csv says {tok.get(word)!r}")
        elif r["source"] == SRC_WLPSL:
            word = r["group"].split(":", 1)[1]
            if FLAG_WLPSL not in fl:
                bad.append(f"extra pack: WLPSL clip {r['key']} is not flagged {FLAG_WLPSL}")
            if r["lemma"] != wtok.get(word, ""):
                bad.append(f"extra pack: {r['key']} has token {r['lemma']!r}, d_words.csv says {wtok.get(word, '')!r}")
        else:
            bad.append(f"extra pack: {r['key']} of unknown source {r['source']!r}")
    return bad


def extra_forbidden(rows: list[dict], signers: dict) -> dict[str, str]:
    """clip key -> reason, for every extra-pack clip a training run must never load: every clip of a test signer
    (by the signer column AND by the flag) and every WLPSL clip."""
    test = {signer_id(p) for p in signers["test"]}
    why = {}
    for r in rows:
        if r["source"] == SRC_WLPSL:
            why[r["key"]] = "WLPSL clip (test 8 only, never trained)"
        elif r["signer"] in test or FLAG_TEST in flag_names(r["flags"]):
            why[r["key"]] = f"W34 test signer {r['signer']} (test 7 / test 9)"
        elif r["source"] != SRC_W34:
            why[r["key"]] = "unknown source"
    return why


# ------------------------------------------------------------------ WLPSL never trained (D.1, item 2)
def wlpsl_findings(stage_b_cols: dict, wlpsl_sha: set[str], text_files: Iterable[str | Path]) -> list[str]:
    """Signs that an earlier stage trained on a WLPSL clip: a stage-B pack row whose key, source, path or group
    names WLPSL, or whose source file has the SHA-256 of a WLPSL point file of the extra pack; or a list / pieces /
    index file that names WLPSL. [] = none found."""
    out = []
    for name in ("key", "source", "src_path", "group", "signer"):
        if name not in stage_b_cols:
            continue
        hits = [str(v) for v in stage_b_cols[name] if "wlpsl" in str(v).lower()]
        if hits:
            out.append(f"stage-B pack column {name}: {len(hits)} values name WLPSL (e.g. {hits[0]})")
    if "src_sha256" in stage_b_cols:
        same = sorted({str(v) for v in stage_b_cols["src_sha256"]} & set(wlpsl_sha))
        if same:
            out.append(f"stage-B pack: {len(same)} source files have the SHA-256 of a WLPSL point file")
    for p in text_files:
        p = Path(p)
        if p.exists():
            with open(p, encoding="utf-8", errors="replace") as f:
                if any("wlpsl" in line.lower() for line in f):
                    out.append(f"{p.name} names WLPSL")
    return out
