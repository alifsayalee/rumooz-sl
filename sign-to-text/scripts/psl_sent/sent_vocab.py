r"""Vocabulary loader for the PSL sentence writer (scripts/psl_sent/sentences.py). Standard library only.

Two ways to get the vocabulary; `load_vocab` picks the first that works and says which one it used:

1. data/manifests/psl_word_table.csv (made by build_word_table.py, the DATA side) when it exists and
   `prefer_table` is true: its lemmas and signer counts are used for every word that can be linked.
2. Otherwise ("own" mode) the vocabulary is built here from
     data/manifests/psl_full_index.csv                    the psl.org.pk dictionary (one signer per word)
     data/manifests/hfad_index.csv                        the HFAD signs
     data/raw/slt_parallel_texts/pk-dictionary-mapping.json   English words of each HFAD sign
     configs/match_table_psl_hfad_signspeak.csv           which dictionary word is the same word as an HFAD sign

INTERNAL KEYS. The hand-written word classes in sent_lexicon.py name words by an internal KEY:
  * a dictionary word: its `norm_label` ("wash clothes", "aunt khala"); when the same norm_label is used in
    several categories with different meanings the key is "label@category" ("orange@fruits", "orange@colors");
  * an HFAD sign that the match table calls the same word as a dictionary word: the dictionary word's key;
  * any other HFAD sign: a key from HFAD_ALIAS below (function words and Urdu verb forms) or the cleaned gloss.
Each key has an OUTPUT LEMMA (what is written to the sentence file). In "own" mode the output lemma is the
key without its "@category" part. In word-table mode it is the table's lemma for that sign.

Signer counts in "own" mode (as agreed): dictionary only = 1, HFAD only = 3, both = 4.

NOT in the vocabulary: the 225 `sentences` rows of the dictionary (they are the test set), single letters
(english-alphabet, alphabet-urdu, the HFAD letter signs), brand names (brand-names, burger-king, kfc),
famous people (the category, plus the two HFAD signs for Allama Iqbal and Quaid-e-Azam), and the 13 HFAD
sentence clips.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EXCLUDED_CATEGORIES = {"sentences", "english-alphabet", "alphabet-urdu", "brand-names", "burger-king", "kfc",
                       "famous-people"}
HFAD_EXCLUDED_GLOSSES = {"allama-iqbal", "quaid-e-azam"}

# HFAD glosses that get a hand-chosen key. The Urdu forms of one word (tha / thi / thy, ka / ki / ky ...) keep
# their own keys, as in the word table: the writer picks the form by Urdu agreement where it can.
HFAD_ALIAS = {
    "i(me)": "i", "me": "me", "that": "that", "it": "it", "is": "is", "am": "am", "are": "are",
    "tha": "tha", "thi": "thi", "thy": "thy",
    "ga(will)": "ga", "gi": "gi", "gy": "gy",
    "ka": "ka", "of(ki)": "ki", "of(ky)": "ky",
    "apna(zati)": "apna", "apni": "apni", "apny": "apny",
    "tmhara": "tmhara", "tmhari": "tmhari", "tmhary": "tmhary",
    "aaei(came)": "aaei", "aaey": "aaey", "aaia(came)": "aaia",
    "gia": "gia", "gei": "gei", "gey": "gey",
    "dekhi": "dekhi", "dikha": "dikha",
    "does(krta)": "krta", "does(krti)": "krti",
    "has(chuka)": "chuka", "has(chuki)": "chuki", "chuky(have)": "chuky",
    "rha(-ing-auxiliary-verb)": "rha", "rhi(-ing-auxiliary-verb)": "rhi", "rhin(-ing-auxiliary-verb)": "rhin",
    "rho(-ing-auxiliary-verb)": "rho", "rhy(-ing-auxiliary-verb)": "rhy",
    "kesa": "how", "kesi": "how", "kesy": "how",
    "not": "not", "what": "what", "who": "who", "when": "when", "whom": "whom",
    "welcome(reception)": "welcome",
    # number signs: the match table does not link them to the number words; we do (same word, plainly)
    "1": "one", "4": "four@numbers", "5": "five", "6": "six@numbers", "7": "seven", "8": "eight", "9": "nine",
    "1000": "one thousand", "10000": "ten thousand", "100000": "lakh", "10000000": "crore",
    "papa": "papa", "liy(for)": "for",
}


def clean_gloss(gloss: str) -> str:
    """"free(at-liberty)" -> "free"; "day-after-tomorrow" -> "day after tomorrow"."""
    g = re.sub(r"\(.*?\)", "", gloss).replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", g).strip().lower()


class Vocab:
    """key -> entry {"lemma", "signers", "cats" (set of dictionary category slugs, "hfad" for HFAD signs),
    "word_ids", "hfad"}; plus `mode` ("own" or "word_table") and `notes` (list of strings for the report)."""

    def __init__(self) -> None:
        self.entries: dict[str, dict] = {}
        self.gloss_key: dict[str, str] = {}      # HFAD gloss -> internal key
        self.single_word_test_entries: list[str] = []
        self.mode = "own"
        self.notes: list[str] = []
        self.source_files: list[str] = []

    def __contains__(self, key: str) -> bool:
        return key in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, key: str, cat: str = "", word_id: str = "", hfad: str = "") -> dict:
        e = self.entries.setdefault(key, {"lemma": key.split("@")[0], "signers": 0, "cats": set(),
                                          "word_ids": [], "hfad": []})
        if cat:
            e["cats"].add(cat)
        if word_id and word_id not in e["word_ids"]:
            e["word_ids"].append(word_id)
        if hfad and hfad not in e["hfad"]:
            e["hfad"].append(hfad)
            e["cats"].add("hfad")
        return e

    def lemma(self, key: str) -> str:
        return self.entries[key]["lemma"]

    def signers(self, key: str) -> int:
        return self.entries[key]["signers"]

    def keys_in_category(self, cat: str) -> list[str]:
        return sorted(k for k, e in self.entries.items() if cat in e["cats"])

    def lemma_set(self) -> set[str]:
        return {e["lemma"] for e in self.entries.values()}

    def lemma_signers(self) -> dict[str, int]:
        """Output lemma -> signer count (the largest over the keys that share the lemma)."""
        out: dict[str, int] = {}
        for e in self.entries.values():
            out[e["lemma"]] = max(out.get(e["lemma"], 0), e["signers"])
        return out


def read_dictionary(root: Path = ROOT) -> list[dict]:
    with open(root / "data" / "manifests" / "psl_full_index.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def dictionary_keys(rows: list[dict]) -> dict[str, str]:
    """word_id -> internal key. A norm_label used in more than one category gets "@category"."""
    cats_of: dict[str, set[str]] = {}
    for r in rows:
        cats_of.setdefault(r["norm_label"], set()).add(r["category_slug"])
    out = {}
    for r in rows:
        lab = r["norm_label"]
        usable = {c for c in cats_of[lab] if c not in EXCLUDED_CATEGORIES}
        forced = (lab, r["category_slug"]) in FORCE_SENSE_KEY
        out[r["word_id"]] = f"{lab}@{r['category_slug']}" if (len(usable) > 1 or forced) else lab
    return out


# Dictionary rows that share a spelling with a function word but mean something else: "who" in
# health-medical-care is the World Health Organization, "mine" in military is the explosive. The match table
# links the HFAD question word / possessive to them; we do not follow it for these two rows.
FORCE_SENSE_KEY = {("who", "health-medical-care"), ("mine", "military")}
BLOCKED_STRONG_KEYS = {"who@health-medical-care", "mine@military", "turkey@birds", "march@verbs"}
# HFAD glosses whose bracket names the sense: follow the match table only to that sense
GLOSS_SENSE_KEY = {"orange(color)": "orange@colors", "orange(fruit)": "orange@fruits"}


def read_hfad(root: Path = ROOT) -> tuple[list[str], dict[str, list[str]], set[str]]:
    """(glosses that are word signs, gloss -> English words, glosses left out as letters / sentences / people)."""
    with open(root / "data" / "manifests" / "hfad_index.csv", encoding="utf-8", newline="") as f:
        glosses = [r["gloss"] for r in csv.DictReader(f)]
    with open(root / "data" / "raw" / "slt_parallel_texts" / "pk-dictionary-mapping.json", encoding="utf-8") as f:
        blocks = json.load(f)
    english: dict[str, list[str]] = {}
    for blk in blocks:
        for m in blk.get("mapping", []):
            lab = m.get("label")
            if isinstance(lab, str) and "_" in lab:
                en = m.get("token", {}).get("en", [])
                english[lab.split("_", 1)[1]] = [str(x) for x in en if isinstance(x, str)]
    words, left_out = [], set()
    for g in glosses:
        en = english.get(g)
        if en is None:                                   # the 13 sentence clips are not in the dictionary mapping
            left_out.add(g)
        elif "handed-letter" in g or g in HFAD_EXCLUDED_GLOSSES:
            left_out.add(g)
        elif en and all(len(t) <= 2 and not t.isascii() for t in en):   # an Urdu letter: no English word at all
            left_out.add(g)
        else:
            words.append(g)
    return words, english, left_out


def read_match_table(root: Path = ROOT) -> dict[str, list[str]]:
    """HFAD gloss -> dictionary word_ids that the match table calls the same word (strong column)."""
    out: dict[str, list[str]] = {}
    with open(root / "configs" / "match_table_psl_hfad_signspeak.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for lab in (r.get("hfad776_strong_label") or "").split(";"):
                lab = lab.strip()
                if lab:
                    out.setdefault(lab.split("_", 1)[1] if lab.startswith("pk-hfad-") else lab, []).append(r["word_id"])
    return out


def build_own_vocab(root: Path = ROOT) -> Vocab:
    v = Vocab()
    v.mode = "own"
    v.source_files = ["data/manifests/psl_full_index.csv", "data/manifests/hfad_index.csv",
                      "data/raw/slt_parallel_texts/pk-dictionary-mapping.json",
                      "configs/match_table_psl_hfad_signspeak.csv"]
    rows = read_dictionary(root)
    key_of = dictionary_keys(rows)
    by_id = {r["word_id"]: r for r in rows}
    for r in rows:
        if r["category_slug"] in EXCLUDED_CATEGORIES:
            continue
        e = v.add(key_of[r["word_id"]], cat=r["category_slug"], word_id=r["word_id"])
        e["signers"] = 1
    words, english, _left = read_hfad(root)
    strong = read_match_table(root)
    n_strong = n_alias = n_plain = n_clash = 0
    for g in words:
        targets = [w for w in strong.get(g, []) if w in by_id and by_id[w]["category_slug"] not in EXCLUDED_CATEGORIES
                   and key_of[w] not in BLOCKED_STRONG_KEYS
                   and (g not in GLOSS_SENSE_KEY or key_of[w] == GLOSS_SENSE_KEY[g])]
        if targets:
            for w in targets:
                e = v.add(key_of[w], hfad=g)
                e["signers"] = 4
            n_strong += 1
            continue
        key = HFAD_ALIAS.get(g)
        if key is None:
            key = clean_gloss(g)
            if key in v.entries and "hfad" not in v.entries[key]["cats"]:
                # same spelling as a dictionary word, but the match table does not call them the same word
                key = key + "@hfad"
                n_clash += 1
            n_plain += 1
        else:
            n_alias += 1
        e = v.add(key, hfad=g)
        e["signers"] = 4 if e["word_ids"] else 3
    for key, e in v.entries.items():
        for g in e["hfad"]:
            v.gloss_key.setdefault(g, key)
    v.notes.append(f"own vocabulary: {len(v)} keys; HFAD word signs {len(words)} "
                   f"(strong match {n_strong}, hand alias {n_alias}, own key {n_plain}, of these "
                   f"{n_clash} spelled like an unmatched dictionary word and kept apart as 'word@hfad')")
    return v


# ---------------------------------------------------------------------------------------------- word table
def load_word_table(path: Path, root: Path = ROOT, single_word_sentence_entries: bool = True) -> Vocab:
    """Vocabulary with the DATA side's lemmas and signer counts.

    The table has one row per sign with at least `sign_id`, `lemma` and `n_signers_total`. Every row is
    linked back to an internal key of the "own" vocabulary: by the dictionary word_id or the HFAD gloss found
    in the row (columns `word_id` / `hfad_gloss` / `source_id` when present, else parsed from `sign_id`).
    Keys that cannot be linked keep their "own" lemma and signer count and are listed in `notes`."""
    own = build_own_vocab(root)
    by_word_id: dict[str, str] = {}
    by_gloss: dict[str, str] = {}
    for key, e in own.entries.items():
        for w in e["word_ids"]:
            by_word_id[w] = key
        for g in e["hfad"]:
            by_gloss[g] = key
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "lemma" not in rows[0]:
        raise ValueError("word table has no 'lemma' column")
    linked: dict[str, dict] = {}
    for r in rows:
        ids = [r.get(c, "") or "" for c in ("word_id", "hfad_gloss", "source_id", "sign_id", "psl_word_id", "gloss")]
        key = None
        for s in ids:
            s = s.strip()
            if not s:
                continue
            tail = s.split(":", 1)[1] if ":" in s else s
            tail2 = tail.split("_", 1)[1] if tail.startswith("pk-hfad-") and "_" in tail else tail
            for cand in (s, tail, tail2):
                if cand in by_word_id and not key:
                    key = by_word_id[cand]
                if cand in by_gloss and not key:
                    key = by_gloss[cand]
            if key:
                break
        if not key:
            continue
        lemma = (r.get("lemma") or "").strip()
        if not lemma:
            continue
        try:
            n = int(float(r.get("n_signers_total") or 0))
        except ValueError:
            n = 0
        cur = linked.get(key)
        # a key may link to several rows (dictionary sign and HFAD signs); prefer the dictionary row's lemma
        is_dict = any((r.get(c, "") or "").strip() in by_word_id for c in ("word_id", "source_id")) or \
            any(t in by_word_id for t in [(r.get("sign_id", "") or "").split(":", 1)[-1]])
        if cur is None or (is_dict and not cur["is_dict"]):
            linked[key] = {"lemma": lemma, "n": max(n, cur["n"] if cur else 0), "is_dict": is_dict}
        else:
            cur["n"] = max(cur["n"], n)
    v = Vocab()
    v.mode = "word_table"
    v.source_files = [str(path.relative_to(root)).replace("\\", "/")] + own.source_files
    missing = 0
    for key, e in own.entries.items():
        ne = dict(e)
        if key in linked:
            ne["lemma"] = linked[key]["lemma"]
            if linked[key]["n"] > 0:
                ne["signers"] = linked[key]["n"]
        else:
            missing += 1
        v.entries[key] = ne
    v.gloss_key = dict(own.gloss_key)
    v.notes = own.notes + [f"word table {path.name}: {len(rows)} rows; {len(linked)} of {len(own)} internal keys "
                           f"linked to a table lemma, {missing} kept their own lemma and signer count"]
    # The table calls some one-word entries of the dictionary's `sentences` category words (kind = word,
    # test_only = 0: where, why, yes, please, hello ...). They are taken over as words unless switched off.
    extra = []
    if single_word_sentence_entries:
        have = {e["lemma"] for e in v.entries.values()}
        for r in rows:
            if r.get("category_slug") == "sentences" and r.get("kind") == "word" and r.get("test_only") == "0":
                lemma = (r.get("lemma") or "").strip()
                key = (r.get("norm_label") or lemma).strip()
                if not lemma or lemma in have or key in v.entries:
                    continue
                try:
                    n = int(float(r.get("n_signers_total") or 1))
                except ValueError:
                    n = 1
                v.entries[key] = {"lemma": lemma, "signers": n, "cats": {"sentences-single-word"},
                                  "word_ids": [r["sign_id"].split(":", 1)[-1]], "hfad": []}
                have.add(lemma)
                extra.append(key)
    v.single_word_test_entries = sorted(extra)
    v.notes.append(f"one-word `sentences` entries used as words (word table says kind = word): {len(extra)}: "
                   + ", ".join(sorted(extra)))
    if len(linked) < 0.5 * len(own):
        raise ValueError(f"word table links only {len(linked)} of {len(own)} keys: schema not understood")
    return v


def load_vocab(root: Path = ROOT, prefer_table: bool = True, single_word_sentence_entries: bool = True) -> Vocab:
    path = root / "data" / "manifests" / "psl_word_table.csv"
    if prefer_table and path.exists():
        try:
            return load_word_table(path, root, single_word_sentence_entries)
        except (ValueError, KeyError, OSError) as exc:
            v = build_own_vocab(root)
            v.notes.append(f"psl_word_table.csv exists but could not be used ({exc}); own vocabulary used instead")
            return v
    return build_own_vocab(root)
