r"""Build data/manifests/psl_word_table.csv: ONE ROW PER SIGN ENTRY of the two PSL dictionaries.

    .venv\Scripts\python -I scripts\psl_sent\build_word_table.py

Inputs (read only): data/manifests/psl_full_index.csv (psl.org.pk, 6,516 entries),
data/manifests/psl_dictionary_index.csv (Urdu / Roman Urdu of the 100 downloaded words),
data/manifests/hfad_index.csv (788 HFAD entries), data/raw/slt_parallel_texts/pk-dictionary-mapping.json
and pk-sentence-mapping.json (parsed as JSON only), configs/match_table_psl_hfad_signspeak.csv,
configs/hassan_test_pairs.csv. Point-file folders are only LISTED (to fill n_signers_with_points).
Re-runnable: it overwrites its own output only.

Columns
  sign_id            psl:<word_id> or hfad:<gloss>
  source             psl_dictionary | hfad
  lemma              the join key: one lemma = one meaning. EMPTY for kind = sentence (a sentence is never a lemma).
  lemma_base         label without bracket part, lower case (psl_data_common.split_label)
  sense              the bracket part ("taste" of "bitter (taste)")
  english            the original label; for HFAD the English word list of the mapping file joined by " | "
  urdu, urdu_source  psl_dictionary_index (100 words) | hfad_mapping | hfad_mapping_via_strong_match
  roman_urdu         psl_dictionary_index only
  category_slug      psl.org.pk category; "hfad" for HFAD entries
  kind               word | letter | number | sentence | name-or-brand | other
  pos, pos_source    noun verb adjective adverb pronoun preposition question number other;
                     source = category (the category says it) | label (the label says it: digits, "(verb)",
                     "?") | guess | not_applicable (sentences). HFAD rows that took a dictionary lemma copy
                     that word's pos and pos_source.
  n_words            words in lemma_base
  n_signers_total    how many different people sign this LEMMA: dictionary 1, hfad_m1 1, person205 1,
                     person255 1, hassan 1 (only where configs/hassan_test_pairs.csv has a STRONG pair)
  signers            their ids
  n_signers_with_points / signers_with_points   the same, counting only signers whose point file exists NOW
  lemma_rule         how the lemma was chosen (see below)
  strong_match       dictionary row: the HFAD signs of the strong column; HFAD row: the dictionary sign whose
                     lemma it took (empty if it kept its own)
  strong_candidates  HFAD row: every dictionary sign that names it in the strong column
  weak_synonym_of    dictionary row: HFAD sign(s) of the weak column (near synonym only, NEVER merged)
  components         HFAD: component glosses given by the mapping files (compound signs, sentences)
  test_only          1 for kind = sentence (test material, never a word for stitching)
  flags              ";"-joined remarks
  norm_label, page_url   copied from psl_full_index.csv

KIND (first rule that fits)
  dictionary: category "sentences" and 2 or more words -> sentence; category "sentences" and 1 word -> word
  (flag sentences_category_single_word: "who?", "please", "yes" ... are single signs); english-alphabet,
  alphabet-urdu -> letter; numbers -> number; brand-names, famous-people, and islamic-signs labels that
  start with hazrat / prophet / amma -> name-or-brand; everything else -> word (place names keep kind word
  and get the flag place_name).
  HFAD: label listed in pk-sentence-mapping.json -> sentence; gloss of digits only -> number; gloss ending
  in "-letter)" or whose English list is a single Urdu character -> letter; a row that took a dictionary
  lemma copies that word's kind; hazrat-*, allama-iqbal, quaid-e-azam -> name-or-brand; else word.

LEMMA
  dictionary: lemma_base if no other dictionary word has the same lemma_base. Otherwise (homonyms are
  NOT merged): rows with a sense -> "base (sense)"; the one row without a sense -> the plain base; several
  rows without a sense -> "base [category]"; still equal -> " #<word_id>" appended.
  lemma_rule = unique | dup_sense | dup_plain | dup_category | dup_id | none (sentence).
  HFAD: candidates = dictionary words that name the gloss in the strong column, minus (a) sentences and
  (b) letter / non-letter mismatches ("Seen" the Urdu letter is not the sign "dekhi" = saw).
    one candidate            -> its lemma                                 (strong_single)
    several candidates       -> score each: 2 if its lemma_base equals the gloss, 1 if it is one of the
                                English words of the mapping; then +1 if the sense / category shares a word
                                with the bracket part of the gloss ("country" ~ countries-continents) or
                                with a multi-word gloss ("paternal-grandfather" ~ "grandfather (paternal)").
                                A single best score wins                 (strong_auto)
                                else the hand-made choice in MANUAL_CHOICE (strong_manual)
                                else it keeps its own gloss               (own_ambiguous)
    no candidate             -> its own cleaned gloss                     (own_no_match / own_rejected)
  An unmatched HFAD NUMBER (gloss of digits) joins the one dictionary entry of the numbers category whose
  label is the same number or one of the English words of the mapping ("1" -> "One")   (number_join, flagged
  joined_by_text_not_by_match_table: the match table has no row for these).
  An own gloss without sense that equals the lemma of exactly one dictionary word joins it by text
  (text_join, flagged; no case in the current data); an own gloss whose base is already used otherwise
  gets "base (sense)" or "base [hfad]" so that two meanings never share a lemma.
  POS of an HFAD row with its own lemma: digits -> number, letter -> other, "(noun)" / "(verb)" in the gloss
  -> that (label); otherwise a guess: (1) the gloss or the FIRST English word of the mapping is in a small
  word list (question words, pronouns, prepositions, verb forms such as came / went / does); (2) the gloss
  ends like a noun (-ness, -ment, -ion, -ity, -ance ...) -> noun; (3) the gloss or the first English word is
  also a dictionary word that sits in a part-of-speech category (adjectives, adverbs, verbs, pronouns,
  prepositions, nouns-general) -> that pos; (4) at least two of the other English words of the mapping are
  such dictionary words and all agree -> that pos; (5) else noun. These guesses are rough: check before use.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import psl_data_common as C  # noqa: E402

OUT = ROOT / "data" / "manifests" / "psl_word_table.csv"
HFAD_PREFIX = "pk-hfad-1_"

CAT_POS = {"adjectives": "adjective", "adverbs": "adverb", "verbs": "verb", "pronouns": "pronoun",
           "prepositions": "preposition", "numbers": "number", "nouns-general": "noun"}
QUESTION = {"what", "who", "whom", "whose", "when", "where", "why", "how", "which"}
TIME_ADVERB = {"always", "again", "later", "after", "tomorrow", "today", "yesterday", "tonight", "now", "here",
               "there", "never", "often"}
PRONOUN = {"i", "me", "we", "us", "you", "it", "that", "this", "he", "she", "they", "them", "my", "mine", "your",
           "yours", "our", "ours", "own", "his", "her", "their"}
PREPOSITION = {"in", "at", "on", "to", "from", "with", "of", "for", "until", "near", "before"}
VERB_FORM = {"came", "come", "go", "went", "gone", "has", "had", "have", "was", "were", "is", "are", "am", "do",
             "does", "did", "see", "saw", "seen", "look", "looked", "watch", "will", "ing", "show", "showed"}
NOUN_SUFFIX = ("ness", "ment", "tion", "sion", "ion", "ity", "ty", "ance", "ence", "ship", "dom", "ism", "ery")
NAME_CATS = {"brand-names", "famous-people"}
PLACE_CATS = {"countries-continents", "pakistan-places"}
LETTER_CATS = {"english-alphabet", "alphabet-urdu"}
HFAD_NAMES = {"allama-iqbal", "quaid-e-azam"}

# Hand-made choices for HFAD glosses whose strong candidates tie. Read from the LABELS only (no video was
# watched). Every one is listed in results/psl_sent/word_table_report.md.
MANUAL_CHOICE = {
    "patient(sick)": "6017",   # patient (hospital), not the adjective "patient"
    "march(month)": "1169",    # March (calendar-time), not the verb
    "examination": "1288",     # English list says exam / test -> classroom, not the medical examination
    "khalh": "1596",           # aunt (khala)
    "phuphi": "1597",          # aunt (phuppi)
    "chcha": "1739",           # uncle (chacha)
    "mamon": "1740",           # uncle (maamoo)
    "who": "4391",             # who? (question word), not WHO the organisation
    "mera": "4106", "meri": "4106", "mery": "4106",   # mine (pronoun), not mine (military)
    "gujranwala": "3802",      # the plain entry, not "Gujranwala (Punjab)"
    "kesa": "4324", "kesi": "4324", "kesy": "4324",   # how? (slug how-question)
}

COLUMNS = ["sign_id", "source", "lemma", "lemma_base", "sense", "english", "urdu", "urdu_source", "roman_urdu",
           "category_slug", "kind", "pos", "pos_source", "n_words", "n_signers_total", "signers",
           "n_signers_with_points", "signers_with_points", "lemma_rule", "strong_match", "strong_candidates",
           "weak_synonym_of", "components", "test_only", "flags", "norm_label", "page_url"]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ascii_only(s: str) -> str:
    return s.encode("ascii", "replace").decode()


def has_non_ascii(s: str) -> bool:
    return any(ord(c) > 127 for c in s)


def dict_kind(category: str, base: str) -> str:
    if category == "sentences":
        return "sentence" if C.n_words(base) >= 2 else "word"
    if category in LETTER_CATS:
        return "letter"
    if category == "numbers":
        return "number"
    if category in NAME_CATS:
        return "name-or-brand"
    if category == "islamic-signs" and base.split()[:1] and base.split()[0] in ("hazrat", "prophet", "amma"):
        return "name-or-brand"
    if not base:
        return "other"
    return "word"


def dict_pos(category: str, kind: str, base: str, sense: str, label: str) -> tuple[str, str]:
    if kind == "sentence":
        return "other", "not_applicable"
    if kind == "letter":
        return "other", "category"
    if kind == "number":
        return "number", "category"
    sense_tok = set(C.tokens(sense))
    if category in CAT_POS:
        if base in ("pronoun", "prepositions"):  # the category's own title, listed as an entry
            return "noun", "guess"
        return CAT_POS[category], "category"
    if "verb" in sense_tok:
        return "verb", "label"
    if "noun" in sense_tok:
        return "noun", "label"
    if base in QUESTION:
        return "question", ("label" if "?" in label else "guess")
    if category == "sentences":
        return "other", "guess"
    if C.is_digits(base):
        return "number", "label"
    if base in TIME_ADVERB:
        return "adverb", "guess"
    return "noun", "guess"


def main() -> None:
    full = read_csv(ROOT / "data" / "manifests" / "psl_full_index.csv")
    idx100 = {r["word_id"]: r for r in read_csv(ROOT / "data" / "manifests" / "psl_dictionary_index.csv")}
    hfad = read_csv(ROOT / "data" / "manifests" / "hfad_index.csv")
    match = read_csv(ROOT / "configs" / "match_table_psl_hfad_signspeak.csv")
    hassan = read_csv(ROOT / "configs" / "hassan_test_pairs.csv")
    with open(ROOT / "data" / "raw" / "slt_parallel_texts" / "pk-dictionary-mapping.json", encoding="utf-8") as f:
        dmap = json.load(f)
    with open(ROOT / "data" / "raw" / "slt_parallel_texts" / "pk-sentence-mapping.json", encoding="utf-8") as f:
        smap = json.load(f)
    tok: dict[str, dict] = {}
    comp: dict[str, list[str]] = {}
    for block in dmap:
        for e in block.get("mapping", []):
            if isinstance(e, dict) and isinstance(e.get("label"), str):
                tok[e["label"]] = e.get("token", {}) or {}
                if e.get("components"):
                    comp[e["label"]] = [str(x) for x in e["components"]]
    sentences: dict[str, dict] = {}
    for block in smap:
        for e in block.get("mapping", []):
            if isinstance(e, dict) and isinstance(e.get("label"), str):
                sentences[e["label"]] = e

    # ---------------------------------------------------------------- dictionary rows
    rows: list[dict] = []
    by_wid: dict[str, dict] = {}
    for r in full:
        base, sense = C.split_label(r["english_label"])
        kind = dict_kind(r["category_slug"], base)
        pos, pos_src = dict_pos(r["category_slug"], kind, base, sense, r["english_label"])
        flags = []
        if C.n_words(base) > 1 and kind != "sentence":
            flags.append("multiword")
        if "/" in base:
            flags.append("slash")
        if sense:
            flags.append("bracket")
        if r["category_slug"] == "sentences" and kind == "word":
            flags.append("sentences_category_single_word")
        if r["category_slug"] in PLACE_CATS:
            flags.append("place_name")
        i100 = idx100.get(r["word_id"], {})
        row = {"sign_id": "psl:" + r["word_id"], "source": "psl_dictionary", "lemma": "", "lemma_base": base,
               "sense": sense, "english": r["english_label"], "urdu": i100.get("gloss_urdu", "").strip(),
               "urdu_source": "psl_dictionary_index" if i100.get("gloss_urdu", "").strip() else "",
               "roman_urdu": i100.get("gloss_roman", "").strip(), "category_slug": r["category_slug"], "kind": kind,
               "pos": pos, "pos_source": pos_src, "n_words": C.n_words(base), "lemma_rule": "none",
               "strong_match": "", "strong_candidates": "", "weak_synonym_of": "", "components": "",
               "test_only": "1" if kind == "sentence" else "0", "flags": flags, "norm_label": r["norm_label"],
               "page_url": r["page_url"], "_wid": r["word_id"], "_signers": {"psl_dict"}}
        rows.append(row)
        by_wid[r["word_id"]] = row
    lemma_rows = [r for r in rows if r["kind"] != "sentence"]
    lem = C.resolve_duplicates([{"id": r["_wid"], "base": r["lemma_base"], "sense": r["sense"],
                                 "category": r["category_slug"]} for r in lemma_rows])
    base_count = Counter(r["lemma_base"] for r in lemma_rows)
    for r in lemma_rows:
        r["lemma"] = lem[r["_wid"]]
        if base_count[r["lemma_base"]] == 1:
            r["lemma_rule"] = "unique"
        else:
            r["flags"].append("dup_label")
            if r["lemma"].endswith("#" + r["_wid"]):
                r["lemma_rule"] = "dup_id"
            elif r["lemma"] == r["lemma_base"]:
                r["lemma_rule"] = "dup_plain"
            elif r["sense"]:
                r["lemma_rule"] = "dup_sense"
            else:
                r["lemma_rule"] = "dup_category"
    dict_lemma_owner: dict[str, list[dict]] = defaultdict(list)
    for r in lemma_rows:
        dict_lemma_owner[r["lemma"]].append(r)
    dict_bases = set(base_count)
    pos_by_base: dict[str, set] = defaultdict(set)
    for r in lemma_rows:
        if r["pos_source"] == "category" and r["kind"] == "word":
            pos_by_base[r["lemma_base"]].add(r["pos"])

    # ---------------------------------------------------------------- match table
    cand: dict[str, list[str]] = defaultdict(list)   # hfad gloss -> dictionary word_ids (strong)
    n_strong_rows = n_weak_rows = 0
    foreign_labels = []
    for m in match:
        row = by_wid.get(m["word_id"])
        if row is None:
            continue
        strong = [x for x in m["hfad776_strong_label"].split(";") if x]
        weak = [x for x in m["hfad776_weak_synonym_label"].split(";") if x]
        n_strong_rows += bool(strong)
        n_weak_rows += bool(weak)
        ids = []
        for lab in strong:
            if lab.startswith(HFAD_PREFIX):
                ids.append("hfad:" + lab[len(HFAD_PREFIX):])
                cand[lab[len(HFAD_PREFIX):]].append(m["word_id"])
            else:
                ids.append(lab)
                foreign_labels.append(lab)
                row["flags"].append("strong_label_not_in_hfad1")
        row["strong_match"] = ";".join(ids)
        row["weak_synonym_of"] = ";".join("hfad:" + x[len(HFAD_PREFIX):] if x.startswith(HFAD_PREFIX) else x
                                          for x in weak)

    # ---------------------------------------------------------------- HFAD rows
    hfad_rows: list[dict] = []
    choice_log: list[dict] = []
    for h in sorted(hfad, key=lambda x: x["gloss"]):
        gloss = h["gloss"]
        label = HFAD_PREFIX + gloss
        base, sense = C.split_hfad_gloss(gloss)
        t = tok.get(label, {})
        en = [str(x) for x in t.get("en", [])] if isinstance(t.get("en", []), list) else []
        ur = [str(x) for x in t.get("ur", [])] if isinstance(t.get("ur", []), list) else []
        en_bases = [C.split_label(x)[0] for x in en]
        is_sentence = label in sentences
        is_number = C.is_digits(base) and not sense
        is_letter = gloss.endswith("-letter)") or (bool(en) and all(len(x) == 1 and has_non_ascii(x) for x in en))
        flags = []
        row = {"sign_id": "hfad:" + gloss, "source": "hfad", "lemma": "", "lemma_base": base, "sense": sense,
               "english": " | ".join(en) if en else gloss, "urdu": " | ".join(x for x in ur if has_non_ascii(x)),
               "urdu_source": "hfad_mapping" if any(has_non_ascii(x) for x in ur) else "", "roman_urdu": "",
               "category_slug": "hfad", "kind": "word", "pos": "noun", "pos_source": "guess",
               "n_words": C.n_words(base), "lemma_rule": "none", "strong_match": "", "strong_candidates": "",
               "weak_synonym_of": "", "components": "", "test_only": "0", "flags": flags, "norm_label": "",
               "page_url": "", "_gloss": gloss, "_signers": {"hfad_m1", "person205", "person255"},
               "_en_bases": en_bases, "_taken": None}
        hfad_rows.append(row)
        if is_sentence:
            e = sentences[label]
            g = e.get("gloss", {}) if isinstance(e.get("gloss", {}), dict) else {}
            tr = e.get("translation", {}) if isinstance(e.get("translation", {}), dict) else {}
            row.update(kind="sentence", pos="other", pos_source="not_applicable", test_only="1",
                       english=" | ".join(str(x) for x in tr.get("en", []) or g.get("en", [])) or gloss,
                       urdu=" | ".join(str(x) for x in g.get("ur", [])),
                       roman_urdu=" | ".join(str(x) for x in g.get("latn-ur", [])),
                       components=" ".join(str(x)[len(HFAD_PREFIX):] if str(x).startswith(HFAD_PREFIX) else str(x)
                                           for x in (e.get("components") or [])))
            row["urdu_source"] = "hfad_sentence_mapping" if row["urdu"] else ""
            if cand.get(gloss):
                flags.append("sentence_named_in_strong_column")
            row["strong_candidates"] = ";".join("psl:" + w for w in cand.get(gloss, []))
            continue
        if label in comp:
            row["components"] = " ".join(x[len(HFAD_PREFIX):] if x.startswith(HFAD_PREFIX) else x for x in comp[label])
            flags.append("compound")
        if label not in tok:
            flags.append("not_in_mapping_file")
        own_kind = "number" if is_number else "letter" if is_letter else \
            "name-or-brand" if (gloss.startswith("hazrat-") or gloss in HFAD_NAMES) else "word"
        all_c = cand.get(gloss, [])
        row["strong_candidates"] = ";".join("psl:" + w for w in all_c)
        ok_c, rejected = [], []
        for w in all_c:
            d = by_wid[w]
            if d["kind"] == "sentence" or (d["kind"] == "letter") != is_letter:
                rejected.append(w)
            else:
                ok_c.append(w)
        chosen, rule = None, "own_no_match"
        if len(ok_c) == 1:
            chosen, rule = ok_c[0], "strong_single"
        elif len(ok_c) > 1:
            sense_tok = C.tokens(sense) + (C.tokens(base) if C.n_words(base) > 1 else [])
            scored = []
            for w in ok_c:
                d = by_wid[w]
                a = 2 if d["lemma_base"] == base else 1 if d["lemma_base"] in en_bases else 0
                other = C.tokens(d["sense"]) + C.tokens(d["category_slug"])
                b = 1 if any(C.prefix_match(x, y) for x in sense_tok for y in other) else 0
                scored.append(((a, b), w))
            best = max(s for s, _ in scored)
            top = [w for s, w in scored if s == best]
            if len(top) == 1:
                chosen, rule = top[0], "strong_auto"
            elif gloss in MANUAL_CHOICE and MANUAL_CHOICE[gloss] in ok_c:
                chosen, rule = MANUAL_CHOICE[gloss], "strong_manual"
            else:
                rule = "own_ambiguous"
        elif rejected:
            rule = "own_rejected"
        if rejected:
            flags.append("candidate_rejected_kind_mismatch")
        if len(all_c) > 1:
            choice_log.append({"gloss": gloss, "candidates": all_c, "rejected": rejected, "chosen": chosen, "rule": rule})
        row["lemma_rule"] = rule
        if chosen:
            d = by_wid[chosen]
            row.update(lemma=d["lemma"], strong_match=d["sign_id"], pos=d["pos"], pos_source=d["pos_source"])
            row["kind"] = own_kind if own_kind in ("number", "letter") else d["kind"]
            row["_taken"] = d
        else:
            row["kind"] = own_kind

    # own lemmas of HFAD rows that took no dictionary lemma
    own = [r for r in hfad_rows if r["kind"] != "sentence" and r["_taken"] is None]
    own_base_count = Counter(r["lemma_base"] for r in own)
    used = set(dict_lemma_owner)
    dict_numbers: dict[str, list[dict]] = defaultdict(list)
    for d in lemma_rows:
        if d["kind"] == "number":
            dict_numbers[d["lemma_base"]].append(d)
    for r in own:
        base, sense = r["lemma_base"], r["sense"]
        clash_dict = base in dict_bases
        clash_own = own_base_count[base] > 1
        if r["kind"] == "number" and r["lemma_rule"] == "own_no_match":
            hits = {d["sign_id"]: d for b in [base] + r["_en_bases"] for d in dict_numbers.get(b, [])}
            if len(hits) == 1:
                d = next(iter(hits.values()))
                r.update(lemma=d["lemma"], lemma_rule="number_join", pos=d["pos"], pos_source=d["pos_source"])
                r["flags"].append("joined_by_text_not_by_match_table")
                r["_taken"] = d
                continue
        if not sense and not clash_own and base in dict_lemma_owner and len(dict_lemma_owner[base]) == 1 \
                and r["lemma_rule"] == "own_no_match" and (dict_lemma_owner[base][0]["kind"] == "letter") == (r["kind"] == "letter"):
            d = dict_lemma_owner[base][0]
            r.update(lemma=d["lemma"], lemma_rule="text_join", pos=d["pos"], pos_source=d["pos_source"])
            if r["kind"] == "word":
                r["kind"] = d["kind"]
            r["flags"].append("joined_by_text_not_by_match_table")
            r["_taken"] = d
            continue
        if not clash_dict and not clash_own:
            lemma = base
        elif sense:
            lemma = f"{base} ({sense})"
        else:
            lemma = f"{base} [hfad]"
        if clash_dict:
            r["flags"].append("same_base_as_dictionary_word")
        while lemma in used:
            lemma += " [hfad]"
        r["lemma"] = lemma
    seen_own = Counter(r["lemma"] for r in own if r["_taken"] is None)
    for r in own:
        if r["_taken"] is None and seen_own[r["lemma"]] > 1:
            r["lemma"] = f"{r['lemma']} #{r['_gloss']}"
    # pos guess for HFAD rows with an own lemma
    for r in own:
        if r["_taken"] is not None:
            continue
        sense_tok = set(C.tokens(r["sense"]))
        if r["kind"] == "number":
            r["pos"], r["pos_source"] = "number", "label"
        elif r["kind"] == "letter":
            r["pos"], r["pos_source"] = "other", "label"
        elif "verb" in sense_tok:
            r["pos"], r["pos_source"] = "verb", "label"
        elif "noun" in sense_tok:
            r["pos"], r["pos_source"] = "noun", "label"
        else:
            guess = None
            head = [r["lemma_base"]] + r["_en_bases"][:1]  # the gloss, then the first English word
            for b in head:
                if b in QUESTION:
                    guess = "question"
                elif b in PRONOUN:
                    guess = "pronoun"
                elif b in PREPOSITION:
                    guess = "preposition"
                elif b in VERB_FORM:
                    guess = "verb"
                if guess:
                    break
            if not guess and r["lemma_base"].endswith(NOUN_SUFFIX):
                guess = "noun"
            if not guess:
                for b in head:
                    if len(pos_by_base.get(b, ())) == 1:
                        guess = next(iter(pos_by_base[b]))
                        break
            if not guess:
                votes = [next(iter(pos_by_base[b])) for b in dict.fromkeys(r["_en_bases"])
                         if len(pos_by_base.get(b, ())) == 1]
                if len(votes) >= 2 and len(set(votes)) == 1:
                    guess = votes[0]
            r["pos"], r["pos_source"] = guess or "noun", "guess"

    # Urdu for dictionary rows through a strong match
    for r in hfad_rows:
        d = r["_taken"]
        if d is not None and r["lemma_rule"].startswith("strong") and not d["urdu"] and r["urdu"]:
            d["urdu"], d["urdu_source"] = r["urdu"], "hfad_mapping_via_strong_match"

    # ---------------------------------------------------------------- signers per lemma
    all_rows = rows + hfad_rows
    lm_dir = ROOT / "data" / "landmarks"

    def stems(folder: Path) -> set[str]:
        return {f[:-4] for f in os.listdir(folder) if f.endswith(".npz")} if folder.is_dir() else set()

    have = {"hfad_m1": stems(lm_dir / "tasks_full" / "hfad_full"),
            "person205": stems(lm_dir / "hfad_rep_fixed" / "person205_front"),
            "person255": stems(lm_dir / "hfad_rep_fixed" / "person255_front"),
            "hassan": stems(lm_dir / "tasks" / "hassan")}
    dict_have = set()
    dict_dir = lm_dir / "tasks" / "psl_dictionary"
    if dict_dir.is_dir():
        for sub in os.listdir(dict_dir):
            if (dict_dir / sub).is_dir():
                dict_have |= {s.split("-", 1)[0] for s in stems(dict_dir / sub)}
    for r in rows:
        r["_points"] = {"psl_dict"} if r["_wid"] in dict_have else set()
    for r in hfad_rows:
        r["_points"] = {s for s in ("hfad_m1", "person205", "person255") if HFAD_PREFIX + r["_gloss"] in have[s]}
    n_hassan = Counter()
    for p in hassan:
        d = by_wid.get(p["word_id"])
        if d is None:
            continue
        if p["match_quality"] == "strong":
            d["_signers"].add("hassan")
            if p["seg_id"] in have["hassan"]:
                d["_points"].add("hassan")
            n_hassan["strong"] += 1
        else:
            d["flags"].append("hassan_weak_pair_not_counted")
            n_hassan["weak"] += 1
    by_lemma_s: dict[str, set] = defaultdict(set)
    by_lemma_p: dict[str, set] = defaultdict(set)
    for r in all_rows:
        key = r["lemma"] or ("\0" + r["sign_id"])
        by_lemma_s[key] |= r["_signers"]
        by_lemma_p[key] |= r["_points"]
    order = ["psl_dict", "hfad_m1", "person205", "person255", "hassan"]
    for r in all_rows:
        key = r["lemma"] or ("\0" + r["sign_id"])
        s, p = by_lemma_s[key], by_lemma_p[key]
        r["n_signers_total"], r["signers"] = len(s), ";".join(x for x in order if x in s)
        r["n_signers_with_points"], r["signers_with_points"] = len(p), ";".join(x for x in order if x in p)
        r["flags"] = ";".join(dict.fromkeys(r["flags"]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    os.replace(tmp, OUT)
    log_path = ROOT / "results" / "psl_sent" / "word_table_strong_choices.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for c in choice_log:
        c["candidate_labels"] = [f"psl:{w} {by_wid[w]['english']} [{by_wid[w]['category_slug']}]" for w in c["candidates"]]
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({"multi_candidate_glosses": choice_log, "strong_labels_outside_hfad1": foreign_labels,
                   "match_rows_with_strong": n_strong_rows, "match_rows_with_weak": n_weak_rows,
                   "hassan_pairs": dict(n_hassan),
                   "point_files_found": {k: len(v) for k, v in have.items()} | {"psl_dict": len(dict_have)}},
                  f, ensure_ascii=False, indent=1)

    # ---------------------------------------------------------------- console summary (ASCII only)
    print("wrote", OUT.relative_to(ROOT), "rows", len(all_rows), "(dictionary", len(rows), "+ hfad", len(hfad_rows), ")")
    print("kind:", dict(Counter((r["source"], r["kind"]) for r in all_rows)))
    print("lemma_rule:", dict(Counter((r["source"], r["lemma_rule"]) for r in all_rows)))
    lemmas = {r["lemma"]: r["n_signers_total"] for r in all_rows if r["lemma"]}
    print("distinct lemmas", len(lemmas), "by n_signers_total", dict(sorted(Counter(lemmas.values()).items())))
    lp = {r["lemma"]: r["n_signers_with_points"] for r in all_rows if r["lemma"]}
    print("by n_signers_with_points", dict(sorted(Counter(lp.values()).items())))
    print("HFAD sentences:", sum(1 for r in hfad_rows if r["kind"] == "sentence"),
          "with components:", sum(1 for r in hfad_rows if r["kind"] == "sentence" and r["components"]))
    print("point files found:", {k: len(v) for k, v in have.items()}, "psl_dict", len(dict_have))
    print("strong labels outside hfad-1:", foreign_labels)
    for c in choice_log:
        print("  multi", ascii_only(c["gloss"]), "->", c["rule"], c["chosen"], "|",
              ascii_only("; ".join(c["candidate_labels"])), "| rejected", c["rejected"])


if __name__ == "__main__":
    main()
