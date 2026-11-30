r"""Keyword guesses for the 225 real psl.org.pk sentences (we only have their English text).

    .venv\Scripts\python -I scripts\psl_sent\sent_keywords.py

Writes data/manifests/fesf_sentence_keywords.csv, one row per sentence:
    word_id, english, content_lemmas, n_content_lemmas, hfad_lemmas, n_with_hfad_sign, all_have_hfad_sign,
    no_sign_words, ambiguous_words, method
and results/psl_sent/fesf_sentence_keywords_README.md.

THIS IS AN AUTOMATIC GUESS, NOT A TRANSCRIPTION of what the signer does: the English words of each sentence
are mapped to the lemma of a sign we hold (inflected English to the base word: "eaten" -> eat). Only content
words are kept (nouns, verbs, adjectives, question words, pronouns, negation, numbers). Order = English order.
These 225 sentences are TEST material: they must never be used as training sentences.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sent_common as sc  # noqa: E402
import sent_vocab as sv  # noqa: E402

ROOT = sc.ROOT

SKIP = set("""a an the to of in on at for from with by than during into as or and but if so because then there is am are was
    were be been being do does did will would shall can could may might must should let lets us please it its off up down out
    that s t ll m re ve d o any some all very too also just only already here""".split())
# kept although short: pronouns, question words, negation
IRREGULAR = {"eaten": "eat", "ate": "eat", "went": "go", "gone": "go", "studied": "study", "came": "come", "saw": "see",
             "seen": "see", "has": "have", "had": "have", "children": "child", "kids": "child", "feet": "foot", "people": "people",
             "bearing": "bear", "born": "born", "taking": "take", "took": "take", "using": "use", "dining": "eat", "meeting": "meet",
             "staying": "stay", "renting": "hire rent", "wearing": "wear", "receiving": "receive", "facing": "face", "suffering": "suffer",
             "supporting": "help", "forgot": "forget", "expenses": "expense", "larger": "big", "smaller": "small", "younger": "young",
             "glasses": "glasses", "nails": "nail", "debts": "debt", "assets": "asset", "kids ": "child", "movies": "movie",
             "sixty": "60", "thousand": "one thousand", "3": "three", "2": "two", "1": "one", "an hour": "hour", "blocks": "block",
             "talking": "talk", "smoking": "smoking", "learning": "learn", "studying": "study", "worked": "work", "started": "start",
             "improved": "improve", "delayed": "delay", "asked": "ask", "allowed": "allow", "moisturized": "moisturize",
             "itchy": "itching", "eid": "eid", "non": "no", "does": "do", "sick": "sick", "later": "later", "feeling": "feel",
             "earning": "earn", "comes": "come", "lives": "live", "times": "time", "months": "month", "socks": "socks",
             "questions": "question", "hands": "hand", "laboratories": "laboratory", "tests": "test", "studies": "study"}
PRONOUN = {"i": "i", "me": "me", "my": "mine@pronouns", "mine": "mine@pronouns", "you": "you", "your": "you", "we": "we", "our": "our",
           "he": "that", "she": "that", "him": "that", "his": "that", "her": "that", "they": "that", "them": "them", "this": "this",
           "not": "not", "no": "not", "don": "not", "doesn": "not", "can't": "not", "who": "who", "whom": "whom", "whose": "whose",
           "anyone": "everybody", "somebody": "somebody", "something": "something", "more": "more", "how": "how", "what": "what",
           "when": "when", "where": "where", "why": "why", "which": "which", "yes": "yes"}


def forms(tok: str) -> list[str]:
    out = [tok]
    if tok in IRREGULAR:
        out.append(IRREGULAR[tok])
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("d", ""), ("ly", ""),
                     ("er", ""), ("est", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            base = tok[: -len(suf)] + rep
            out.append(base)
            if len(base) > 3 and base[-1] == base[-2]:
                out.append(base[:-1])
    return out


def main() -> int:
    vocab = sv.load_vocab(ROOT)
    by_base: dict[str, list[str]] = {}
    for key in vocab.entries:
        by_base.setdefault(key.split("@")[0], []).append(key)

    def pick(base: str, verbish: bool):
        keys = by_base.get(base)
        if not keys:
            return None, False
        if base in keys:
            return base, len(keys) > 1
        pref = ["verbs"] if verbish else ["pronouns", "numbers", "adjectives", "nouns-general"]
        for p in pref:
            for k in keys:
                if k.endswith("@" + p):
                    return k, True
        return sorted(keys)[0], True

    rows_out = []
    with open(ROOT / "data" / "manifests" / "psl_full_index.csv", encoding="utf-8", newline="") as f:
        sentences = [r for r in csv.DictReader(f) if r["category_slug"] == "sentences"]
    n2 = n_hfad_ok = tot_signed = tot_hfad = 0
    for r in sentences:
        toks = sc.english_tokens(r["english_label"])
        lemmas, hfad, nosign, amb = [], [], [], []
        i = 0
        while i < len(toks):
            hit = None
            for n in (4, 3, 2):                                     # longest dictionary phrase first
                if i + n <= len(toks):
                    phrase = " ".join(toks[i:i + n])
                    k, a = pick(phrase, False)
                    if k is not None and len(toks) > n:              # not the sentence itself
                        hit = (k, a, n, phrase)
                        break
            if hit is None:
                t = toks[i]
                nxt = toks[i + 1] if i + 1 < len(toks) else ""
                nxt2 = toks[i + 2] if i + 2 < len(toks) else ""
                if t in ("have", "has", "had"):
                    # auxiliary ("have you eaten", "has already improved", "have to buy"): not a content word
                    aux = nxt in ("been", "already", "to") or nxt.endswith(("ed", "en")) or i == 0 or \
                        (nxt == "you" and (nxt2 == "been" or nxt2.endswith(("ed", "en"))))
                    if aux:
                        i += 1
                        continue
                if t in PRONOUN:
                    key = PRONOUN[t]
                    hit = (key if key in vocab.entries else None, False, 1, t)
                elif t in SKIP:
                    i += 1
                    continue
                else:
                    k = None
                    a = False
                    for cand in forms(t):
                        k, a = pick(cand, cand != t and t.endswith(("ing", "ed", "en")))
                        if k is not None:
                            break
                    hit = (k, a, 1, t)
            key, a, n, text = hit
            if key is None:
                if text not in nosign:
                    nosign.append(text)
            else:
                lem = vocab.lemma(key)
                lemmas.append(lem)
                if vocab.entries[key]["hfad"]:
                    hfad.append(lem)
                if a:
                    amb.append(f"{text}->{lem}")
            i += n
        if len(toks) == 1 and not lemmas:
            # a one-word entry that the vocabulary does not use as a word
            pass
        all_hfad = int(bool(lemmas) and len(hfad) == len(lemmas))
        n2 += len(lemmas) >= 2
        n_hfad_ok += (len(lemmas) >= 2 and all_hfad)
        tot_signed += len(lemmas)
        tot_hfad += len(hfad)
        rows_out.append([r["word_id"], r["english_label"], "; ".join(lemmas), len(lemmas), "; ".join(hfad), len(hfad), all_hfad,
                         "; ".join(nosign), "; ".join(amb), "automatic_guess_not_a_transcription"])
    out = ROOT / "data" / "manifests" / "fesf_sentence_keywords.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word_id", "english", "content_lemmas", "n_content_lemmas", "hfad_lemmas", "n_with_hfad_sign", "all_have_hfad_sign",
                    "no_sign_words", "ambiguous_words", "method"])
        w.writerows(rows_out)
    summary = {"sentences": len(rows_out), "with_at_least_2_content_lemmas": n2,
               "with_at_least_2_content_lemmas_all_with_an_hfad_sign": n_hfad_ok, "content_lemmas_with_a_sign_total": tot_signed,
               "of_these_with_an_hfad_sign": tot_hfad, "sentences_with_a_word_without_sign": sum(1 for x in rows_out if x[7]),
               "distinct_words_without_sign": len({wd for x in rows_out for wd in x[7].split("; ") if wd}),
               "vocabulary_mode": vocab.mode}
    res = ROOT / "results" / "psl_sent"
    res.mkdir(parents=True, exist_ok=True)
    with open(res / "fesf_sentence_keywords_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    with open(res / "fesf_sentence_keywords_README.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("# fesf_sentence_keywords.csv: what it is\n\n"
                "File: `data/manifests/fesf_sentence_keywords.csv`, made by `scripts/psl_sent/sent_keywords.py`.\n\n"
                "**An automatic guess, NOT a transcription.** For each of the 225 real psl.org.pk sentences we only have the "
                "English text. The script maps the English content words (nouns, verbs, adjectives, question words, pronouns, "
                "negation, numbers) to the lemma of a sign we hold, in English word order. Nobody has watched the videos to "
                "check which signs the signer makes, in which order, or whether a word is signed at all.\n\n"
                "**Test material only.** These sentences must never be used as training sentences.\n\n"
                "Columns:\n\n"
                "- `content_lemmas`: the guessed lemmas, separated by `; ` (the same lemma names as the sentence files)\n"
                "- `hfad_lemmas`: those of them that also have an HFAD sign (so the HFAD-only model could know them)\n"
                "- `all_have_hfad_sign`: 1 when every guessed lemma has an HFAD sign\n"
                "- `no_sign_words`: English content words for which no sign was found in the vocabulary\n"
                "- `ambiguous_words`: words whose spelling has several dictionary entries (the first fitting one was taken)\n\n"
                "Known weak points: English function words are dropped by a fixed list; `have` is kept only when it looks like "
                "the main verb; `he / she / his / her / they` are mapped to the HFAD sign `that`; `my` to the possessive sign; "
                "`your` to `you`; word senses are not checked (for example `left`, `right`, `fine`).\n\n"
                "Counts of this run:\n\n" + "\n".join(f"- {k}: {v}" for k, v in summary.items()) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
