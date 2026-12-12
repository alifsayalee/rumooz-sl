"""
Finds a dictionary sign for everyday English words the dictionary has no sign for, using WordNet
("cash" -> MONEY, "purchase" -> BUY, "huge" -> BIG, "payment" -> PAY). Offline, no API key.

    pip install nltk wordfreq            (once)
    python -c "import nltk; nltk.download('wordnet')"      (once)
    python backend/tools/build_wordnet_synonyms.py           -> shared/sign_synonyms_wordnet.json
    cd frontend && node scripts/build_sign_keys.ts --rebuild -> frontend/src/player/signSynonyms.json + review CSV

Which words: the 40,000 most common English words (wordfreq), common enough to be said (Zipf >= 3.0,
about 1 in a million words), that the app cannot sign today (checked with the app's own lookup).

How a word gets a sign, strongest first. Only the word's MAIN meaning is used (WordNet's most frequent
sense of its most frequent part of speech), and a sign is only chosen through that sign label's own main
meaning, with the same part of speech and a WordNet topic that fits the sign's dictionary category
(so "a lot" never becomes the herb MINT):
  1 synonym      same WordNet meaning               purchase -> BUY, automobile -> CAR
  2 similar      a specific adjective -> its head  enormous -> BIG, damp -> WET
  3 verb form    action noun -> its verb            payment -> PAY, decision -> DECIDE
  4 definition   the definition starts with a sign label that is close in WordNet's tree
                                                    cash ("money in the form of bills or coins") -> MONEY
  5 broader      a more general sign (one or two levels up). NOT used automatically: listed for review.
Tiers 1-4 are used automatically ("auto": true); tier 5 only when a person approves it in the review CSV.
Words a person marked wrong (shared/sign_synonyms_manual.json "remove") are never used.
"""
import json
import os
import re
import subprocess
import sys
from collections import Counter, OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

TOP_N, MIN_ZIPF = 40000, 3.0
OUT = config.SHARED_DIR / "sign_synonyms_wordnet.json"
WORK = config.DATA_DIR / "sign_keys_cache"
POS = {"Verbs": "v", "Adjectives": "a", "Adverbs": "r"}
GENERAL = {"Nouns - General", "Verbs", "Adjectives", "Adverbs"}
# labels too general to stand in for another word
GENERIC = set("thing object entity matter act action activity state condition event person people group part whole unit "
              "kind type way time place area attribute property quality relation abstraction organism being artifact "
              "device structure substance material communication message content idea concept information trait quantity "
              "status practice species light can race database gathering bone arms decoration situation job mortal who "
              "be make change travel take give get have do cause express move exist go come let set keep hold use work run "
              "turn bring show try feel think say tell know see look want need seem become begin start end".split())
# short words are usually abbreviations or names; only these are trusted
SHORT_OK = set("kg cm mm ml mg km lb hr yr doc vet lab mic sis ref pic mom dad kid bro gym tv ac".split())


def load_wordnet():
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
        return wn
    except LookupError:
        sys.exit('WordNet data missing - run:  python -c "import nltk; nltk.download(\'wordnet\')"')


def main():
    from wordfreq import top_n_list, zipf_frequency
    wn = load_wordnet()
    P = lambda s: "a" if s.pos() == "s" else s.pos()  # noqa: E731
    lab = lambda name: name.replace("_", " ").lower()  # noqa: E731

    WORK.mkdir(parents=True, exist_ok=True)
    words = [w for w in top_n_list("en", TOP_N) if w.isascii() and w.isalpha() and zipf_frequency(w, "en") >= MIN_ZIPF
             and (len(w) > 3 or w in SHORT_OK)]
    (WORK / "wordnet_words.txt").write_text("\n".join(words), encoding="utf-8")
    fe = Path(os.environ.get("PSL_FRONTEND_DIR", config.ROOT / "frontend"))
    subprocess.run(["node", "--no-warnings", "--import", "./tests/register.mjs", "scripts/synonym_inputs.ts",
                    str(WORK / "wordnet_words.txt"), str(WORK / "wordnet_inputs.json")], cwd=fe, check=True, shell=False)
    inp = json.loads((WORK / "wordnet_inputs.json").read_text(encoding="utf-8"))
    labels = inp["labels"]                       # phrase -> [sign id, category rank, category]

    # WordNet topics (lexnames) that each dictionary category actually uses, from its own labels
    seen = {}
    for ph, (g, _r, cat) in labels.items():
        ss = [s for s in wn.synsets(ph.replace(" ", "_")) if P(s) == POS.get(cat, "n")]
        if ss:
            seen.setdefault(cat, Counter())[ss[0].lexname()] += 1
    topics = {c: {l for l, n in co.items() if n / sum(co.values()) >= 0.08 or n >= 5} for c, co in seen.items()}

    def first_sense(phrase, pos):
        ss = [s for s in wn.synsets(phrase.replace(" ", "_")) if P(s) == pos]
        return ss[0] if ss else None

    def sign_for(phrase, via, max_rank=3):
        """sign id when `phrase` is a sign label whose MAIN meaning is the WordNet meaning `via`"""
        t = labels.get(phrase)
        if not t or phrase in GENERIC:
            return None
        g, rank, cat = t
        if rank > max_rank or P(via) != POS.get(cat, "n") or first_sense(phrase, P(via)) != via:
            return None
        if cat not in GENERAL and via.lexname() not in topics.get(cat, set()):
            return None
        return g

    def main_senses(w):
        """the word's most frequent part of speech: its first sense, plus the second if it is ever used"""
        by = OrderedDict()
        for s in wn.synsets(w):
            if any(l.name().lower() == w for l in s.lemmas()):
                by.setdefault(P(s), []).append(s)
        if not by:
            return []
        weight = lambda p: sum(l.count() for s in by[p] for l in s.lemmas() if l.name().lower() == w) + 0.01 * len(by[p])  # noqa: E731
        ss = by[max(by, key=weight)]
        out = [ss[0]]
        if len(ss) > 1 and sum(l.count() for l in ss[1].lemmas() if l.name().lower() == w) > 0:
            out.append(ss[1])
        return out

    def close(S, T):
        for path in S.hypernym_paths():
            if T in path[-4:-1]:
                return True
        return any(L.min_depth() >= 5 and S.shortest_path_distance(L) <= 3 and T.shortest_path_distance(L) <= 2
                   for L in S.lowest_common_hypernyms(T))

    NOMINAL = re.compile(r"(ment|tion|sion|ance|ence|al|age|ure|ery)$")

    def candidates(w):
        found = []
        for k, s in enumerate(main_senses(w)):
            for l in s.lemmas():
                ph = lab(l.name())
                if ph != w and (g := sign_for(ph, s, 4)):
                    found.append((k, 1, g, ph, "synonym"))
            if k:
                continue                                         # the other tiers: main sense only
            if s.pos() == "s":
                for t in s.similar_tos():
                    for l in t.lemmas():
                        if (g := sign_for(lab(l.name()), t)):
                            found.append((k, 2, g, lab(l.name()), "similar"))
            if P(s) == "n" and NOMINAL.search(w):
                for l in s.lemmas():
                    if l.name().lower() == w:
                        for d in l.derivationally_related_forms():
                            if d.synset().pos() == "v" and (g := sign_for(lab(d.name()), d.synset())):
                                found.append((k, 3, g, lab(d.name()), "verb form"))
            if P(s) == "n":
                d = re.sub(r"\(.*?\)", "", s.definition()).lower().strip()
                d = re.sub(r"^((a|an|the|any|some|one|of|to)\s+)+", "", d)
                toks = re.findall(r"[a-z]+", d)
                for n in (2, 1):
                    ph = " ".join(toks[:n])
                    if len(toks) >= n and ph != w and ph in labels:
                        fs = first_sense(ph, "n")
                        if fs and close(s, fs) and (g := sign_for(ph, fs)):
                            found.append((k, 4, g, ph, "definition"))
                            break
            ups = list(s.hypernyms()) + ([hh for h in s.hypernyms() for hh in h.hypernyms()] if P(s) == "n" else [])
            for h in ups:
                if P(s) == "n" and h.min_depth() < 5:
                    continue
                for l in h.lemmas():
                    ph = lab(l.name())
                    if (g := sign_for(ph, h, 2)):
                        found.append((k, 5, g, ph, "broader"))
        return found

    items = {}
    for w in inp["uncovered"]:
        c = sorted(candidates(w), key=lambda x: (x[0], x[1]))
        if c:
            _k, tier, g, ph, rel = c[0]
            items[w] = {"sign": g, "via": ph, "relation": rel, "auto": tier <= 4}
    OUT.write_text(json.dumps({
        "_about": "Made by backend/tools/build_wordnet_synonyms.py from WordNet 3.x - do not edit; correct it in "
                  "shared/sign_synonyms_manual.json (add / remove). auto=false entries are suggestions for review only.",
        "words_checked": len(inp["uncovered"]), "items": dict(sorted(items.items()))}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    by = Counter(v["relation"] for v in items.values())
    print(f"{len(words)} common words, {len(inp['uncovered'])} without a sign; WordNet found one for {len(items)}: "
          + ", ".join(f"{n} {r}" for r, n in by.most_common()) + f"\n-> {OUT}")


if __name__ == "__main__":
    main()
