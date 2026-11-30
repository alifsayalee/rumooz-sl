r"""Shared pieces of the PSL sentence writers (sentences.py = all words, sentences_hfad.py = HFAD signs only).
Standard library only.

  Gen          seeded random choices; every choice also multiplies `space`, which gives a rough count of how
               many different sentences a template can make (Knuth's tree-size estimate: with uniform choices
               the mean of the product of the option counts along random paths = the number of paths)
  Bag          a weighted list of words
  BanList      the real test sentences (225 psl.org.pk sentences, HFAD sentences): nothing we write may equal one
  SentenceSink writes JSONL, drops repeats with a set of 8-byte hashes, counts everything for the stats file
  English      small helpers (a / an, plural, verb forms)
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Skip(Exception):
    """A template raises this when it cannot make a sentence with the current choices."""


# ---------------------------------------------------------------------------------------------- random choices
class Bag:
    def __init__(self, items: list, weights: list[float] | None = None) -> None:
        self.items = list(items)
        self.weights = [1.0] * len(self.items) if weights is None else [float(w) for w in weights]
        self.cum, tot = [], 0.0
        for w in self.weights:
            tot += w
            self.cum.append(tot)
        self.total = tot

    def __len__(self) -> int:
        return len(self.items)


class Gen:
    """All randomness of a writer goes through this object, so that a seed fixes the output."""

    def __init__(self, seed: int | str = 0) -> None:
        self.rng = random.Random(seed)
        self.uniform = False          # True while estimating capacity: every option equally likely
        self.space = 1.0
        self.classes: dict[str, Bag] = {}
        self.force: tuple[str, object] | None = None   # (class name, item) to put into the next pick of that class
        self.force_used = False
        self.picked: list[str] = []   # class names picked in this sentence (for coverage planning)

    def begin(self) -> None:
        self.space = 1.0
        self.force_used = False
        self.picked = []

    def choice(self, options: list, weights: list[float] | None = None):
        if weights is not None:
            keep = [i for i, w in enumerate(weights) if w > 0]
            if len(keep) < len(options):
                options = [options[i] for i in keep]
                weights = [weights[i] for i in keep]
        n = len(options)
        if n == 0:
            raise Skip
        self.space *= n
        if self.uniform or weights is None:
            return options[self.rng.randrange(n)]
        tot = sum(weights)
        r = self.rng.random() * tot
        acc = 0.0
        for o, w in zip(options, weights):
            acc += w
            if r < acc:
                return o
        return options[-1]

    def chance(self, p: float) -> bool:
        self.space *= 2
        return self.rng.random() < (0.5 if self.uniform else p)

    def pick(self, cls: str):
        bag = self.classes.get(cls)
        if bag is None or not bag.items:
            raise Skip
        self.picked.append(cls)
        self.space *= len(bag.items)
        if self.force is not None and not self.force_used and self.force[0] == cls:
            self.force_used = True
            return self.force[1]
        if self.uniform:
            return bag.items[self.rng.randrange(len(bag.items))]
        r = self.rng.random() * bag.total
        return bag.items[min(bisect.bisect_right(bag.cum, r), len(bag.items) - 1)]


# ---------------------------------------------------------------------------------------------- English helpers
VOWELS = "aeiou"
_IRR_3SG = {"be": "is", "have": "has", "do": "does", "go": "goes"}
_IRR_PAST = {
    "be": "was", "have": "had", "do": "did", "go": "went", "come": "came", "eat": "ate", "drink": "drank",
    "see": "saw", "give": "gave", "take": "took", "write": "wrote", "read": "read", "make": "made", "sell": "sold",
    "tell": "told", "say": "said", "speak": "spoke", "know": "knew", "understand": "understood",
    "forget": "forgot", "find": "found", "lose": "lost", "wear": "wore", "sleep": "slept", "run": "ran",
    "swim": "swam", "sing": "sang", "sit": "sat", "stand": "stood", "meet": "met", "send": "sent", "pay": "paid",
    "teach": "taught", "catch": "caught", "throw": "threw", "break": "broke", "draw": "drew", "drive": "drove",
    "ride": "rode", "fly": "flew", "win": "won", "feed": "fed", "fall": "fell", "feel": "felt", "get": "got",
    "wake": "woke", "begin": "began", "build": "built", "cut": "cut", "put": "put", "hurt": "hurt", "let": "let",
    "hide": "hid", "steal": "stole", "think": "thought", "hear": "heard", "keep": "kept", "leave": "left",
    "lend": "lent", "spend": "spent", "sweep": "swept", "tear": "tore", "bite": "bit", "blow": "blew",
    "dig": "dug", "hang": "hung", "lie": "lay", "shrink": "shrank", "bring": "brought", "buy": "bought",
    "become": "became", "grow": "grew", "forgive": "forgave", "kneel": "knelt", "seek": "sought",
    "shut": "shut", "bet": "bet", "bid": "bid", "burst": "burst", "deal": "dealt", "forbid": "forbade",
    "bleed": "bled", "swing": "swung", "stink": "stank", "choose": "chose", "rise": "rose", "fight": "fought",
    "hold": "held", "learn": "learned", "mean": "meant", "show": "showed", "sew": "sewed", "mow": "mowed",
    "overcome": "overcame", "withdraw": "withdrew", "light": "lit", "quit": "quit", "set": "set", "hit": "hit",
    "shake": "shook", "stick": "stuck", "strike": "struck", "weep": "wept", "dream": "dreamed",
    "travel": "travelled", "cancel": "cancelled", "prefer": "preferred", "submit": "submitted",
    "transfer": "transferred", "control": "controlled", "equip": "equipped", "panic": "panicked",
}
_DOUBLE = {"stop", "plan", "clap", "chat", "hug", "jog", "nod", "pat", "beg", "dip", "drip", "drop", "plug", "slip",
           "trap", "ban", "nag", "nip", "rob", "tip", "chop", "grab", "shop", "skip", "step", "wrap", "mop", "rub",
           "tap", "hop", "stir", "scrub", "knit", "pin", "sip", "swim", "run", "sit", "cut", "put", "dig", "win",
           "get", "set", "hit", "let", "shut", "bet", "bid", "begin", "forget", "quit", "travel", "cancel",
           "prefer", "submit", "transfer", "control", "equip"}


def a_an(word: str) -> str:
    w = word.strip()
    if not w:
        return w
    first = w.split()[0].lower()
    an = first[0] in VOWELS and not first.startswith(("uni", "use", "usb", "ups", "one", "eu", "ur")) \
        or first in {"hour", "honest", "mri", "x-ray", "fbi", "lcd", "sms", "ngo", "hiv"} or first.startswith("x-")
    return ("an " if an else "a ") + w


def plural(word: str, irregular: dict[str, str] | None = None) -> str:
    w = word.strip()
    if irregular and w in irregular:
        return irregular[w]
    head, _, last = w.rpartition(" ")
    if irregular and last in irregular:
        return (head + " " if head else "") + irregular[last]
    if last.endswith(("s", "x", "z", "ch", "sh")):
        p = last + "es"
    elif last.endswith("y") and len(last) > 1 and last[-2] not in VOWELS:
        p = last[:-1] + "ies"
    else:
        p = last + "s"
    return (head + " " if head else "") + p


def v3(base: str) -> str:
    """Third person singular of a verb phrase ("wash clothes" -> "washes clothes")."""
    first, sep, rest = base.partition(" ")
    if first in _IRR_3SG:
        f = _IRR_3SG[first]
    elif first.endswith(("s", "x", "z", "ch", "sh", "o")):
        f = first + "es"
    elif first.endswith("y") and len(first) > 1 and first[-2] not in VOWELS:
        f = first[:-1] + "ies"
    else:
        f = first + "s"
    return f + sep + rest


def vpast(base: str) -> str:
    first, sep, rest = base.partition(" ")
    if first in _IRR_PAST:
        f = _IRR_PAST[first]
    elif first.endswith("e"):
        f = first + "d"
    elif first.endswith("y") and len(first) > 1 and first[-2] not in VOWELS:
        f = first[:-1] + "ied"
    elif first in _DOUBLE:
        f = first + first[-1] + "ed"
    else:
        f = first + "ed"
    return f + sep + rest


def ving(base: str) -> str:
    first, sep, rest = base.partition(" ")
    if first in {"be", "see", "flee", "agree"}:
        f = first + "ing"
    elif first.endswith("ie"):
        f = first[:-2] + "ying"
    elif first.endswith("e") and len(first) > 2:
        f = first[:-1] + "ing"
    elif first in _DOUBLE:
        f = first + first[-1] + "ing"
    else:
        f = first + "ing"
    return f + sep + rest


def cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


# ---------------------------------------------------------------------------------------------- test sentences
_MERGE = {("don", "t"): ("do", "not"), ("i", "m"): ("i", "am"), ("i", "ll"): ("i", "will"),
          ("let", "s"): ("let", "us"), ("it", "s"): ("it", "is"), ("what", "s"): ("what", "is"),
          ("doesn", "t"): ("does", "not"), ("didn", "t"): ("did", "not"), ("can", "t"): ("can", "not"),
          ("isn", "t"): ("is", "not"), ("aren", "t"): ("are", "not"), ("won", "t"): ("will", "not"),
          ("we", "ll"): ("we", "will"), ("you", "re"): ("you", "are"), ("we", "re"): ("we", "are"),
          ("that", "s"): ("that", "is"), ("he", "s"): ("he", "is"), ("she", "s"): ("she", "is"),
          ("i", "ve"): ("i", "have"), ("cannot",): ("can", "not")}
_ARTICLES = {"a", "an", "the"}
_LIGHT = {"a", "an", "the", "is", "am", "are", "do", "does", "did", "to", "will", "be", "it", "please"}
_SYN = {"perhaps": "maybe", "ill": "sick", "unwell": "sick", "mom": "mother", "dad": "father", "home": "house",
        "hi": "hello", "exam": "examination", "test": "examination", "mathematics": "math", "maths": "math",
        "tv": "television", "shut": "close", "toilet": "washroom", "bathroom": "washroom", "movie": "film",
        "movies": "film", "kids": "children", "telephone": "phone", "e": "", "mail": "email"}


def english_tokens(text: str) -> list[str]:
    s = text.lower().replace("’", "'").replace("‘", "'")
    toks = [t for t in re.split(r"[^a-z0-9]+", s) if t]
    out: list[str] = []
    i = 0
    while i < len(toks):
        if toks[i] == "cannot":
            out += ["can", "not"]
            i += 1
        elif i + 1 < len(toks) and (toks[i], toks[i + 1]) in _MERGE:
            out += list(_MERGE[(toks[i], toks[i + 1])])
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


def norm_english(text: str) -> str:
    """Lower case, no punctuation, contractions spelled out, articles dropped."""
    return " ".join(t for t in english_tokens(text) if t not in _ARTICLES)


def word_bag(text: str) -> frozenset[str]:
    """The set of content words: catches a re-ordered or lightly re-worded copy of a test sentence."""
    bag = set()
    for t in english_tokens(text):
        t = _SYN.get(t, t)
        if t and t not in _LIGHT:
            bag.add(t)
    return frozenset(bag)


class BanList:
    """The real sentences. Read from the dictionary index and the two HFAD sentence files (JSON parsed as data)."""

    def __init__(self, root: Path = ROOT) -> None:
        self.rows: list[dict] = []
        with open(root / "data" / "manifests" / "psl_full_index.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["category_slug"] == "sentences":
                    self.rows.append({"source": "psl.org.pk", "id": r["word_id"], "english": r["english_label"],
                                      "english_all": [r["english_label"], r["norm_label"]], "signs": [],
                                      "gloss_en": ""})
        folder = root / "data" / "raw" / "slt_parallel_texts"
        for fname, src in (("pk-sentence-mapping.json", "hfad"), ("pk-synthetic-sentence-mapping.json", "hfad_synthetic")):
            with open(folder / fname, encoding="utf-8") as f:
                blocks = json.load(f)
            n = 0
            for blk in blocks if isinstance(blocks, list) else []:
                for m in blk.get("mapping", []) if isinstance(blk, dict) else []:
                    n += 1
                    comps = [str(c).split("_", 1)[1] if "_" in str(c) else str(c) for c in m.get("components", [])]
                    en = [str(x) for x in m.get("translation", {}).get("en", [])]
                    gl = [str(x) for x in m.get("gloss", {}).get("en", [])]
                    self.rows.append({"source": src, "id": str(m.get("label") or f"{src}_{n}"),
                                      "english": en[0] if en else (gl[0] if gl else ""),
                                      "english_all": en + gl, "signs": comps, "gloss_en": gl[0] if gl else ""})
        self.english = set()
        self.bags = set()
        for r in self.rows:
            for e in r["english_all"]:
                n_e = norm_english(e)
                if n_e:
                    self.english.add(n_e)
                b = word_bag(e)
                if len(b) >= 2:
                    self.bags.add(b)
        self.gloss_seqs = {tuple(r["signs"]) for r in self.rows if r["signs"]}
        self.token_seqs: set[tuple[str, ...]] = set(self.gloss_seqs)   # writers add their own lemma versions
        self.hfad_sentence_labels = {r["id"].split("_", 1)[1] if r["id"].startswith("pk-hfad-") else r["id"]
                                     for r in self.rows if r["source"] == "hfad"}

    def add_token_seq(self, seq: tuple[str, ...]) -> None:
        self.token_seqs.add(tuple(seq))

    def check(self, english: str, tokens: list[str]) -> str:
        """"" when the sentence is allowed, else the reason it is banned."""
        if tuple(tokens) in self.token_seqs:
            return "same_signs"
        if norm_english(english) in self.english:
            return "same_english"
        b = word_bag(english)
        if len(b) >= 2 and b in self.bags:
            return "same_words"
        return ""

    def write_csv(self, path: Path, lemma_of=None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source", "id", "english", "english_other", "hfad_signs", "lemma_sequence", "hfad_gloss_line"])
            for r in self.rows:
                lem = " | ".join(lemma_of(g) for g in r["signs"]) if (lemma_of and r["signs"]) else ""
                w.writerow([r["source"], r["id"], r["english"], " ; ".join(r["english_all"][1:]),
                            " | ".join(r["signs"]), lem, r["gloss_en"]])


# ---------------------------------------------------------------------------------------------- output
class SentenceSink:
    """Streams sentences to a JSONL file. Memory: one 8-byte hash per sentence kept (about 100 MB per million)."""

    def __init__(self, path: Path | None, ban: BanList | None, watch: dict[str, tuple[str, ...]] | None = None,
                 min_len: int = 2, max_len: int = 9) -> None:
        self.path = path
        self.ban = ban
        self.f = open(path, "w", encoding="utf-8", newline="\n") if path else None
        self.seen: set[bytes] = set()
        self.n = 0
        self.by_len: Counter = Counter()
        self.by_template: Counter = Counter()
        self.by_kind: Counter = Counter()
        self.by_style: Counter = Counter()
        self.tokens: Counter = Counter()
        self.sent_with: Counter = Counter()
        self.removed: Counter = Counter()
        self.removed_examples: list[dict] = []
        self.dups = 0
        self.bad_len = 0
        self.min_len, self.max_len = min_len, max_len
        self.watch = {k: " " + " ".join(v) + " " for k, v in (watch or {}).items()}
        self.contains: Counter = Counter()
        self.bytes = 0

    def add(self, rec: dict) -> bool:
        toks = rec["lemmas"]
        if not (self.min_len <= len(toks) <= self.max_len):
            self.bad_len += 1
            return False
        key = hashlib.blake2b("\x1f".join(toks).encode("utf-8"), digest_size=8).digest()
        if key in self.seen:
            self.dups += 1
            return False
        if self.ban is not None:
            why = self.ban.check(rec["english"], toks)
            if why:
                self.seen.add(key)
                self.removed[why] += 1
                if len(self.removed_examples) < 400:
                    self.removed_examples.append({"reason": why, "lemmas": toks, "english": rec["english"]})
                return False
        self.seen.add(key)
        self.n += 1
        rec = dict(rec)
        rec["id"] = self.n
        rec["length"] = len(toks)
        self.by_len[len(toks)] += 1
        self.by_template[rec["template"]] += 1
        self.by_kind[rec["kind"]] += 1
        if "style" in rec:
            self.by_style[rec["style"]] += 1
        self.tokens.update(toks)
        self.sent_with.update(set(toks))
        if self.watch:
            line = " " + " ".join(toks) + " "
            for k, pat in self.watch.items():
                if pat in line:
                    self.contains[k] += 1
        if self.f:
            s = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
            self.f.write(s)
            self.bytes += len(s.encode("utf-8"))
        return True

    def close(self) -> None:
        if self.f:
            self.f.close()
            self.f = None

    def stats(self) -> dict:
        return {
            "n_sentences": self.n,
            "file_bytes": self.bytes,
            "by_length": {str(k): v for k, v in sorted(self.by_len.items())},
            "by_kind": dict(self.by_kind.most_common()),
            "by_style": dict(self.by_style.most_common()),
            "by_template": dict(self.by_template.most_common()),
            "n_tokens": sum(self.tokens.values()),
            "n_distinct_tokens": len(self.tokens),
            "top_100_tokens": [[k, v] for k, v in self.tokens.most_common(100)],
            "repeats_skipped": self.dups,
            "wrong_length_skipped": self.bad_len,
            "removed_as_test_sentence": dict(self.removed),
            "removed_examples": self.removed_examples[:60],
            "generated_sentences_containing_a_real_test_sentence": dict(self.contains),
        }
