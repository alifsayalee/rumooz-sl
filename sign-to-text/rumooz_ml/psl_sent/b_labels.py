"""Stage B (PSL_SENTENCE_PLAN.md, Addendum 7): label tokens of real sentences (pure python).

CSLRPSL2024 labels (`configs/psl_sent/cslr_glosses.csv`, column `lemmas`) are space-separated tokens, but a
token may hold a bracket with a space before it, e.g. `what i (me) water drink go` -> what | i (me) | water |
drink | go (the word-table lemma is `i (me)`). Brackets may also hold spaces (`free (at liberty)`). Tokens that
start with `cslr:` are vocabulary that exists only in real sentences; they are kept as they are.
The psl.org.pk keyword guesses (`data/manifests/fesf_sentence_keywords.csv`, `content_lemmas`) are separated by
`; `.
"""
from __future__ import annotations

CSLR_PREFIX = "cslr:"


def parse_label_tokens(text: str) -> list[str]:
    """Split a space-separated label into tokens; a bracket part (and everything up to its closing bracket)
    belongs to the token before it: 'what i (me) water' -> ['what', 'i (me)', 'water']."""
    tokens: list[str] = []
    cur = ""
    depth = 0
    for word in str(text).split():
        if depth > 0:                                   # inside an open bracket: keep adding
            cur += " " + word
        elif word.startswith("(") and tokens and not cur:
            cur = tokens.pop() + " " + word             # bracket after a word: glue to that word
        else:
            if cur:
                tokens.append(cur)
            cur = word
        depth += word.count("(") - word.count(")")
        if depth < 0:
            raise ValueError(f"unbalanced ')' in label {text!r}")
        if depth == 0 and cur:
            tokens.append(cur)
            cur = ""
    if depth != 0:
        raise ValueError(f"unbalanced '(' in label {text!r}")
    if cur:
        tokens.append(cur)
    return tokens


def parse_keyword_list(text: str) -> list[str]:
    """'you; hungry' -> ['you', 'hungry'] (empty parts dropped)."""
    return [p.strip() for p in str(text).split(";") if p.strip()]


def is_cslr_only(token: str) -> bool:
    return token.startswith(CSLR_PREFIX)
