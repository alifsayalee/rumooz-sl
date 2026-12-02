"""Stage B output vocabulary (PSL_SENTENCE_PLAN.md, Addendum 7, B.2), pure python.

One output per word-table LEMMA that has at least one single-sign clip (a dictionary word and its matched HFAD
sign share a lemma; the HFAD forms without a match keep their own lemma), plus the `cslr:` words of the
CSLRPSL2024 labels (they exist only in real sentences). Output index = position in `tokens` + 1; 0 = CTC blank.
Tokens are sorted, so the vocabulary does not depend on the order in which chunks arrive (it does grow).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Iterable

from .b_labels import is_cslr_only

SINGLE_SOURCES = ("dict", "hfad")
SENTENCE_SOURCES = ("cslr", "fesf", "hfad_sentence")


def row_label(row: dict) -> list[str]:
    lab = row.get("label") or ""
    return list(json.loads(lab)) if lab else []


def build_vocab(index_rows: Iterable[dict]) -> dict:
    """index_rows: rows of psl_b_clip_index.csv (dicts). Returns the content of b_vocab.json."""
    rows = list(index_rows)
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r["source"] in SINGLE_SOURCES and r.get("lemma"):
            counts[r["lemma"]][r["source"]] += 1
    cslr_only = sorted({t for r in rows if r["source"] == "cslr" for t in row_label(r) if is_cslr_only(t)})
    tokens = sorted(counts) + [t for t in cslr_only if t not in counts]
    in_vocab = set(tokens)
    missing: dict[str, dict] = {s: {} for s in SENTENCE_SOURCES}
    label_clips: dict[str, int] = {s: 0 for s in SENTENCE_SOURCES}
    covered_clips: dict[str, int] = {s: 0 for s in SENTENCE_SOURCES}
    for r in rows:
        if r["source"] not in SENTENCE_SOURCES:
            continue
        lab = row_label(r)
        if not lab:
            continue
        label_clips[r["source"]] += 1
        miss = [t for t in lab if t not in in_vocab]
        if not miss:
            covered_clips[r["source"]] += 1
        for t in miss:
            missing[r["source"]][t] = missing[r["source"]].get(t, 0) + 1
    return {
        "blank_index": 0,
        "note": "output index = position in tokens + 1; 0 = CTC blank. Addendum 7 B.2.",
        "n_tokens": len(tokens),
        "tokens": tokens,
        "counts": {t: {s: counts[t].get(s, 0) for s in SINGLE_SOURCES} for t in tokens},
        "cslr_only_tokens": cslr_only,
        "label_tokens_without_single_sign_clip": {s: dict(sorted(v.items(), key=lambda kv: (-kv[1], kv[0])))
                                                  for s, v in missing.items()},
        "sentence_clips_with_label": label_clips,
        "sentence_clips_all_tokens_in_vocab": covered_clips,
    }
