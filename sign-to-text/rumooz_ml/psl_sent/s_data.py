"""Stage S data side (PSL_SENTENCE_PLAN.md, Addendum 21, S.1): the draft glosses of the psl.org.pk sentences
(Addendum 20.1), the twins, and the T / U / X split. Pure numpy / stdlib.

Files (relative to the repo root):
  data/manifests/fesf_sentence_gloss_draft_v1.tsv   id <TAB> sign; sign; ...  ('#' lines are comments;
                                                    '?x' = optional sign, dropped from the label; '~x' = a sign
                                                    the sign list has no entry for)
  configs/psl_sent/fesf_cslr_twins.csv              sentence_no, cslr_english, fesf_word_id, ..., score, ..., used
  configs/psl_sent/s_split.json                     the split (scripts/psl_sent/s_prepare.py)

The rule (S.1), as built here:
  usable   = the draft without its '?' signs has 2 or more signs, and no sign of the draft (optional ones
             included: '?~x') starts with '~' (S.1: "all of them in the sign list", 107 of 224); every label sign
             must be an entry of the sign list (configs/psl_sent/d_vocab.json), else ValueError (loud).
  X        = usable sentences whose id is a fesf_word_id of the twins table with used == 1 or score >= 0.5.
             Same-draft rule: a usable sentence whose label equals the label of an X sentence also goes to X (it
             has the same label as a twin, so it must not be trained); counted in the file as `x_by_same_draft`.
  U        = of the remaining usable sentences, grouped by label ("same draft" = the same label after dropping the
             '?' signs; a group is never split): for every label length L in increasing order, the groups of
             length L sorted by label are put in the order of ONE numpy default_rng(20261204).permutation per
             length (one generator for all lengths), and taken in that order while the number of sentences taken
             stays at or below round_half_up(0.30 * sentences of length L); a group that would pass the target is
             skipped and the next one is tried.
  T        = the remaining usable sentences.
  other    = every other sentence of the draft (one sign, or a '~' sign) and every psl.org.pk clip of the pack
             whose sentence id is not in the draft: not trained, test 3 as before.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

GLOSS_DRAFT = "data/manifests/fesf_sentence_gloss_draft_v1.tsv"
TWINS = "configs/psl_sent/fesf_cslr_twins.csv"
S_SPLIT = "configs/psl_sent/s_split.json"
SPLIT_SEED = 20261204
U_SHARE = 0.30
OPTIONAL, MISSING = "?", "~"
GROUPS = ("T", "U", "X", "other")
FESF = "fesf"


# ------------------------------------------------------------------ the draft
def read_gloss(path: str | Path) -> list[tuple[str, list[str]]]:
    """[(sentence id, raw signs)] in file order. ValueError on a malformed line or an id given twice."""
    out, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            s = line.rstrip("\r\n")
            if not s.strip() or s.lstrip().startswith("#"):
                continue
            if "\t" not in s:
                raise ValueError(f"{path}:{n}: no TAB between id and signs")
            sid, signs = s.split("\t", 1)
            sid = sid.strip()
            if not sid.isdigit():
                raise ValueError(f"{path}:{n}: id {sid!r} is not a number")
            if sid in seen:
                raise ValueError(f"{path}:{n}: id {sid} given twice")
            seen.add(sid)
            raw = [x.strip() for x in signs.split(";") if x.strip()]
            out.append((sid, raw))
    return out


def label_of(raw: Sequence[str]) -> tuple[tuple, bool, str]:
    """(label without the optional signs, usable, reason)."""
    lab = tuple(x for x in raw if not x.startswith(OPTIONAL))
    # S.1: "two or more signs, all of them in the sign list" (107 of 224): an OPTIONAL missing sign ('?~x') also
    # makes the sentence unusable (Addendum 20.1 counts it so); without that rule 108 sentences would be usable.
    if any(x.lstrip(OPTIONAL).startswith(MISSING) for x in raw):
        return lab, False, "a sign missing from the sign list"
    if len(lab) < 2:
        return lab, False, f"{len(lab)} sign(s) after dropping the optional ones"
    return lab, True, "usable"


def twin_ids(path: str | Path) -> set[str]:
    """fesf_word_id of every twins row with used == 1 or score >= 0.5."""
    out = set()
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            used = str(r.get("used", "")).strip() == "1"
            try:
                score = float(r.get("score", "") or "nan")
            except ValueError:
                score = float("nan")
            if used or score >= 0.5:
                out.add(str(r["fesf_word_id"]).strip())
    return out


def sentence_of_key(key: str) -> str:
    """'fesf/4266-are-you-hungry#r1' -> '4266'."""
    return key.split("/", 1)[1].split("-", 1)[0]


def fesf_clips(keys: Iterable, sources: Iterable) -> dict[str, list[str]]:
    """sentence id -> its psl.org.pk clip keys in the pack (sorted)."""
    out: dict[str, list[str]] = {}
    for k, s in zip(keys, sources):
        k, s = str(k), str(s)
        if s == FESF:
            if not k.startswith("fesf/"):
                raise ValueError(f"psl.org.pk clip with an unexpected key {k!r}")
            out.setdefault(sentence_of_key(k), []).append(k)
    return {sid: sorted(v) for sid, v in out.items()}


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5 + 1e-9))


# ------------------------------------------------------------------ the split
def make_split(gloss: list[tuple[str, list[str]]], tokens: Sequence[str], twins: set[str],
               clips: dict[str, list[str]], seed: int = SPLIT_SEED, u_share: float = U_SHARE,
               frames: dict[str, int] | None = None) -> dict:
    """The S.1 split (see the module text). Deterministic. ValueError when a usable label holds a sign that is
    not in the sign list, or a usable sentence has no clip in the pack."""
    tok = set(tokens)
    rows = {}
    bad = []
    for sid, raw in gloss:
        lab, usable, why = label_of(raw)
        rows[sid] = {"id": sid, "draft": "; ".join(raw), "label": list(lab), "usable": usable, "reason": why}
        if usable:
            miss = [t for t in lab if t not in tok]
            if miss:
                bad.append(f"{sid}: {miss}")
    if bad:
        raise ValueError(f"{len(bad)} usable draft label(s) hold signs that are not in the sign list: {bad[:10]}")
    usable = sorted((sid for sid, r in rows.items() if r["usable"]), key=int)
    no_clip = [sid for sid in usable if not clips.get(sid)]
    if no_clip:
        raise ValueError(f"usable sentences without a clip in the pack: {no_clip}")
    group = {}
    x_twins = [sid for sid in usable if sid in twins]
    for sid in x_twins:
        group[sid] = "X"
    x_labels = {tuple(rows[sid]["label"]) for sid in x_twins}
    x_same = [sid for sid in usable if sid not in group and tuple(rows[sid]["label"]) in x_labels]
    for sid in x_same:
        group[sid] = "X"
    rest = [sid for sid in usable if sid not in group]
    by_label: dict[tuple, list[str]] = {}
    for sid in rest:
        by_label.setdefault(tuple(rows[sid]["label"]), []).append(sid)
    rng = np.random.default_rng(seed)
    per_length = {}
    for L in sorted({len(lab) for lab in by_label}):
        labs = sorted(lab for lab in by_label if len(lab) == L)
        n_sent = sum(len(by_label[lab]) for lab in labs)
        target = _round_half_up(u_share * n_sent)
        order = [labs[i] for i in rng.permutation(len(labs))]
        taken = 0
        for lab in order:
            k = len(by_label[lab])
            if taken + k <= target:
                for sid in by_label[lab]:
                    group[sid] = "U"
                taken += k
        per_length[str(L)] = {"sentences": n_sent, "target_u": target, "u": taken}
    for sid in rest:
        group.setdefault(sid, "T")
    sentences = []
    all_ids = sorted(set(rows) | set(clips), key=int)
    for sid in all_ids:
        r = rows.get(sid, {"id": sid, "draft": None, "label": None, "usable": False,
                           "reason": "not in the draft"})
        g = group.get(sid, "other")
        e = {"id": sid, "group": g, "label": r["label"] if g != "other" or r["label"] is not None else None,
             "usable": r["usable"], "reason": r["reason"], "draft": r["draft"], "clips": clips.get(sid, [])}
        if frames is not None:
            e["frames_25fps"] = [int(frames[k]) for k in e["clips"]]
        if g == "X":
            e["x_why"] = "twin" if sid in twins else "same draft as a twin"
        sentences.append(e)
    doc = {"rule": "PSL_SENTENCE_PLAN.md Addendum 21, S.1 (rumooz_ml/psl_sent/s_data.py make_split)",
           "seed": seed, "u_share": u_share, "u_per_length": per_length,
           "x_by_same_draft": x_same, "sentences": sentences}
    doc["counts"] = split_counts(doc)
    return doc


def split_counts(doc: dict) -> dict:
    """Sentences, clips and label signs per group; different signs of U (and X) that also occur in a T label."""
    out = {}
    signs = {}
    for g in GROUPS:
        ss = [s for s in doc["sentences"] if s["group"] == g]
        lab = [t for s in ss for t in (s["label"] or [])] if g != "other" else []
        signs[g] = set(lab)
        out[g] = {"sentences": len(ss), "clips": sum(len(s["clips"]) for s in ss),
                  "label_signs": len(lab) if g != "other" else None,
                  "different_signs": len(signs[g]) if g != "other" else None,
                  "label_signs_x_clips": sum(len(s["label"] or []) * len(s["clips"]) for s in ss) if g != "other" else None}
    out["U_signs_also_in_a_T_label"] = len(signs["U"] & signs["T"])
    out["X_signs_also_in_a_T_label"] = len(signs["X"] & signs["T"])
    out["usable"] = sum(1 for s in doc["sentences"] if s["usable"])
    return out


def read_split(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_groups(doc: dict) -> dict[str, dict]:
    """group -> {sentence id: entry}."""
    out = {g: {} for g in GROUPS}
    for s in doc["sentences"]:
        out[s["group"]][s["id"]] = s
    return out


def keys_of(doc: dict, group: str) -> set[str]:
    return {k for s in doc["sentences"] if s["group"] == group for k in s["clips"]}


def same_split(a: dict, b: dict) -> list[str]:
    """Differences between two split documents in what matters (group, label and clips of every sentence)."""
    def core(d):
        return {s["id"]: (s["group"], tuple(s["label"] or ()) if s["group"] != "other" else None, tuple(s["clips"]))
                for s in d["sentences"]}
    ca, cb = core(a), core(b)
    bad = [f"sentence {k}: {ca.get(k)} != {cb.get(k)}" for k in sorted(set(ca) | set(cb), key=int) if ca.get(k) != cb.get(k)]
    return bad
