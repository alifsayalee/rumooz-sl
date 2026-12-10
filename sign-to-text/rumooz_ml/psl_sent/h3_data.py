"""Stage H, part 3 (PSL_SENTENCE_PLAN.md, Addendum 70): which clips a sentence-model run may train on when the three
old HFAD people are held out and the new people's clips are added. Pure python / numpy; no points are read here.

Held out by person in every run: hfad_m1, person205, person255.
  * stage-B pack: their single-word clips (source 'hfad') go on the run's forbidden list (held_word_keys); their
    sentence clips (source 'hfad_sentence') are forbidden already (test 4).
  * new pack: every clip that is not a chosen training clip is refused (forbidden).
Added from the new pack, FRONT camera only:
  * single-word clips of the arm's people (word_rows): the entry has a lemma among the stage-B pack's HFAD word clips;
  * for the arms with sentences, the arm's people's clips of the labelled HFAD sentences (sentence_rows); the labels
    are those of the stage-B pack (sentence_labels).
"""
from __future__ import annotations

from typing import Sequence

from .h_data import FRONT, PERSONS, split_key

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 70"
HELD = ("hfad_m1", "person205", "person255")
FIVE = ("person101", "person151", "person203", "person206", "person253")
# arm -> (people whose clips are added, which labelled sentences are trained: None, 'half' or 'all')
ARMS = {"w1": (("person101",), None), "w5": (FIVE, None), "w5s5": (FIVE, "half"), "w5s10": (FIVE, "all")}
SENT_NO_BASE = 9000                  # real-sentence numbers of the HFAD sentences: 9001.. in sorted order of the gloss
B_PREFIX = "pk-hfad-1_"


def _gloss_of_b_key(key: str) -> str | None:
    if "/" not in key:
        return None
    stem = key.split("/", 1)[1]
    return stem[len(B_PREFIX):] if stem.startswith(B_PREFIX) else None


def held_word_keys(cols: dict, held: Sequence[str] = HELD) -> dict[str, str]:
    """Stage-B pack columns -> {key: reason} for every single-word clip (source 'hfad') of a held-out person."""
    hs = set(held)
    out = {}
    for k, s, sg in zip(cols["key"], cols["source"], cols["signer"]):
        if str(s) == "hfad" and str(sg) in hs:
            out[str(k)] = f"held-out HFAD signer {sg} (stage H3)"
    return out


def gloss_lemmas(cols: dict) -> dict[str, str]:
    """HFAD gloss -> lemma, from the stage-B pack's HFAD word clips. Raises ValueError when two clips of a gloss
    have different lemmas."""
    out: dict[str, str] = {}
    for k, s, lem in zip(cols["key"], cols["source"], cols["lemma"]):
        if str(s) != "hfad" or not str(lem):
            continue
        g = _gloss_of_b_key(str(k))
        if g is None:
            continue
        if out.setdefault(g, str(lem)) != str(lem):
            raise ValueError(f"HFAD gloss {g!r} has two lemmas: {out[g]!r} and {str(lem)!r}")
    return out


def sentence_labels(cols: dict) -> dict[str, tuple]:
    """HFAD sentence gloss -> label tokens, from the stage-B pack's labelled HFAD sentence clips (the clips of test
    4). Raises ValueError when two clips of a sentence have different labels."""
    import json
    out: dict[str, tuple] = {}
    for k, s, lab in zip(cols["key"], cols["source"], cols["label"]):
        if str(s) != "hfad_sentence" or not str(lab):
            continue
        g = _gloss_of_b_key(str(k))
        t = tuple(json.loads(str(lab)))
        if g is None or not t:
            continue
        if out.setdefault(g, t) != t:
            raise ValueError(f"HFAD sentence {g!r} has two labels: {out[g]} and {t}")
    return out


def sentence_numbers(labels: dict[str, tuple]) -> dict[str, int]:
    """gloss -> real-sentence number (SENT_NO_BASE + 1.. in sorted order of the gloss)."""
    return {g: SENT_NO_BASE + i + 1 for i, g in enumerate(sorted(labels))}


def trained_sentences(labels: dict[str, tuple], which: str | None) -> list[str]:
    """The glosses of the sentences an arm trains: None -> none; 'all' -> all; 'half' -> the 1st, 3rd, 5th, ... of
    the glosses in sorted order (Addendum 70)."""
    gl = sorted(labels)
    if which is None:
        return []
    if which == "all":
        return gl
    if which == "half":
        return gl[0::2]
    raise ValueError(which)


def _check_people(people: Sequence[str], held: Sequence[str]) -> set[str]:
    ppl, hs = set(people), set(held)
    if not ppl or ppl & hs or not ppl <= set(PERSONS):
        raise ValueError(f"people {sorted(ppl)}: held out {sorted(ppl & hs)}, unknown {sorted(ppl - set(PERSONS))}")
    return ppl


def word_rows(h_keys: Sequence[str], h_lemmas: Sequence[str], gl: dict[str, str], people: Sequence[str],
              held: Sequence[str] = HELD) -> list[dict]:
    """The single-word clips of the new pack a run adds, in pack order: front camera, a person of `people`, the
    gloss has a lemma in the stage-B pack. Raises ValueError when the new pack's own lemma differs.
    -> [{'key', 'lemma', 'person'}]"""
    ppl = _check_people(people, held)
    out = []
    for k, lem in zip(h_keys, h_lemmas):
        person, camera, gloss = split_key(str(k))
        if camera != FRONT or person not in ppl or gloss not in gl:
            continue
        if str(lem) != gl[gloss]:
            raise ValueError(f"{k}: lemma {str(lem)!r} in the new pack, {gl[gloss]!r} in the stage-B pack")
        out.append({"key": str(k), "lemma": gl[gloss], "person": person})
    return out


def sentence_rows(h_keys: Sequence[str], labels: dict[str, tuple], glosses: Sequence[str], people: Sequence[str],
                  held: Sequence[str] = HELD) -> list[dict]:
    """The sentence clips of the new pack a run adds as real training sentences, in pack order: front camera, a
    person of `people`, the gloss is one of `glosses` (all of them labelled).
    -> [{'key', 'gloss', 'no', 'label', 'person'}]"""
    ppl = _check_people(people, held)
    nos = sentence_numbers(labels)
    want = set(glosses)
    if not want <= set(labels):
        raise ValueError(f"sentences without a label: {sorted(want - set(labels))}")
    out = []
    for k in h_keys:
        person, camera, gloss = split_key(str(k))
        if camera == FRONT and person in ppl and gloss in want:
            out.append({"key": str(k), "gloss": gloss, "no": nos[gloss], "label": labels[gloss], "person": person})
    return out


def forbidden(h_keys: Sequence[str], rows: Sequence[dict], held: Sequence[str] = HELD) -> dict[str, str]:
    """The new pack's guard: every clip that is not one of the run's training clips, with the reason. Raises
    ValueError when a training clip is of a held-out person."""
    keep = {r["key"] for r in rows}
    hs = set(held)
    bad = [k for k in keep if split_key(k)[0] in hs]
    if bad:
        raise ValueError(f"{len(bad)} training clips are of a held-out person, e.g. {sorted(bad)[0]}")
    why = {}
    for k in h_keys:
        k = str(k)
        if k not in keep:
            person = split_key(k)[0]
            why[k] = (f"held-out HFAD signer {person} (stage H3)" if person in hs
                      else "not a training clip of this stage-H3 run")
    return why


def run_name(arm: str, steps: int) -> str:
    return f"H3_{arm}_HFAD3_{int(steps)}"
