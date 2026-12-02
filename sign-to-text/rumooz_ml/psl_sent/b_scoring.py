"""Stage B scoring (PSL_SENTENCE_PLAN.md, Addendum 7 v2, B.3 and B.5), pure numpy / stdlib.

WER counting always goes through rumooz_ml.metrics (edit_counts / corpus_wer).
- content WER: WER on the label after its opening (`what you` or `what`); the same opening is removed from the
  output when the output starts with it.
- new-word recall: of the set's new words in a clip's label, how many appear anywhere in the output.
- exact share: output == label; memorised share: output == one of the run's training labels.
- reference lines (test 1, content WER): silent; the best single training label given as the answer to every
  clip; the best fixed answer of all (searched over the empty answer and every unbroken run of signs inside the
  14 labels).
- "B1 beats B0 on new sentences" (B.5): on R1, both B1 seeds below both B0 seeds on content WER in EACH of the
  three sentences (a tie is not below), and the average difference (mean of the B0 runs' three-sentence average
  minus mean of the B1 runs') at least 10 points.
- word spotting (tests 1b, 3): recall = guessed words (that have an output token) found in the output / guessed
  words; precision = output words that are guessed words / output words.
"""
from __future__ import annotations

import csv
import re
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

from rumooz_ml.metrics import EditCounts, corpus_wer, edit_counts

OPENINGS = (("what", "you"), ("what",))
BEAT_MIN = Fraction(10, 100)


def opening(label: Sequence[str]) -> tuple:
    for op in OPENINGS:
        if tuple(label[:len(op)]) == op:
            return op
    return ()


def content(label: Sequence[str], hyp: Sequence[str]) -> tuple[list[str], list[str]]:
    op = opening(label)
    hyp = list(hyp)
    if op and tuple(hyp[:len(op)]) == op:
        hyp = hyp[len(op):]
    return list(label[len(op):]), hyp


def frac(c: EditCounts) -> Fraction:
    return Fraction(c.errors, c.ref_len) if c.ref_len else Fraction(0)


def clip_stats(label, hyp, new: Sequence[str] = (), train_labels: Iterable[tuple] = ()) -> dict:
    rc, hc = content(label, hyp)
    h = set(hyp)
    return {"content": edit_counts(rc, hc), "full": edit_counts(list(label), list(hyp)),
            "exact": list(hyp) == list(label), "memorised": tuple(hyp) in set(map(tuple, train_labels)),
            "new_found": sum(1 for w in new if w in h), "new_total": len(new)}


def summarise(stats: list[dict]) -> dict:
    c = sum((s["content"] for s in stats), EditCounts())
    f = sum((s["full"] for s in stats), EditCounts())
    nt = sum(s["new_total"] for s in stats)
    n = len(stats)
    return {"clips": n, "content_wer": float(frac(c)) if c.ref_len else None, "content": c.__dict__,
            "full_wer": float(frac(f)) if f.ref_len else None,
            "sub_del_ins": [f.sub, f.dele, f.ins],
            "exact_share": sum(s["exact"] for s in stats) / n if n else None,
            "memorised_share": sum(s["memorised"] for s in stats) / n if n else None,
            "new_word_recall": sum(s["new_found"] for s in stats) / nt if nt else None,
            "_content_frac": frac(c)}


def per_sentence(rows: list[dict], labels: dict[int, tuple], new: dict[int, list], train_labels) -> dict:
    """rows: decoded rows with 'sentence' (int) and 'hyp'. -> {sentence: summary, 'average': ..., 'pooled': ...}."""
    by: dict[int, list] = {}
    for r in rows:
        no = int(r["sentence"])
        by.setdefault(no, []).append(clip_stats(labels[no], r["hyp"], new.get(no, []), train_labels))
    out = {no: summarise(st) for no, st in sorted(by.items())}
    sents = [out[n] for n in sorted(out)]
    avg = {}
    for k in ("content_wer", "full_wer", "exact_share", "memorised_share", "new_word_recall"):
        vals = [s[k] for s in sents if s[k] is not None]
        avg[k] = sum(vals) / len(vals) if vals else None
    avg["_content_frac"] = sum((s["_content_frac"] for s in sents), Fraction(0)) / len(sents) if sents else None
    out["average"] = avg
    out["pooled"] = summarise([s for st in by.values() for s in st])
    return out


# ------------------------------------------------------------------ reference lines
def avg_content_wer_of_answer(answer: Sequence[str], counts: dict[int, int], labels: dict[int, tuple]) -> Fraction:
    """Plain average over sentences of the content WER of one fixed answer (identical for every clip of a
    sentence, so the number of clips does not matter)."""
    vals = []
    for no in counts:
        rc, hc = content(labels[no], answer)
        vals.append(frac(edit_counts(rc, hc)))
    return sum(vals, Fraction(0)) / len(vals)


def reference_lines(held: Sequence[int], labels: dict[int, tuple], train: Sequence[int]) -> dict:
    counts = {n: 1 for n in held}
    out = {"silent": {"answer": [], "content_wer": float(avg_content_wer_of_answer([], counts, labels))}}
    best = min(((avg_content_wer_of_answer(labels[t], counts, labels), labels[t]) for t in train),
               key=lambda x: (x[0], len(x[1]), x[1])) if train else None
    if best:
        out["best_training_label"] = {"answer": list(best[1]), "content_wer": float(best[0])}
    cands = {()}
    for lab in labels.values():
        for i in range(len(lab)):
            for j in range(i + 1, len(lab) + 1):
                cands.add(tuple(lab[i:j]))
    bfix = min(((avg_content_wer_of_answer(c, counts, labels), c) for c in cands), key=lambda x: (x[0], len(x[1]), x[1]))
    out["best_fixed_answer"] = {"answer": list(bfix[1]), "content_wer": float(bfix[0]),
                                "searched": "the empty answer and every unbroken run of signs inside the 14 labels"}
    return out


# ------------------------------------------------------------------ the B.5 rule
def b1_beats_b0(b1: list[dict], b0: list[dict], sentences: Sequence[int]) -> dict:
    """b1 / b0: per-run per_sentence() results on R1 (two seeds each)."""
    below_each = all(max(r[n]["_content_frac"] for r in b1) < min(r[n]["_content_frac"] for r in b0)
                     for n in sentences)
    m1 = sum((r["average"]["_content_frac"] for r in b1), Fraction(0)) / len(b1)
    m0 = sum((r["average"]["_content_frac"] for r in b0), Fraction(0)) / len(b0)
    diff = m0 - m1
    return {"both_b1_below_both_b0_in_each_sentence": below_each, "average_difference_points": float(diff * 100),
            "difference_at_least_10": diff >= BEAT_MIN, "beats": bool(below_each and diff >= BEAT_MIN),
            "n_b1_runs": len(b1), "n_b0_runs": len(b0)}


# ------------------------------------------------------------------ word spotting
def word_spotting(rows: list[dict], guessed: dict[str, list[str]], vocab: set) -> dict:
    """rows with 'group' and 'hyp'; guessed: group -> guessed content words. Only guessed words that are output
    tokens count for recall."""
    found = total = hit_out = n_out = 0
    for r in rows:
        g = [w for w in guessed.get(r["group"], []) if w in vocab]
        hyp = list(r["hyp"])
        total += len(g)
        found += sum(1 for w in g if w in hyp)
        n_out += len(hyp)
        hit_out += sum(1 for w in hyp if w in set(guessed.get(r["group"], [])))
    return {"clips": len(rows), "recall": found / total if total else None, "precision": hit_out / n_out if n_out else None,
            "guessed_words": total, "output_words": n_out}


# ------------------------------------------------------------------ twins (psl.org.pk <-> CSLR)
_STOP = {"the", "a", "an", "to", "do", "did", "does", "are", "is", "am", "have", "has", "can", "you", "i", "me",
         "your", "my", "of", "sometime", "please"}


def _norm_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    out = set()
    for w in words:
        if w in _STOP:
            continue
        for suf in ("ing", "en", "ed", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.add({"tv": "tv", "television": "tv", "home": "house", "shut": "close"}.get(w, w))
    return out


def match_twins(cslr: dict, fesf_rows: list[dict]) -> list[dict]:
    """For every CSLR sentence: the psl.org.pk sentence(s) with the highest word overlap of their English text
    (Jaccard of content words, crude stemming). fesf_rows: dicts with word_id, english (and english_other)."""
    out = []
    for no, s in sorted(cslr.items()):
        a = _norm_words(s.english)
        scored = []
        for r in fesf_rows:
            b = _norm_words(" ".join(filter(None, [r.get("english", ""), r.get("english_other", "")])))
            if a or b:
                j = len(a & b) / len(a | b)
                scored.append((j, r["word_id"], r.get("english", "")))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[0][0] if scored else 0
        twins = [x for x in scored if x[0] == top and top > 0]
        runner = next((x for x in scored if x[0] < top), (0, "", ""))
        for j, wid, en in twins:
            out.append({"sentence_no": no, "cslr_english": s.english, "fesf_word_id": wid, "fesf_english": en,
                        "score": round(j, 3), "runner_up": f"{runner[1]} {runner[2]} ({runner[0]:.2f})",
                        "check": "weak" if j < 0.5 else ""})
    return out


TWIN_MIN = 0.5


def mark_used(rows: list[dict]) -> list[dict]:
    """A twin is used only when its score is at least TWIN_MIN and it is the ONLY best match of its sentence."""
    per = {}
    for t in rows:
        per.setdefault(t["sentence_no"], []).append(t)
    for ts in per.values():
        for t in ts:
            t["used"] = int(len(ts) == 1 and t["score"] >= TWIN_MIN)
    return rows


def read_twins(path: str | Path) -> dict[str, int]:
    """'fesf:<word_id>' -> CSLR sentence number, for the twins marked used."""
    with open(path, encoding="utf-8", newline="") as f:
        return {f"fesf:{r['fesf_word_id']}": int(r["sentence_no"]) for r in csv.DictReader(f) if r.get("used") == "1"}


def write_twins(path: str | Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sentence_no", "cslr_english", "fesf_word_id", "fesf_english", "score",
                                          "runner_up", "check", "used"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
