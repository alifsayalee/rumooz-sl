"""Saved class scores of grid runs (M5): loading, seed / model ensembles and the "lesson-of-k" metric.

A grid run writes <stem>.json (with "class_order"), <stem>__pred.csv (one row per test clip) and
<stem>__logits.npy (rows = the pred.csv rows, columns = class_order). Older runs (M3) have no logits; for them
only the top-5 lists of the pred.csv exist (`load_top5`).

Lesson-of-k: a teacher's app only has to choose among the k words of today's lesson. For a test word w (one
clip) and an evaluated word set S (all / full / clean, n words), let m_w = the number of OTHER words of S whose
class scores at least as high as w's own class on w's clip (ties count against w). In a random lesson of k
words from S that contains w, the other k-1 words are a uniform sample of S \\ {w}, so

    P(w is ranked within the top j of the lesson) = P(at most j-1 of the k-1 others are among the m_w)
                                                   = hypergeometric CDF(j-1; n-1, m_w, k-1).

Averaged over the words of S this is exactly the expected accuracy of a random lesson (every word is equally
likely to be in a lesson), so no sampling noise; `lesson_monte_carlo` draws actual lessons as a check and to
show how much single lessons vary. Uncertainty about the population of words: bootstrap over words of the
per-word values (same unit of analysis as scripts/analysis/m3_stats.py).
"""
from __future__ import annotations

import csv
import json
import re
from math import comb
from pathlib import Path

import numpy as np


RUN_JSON = re.compile(r"^[^_].*__shots-[^_]+__seed-\d+\.json$")
RUN_PRED = re.compile(r"^[^_].*__shots-[^_]+__seed-\d+__pred\.csv$")


def run_files(folder: str | Path, kind: str = "json") -> list[Path]:
    """The main per-run files of a grid folder (<cond>__shots-<s>__seed-<n>.json or __pred.csv), sorted; NOT the
    files of extra test sets scored later (<run>__hassan.json, <run>__hassan__pred.csv, ...)."""
    rx = RUN_JSON if kind == "json" else RUN_PRED
    return sorted(f for f in Path(folder).iterdir() if rx.match(f.name)) if Path(folder).is_dir() else []


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_run(json_path: str | Path) -> dict:
    """{condition, shots, seed, classes, word_ids (test rows), logits (N, K)} of one grid run."""
    json_path = Path(json_path)
    rec = json.loads(json_path.read_text(encoding="utf-8"))
    stem = json_path.name[:-len(".json")]
    rows = list(csv.DictReader(open(json_path.with_name(stem + "__pred.csv"), encoding="utf-8")))
    lg = np.load(json_path.with_name(stem + "__logits.npy"))
    classes = [str(c) for c in rec["class_order"]]
    if lg.shape != (len(rows), len(classes)):
        raise ValueError(f"{json_path}: logits {lg.shape} vs {len(rows)} rows x {len(classes)} classes")
    return {"condition": rec["condition"], "shots": str(rec["shots"]), "seed": int(rec["seed"]),
            "classes": classes, "word_ids": [r["word_id"] for r in rows], "logits": lg}


def load_top5(pred_csv: str | Path) -> dict[str, list[str]]:
    """M3-style pred.csv -> {word_id: top-5 predicted word ids}."""
    return {r["word_id"]: r["top5_pred_word_ids"].split("|") for r in csv.DictReader(open(pred_csv, encoding="utf-8"))}


def aligned_probs(runs: list[dict], word_ids: list[str] | None = None,
                  classes: list[str] | None = None) -> tuple[np.ndarray, list[str], list[str]]:
    """Mean softmax probability over runs, re-indexed to common test words (rows) and classes (columns).
    Every run must contain every requested word and class."""
    if not runs:
        raise ValueError("no runs")
    word_ids = word_ids or runs[0]["word_ids"]
    classes = classes or runs[0]["classes"]
    acc = np.zeros((len(word_ids), len(classes)))
    for r in runs:
        ri = {w: i for i, w in enumerate(r["word_ids"])}
        ci = {c: i for i, c in enumerate(r["classes"])}
        p = softmax(r["logits"])
        acc += p[np.ix_([ri[w] for w in word_ids], [ci[c] for c in classes])]
    return acc / len(runs), list(word_ids), list(classes)


def correct_at(scores: np.ndarray, word_ids: list[str], classes: list[str], k: int = 1) -> np.ndarray:
    """(N,) 0/1: the clip's own word is among the top-k classes (all classes of the classifier)."""
    ci = {c: i for i, c in enumerate(classes)}
    true = np.array([ci[w] for w in word_ids])
    own = scores[np.arange(len(word_ids)), true]
    beat = (scores > own[:, None]).sum(axis=1)  # strictly higher (argmax-like ties)
    return (beat < k).astype(float)


def beaten_counts(scores: np.ndarray, word_ids: list[str], classes: list[str], eval_words: list[str]) -> np.ndarray:
    """m_w for each word of `eval_words`: other eval words whose class scores >= the true class on w's clip."""
    ci = {c: i for i, c in enumerate(classes)}
    ri = {w: i for i, w in enumerate(word_ids)}
    cols = np.array([ci[w] for w in eval_words])
    out = np.zeros(len(eval_words), dtype=int)
    for j, w in enumerate(eval_words):
        s = scores[ri[w], cols]
        out[j] = int((s >= s[j]).sum()) - 1  # minus the word itself
    return out


def p_within(m: np.ndarray, n: int, k: int, j: int) -> np.ndarray:
    """P(at most j-1 of k-1 draws without replacement from n-1 items hit the m 'beating' items)."""
    tot = comb(n - 1, k - 1)
    out = np.zeros(len(m))
    for i, mi in enumerate(np.asarray(m, dtype=int)):
        out[i] = sum(comb(mi, h) * comb(n - 1 - mi, k - 1 - h) for h in range(0, min(j - 1, k - 1, mi) + 1)) / tot
    return out


def lesson_per_word(m: np.ndarray, n: int, k: int, ks=(1, 3)) -> dict[str, np.ndarray]:
    """Per-word expected lesson top-j accuracy for each j in ks."""
    if not 2 <= k <= n:
        raise ValueError(f"lesson size k={k} needs 2 <= k <= n={n}")
    return {f"top{j}": p_within(m, n, k, j) for j in ks}


def lesson_monte_carlo(m_matrix_fn, eval_words: list[str], k: int, n_lessons: int = 1000, seed: int = 0,
                       ks=(1, 3)) -> dict[str, np.ndarray]:
    """Draw `n_lessons` random lessons of k words; per lesson, the share of its k clips whose word is within the
    top-j of the lesson's k classes. `m_matrix_fn` = (n, n) bool matrix B with B[a, b] = class b scores >= class a
    on clip a (a != b). Returns per-lesson accuracies (for the spread between lessons)."""
    rng = np.random.default_rng(seed)
    B = m_matrix_fn
    n = len(eval_words)
    out = {f"top{j}": np.zeros(n_lessons) for j in ks}
    for t in range(n_lessons):
        idx = rng.choice(n, size=k, replace=False)
        sub = B[np.ix_(idx, idx)]
        beats = sub.sum(axis=1) - np.diag(sub)
        for j in ks:
            out[f"top{j}"][t] = float((beats < j).mean())
    return out


def beat_matrix(scores: np.ndarray, word_ids: list[str], classes: list[str], eval_words: list[str]) -> np.ndarray:
    """(n, n) bool: B[a, b] = on word a's clip, class b scores >= class a (b != a; diagonal False)."""
    ci = {c: i for i, c in enumerate(classes)}
    ri = {w: i for i, w in enumerate(word_ids)}
    cols = np.array([ci[w] for w in eval_words])
    S = scores[np.ix_([ri[w] for w in eval_words], cols)]
    own = np.diag(S)
    B = S >= own[:, None]
    np.fill_diagonal(B, False)
    return B


def top5_bounds(top5: dict[str, list[str]], eval_words: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """For runs with only a top-5 list (M3): (m_low, m_high) per eval word. If the own word is in the top-5 at
    rank r, m is exact = number of eval words ranked above it. Otherwise at least the eval words in the top-5
    beat it (m_low) and at most all n-1 others (m_high)."""
    ev = set(eval_words)
    lo, hi = np.zeros(len(eval_words), int), np.zeros(len(eval_words), int)
    for i, w in enumerate(eval_words):
        t5 = top5[w]
        if w in t5:
            m = sum(1 for c in t5[:t5.index(w)] if c in ev)
            lo[i] = hi[i] = m
        else:
            lo[i] = sum(1 for c in t5 if c in ev)
            hi[i] = len(eval_words) - 1
    return lo, hi


def boot_ci(v: np.ndarray, b: int = 20000, seed: int = 20261026) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean over words."""
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(b, len(v)))
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
