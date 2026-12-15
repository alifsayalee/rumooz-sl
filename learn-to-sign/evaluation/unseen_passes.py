r"""Three numbers for the scorer, on people Ali's model never saw.

    python -m evaluation.unseen_passes

Clips: the 8 test people in sign-to-text/configs/psl_sent/d_signers.json (853 signs).
They are not in this model's training set (Addendum 77). The files are the public
34-signer csvs, read the same way as sign-to-text/scripts/analysis/words34_to_points.py,
then scored by this module's own checks and by Ali's model through scorer/recogniser.py.

For every clip the scorer is asked twice:
    correct   the word the person actually signed
    wrong     a different word (the next label in the list that is not the same sign)
And once more on a non-sign made by holding that person's first frame still, so nothing moves.

A pass is the app's pass at the cutoff already in scorer/config.py (40%). That cutoff was
set before this run, so it is not chosen on these clips. The three numbers are how often
that pass happens. A lesson word is verified only when, on these people:
    at least 2 people and 3 correct tries, at least 80% of them pass,
    and at most 5% of the wrong-sign tries pass.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from scorer import checks
from scorer.config import LEARNING, SIGN_TO_TEXT, load_settings
from scorer.decide import PASS, decide, load_groups, same_sign
from scorer.points import Clip, save_npz

# Fixed before looking at this run. A lesson word is verified only if all three hold.
CORRECT_MIN = 0.80
WRONG_MAX = 0.05
NON_MAX = 0.10
MIN_PEOPLE = 2
MIN_TRIES = 3

REPO = LEARNING / "data" / "w34repo"
CSV_ROOT = REPO / "Data" / "word_model_data"
NPZ_ROOT = LEARNING / "data" / "unseen" / "npz"
OUT_JSON = LEARNING / "results" / "unseen_passes.json"
TESTED = LEARNING / "content" / "tested.csv"
SCALE, SHIFT = 0.25, 0.5          # words34_to_points.py: same shift for every file
FPS, WIDTH, HEIGHT = 30.0, 720, 1280

if str(SIGN_TO_TEXT) not in sys.path:
    sys.path.insert(0, str(SIGN_TO_TEXT))
from rumooz_ml.landmarks import LHAND, N_LANDMARKS, RHAND  # noqa: E402


def read_csv(path: Path) -> np.ndarray:
    """Column reading from words34_to_points.py. The block named right_hand is the signer's left hand."""
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    arr = np.array([[float(v) if v not in ("", "nan", "NaN") else np.nan for v in r] for r in rows[1:]],
                   dtype=np.float64)
    lm = np.full((len(arr), N_LANDMARKS, 3), np.nan, dtype=np.float32)
    if len(hdr) != 130 or not hdr[46].startswith("right_hand_0") or not hdr[88].startswith("left_hand_0"):
        raise ValueError(f"unexpected header in {path}")
    for first_col, base, n in ((0, 0, 23), (46, LHAND.start, 21), (88, RHAND.start, 21)):
        for j in range(n):
            x, y = arr[:, first_col + 2 * j], arr[:, first_col + 2 * j + 1]
            gone = (x == 0) & (y == 0) | np.isnan(x) | np.isnan(y)
            lm[:, base + j, 0] = np.where(gone, np.nan, x)
            lm[:, base + j, 1] = np.where(gone, np.nan, y)
    return lm


def to_clip(lm: np.ndarray, repeat_first: int = 0) -> Clip:
    xy = np.array(lm[:, :75, :2], dtype=np.float32, copy=True)
    xy[..., :2] = SHIFT + SCALE * xy[..., :2]
    if repeat_first:
        xy = np.repeat(xy[:1], repeat_first, axis=0)
    n = xy.shape[0]
    vis = np.zeros((n, 33), dtype=np.float32)
    vis[:, :23] = np.isfinite(xy[:, :23, 0]).astype(np.float32)
    t_ms = np.arange(n, dtype=np.float64) * 1000.0 / FPS
    return Clip(xy, vis, t_ms, FPS, WIDTH, HEIGHT)


def tokens_of() -> dict[str, str]:
    """Folder name (apple) -> model label (apple, or w34:bad, or cslr:food)."""
    out = {}
    with (SIGN_TO_TEXT / "configs" / "psl_sent" / "d_words.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["source_set"] == "w34" and r["token"]:
                out[r["word"]] = r["token"]
    return out


def test_people() -> list[str]:
    return list(json.loads((SIGN_TO_TEXT / "configs" / "psl_sent" / "d_signers.json").read_text(encoding="utf-8"))["test"])


def clips() -> list[dict]:
    people = set(test_people())
    labels = tokens_of()
    found = []
    if not CSV_ROOT.is_dir():
        raise SystemExit(f"the unseen clips are not here yet: {CSV_ROOT}")
    for path in sorted(CSV_ROOT.rglob("*_original.csv")):
        word, person = path.parts[-3], path.parts[-2]
        if person not in people or word not in labels:
            continue
        found.append({"path": path, "word": word, "person": person, "label": labels[word]})
    if len(found) != 853:
        raise SystemExit(f"expected 853 clips of the 8 test people, found {len(found)}")
    return found


def other_label(label: str, labels: list[str], groups: list[dict]) -> str:
    accepted = same_sign(label, groups)
    ordered = sorted(set(labels))
    i = ordered.index(label)
    for k in range(1, len(ordered)):
        t = ordered[(i + k) % len(ordered)]
        if t not in accepted:
            return t
    raise RuntimeError(f"no other label for {label}")


def verdict_of(top: list, target: str, groups: list[dict], cut: float, checks_ok: bool) -> str:
    if not checks_ok:
        return "stopped"
    return decide(top, target, target, cut, groups).verdict


def word_ok(people: int, correct_pass: int, correct_n: int, wrong_pass: int, wrong_n: int) -> bool:
    if people < MIN_PEOPLE or correct_n < MIN_TRIES or wrong_n < 1:
        return False
    return (correct_pass / correct_n >= CORRECT_MIN) and (wrong_pass / wrong_n <= WRONG_MAX)


def rates(rows: list[dict]) -> dict:
    def take(kind: str) -> tuple[int, int]:
        xs = [r for r in rows if r["kind"] == kind]
        return sum(r["verdict"] == PASS for r in xs), len(xs)

    c_pass, c_n = take("correct")
    w_pass, w_n = take("wrong")
    n_pass, n_n = take("non_sign")
    return {"correct_pass": c_pass, "correct_n": c_n,
            "wrong_pass": w_pass, "wrong_n": w_n,
            "non_pass": n_pass, "non_n": n_n,
            "correct_ok": c_n > 0 and c_pass / c_n >= CORRECT_MIN,
            "wrong_ok": w_n > 0 and w_pass / w_n <= WRONG_MAX,
            "non_ok": n_n > 0 and n_pass / n_n <= NON_MAX}


def npz_for(item: dict, kind: str) -> Path:
    return NPZ_ROOT / kind / item["person"] / f"{item['word']}_{item['path'].stem}.npz"


def ensure_npz(item: dict) -> tuple[Path, Path]:
    sign_path, still_path = npz_for(item, "sign"), npz_for(item, "still")
    if sign_path.exists() and still_path.exists():
        return sign_path, still_path
    lm = read_csv(item["path"])
    if not sign_path.exists():
        save_npz(to_clip(lm), sign_path)
    if not still_path.exists():
        save_npz(to_clip(lm, repeat_first=40), still_path)
    return sign_path, still_path


CACHE = LEARNING / "data" / "unseen" / "cache.jsonl"


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    out = {}
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["path"]] = {"ok": row["ok"], "top": row["top"]}
    return out


def score_all(items: list[dict], groups: list[dict], cut: float) -> list[dict]:
    from scorer.points import load_npz
    from scorer.recogniser import Recogniser

    labels = sorted({it["label"] for it in items})
    s = load_settings()
    cache = load_cache()
    prepared = []
    for it in items:
        prepared.append((it, *ensure_npz(it)))
    rec = Recogniser.from_settings(s, top=5)
    rec.start()
    if not rec.ready:
        raise SystemExit(f"the word model is not running ({rec.state} {rec.error})")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for i, (it, sign_npz, still_npz) in enumerate(prepared):
            for npz in (sign_npz, still_npz):
                key = str(npz)
                if key in cache:
                    continue
                clip = load_npz(npz)
                ok = checks.framing(clip).ok and checks.movement(clip).ok
                top: list = []
                if ok:
                    assert rec is not None
                    answer = rec.score(npz)
                    if not answer.get("ok"):
                        raise RuntimeError(f"{npz.name}: {answer.get('error')}")
                    top = answer["top"]
                cache[key] = {"ok": ok, "top": top}
                with CACHE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"path": key, "ok": ok, "top": top}) + "\n")
            signed = cache[str(sign_npz)]
            still = cache[str(still_npz)]
            wrong = other_label(it["label"], labels, groups)
            rows.append({"kind": "correct", "person": it["person"], "label": it["label"],
                         "target": it["label"], "verdict": verdict_of(signed["top"], it["label"], groups, cut, signed["ok"])})
            rows.append({"kind": "wrong", "person": it["person"], "label": it["label"],
                         "target": wrong, "verdict": verdict_of(signed["top"], wrong, groups, cut, signed["ok"])})
            rows.append({"kind": "non_sign", "person": it["person"], "label": it["label"],
                         "target": it["label"], "verdict": verdict_of(still["top"], it["label"], groups, cut, still["ok"])})
            if (i + 1) % 50 == 0 or i + 1 == len(items):
                print(f"scored {i + 1} of {len(items)}", flush=True)
    finally:
        rec.close()
    return rows


def fill_tested(rows: list[dict], groups: list[dict], cut: float) -> list[dict]:
    """One row per lesson gloss whose sign was in this test."""
    words = list(csv.DictReader((LEARNING / "content" / "words.csv").open(encoding="utf-8", newline="")))
    by_label: dict[str, list[dict]] = {}
    for r in words:
        if r["model_label"]:
            by_label.setdefault(r["model_label"], []).append(r)
    plan = json.loads((LEARNING / "content" / "lessons.json").read_text(encoding="utf-8"))
    lesson_glosses = [g for u in plan["units"] for lesson in u["lessons"] for g in lesson["words"]]
    gloss_row = {r["gloss"]: r for r in words}
    out = []
    for gloss in lesson_glosses:
        label = gloss_row[gloss]["model_label"]
        accepted = same_sign(label, groups)
        correct = [r for r in rows if r["kind"] == "correct" and r["label"] in accepted]
        wrong = [r for r in rows if r["kind"] == "wrong" and r["target"] in accepted]
        if not correct:
            continue
        c_pass = sum(r["verdict"] == PASS for r in correct)
        w_pass = sum(r["verdict"] == PASS for r in wrong)
        people = len({r["person"] for r in correct})
        yes = word_ok(people, c_pass, len(correct), w_pass, len(wrong))
        out.append({
            "gloss": gloss,
            "tested_on": "2026-12-15",
            "people": people,
            "tries": len(correct),
            "passed": c_pass,
            "result": "yes" if yes else "no",
            "note": (f"8 people the model never saw, cutoff {cut:g}%. "
                     f"correct {c_pass}/{len(correct)}, wrong-sign passes {w_pass}/{len(wrong)}. "
                     f"verified if at least {MIN_PEOPLE} people and {MIN_TRIES} tries, "
                     f"correct passes >= {CORRECT_MIN:.0%}, wrong-sign passes <= {WRONG_MAX:.0%}"),
        })
    return out


def write_tested(rows: list[dict]) -> None:
    with TESTED.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["gloss", "tested_on", "people", "tries", "passed", "result", "note"])
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    s = load_settings()
    groups = load_groups(s.same_sign)
    items = clips()
    print(f"{len(items)} clips, {len(test_people())} people, cutoff {s.not_sure_pct:g}%", flush=True)
    rows = score_all(items, groups, s.not_sure_pct)
    summary = rates(rows)
    summary.update({"cutoff": s.not_sure_pct, "people": test_people(), "clips": len(items),
                    "correct_min": CORRECT_MIN, "wrong_max": WRONG_MAX, "non_max": NON_MAX,
                    "non_sign_kind": "each person's first frame held still for 40 frames"})
    tested = fill_tested(rows, groups, s.not_sure_pct)
    summary["words_verified"] = sum(r["result"] == "yes" for r in tested)
    summary["words_measured"] = len(tested)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"summary": summary, "per_try": rows, "tested": tested}, indent=1), encoding="utf-8")
    write_tested(tested)
    print(json.dumps(summary, indent=1))
    print(f"verified {summary['words_verified']} of {summary['words_measured']} lesson words -> {TESTED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
