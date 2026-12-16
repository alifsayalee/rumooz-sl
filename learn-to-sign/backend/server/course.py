"""The course as the web page sees it: lessons.json + words.csv + the per-word evidence, joined by HFAD gloss.

Every lesson word is shown. A word is "graded" (the camera try gets pass / not sure / try again) when
results/word_evidence.csv keeps grading on for its sign at the app's cut-off; otherwise the learner records
and compares with the teacher, with no verdict. The learner is never shown which is which, or why."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

LEARNING = Path(__file__).resolve().parents[2]
CONTENT = LEARNING / "content"
EVIDENCE = LEARNING / "results" / "word_evidence.csv"
SAME_SIGN = LEARNING.parent / "sign-to-text" / "configs" / "demo" / "same_sign.json"


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plain(word: str) -> str:
    """The word without the sign list's own marks: 'who [sentences]' -> 'who', 'how [sentences] #4324' -> 'how'."""
    return re.sub(r"\s*(\[[^\]]*\]|#\d+)", "", word).strip()


class Course:
    def __init__(self, content: Path = CONTENT, evidence: Path = EVIDENCE, cut: float = 60.0):
        self.words = {r["gloss"]: r for r in _rows(content / "words.csv")}
        self.grading = self._grading(evidence, cut)
        self.tested = {r["gloss"]: r for r in _rows(content / "tested.csv")}
        self.plan = json.loads((content / "lessons.json").read_text(encoding="utf-8"))
        no_label = [g for g in self.glosses() if g not in self.words or not self.words[g]["model_label"]]
        if no_label:
            raise ValueError(f"lessons.json asks learners to sign words the recogniser cannot score: {no_label}")
        unknown = [g for g in self.glosses("watch") if g not in self.words]
        if unknown:
            raise ValueError(f"lessons.json shows videos that are not in words.csv: {unknown}")

    @staticmethod
    def _grading(evidence: Path, cut: float) -> dict[str, bool] | None:
        """model label -> grading on at this cut-off (labels of one sign share their group's row); None if the
        evidence file is missing, and then every word with a model label is graded."""
        rows = _rows(evidence)
        if not rows:
            return None
        col = f"grading_{cut:g}" if f"grading_{cut:g}" in rows[0] else "grading_60"
        on = {r["label"]: r[col] == "on" for r in rows}
        if SAME_SIGN.exists():
            for g in json.loads(SAME_SIGN.read_text(encoding="utf-8")).get("groups", []):
                for token in g["tokens"]:
                    if g["show"] in on:
                        on.setdefault(token, on[g["show"]])
        return on

    def graded(self, gloss: str) -> bool:
        label = self.words[gloss]["model_label"]
        if not label:
            return False
        return True if self.grading is None else self.grading.get(label, False)

    def lessons(self) -> list[dict]:
        return [lesson for u in self.plan["units"] for lesson in u["lessons"]]

    def glosses(self, part: str = "words") -> list[str]:
        """part="words": signs the learner signs (scored); part="watch": sentences only watched."""
        return [g for lesson in self.lessons() for g in lesson.get(part, [])]

    def word(self, gloss: str) -> dict:
        r = self.words[gloss]
        t = self.tested.get(gloss, {})
        shown = r["meanings"].split("|")[0].strip() if r["kind"] == "sentence" else plain(r["word"])
        return {"gloss": gloss, "word": shown, "urdu": r["urdu"], "roman_urdu": r["roman_urdu"],
                "meanings": r["meanings"], "model_label": r["model_label"],
                "in_unseen_people_test": r["in_unseen_people_test"] == "1",
                "people_in_training": int(r["people_in_training"] or 0),
                "tested": t.get("result", ""), "graded": self.graded(gloss), "video": f"/api/video/{gloss}"}

    def verified(self) -> set[str]:
        """Glosses that passed the unseen-people check (content/tested.csv, result yes)."""
        return {g for g, r in self.tested.items() if (r.get("result") or "").strip().lower() == "yes"}

    def as_dict(self) -> dict:
        """Every unit and lesson as planned; each word says whether its camera try is graded."""
        units = []
        for u in self.plan["units"]:
            lessons = [{**lesson, "words": [self.word(g) for g in lesson["words"]],
                        "watch": [self.word(g) for g in lesson.get("watch", [])]} for lesson in u["lessons"]]
            units.append({**{k: v for k, v in u.items() if k != "lessons"}, "lessons": lessons})
        return {"status": "Graded words follow results/word_evidence.csv.", "units": units}
