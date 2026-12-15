"""The course as the web page sees it: lessons.json + words.csv + tested.csv, joined by HFAD gloss."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

CONTENT = Path(__file__).resolve().parents[2] / "content"     # learn-to-sign/content


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plain(word: str) -> str:
    """The word without the sign list's own marks: 'who [sentences]' -> 'who', 'how [sentences] #4324' -> 'how'."""
    return re.sub(r"\s*(\[[^\]]*\]|#\d+)", "", word).strip()


class Course:
    def __init__(self, content: Path = CONTENT):
        self.words = {r["gloss"]: r for r in _rows(content / "words.csv")}
        self.tested = {r["gloss"]: r for r in _rows(content / "tested.csv")}
        self.plan = json.loads((content / "lessons.json").read_text(encoding="utf-8"))
        no_label = [g for g in self.glosses() if g not in self.words or not self.words[g]["model_label"]]
        if no_label:
            raise ValueError(f"lessons.json asks learners to sign words the recogniser cannot score: {no_label}")
        unknown = [g for g in self.glosses("watch") if g not in self.words]
        if unknown:
            raise ValueError(f"lessons.json shows videos that are not in words.csv: {unknown}")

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
                "tested": t.get("result", ""), "video": f"/api/video/{gloss}"}

    def verified(self) -> set[str]:
        """Glosses that passed the unseen-people check (content/tested.csv, result yes)."""
        return {g for g, r in self.tested.items() if (r.get("result") or "").strip().lower() == "yes"}

    def as_dict(self) -> dict:
        """The course the demo shows: a lesson keeps only its verified words, and is hidden if it has none."""
        ok = self.verified()
        units = []
        for u in self.plan["units"]:
            lessons = []
            for lesson in u["lessons"]:
                words = [g for g in lesson["words"] if g in ok]
                if not words:
                    continue
                lessons.append({**lesson, "words": [self.word(g) for g in words],
                                "watch": [self.word(g) for g in lesson.get("watch", [])]})
            if lessons:
                units.append({**{k: v for k, v in u.items() if k != "lessons"}, "lessons": lessons})
        return {"status": "Demo lessons show only words that passed on people the model never saw.",
                "units": units}
