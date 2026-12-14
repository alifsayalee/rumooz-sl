"""From the recogniser's word scores to what the learner is told.

Rule: the try passes only when the recogniser's FIRST answer, over all the signs it knows, is the target
sign and that answer is sure enough. The scores are never cut down to the lesson's words first, because
then a wrong sign can look right. Example: the target is "water" and the learner signs "milk". Over all
signs the model says milk 70 %, tea 10 %, water 8 %. If milk is not in the lesson and only the lesson's
words are compared, water comes out first and the wrong sign passes. Same-sign labels
(configs/demo/same_sign.json, e.g. father / papa) count as one sign.

    pass       first answer = target, share >= cut-off
    not_sure   first answer below the cut-off: no verdict on the sign, the learner tries again
    try_again  first answer is another sign, share >= cut-off
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PASS, NOT_SURE, TRY_AGAIN = "pass", "not_sure", "try_again"


@dataclass
class Decision:
    verdict: str
    first: str               # recogniser's first answer (label)
    first_pct: float
    target_rank: int | None  # 1 = first; None = not in the answers we got back
    message: str

    def as_dict(self) -> dict:
        return {"verdict": self.verdict, "first": self.first, "first_pct": self.first_pct,
                "target_rank": self.target_rank, "message": self.message}


def load_groups(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))["groups"]


def same_sign(label: str, groups: list[dict]) -> set[str]:
    """Every label that counts as this sign, including the name word_predictor.py shows for the group."""
    for g in groups:
        if label in g["tokens"]:
            return set(g["tokens"]) | {g["show"]}
    return {label}


def decide(top: list[list], target_label: str, word: str, not_sure_pct: float, groups: list[dict]) -> Decision:
    """top: [[label, share %], ...] best first, as word_predictor.py returns it."""
    if not top:
        return Decision(NOT_SURE, "", 0.0, None, f"We couldn't read that try. Please sign \"{word}\" again.")
    accepted = same_sign(target_label, groups)
    first, pct = str(top[0][0]), float(top[0][1])
    rank = next((i + 1 for i, (lab, _) in enumerate(top) if lab in accepted), None)
    if pct < not_sure_pct:
        return Decision(NOT_SURE, first, pct, rank,
                        "We're not sure what that was. Watch the video again and sign a little slower, "
                        "facing the camera.")
    if first in accepted:
        return Decision(PASS, first, pct, rank, f"Yes, that was \"{word}\".")
    return Decision(TRY_AGAIN, first, pct, rank,
                    f"Not yet: that looked like a different sign. Watch \"{word}\" again and copy the hand shape, "
                    "where the hands are, and how they move.")
