"""Before the recogniser is asked: is there a person in the picture, and did they sign?

The recogniser always names some word, even for a clip of someone scratching their nose. So a try is
only scored when it passes two checks; otherwise the learner is told what to fix and no score is given.

1. FRAMING: enough frames, shoulders visible, at least one hand found.
2. MOVEMENT: a hand rose from rest and came down again. This is Ali's cut rule (`segment_sign` in
   sign-to-text/scripts/psl_sent/psl_data_common.py), imported, not copied: heights are measured in
   shoulder widths, so the rule does not depend on how far the learner stands from the camera.

The limits are the team's existing ones (Ali's laptop test and cut rule, measured on dictionary and HFAD
clips). How well they separate signing from not-signing on LEARNER recordings is still to be measured
(learn-to-sign/README.md, "What is measured, what is not").
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np

from .config import SIGN_TO_TEXT
from .points import Clip

if str(SIGN_TO_TEXT / "scripts" / "psl_sent") not in sys.path:
    sys.path.insert(0, str(SIGN_TO_TEXT / "scripts" / "psl_sent"))

import psl_data_common as C  # noqa: E402

MIN_FRAMES = 8            # Ali's camera test: fewer = "too short"
MAX_SECONDS = 10.0        # one word; Ali's camera test stops at 8 s
MIN_BODY_SHARE = 0.5      # shoulders must be found in at least half the frames (segment_sign's own limit)
MIN_HAND_FRAMES = 6       # Ali's live test: fewer frames with a hand = no sign

MESSAGES = {
    "too_short": "That was too short. Press record, sign the word, then stop.",
    "too_long": "That was too long. Sign one word at a time.",
    "no_body": "We can't see your shoulders. Step back so your head, shoulders and hands are in the picture.",
    "no_hands": "We couldn't see your hands. Keep both hands inside the picture, with light in front of you.",
    "no_motion": "We didn't see a sign. Start with your hands down, sign the word, then put your hands down.",
    "no_rest_seen": "Start and finish with your hands down by your sides, still inside the picture.",
}


@dataclass
class Check:
    ok: bool
    code: str = "ok"
    details: dict = field(default_factory=dict)

    @property
    def message(self) -> str:
        return MESSAGES.get(self.code, "")

    def as_dict(self) -> dict:
        return {"ok": self.ok, "code": self.code, "message": self.message, "details": self.details}


def hand_frames(clip: Clip) -> int:
    return int(C.hands_found(clip.xy75).any(axis=1).sum())


def body_share(clip: Clip) -> float:
    shoulders = clip.xy75[:, [C.L_SHOULDER, C.R_SHOULDER], 0]
    return float(np.isfinite(shoulders).all(axis=1).mean()) if clip.n_frames else 0.0


def framing(clip: Clip) -> Check:
    seconds = float(clip.t_ms[-1] - clip.t_ms[0]) / 1000.0 if clip.n_frames else 0.0
    details = {"frames": clip.n_frames, "seconds": round(seconds, 2), "body_share": round(body_share(clip), 2),
               "hand_frames": hand_frames(clip)}
    if clip.n_frames < MIN_FRAMES:
        return Check(False, "too_short", details)
    if seconds > MAX_SECONDS:
        return Check(False, "too_long", details)
    if details["body_share"] < MIN_BODY_SHARE:
        return Check(False, "no_body", details)
    if details["hand_frames"] < MIN_HAND_FRAMES:
        return Check(False, "no_hands", details)
    return Check(True, "ok", details)


TOO_CLOSE = ("Your elbows were out of the picture. Sit back so the camera sees you down to the waist, "
             "like the teacher, then sign again.")


def too_close(clip: Clip) -> bool:
    """In at least half the frames an elbow or a shoulder is outside the picture: the learner sits too close.
    The recogniser learned from people filmed head to waist. HFAD videos cropped like a learner close to a
    laptop (shoulders at the bottom edge) passed 12 of 40 times instead of 40 of 40 (results/framing_ablation.jsonl)."""
    if not clip.n_frames:
        return False
    p = clip.xy75[:, [C.L_SHOULDER, C.R_SHOULDER, 13, 14], :]
    out = (p[..., 1] > 1.0) | (p[..., 0] < 0.0) | (p[..., 0] > 1.0)
    return bool(out.any(axis=1).mean() >= 0.5)


def movement(clip: Clip) -> Check:
    """A hand went up from rest (Ali's cut rule, one sign per clip, so repeats=False)."""
    seg = C.segment_sign(clip.xy75, fps=clip.fps, width=clip.width, height=clip.height, repeats=False)
    details = {"sign_start": seg["sign_start"], "sign_end": seg["sign_end"], "runs": len(seg["runs"]),
               "note": seg["note"], "reason": seg["reason"]}
    if seg["segment_ok"] or seg["reason"] == "uneven_runs":     # uneven runs: a sign was seen, only the cut is unsure
        return Check(True, "ok", details)
    code = {"no_pose": "no_body", "no_hand_seen": "no_hands"}.get(seg["reason"], seg["reason"] or "no_motion")
    return Check(False, code if code in MESSAGES else "no_motion", details)
