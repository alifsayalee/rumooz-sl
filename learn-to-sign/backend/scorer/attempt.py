"""One try, start to end: video -> points -> framing check -> movement check -> recogniser -> decision.

The video itself is never kept: only the points file (data/tries/<time>_<word>.npz) and one log line
(data/tries/tries.jsonl) are written. The log is what the scorer evaluation reads later.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from . import checks
from .cut import sign_part
from .config import Settings
from .decide import decide, load_groups
from .points import Clip, as_overlay, extract, read_video, save_npz
from .recogniser import Recogniser

NO_SIGN, NO_MODEL, ERROR = "no_sign", "no_model", "error"


def points_from_video(video: Path, s: Settings) -> Clip:
    frames, t_ms, fps = read_video(video)
    return extract(frames, t_ms, fps, s.task_model)


def run(video: Path, word: str, target_label: str, s: Settings, recogniser: Recogniser,
        points: Callable[[Path, Settings], Clip] = points_from_video, session: str = "learn",
        person: str = "") -> dict:
    """word: what the learner sees (e.g. "mother"); target_label: the recogniser's label for that sign;
    session: "learn" (normal use) or, in a test recording session, "sign" / "non_sign" (what the person did);
    person: in a test session, who signed (from ?person=), so results can be reported per person."""
    t0 = time.perf_counter()
    out: dict = {"word": word, "target_label": target_label, "session": session, "person": person,
                 "verdict": ERROR, "message": "",
                 "checks": {},
                 "top": [], "decision": None, "points_file": None, "ms": {}}
    try:
        clip = points(video, s)
        out["ms"]["points"] = round((time.perf_counter() - t0) * 1000)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe = "".join(ch if ch.isalnum() else "-" for ch in word)[:40]
        npz = save_npz(clip, Path(s.tries_dir) / f"{stamp}_{safe}.npz")
        out["points_file"] = npz.name
        out["overlay"] = as_overlay(clip)

        for name, check in (("framing", checks.framing), ("movement", checks.movement)):
            c = check(clip)
            out["checks"][name] = c.as_dict()
            if not c.ok:
                out.update(verdict=NO_SIGN, message=checks.TOO_CLOSE if checks.too_close(clip) else c.message)
                return _finish(out, s, t0)

        if not recogniser.ready:
            out.update(verdict=NO_MODEL, message="Your sign was recorded and the checks passed, but the word "
                                                 "model is not installed on this computer, so it was not scored.")
            return _finish(out, s, t0)

        t1 = time.perf_counter()
        part, span = sign_part(clip)                     # the sign without the rest around it (scorer/cut.py)
        out["cut"] = list(span) if span else None
        answer = recogniser.score(npz if span is None else save_npz(part, npz.with_name(npz.stem + ".sign.npz")))
        out["ms"]["model"] = round((time.perf_counter() - t1) * 1000)
        if not answer.get("ok"):
            raise RuntimeError(answer.get("error", "the recogniser gave no answer"))
        out["top"] = answer["top"]
        d = decide(answer["top"], target_label, word, s.not_sure_pct, load_groups(s.same_sign))
        out.update(verdict=d.verdict, message=d.message, decision=d.as_dict())
        if d.verdict != "pass" and checks.too_close(clip):          # the likely reason: say how to fix it
            out.update(message=checks.TOO_CLOSE, tip="too_close")
    except Exception as e:  # noqa: BLE001  (the learner sees a plain message; the log keeps the error)
        out.update(verdict=ERROR, message="Something went wrong reading that try. Please try again.",
                   error=f"{type(e).__name__}: {e}")
    return _finish(out, s, t0)


def _finish(out: dict, s: Settings, t0: float) -> dict:
    out["ms"]["total"] = round((time.perf_counter() - t0) * 1000)
    out["not_sure_pct"] = s.not_sure_pct
    log = Path(s.tries_dir) / "tries.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    line = {k: v for k, v in out.items() if k != "overlay"}       # the points are in the .npz already
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **line}, ensure_ascii=False) + "\n")
    return out


def display(label: str) -> str:
    """A recogniser label as a word to show: drop the dataset prefix ("w34:i" -> "i") and underscores."""
    return label.split(":", 1)[-1].replace("_", " ").strip()


def recognise(video: Path, s: Settings, recogniser: Recogniser, urdu: dict[str, str] | None = None,
              points: Callable[[Path, Settings], Clip] = points_from_video) -> dict:
    """Sign to text for one try: the same checks, cut and word model as a lesson try, with no target word.
    The first answer is shown when its share reaches the app's cut-off; below it, "not sure" with the closest
    signs. Labels the team treats as one sign (same_sign.json) are shown as their group's word."""
    t0 = time.perf_counter()
    urdu = urdu or {}
    out: dict = {"session": "recognise", "verdict": ERROR, "message": "", "word": "", "urdu": "",
                 "checks": {}, "top": [], "points_file": None, "ms": {}}
    try:
        clip = points(video, s)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        npz = save_npz(clip, Path(s.tries_dir) / f"{stamp}_recognise.npz")
        out["points_file"] = npz.name
        for name, check in (("framing", checks.framing), ("movement", checks.movement)):
            c = check(clip)
            out["checks"][name] = c.as_dict()
            if not c.ok:
                out.update(verdict=NO_SIGN, message=checks.TOO_CLOSE if checks.too_close(clip) else c.message)
                return _finish(out, s, t0)
        if not recogniser.ready:
            out.update(verdict=NO_MODEL, message="The word model is not installed on this computer.")
            return _finish(out, s, t0)
        part, span = sign_part(clip)
        answer = recogniser.score(npz if span is None else save_npz(part, npz.with_name(npz.stem + ".sign.npz")))
        if not answer.get("ok"):
            raise RuntimeError(answer.get("error", "the recogniser gave no answer"))
        show = {}
        for g in load_groups(s.same_sign):
            for t in g["tokens"]:
                show[t] = g["show"]
        merged: dict[str, float] = {}
        for label, share in answer["top"]:
            key = show.get(label, label)
            merged[key] = merged.get(key, 0.0) + float(share)
        top = sorted(merged.items(), key=lambda kv: -kv[1])[:5]
        out["top"] = [[lab, round(sh, 1), display(lab), urdu.get(lab, "")] for lab, sh in top]
        first, share = top[0]
        if share >= s.not_sure_pct:
            out.update(verdict="word", word=display(first), urdu=urdu.get(first, ""), message="")
        else:
            out.update(verdict="not_sure", message="Not sure which sign that was. The closest ones are below.")
        if out["verdict"] != "word" and checks.too_close(clip):
            out.update(message=checks.TOO_CLOSE)
    except Exception as e:  # noqa: BLE001
        out.update(verdict=ERROR, message="Something went wrong reading that try. Please try again.",
                   error=f"{type(e).__name__}: {e}")
    return _finish(out, s, t0)
