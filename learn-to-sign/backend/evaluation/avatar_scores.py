r"""Show the avatar's signs to the learner page's scorer: does the word model recognise Waleed's avatar?

    python -m evaluation.avatar_scores [--frames ../data/avatar_frames] [--cut 60]

Step 2 of "avatar videos shown to the recogniser". Step 1 records the avatar signing each word
(evaluation/avatar_record.mjs, run from text-to-sign/tests/system), one folder of 25 fps jpg frames per word plus
index.csv. For every recorded word this script does what the app does with a learner's try:
points (MediaPipe) -> framing check -> movement check -> word model top 5 -> decision, and it applies the decision
at the app's current cut-off and at --cut (default 60 %).

Writes results/avatar_recogniser.csv (one row per word) and results/avatar_recogniser.md (the counts).
The points of each word are kept beside its frames (<frames>/<label>.npz) and reused on the next run (--redo to
read the frames again). Without the word model on this computer only the checks are run and the table says so.

The avatar is not a person: a word the model does not pass may be the avatar's sign (clip, hand size, speed) or
the model's limit on a new kind of signer. Words the app spelled letter by letter are counted apart, since the word
model was never trained on fingerspelling.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scorer import checks
from scorer.config import LEARNING, load_settings
from scorer.decide import PASS, decide, load_groups
from scorer.points import Clip, extract, load_npz, save_npz

FPS = 25.0
STOPPED, NO_MODEL = "stopped", "no_model"


@dataclass
class Word:
    word: str
    label: str
    folder: str
    how: str
    checks_ok: bool = False
    check_code: str = ""
    hand_frames: int = 0
    frames: int = 0
    top: list = field(default_factory=list)


def read_index(frames_dir: Path) -> list[Word]:
    with (frames_dir / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        return [Word(r["word"], r["model_label"], r.get("folder") or "", r.get("how") or "") for r in csv.DictReader(f)]


def frames_of(folder: Path) -> list[np.ndarray]:
    import cv2
    files = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
    frames = [cv2.imread(str(p)) for p in files]
    if not frames or any(f is None for f in frames):
        raise ValueError(f"cannot read the frames in {folder}")
    return frames


def points(frames_dir: Path, w: Word, task_model: Path, redo: bool) -> tuple[Clip, Path]:
    npz = frames_dir / f"{w.folder}.npz"
    if npz.exists() and not redo:
        return load_npz(npz), npz
    frames = frames_of(frames_dir / w.folder)
    t_ms = np.arange(len(frames), dtype=np.float64) * 1000.0 / FPS
    clip = extract(frames, t_ms, FPS, task_model)
    return clip, save_npz(clip, npz)


def verdict(w: Word, cut: float, groups: list[dict], model: bool) -> str:
    if not w.folder:
        return w.how or "not recorded"
    if not w.checks_ok:
        return STOPPED
    if not model:
        return NO_MODEL
    return decide(w.top, w.label, w.word, cut, groups).verdict


def rows(words: list[Word], cuts: list[float], groups: list[dict], model: bool) -> list[dict]:
    out = []
    for w in words:
        r = {"word": w.word, "model_label": w.label, "how": w.how, "frames": w.frames, "checks_ok": w.checks_ok,
             "check": w.check_code, "hand_frames": w.hand_frames}
        for k in range(5):
            lab, pct = (w.top[k] if k < len(w.top) else ("", ""))
            r[f"top{k + 1}"], r[f"top{k + 1}_pct"] = lab, (round(float(pct), 1) if pct != "" else "")
        rank = decide(w.top, w.label, w.word, 0, groups).target_rank if w.top else None
        r["target_rank"] = rank if rank is not None else ""
        for c in cuts:
            r[f"verdict_at_{c:g}"] = verdict(w, c, groups, model)
        out.append(r)
    return out


def counts(table: list[dict], cut: float, spelled: bool) -> dict[str, int]:
    keep = [r for r in table if (r["how"] != "clip") == spelled and r["frames"]]
    out = {"words": len(keep)}
    for v in (PASS, "not_sure", "try_again", STOPPED, NO_MODEL):
        out[v] = sum(r[f"verdict_at_{cut:g}"] == v for r in keep)
    out["in_top5"] = sum(r["target_rank"] != "" for r in keep)
    return out


def markdown(table: list[dict], cuts: list[float], model: bool, avatar_note: str) -> str:
    def pct(a: int, b: int) -> str:
        return f"{a} ({100 * a / b:.0f}%)" if b else "-"

    out = ["# Avatar signs shown to the word model", "", avatar_note, ""]
    if not model:
        out += ["**The word model is not installed on this computer, so only the framing and movement checks ran.**",
                ""]
    out += ["| cut-off | signed from | words | passed | not sure | try again | stopped by checks | checks ok, not scored "
            "| right word in top 5 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for c in cuts:
        for spelled, name in ((False, "word clip"), (True, "spelled / other")):
            n = counts(table, c, spelled)
            if not n["words"]:
                continue
            out.append(f"| {c:g}% | {name} | {n['words']} | {pct(n[PASS], n['words'])} | "
                       f"{pct(n['not_sure'], n['words'])} | {pct(n['try_again'], n['words'])} | "
                       f"{pct(n[STOPPED], n['words'])} | {pct(n[NO_MODEL], n['words'])} | {pct(n['in_top5'], n['words'])} |")
    missing = [r["word"] for r in table if not r["frames"]]
    if missing:
        out += ["", f"Not recorded (the app played nothing or failed): {', '.join(missing)}"]
    last = f"verdict_at_{cuts[-1]:g}"
    out += ["", f"Per word (verdict at {cuts[-1]:g}%): word, verdict, model's first answer and share", "",
            "| word | verdict | first answer | share |", "|---|---|---|---|"]
    out += [f"| {r['word']} | {r[last]} | {r['top1']} | {r['top1_pct']} |" for r in table if r["frames"]]
    return "\n".join(out) + "\n"


def main() -> int:
    s = load_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default=str(LEARNING / "data" / "avatar_frames"))
    ap.add_argument("--cut", type=float, default=60.0, help="second cut-off to report (the app's own is also shown)")
    ap.add_argument("--out", default=str(LEARNING / "results" / "avatar_recogniser"))
    ap.add_argument("--redo", action="store_true", help="read the frames again instead of reusing the saved points")
    args = ap.parse_args()
    frames_dir = Path(args.frames)
    words = read_index(frames_dir)

    from scorer.recogniser import Recogniser
    rec = Recogniser.from_settings(s)
    rec.start()
    model = rec.ready
    if not model:
        print(f"word model not running ({rec.state} {rec.error}): only the checks will run")
    try:
        for i, w in enumerate(words, 1):
            if not w.folder:
                continue
            clip, npz = points(frames_dir, w, s.task_model, args.redo)
            w.frames = clip.n_frames
            w.hand_frames = checks.hand_frames(clip)
            for check in (checks.framing, checks.movement):
                c = check(clip)
                if not c.ok:
                    w.check_code = c.code
                    break
            w.checks_ok = not w.check_code
            if model:                   # scored even when a check stops it, to see what the model makes of it
                answer = rec.score(npz)
                if not answer.get("ok"):
                    raise RuntimeError(f"{w.word}: {answer.get('error')}")
                w.top = answer["top"]
            first = f"{w.top[0][0]} {float(w.top[0][1]):.0f}%" if w.top else "-"
            print(f"{i}/{len(words)} {w.word}: checks {'ok' if w.checks_ok else w.check_code}, first {first}")
    finally:
        rec.close()

    groups = load_groups(s.same_sign)
    cuts = sorted({float(s.not_sure_pct), float(args.cut)})
    table = rows(words, cuts, groups, model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0].keys()) if table else ["word"])
        wr.writeheader()
        wr.writerows(table)
    note = (f"{sum(1 for w in words if w.folder)} words recorded from {frames_dir.name}/index.csv; the app's cut-off "
            f"is {s.not_sure_pct:g}%.")
    text = markdown(table, cuts, model, note)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
