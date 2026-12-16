r"""Measure the scorer on labelled test tries: how often a real sign passes, how often a non-sign passes.

    python -m evaluation.score_tries [--tries data/tries] [--out ../results/score_tries.md] [--cut 60]

Input: the tries saved by the app during TEST recording sessions (page opened with ?test=sign or
?test=non_sign, see learn-to-sign/README.md). Every such try has its points file and the label of what the person
really did. Each try is scored again with the word model now installed (so a new model can be compared on the
same tries), the framing and movement checks are run again, and the decision rule is applied at every
"not sure" cut-off from 0 to 90 %.

For each cut-off the table shows:
    real signs:  passed (good) / not sure / try again / stopped by the checks
    non-signs:   passed (bad: a false pass) / stopped by the checks or not sure or try again (good)
The cut-off to use is the lowest one where false passes are rare enough; a cut-off is chosen on one group of
people and reported on another, never on the same tries (headline numbers are signer-independent only).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from scorer import checks
from scorer.config import LEARNING, load_settings
from scorer.decide import PASS, decide, load_groups
from scorer.cut import sign_part
from scorer.points import load_npz, save_npz
from scorer.recogniser import Recogniser

from evaluation.word_evidence import wilson

CUTS = list(range(0, 100, 10))


@dataclass
class Try:
    session: str          # "sign" or "non_sign"
    word: str
    target_label: str
    checks_ok: bool
    top: list
    person: str = ""      # who signed (?person= in the test session)


def outcome(t: Try, cut: float, groups: list[dict]) -> str:
    """'stopped' (checks), or the decision's verdict at this cut-off."""
    if not t.checks_ok:
        return "stopped"
    return decide(t.top, t.target_label, t.word, cut, groups).verdict


def table(tries: list[Try], groups: list[dict]) -> list[dict]:
    rows = []
    signs = [t for t in tries if t.session == "sign"]
    non = [t for t in tries if t.session == "non_sign"]
    for cut in CUTS:
        s = [outcome(t, cut, groups) for t in signs]
        n = [outcome(t, cut, groups) for t in non]
        rows.append({"cut": cut, "signs": len(s), "sign_pass": s.count(PASS), "sign_not_sure": s.count("not_sure"),
                     "sign_try_again": s.count("try_again"), "sign_stopped": s.count("stopped"),
                     "non_signs": len(n), "non_sign_false_pass": n.count(PASS)})
    return rows


def pct(a: int, b: int) -> str:
    return f"{a} ({100 * a / b:.0f}%)" if b else "-"


def markdown(rows: list[dict], per_word: dict[str, list[int]], cut: float) -> str:
    out = ["| not-sure cut-off | real signs passed | not sure | try again | stopped by checks | non-signs that passed |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['cut']}% | {pct(r['sign_pass'], r['signs'])} | {pct(r['sign_not_sure'], r['signs'])} | "
                   f"{pct(r['sign_try_again'], r['signs'])} | {pct(r['sign_stopped'], r['signs'])} | "
                   f"{pct(r['non_sign_false_pass'], r['non_signs'])} |")
    out += ["", f"Per word at the app's current cut-off ({cut:g}%): passed / tries", "",
            "| word | passed | tries |", "|---|---|---|"]
    out += [f"| {w} | {p} | {n} |" for w, (p, n) in sorted(per_word.items())]
    return "\n".join(out) + "\n"


def per_person(tries: list[Try], cut: float, groups: list[dict]) -> list[dict]:
    """At one cut-off, for each person and for everyone: real signs passed and non-signs passed (false passes),
    each with its Wilson 95% interval. A person is one group; tries of one person are not independent of each
    other, so the per-person rows are the ones to read, and the pooled row only summarises them."""
    rows = []
    people = sorted({t.person or "?" for t in tries})
    for who in people + ["all"]:
        mine = [t for t in tries if who == "all" or (t.person or "?") == who]
        s = [outcome(t, cut, groups) for t in mine if t.session == "sign"]
        n = [outcome(t, cut, groups) for t in mine if t.session == "non_sign"]
        rows.append({"person": who, "signs": len(s), "sign_pass": s.count(PASS),
                     "sign_ci": wilson(s.count(PASS), len(s)), "non_signs": len(n),
                     "non_sign_false_pass": n.count(PASS), "non_ci": wilson(n.count(PASS), len(n))})
    return rows


def people_markdown(rows: list[dict], cut: float) -> str:
    def ci(lo_hi: tuple[float, float], n: int) -> str:
        return f"{100 * lo_hi[0]:.0f}-{100 * lo_hi[1]:.0f}%" if n else "-"
    out = [f"Per person at {cut:g}% (95% Wilson interval)", "",
           "| person | real signs passed | interval | non-signs that passed | interval |", "|---|---|---|---|---|"]
    out += [f"| {r['person']} | {pct(r['sign_pass'], r['signs'])} of {r['signs']} | {ci(r['sign_ci'], r['signs'])} | "
            f"{pct(r['non_sign_false_pass'], r['non_signs'])} of {r['non_signs']} | {ci(r['non_ci'], r['non_signs'])} |"
            for r in rows]
    return "\n".join(out) + "\n"


def load_tries(tries_dir: Path, rec: Recogniser) -> list[Try]:
    log = tries_dir / "tries.jsonl"
    out = []
    for line in log.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("session") not in ("sign", "non_sign") or not e.get("points_file"):
            continue
        npz = tries_dir / e["points_file"]
        clip = load_npz(npz)
        ok = checks.framing(clip).ok and checks.movement(clip).ok
        part, span = sign_part(clip)                 # as the app does (scorer/cut.py)
        scored = npz if span is None else save_npz(part, npz.with_name(npz.stem + ".sign.npz"))
        answer = rec.score(scored) if ok else {"ok": True, "top": []}
        if not answer.get("ok"):
            raise RuntimeError(f"{npz.name}: {answer.get('error')}")
        out.append(Try(e["session"], e["word"], e["target_label"], ok, answer["top"], e.get("person", "")))
    return out


def main() -> int:
    s = load_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tries", default=str(s.tries_dir))
    ap.add_argument("--out", default=str(LEARNING / "results" / "score_tries.md"))
    ap.add_argument("--cut", type=float, default=s.not_sure_pct,
                    help="cut-off for the per-word and per-person tables (default: the app's setting)")
    args = ap.parse_args()
    rec = Recogniser.from_settings(s)
    rec.start()
    if not rec.ready:
        raise SystemExit(f"the word model is not running ({rec.state} {rec.error})")
    try:
        tries = load_tries(Path(args.tries), rec)
    finally:
        rec.close()
    groups = load_groups(s.same_sign)
    per_word: dict[str, list[int]] = {}
    for t in tries:
        if t.session == "sign":
            p = per_word.setdefault(t.word, [0, 0])
            p[0] += outcome(t, args.cut, groups) == PASS
            p[1] += 1
    text = markdown(table(tries, groups), per_word, args.cut) + "\n" + people_markdown(
        per_person(tries, args.cut, groups), args.cut)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
