r"""Top 5 answers and shares for the 853 unseen clips, and what each cut-off would do.

    cd learn-to-sign\backend
    ..\.venv\Scripts\python -m evaluation.export_top5

Needs no model run: evaluation.unseen_passes already asked the word model for the top 5 of every clip
and kept them in data/unseen/cache.jsonl. This script only reads that file. If the file is missing or
incomplete, run `python -m evaluation.unseen_passes` first.

Writes
    results/unseen_top5.csv     one row per clip: checks, the top 5 labels with shares, and the verdicts
                                at the current cut-off for the correct word and for the hardest wrong word
    results/unseen_cutoffs.md   for each cut-off: how many correct signs pass, how many hardest-wrong signs
                                pass, how many are "not sure"; and how often the first answer is right
                                for each band of share, so the cut-off is chosen from data

"Hardest wrong word" for a clip is the model's best answer that is not the signed word (or the same sign
under another name). Asking the clip as that word is the hardest wrong-sign test: it passes only when the
model's first answer is that other word with a share at or above the cut-off.
"""
from __future__ import annotations

import csv
import json

from scorer.config import LEARNING, load_settings
from scorer.decide import PASS, NOT_SURE, decide, load_groups, same_sign

from evaluation.unseen_passes import CACHE, clips, load_cache, npz_for

OUT_CSV = LEARNING / "results" / "unseen_top5.csv"
OUT_MD = LEARNING / "results" / "unseen_cutoffs.md"
CUTS = [20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80]
BANDS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]


def hardest_wrong(top: list, label: str, groups: list[dict]) -> str:
    accepted = same_sign(label, groups)
    return next((str(lab) for lab, _ in top if lab not in accepted), "")


def clip_rows(items: list[dict], cache: dict[str, dict], groups: list[dict], cut: float) -> list[dict]:
    """One row per clip. items: dicts with person, word, label, and the npz paths sign / still."""
    rows = []
    for it in items:
        got = cache.get(str(it["sign"]))
        still = cache.get(str(it["still"]))
        if got is None or still is None:
            raise SystemExit(f"no cached answer for {it['sign']}: run `python -m evaluation.unseen_passes` first")
        top = got["top"] if got["ok"] else []
        wrong = hardest_wrong(top, it["label"], groups)
        row = {"person": it["person"], "word": it["word"], "label": it["label"], "checks_ok": got["ok"]}
        for k in range(5):
            row[f"top{k + 1}"] = str(top[k][0]) if k < len(top) else ""
            row[f"top{k + 1}_pct"] = round(float(top[k][1]), 1) if k < len(top) else ""
        d = decide(top, it["label"], it["word"], cut, groups) if got["ok"] else None
        row["target_rank"] = (d.target_rank or "") if d else ""
        row["verdict"] = d.verdict if d else "stopped"
        row["hardest_wrong"] = wrong
        row["hardest_wrong_verdict"] = (decide(top, wrong, wrong, cut, groups).verdict
                                        if got["ok"] and wrong else "stopped")
        row["still_checks_ok"] = still["ok"]
        rows.append(row)
    return rows


def _top(row: dict) -> list[list]:
    return [[row[f"top{k}"], float(row[f"top{k}_pct"])] for k in range(1, 6) if row[f"top{k}"] != ""]


def sweep(rows: list[dict], groups: list[dict]) -> list[dict]:
    out = []
    n = len(rows)
    for cut in CUTS:
        c_pass = w_pass = unsure = 0
        for r in rows:
            if not r["checks_ok"]:
                continue
            top = _top(r)
            v = decide(top, r["label"], r["word"], cut, groups).verdict
            c_pass += v == PASS
            unsure += v == NOT_SURE
            if r["hardest_wrong"]:
                w_pass += decide(top, r["hardest_wrong"], r["hardest_wrong"], cut, groups).verdict == PASS
        out.append({"cut": cut, "correct_pass": c_pass, "wrong_pass": w_pass, "not_sure": unsure, "n": n})
    return out


def bands(rows: list[dict], groups: list[dict]) -> list[dict]:
    out = []
    for lo, hi in BANDS:
        inside = [r for r in rows if r["checks_ok"] and r["top1"] != "" and lo <= float(r["top1_pct"]) < hi]
        right = sum(r["top1"] in same_sign(r["label"], groups) for r in inside)
        out.append({"band": f"{lo}-{min(hi, 100)}%", "clips": len(inside), "first_right": right})
    return out


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def write(rows: list[dict], cuts: list[dict], bs: list[dict], cut_now: float) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    stopped = sum(not r["checks_ok"] for r in rows)
    lines = [
        "# Top 5 answers on the 853 unseen clips",
        "",
        f"{n} clips of 8 people the model never saw. {stopped} stopped at the framing or movement check "
        "and were not scored. Made by `python -m evaluation.export_top5` from the answers that "
        "`evaluation.unseen_passes` kept. Every clip's top 5 is in `unseen_top5.csv`.",
        "",
        "## What each cut-off would do",
        "",
        "Correct = the clip asked as the word that was signed. Hardest wrong = the clip asked as the model's "
        "best other word. Both out of all clips.",
        "",
        "| Cut-off | Correct signs pass | Hardest wrong passes | Not sure |",
        "|---|---|---|---|",
    ]
    for c in cuts:
        mark = " (now)" if c["cut"] == cut_now else ""
        lines.append(f"| {c['cut']}%{mark} | {c['correct_pass']} = {pct(c['correct_pass'], n)} | "
                     f"{c['wrong_pass']} = {pct(c['wrong_pass'], n)} | {c['not_sure']} = {pct(c['not_sure'], n)} |")
    lines += [
        "",
        "## What a share means",
        "",
        "For clips whose first answer has a share in each band: how often that first answer is the sign "
        "that was made.",
        "",
        "| First answer's share | Clips | First answer right |",
        "|---|---|---|",
    ]
    for b in bs:
        lines.append(f"| {b['band']} | {b['clips']} | {b['first_right']} = {pct(b['first_right'], b['clips'])} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    s = load_settings()
    groups = load_groups(s.same_sign)
    if not CACHE.exists():
        raise SystemExit(f"no saved answers at {CACHE}: run `python -m evaluation.unseen_passes` first")
    cache = load_cache()
    items = []
    for it in clips():
        items.append({**it, "sign": npz_for(it, "sign"), "still": npz_for(it, "still")})
    rows = clip_rows(items, cache, groups, s.not_sure_pct)
    cuts = sweep(rows, groups)
    bs = bands(rows, groups)
    write(rows, cuts, bs, s.not_sure_pct)
    now = next(c for c in cuts if c["cut"] == s.not_sure_pct) if s.not_sure_pct in CUTS else None
    print(f"{len(rows)} clips -> {OUT_CSV}")
    if now:
        print(f"at {s.not_sure_pct:g}%: correct pass {now['correct_pass']}, hardest wrong pass {now['wrong_pass']}")
    print(f"cut-off table -> {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
