r"""Per-word evidence for grading: which of the 755 words the module may grade, and why.

    python -m evaluation.word_evidence --h4 PATH/TO/heldout_decoded.jsonl

Two sets of clips, both from people the model never trained on:
    w34   853 clips, 79 everyday words, 8 people. Answers of the app's model
          (results/w34_top5.jsonl), with this module's framing and movement checks.
    h4    2,301 clips, 721 HFAD words, 3 HFAD people (hfad_m1, person205, person255).
          Answers of Ali's twin model H4_MIX_front_HFAD3_27658 (plan Addendum 75), which has the
          app model's recipe with these 3 people held out. Ali's file is not in git (team rule:
          decoded rows stay out of the repo); pass its path. No points, so no checks on this set.

Every clip is a correct sign. Its verdict at a cut-off:
    pass        first answer is the true word (same-sign labels count as one), share >= cut-off
    not_sure    first answer below the cut-off
    try_again   first answer is another word, share >= cut-off. Had the learner been asked
                THAT word, the module would have passed a wrong sign.
    checks      (w34 only) the module's checks stopped the clip

Per-word rule (learn-to-sign abstract, "Which words are graded"). Grading is on unless:
    rejects   the upper end of the 95% Wilson interval of the word's pass rate is below 80%
    confused  2 or more clips of other words got this word as a confident first answer
Words in both sets pool their tries and confusions.

Writes results/word_evidence.csv (one row per word) and results/word_evidence_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

LEARNING = Path(__file__).resolve().parents[2]
RESULTS = LEARNING / "results"
REPO = LEARNING.parent
SAME_SIGN = REPO / "sign-to-text" / "configs" / "demo" / "same_sign.json"
CUTS = (40.0, 60.0)
MAX_UPPER = 0.80
MIN_CONFUSED = 2


def load_groups() -> dict[str, str]:
    g = json.loads(SAME_SIGN.read_text(encoding="utf-8"))["groups"] if SAME_SIGN.exists() else []
    return {tok: grp["show"] for grp in g for tok in grp["tokens"]}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def read_w34(path: Path, one) -> list[dict]:
    out = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        shares = defaultdict(float)
        for t in r["top"]:
            shares[one(t["label"])] += float(t["share"])
        top = sorted(shares.items(), key=lambda t: -t[1])
        ok = bool(r["framing"]["ok"] and r["movement"]["ok"])
        out.append(dict(set="w34", person=r["person"], ref=one(r["true_label"]), top=top, checks_ok=ok))
    return out


def read_h4(path: Path, one) -> list[dict]:
    out = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        shares = defaultdict(float)
        for w, s in zip(r["top10"], r["top10_scores"]):
            shares[one(w)] += 100.0 * math.exp(float(s))
        top = sorted(shares.items(), key=lambda t: -t[1])
        out.append(dict(set="h4", person=r["person"], ref=one(r["ref"]), top=top, checks_ok=True))
    return out


def verdict(c: dict, cut: float) -> tuple[str, str]:
    if not c["checks_ok"]:
        return "checks", ""
    first, share = c["top"][0]
    if share < cut:
        return "not_sure", first
    return ("pass" if first == c["ref"] else "try_again"), first


def word_info(one) -> dict[str, dict]:
    info: dict[str, dict] = {}
    for r in csv.DictReader((LEARNING / "content" / "words.csv").open(encoding="utf-8")):
        lab = r["model_label"]
        if lab and one(lab) not in info:
            info[one(lab)] = dict(word=r["word"], kind=r["kind"], teacher="hfad video")
    for r in csv.DictReader((RESULTS / "avatar_coverage.csv").open(encoding="utf-8")):
        lab = one(r["model_label"]) if r["model_label"] else ""
        if not lab:
            continue
        i = info.setdefault(lab, dict(word=r["word"], kind="word", teacher="none"))
        if r["avatar_clip"] == "yes":
            i["avatar"] = f"{r['source']} ({r['match']})"
            if i["teacher"] == "none" and r["match"] == "same_sign" and "psl.org.pk" in r["source"]:
                i["teacher"] = "psl.org.pk video"
        i.setdefault("avatar", "none")
    for i in info.values():
        i.setdefault("avatar", "none")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h4", type=Path, required=True, help="Ali's heldout_decoded.jsonl")
    args = ap.parse_args()
    groups = load_groups()
    one = lambda lab: groups.get(lab, lab)  # noqa: E731
    clips = read_w34(RESULTS / "w34_top5.jsonl", one) + read_h4(args.h4, one)
    info = word_info(one)

    words = sorted({c["ref"] for c in clips})
    people = defaultdict(set)
    sets = defaultdict(set)
    for c in clips:
        people[c["ref"]].add(c["person"])
        sets[c["ref"]].add(c["set"])

    per_cut = {}
    for cut in CUTS:
        tries, passes, into = Counter(), Counter(), Counter()
        into_from = defaultdict(Counter)
        clip_counts = {s: Counter() for s in ("w34", "h4")}
        for c in clips:
            v, first = verdict(c, cut)
            clip_counts[c["set"]][v] += 1
            tries[c["ref"]] += 1
            if v == "pass":
                passes[c["ref"]] += 1
            elif v == "try_again":
                into[first] += 1
                into_from[first][c["ref"]] += 1
        per_cut[cut] = dict(tries=tries, passes=passes, into=into, into_from=into_from, clips=clip_counts)

    rows, summary = [], {"rule": {"max_upper": MAX_UPPER, "min_confused": MIN_CONFUSED}, "cuts": {}}
    for cut in CUTS:
        summary["cuts"][f"{cut:g}"] = {"clips": {s: dict(v) for s, v in per_cut[cut]["clips"].items()},
                                        "words": Counter()}
    for w in words:
        i = info.get(w, dict(word=w, kind="?", teacher="none", avatar="none"))
        row = dict(label=w, word=i["word"], kind=i["kind"], teacher_video=i["teacher"], avatar=i["avatar"],
                   test_sets="+".join(sorted(sets[w])), test_people=len(people[w]))
        for cut in CUTS:
            pc = per_cut[cut]
            k, n = pc["passes"][w], pc["tries"][w]
            lo, hi = wilson(k, n)
            reasons = []
            if hi < MAX_UPPER:
                reasons.append("rejects its correct signs")
            if pc["into"][w] >= MIN_CONFUSED:
                reasons.append(f"{pc['into'][w]} other signs pass as it")
            tag = f"{cut:g}"
            row.update({f"tries": n, f"passes_{tag}": k, f"wilson_low_{tag}": round(lo, 3),
                        f"wilson_high_{tag}": round(hi, 3), f"confused_into_{tag}": pc["into"][w],
                        f"confused_from_{tag}": "; ".join(f"{x} {m}" for x, m in pc["into_from"][w].most_common(3)),
                        f"grading_{tag}": "off" if reasons else "on", f"why_off_{tag}": "; ".join(reasons)})
            s = summary["cuts"][tag]["words"]
            s["total"] += 1
            s["on" if not reasons else "off"] += 1
            if hi < MAX_UPPER:
                s["off_rejects"] += 1
            if pc["into"][w] >= MIN_CONFUSED:
                s["off_confused"] += 1
            if not reasons and i["teacher"] != "none":
                s["on_with_teacher_video"] += 1
        rows.append(row)

    out = RESULTS / "word_evidence.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    for tag in summary["cuts"]:
        summary["cuts"][tag]["words"] = dict(summary["cuts"][tag]["words"])
    summary["sources"] = {"w34": "results/w34_top5.jsonl (app model, Addendum 77)",
                          "h4": "Ali's heldout_decoded.jsonl, run H4_MIX_front_HFAD3_27658 (Addendum 75), not in git"}
    (RESULTS / "word_evidence_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
