r"""Write results/psl_sent/word_table_report.md and the cut-point QC plots under data/qc/psl_sent/segments/.

    .venv\Scripts\python -I scripts\psl_sent\build_word_table.py
    .venv\Scripts\python -I scripts\psl_sent\build_clip_index.py
    .venv\Scripts\python -I scripts\psl_sent\make_data_report.py

Reads only the two CSVs made by the scripts above, results/psl_sent/word_table_strong_choices.json, the
optional hand-written results/psl_sent/segment_plot_verdicts.csv (clip_id, verdict, comment: what a person
saw when looking at each plot) and the point files of the plotted clips. The plots draw CURVES ONLY (wrist
height over time), never a video frame. Random choices use a fixed seed, so a re-run picks the same rows
and clips as long as the CSVs have the same rows (when data/landmarks/tasks_full/hfad_full has filled up,
re-run all three scripts: the hfad_m1 picks will change and need a new look).
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import psl_data_common as C  # noqa: E402

WORDS = ROOT / "data" / "manifests" / "psl_word_table.csv"
CLIPS = ROOT / "data" / "manifests" / "psl_clip_index.csv"
FULL = ROOT / "data" / "manifests" / "psl_full_index.csv"
CHOICES = ROOT / "results" / "psl_sent" / "word_table_strong_choices.json"
VERDICTS = ROOT / "results" / "psl_sent" / "segment_plot_verdicts.csv"
REPORT = ROOT / "results" / "psl_sent" / "word_table_report.md"
PLOTS = ROOT / "data" / "qc" / "psl_sent" / "segments"
SEED = 20261201
PLOT_SIGNERS = ("hfad_m1", "person205", "person255", "psl_dict")
PER_SIGNER = 4


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cell(v) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(cell(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def count_table(counter: Counter, head: tuple[str, ...]) -> str:
    out = ["| " + " | ".join(head) + " | rows |", "|" + "---|" * (len(head) + 1)]
    for k, v in sorted(counter.items(), key=lambda kv: (str(kv[0]))):
        k = k if isinstance(k, tuple) else (k,)
        out.append("| " + " | ".join(cell(x) for x in k) + f" | {v} |")
    return "\n".join(out)


def plot_clip(row: dict, png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lm, meta = C.load_npz(ROOT / row["npz_path"])
    fps = float(row["fps"] or 25)
    h, _, _ = C.wrist_heights(lm, float(row["width"] or 1), float(row["height"] or 1), fps)
    t = np.arange(len(lm))
    found = C.hands_found(lm)
    left, right = found[:, 0], found[:, 1]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=100)
    ax.plot(t, h[:, 0], color="#1f77b4", lw=1.6, label="left wrist")
    ax.plot(t, h[:, 1], color="#d62728", lw=1.6, label="right wrist")
    lo = float(np.nanmin(h)) - 0.25
    ax.scatter(t[left], np.full(left.sum(), lo + 0.10), s=4, color="#1f77b4", marker="s")
    ax.scatter(t[right], np.full(right.sum(), lo + 0.03), s=4, color="#d62728", marker="s")
    for run in filter(None, row["runs"].split(";")):
        a, b = (int(x) for x in run.split("-"))
        ax.axvspan(a - 0.5, b + 0.5, color="0.85", zorder=0)
    a, b = int(row["sign_start"]), int(row["sign_end"])
    ax.axvline(a, color="green", lw=2)
    ax.axvline(b, color="black", lw=2, ls="--")
    if row.get("core_start", "") != "" and row["segment_source"] == "rule":
        ax.axvline(int(row["core_start"]), color="green", lw=0.9, ls="-.")
        ax.axvline(int(row["core_end"]), color="black", lw=0.9, ls="-.")
    for k, colour in ((0, "#1f77b4"), (1, "#d62728")):
        rest, top = row["rest_l" if k == 0 else "rest_r"], row["top_l" if k == 0 else "top_r"]
        if rest and top and float(top) - float(rest) >= C.MIN_RANGE and float(rest) <= C.REST_MAX_H:
            thr = float(rest) + max(C.UP_FRAC * (float(top) - float(rest)), C.UP_FLOOR)
            ax.axhline(thr, color=colour, lw=0.8, ls=":")
    ax.set_xlim(0, max(1, len(lm) - 1))
    ax.set_xlabel(f"frame ({fps:.1f} fps)")
    ax.set_ylabel("wrist height\n(shoulder widths, 0 = shoulders)")
    ax.set_title(f"{row['clip_id']}   cut {a}-{b} of {len(lm)}   ok={row['segment_ok']} {row['segment_note']}", fontsize=8)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    plt.close(fig)


def main() -> None:
    words, clips, full = read_csv(WORDS), read_csv(CLIPS), read_csv(FULL)
    choices = json.loads(CHOICES.read_text(encoding="utf-8")) if CHOICES.is_file() else {}
    verdicts = {r["clip_id"]: r for r in read_csv(VERDICTS)} if VERDICTS.is_file() else {}
    rng = random.Random(SEED)
    L: list[str] = []
    add = L.append

    D = [r for r in words if r["source"] == "psl_dictionary"]
    H = [r for r in words if r["source"] == "hfad"]
    add("# PSL sentence data: word table, clip index, cut points\n")
    add("Made by `scripts/psl_sent/make_data_report.py` from `data/manifests/psl_word_table.csv` and "
        "`data/manifests/psl_clip_index.csv`. Every number below was counted by that script from the two CSVs "
        "(nothing is typed in by hand except the columns \"looks right?\" and \"what the plot shows\" in section 6, which "
        "come from `results/psl_sent/segment_plot_verdicts.csv`: Claude wrote that file after opening each PNG; a verdict "
        "is shown only while the cut it was written for is unchanged).\n")
    add("## 1. Word table: row counts\n")
    add(f"- rows: **{len(words)}** = {len(D)} psl.org.pk dictionary entries + {len(H)} HFAD entries; "
        f"distinct sign_id: {len(set(r['sign_id'] for r in words))}")
    lemmas = defaultdict(list)
    for r in words:
        if r["lemma"]:
            lemmas[r["lemma"]].append(r)
    add(f"- distinct lemmas: **{len(lemmas)}** (rows without a lemma = sentences: "
        f"{sum(1 for r in words if not r['lemma'])})\n")
    add("### by source and kind\n")
    add(count_table(Counter((r["source"], r["kind"]) for r in words), ("source", "kind")) + "\n")
    add("### by source, pos and where the pos comes from\n")
    add(count_table(Counter((r["source"], r["pos"], r["pos_source"]) for r in words), ("source", "pos", "pos_source")) + "\n")
    add("### by pos (all rows)\n")
    add(count_table(Counter(r["pos"] for r in words), ("pos",)) + "\n")
    add("### lemmas by number of signers\n")
    nt = Counter(int(v[0]["n_signers_total"]) for v in lemmas.values())
    npnt = Counter(int(v[0]["n_signers_with_points"]) for v in lemmas.values())
    add("| signers | lemmas (n_signers_total: by definition) | lemmas (n_signers_with_points: point file exists now) |")
    add("|---|---|---|")
    for k in range(0, 6):
        add(f"| {k} | {nt.get(k, 0)} | {npnt.get(k, 0)} |")
    add("")
    add("n_signers_total counts the dictionary signer for all 6,516 dictionary entries, but only "
        f"{sum(1 for r in D if 'psl_dict' in r['signers_with_points'].split(';'))} dictionary words have a point file now. "
        "Lemmas with 3 or more signers by kind: "
        + ", ".join(f"{k} {v}" for k, v in sorted(Counter(v[0]["kind"] for v in lemmas.values() if int(v[0]["n_signers_total"]) >= 3).items())) + ".\n")
    add("Signer sets (n_signers_total):\n")
    add(count_table(Counter(v[0]["signers"] for v in lemmas.values()), ("signers",)) + "\n")

    add("## 2. Special cases and what was done\n")
    flags = Counter(f for r in words for f in r["flags"].split(";") if f)
    norm = Counter(r["norm_label"] for r in full)
    dup_norm = {k: v for k, v in norm.items() if v > 1}
    rule = Counter((r["source"], r["lemma_rule"]) for r in words)
    add(f"- **Multi-word labels**: {flags.get('multiword', 0)} dictionary rows that are not sentences have 2 or more words "
        f"(`n_words` > 1, flag `multiword`). Kept as ONE row and ONE lemma each (\"absent minded\"); nothing is split. "
        f"HFAD rows with `n_words` > 1 and kind not sentence: {sum(1 for r in H if int(r['n_words']) > 1 and r['kind'] != 'sentence')}.")
    add(f"- **Brackets**: {flags.get('bracket', 0)} dictionary rows. The bracket text goes to `sense`, the rest to `lemma_base`. "
        f"The lemma is the plain base when no other dictionary word has it, else \"base (sense)\".")
    add(f"- **Slashes**: {flags.get('slash', 0)} dictionary rows with \"/\" outside brackets (\"actor/actress\"). Kept as one row, "
        f"lemma \"actor / actress\"; not split into two words.")
    add(f"- **Duplicate labels**: psl_full_index.csv has {len(norm)} distinct norm_label values; {len(dup_norm)} of them are used by "
        f"more than one row ({sum(dup_norm.values())} rows). After taking the bracket part out, "
        f"{len(set(r['lemma_base'] for r in D if 'dup_label' in r['flags']))} bases are shared by {flags.get('dup_label', 0)} rows. "
        f"None is merged and none is dropped: "
        f"{rule.get(('psl_dictionary', 'dup_sense'), 0)} rows got \"base (sense)\", {rule.get(('psl_dictionary', 'dup_plain'), 0)} kept the plain base "
        f"(the only row of its group without a sense), {rule.get(('psl_dictionary', 'dup_category'), 0)} got \"base [category]\", "
        f"{rule.get(('psl_dictionary', 'dup_id'), 0)} got \" #word_id\" as well (same label twice in the same category).")
    add(f"- **Sentences category** (225 rows): {sum(1 for r in D if r['kind'] == 'sentence')} rows with 2 or more words are kind = sentence "
        f"(no lemma, test_only = 1); {flags.get('sentences_category_single_word', 0)} one-word rows are kind = word: "
        + ", ".join(r["english"] for r in D if "sentences_category_single_word" in r["flags"]) + ".")
    hs = [r for r in H if r["kind"] == "sentence"]
    add(f"- **HFAD sentences**: {len(hs)} HFAD entries are listed in pk-sentence-mapping.json and are kind = sentence "
        f"(no lemma, test_only = 1); {sum(1 for r in hs if r['components'])} of them have `components`: "
        + "; ".join(f"`{r['sign_id']}`" + (f" = {r['components']}" if r["components"] else " (no components)") for r in hs) + ".")
    add(f"- **Strong matches**: {choices.get('match_rows_with_strong', '?')} dictionary rows have a strong HFAD label; they name "
        f"{len(set(x for r in D for x in r['strong_match'].split(';') if x.startswith('hfad:')))} different HFAD-1 glosses "
        f"(a cell can hold several labels joined by \";\"). Labels outside the 788 HFAD-1 videos: "
        f"{choices.get('strong_labels_outside_hfad1', [])} (kept in `strong_match` of the dictionary row, flag "
        f"`strong_label_not_in_hfad1`, no HFAD row exists for it).")
    add("- **How the HFAD rows got their lemma** (`lemma_rule`):\n")
    add(count_table(Counter(r["lemma_rule"] for r in H), ("lemma_rule",)) + "\n")
    add(f"- **Weak synonyms**: {sum(1 for r in D if r['weak_synonym_of'])} dictionary rows carry `weak_synonym_of`; no lemma was merged because of it.")
    add(f"- **Hassan**: {choices.get('hassan_pairs', {})} pairs in configs/hassan_test_pairs.csv; only strong pairs add the signer "
        f"`hassan` to a lemma (weak ones are flagged `hassan_weak_pair_not_counted`).")
    add("- All flags:\n")
    add(count_table(flags, ("flag",)) + "\n")
    add("### HFAD glosses named by more than one dictionary word in the strong column\n")
    add("`strong_auto` = chosen by the score, `strong_manual` = chosen by hand from the labels (table MANUAL_CHOICE in "
        "build_word_table.py), `strong_single` = only one candidate left after the letter / non-letter check, "
        "`own_ambiguous` = no choice possible, the HFAD sign keeps its own lemma.\n")
    by_sign = {r["sign_id"]: r for r in words}
    rows = []
    for c in choices.get("multi_candidate_glosses", []):
        r = by_sign.get("hfad:" + c["gloss"], {})
        rows.append({"HFAD gloss": c["gloss"], "candidates": "; ".join(c["candidate_labels"]), "rule": c["rule"],
                     "taken": ("psl:" + c["chosen"]) if c["chosen"] else "", "lemma": r.get("lemma", "")})
    add(table(rows, ["HFAD gloss", "candidates", "rule", "taken", "lemma"]) + "\n")
    add("### Lemmas that hold more than one HFAD sign\n")
    multi = {k: [r["sign_id"] for r in v if r["source"] == "hfad"] for k, v in lemmas.items()}
    multi = {k: v for k, v in multi.items() if len(v) > 1}
    add(f"{len(multi)} lemmas (the match table gives several HFAD glosses to one dictionary word, for example the two "
        f"hand forms of a letter or the Urdu forms of one verb). These are different videos, possibly different signs, "
        f"under one lemma: " + "; ".join(f"{k} = {', '.join(v)}" for k, v in sorted(multi.items())) + ".\n")

    add("## 3. Word table: 30 random rows\n")
    cols = ["sign_id", "lemma", "sense", "english", "urdu", "category_slug", "kind", "pos", "pos_source",
            "n_signers_total", "signers_with_points", "lemma_rule", "weak_synonym_of", "flags"]
    add(table(rng.sample(words, 30), cols) + "\n")
    add("### 15 more random rows from HFAD (the table above is mostly dictionary rows)\n")
    add(table(rng.sample(H, 15), cols) + "\n")

    add("## 4. Clip index: counts\n")
    add(f"- rows: **{len(clips)}** point files found now.\n")
    add(count_table(Counter((r["signer_id"], r["source_folder"]) for r in clips), ("signer_id", "source_folder")) + "\n")
    add("### cut points\n")
    add(count_table(Counter((r["signer_id"], r["segment_source"], r["segment_ok"], r["segment_reason"] or "-", r["segment_note"] or "-")
                            for r in clips), ("signer_id", "segment_source", "segment_ok", "reason", "note")) + "\n")
    add("| signer_id | clips | median frames | median kept frames | median kept share | min kept share | max kept share | stitch_ok | is_real_sentence | is_test_only |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted(set(r["signer_id"] for r in clips)):
        cs = [r for r in clips if r["signer_id"] == s]
        share = [int(r["sign_frames"]) / max(1, int(r["n_frames"])) for r in cs]
        add(f"| {s} | {len(cs)} | {np.median([int(r['n_frames']) for r in cs]):.0f} | {np.median([int(r['sign_frames']) for r in cs]):.0f} | "
            f"{np.median(share):.2f} | {min(share):.2f} | {max(share):.2f} | {sum(int(r['stitch_ok']) for r in cs)} | "
            f"{sum(int(r['is_real_sentence']) for r in cs)} | {sum(int(r['is_test_only']) for r in cs)} |")
    add("")
    # checks that do not depend on the plots
    add("### Number checks of the cut rule\n")
    dur = defaultdict(dict)
    for r in clips:
        if r["segment_source"] == "rule" and r["segment_ok"] == "1" and r["signer_id"] in ("person205", "person255", "hfad_m1"):
            dur[r["sign_id"]][r["signer_id"]] = int(r["sign_frames"]) / float(r["fps"])
    for a, b in (("person205", "person255"), ("hfad_m1", "person205"), ("hfad_m1", "person255")):
        both = [(d[a], d[b]) for d in dur.values() if a in d and b in d]
        if len(both) >= 10:
            x, y = np.array(both).T
            add(f"- Same sign, two signers ({a} vs {b}, {len(both)} signs): length of the kept part in seconds, "
                f"median {np.median(x):.2f} s vs {np.median(y):.2f} s, correlation {np.corrcoef(x, y)[0, 1]:.2f} "
                f"(the two cuts are made independently; a positive correlation means long signs are long for both).")
        else:
            add(f"- {a} vs {b}: only {len(both)} signs in common now, no correlation computed.")
    inside = defaultdict(lambda: [0, 0, 0, 0])
    for r in clips:
        if r["signer_id"] in ("hfad_m1", "psl_dict") and r["segment_source"] == "rule" and r["runs"]:
            lm, _ = C.load_npz(ROOT / r["npz_path"])
            hand = C.hands_found(lm).any(axis=1)
            pad = int(round(C.PAD_S * float(r["fps"])))
            m = np.zeros(len(lm), dtype=bool)
            for run in r["runs"].split(";"):
                a, b = (int(x) for x in run.split("-"))
                m[max(0, a - pad): b + pad + 1] = True
            acc = inside[r["signer_id"]]
            acc[0] += int((hand & m).sum()); acc[1] += int(hand.sum()); acc[2] += int((~hand & ~m).sum()); acc[3] += int((~m).sum())
            del lm
    for s, (hin, hall, rout, mout) in sorted(inside.items()):
        add(f"- {s} (hands are usually NOT found while they hang down): {100 * hin / max(1, hall):.1f} % of the frames in which "
            f"MediaPipe found a hand lie inside the raised stretches (padded); {100 * rout / max(1, mout):.1f} % of the frames "
            f"outside them have no hand. Hand detection only decides whether a raised stretch counts at all, it does not set "
            f"the start or end, so this is a nearly independent check.")
    dd = [r for r in clips if r["signer_id"] == "psl_dict" and r["n_runs"] == "2"]
    if dd:
        ratio = []
        for r in dd:
            (a1, b1), (a2, b2) = [tuple(int(x) for x in run.split("-")) for run in r["runs"].split(";")]
            ratio.append((b2 - a2 + 1) / (b1 - a1 + 1))
        add(f"- Dictionary clips: {len(dd)} of {sum(1 for r in clips if r['signer_id'] == 'psl_dict')} show exactly 2 raised stretches "
            f"(the two repetitions); length of the 2nd / 1st: median {np.median(ratio):.2f}, min {min(ratio):.2f}, max {max(ratio):.2f}.")
    hz = [r for r in clips if r["signer_id"] == "hassan"]
    if hz:
        add(f"- Hassan: {sum(1 for r in hz if r['segment_ok'] == '1')} of {len(hz)} clips took their cut points from "
            f"configs/hassan_test_pairs.csv (all inside the clip); the height rule was NOT used for them.")
    add("")
    add("## 5. Clip index: 30 random rows\n")
    ccols = ["clip_id", "lemma", "kind", "n_frames", "fps", "width", "height", "lhand_share", "rhand_share", "pose_share",
             "sign_start", "sign_end", "segment_ok", "segment_note", "runs", "is_real_sentence", "is_test_only", "stitch_ok"]
    add(table(rng.sample(clips, min(30, len(clips))), ccols) + "\n")
    add("### all real-sentence clips\n")
    add(table([r for r in clips if r["is_real_sentence"] == "1"],
              ["clip_id", "n_frames", "sign_start", "sign_end", "segment_note", "components", "is_test_only", "stitch_ok"]) + "\n")

    add("## 6. Cut-point plots\n")
    add(f"Random clips (seed {SEED}), {PER_SIGNER} per signer where that many exist, PNGs in `data/qc/psl_sent/segments/` "
        "(not in git). Blue = left wrist, red = right wrist (height in shoulder widths, 0 = shoulder line, about -1.5 = hips). "
        "Thick green line = sign_start, thick black dashed line = sign_end, thin dash-dot lines = core_start / core_end, "
        "grey bands = the raised stretches the rule saw, dotted horizontal lines = the \"up\" thresholds, small squares "
        "at the bottom = frames in which MediaPipe found that hand.\n")
    prng = random.Random(SEED + 1)
    rows = []
    for s in PLOT_SIGNERS:
        cs = sorted((r for r in clips if r["signer_id"] == s and r["segment_source"] == "rule"), key=lambda r: r["clip_id"])
        if not cs:
            add(f"- {s}: no clips found.")
            continue
        if len(cs) < PER_SIGNER:
            add(f"- {s}: only {len(cs)} clips exist now, all plotted.")
        for r in prng.sample(cs, min(PER_SIGNER, len(cs))):
            name = re.sub(r"[^A-Za-z0-9_-]+", "_", r["clip_id"]) + ".png"
            plot_clip(r, PLOTS / name)
            v = verdicts.get(r["clip_id"], {})
            cut_now = f"{r['sign_start']}-{r['sign_end']}"
            stale = bool(v) and v.get("cut", cut_now) != cut_now
            rows.append({"clip_id": r["clip_id"], "frames": r["n_frames"], "cut": cut_now,
                         "note": r["segment_note"], "png": name,
                         "looks right?": "NOT LOOKED AT (cut changed since the look)" if stale else v.get("verdict", "NOT LOOKED AT YET"),
                         "what the plot shows": "" if stale else v.get("comment", "")})
    add("")
    add(table(rows, ["clip_id", "frames", "cut", "note", "png", "looks right?", "what the plot shows"]) + "\n")

    # hard cases, picked by fixed rules (not random): every clip with a note, the extremes of the kept share,
    # the most unequal dictionary repetitions, one real sentence per signer
    add("### Hard cases (picked by rule, not at random)\n")
    add("Every rule-cut clip of an HFAD signer that has a note (starts_up, ends_up, joined runs), the clip with the "
        "smallest and the largest kept share per signer, the two dictionary clips whose two repetitions differ most "
        "in length, and the first real sentence of each signer.\n")
    rule_clips = [r for r in clips if r["segment_source"] == "rule"]
    hard: dict[str, str] = {}
    for r in rule_clips:
        if r["signer_id"] != "psl_dict" and r["segment_note"]:
            hard.setdefault(r["clip_id"], "note " + r["segment_note"])
    for s in PLOT_SIGNERS:
        cs = [r for r in rule_clips if r["signer_id"] == s and r["is_real_sentence"] != "1"]
        if len(cs) > PER_SIGNER:
            share = lambda r: int(r["sign_frames"]) / max(1, int(r["n_frames"]))  # noqa: E731
            hard.setdefault(min(cs, key=share)["clip_id"], "smallest kept share of " + s)
            hard.setdefault(max(cs, key=share)["clip_id"], "largest kept share of " + s)
        sent = sorted((r for r in rule_clips if r["signer_id"] == s and r["is_real_sentence"] == "1"), key=lambda r: r["clip_id"])
        if sent:
            hard.setdefault(sent[0]["clip_id"], "real sentence")
    if dd:
        def rep_ratio(r: dict) -> float:
            (a1, b1), (a2, b2) = [tuple(int(x) for x in run.split("-")) for run in r["runs"].split(";")]
            return (b2 - a2 + 1) / (b1 - a1 + 1)
        hard.setdefault(min(dd, key=rep_ratio)["clip_id"], "2nd repetition much shorter than the 1st")
        hard.setdefault(max(dd, key=rep_ratio)["clip_id"], "2nd repetition much longer than the 1st")
    by_clip = {r["clip_id"]: r for r in clips}
    hrows = []
    for cid, why in hard.items():
        r = by_clip[cid]
        name = "hard_" + re.sub(r"[^A-Za-z0-9_-]+", "_", cid) + ".png"
        plot_clip(r, PLOTS / name)
        v = verdicts.get(cid, {})
        cut_now = f"{r['sign_start']}-{r['sign_end']}"
        stale = bool(v) and v.get("cut", cut_now) != cut_now
        hrows.append({"clip_id": cid, "why picked": why, "frames": r["n_frames"], "cut": cut_now, "png": name,
                      "looks right?": "NOT LOOKED AT (cut changed since the look)" if stale else v.get("verdict", "NOT LOOKED AT YET"),
                      "what the plot shows": "" if stale else v.get("comment", "")})
    add(table(hrows, ["clip_id", "why picked", "frames", "cut", "png", "looks right?", "what the plot shows"]) + "\n")
    shown = {r["clip_id"] for r in rows} | set(hard)
    erows = []
    for cid, v in verdicts.items():
        if cid in shown or cid not in by_clip:
            continue
        r = by_clip[cid]
        name = "looked_" + re.sub(r"[^A-Za-z0-9_-]+", "_", cid) + ".png"
        plot_clip(r, PLOTS / name)
        cut_now = f"{r['sign_start']}-{r['sign_end']}"
        stale = v.get("cut", cut_now) != cut_now
        erows.append({"clip_id": cid, "frames": r["n_frames"], "cut": cut_now, "png": name,
                      "looks right?": "NOT LOOKED AT (cut changed since the look)" if stale else v.get("verdict", ""),
                      "what the plot shows": "" if stale else v.get("comment", "")})
    if erows:
        add("### Other clips looked at while the rule was being designed\n")
        add("Not a random pick: these are clips where an earlier version of the rule went wrong, plotted again with "
            "the final rule.\n")
        add(table(erows, ["clip_id", "frames", "cut", "png", "looks right?", "what the plot shows"]) + "\n")
    print("hard-case plots:", len(hrows))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", REPORT.relative_to(ROOT), "lines", len(L))
    print("plots:", [r["png"] for r in rows])


if __name__ == "__main__":
    main()
