r"""Cross-check of the REAL phone-gap result (run by the main session, 23 Nov 2026, after the frozen scorer).

    .venv\Scripts\python -I results\analysis_phone_gap\review_v2\real_crosscheck.py

Feeds the real score files (results/analysis_phone_gap/scores/, local only) to the reviewer's own implementation
(review/my_stats.py, written from the plan text, unchanged; it does not import gap_stats.py) and compares its
G, F_all, R_all, D_f, D_r, D_f(elbows) and verdicts with the frozen scorer's gap_results.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review"))
import my_stats as ms  # noqa: E402

ROOT = ms.ROOT
SCORES = ROOT / "results" / "analysis_phone_gap" / "scores"
SEEDS = range(6)
NAMES = {"MODELLED SET-UP EXPLAINS MOST OF THE GAP": "MOSTLY SET-UP",
         "MODELLED SET-UP DOES NOT EXPLAIN THE GAP": "MOSTLY PEOPLE / SIGN FORM", "CANNOT TELL": "CANNOT TELL"}


def load(name, s):
    with np.load(SCORES / f"{name}__seed-{s}.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.keys()}
    return d


def main():
    people = {r["npz_path"]: r["signer"] for r in csv.DictReader(open(ROOT / "configs" / "paksign_test.csv", encoding="utf-8"))}
    first = {n: load(n, 0) for n in ("hfad", "hassan", "p205", "paksign")}
    classes = [str(c) for c in first["hfad"]["class_order"]]
    fwd = [k[len("logits__"):] for k in first["hfad"] if k.startswith("logits__")]
    rev = [k[len("logits__"):] for k in first["paksign"] if k.startswith("logits__")]
    clean_words = sum(([str(w) for w in first[n]["words"]] for n in ("hfad", "hassan", "p205")), [])
    pak_words = [str(w) for w in first["paksign"]["words"]]
    pak_people = [people[str(n)] for n in first["paksign"]["names"]]
    clean = {v: [] for v in fwd}
    pak = {v: [] for v in rev}
    for s in SEEDS:
        parts = {v: [] for v in fwd}
        for n in ("hfad", "hassan", "p205"):
            d = load(n, s)
            assert [str(c) for c in d["class_order"]] == classes
            for v in fwd:
                parts[v].append(ms.rr_per_clip(d[f"logits__{v}"], [str(w) for w in d["words"]], classes))
        for v in fwd:
            clean[v].append(np.concatenate(parts[v]))
        d = load("paksign", s)
        assert [str(n) for n in d["names"]] == [str(n) for n in first["paksign"]["names"]]
        for v in rev:
            pak[v].append(ms.rr_per_clip(d[f"logits__{v}"], pak_words, classes))
    clean = {v: np.stack(a) for v, a in clean.items()}
    pak = {v: np.stack(a) for v, a in pak.items()}
    mine = ms.analyse(clean, pak, {"clean_words": clean_words, "pak_words": pak_words, "pak_people": pak_people})
    res = json.loads((ROOT / "results" / "analysis_phone_gap" / "gap_results.json").read_text(encoding="utf-8"))
    theirs = {"G": res["G"], "F_all": res["F"]["all"], "R_all": res["R"]["all"], "Df": res["Df"], "Dr": res["Dr"],
              "Df_f": res["Df_f"]}
    worst = 0.0
    for k, t in theirs.items():
        for f in ("d", "se", "se_boot", "seed_var"):
            a, b = float(t[f]), float(mine[k][f])
            worst = max(worst, abs(a - b))
            print(f"{k:6s} {f:8s} frozen scorer {a:+.10f}   reviewer's code {b:+.10f}" + ("   <-- DIFF" if abs(a - b) > 1e-9 else ""))
    print("verdict:      frozen scorer", repr(res["verdict"]), "| reviewer's code", repr(mine["verdict"]),
          "| same" if NAMES.get(res["verdict"].split(" (")[0], res["verdict"]) == mine["verdict"] else "| MISMATCH")
    print("with elbows:  frozen scorer", repr(res["verdict_with_elbows"]), "| reviewer's code", repr(mine["verdict_with_elbows"]),
          "| same" if NAMES.get(res["verdict_with_elbows"].split(" (")[0], res["verdict_with_elbows"]) == mine["verdict_with_elbows"] else "| MISMATCH")
    print(f"largest absolute difference: {worst:.3e}")


if __name__ == "__main__":
    main()
