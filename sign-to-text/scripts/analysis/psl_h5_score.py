r"""Stage H, part 5 (PSL_SENTENCE_PLAN.md, Addendum 76): the everybody-model with MIX's clip draw. Counts only.

    .venv\Scripts\python -I scripts\analysis\psl_h5_score.py [--h5-runs data/raw/hfad_rep7/runs_h5/psl_sent_h5_runs]
        [--h1-runs data/raw/hfad_rep7/runs/psl_sent_h_runs] [--base results/psl_sent_x_official]
        [--out results/psl_sent/stage_h/h5_scores.json] [--steps 27658]

Models (all trained with every HFAD person; none of the 8 people of the 34-signer test):
  X1_p0_ALL          the word model before the new HFAD pack (Addendum 60);
  H1_front_ALL       with the new pack's front clips, a word drawn evenly (Addendum 68);
  H5_MIX_front_ALL   the same with MIX's clip draw (seed 0); H5_MIX100_front_ALL: its repeat with seed 100.
Tests: w34_test (853 clips, 79 everyday words, 8 people never trained), test5 (300 dictionary words, seen signer),
wlpsl (208) and paksign (1,081), decoded only. The clips are those of X1_p0_ALL; every run must hold them all.
The two H5 runs' score lists (scores.npz) must give the ranks of their decoded rows; their vote is the sum of the two
lists (h4_data.vote), ranked by x_data.rank_of's rule.
Reads 1 to 3 of Addendum 76 are printed with their mark (3 points).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from psl_h_score import rows_of  # noqa: E402
from rumooz_ml.psl_sent import h4_data as H4  # noqa: E402

TESTS = ("w34_test", "test5", "wlpsl", "paksign")
SCORED = ("w34_test", "test5")                  # the tests with score lists
MARK = 3.0


def counts(rank: dict, keys: dict[str, list]) -> dict:
    out = {}
    for s, ks in keys.items():
        if any(k not in rank for k in ks):
            continue
        n = len(ks)
        t1, t5 = sum(1 for k in ks if rank[k] == 1), sum(1 for k in ks if rank[k] <= 5)
        out[s] = {"clips": n, "top1": t1, "top5": t5, "top1_pct": round(100.0 * t1 / n, 2),
                  "top5_pct": round(100.0 * t5 / n, 2)}
    return out


def against(old_rank: dict, new_rank: dict, ks: list) -> dict:
    o, n = sum(1 for k in ks if old_rank[k] == 1), sum(1 for k in ks if new_rank[k] == 1)
    return {"old": o, "new": n, "points": round(100.0 * (n - o) / len(ks), 2),
            "turned_right": sum(1 for k in ks if old_rank[k] != 1 and new_rank[k] == 1),
            "turned_wrong": sum(1 for k in ks if old_rank[k] == 1 and new_rank[k] != 1)}


def verdict(d: float) -> str:
    return "helps" if d >= MARK else "hurts" if d <= -MARK else "no difference"


def line(label: str, c: dict) -> str:
    return f"  {label:<30}" + "".join(
        f"  {c[s]['top1']:>5} = {c[s]['top1_pct']:>5} % ({c[s]['top5_pct']:>5})" if s in c else " " * 26 for s in TESTS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-runs", default="data/raw/hfad_rep7/runs_h5/psl_sent_h5_runs")
    ap.add_argument("--h1-runs", default="data/raw/hfad_rep7/runs/psl_sent_h_runs")
    ap.add_argument("--base", default="results/psl_sent_x_official")
    ap.add_argument("--out", default="results/psl_sent/stage_h/h5_scores.json")
    ap.add_argument("--steps", type=int, default=H4.STEPS)
    a = ap.parse_args()
    names = {"X1": f"X1_p0_ALL_{a.steps}", "H1": f"H1_front_ALL_{a.steps}", "MIX": f"H5_MIX_front_ALL_{a.steps}",
             "MIX100": f"H5_MIX100_front_ALL_{a.steps}"}
    dirs = {"X1": ROOT / a.base / names["X1"], "H1": ROOT / a.h1_runs / names["H1"],
            "MIX": ROOT / a.h5_runs / names["MIX"], "MIX100": ROOT / a.h5_runs / names["MIX100"]}
    base = rows_of(dirs["X1"])
    keys = {t: sorted(k for k in base if k[0] == t) for t in TESTS}
    need = {k for ks in keys.values() for k in ks}
    res = {"note": "counts only; top-1 among 6,420 outputs; every model trained with all HFAD people and none of the "
                   "8 people of w34_test; the same clips in every run; in brackets the right word in the first five (%)",
           "tests": {t: len(v) for t, v in keys.items()}, "mark_points": MARK, "runs": {}, "vote": {}, "reads": {},
           "missing": []}
    print("  " + " " * 30 + "".join(f"  {t:>24}" for t in TESTS))
    ranks: dict[str, dict] = {}
    mats: dict[str, tuple] = {}
    for m, d in dirs.items():
        if not (d / "decoded.jsonl").exists():
            res["missing"].append(d.name)
            continue
        rows = rows_of(d)
        if not need <= set(rows) or any(rows[k]["ref"] != base[k]["ref"] for k in need):
            raise SystemExit(f"REFUSED: {d.name} did not answer the base run's clips with the same references")
        if any(k[0] == "heldout" for k in rows):
            raise SystemExit(f"REFUSED: {d.name} has held-out HFAD clips; it is not an everybody-model")
        ranks[m] = {k: int(rows[k]["rank"]) for k in need}
        extra = {}
        if m.startswith("MIX"):
            z = np.load(d / "scores.npz", allow_pickle=False)
            ids = [tuple(str(s).split("\t", 1)) for s in z["ids"]]
            sc, ref, toks = z["scores"], z["ref_idx"].astype(np.int64), [str(t) for t in z["tokens"]]
            got = {k: int(r) for k, r in zip(ids, H4.ranks(sc, ref))}
            want = [k for t in SCORED for k in keys[t]]
            bad = [k for k in want if got.get(k) != ranks[m][k]]
            if bad or sorted(ids) != sorted(want) or any(toks[ref[i]] != base[k]["ref"] for i, k in enumerate(ids)):
                raise SystemExit(f"REFUSED: {d.name}: scores.npz does not match decoded.jsonl ({len(bad)} ranks)")
            mats[m] = (ids, sc, ref, toks)
            hj = json.loads((d / "h5_run.json").read_text(encoding="utf-8"))
            dj = json.loads((d / "done.json").read_text(encoding="utf-8"))
            extra = dict(variant=hj.get("h5_variant"), clip_share=hj.get("clip_share"), seed=hj.get("seed"),
                         clips=hj.get("clips"), h_clips_loaded=hj.get("h_clips_loaded"), words=hj.get("words"),
                         example_share_of_words_with_8_or_more_clips=hj.get(
                             "example_share_of_words_with_8_or_more_clips"),
                         model_saved=hj.get("model_saved"), done=dj)
        res["runs"][d.name] = dict(counts(ranks[m], keys), **extra)
        print(line(d.name, res["runs"][d.name]))
    if "MIX" in mats and "MIX100" in mats:
        (i0, s0, r0, t0), (i1, s1, r1, t1) = mats["MIX"], mats["MIX100"]
        if i0 != i1 or not np.array_equal(r0, r1) or t0 != t1:
            raise SystemExit("REFUSED: the two H5 runs differ in clips, references or signs")
        ranks["VOTE"] = {k: int(r) for k, r in zip(i0, H4.ranks(H4.vote([s0, s1]), r0))}
        res["vote"] = dict(counts(ranks["VOTE"], {t: keys[t] for t in SCORED}), members=[names["MIX"], names["MIX100"]])
        print(line("VOTE of the two H5 runs", res["vote"]))
    if res["missing"]:
        print("missing:", res["missing"])

    w, t5 = keys["w34_test"], keys["test5"]
    if all(m in ranks for m in ("X1", "H1", "MIX")):
        r1 = against(ranks["H1"], ranks["MIX"], w)
        r2 = against(ranks["X1"], ranks["MIX"], w)
        r3 = against(ranks["H1"], ranks["MIX"], t5)
        res["reads"]["read1_mix_against_H1_ALL_w34"] = dict(r1, reading=verdict(r1["points"]))
        res["reads"]["read2_mix_against_X1_ALL_w34"] = dict(r2, reading=verdict(r2["points"]))
        res["reads"]["read3_mix_against_H1_ALL_test5"] = dict(r3, named_fall=r3["points"] <= -MARK)
        res["reads"]["recommended_demo_word_model"] = (
            names["MIX"] if r1["points"] >= MARK and r3["points"] > -MARK else "no change")
        for k, v in res["reads"].items():
            print(f"{k}: {v}")
    if all(m in ranks for m in ("H1", "MIX", "MIX100")):
        rep = {"w34_test": against(ranks["MIX"], ranks["MIX100"], w), "test5": against(ranks["MIX"], ranks["MIX100"], t5),
               "MIX100_against_H1_ALL_w34": against(ranks["H1"], ranks["MIX100"], w)}
        res["reads"]["described_repeat_seed100_against_seed0"] = rep
        print(f"described (the repeat): {rep}")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
