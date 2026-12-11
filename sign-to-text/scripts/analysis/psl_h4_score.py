r"""Stage H, part 4 (PSL_SENTENCE_PLAN.md, Addendum 74): the variants of H1_front_HFAD3 and the two votes. Counts only.

    .venv\Scripts\python -I scripts\analysis\psl_h4_score.py [--h4-runs data/raw/hfad_rep7/runs_h4/psl_sent_h4_runs]
        [--h1-runs data/raw/hfad_rep7/runs/psl_sent_h_runs] [--base results/psl_sent_x_official]
        [--out results/psl_sent/stage_h/h4_scores.json] [--steps 27658]

Sets (the clips of the base run X1_p0_HFAD3_27658, grouped by the training people the word had THERE):
  (a) "both (2,124)"  held-out clips of the words that gained people; beside it its two parts (1,218 and 906);
  (b) "w34_test"      the 34-signer test, 853 clips;  "test5": 300 dictionary words, second repetition.
A single model is counted from its decoded rows; its score lists (scores.npz) must give the same ranks.
A vote = the sum of its four members' score lists per clip (h4_data.vote), ranked by x_data.rank_of's rule.
Reads 1 to 4 of Addendum 74 are printed with their marks (3 points; groups against seeds 2 points).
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
from psl_h_score import BASE_HELD, rows_of  # noqa: E402
from rumooz_ml.psl_sent import h4_data as H4  # noqa: E402

SETS = ("both (2,124)", "dictionary + new (1,218)", "new people only (906)", "w34_test", "test5")
A, B_SET = SETS[0], SETS[3]
MARK, MARK_GROUPS = 3.0, 2.0


def set_keys(base: dict) -> dict[str, list]:
    g: dict[str, list] = {s: [] for s in SETS}
    for key, r in base.items():
        if key[0] in ("w34_test", "test5"):
            g[key[0]].append(key)
        elif key[0] == "heldout":
            n = int(r["n_train_people"])
            if n <= 1:
                g[SETS[0]].append(key)
                g[SETS[1] if n == 1 else SETS[2]].append(key)
    return g


def counts(rank: dict, keys: dict[str, list]) -> dict:
    out = {}
    for s, ks in keys.items():
        n = len(ks)
        t1, t5 = sum(1 for k in ks if rank[k] == 1), sum(1 for k in ks if rank[k] <= 5)
        out[s] = {"clips": n, "top1": t1, "top5": t5, "top1_pct": round(100.0 * t1 / n, 2) if n else None,
                  "top5_pct": round(100.0 * t5 / n, 2) if n else None}
    return out


def turned(base_rank: dict, new_rank: dict, ks: list) -> dict:
    right = sum(1 for k in ks if base_rank[k] != 1 and new_rank[k] == 1)
    wrong = sum(1 for k in ks if base_rank[k] == 1 and new_rank[k] != 1)
    return {"turned_right": right, "turned_wrong": wrong}


def load_scores(d: Path):
    z = np.load(d / "scores.npz", allow_pickle=False)
    ids = [tuple(str(s).split("\t", 1)) for s in z["ids"]]
    return ids, z["scores"], z["ref_idx"].astype(np.int64), [str(t) for t in z["tokens"]]


def line(label: str, c: dict) -> str:
    return f"  {label:<34}" + "".join(f"  {c[s]['top1']:>5} = {c[s]['top1_pct']:>5} % ({c[s]['top5_pct']:>5})" for s in SETS)


def diff(new: dict, old: dict, s: str) -> float:
    return round(new[s]["top1_pct"] - old[s]["top1_pct"], 2)


def verdict(d: float, mark: float = MARK) -> str:
    return "helps" if d >= mark else "hurts" if d <= -mark else "no difference"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h4-runs", default="data/raw/hfad_rep7/runs_h4/psl_sent_h4_runs")
    ap.add_argument("--h1-runs", default="data/raw/hfad_rep7/runs/psl_sent_h_runs")
    ap.add_argument("--base", default="results/psl_sent_x_official")
    ap.add_argument("--out", default="results/psl_sent/stage_h/h4_scores.json")
    ap.add_argument("--steps", type=int, default=H4.STEPS)
    a = ap.parse_args()
    h4, h1 = ROOT / a.h4_runs, ROOT / a.h1_runs
    base = rows_of(ROOT / a.base / BASE_HELD)
    keys = set_keys(base)
    need = {k for ks in keys.values() for k in ks}
    res = {"note": "counts only; top-1 among 6,420 outputs; the same clips in every run and vote; sets by the base "
                   "run's training people of the word; in brackets the right word in the first five (%)",
           "sets": {s: len(v) for s, v in keys.items()}, "marks": {"points": MARK, "groups_against_seeds": MARK_GROUPS},
           "runs": {}, "votes": {}, "reads": {}, "missing": []}
    print("  " + " " * 34 + "".join(f"  {s:>30}" for s in SETS))

    def from_rows(d: Path) -> dict:
        rows = rows_of(d)
        if not need <= set(rows) or any(rows[k]["ref"] != base[k]["ref"] for k in need):
            raise SystemExit(f"REFUSED: {d.name} did not answer the base run's clips with the same references")
        return {k: int(rows[k]["rank"]) for k in need}

    ranks: dict[str, dict] = {}
    name_h1 = f"H1_front_HFAD3_{a.steps}"
    if (h1 / name_h1 / "decoded.jsonl").exists():
        ranks["H1"] = from_rows(h1 / name_h1)
        res["runs"][name_h1] = counts(ranks["H1"], keys)
        print(line("H1_front_HFAD3 (Addendum 68)", res["runs"][name_h1]))
    mats: dict[str, tuple] = {}
    for v in H4.VARIANTS:
        d = h4 / H4.run_name(v, a.steps)
        if not (d / "decoded.jsonl").exists() or not (d / "scores.npz").exists():
            res["missing"].append(d.name)
            continue
        ranks[v] = from_rows(d)
        ids, sc, ref, toks = load_scores(d)
        rk = H4.ranks(sc, ref)
        got = {k: int(r) for k, r in zip(ids, rk)}
        bad = [k for k in need if got.get(k) != ranks[v][k]]
        if bad:
            raise SystemExit(f"REFUSED: {d.name}: {len(bad)} ranks from scores.npz differ from decoded.jsonl, "
                             f"e.g. {bad[0]}")
        if any(toks[ref[i]] != base[k]["ref"] for i, k in enumerate(ids) if k in need):
            raise SystemExit(f"REFUSED: {d.name}: a reference of scores.npz differs")
        mats[v] = (ids, sc, ref, toks)
        hj = json.loads((d / "h4_run.json").read_text(encoding="utf-8")) if (d / "h4_run.json").exists() else {}
        c = counts(ranks[v], keys)
        res["runs"][d.name] = dict(c, variant=v, group=(hj.get("pipeline") or {}).get("group"),
                                   clip_share=hj.get("clip_share"), seed=hj.get("seed"),
                                   example_share_of_words_with_8_or_more_clips=hj.get(
                                       "example_share_of_words_with_8_or_more_clips"))
        print(line(f"{v}", c))
    for vote, members in H4.VOTES.items():
        if any(m not in mats for m in members):
            res["missing"].append(f"vote {vote}")
            continue
        ids0, _, ref0, toks0 = mats[members[0]]
        for m in members[1:]:
            if mats[m][0] != ids0 or not np.array_equal(mats[m][2], ref0) or mats[m][3] != toks0:
                raise SystemExit(f"REFUSED: the members of the {vote} vote differ in clips, references or signs")
        rk = H4.ranks(H4.vote([mats[m][1] for m in members]), ref0)
        ranks[vote] = {k: int(r) for k, r in zip(ids0, rk)}
        c = counts(ranks[vote], keys)
        res["votes"][vote] = dict(c, members=list(members),
                                  against_B={s: dict(turned(ranks["B"], ranks[vote], keys[s]),
                                                     points=diff(c, res["runs"][H4.run_name("B", a.steps)], s))
                                             for s in SETS})
        print(line(f"VOTE {vote}: {' + '.join(members)}", c))
    if res["missing"]:
        print("missing:", res["missing"])

    rb = res["runs"].get(H4.run_name("B", a.steps))
    if rb and name_h1 in res["runs"]:
        r1 = {s: {"H1": res["runs"][name_h1][s]["top1"], "B": rb[s]["top1"], "points": diff(rb, res["runs"][name_h1], s),
                  "clips_answered_differently": sum(1 for k in keys[s] if (ranks["H1"][k] == 1) != (ranks["B"][k] == 1))}
              for s in (A, B_SET)}
        res["reads"]["read1_repeat"] = r1
        print(f"\nREAD 1 (the repeat B beside H1): {r1}")
    if rb and "groups" in res["votes"]:
        g = res["votes"]["groups"]
        r2 = {s: {"B": rb[s]["top1"], "vote": g[s]["top1"], "points": g["against_B"][s]["points"],
                  "turned_right": g["against_B"][s]["turned_right"], "turned_wrong": g["against_B"][s]["turned_wrong"],
                  "reading": verdict(g["against_B"][s]["points"])} for s in (A, B_SET)}
        res["reads"]["read2_groups_vote_against_B"] = r2
        print(f"READ 2 (groups vote against B; {MARK} points): {r2}")
    if "groups" in res["votes"] and "seeds" in res["votes"]:
        g, sv = res["votes"]["groups"], res["votes"]["seeds"]
        r3 = {s: {"seeds_vote": sv[s]["top1"], "groups_vote": g[s]["top1"], "points": diff(g, sv, s),
                  "reading": "the body parts add beyond voting" if diff(g, sv, s) >= MARK_GROUPS else
                             "not more than plain voting"} for s in (A, B_SET)}
        res["reads"]["read3_groups_against_seeds"] = r3
        print(f"READ 3 (groups vote against seeds vote; {MARK_GROUPS} points): {r3}")
    rm = res["runs"].get(H4.run_name("MIX", a.steps))
    if rb and rm:
        r4 = {s: dict(B=rb[s]["top1"], MIX=rm[s]["top1"], points=diff(rm, rb, s), reading=verdict(diff(rm, rb, s)),
                      **turned(ranks["B"], ranks["MIX"], keys[s])) for s in (A, B_SET, "test5")}
        r4["test5"]["named_fall"] = diff(rm, rb, "test5") <= -MARK
        res["reads"]["read4_mix_against_B"] = r4
        print(f"READ 4 (MIX against B; {MARK} points; test 5: a fall of {MARK} or more is named): {r4}")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
