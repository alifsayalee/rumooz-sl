r"""Stage H, part 2: the signer curve (PSL_SENTENCE_PLAN.md, Addendum 69). Counts only; no torch.

    .venv\Scripts\python -I scripts\analysis\psl_h2_score.py [--h2-runs data/raw/hfad_rep7/runs_h2/psl_sent_h2_runs]
        [--h1-runs data/raw/hfad_rep7/runs/psl_sent_h_runs] [--base results/psl_sent_x_official]
        [--out results/psl_sent/stage_h/h2_scores.json]

Every run is read on the SAME held-out clips (hfad_m1, person205, person255), grouped by the training people the
word had in the base run X1_p0_HFAD3_27658:
  "new people only"       the 906 clips of words with no training person in the base run
  "dictionary + new"      the 1,218 clips of words with the dictionary signer only
  "both"                  the 2,124 clips together
Read 1: the curve for 0 (base), 1, 2, 3, 4 new people (front camera); for 1 to 3 both runs and their mean.
Read 2: the smallest number of people whose mean on the 906 clips is within 3 points of the four-people run.
Read 3: one person with four cameras against the same person with one camera, and against four people.
Read 4: the 34-signer test of every run; a fall of 3 points or more against the base is named.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from psl_h_score import BASE_HELD, HELP, block, rows_of  # noqa: E402

ROOT = HERE.parents[1]
SETS = ("new people only (906)", "dictionary + new (1,218)", "both (2,124)", "w34_test")
CURVE = {1: [("person101",), ("person203",)],
         2: [("person101", "person151"), ("person203", "person253")],
         3: [("person101", "person151", "person203"), ("person151", "person203", "person253")],
         4: [("person101", "person151", "person203", "person253")]}
CAMERAS = ("person101",)


def name_of(arm: str, people, steps: int) -> str:
    return f"H2_{arm}_p{'-'.join(p[len('person'):] for p in sorted(people))}_HFAD3_{steps}"


def scores(rows: dict, base: dict) -> dict:
    if set(rows) != set(base):
        raise SystemExit("REFUSED: a run did not answer the same clips as the base run")
    if any(rows[k]["ref"] != base[k]["ref"] for k in rows):
        raise SystemExit("REFUSED: a run's references differ from the base run's")
    g: dict[str, list] = {s: [] for s in SETS}
    per: dict[str, list] = {}
    for key, r in rows.items():
        if key[0] == "w34_test":
            g["w34_test"].append(r)
        if key[0] != "heldout":
            continue
        n = int(base[key]["n_train_people"])
        if n == 0:
            g[SETS[0]].append(r)
        if n == 1:
            g[SETS[1]].append(r)
        if n <= 1:
            g[SETS[2]].append(r)
            per.setdefault(r["signer"], []).append(r)
    out = {s: block(v) for s, v in g.items()}
    out["both, per held-out person"] = {p: block(v) for p, v in sorted(per.items())}
    return out


def line(label: str, s: dict) -> str:
    return (f"  {label:<44}" + "".join(f"  {s[k]['top1']:>5} = {s[k]['top1_pct']:>5} % ({s[k]['top5_pct']:>5})"
                                       for k in SETS))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2-runs", default="data/raw/hfad_rep7/runs_h2/psl_sent_h2_runs")
    ap.add_argument("--h1-runs", default="data/raw/hfad_rep7/runs/psl_sent_h_runs")
    ap.add_argument("--base", default="results/psl_sent_x_official")
    ap.add_argument("--out", default="results/psl_sent/stage_h/h2_scores.json")
    ap.add_argument("--steps", type=int, default=27658)
    a = ap.parse_args()
    h2, h1 = ROOT / a.h2_runs, ROOT / a.h1_runs
    base = rows_of(ROOT / a.base / BASE_HELD)
    res = {"note": "counts only; top-1 among 6,420 outputs; the same held-out clips in every run; groups by the "
                   "base run's training people of the word; in brackets the right word in the first five (%)",
           "sets": list(SETS), "runs": {}, "curve": {}, "reads": {}}
    print("  " + " " * 44 + "".join(f"  {s:>30}" for s in SETS))
    b = scores(base, base)
    res["runs"][BASE_HELD] = dict(b, new_people=0, camera="-")
    res["curve"]["0"] = {s: b[s]["top1_pct"] for s in SETS}
    print(line(f"0 new people: {BASE_HELD}", b))
    missing = []
    for n, choices in CURVE.items():
        got = []
        for ppl in choices:
            name = name_of("front", ppl, a.steps)
            if not (h2 / name / "decoded.jsonl").exists():
                missing.append(name)
                continue
            s = scores(rows_of(h2 / name), base)
            hj = h2 / name / "h_run.json"
            hr = json.loads(hj.read_text(encoding="utf-8")) if hj.exists() else {}
            res["runs"][name] = dict(s, new_people=n, camera="front", h_people=hr.get("h_people"),
                                     h_clips_loaded=hr.get("h_clips_loaded"))
            got.append(s)
            print(line(f"{n}: {name[:-6]}", s))
        if got:
            res["curve"][str(n)] = {s: round(sum(x[s]["top1_pct"] for x in got) / len(got), 2) for s in SETS}
            res["curve"][str(n)]["runs"] = len(got)
            if len(got) > 1:
                print(f"  {'   mean of the ' + str(len(got)) + ' runs':<44}"
                      + "".join(f"  {res['curve'][str(n)][s]:>21} %        " for s in SETS))
    name5 = f"H1_front_HFAD3_{a.steps}"
    if (h1 / name5 / "decoded.jsonl").exists():
        s = scores(rows_of(h1 / name5), base)
        res["runs"][name5] = dict(s, new_people="4 and person206 (362 of 767 entries)", camera="front")
        print(line(f"4 + person206: {name5}", s))
    cam = name_of("all4", CAMERAS, a.steps)
    if (h2 / cam / "decoded.jsonl").exists():
        s = scores(rows_of(h2 / cam), base)
        res["runs"][cam] = dict(s, new_people=1, camera="all four")
        print(line(f"1, four cameras: {cam[:-6]}", s))
    else:
        missing.append(cam)
    if missing:
        print("missing:", missing)
    res["missing"] = missing

    c = res["curve"]
    if "4" in c:
        top = c["4"][SETS[0]]
        enough = next((n for n in ("1", "2", "3", "4") if n in c and c[n][SETS[0]] >= top - HELP), None)
        res["reads"]["read2_enough_people"] = {"set": SETS[0], "four_people_pct": top, "within_points": HELP,
                                               "smallest_number": int(enough) if enough else None}
        print(f"\nREAD 2: on the {SETS[0]} clips four people give {top} %; the smallest number of people within "
              f"{HELP} points of that: {enough}")
    one, four = name_of("front", CAMERAS, a.steps), name_of("front", CURVE[4][0], a.steps)
    if cam in res["runs"] and one in res["runs"] and four in res["runs"]:
        k = SETS[2]
        v = {x: res["runs"][x][k] for x in (one, cam, four)}
        d1 = round(v[cam]["top1_pct"] - v[one]["top1_pct"], 2)
        d2 = round(v[four]["top1_pct"] - v[cam]["top1_pct"], 2)
        res["reads"]["read3_cameras_or_people"] = {
            "set": k, "one_person_front": v[one], "one_person_four_cameras": v[cam], "four_people_front": v[four],
            "four_cameras_minus_one_camera_points": d1, "four_people_minus_four_cameras_points": d2}
        print(f"READ 3 ({k}): one person, front {v[one]['top1']} = {v[one]['top1_pct']} %; the same person, four "
              f"cameras {v[cam]['top1']} = {v[cam]['top1_pct']} % ({d1:+.2f}); four people, front {v[four]['top1']} = "
              f"{v[four]['top1_pct']} % ({d2:+.2f} against four cameras)")
    w = {n: round(r["w34_test"]["top1_pct"] - b["w34_test"]["top1_pct"], 2) for n, r in res["runs"].items()
         if n != BASE_HELD}
    res["reads"]["read4_w34_diff_points"] = w
    print(f"READ 4 (34-signer test, points against the base {b['w34_test']['top1']} of {b['w34_test']['clips']}; a "
          f"fall of {HELP} or more is named): {w}; named: {[n for n, d in w.items() if d <= -HELP]}")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
