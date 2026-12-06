r"""Stage Y2 scores (PSL_SENTENCE_PLAN.md, Addendum 49), from the stage-Y2 run folders and the base lines of round 1
(stage Y) and stage X. No torch.

    python -I scripts/psl_sent/y2_score_runs.py [--runs <Y2.1 runs>] [--big-runs <Y2.2 runs>] [--y-runs <stage Y runs>]
        [--x-base <X1_p0_HFAD3_27658 folder>] [--out results/psl_sent/stage_y2] [--steps 3000] [--big-steps 27658]

Y2.1 (W34, 81 outputs; per decoded clip the rank of the reference and the kind of its word in that run, poor / rich):
  per run   top-1 (and top-5) on the poor and on the rich words
  per arm   the plain mean of the 6 runs (2 cuts x 3 seeds); round 1's base, path and real2 from --y-runs (not run again)
  readings  arm minus base, top-1 on the POOR words: >= +3 points "helps", <= -3 "hurts", else "no difference";
            arm minus round 1's path (68.80 % in Addendum 48): >= +3 "better than round 1's path", <= -3 "worse than
            round 1's path", else "no difference"; the gain as a share of (real2 minus base) when that is above 0 (if it
            is below 3 points "the set-up cannot tell" is said); the rich words beside it (arm minus base; a fall of 3
            points or more is named); the paired differences per (cut, seed) against base and against path. Choosing the
            best of six arms on the same 8 test people flatters the winner: said with the result.
Y2.2 (6,420 outputs; per decoded clip test, signer, rank, n_train_people):
  base line  X1_p0_HFAD3_27658 (--x-base, a stage-X run folder); the two runs Y2_big_path / Y2_big_noise from --big-runs
  readings   arm minus base, top-1 among 6,420 on the held-out clips with n_train_people == 1 (the dictionary-only
             words): >= +3 points "made-up signers help new people on dictionary-only words", <= -3 "hurts", else "no
             difference"; beside it top-5, each of the three signers, noise minus path (as stage Y: if path helps and noise
             is not 3 points below it, "the gain is from any variation, not from real signers"), and the other tests
             (w34_test, test5, wlpsl, paksign: a fall of 3 points or more is named). A test whose decoded clips differ from
             the base line's is named and its difference withheld.
A missing run is named and every mean, difference and reading that needs it is withheld. Writes <out>/RESULTS.md and
<out>/results.json. Folders are written relative to the repository (never an absolute path).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rumooz_ml.psl_sent.x_data import HFAD_SIGNERS  # noqa: E402
from rumooz_ml.psl_sent.x_data import block as x_block  # noqa: E402
from rumooz_ml.psl_sent.y_data import CUTS, SEEDS, cut_key, kind_blocks, reading  # noqa: E402
from rumooz_ml.psl_sent.y2_data import (HELP_POINTS, N_RUNS_Y21, N_RUNS_Y22, PLAN, X_BASE_RUN, Y1_BASELINES,  # noqa: E402
                                        Y21_ARMS, Y21_STEPS, Y22_ARMS, Y22_STEPS, run_name, y1_name)

Y2_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-y2a/psl_sent_y2_runs"
Y2_BIG_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-y2b/psl_sent_y2_runs"
Y_RUNS = "results/kaggle_alifsayali_rumooz-psl-sent-y/psl_sent_y_runs"
X_BASE = "results/psl_sent_x_combined_gpu/X1_p0_HFAD3_27658"
OUT = "results/psl_sent/stage_y2"
PAIRS = [(c, s) for c in CUTS for s in SEEDS]
OTHER_TESTS = ("w34_test", "test5", "wlpsl", "paksign")
ROUND1_PATH_POOR = 68.80          # Addendum 48 (for the text only; the readings use the runs found in --y-runs)


def show(p: Path) -> str:
    """A folder as written in the results: relative to the repository, else its last two parts (no user names)."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return "<outside the repository>/" + "/".join(Path(p).parts[-2:])


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def finished(d: Path, stage: str) -> dict | None:
    sp = d / "settings.json"
    if not (sp.exists() and (d / "done.json").exists() and (d / "decoded.jsonl").exists()):
        return None
    s = json.loads(sp.read_text(encoding="utf-8"))
    return s if s.get("stage") == stage else None


def mean_of(vals: list, n: int):
    if len(vals) != n or any(v is None for v in vals) or not n:
        return None
    return statistics.mean(vals)


def sub(x, y):
    return None if x is None or y is None else x - y


# ------------------------------------------------------------------ Y2.1
def score_y21(runs: Path, y_runs: Path, steps: int = Y21_STEPS) -> dict:
    missing, found = [], 0
    per_run = {}
    arms = list(Y1_BASELINES) + list(Y21_ARMS)
    for arm in arms:
        for c, s in PAIRS:
            if arm in Y1_BASELINES:
                name, folder, stage = y1_name(arm, c, s), y_runs, "Y"
            else:
                name, folder, stage = run_name("y21", arm, c, s, steps), runs, "Y2"
            st = finished(folder / name, stage)
            if st is None:
                missing.append(name)
                per_run[name] = None
                continue
            found += 1 if arm not in Y1_BASELINES else 0
            b = kind_blocks(read_rows(folder / name / "decoded.jsonl"))
            per_run[name] = {"arm": arm, "cut": c, "seed": s, "round": 1 if arm in Y1_BASELINES else 2, "blocks": b,
                             "max_test_clips": st.get("max_test_clips"),
                             "made_up_share_of_examples": st.get("made_up_share_of_examples"),
                             "training_clips": (st.get("data") or {}).get("training_clips")}

    def nm(arm, c, s):
        return y1_name(arm, c, s) if arm in Y1_BASELINES else run_name("y21", arm, c, s, steps)

    def val(arm, c, s, kind, m="top1_pct"):
        r = per_run.get(nm(arm, c, s))
        return None if r is None else r["blocks"][kind][m]

    means = {}
    for arm in arms:
        means[arm] = {f"{k}_{m}": mean_of([val(arm, c, s, k, m) for c, s in PAIRS], len(PAIRS))
                      for k in ("poor", "rich") for m in ("top1_pct", "top5_pct")}
        means[arm]["runs_found"] = sum(1 for c, s in PAIRS if per_run.get(nm(arm, c, s)))
    base_p, base_r = means["base"]["poor_top1_pct"], means["base"]["rich_top1_pct"]
    path_p = means["path"]["poor_top1_pct"]
    ceiling = sub(means["real2"]["poor_top1_pct"], base_p)
    can_tell = None if ceiling is None else ceiling >= HELP_POINTS
    arms_out = {}
    for arm in Y21_ARMS:
        dp = sub(means[arm]["poor_top1_pct"], base_p)
        dpath = sub(means[arm]["poor_top1_pct"], path_p)
        dr = sub(means[arm]["rich_top1_pct"], base_r)
        arms_out[arm] = {
            "diff_poor_top1_vs_base": dp, "reading_vs_base": reading(dp),
            "diff_poor_top1_vs_path": dpath,
            "reading_vs_path": reading(dpath, up="better than round 1's path", down="worse than round 1's path"),
            "share_of_real2_gain": None if dp is None or ceiling is None or ceiling <= 0 else dp / ceiling,
            "diff_rich_top1_vs_base": dr,
            "rich": None if dr is None else ("rich words fall by 3 points or more" if dr <= -HELP_POINTS
                                             else "no fall of 3 points on the rich words"),
            "diff_poor_top5_vs_base": sub(means[arm]["poor_top5_pct"], means["base"]["poor_top5_pct"]),
            "paired_diff_poor_top1_vs_base": {cut_key(c, s): sub(val(arm, c, s, "poor"), val("base", c, s, "poor"))
                                              for c, s in PAIRS},
            "paired_diff_poor_top1_vs_path": {cut_key(c, s): sub(val(arm, c, s, "poor"), val("path", c, s, "poor"))
                                              for c, s in PAIRS}}
    return {"runs_dir": show(runs), "y_runs_dir": show(y_runs), "steps": steps, "n_runs": N_RUNS_Y21,
            "n_runs_found_done": found, "missing_runs": missing, "runs": per_run, "means": means,
            "round1_path_minus_base_poor_top1": sub(path_p, base_p),
            "ceiling": {"real2_minus_base_poor_top1": ceiling, "can_tell": can_tell,
                        "note": None if can_tell is None else (None if can_tell else
                                                               "real2 minus base is below 3 points: the set-up cannot tell")},
            "arms": arms_out,
            "helping_arms": [a for a in Y21_ARMS if arms_out[a]["reading_vs_base"] == "helps"],
            "better_than_path": [a for a in Y21_ARMS if arms_out[a]["reading_vs_path"] == "better than round 1's path"],
            "note_choice": ("choosing the best of six arms on the same 8 test people flatters the winner; the choice is "
                            "not carried into a claim before it is seen again on other people (Addendum 49)")}


# ------------------------------------------------------------------ Y2.2
def by_test(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["test"], []).append(r)
    return out


def big_blocks(rows: list[dict]) -> dict:
    """The numbers of one 6,420-word run: held-out clips with n_train_people == 1 (all, per signer), the held-out test
    as a whole, the other tests; and the decoded ids per block (to compare runs on the same clips)."""
    bt = by_test(rows)
    held = bt.get("heldout", [])
    one = [r for r in held if int(r["n_train_people"]) == 1]
    out = {"heldout_1person": x_block(one), "heldout_all": x_block(held),
           "heldout_1person_by_signer": {sg: x_block([r for r in one if r.get("signer") == sg]) for sg in HFAD_SIGNERS},
           "tests": {t: x_block(bt.get(t, [])) for t in OTHER_TESTS if t in bt}}
    ids = {"heldout_1person": [r["id"] for r in one]}
    for sg in HFAD_SIGNERS:
        ids[f"heldout_1person_{sg}"] = [r["id"] for r in one if r.get("signer") == sg]
    for t in OTHER_TESTS:
        ids[t] = [r["id"] for r in bt.get(t, [])]
    return {"blocks": out, "ids": ids}


def score_y22(big_runs: Path, x_base: Path, steps: int = Y22_STEPS) -> dict:
    missing, problems, found = [], [], 0
    runs = {}
    sb = finished(x_base, "X")
    if sb is None or sb.get("name") not in (None, X_BASE_RUN) or (sb or {}).get("held_out") not in (None, "HFAD3"):
        missing.append(X_BASE_RUN)
        base = None
    else:
        base = big_blocks(read_rows(x_base / "decoded.jsonl"))
        base["max_test_clips"] = sb.get("max_test_clips")
    for arm in Y22_ARMS:
        name = run_name("y22", arm, steps=steps)
        st = finished(big_runs / name, "Y2")
        if st is None:
            missing.append(name)
            runs[arm] = None
            continue
        found += 1
        r = big_blocks(read_rows(big_runs / name / "decoded.jsonl"))
        y2 = st.get("y2") or {}
        r.update({"name": name, "max_test_clips": st.get("max_test_clips"), "smoke_subset": st.get("smoke_subset"),
                  "y2_counts": {k: y2.get(k) for k in ("poor_words", "rich_words", "signers_with_statistics",
                                                       "dict_signer_has_statistics", "made_up_examples", "examples",
                                                       "made_up_examples_signer_without_statistics",
                                                       "poor_word_clips_signer_without_statistics")}})
        runs[arm] = r

    def same(arm, key) -> bool:
        a, b = runs.get(arm), base
        if a is None or b is None:
            return False
        if a["ids"][key] != b["ids"][key]:
            problems.append(f"{a['name']}: the decoded clips of {key} differ from the base line's")
            return False
        return True

    def same2(key) -> bool:
        a, b = runs.get("path"), runs.get("noise")
        if a is None or b is None:
            return False
        if a["ids"][key] != b["ids"][key]:
            problems.append(f"path / noise: the decoded clips of {key} differ")
            return False
        return True

    def pick(r, key, m):
        if r is None:
            return None
        if key == "heldout_1person":
            return r["blocks"]["heldout_1person"][m]
        if key.startswith("heldout_1person_"):
            return r["blocks"]["heldout_1person_by_signer"][key[len("heldout_1person_"):]][m]
        return (r["blocks"]["tests"].get(key) or {}).get(m)

    vs_base = {}
    for arm in Y22_ARMS:
        r = runs.get(arm)
        ok1 = same(arm, "heldout_1person")
        d1 = sub(pick(r, "heldout_1person", "top1_pct"), pick(base, "heldout_1person", "top1_pct")) if ok1 else None
        d5 = sub(pick(r, "heldout_1person", "top5_pct"), pick(base, "heldout_1person", "top5_pct")) if ok1 else None
        signers = {}
        for sg in HFAD_SIGNERS:
            k = f"heldout_1person_{sg}"
            signers[sg] = sub(pick(r, k, "top1_pct"), pick(base, k, "top1_pct")) if same(arm, k) else None
        others = {}
        for t in OTHER_TESTS:
            dt = sub(pick(r, t, "top1_pct"), pick(base, t, "top1_pct")) if same(arm, t) else None
            others[t] = {"diff_top1": dt, "reading": None if dt is None else (
                f"{t} falls by 3 points or more" if dt <= -HELP_POINTS else "no fall of 3 points")}
        vs_base[arm] = {"diff_top1_1person": d1,
                        "reading": reading(d1, up="made-up signers help new people on dictionary-only words"),
                        "diff_top5_1person": d5, "diff_top1_1person_by_signer": signers, "other_tests": others}
    ok = same2("heldout_1person")
    dnp = sub(pick(runs.get("noise"), "heldout_1person", "top1_pct"),
              pick(runs.get("path"), "heldout_1person", "top1_pct")) if ok else None
    pr = vs_base["path"]["reading"]
    note = None
    if dnp is not None and pr is not None:
        if pr.startswith("made-up signers help") and dnp > -HELP_POINTS:
            note = "the gain is from any variation, not from real signers"
        elif pr.startswith("made-up signers help"):
            note = "real differences between people beat random ones of the same size"
        else:
            note = "path does not help, so noise against path says nothing about real signers"
    return {"big_runs_dir": show(big_runs), "x_base_dir": show(x_base), "steps": steps, "n_runs": N_RUNS_Y22,
            "n_runs_found_done": found, "missing_runs": missing, "problems": sorted(set(problems)),
            "base": None if base is None else {"blocks": base["blocks"], "max_test_clips": base.get("max_test_clips")},
            "runs": {arm: (None if r is None else {k: v for k, v in r.items() if k != "ids"}) for arm, r in runs.items()},
            "vs_base": vs_base,
            "noise_vs_path": {"diff_top1_1person": dnp,
                              "reading": reading(dnp, up="noise above path", down="path above noise"), "note": note}}


# ------------------------------------------------------------------ markdown
def f(x, nd=2) -> str:
    return "withheld" if x is None else f"{x:.{nd}f}"


def cnt(b: dict | None, k: str = "top1") -> str:
    if not b or not b.get("n"):
        return "-"
    return f"{b[k]}/{b['n']} = {f(b[k + '_pct'])} %"


def markdown(res: dict) -> str:
    y1, y2 = res["y21"], res["y22"]
    md = [f"# Stage Y2 results ({PLAN})", ""]
    md += ["## Y2.1 more variations on W34 (81 outputs, 8 test people; base lines from round 1)", "",
           f"Runs `{y1['runs_dir']}` ({y1['n_runs_found_done']} of {y1['n_runs']} found, {y1['steps']} steps); round 1 "
           f"`{y1['y_runs_dir']}`.", ""]
    if y1["missing_runs"]:
        md += ["**Missing runs (every mean, difference and reading that needs them is withheld):** " +
               ", ".join(f"`{n}`" for n in y1["missing_runs"]), ""]
    md += ["| run | poor words | rich words | made-up share of examples |", "|---|---|---|---|"]
    for name, r in y1["runs"].items():
        if r is None:
            md.append(f"| {name} | missing | | |")
            continue
        note = f" (first {r['max_test_clips']} clips per kind)" if r.get("max_test_clips") else ""
        ms = r.get("made_up_share_of_examples")
        md.append(f"| {name}{note} | {cnt(r['blocks']['poor'])} | {cnt(r['blocks']['rich'])} | "
                  f"{'-' if ms is None else f'{ms:.3f}'} |")
    md += ["", "Per arm (plain mean of the 6 runs, %):", "",
           "| arm | runs | poor top-1 | poor top-5 | rich top-1 | rich top-5 |", "|---|---|---|---|---|---|"]
    for arm, m in y1["means"].items():
        md.append(f"| {arm} | {m['runs_found']} | {f(m['poor_top1_pct'])} | {f(m['poor_top5_pct'])} | "
                  f"{f(m['rich_top1_pct'])} | {f(m['rich_top5_pct'])} |")
    ce = y1["ceiling"]
    md += ["", f"Ceiling, real2 minus base (poor): {f(ce['real2_minus_base_poor_top1'])} points"
               + (f" ({ce['note']})" if ce.get("note") else "") + f"; round 1's path minus base: "
               f"{f(y1['round1_path_minus_base_poor_top1'])} points (Addendum 48: path {ROUND1_PATH_POOR:.2f} %).", "",
           "**Readings (top-1 on the poor words, mean of the 6 runs; 3 points):**", "",
           "| arm | minus base | reading | minus round 1's path | reading | share of real2's gain | rich minus base | "
           "rich words |", "|---|---|---|---|---|---|---|---|"]
    for arm, v in y1["arms"].items():
        md.append(f"| {arm} | {f(v['diff_poor_top1_vs_base'])} | {v['reading_vs_base'] or 'withheld'} | "
                  f"{f(v['diff_poor_top1_vs_path'])} | {v['reading_vs_path'] or 'withheld'} | "
                  f"{f(v['share_of_real2_gain'], 3)} | {f(v['diff_rich_top1_vs_base'])} | {v['rich'] or 'withheld'} |")
    md += ["", "Paired differences per (cut, seed), poor words, top-1 points (a description):", "",
           "| comparison | " + " | ".join(cut_key(c, s) for c, s in PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    for arm, v in y1["arms"].items():
        for what in ("base", "path"):
            md.append(f"| {arm} - {what} | " + " | ".join(f(v[f"paired_diff_poor_top1_vs_{what}"][cut_key(c, s)], 1)
                                                         for c, s in PAIRS) + " |")
    md += ["", f"Arms that help (3 points above base): {y1['helping_arms'] or 'none'}; better than round 1's path: "
               f"{y1['better_than_path'] or 'none'}.", f"Note: {y1['note_choice']}.", ""]
    md += ["## Y2.2 the 6,420-word model with made-up signers (base line X1_p0_HFAD3_27658)", "",
           f"Runs `{y2['big_runs_dir']}` ({y2['n_runs_found_done']} of {y2['n_runs']} found, {y2['steps']} steps); base "
           f"line `{y2['x_base_dir']}`.", ""]
    if y2["missing_runs"]:
        md += ["**Missing (every difference and reading that needs them is withheld):** " +
               ", ".join(f"`{n}`" for n in y2["missing_runs"]), ""]
    if y2["problems"]:
        md += ["**Problems (those differences are withheld):** " + "; ".join(y2["problems"]), ""]
    md += ["| run | held-out, 1-person words top-1 | top-5 | " + " | ".join(HFAD_SIGNERS) + " | " +
           " | ".join(OTHER_TESTS) + " |", "|---|---|---|" + "---|" * (len(HFAD_SIGNERS) + len(OTHER_TESTS))]
    rows = [("base " + X_BASE_RUN, y2["base"])] + [(f"Y2_big_{a}", y2["runs"].get(a)) for a in Y22_ARMS]
    for label, r in rows:
        if r is None:
            md.append(f"| {label} | missing | |" + " |" * (len(HFAD_SIGNERS) + len(OTHER_TESTS)))
            continue
        b = r["blocks"]
        note = f" (first {r['max_test_clips']} clips per test)" if r.get("max_test_clips") else ""
        md.append(f"| {label}{note} | {cnt(b['heldout_1person'])} | {cnt(b['heldout_1person'], 'top5')} | " +
                  " | ".join(cnt(b["heldout_1person_by_signer"][sg]) for sg in HFAD_SIGNERS) + " | " +
                  " | ".join(cnt(b["tests"].get(t)) for t in OTHER_TESTS) + " |")
    md += ["", "**Readings (arm minus base, top-1 among 6,420 on the held-out clips of words with 1 training person; "
               "3 points):**", ""]
    for arm, v in y2["vs_base"].items():
        sg = ", ".join(f"{s} {f(d)}" for s, d in v["diff_top1_1person_by_signer"].items())
        ot = "; ".join(f"{t} {f(o['diff_top1'])} ({o['reading'] or 'withheld'})" for t, o in v["other_tests"].items())
        md.append(f"- {arm}: {f(v['diff_top1_1person'])} points -> {v['reading'] or 'withheld'}; top-5 "
                  f"{f(v['diff_top5_1person'])}; by signer: {sg}; other tests: {ot}")
    nv = y2["noise_vs_path"]
    md.append(f"- noise minus path: {f(nv['diff_top1_1person'])} points -> {nv['reading'] or 'withheld'}"
              + (f"; {nv['note']}" if nv.get("note") else ""))
    for arm in Y22_ARMS:
        r = y2["runs"].get(arm)
        if r:
            md.append(f"- counts of {r['name']}: {json.dumps(r['y2_counts'])}")
    return "\n".join(md) + "\n"


def score(runs: Path, big_runs: Path, y_runs: Path, x_base: Path, steps: int = Y21_STEPS,
          big_steps: int = Y22_STEPS) -> dict:
    return {"plan": PLAN, "y21": score_y21(runs, y_runs, steps), "y22": score_y22(big_runs, x_base, big_steps)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / Y2_RUNS), help="the Y2.1 run folders")
    ap.add_argument("--big-runs", default=str(ROOT / Y2_BIG_RUNS), help="the Y2.2 run folders")
    ap.add_argument("--y-runs", default=str(ROOT / Y_RUNS), help="round 1's run folders (base, path, real2)")
    ap.add_argument("--x-base", default=str(ROOT / X_BASE), help="the folder of X1_p0_HFAD3_27658")
    ap.add_argument("--out", default=str(ROOT / OUT))
    ap.add_argument("--steps", type=int, default=Y21_STEPS)
    ap.add_argument("--big-steps", type=int, default=Y22_STEPS)
    a = ap.parse_args(argv)
    res = score(Path(a.runs), Path(a.big_runs), Path(a.y_runs), Path(a.x_base), a.steps, a.big_steps)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print(f"wrote {show(out / 'RESULTS.md')} and {show(out / 'results.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
