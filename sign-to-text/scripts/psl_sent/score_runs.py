r"""Score the stage-A runs (PSL_SENTENCE_PLAN.md v2 section 6). Reads ONLY the saved run outputs.

    python -I scripts/psl_sent/score_runs.py --runs <dir with W_fold1_seed0/ ...> [--out <dir>]

Reads <runs>/<arm>_fold<k>_seed<s>/decoded.jsonl (+ settings.json, inputs.json, done.json) and the family table
configs/psl_sent/sign_families.csv (lenient WER). Writes <out>/results.json and <out>/RESULTS.md:
  - per arm: WER on the held-out person's real sentences (test 1) per fold and pooled (78 signs), strict and
    lenient, with substitutions / deletions / insertions, and the range over folds (Q1);
  - reference lines next to every WER (always 'that aaia(came)', always 'that', silent);
  - the seed check (arm S, fold 1, seeds 0 and 1) and every "X beats Y" decision with its three parts;
  - tests 2 (written / random order), 3 (single signs: share with the right sign as the only output) and 4;
  - the ten sentences with what every arm said, per fold, and the three unscored sentences.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml.metrics import EditCounts  # noqa: E402
from rumooz_ml.psl_sent import schema as S  # noqa: E402
from rumooz_ml.psl_sent.scoring import (REFERENCE_LINES, beats, exact_share, frac, load_families, per_clip,  # noqa: E402
                                        reference_lines, seed_check, verdict, wer)

ARMS = ("W", "R", "S", "SM")
FOLDS = (1, 2, 3)
WER_TESTS = (("test1", "real sentences of the held-out person (test 1)"),
             ("test2_written", "stitched sentences, written order (test 2)"),
             ("test2_random", "stitched sentences, random order (test 2)"),
             ("test4", "real sentences of the two training people (test 4)"))


def pct(x) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def counts_dict(c: EditCounts) -> dict:
    return {"wer": c.wer if c.ref_len else None, "errors": c.errors, "sub": c.sub, "del": c.dele, "ins": c.ins,
            "ref_len": c.ref_len}


def load_runs(runs_dir: Path) -> dict:
    runs = {}
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or not (d / "done.json").exists() or not (d / "decoded.jsonl").exists():
            continue
        st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (d / "decoded.jsonl").read_text(encoding="utf-8").splitlines() if line]
        inputs = json.loads((d / "inputs.json").read_text(encoding="utf-8")) if (d / "inputs.json").exists() else {}
        by_test: dict[str, dict] = {}
        for r in rows:
            by_test.setdefault(r["test"], {})[r["id"]] = r
        runs[(st["arm"], int(st["fold"]), int(st["seed"]))] = {"dir": d.name, "settings": st, "tests": by_test,
                                                               "inputs": inputs}
    return runs


SAME_SETTINGS = ("steps", "batch", "max_len", "amp", "vocab_size")


def check_runs(runs: dict) -> list[str]:
    """Reasons to refuse scoring: a smoke-model run, settings or input hashes that differ between runs."""
    bad = []
    for k, r in runs.items():
        if r["settings"].get("smoke_model"):
            bad.append(f"{r['dir']}: trained with --smoke-model (test model, not the plan's)")
    for s in SAME_SETTINGS:
        vals = {json.dumps(r["settings"].get(s)) for r in runs.values()}
        if len(vals) > 1:
            bad.append(f"setting '{s}' differs between runs: {sorted(vals)}")

    def same(label, getter, keys):
        vals = {}
        for k in keys:
            vals.setdefault(json.dumps(getter(runs[k]), sort_keys=True), []).append(runs[k]["dir"])
        if len(vals) > 1:
            bad.append(f"{label} differs between runs: {sorted(vals.values())}")

    allk = list(runs)
    same("point pack hash", lambda r: r["inputs"].get("points", {}).get("sha256"), allk)
    same("code hashes", lambda r: r["inputs"].get("code"), allk)
    for name in (S.F_VOCAB, S.F_BANNED):
        same(f"fold file {name}", lambda r, n=name: r["inputs"].get("fold_files", {}).get(n), allk)
    for f in FOLDS:
        keys = [k for k in runs if k[1] == f]
        for name in (S.f_forbidden(f), S.f_tests(f), S.f_test2(f)):
            same(f"fold file {name}", lambda r, n=name: r["inputs"].get("fold_files", {}).get(n), keys)
    same("sentence file hash", lambda r: r["inputs"].get("sentences", {}).get("sha256"),
         [k for k in runs if k[0] in ("S", "SM")])
    return bad


def items(run, test):
    t = run["tests"].get(test, {})
    ids = sorted(t)
    return ids, [t[i]["ref"] for i in ids], [t[i]["hyp"] for i in ids]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--families", default=str(ROOT / S.FAMILIES))
    ap.add_argument("--boot", type=int, default=10_000)
    a = ap.parse_args(argv)
    runs_dir = Path(a.runs)
    out = Path(a.out) if a.out else runs_dir
    out.mkdir(parents=True, exist_ok=True)
    fam = load_families(a.families)
    runs = load_runs(runs_dir)
    problems = check_runs(runs)
    if problems:
        for p in problems:
            print("REFUSED:", p)
        return 2
    expected =[(arm, f, 0) for arm in ARMS for f in FOLDS] + [("S", 1, 1)]
    missing = [f"{x}_fold{f}_seed{s}" for x, f, s in expected if (x, f, s) not in runs]
    res: dict = {"runs_found": sorted(r["dir"] for r in runs.values()), "runs_missing": missing,
                 "families_file": a.families, "reference_lines": [n for n, _ in REFERENCE_LINES]}
    md: list[str] = ["# PSL sentence model, stage A: results", "",
                     "Plan: docs/ml/PSL_SENTENCE_PLAN.md v2. Written by scripts/psl_sent/score_runs.py from the saved "
                     "run outputs only. WER = share of signs wrong, missing or extra (can exceed 100%). "
                     "Strict counting is the main one; lenient counts forms of one word as the same sign.", ""]
    md.append(f"Runs found: {len(runs)} of 13." + (f" MISSING: {', '.join(missing)}." if missing else ""))
    # consistency of inputs across runs
    hashes = {}
    for r in runs.values():
        hashes.setdefault("points", set()).add(r["inputs"].get("points", {}).get("sha256"))
        hashes.setdefault("code", set()).add(json.dumps(r["inputs"].get("code"), sort_keys=True))
    res["inputs_consistent"] = {k: len(v) == 1 for k, v in hashes.items()}
    md.append(f"Same point pack in every run: {res['inputs_consistent'].get('points')}; same code in every run: "
              f"{res['inputs_consistent'].get('code')}.")
    md.append("")
    fold_label = {f: S.FOLD_NAME[f] for f in FOLDS}

    # ---------------------------------------------------------------- WER tables
    tables = {}
    for test, title in WER_TESTS:
        tables[test] = {}
        for mode, famx in (("strict", None), ("lenient", fam)):
            tab = {}
            for arm in ARMS:
                per_fold, pooled = {}, EditCounts()
                for f in FOLDS:
                    run = runs.get((arm, f, 0))
                    if not run:
                        continue
                    _, refs, hyps = items(run, test)
                    if not refs:
                        continue
                    c = wer(refs, hyps, famx)
                    per_fold[f] = c
                    pooled = pooled + c
                wers = [frac(c) for c in per_fold.values()]
                tab[arm] = {"folds": {f: counts_dict(c) for f, c in per_fold.items()}, "pooled": counts_dict(pooled),
                            "range_over_folds": [float(min(wers)), float(max(wers))] if wers else None,
                            "complete": len(per_fold) == 3}
            # reference lines on the same references (taken from any run of that fold)
            refl = {}
            for f in FOLDS:
                run = next((runs[k] for k in runs if k[1] == f), None)
                if run:
                    _, refs, _ = items(run, test)
                    if refs:
                        refl[f] = reference_lines(refs, famx)
            pooled_ref = {n: sum((refl[f][n] for f in refl), EditCounts()) for n, _ in REFERENCE_LINES}
            tab["_reference_lines"] = {"folds": {f: {n: counts_dict(c) for n, c in v.items()} for f, v in refl.items()},
                                       "pooled": {n: counts_dict(c) for n, c in pooled_ref.items()}}
            tables[test][mode] = tab
    res["wer_tables"] = tables

    def table_md(test, mode):
        tab = tables[test][mode]
        lines = [f"| arm | {' | '.join(fold_label[f] for f in FOLDS)} | pooled | range over folds | sub / del / ins (pooled) |",
                 "|---|" + "---|" * (len(FOLDS) + 3)]
        for arm in ARMS:
            t = tab[arm]
            cells = [pct(t["folds"][f]["wer"]) if f in t["folds"] else "missing" for f in FOLDS]
            rng = t["range_over_folds"]
            p = t["pooled"]
            lines.append(f"| {arm} | {' | '.join(cells)} | {pct(p['wer'])} ({p['errors']}/{p['ref_len']}) | "
                         f"{pct(rng[0]) + ' to ' + pct(rng[1]) if rng else 'n/a'} | {p['sub']} / {p['del']} / {p['ins']} |")
        rl = tab["_reference_lines"]
        for n, _ in REFERENCE_LINES:
            cells = [pct(rl["folds"][f][n]["wer"]) if f in rl["folds"] else "n/a" for f in FOLDS]
            lines.append(f"| reference: {n} | {' | '.join(cells)} | {pct(rl['pooled'][n]['wer'])} | | |")
        return lines

    # ---------------------------------------------------------------- seed check
    s0, s1 = runs.get(("S", 1, 0)), runs.get(("S", 1, 1))
    if s0 and s1:
        _, r0, h0 = items(s0, "test1")
        _, r1, h1 = items(s1, "test1")
        sc = seed_check(wer(r0, h0), wer(r1, h1))
        sc_l = seed_check(wer(r0, h0, fam), wer(r1, h1, fam))
        seed_ok = sc["passed"]
    else:
        sc = sc_l = {"diff_points": None, "passed": False, "note": "seed-1 or seed-0 run of S on fold 1 missing"}
        seed_ok = False
    res["seed_check"] = {"strict": sc, "lenient": sc_l}
    md += [f"## Seed check (arm S, {S.FOLD_NAME[1]}, seeds 0 and 1, real sentences)", ""]
    if sc.get("diff_points") is None:
        md.append("Not available (a run is missing), so every comparison between arms is reported as 'cannot tell'.")
    else:
        md.append(f"The two seeds differ by {sc['diff_points']:.1f} points (strict; lenient {sc_l['diff_points']:.1f}). "
                  + ("Below 10 points: comparisons between arms may be made." if seed_ok else
                     "10 points or more: EVERY comparison between arms is 'cannot tell'."))
    md.append("")

    # ---------------------------------------------------------------- Q1
    md += ["## Q1: how well does each arm read REAL signed sentences of a person it never saw? (test 1)", "",
           "Pooled over the three folds = 30 clips, 78 signs; one sign is about 1.3 points. The range is over the folds. "
           "Below 80.8% means the model reads signs rather than guessing.", "", "Strict:", ""]
    md += table_md("test1", "strict")
    md += ["", "Lenient (forms of one word count as the same sign):", ""]
    md += table_md("test1", "lenient")
    md.append("")

    # ---------------------------------------------------------------- Q2 comparisons
    comps = {}
    md += ["## Q2: comparisons between arms (test 1, seed 0)", "",
           "'X beats Y' only if X is lower in all three folds (a tie is not lower), the pooled difference is at least "
           "10 points, AND the paired bootstrap over the 30 clips (10,000 resamples) gives a 95% range of "
           "WER(X) - WER(Y) entirely below 0. Note: SM had twice the training time of S.", "",
           "| X | Y | lower in all folds | pooled diff (points, + = X better) | bootstrap 95% range of X - Y | strict verdict | lenient verdict |",
           "|---|---|---|---|---|---|---|"]
    for x, y in itertools.permutations(ARMS, 2):
        if not all((arm, f, 0) in runs for arm in (x, y) for f in FOLDS):
            comps[f"{x}>{y}"] = {"available": False}
            md.append(f"| {x} | {y} | | | | not available (a run is missing) | |")
            continue
        entry = {"available": True}
        for mode, famx in (("strict", None), ("lenient", fam)):
            fx, fy, cx, cy = {}, {}, [], []
            for f in FOLDS:
                ix, rx, hx = items(runs[(x, f, 0)], "test1")
                iy, ry, hy = items(runs[(y, f, 0)], "test1")
                if ix != iy:
                    raise SystemExit(f"fold {f}: arms {x} and {y} have different test-1 clips")
                px, py = per_clip(rx, hx, famx), per_clip(ry, hy, famx)
                fx[f], fy[f] = sum(px, EditCounts()), sum(py, EditCounts())
                cx += px
                cy += py
            b = beats(fx, fy, cx, cy, n_boot=a.boot)
            b["verdict"] = verdict(x, y, b, seed_ok)
            entry[mode] = b
        comps[f"{x}>{y}"] = entry
        st, le = entry["strict"], entry["lenient"]
        md.append(f"| {x} | {y} | {st['lower_in_all_folds']} | {st['pooled_diff_points']:+.1f} | "
                  f"{100 * st['bootstrap']['lo']:+.1f} to {100 * st['bootstrap']['hi']:+.1f} | {st['verdict']} | "
                  f"{le['verdict']} |")
    res["comparisons"] = comps
    md.append("")
    concl = []
    for x, y in itertools.permutations(ARMS, 2):
        e = comps.get(f"{x}>{y}", {})
        if e.get("available") and e["strict"]["beats"] != e["lenient"]["beats"]:
            concl.append(f"- Strict and lenient differ for '{x} beats {y}': strict says {e['strict']['verdict']}; "
                         f"lenient says {e['lenient']['verdict']}.")
    if not concl:
        concl.append("- Strict and lenient counting lead to the same conclusions.")
    swe = comps.get("S>W", {})
    if not (swe.get("available") and swe["strict"]["beats"] and seed_ok):
        concl.append("- S does not beat W by the rule: stitching has not been shown to matter here.")
    else:
        concl.append("- S beats W by the rule.")
    res["conclusions"] = concl
    md += concl + [""]

    # ---------------------------------------------------------------- tests 2 and 4
    for test, title in WER_TESTS[1:]:
        md += [f"## {title[0].upper() + title[1:]}", "", "Strict:", ""]
        md += table_md(test, "strict")
        md += ["", "Lenient:", ""]
        md += table_md(test, "lenient")
        md.append("")

    # ---------------------------------------------------------------- test 3
    t3 = {}
    md += ["## Single signs of the held-out person (test 3): share with the right sign as the only output", "",
           f"| arm | {' | '.join(fold_label[f] for f in FOLDS)} | pooled | pooled, lenient |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        row, ok_all, n_all, okl_all = {}, 0, 0, 0
        for f in FOLDS:
            run = runs.get((arm, f, 0))
            if not run:
                continue
            _, refs, hyps = items(run, "test3")
            ok, n = exact_share(refs, hyps)
            okl, _ = exact_share(refs, hyps, fam)
            row[f] = {"right": ok, "n": n, "share": ok / n if n else None, "right_lenient": okl}
            ok_all, n_all, okl_all = ok_all + ok, n_all + n, okl_all + okl
        t3[arm] = {"folds": row, "pooled": {"right": ok_all, "n": n_all, "share": ok_all / n_all if n_all else None,
                                            "right_lenient": okl_all}}
        cells = [pct(row[f]["share"]) if f in row else "missing" for f in FOLDS]
        md.append(f"| {arm} | {' | '.join(cells)} | {pct(ok_all / n_all) if n_all else 'n/a'} ({ok_all}/{n_all}) | "
                  f"{pct(okl_all / n_all) if n_all else 'n/a'} |")
    res["test3"] = t3
    md.append("")

    # ---------------------------------------------------------------- seed-1 run, listed on its own
    if s1:
        _, r1, h1 = items(s1, "test1")
        c = wer(r1, h1)
        res["S_fold1_seed1_test1"] = counts_dict(c)
        md += [f"Arm S, {S.FOLD_NAME[1]}, seed 1 (seed check only, not in the tables above): test 1 WER "
               f"{pct(c.wer)} ({c.errors}/{c.ref_len}).", ""]

    # ---------------------------------------------------------------- contained runs (from the S / SM run outputs)
    cr_rows = {}
    for k in sorted(runs):
        if k[0] in ("S", "SM"):
            cr = ((runs[k]["settings"].get("sentence_counts") or {}).get("contained_runs"))
            if cr is not None:
                cr_rows[runs[k]["dir"]] = cr
    res["contained_runs"] = cr_rows
    md += ["## Training sentences that contain a real test sentence as a run of signs (reported, not acted on)", ""]
    if not cr_rows:
        md += ["Not recorded in any S / SM run.", ""]
    else:
        seqs = sorted({s for v in cr_rows.values() for s in v})
        md += ["| real sentence | " + " | ".join(cr_rows) + " |", "|---|" + "---|" * len(cr_rows)]
        for s in seqs:
            md.append(f"| {s} | " + " | ".join(str(v.get(s, "n/a")) for v in cr_rows.values()) + " |")
        md.append("")

    # ---------------------------------------------------------------- sentence listing
    md += ["## The real sentences and what each arm said", ""]
    listing = {}
    for f in FOLDS:
        md += [f"### {fold_label[f]}", ""]
        keys = [(arm, f, 0) for arm in ARMS] + ([("S", 1, 1)] if f == 1 else [])
        keys = [k for k in keys if k in runs]
        if not keys:
            md += ["No run.", ""]
            continue
        ids, refs, _ = items(runs[keys[0]], "test1")
        uid, _, _ = items(runs[keys[0]], "test1_unscored")
        md += ["| clip | true signs | " + " | ".join(f"{k[0]} (seed {k[2]})" for k in keys) + " |",
               "|---|---|" + "---|" * len(keys)]
        for i, ref in zip(ids, refs):
            said = [" ".join(runs[k]["tests"]["test1"][i]["hyp"]) or "(nothing)" for k in keys]
            listing.setdefault(str(f), []).append({"id": i, "ref": ref, "said": dict(zip([f"{k[0]}_seed{k[2]}" for k in keys], said))})
            md.append(f"| {i.split('/', 1)[1]} | {' '.join(ref)} | " + " | ".join(said) + " |")
        for i in uid:
            said = [" ".join(runs[k]["tests"]["test1_unscored"][i]["hyp"]) or "(nothing)" for k in keys]
            listing.setdefault(str(f), []).append({"id": i, "ref": None, "said": dict(zip([f"{k[0]}_seed{k[2]}" for k in keys], said))})
            md.append(f"| {i.split('/', 1)[1]} (no sign list, not scored) | ? | " + " | ".join(said) + " |")
        md.append("")
    res["listing"] = listing
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out / 'results.json'} and {out / 'RESULTS.md'} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
