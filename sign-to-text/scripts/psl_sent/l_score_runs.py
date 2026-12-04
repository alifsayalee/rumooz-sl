r"""Stage L scores (PSL_SENTENCE_PLAN.md, Addendum 29.4), from the run folders (settings.json, done.json,
decoded.jsonl), the stage-K results (results/psl_sent/stage_k/results.json) and the stage-K K0 base-line score files
(results/psl_sent/stage_l/k0_base_scores/<fold>.jsonl, written by l_train_run.py --decode-k-model). No torch.

    python -I scripts/psl_sent/l_score_runs.py --runs <psl_sent_l_runs> [--out <dir>] [--steps 3000]

Writes <out>/RESULTS.md and <out>/results.json (out defaults to --runs). Numbers only:
  L1, L2, L3, per arm: top-1 of the five held-out signers, their mean, the stage-K base line of the same arm (protocol
    S), the difference, and the reading of 29.4 applied mechanically: difference >= +3 points "helps", <= -3 "hurts",
    otherwise "no difference".
  L4, per fold: "groups" = argmax of G1 + G2 + G3 + base line (the sum of the 52 one-sign log-scores per clip), "seeds"
    = argmax of S100 + S200 + S300 + base line; their top-1, the base line alone and every single model; the means
    over the five folds; groups - seeds: >= +2 points "groups above seeds", <= -2 "groups below seeds", otherwise "no
    difference".
  L5a: top-1 on the known clips; the area under the ROC curve of the top one-sign score for known (positive) against
    unknown clips, and of the top score divided by the clip's number of input frames; the share of unknown clips
    rejected at the threshold that keeps 95 % of the known clips (l_data.reject_at_keep), for both scores.
  L5b: per test group (B, O, U) the share of clips answered OTHER; top-1 on B.
Accuracies are percent of a run's test clips; the mean over signers is the plain mean of the five percentages (as
stage K). A missing run is named and the reading of its test is withheld.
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

from rumooz_ml.psl_sent.l_data import (KEEP_KNOWN, OTHER, S_FOLDS, VARIANTS, auc, reject_at_keep,  # noqa: E402
                                       run_name, vote)

K_RESULTS = "results/psl_sent/stage_k/results.json"
BASE_SCORES = "results/psl_sent/stage_l/k0_base_scores"
HELP_POINTS = 3.0
L4_POINTS = 2.0
ARM_TESTS = (("L1", ("K0", "K1")), ("L2", ("K0",)), ("L3", ("K0", "K1")))
GROUP_VARIANTS = ("L4G1", "L4G2", "L4G3")
SEED_VARIANTS = ("L4S100", "L4S200", "L4S300")


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(k: int, n: int):
    return None if not n else 100.0 * k / n


def find_runs(runs_dir: Path) -> dict:
    """name -> {'settings', 'done', 'rows'} for every folder with a stage-L settings.json."""
    out = {}
    if not runs_dir.exists():
        return out
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        sp = d / "settings.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("stage") != "L":
            continue
        done = (d / "done.json").exists() and (d / "decoded.jsonl").exists()
        out[d.name] = {"settings": s, "done": done, "rows": read_rows(d / "decoded.jsonl") if done else []}
    return out


def top1(rows: list[dict]):
    return pct(sum(1 for r in rows if r["top1"] == r["ref"]), len(rows))


def reading(diff, points: float, up: str, down: str):
    if diff is None:
        return None
    return up if diff >= points else (down if diff <= -points else "no difference")


def score(runs_dir: Path, k_results: Path, base_dir: Path, steps: int = 3000) -> dict:
    runs = find_runs(runs_dir)
    problems: list[str] = []

    def get(v, arm, proto, fold):
        name = run_name(v, arm, proto, fold, steps)
        r = runs.get(name)
        if r is None or not r["done"]:
            return name, None
        return name, r

    kres = json.loads(k_results.read_text(encoding="utf-8")) if k_results.exists() else None
    if kres is None:
        problems.append(f"stage-K results {k_results} not found: no base line for L1 to L3")
    res = {"runs_dir": str(runs_dir), "k_results": str(k_results), "base_scores": str(base_dir), "steps": steps,
           "constants": {"help_points": HELP_POINTS, "l4_points": L4_POINTS, "keep_known": KEEP_KNOWN},
           "L1_L3": {}, "L4": {}, "L5a": None, "L5b": None, "missing_runs": [], "problems": problems}

    # ---- L1, L2, L3
    for v, arms in ARM_TESTS:
        res["L1_L3"][v] = {}
        for arm in arms:
            per, miss = {}, []
            for p in S_FOLDS:
                name, r = get(v, arm, "S", p)
                if r is None:
                    miss.append(name)
                    per[p] = None
                else:
                    per[p] = {"n": len(r["rows"]), "top1": top1(r["rows"]),
                              "top1_correct": sum(1 for x in r["rows"] if x["top1"] == x["ref"])}
            res["missing_runs"] += miss
            vals = [per[p]["top1"] for p in S_FOLDS if per[p]]
            mean = statistics.mean(vals) if len(vals) == len(S_FOLDS) else None
            base = None
            base_per = None
            if kres is not None:
                ks = (kres.get("S") or {}).get(arm) or {}
                base = (ks.get("top1") or {}).get("mean")
                base_per = {p: (ks.get("per_signer", {}).get(p) or {}).get("top1") for p in S_FOLDS}
            diff = None if mean is None or base is None else mean - base
            res["L1_L3"][v][arm] = {"per_signer": per, "mean": mean, "partial_mean": statistics.mean(vals) if vals else None,
                                    "n_runs": len(vals), "base_per_signer": base_per, "base_mean": base, "diff": diff,
                                    "reading": reading(diff, HELP_POINTS, "helps", "hurts"),
                                    "missing": miss}

    # ---- L4
    folds, groups_acc, seeds_acc, base_acc = {}, [], [], []
    for p in S_FOLDS:
        f = {"base": None, "single": {}, "groups": None, "seeds": None, "missing": []}
        bpath = base_dir / f"{p}.jsonl"
        base_rows = read_rows(bpath) if bpath.exists() else None
        bmeta_p = bpath.with_suffix(".meta.json")
        base_tokens = json.loads(bmeta_p.read_text(encoding="utf-8")).get("tokens") if bmeta_p.exists() else None
        if base_rows is None:
            f["missing"].append(str(bpath))
        else:
            f["base"] = {"n": len(base_rows), "top1": top1(base_rows)}
        models = {}
        for v in GROUP_VARIANTS + SEED_VARIANTS:
            name, r = get(v, "K0", "S", p)
            if r is None:
                f["missing"].append(name)
                res["missing_runs"].append(name)
                f["single"][v] = None
            else:
                models[v] = r
                f["single"][v] = {"n": len(r["rows"]), "top1": top1(r["rows"])}

        def do_vote(vs):
            if base_rows is None or any(v not in models for v in vs):
                return None
            toks = [models[v]["settings"]["tokens"] for v in vs]
            if base_tokens is not None:
                toks.append(base_tokens)
            if any(t != toks[0] for t in toks):
                problems.append(f"L4 {p}: the models' sign lists differ; no vote")
                return None
            tokens = toks[0]
            by_id = [{r["id"]: r for r in models[v]["rows"]} for v in vs] + [{r["id"]: r for r in base_rows}]
            ids = [r["id"] for r in base_rows]
            if any(set(b) != set(ids) for b in by_id):
                problems.append(f"L4 {p}: the models' test clips differ; no vote")
                return None
            ok = 0
            for i in ids:
                _, j = vote([b[i]["scores"] for b in by_id])
                ok += tokens[j] == by_id[-1][i]["ref"]
            return {"n": len(ids), "top1": pct(ok, len(ids)), "top1_correct": ok}

        f["groups"], f["seeds"] = do_vote(GROUP_VARIANTS), do_vote(SEED_VARIANTS)
        folds[p] = f
        if f["groups"]:
            groups_acc.append(f["groups"]["top1"])
        if f["seeds"]:
            seeds_acc.append(f["seeds"]["top1"])
        if f["base"]:
            base_acc.append(f["base"]["top1"])
    n = len(S_FOLDS)
    gm = statistics.mean(groups_acc) if len(groups_acc) == n else None
    sm = statistics.mean(seeds_acc) if len(seeds_acc) == n else None
    bm = statistics.mean(base_acc) if len(base_acc) == n else None
    d = None if gm is None or sm is None else gm - sm
    single_means = {}
    for v in GROUP_VARIANTS + SEED_VARIANTS:
        xs = [folds[p]["single"][v]["top1"] for p in S_FOLDS if folds[p]["single"][v]]
        single_means[v] = statistics.mean(xs) if len(xs) == n else None
    res["L4"] = {"folds": folds, "groups_mean": gm, "seeds_mean": sm, "base_mean": bm, "single_means": single_means,
                 "groups_minus_seeds": d,
                 "reading": reading(d, L4_POINTS, "groups above seeds", "groups below seeds"),
                 "base_mean_stage_k": (((kres or {}).get("S") or {}).get("K0") or {}).get("top1", {}).get("mean")}

    # ---- L5a
    name, r = get("L5a", "K1", "R", "0")
    if r is None:
        res["missing_runs"].append(name)
    else:
        rows = r["rows"]
        kn = [x for x in rows if x["group"] == "known"]
        un = [x for x in rows if x["group"] == "unknown"]
        ks, us = [x["top_score"] for x in kn], [x["top_score"] for x in un]
        kf, uf = [x["top_score"] / x["n_frames"] for x in kn], [x["top_score"] / x["n_frames"] for x in un]
        res["L5a"] = {"n_known": len(kn), "n_unknown": len(un), "n_outputs": len(r["settings"]["tokens"]),
                      "known_top1": top1(kn),
                      "known_top1_correct": sum(1 for x in kn if x["top1"] == x["ref"]),
                      "auc_top_score": auc(ks, us), "auc_top_score_per_frame": auc(kf, uf),
                      "reject_top_score": reject_at_keep(ks, us), "reject_top_score_per_frame": reject_at_keep(kf, uf),
                      "sets": r["settings"].get("l5_sets")}

    # ---- L5b
    name, r = get("L5b", "K1", "R", "0")
    if r is None:
        res["missing_runs"].append(name)
    else:
        rows = r["rows"]
        out = {"n_outputs": len(r["settings"]["tokens"]), "sets": r["settings"].get("l5_sets"), "groups": {}}
        for g in ("B", "O", "U"):
            gr = [x for x in rows if x["group"] == g]
            out["groups"][g] = {"n": len(gr), "answered_other": pct(sum(1 for x in gr if x["top1"] == OTHER), len(gr)),
                                "answered_other_count": sum(1 for x in gr if x["top1"] == OTHER)}
        b = [x for x in rows if x["group"] == "B"]
        out["B_top1"] = top1(b)
        out["B_top1_correct"] = sum(1 for x in b if x["top1"] == x["ref"])
        res["L5b"] = out
    res["missing_runs"] = sorted(set(res["missing_runs"]))
    res["n_runs_found_done"] = sum(1 for x in runs.values() if x["done"])
    res["n_runs_expected"] = sum(len(v["arms"]) * len(v.get("folds", S_FOLDS)) for v in VARIANTS.values())
    return res


def f(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def share(x):
    return None if x is None else 100.0 * x


def markdown(res: dict) -> str:
    L = ["# Stage L: five ideas from the papers on PakSign (PSL_SENTENCE_PLAN.md, Addendum 29.4): results", "",
         f"Made by scripts/psl_sent/l_score_runs.py from `{res['runs_dir']}` ({res['n_runs_found_done']} of "
         f"{res['n_runs_expected']} runs done, {res['steps']} steps), the stage-K results `{res['k_results']}` and the "
         f"K0 base-line scores `{res['base_scores']}`. Top-1 in percent of the test clips.", ""]
    if res["missing_runs"]:
        L += [f"**Missing runs ({len(res['missing_runs'])}); the readings that need them are withheld:** " +
              ", ".join(res["missing_runs"]), ""]
    if res["problems"]:
        L += ["**Problems:**", ""] + [f"- {p}" for p in res["problems"]] + [""]
    L += ["## L1 no variation, L2 smoothing and speed, L3 gap filling (protocol S)", "",
          f"Reading (29.4): mean of the five signers minus the stage-K base line of the same arm; >= +{HELP_POINTS:g} "
          f"helps, <= -{HELP_POINTS:g} hurts, between: no difference.", "",
          "| test | arm | " + " | ".join(S_FOLDS) + " | mean | base line (stage K) | difference | reading |",
          "|---|---|" + "---|" * (len(S_FOLDS) + 4)]
    for v, arms in res["L1_L3"].items():
        for arm, x in arms.items():
            L.append(f"| {v} | {arm} | " + " | ".join(f(x["per_signer"][p] and x["per_signer"][p]["top1"])
                                                     for p in S_FOLDS) +
                     f" | {f(x['mean'])} | {f(x['base_mean'])} | {f(x['diff'])} | "
                     f"{x['reading'] or 'withheld'} |")
    bl = []
    for arm in ("K0", "K1"):
        bp = (res["L1_L3"]["L1"].get(arm) or {}).get("base_per_signer") or {}
        bl.append(f"{arm} " + ", ".join(f"{p} {f(bp.get(p))}" for p in S_FOLDS))
    L += ["", "Stage-K base line per signer: " + "; ".join(bl), ""]
    l4 = res["L4"]
    L += ["## L4 voting over groups of points (arm K0, protocol S)", "",
          "Votes: the 52 one-sign log-scores per clip added, the best sign taken. groups = G1 (right hand + body) + G2 "
          "(left hand + body) + G3 (both hands, no body) + base line; seeds = three K0 models on all points (seeds + 100, "
          f"+ 200, + 300) + base line. Reading (29.4): groups - seeds >= +{L4_POINTS:g} groups above seeds, <= "
          f"-{L4_POINTS:g} groups below seeds, between: no difference.", "",
          "| fold | base line | G1 | G2 | G3 | S100 | S200 | S300 | groups vote | seeds vote |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in S_FOLDS:
        x = l4["folds"][p]
        sg = x["single"]
        L.append(f"| {p} | {f(x['base'] and x['base']['top1'])} | " +
                 " | ".join(f(sg[v] and sg[v]["top1"]) for v in GROUP_VARIANTS + SEED_VARIANTS) +
                 f" | {f(x['groups'] and x['groups']['top1'])} | {f(x['seeds'] and x['seeds']['top1'])} |")
    sm = l4["single_means"]
    L.append(f"| mean | {f(l4['base_mean'])} | " + " | ".join(f(sm[v]) for v in GROUP_VARIANTS + SEED_VARIANTS) +
             f" | {f(l4['groups_mean'])} | {f(l4['seeds_mean'])} |")
    L += ["", f"Base line mean from the score files {f(l4['base_mean'])}; stage K's own K0 protocol-S mean "
          f"{f(l4['base_mean_stage_k'])}.",
          f"groups - seeds: {f(l4['groups_minus_seeds'])} points: {l4['reading'] or 'withheld'}.", ""]
    a, b = res["L5a"], res["L5b"]
    L += ["## L5 unknown signs (arm K1, random split 0)", ""]
    if a is None:
        L += ["L5a: run missing, withheld.", ""]
    else:
        ra, rf = a["reject_top_score"], a["reject_top_score_per_frame"]
        L += [f"**L5a** (trained on {a['n_outputs']} signs B + O; test: {a['n_known']} known clips, {a['n_unknown']} "
              f"clips of the 10 unknown signs U)", "",
              f"- top-1 on the known clips: {f(a['known_top1'])} % ({a['known_top1_correct']} of {a['n_known']})",
              "", "| score | area under the ROC curve (known vs unknown) | threshold | known kept | unknown rejected |",
              "|---|---|---|---|---|",
              f"| top one-sign score | {f(a['auc_top_score'], 4)} | {f(ra['threshold'], 4)} | "
              f"{f(share(ra['known_kept']))} % | {f(share(ra['unknown_rejected']))} % |",
              f"| top score / frames | {f(a['auc_top_score_per_frame'], 4)} | {f(rf['threshold'], 4)} | "
              f"{f(share(rf['known_kept']))} % | {f(share(rf['unknown_rejected']))} % |",
              "", f"Threshold: the known clips' {100 * KEEP_KNOWN:g} % point (the ceil(0.95 n)-th highest known score); "
              "a clip is accepted when its score is at or above it.", ""]
    if b is None:
        L += ["L5b: run missing, withheld.", ""]
    else:
        L += [f"**L5b** (trained on the 32 signs B plus one output OTHER = the 10 signs O; {b['n_outputs']} outputs)", "",
              "| test group | clips | answered OTHER |", "|---|---|---|"]
        for g, lab in (("B", "B (known, own output)"), ("O", "O (other, seen as one class)"), ("U", "U (unknown, never seen)")):
            x = b["groups"][g]
            L.append(f"| {lab} | {x['n']} | {f(x['answered_other'])} % ({x['answered_other_count']}) |")
        L += ["", f"- top-1 on B: {f(b['B_top1'])} % ({b['B_top1_correct']} of {b['groups']['B']['n']})", ""]
    sets = (a or {}).get("sets") or (b or {}).get("sets")
    if sets:
        L += ["Sign sets (numpy default_rng(20261205)): U = " + ", ".join(sets["U"]) + "; O = " + ", ".join(sets["O"]) +
              "; B = the other 32.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--k-results", default=str(ROOT / K_RESULTS))
    ap.add_argument("--base-scores", default=str(ROOT / BASE_SCORES))
    a = ap.parse_args(argv)
    runs_dir = Path(a.runs)
    out = Path(a.out) if a.out else runs_dir
    out.mkdir(parents=True, exist_ok=True)
    res = score(runs_dir, Path(a.k_results), Path(a.base_scores), a.steps)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown(res), encoding="utf-8")
    print(f"wrote {out / 'RESULTS.md'} and results.json; {res['n_runs_found_done']} of {res['n_runs_expected']} runs "
          f"done; missing {len(res['missing_runs'])}; problems {len(res['problems'])}", flush=True)
    for m in res["missing_runs"]:
        print("  missing: " + m, flush=True)
    for p in res["problems"]:
        print("  " + p, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
