"""M3 end-to-end pipeline for ONE unattended GPU session (Kaggle "Save & Run All", 12 h limit) or a local run.

    1. Pilot   m3_pilot.yaml (1-shot, scored on the held-out dictionary take, never on HFAD) at each epoch
               budget (default 30 / 100 / 200), each in results/m3_pilot/e<budget>/.
    2. Select  per condition, the smallest budget whose mean held-out top-1 over seeds is within 1.0 percentage
               point of that condition's best mean -> results/m3_selection.json (pure function: select_budgets).
    3. Grid    m3_grid.yaml on the HFAD test pairs, ONE train_grid call with per-condition epochs
               (conditions.<c>.train.epochs, which train_grid supports) -> results/m3_grid/.
    4. Merge   mean +- sd over seeds of top-1 / top-5 on all / full / clean, condition x shots ->
               results/m3_final_aggregate.csv / .md and results/m3_summary.md; zip of the results folder.

    python scripts/kaggle_pipeline.py                      # everything, defaults (--stage all)
    python scripts/kaggle_pipeline.py --stage pilot        # steps 1-2 only -> m3_selection.json + pilot results + zip
    python scripts/kaggle_pipeline.py --stage grid --selection PATH/m3_selection.json   # steps 3-4 only
    python scripts/kaggle_pipeline.py --dry-small          # 1 epoch, 1 seed, 2 conditions, 10 words (CPU, minutes)
    python scripts/kaggle_pipeline.py --budgets 30 100 --conditions include_stgcn --seeds 0 1 --max-words 20

Stages (to stay inside Kaggle's 12 h limit, run the pilot in one session and the grid in a second one):
`--stage pilot` writes results/m3_selection.json, results/m3_pilot/, m3_pilot_summary.md and
/kaggle/working/m3_results_pilot.zip; attach that output as a dataset (e.g. rumooz-pilot-results) to the next session
and run `--stage grid`, which takes `--selection PATH` or searches <input root>/**/m3_selection.json (input root: $RUMOOZ_KAGGLE_INPUT, default /kaggle/input).
On Kaggle it is started by scripts/kaggle_train.py, which passes --landmarks / --checkpoints / --out.
Resumable: train_grid skips runs whose JSON already exists, and the selection is recomputed from the pilot
JSONs, so after a restart (with the previous output folder copied back) it continues where it stopped.
Everything is written under --out (default <repo>/results; /kaggle/working/results on Kaggle).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

TOLERANCE_PP = 1.0
DEFAULT_BUDGETS = (30, 100, 200)
SUBSET_ORDER = ("all", "full", "clean")


# ---------------------------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_pipeline_select.py)
# ---------------------------------------------------------------------------------------------

def _mean_sd(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0  # sample sd, like train.aggregate
    return m, sd


def select_budgets(scores: dict[str, dict[int, list[float]]], tolerance_pp: float = TOLERANCE_PP) -> dict[str, dict]:
    """Choose the epoch budget per condition.

    `scores[condition][budget]` = held-out top-1 per seed, as fractions in [0, 1].
    For each condition: mean and sample sd (in percent) per budget; `chosen` = the SMALLEST budget whose
    mean is within `tolerance_pp` percentage points of the best mean. NaN scores (no scorable test clip)
    are ignored; a budget with no valid score is left out; a condition with none at all raises ValueError.
    Returns {condition: {"budgets": {budget: {"mean_top1_pct", "sd_top1_pct", "n_seeds"}},
                         "best_budget", "best_mean_top1_pct", "chosen"}}.
    """
    out: dict[str, dict] = {}
    for cond, by_budget in scores.items():
        stats = {}
        for b, vals in by_budget.items():
            v = [100.0 * float(x) for x in vals if x is not None and not math.isnan(float(x))]
            if v:
                m, sd = _mean_sd(v)
                stats[int(b)] = {"mean_top1_pct": m, "sd_top1_pct": sd, "n_seeds": len(v)}
        if not stats:
            raise ValueError(f"no valid pilot score for condition {cond!r}")
        best_b = min((b for b in stats), key=lambda b: (-stats[b]["mean_top1_pct"], b))  # ties: smaller budget
        best = stats[best_b]["mean_top1_pct"]
        chosen = min(b for b in stats if best - stats[b]["mean_top1_pct"] <= tolerance_pp + 1e-9)
        out[cond] = {"budgets": dict(sorted(stats.items())), "best_budget": best_b,
                     "best_mean_top1_pct": best, "chosen": chosen}
    return out


def fmt_pm(mean: float | None, sd: float | None) -> str:
    """'43.2 ± 1.5' from fractions; 'n/a' when there is no score (e.g. no test clip in that subset)."""
    if mean is None or sd is None or math.isnan(mean):
        return "n/a"
    return f"{100 * mean:.1f} ± {100 * sd:.1f}"


def merge_final(rows: list[dict], subsets: list[str], cond_order: list[str], shots_order: list[str],
                epochs: dict[str, int]) -> list[dict]:
    """Final table rows: mean ± sd over seeds of top-1 / top-5 on `all` and each subset, per
    condition x shots. `rows` = per-run result dicts (flat, as in the grid's results.csv)."""
    from rumooz_ml import train as tr

    rows = [r for r in rows if "top1" in r]
    names = [n for n in subsets if f"top1_{n}" in (rows[0] if rows else {})]
    agg = tr.aggregate(rows, names)
    key = lambda r: (cond_order.index(r["condition"]) if r["condition"] in cond_order else len(cond_order),
                     shots_order.index(r["shots"]) if r["shots"] in shots_order else len(shots_order))
    out = []
    for a in sorted(agg, key=key):
        row = {"condition": a["condition"], "epochs": epochs.get(a["condition"], ""), "shots": a["shots"],
               "n_seeds": a["n_seeds"]}
        for sub in ["all", *names]:
            suf = "" if sub == "all" else f"_{sub}"
            row[f"n_test_{sub}"] = a.get(f"n_test{suf}")
            for k in ("top1", "top5"):
                m, sd = a.get(f"{k}{suf}_mean"), a.get(f"{k}{suf}_sd")
                row[f"{k}_{sub}"] = fmt_pm(m, sd)
                row[f"{k}_{sub}_mean_pct"] = "" if m is None or math.isnan(m) else round(100 * m, 3)
                row[f"{k}_{sub}_sd_pct"] = "" if sd is None or math.isnan(sd) else round(100 * sd, 3)
        out.append(row)
    return out


def final_markdown(table: list[dict]) -> str:
    if not table:
        return "(no grid results)\n"
    subs = [c[len("top1_"):] for c in table[0] if c.startswith("top1_") and not c.endswith(("_mean_pct", "_sd_pct"))]
    hdr = ["condition", "epochs", "shots", "seeds"] + [f"{k} {s} (n={table[0][f'n_test_{s}']})"
                                                       for s in subs for k in ("top1", "top5")]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in table:
        lines.append("| " + " | ".join([r["condition"], str(r["epochs"]), r["shots"], str(r["n_seeds"])] +
                                       [r[f"{k}_{s}"] for s in subs for k in ("top1", "top5")]) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------------------------

def read_runs(folder: Path) -> list[dict]:
    rows = []
    for f in sorted(Path(folder).glob("*__shots-*__seed-*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({k: v for k, v in r.items() if not isinstance(v, (dict, list))})
    return rows


def collect_pilot_scores(pilot_root: Path, budgets: list[int], conditions: list[str],
                         seeds: list[int]) -> dict[str, dict[int, list[float]]]:
    """Held-out top-1 per (condition, budget, seed) from results/m3_pilot/e<budget>/*.json (1-shot)."""
    scores: dict[str, dict[int, list[float]]] = {c: {} for c in conditions}
    for b in budgets:
        for c in conditions:
            vals = []
            for sd in seeds:
                f = Path(pilot_root) / f"e{b}" / f"{c}__shots-1__seed-{sd}.json"
                if not f.exists():
                    raise FileNotFoundError(f"missing pilot run {f}")
                vals.append(float(json.loads(f.read_text(encoding="utf-8"))["top1"]))
            scores[c][b] = vals
    return scores


def find_selection(path: str | None, out: Path, search_root: Path | None = None,
                   name: str = "m3_selection.json") -> Path:
    """m3_selection.json for --stage grid: the given path, else <out>/m3_selection.json, else the first
    match under the Kaggle input root (any depth; $RUMOOZ_KAGGLE_INPUT, default /kaggle/input)."""
    if search_root is None:
        search_root = Path(os.environ.get("RUMOOZ_KAGGLE_INPUT") or "/kaggle/input")
    if path:
        p = Path(path)
        if p.is_dir():
            p = p / name
        if not p.exists():
            raise SystemExit(f"--selection {p} not found")
        return p
    if (out / name).exists():
        return out / name
    hits = sorted(search_root.rglob(name)) if search_root.exists() else []
    if not hits:
        raise SystemExit(f"--stage grid needs a selection: pass --selection PATH or attach a dataset containing "
                         f"{name} (searched {out} and {search_root}/**)")
    if len(hits) > 1:
        print(f"WARNING: {len(hits)} {name} files under {search_root}; using {hits[0]} "
              f"(pass --selection PATH to choose): {[str(h) for h in hits]}", flush=True)
    return hits[0]


def resolve_workers(value: str) -> int:
    """'auto' -> 2 per visible GPU, capped by the CPU count (1 without a GPU); else the integer."""
    if str(value) != "auto":
        return max(1, int(value))
    try:
        import torch

        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        n_gpu = 0
    return max(1, min(2 * n_gpu, os.cpu_count() or 1)) if n_gpu else 1


def hms(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def q(value) -> str:
    """Value for train_grid's --set (parsed with yaml.safe_load; JSON strings/lists are valid YAML)."""
    return json.dumps(value if not isinstance(value, Path) else value.as_posix())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "pilot", "grid"], default="all",
                    help="pilot = pilot runs + selection; grid = grid + merge from --selection; all = both")
    ap.add_argument("--selection", help="--stage grid: m3_selection.json of an earlier pilot run "
                    "(default: <out>/m3_selection.json, else search /kaggle/input/**/m3_selection.json)")
    ap.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS), help="pilot epoch budgets")
    ap.add_argument("--conditions", nargs="*", help="default: all conditions in the config")
    ap.add_argument("--seeds", nargs="*", type=int, help="default: seeds of the config (0 1 2)")
    ap.add_argument("--grid-shots", nargs="+", help="grid stage: only these shots (e.g. 2, or 1 2), overriding the "
                    "global and per-condition shot lists (default: the grid config's)")
    ap.add_argument("--max-words", type=int, help="quick tests: use only N word pairs (spread over the list)")
    ap.add_argument("--dry-small", action="store_true",
                    help="1 epoch, 1 seed, 2 conditions, 10 words; writes to <out>/dry_small")
    ap.add_argument("--pilot-config", default="configs/experiments/m3_pilot.yaml")
    ap.add_argument("--grid-config", default="configs/experiments/m3_grid.yaml")
    ap.add_argument("--landmarks", default=str(ROOT / "data" / "landmarks"))
    ap.add_argument("--checkpoints", default=str(ROOT / "models" / "openhands"))
    ap.add_argument("--out", default=str(ROOT / "results"), help="/kaggle/working/results on Kaggle")
    ap.add_argument("--tolerance-pp", type=float, default=TOLERANCE_PP)
    ap.add_argument("--tag", default="m3", help="prefix of every output name (m3_selection.json, m3_grid/, ...); "
                    "m4 for configs/experiments/m4_*.yaml")
    ap.add_argument("--workers", default="1", help="train_grid worker processes per stage: an int, or 'auto' = "
                    "2 per GPU, at most the CPU count (1 without a GPU). Every run is seeded on its own (CPU check: "
                    "bit-identical to a 1-worker run with the same torch thread count).")
    a = ap.parse_args()
    T = a.tag
    SEL = f"{T}_selection.json"

    import yaml

    import train_grid as tg
    from rumooz_ml import dataset as ds, train as tr

    t_start = time.time()
    pilot_cfg_path, grid_cfg_path = ROOT / a.pilot_config, ROOT / a.grid_config
    pilot_cfg = yaml.safe_load(pilot_cfg_path.read_text(encoding="utf-8"))
    grid_cfg = yaml.safe_load(grid_cfg_path.read_text(encoding="utf-8"))
    cond_all = list(grid_cfg["conditions"])
    missing = [c for c in cond_all if c not in pilot_cfg["conditions"]]
    if missing:
        raise SystemExit(f"conditions {missing} are in the grid config but not in the pilot config")

    budgets, conditions, seeds, max_words = sorted(set(a.budgets)), a.conditions or cond_all, a.seeds, a.max_words
    out = Path(a.out)
    if a.dry_small:
        budgets, conditions, seeds, max_words = [1], cond_all[:2], [0], 10
        out = out / "dry_small"
    bad = [c for c in conditions if c not in cond_all]
    if bad:
        raise SystemExit(f"unknown conditions {bad}; available: {cond_all}")
    seeds = seeds if seeds is not None else list(pilot_cfg.get("seeds", [0, 1, 2]))
    grid_seeds = seeds if a.seeds is not None or a.dry_small else list(grid_cfg.get("seeds", seeds))
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / f"{T}_pipeline.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[pipeline {dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(f"out={out} budgets={budgets} conditions={conditions} seeds={seeds} max_words={max_words} "
        f"dry_small={a.dry_small}")

    # ---- selection from an earlier pilot session (--stage grid) ----
    sel_in = None
    if a.stage == "grid":
        sel_path = find_selection(a.selection, out, name=SEL)
        sel_in = json.loads(sel_path.read_text(encoding="utf-8"))
        log(f"selection read from {sel_path}")
        if not a.dry_small and a.conditions is None:
            conditions = [c for c in cond_all if c in sel_in["chosen_epochs"]]
        lacking = [c for c in conditions if c not in sel_in["chosen_epochs"]]
        if lacking:
            raise SystemExit(f"selection {sel_path} has no chosen epochs for {lacking}")
        budgets = sorted(int(b) for b in sel_in["protocol"]["budgets"])
        seeds = [int(x) for x in sel_in["protocol"]["seeds"]] if a.seeds is None else seeds
        if sel_path.resolve() != (out / SEL).resolve():
            shutil.copy2(sel_path, out / SEL)

    workers = resolve_workers(a.workers)
    log(f"workers per stage: {workers}")
    common = ["--root", str(ROOT), "--conditions", *conditions, "--workers", str(workers),
              "--set", f"paths.landmarks_root={q(Path(a.landmarks))}",
              "--set", f"paths.models_root={q(Path(a.checkpoints))}"]
    if max_words:
        pairs = [r for r in ds.read_pairs(tg.path_or_none(pilot_cfg["paths"]["pairs_csv"], ROOT), Path(a.landmarks))
                 if r["psl_npz"] and Path(r["psl_npz"]).exists() and r["hfad_npz"] and Path(r["hfad_npz"]).exists()]
        stride = max(1, len(pairs) // max_words)
        words = [str(r["word_id"]) for r in pairs[::stride][:max_words]]
        log(f"--max-words {max_words}: word ids {words}")
        common += ["--set", f"data.word_ids={q(words)}", "--set", "data.expect_classes=null"]

    pilot_root = out / f"{T}_pilot"
    stage_tag = "" if a.stage == "all" else f"_{a.stage}"
    if a.stage in ("all", "pilot"):
        # ---- 1. pilot ----
        for b in budgets:
            log(f"PILOT epochs={b}")
            tg.main([str(pilot_cfg_path), *common, "--seeds", *map(str, seeds), "--set", f"train.epochs={b}",
                     "--set", f"paths.out_dir={q(pilot_root / f'e{b}')}"])

        # ---- 2. select ----
        scores = collect_pilot_scores(pilot_root, budgets, conditions, seeds)
        sel = select_budgets(scores, a.tolerance_pp)
        chosen = {c: sel[c]["chosen"] for c in conditions}
        (out / SEL).write_text(json.dumps({
            "protocol": {"config": a.pilot_config, "shots": 1, "scored_on": "held-out dictionary take (not HFAD)",
                         "metric": "top-1, mean over seeds", "rule": f"smallest budget within {a.tolerance_pp} "
                         "percentage point(s) of the condition's best mean", "budgets": budgets, "seeds": seeds,
                         "date": dt.datetime.now().isoformat(timespec="seconds")},
            "conditions": sel, "chosen_epochs": chosen}, indent=1), encoding="utf-8")
        log("SELECTED epochs: " + ", ".join(f"{c}={n}" for c, n in chosen.items()))
        for c in conditions:
            log("  " + c + ": " + ", ".join(f"{b}: {s['mean_top1_pct']:.1f}±{s['sd_top1_pct']:.1f}"
                                            for b, s in sel[c]["budgets"].items()))

    else:
        sel = {c: {"budgets": {int(b): v for b, v in sel_in["conditions"][c]["budgets"].items()},
                   "chosen": int(sel_in["chosen_epochs"][c])} for c in conditions}
        chosen = {c: sel[c]["chosen"] for c in conditions}
        log("SELECTED epochs (from file): " + ", ".join(f"{c}={n}" for c, n in chosen.items()))

    def chosen_table() -> list[str]:
        lines = ["## Chosen epoch budgets", "",
                 f"Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean "
                 f"top-1 over seeds {seeds} is within {a.tolerance_pp} percentage point of the condition's best mean.", "",
                 "| condition | " + " | ".join(f"e{b} top-1 (%)" for b in budgets) + " | chosen |",
                 "|---|" + "---|" * (len(budgets) + 1)]
        for c in conditions:
            cells = [f"{sel[c]['budgets'][b]['mean_top1_pct']:.1f} ± {sel[c]['budgets'][b]['sd_top1_pct']:.1f}"
                     if b in sel[c]["budgets"] else "n/a" for b in budgets]
            lines.append(f"| {c} | " + " | ".join(cells) + f" | **{chosen[c]}** |")
        return lines

    def zip_out() -> str:
        return shutil.make_archive(str(out.parent / f"{T}_{out.name}{stage_tag}"), "zip",
                                   root_dir=out.parent, base_dir=out.name)

    dry_note = " (DRY-SMALL smoke test: numbers mean nothing)" if a.dry_small else ""
    if a.stage == "pilot":
        pilot_rows = [r for b in budgets for r in read_runs(pilot_root / f"e{b}")]
        wall = time.time() - t_start
        lines = [f"# {T.upper()} pilot summary", "",
                 f"Generated {dt.datetime.now().isoformat(timespec='seconds')}, commit {tr.git_commit(ROOT)}"
                 f"{dry_note}", "", *chosen_table(), "", "## Runs and time", "",
                 f"- pilot runs: {len(pilot_rows)} ({len(budgets)} budgets x {len(conditions)} conditions x {len(seeds)} seeds)",
                 f"- sum of per-run times: {hms(sum(float(r.get('seconds') or 0) for r in pilot_rows))}",
                 f"- wall time of this session: {hms(wall)}", "",
                 "Next: attach this output as a dataset to a new session and run STAGE = \"grid\" "
                 f"(kaggle_pipeline.py --stage grid finds {SEL} under /kaggle/input).", ""]
        (out / f"{T}_pilot_summary.md").write_text("\n".join(lines), encoding="utf-8")
        zip_path = zip_out()
        log(f"PILOT STAGE DONE in {hms(wall)}: {len(pilot_rows)} runs; selection {out / SEL}, "
            f"summary {out / (T + '_pilot_summary.md')}, zip {zip_path}")
        return

    # ---- 3. grid (one call, per-condition epochs) ----
    grid_out = out / f"{T}_grid"
    log(f"GRID epochs per condition {chosen}")
    tg.main([str(grid_cfg_path), *common, "--seeds", *map(str, grid_seeds),
             *(["--shots", *a.grid_shots] if a.grid_shots else []),
             *sum((["--set", f"conditions.{c}.train.epochs={n}"] for c, n in chosen.items()), []),
             "--set", f"paths.out_dir={q(grid_out)}"])

    # ---- 4. merge ----
    grid_rows = read_runs(grid_out)
    subsets = [s for s in SUBSET_ORDER if s != "all"]
    grid_rows = [r for r in grid_rows if r["condition"] in conditions]  # this session's conditions only
    table = merge_final(grid_rows, subsets, conditions, [str(s) for s in grid_cfg.get("shots", [])], chosen)
    if table:
        with open(out / f"{T}_final_aggregate.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    md = final_markdown(table)
    (out / f"{T}_final_aggregate.md").write_text(md, encoding="utf-8")

    pilot_dirs = [pilot_root] + ([sel_path.parent / f"{T}_pilot"] if sel_in is not None else [])
    pdir = next((d for d in pilot_dirs if d.exists()), None)
    pilot_rows = [r for b in budgets for r in read_runs(pdir / f"e{b}")] if pdir else []
    n_pilot = len(pilot_rows) or sum(v["n_seeds"] for c in conditions for v in sel[c]["budgets"].values())
    run_secs = sum(float(r.get("seconds") or 0) for r in pilot_rows + grid_rows)
    pilot_note = "" if pilot_rows else " (pilot ran in an earlier session: its time is not included)"
    wall = time.time() - t_start
    dev = next((r.get("device") for r in grid_rows), "?")
    lines = [f"# {T.upper()} summary", "",
             f"Generated {dt.datetime.now().isoformat(timespec='seconds')}, commit {tr.git_commit(ROOT)}, device {dev}"
             f"{dry_note}", "", *chosen_table()]
    lines += ["", "## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)", "", md,
              "`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json "
              "(same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.", "",
              "## Runs and time", "",
              f"- pilot runs: {n_pilot} ({len(budgets)} budgets x {len(conditions)} conditions x {len(seeds)} seeds)",
              f"- grid runs: {len(grid_rows)}",
              f"- total runs: {n_pilot + len(grid_rows)}",
              f"- sum of per-run times (train + eval, across sessions): {hms(run_secs)}{pilot_note}",
              f"- wall time of this session: {hms(wall)}", ""]
    (out / f"{T}_summary.md").write_text("\n".join(lines), encoding="utf-8")

    zip_path = zip_out()
    log(f"DONE in {hms(wall)}: {n_pilot} pilot + {len(grid_rows)} grid runs")
    log(f"files: {out / SEL}, {out / (T + '_final_aggregate.csv')}, {out / (T + '_final_aggregate.md')}, "
        f"{out / (T + '_summary.md')}, zip {zip_path}")


if __name__ == "__main__":
    main()
