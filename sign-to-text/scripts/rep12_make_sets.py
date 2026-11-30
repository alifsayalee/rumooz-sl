r"""Training lists, test lists, the grid and the design record of the HFAD replication plan (docs/ml/HFAD_REP12_PLAN.md
§3, §5, §8, §11). Driven only by configs/rep12_roles.csv and configs/rep12_intake.csv (scripts/rep12_common.design):
works for any number of TRAIN signers (K = min(TRAIN through intake, 6), the smallest u) and of TEST signers.
Points only: no model, no score.

    .venv\Scripts\python -I scripts\rep12_make_sets.py [--mode look|stage1]           (writes)
    .venv\Scripts\python -I scripts\rep12_make_sets.py [--mode look|stage1] --check   (read-only: recompute, compare)
    .venv\Scripts\python -I scripts\rep12_make_sets.py --mode look --dry               (print the design only)

configs/rep12_intake.csv (one row per signer, written at intake, runbook step 10):
  person_code,angle,intake,same_as,scored_in_kernel,note
  intake READY / EXCLUDED / PENDING; same_as "" / hassan / dictionary / hfad (identity outcome, plan §3);
  scored_in_kernel yes once the signer was used in a kernel of this plan (its role is then locked).
A signer with an intake row but no roles row is refused; only READY signers are used.

Writes (look):
  configs/rep12_train_dup_<K>.csv        K blocks of 100 dictionary rows: take 1, take 2, take 1, ... (200 + 100K rows
                                         trained with the 2-shot draw)
  configs/rep12_train_rep_<K>.csv        one block of 100 cut clips per TRAIN signer (rank 1..K by u)
  configs/rep12_train_one_<K>_r<r>.csv   the rank-r signer's 100 cut clips, each repeated K times (r = 1..K; seed s
                                         uses rank (s mod K) + 1)
  configs/rep12_test_<code>_front.csv    each new TEST signer's 100 WHOLE clips (repaired copies); person205 keeps
                                         his frozen configs/rep_test_p205.csv
  configs/experiments/rep12/rep12_grid.yaml   the person205 grid with only name, out_dir, conditions and
                                         eval.extra_test_sets changed (ctrl unchanged: the reproduction gate)
  configs/rep12_sets.json                the design: signers, roles, switches (minimum split), K, TRAIN signers,
                                         rotation, held-out people, m, arms, runs, test sets
stage1: only the test lists, configs/experiments/rep12/rep12_stage1.yaml (ctrl only, no PakSign, no Hassan) and
configs/rep12_stage1_sets.json.
TRAIN clips come from configs/rep12_select_<code>_front.csv (scripts/rep12_trim.py on the repaired copies). The leak
guard of plan §11 runs before anything is written; nothing is written if it finds a problem.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rep12_common as rc  # noqa: E402

GRID_HEADER = """# HFAD replication signers 2-12 (docs/ml/HFAD_REP12_PLAN.md), WRITTEN by scripts/rep12_make_sets.py from
# configs/experiments/rep/rep_grid.yaml: only name, paths.out_dir, conditions and eval.extra_test_sets differ; ctrl is the
# person205 grid's ctrl unchanged (reproduction gate). Do not edit by hand; re-run the script before the freeze.
"""


def build(d: dict, configs_dir: Path | None = None) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """-> ({list path: rows} of the training lists, {test-set name: rows} of every test set). New test lists are
    computed (new_test_rows); fixed test lists are read."""
    train = {d["arms"][a]["list"]: rc.arm_rows(d, a, configs_dir) for a in d["arms"] if d["arms"][a]["list"]}
    tests = {}
    for t, ts in d["test_sets"].items():
        if t.startswith("rep12_"):
            code = t[len("rep12_"):]
            ang = next(s["angle"] for s in d["signers"] if s["code"] == code)
            tests[t] = rc.new_test_rows(code, ang)
        else:
            tests[t] = rc.test_rows_of(d, t)
    return train, tests


def count_problems(d: dict, train: dict[str, list[dict]]) -> list[str]:
    """Plan §5: rep_K, dup_K and every one_K_r list hold exactly 100 K rows; dup_K and one_K_r repeat rows (K blocks)."""
    K, probs = d["K"], []
    for a, spec in d["arms"].items():
        if not spec["list"]:
            continue
        rows = train[spec["list"]]
        if len(rows) != 100 * K:
            probs.append(f"{spec['list']}: {len(rows)} rows, the plan says 100 x K = {100 * K}")
        if spec["kind"] == "one":
            blocks = [rows[i * 100:(i + 1) * 100] for i in range(K)]
            if any(b != blocks[0] for b in blocks):
                probs.append(f"{spec['list']}: the K blocks are not the same 100 clips")
            if {r["signer"] for r in rows} != {d["train"][spec["rank"] - 1]["code"]}:
                probs.append(f"{spec['list']}: not only the rank-{spec['rank']} signer")
        if spec["kind"] == "rep" and sorted({r["signer"] for r in rows}) != sorted(t["code"] for t in d["train"]):
            probs.append(f"{spec['list']}: not one block per TRAIN signer")
    return probs


def grid_dict(d: dict) -> dict:
    """The grid: configs/experiments/rep/rep_grid.yaml with name, paths.out_dir, conditions and eval.extra_test_sets
    replaced (YAML anchors expanded)."""
    import yaml

    g = json.loads(json.dumps(yaml.safe_load(rc.REP_GRID_YAML.read_text(encoding="utf-8"))))
    name = "rep12_grid" if d["mode"] == "look" else "rep12_stage1"
    g["name"] = name
    g["paths"]["out_dir"] = f"results/{name}"
    ctrl = g["conditions"]["ctrl"]
    conds = {}
    for a, spec in d["arms"].items():
        c = copy.deepcopy(ctrl)
        if spec["list"]:
            c["extra_train"] = {"name": spec["extra_name"], "kind": "pairs_csv", "pairs_csv": spec["list"],
                                "source": spec["source"], "signer_id": spec["signer_id"]}
        conds[a] = c
    g["conditions"] = conds
    xs = []
    for t, ts in d["test_sets"].items():
        if t == "hfad":
            continue
        x = {"name": t, "pairs_csv": ts["csv"]}
        if ts["subsets"]:
            x["subsets_json"] = ts["subsets"]
        x.update(source=ts["source"], signer_id=ts["signer_id"])
        xs.append(x)
    g["eval"]["extra_test_sets"] = xs
    return g


def grid_text(d: dict) -> str:
    import yaml

    return GRID_HEADER + yaml.safe_dump(grid_dict(d), sort_keys=False, default_flow_style=None, width=120)


def csv_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rc.LIST_FIELDS, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def record_text(d: dict) -> str:
    return json.dumps(d, indent=1, sort_keys=False) + "\n"


def outputs(d: dict, configs_dir: Path | None = None) -> dict[str, str]:
    """{repo-relative path: text} of every file this script writes for design d (after the leak guard)."""
    train, tests = build(d, configs_dir)
    probs = rc.leak_problems(d, {a: train[s["list"]] for a, s in d["arms"].items() if s["list"]}, tests)
    probs += count_problems(d, train)
    if probs:
        raise SystemExit("refusing to write: " + "; ".join(probs[:10]))
    out = {p: csv_text(rows) for p, rows in train.items()}
    for t, ts in d["test_sets"].items():
        if t.startswith("rep12_"):
            out[ts["csv"]] = csv_text(tests[t])
    out[rc.GRID_YAML[d["mode"]].relative_to(rc.ROOT).as_posix() if rc.GRID_YAML[d["mode"]].is_relative_to(rc.ROOT)
        else str(rc.GRID_YAML[d["mode"]])] = grid_text(d)
    rec = rc.RECORD[d["mode"]]
    out[rec.relative_to(rc.ROOT).as_posix() if rec.is_relative_to(rc.ROOT) else str(rec)] = record_text(d)
    return out


def check(d: dict, configs_dir: Path | None = None) -> list[str]:
    """Read-only: every output equals the file on disk (line endings ignored). -> differences."""
    probs = []
    for p, text in outputs(d, configs_dir).items():
        f = rc.resolve(p)
        if not f.is_file():
            probs.append(f"{p}: missing")
        elif f.read_bytes().replace(b"\r\n", b"\n") != text.encode("utf-8"):
            probs.append(f"{p}: differs from its recomputation")
    return probs


def write(d: dict, configs_dir: Path | None = None) -> list[str]:
    written = []
    for p, text in outputs(d, configs_dir).items():
        f = rc.resolve(p)
        rc.assert_writable(f)
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "w", newline="", encoding="utf-8") as fh:
            fh.write(text)
        written.append(p)
    return written


def summary(d: dict) -> list[str]:
    L = [f"mode {d['mode']}; K = {d['K']}; held-out people {len(d['people'])} (counted m = {d['m']})"]
    for s in d["signers"]:
        L.append(f"  {s['code']} u {s['u']:.4f} role {s['role']} group {s['group']} intake {s['intake']}"
                 + (f" same_as {s['same_as']}" if s["same_as"] else "") + (" LOCKED" if s["locked"] else ""))
    L += [f"  switch (minimum split): {x}" for x in d["switches"]]
    L += [f"  TRAIN rank {t['rank']}: {t['code']} (u {t['u']:.4f})" for t in d["train"]]
    if d["rotation"]:
        L.append("  one_K rotation: " + ", ".join(f"seed {s} -> {c}" for s, c in d["rotation"].items()))
    L += [f"  held-out {p['person']} ({p['kind']}{', seen before' if p['seen_before'] else ''}): {p['test_sets']}"
          for p in d["people"]]
    L += [f"  note: {n}" for n in d["notes"]]
    L.append("  arms: " + ", ".join(f"{a} seeds {d['runs'][a]}" for a in d["arms"]))
    L.append("  test sets: " + ", ".join(f"{t} ({ts['n']})" for t, ts in d["test_sets"].items()))
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("look", "stage1"), default="look")
    ap.add_argument("--check", action="store_true", help="read-only: recompute every output and compare")
    ap.add_argument("--dry", action="store_true", help="print the design, write nothing")
    ap.add_argument("--roles", default=str(rc.ROLES_CSV))
    ap.add_argument("--intake", default=str(rc.INTAKE_CSV))
    a = ap.parse_args(argv)
    d = rc.design(a.mode, Path(a.roles), Path(a.intake))
    print("\n".join(summary(d)))
    if a.dry:
        return 0
    if a.check:
        probs = check(d)
        for p in probs:
            print("DIFFERENCE " + p)
        print(f"check: {len(probs)} difference(s); nothing written")
        return 1 if probs else 0
    for p in write(d):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
