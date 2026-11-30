"""Independent integrity check of the M3 Kaggle results (read-only; writes results/analysis_m3/integrity.md/json).

    .venv\\Scripts\\python scripts\\analysis\\m3_integrity.py

Checks
  1. All 30 grid runs (5 conditions x shots {1,2} x seeds {0,1,2}) exist, each with a JSON and a __pred.csv.
  2. Every run has the same commit, GPU, data hash, loader settings and training settings (except nothing:
     all conditions were chosen at 200 epochs), 100 classes, the expected n_train, and the same 100 HFAD test
     clips in the same order as configs/test_pairs_100.csv.
  3. top-1 / top-5 recomputed from each __pred.csv (all / full / clean) equal the numbers in the run JSON, and
     mean / sd over seeds equal m3_final_aggregate.csv.
  4. configs/test_subsets.json is reproduced from configs/same_sign_review_pass1.csv.
  5. m3_selection.json is reproduced from the 45 pilot JSONs, and the pilot never scored an HFAD clip.
  6. The data hashes recorded on Kaggle are reproduced from the packaged landmark files plus the repo's
     test_pairs_100.csv / test_subsets.json (so the Kaggle runs used exactly these files).
  7. The Kaggle code copy (kaggle_upload/rumooz-code) is byte-identical to the repo at commit 2c2697f.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "results/kaggle_rumooz-m3-grid/results"
PILOT = ROOT / "results/kaggle_rumooz-m3-pilot/results"
OUT = ROOT / "results/analysis_m3"
COMMIT = "2c2697f"
CONDS = ["stgcn_scratch", "include_stgcn", "include_slgcn", "raw_dpc", "include_dpc"]
SHOTS = ["1", "2"]
SEEDS = [0, 1, 2]

checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def raw_to_npz_name(raw: str) -> str:
    return Path(raw.replace("\\", "/")).with_suffix(".npz").name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = read_csv(ROOT / "configs/test_pairs_100.csv")
    pair_ids = [r["word_id"] for r in pairs]
    hfad_name = {r["word_id"]: raw_to_npz_name(r["hfad_path"]) for r in pairs}
    subsets = json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8"))
    sub_ids = {k: set(v) for k, v in subsets.items() if isinstance(v, list)}
    grid_dir = GRID / "m3_grid"

    # ---- 1. inventory ----
    expected = [f"{c}__shots-{s}__seed-{sd}" for c in CONDS for s in SHOTS for sd in SEEDS]
    have_json = sorted(p.stem for p in grid_dir.glob("*__shots-*__seed-*.json"))
    have_pred = sorted(p.name[:-len("__pred.csv")] for p in grid_dir.glob("*__pred.csv"))
    check("1. 30 grid run JSONs, exactly the expected set", sorted(expected) == have_json, f"{len(have_json)} found")
    check("1. 30 grid __pred.csv files, exactly the expected set", sorted(expected) == have_pred, f"{len(have_pred)} found")

    # ---- 2. per-run consistency ----
    runs = {s: json.loads((grid_dir / f"{s}.json").read_text(encoding="utf-8")) for s in expected}
    grid_cfg_yaml = None
    try:
        import yaml
        grid_cfg_yaml = yaml.safe_load((ROOT / "configs/experiments/m3_grid.yaml").read_text(encoding="utf-8"))
    except Exception as e:  # pragma: no cover
        print("yaml not available:", e)
    keys_same = ["git_commit", "data_hash", "loader_cfg", "train_cfg", "env", "device", "eval_pad", "n_classes", "n_test",
                 "n_test_full", "n_test_clean", "config_file"]
    for k in keys_same:
        vals = {json.dumps(r.get(k), sort_keys=True) for r in runs.values()}
        check(f"2. identical '{k}' in all 30 runs", len(vals) == 1, next(iter(vals))[:160] if len(vals) == 1 else f"{len(vals)} variants")
    r0 = next(iter(runs.values()))
    check("2. commit is 2c2697f (not dirty)", r0["git_commit"] == COMMIT, r0["git_commit"])
    check("2. GPU Tesla T4, device cuda", r0["env"].get("gpu") == "Tesla T4" and r0["device"] == "cuda", str(r0["env"]))
    check("2. 200 epochs in every run", all(r["train_cfg"]["epochs"] == 200 for r in runs.values()))
    check("2. 100 classes, 100 / 93 / 48 test clips", r0["n_classes"] == 100 and r0["n_test"] == 100
          and r0["n_test_full"] == 93 and r0["n_test_clean"] == 48)
    check("2. n_train = 100 x shots", all(r["n_train"] == 100 * int(r["shots"]) for r in runs.values()))
    check("2. seed / shots / condition in JSON match the file name",
          all(s == f"{r['condition']}__shots-{r['shots']}__seed-{r['seed']}" for s, r in runs.items()))
    if grid_cfg_yaml:
        ok = True
        for s, r in runs.items():
            spec = dict(grid_cfg_yaml["conditions"][r["condition"]])
            spec.pop("train", None)
            ok &= r["spec"] == spec
        check("2. model spec (checkpoint path) of each run = m3_grid.yaml", ok)
        lc = {k: (list(v) if isinstance(v, tuple) else v) for k, v in grid_cfg_yaml["loader"].items()}
        check("2. loader settings = m3_grid.yaml", all(r0["loader_cfg"][k] == v for k, v in lc.items()), str(lc))
        tc = grid_cfg_yaml["train"]
        check("2. training settings = m3_grid.yaml (except epochs 200, log_every)",
              all(r0["train_cfg"][k] == v for k, v in tc.items() if k not in ("epochs", "log_every")))
    pre_ok = all(r["load_info"].get("pretrained") == (r["condition"] != "stgcn_scratch") for r in runs.values())
    check("2. pretrained weights loaded for (b)/(c), not for scratch", pre_ok)
    head_keys = {"decoder.classifier.weight", "decoder.classifier.bias", "final_fc.1.weight", "final_fc.1.bias"}
    raw_dpc_head = head_keys | {"final_bn.weight", "final_bn.bias", "final_bn.running_mean", "final_bn.running_var"}
    head_only = all(set(r["load_info"].get("missing", [])) <= (raw_dpc_head if r["condition"] == "raw_dpc" else head_keys)
                    and not r["load_info"].get("unexpected") for r in runs.values() if r["condition"] != "stgcn_scratch")
    check("2. only the classifier head is missing when loading checkpoints (strict load; raw_dpc has no head at all)", head_only,
          "; ".join(sorted({f"{r['condition']}: missing={r['load_info'].get('missing')} ckpt_classes={r['load_info'].get('ckpt_classes')}"
                            for r in runs.values() if r['condition'] != 'stgcn_scratch'})))
    skipped = {s: r["skipped_steps"] for s, r in runs.items() if r["skipped_steps"]}
    check("2. no skipped (non-finite) training steps", not skipped, str(skipped))
    fl = {s: round(r["train_loss_after"], 4) for s, r in runs.items()}
    worst = max(fl.items(), key=lambda kv: kv[1])
    check("2. every run fits its training set (eval-mode train loss < 0.5)", worst[1] < 0.5, f"worst {worst}")

    # ---- 3. predictions vs JSON vs aggregate ----
    mism = []
    order_ok = True
    for s in expected:
        rows = read_csv(grid_dir / f"{s}__pred.csv")
        ids = [r["word_id"] for r in rows]
        order_ok &= ids == pair_ids
        for r in rows:
            p = r["top5_pred_word_ids"].split("|")
            if len(p) != 5 or len(set(p)) != 5 or not set(p) <= set(pair_ids):
                mism.append((s, r["word_id"], "bad top5 list"))
            if int(r["correct_top1"]) != int(p[0] == r["word_id"]):
                mism.append((s, r["word_id"], "correct_top1 flag"))
            if r["npz"] != hfad_name[r["word_id"]]:
                mism.append((s, r["word_id"], f"npz {r['npz']} != {hfad_name[r['word_id']]}"))
        for sub, suffix in (("all", ""), ("full", "_full"), ("clean", "_clean")):
            keep = [r for r in rows if sub == "all" or r["word_id"] in sub_ids[sub]]
            t1 = np.mean([r["top5_pred_word_ids"].split("|")[0] == r["word_id"] for r in keep])
            t5 = np.mean([r["word_id"] in r["top5_pred_word_ids"].split("|") for r in keep])
            j = runs[s]
            if abs(t1 - j[f"top1{suffix}"]) > 1e-6 or abs(t5 - j[f"top5{suffix}"]) > 1e-6 or len(keep) != j[f"n_test{suffix}"]:
                mism.append((s, sub, f"recomputed {t1:.4f}/{t5:.4f} vs json {j[f'top1{suffix}']:.4f}/{j[f'top5{suffix}']:.4f}"))
    check("3. every __pred.csv lists the 100 HFAD clips of test_pairs_100.csv in the same order", order_ok)
    check("3. top-1/top-5 recomputed from predictions == run JSON (all/full/clean), top-5 lists valid, npz = HFAD file",
          not mism, str(mism[:5]))

    agg = read_csv(GRID / "m3_final_aggregate.csv")
    amism = []
    for a in agg:
        rs = [runs[f"{a['condition']}__shots-{a['shots']}__seed-{sd}"] for sd in SEEDS]
        for sub, suffix in (("all", ""), ("full", "_full"), ("clean", "_clean")):
            for k in ("top1", "top5"):
                v = np.array([r[f"{k}{suffix}"] for r in rs]) * 100
                m, sd = v.mean(), v.std(ddof=1)
                if abs(m - float(a[f"{k}_{sub}_mean_pct"])) > 1e-3 or abs(sd - float(a[f"{k}_{sub}_sd_pct"])) > 1e-3:
                    amism.append((a["condition"], a["shots"], sub, k, m, a[f"{k}_{sub}_mean_pct"]))
    check("3. m3_final_aggregate.csv mean/sd == recomputed from the 30 run JSONs", not amism and len(agg) == 10,
          f"{len(agg)} rows; {amism[:3]}")
    md = (GRID / "m3_final_aggregate.md").read_text(encoding="utf-8")
    md_ok = all(f"{a['top1_clean']}" in md and f"{a['top5_all']}" in md for a in agg)
    check("3. m3_final_aggregate.md shows the same strings as the CSV", md_ok)

    # ---- 4. subsets reproduced from the review ----
    rev = read_csv(ROOT / "configs/same_sign_review_pass1.csv")
    clean = {r["word_id"] for r in rev if r["verdict"] == "same"}
    different = {r["word_id"] for r in rev if r["verdict"] == "different"}
    excl = set(subsets.get("excluded", {}))
    full = set(pair_ids) - excl
    check("4. clean = the 48 words with verdict 'same' in same_sign_review_pass1.csv", clean == sub_ids["clean"], f"{len(clean)}")
    check("4. full = 100 minus 6 'different' minus 8060 house (bad HFAD clip: a different HFAD signer)",
          full == sub_ids["full"] and excl == different | {"8060"}, f"excluded {sorted(excl)}")

    # ---- 5. pilot / selection ----
    sel = json.loads((GRID / "m3_selection.json").read_text(encoding="utf-8"))
    sel_p = json.loads((PILOT / "m3_selection.json").read_text(encoding="utf-8"))
    check("5. grid session used the pilot session's m3_selection.json (identical)", sel == sel_p)
    rec_ok, hfad_in_pilot, pilot_n, pilot_meta = True, [], set(), set()
    for c in CONDS:
        best = None
        means = {}
        for b in (30, 100, 200):
            v = []
            for sd in SEEDS:
                j = json.loads((PILOT / f"m3_pilot/e{b}/{c}__shots-1__seed-{sd}.json").read_text(encoding="utf-8"))
                v.append(100 * j["top1"])
                pilot_n.add(j["n_test"])
                pilot_meta.add((j["git_commit"], j["env"].get("gpu"), j["train_cfg"]["epochs"] == b,
                                json.dumps(j["loader_cfg"], sort_keys=True) == json.dumps(r0["loader_cfg"], sort_keys=True)))
                for r in read_csv(PILOT / f"m3_pilot/e{b}/{c}__shots-1__seed-{sd}__pred.csv"):
                    if "hfad" in r["npz"]:
                        hfad_in_pilot.append(r["npz"])
            means[b] = float(np.mean(v))
            rec_ok &= abs(means[b] - sel["conditions"][c]["budgets"][str(b)]["mean_top1_pct"]) < 1e-6
        bestm = max(means.values())
        chosen = min(b for b in means if bestm - means[b] <= 1.0 + 1e-9)
        rec_ok &= chosen == sel["chosen_epochs"][c]
    check("5. selection (smallest budget within 1 pp of best pilot mean) reproduced from the 45 pilot JSONs", rec_ok,
          str(sel["chosen_epochs"]))
    check("5. pilot scored only dictionary takes (no HFAD file in any pilot prediction)", not hfad_in_pilot, f"n_test={pilot_n}")
    check("5. pilot runs: commit 2c2697f, T4, epochs as labelled, same loader as the grid",
          pilot_meta == {(COMMIT, "Tesla T4", True, True)}, str(pilot_meta))
    cap = [c for c in CONDS if sel["chosen_epochs"][c] == max(sel["protocol"]["budgets"])]
    check("5. (note) chosen budget is the largest one tried for every condition (cap binding)", True, f"{len(cap)}/5 at 200")

    # ---- 6. data hash ----
    def data_hash(lm_root: Path, extra: list[Path]) -> str:
        h = hashlib.sha1()
        for r in pairs:
            for k in ("psl_path", "hfad_path"):
                rel = re.sub(r"^(data/)?raw/", "", r[k].replace("\\", "/"))
                p = (lm_root / rel).with_suffix(".npz")
                if p.exists():
                    h.update(f"{p.name}:{p.stat().st_size};".encode())
        for f in extra:
            h.update(f.read_bytes())
        return h.hexdigest()[:12]

    pk = ROOT / "kaggle_upload/rumooz-psl-landmarks"
    gh = data_hash(pk, [ROOT / "configs/test_pairs_100.csv", ROOT / "configs/test_subsets.json"])
    ph = data_hash(pk, [ROOT / "configs/test_pairs_100.csv"])
    pilot_hash = json.loads((PILOT / "m3_pilot/e200/run_meta.json").read_text(encoding="utf-8"))["data_hash"]
    check("6. grid data hash reproduced from packaged landmarks + repo pairs/subsets files", gh == r0["data_hash"],
          f"{gh} vs {r0['data_hash']}")
    check("6. pilot data hash reproduced (pairs file only, no subsets)", ph == pilot_hash, f"{ph} vs {pilot_hash}")
    n_npz = sum(1 for r in pairs for k in ("psl_path", "hfad_path")
                if (pk / re.sub(r"^(data/)?raw/", "", r[k])).with_suffix(".npz").exists())
    check("6. all 200 npz files (100 PSL + 100 HFAD) present in the package", n_npz == 200, str(n_npz))

    # ---- 7. code copy ----
    code = ROOT / "kaggle_upload/rumooz-code"
    files = [p for p in code.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".yaml", ".csv", ".json")
             and p.name != "dataset-metadata.json"]
    diffs, extra = [], []
    for p in files:
        rel = p.relative_to(code).as_posix()
        try:
            blob = subprocess.check_output(["git", "show", f"{COMMIT}:{rel}"], cwd=ROOT, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            if not rel.startswith("third_party/"):
                extra.append(rel)
            continue
        if blob.replace(b"\r\n", b"\n") != p.read_bytes().replace(b"\r\n", b"\n"):
            diffs.append(rel)
    check("7. Kaggle code copy (.py/.yaml/.csv/.json) byte-identical to git 2c2697f", not diffs,
          f"{len(files)} files compared; {diffs[:5]}")
    check("7. (note) files in the code copy that are not in the commit (untracked, not used by pilot/grid)",
          set(extra) <= {"configs/experiments/m3_prelim_cpu.yaml"}, str(extra))
    check("7. GIT_COMMIT file in the code package = 2c2697f", (code / "GIT_COMMIT").read_text().strip() == COMMIT)
    import zipfile
    zp = ROOT / "kaggle_upload/zips/rumooz-code.zip"
    zdiff = []
    if zp.exists():
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if n.endswith("/") or "__pycache__" in n:
                continue
            try:
                blob = subprocess.check_output(["git", "show", f"{COMMIT}:{n}"], cwd=ROOT, stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                continue
            if blob.replace(b"\r\n", b"\n") != z.read(n).replace(b"\r\n", b"\n"):
                zdiff.append(n)
    check("7. uploaded rumooz-code.zip: every file that exists in 2c2697f is byte-identical", zp.exists() and not zdiff, str(zdiff[:5]))

    # ---- write ----
    n_fail = sum(not ok for _, ok, _ in checks)
    lines = ["# M3 integrity check", "", f"Script: `scripts/analysis/m3_integrity.py`. {len(checks)} checks, {n_fail} failed.", "",
             "| # | check | result | detail |", "|---|---|---|---|"]
    for i, (n, ok, d) in enumerate(checks, 1):
        lines.append(f"| {i} | {n} | {'PASS' if ok else '**FAIL**'} | {d.replace('|', '/')[:300]} |")
    (OUT / "integrity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "integrity.json").write_text(json.dumps([{"check": n, "pass": ok, "detail": d} for n, ok, d in checks], indent=1),
                                        encoding="utf-8")
    print(f"\n{len(checks)} checks, {n_fail} failed -> {OUT / 'integrity.md'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
