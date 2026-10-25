"""Run the M3 fine-tuning grid (conditions x shots x seeds) from a YAML config, on CPU or GPU.

    .venv\\Scripts\\python scripts\\train_grid.py configs\\experiments\\m3_grid.yaml
    .venv\\Scripts\\python scripts\\train_grid.py configs\\experiments\\smoke_cpu.yaml
    python scripts/train_grid.py cfg.yaml --set paths.landmarks_root=/kaggle/input/rumooz-psl-landmarks \\
        --set train.epochs=50 --conditions include_stgcn raw_dpc --seeds 0

Outputs in <out_dir>: one JSON (+ predictions CSV) per run, results.csv (all runs found in the
folder, so the grid is resumable: finished runs are skipped), aggregate.csv / aggregate.md
(mean ± sd over seeds, for all HFAD test clips and the `clean` / `full` subsets of
configs/test_subsets.json), data_report.json (hand presence per source, splitter methods,
missing files) and run_meta.json (date, git commit, data hash, resolved config).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from rumooz_ml import dataset as ds, train as tr  # noqa: E402


def set_dotted(cfg: dict, key: str, value: str) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(value)


def path_or_none(p, base: Path) -> Path | None:
    if p in (None, "", "null"):
        return None
    q = Path(p)
    return q if q.is_absolute() else base / q


def data_hash(pairs: list[dict], extra_files: list[Path]) -> str:
    h = hashlib.sha1()
    for r in pairs:
        for k in ("psl_npz", "hfad_npz"):
            p = r.get(k)
            if p is not None and Path(p).exists():
                h.update(f"{Path(p).name}:{Path(p).stat().st_size};".encode())
    for f in extra_files:
        if f and f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted override")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--shots", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--root", default=str(ROOT), help="base for relative paths (repo root)")
    ap.add_argument("--dry-run", action="store_true", help="prepare data and list runs only")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    for kv in a.set:
        k, _, v = kv.partition("=")
        set_dotted(cfg, k, v)
    base = Path(a.root)
    paths = cfg.get("paths", {})
    landmarks_root = path_or_none(paths.get("landmarks_root", "data/landmarks"), base)
    models_root = path_or_none(paths.get("models_root", "models/openhands"), base)
    pairs_csv = path_or_none(paths.get("pairs_csv"), base)
    subsets_json = path_or_none(paths.get("subsets_json"), base)
    out_dir = path_or_none(paths.get("out_dir", f"results/{cfg.get('name', 'grid')}"), base)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "train_grid.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    device = tr.auto_device(cfg.get("device", "auto"))
    log(f"=== {dt.datetime.now().isoformat(timespec='seconds')} {cfg.get('name')} device={device} "
        f"commit={tr.git_commit()} landmarks={landmarks_root} models={models_root}")

    # ---- data ----
    lcfg = ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                              for k, v in (cfg.get("loader") or {}).items()})
    data_cfg = cfg.get("data") or {}
    if data_cfg.get("dictionary_only"):
        pairs = [{"word_id": p.stem.split("-", 1)[0], "label": p.stem.split("-", 1)[-1], "psl_npz": p,
                  "hfad_npz": None, "flag": "dictionary_only"}
                 for p in sorted((landmarks_root / "psl_dictionary").glob("*/*.npz"))]
    else:
        pairs = ds.read_pairs(pairs_csv, landmarks_root)
        if pairs_csv is None or not pairs_csv.exists():
            log(f"[data] pairs CSV {pairs_csv} not found: fallback slug matching -> {len(pairs)} pairs")
    if data_cfg.get("word_ids"):
        keep = {str(w) for w in data_cfg["word_ids"]}
        pairs = [r for r in pairs if str(r["word_id"]) in keep]
    log(f"[data] {len(pairs)} word pairs")
    train_pool, test, report = ds.build_examples(pairs, lcfg, with_test=True, log=log)
    if report["missing_npz"]:
        log(f"[data] missing npz ({len(report['missing_npz'])}): {report['missing_npz'][:5]} ...")
    log(f"[data] train pool {len(train_pool)} takes, splitter methods {report['split_methods']}; HFAD test {len(test)}")
    classes = sorted({e.word_id for e in train_pool}, key=lambda w: (len(w), w))
    if not classes:
        raise SystemExit("no training data found")
    eval_cfg = cfg.get("eval") or {}
    test_on = eval_cfg.get("test_on", "hfad")
    if test_on == "train_pool":  # smoke only: no HFAD clips available
        test = [e for e in train_pool if e.take == max(x.take for x in train_pool if x.word_id == e.word_id)]
        log("[data] WARNING test_on=train_pool: evaluating on training takes (pipeline smoke test only)")
    elif test_on == "heldout_take":  # pilot: pick epochs / lr on the unused dictionary take, never on HFAD
        test = "heldout_take"
        log("[data] test_on=heldout_take: each run is evaluated on the dictionary takes it did not train on "
            "(HFAD clips are not used at all)")
    elif test_on != "hfad":
        raise SystemExit(f"unknown eval.test_on {test_on!r} (hfad | heldout_take | train_pool)")
    subsets = tr.load_subsets(subsets_json) if test_on == "hfad" else {}
    if subsets:
        log(f"[data] test subsets from {subsets_json.name}: " +
            ", ".join(f"{k}={len(v)} words ({len({e.word_id for e in test} & v)} with an HFAD clip)"
                      for k, v in subsets.items()))
    expect = data_cfg.get("expect_classes")
    if expect and len(classes) != int(expect):
        raise SystemExit(f"[data] {len(classes)} classes with landmarks, config expects {expect} "
                         f"(missing npz: {report['missing_npz'][:5]}); finish extraction or change data.expect_classes")
    dh = data_hash(pairs, [p for p in (pairs_csv, subsets_json) if p])
    (out_dir / "data_report.json").write_text(json.dumps({**report, "n_classes": len(classes),
                                                          "n_train_pool": len(train_pool),
                                                          "n_test": len(test) if isinstance(test, list) else test,
                                                          "data_hash": dh}, indent=1, default=str), encoding="utf-8")

    # ---- runs ----
    tdefaults = cfg.get("train") or {}
    conds = cfg["conditions"]
    names = a.conditions or list(conds)
    shots_list = a.shots or [str(s) for s in cfg.get("shots", [1, 2, "all"])]
    seeds = a.seeds if a.seeds is not None else cfg.get("seeds", [0, 1, 2])
    max_per_word = max(sum(1 for e in train_pool if e.word_id == w) for w in classes)
    if cfg.get("skip_duplicate_shots", True) and "all" in shots_list and str(max_per_word) in shots_list:
        shots_list = [s for s in shots_list if s != "all"]
        log(f"[grid] 'all' == {max_per_word} examples per word for every word: skipping duplicate 'all' runs")
    meta = {"date": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": tr.git_commit(),
            "data_hash": dh, "config_file": str(a.config), "loader_cfg": asdict(lcfg)}
    (out_dir / "run_meta.json").write_text(json.dumps({**meta, "config": cfg}, indent=1, default=str), encoding="utf-8")
    known = {f.name for f in fields(tr.TrainConfig)}
    runs = [(c, s, sd) for c in names for s in shots_list for sd in seeds]
    log(f"[grid] {len(runs)} runs: conditions={names} shots={shots_list} seeds={seeds}")
    if a.dry_run:
        return
    for c, s, sd in runs:
        stem = f"{c}__shots-{s}__seed-{sd}"
        spec = dict(conds[c])
        over = {**tdefaults, **(spec.pop("train", None) or {})}
        bad = set(over) - known
        if bad:
            raise SystemExit(f"unknown train keys {bad}")
        tcfg = tr.TrainConfig(**over)
        done = out_dir / f"{stem}.json"
        if done.exists():
            # Resumable, but never silently mix runs made with different settings into one table.
            old = json.loads(done.read_text(encoding="utf-8"))
            now = json.loads(json.dumps({"train_cfg": asdict(tcfg), "spec": spec, "loader_cfg": asdict(lcfg),
                                         "data_hash": dh}, default=str))
            diff = [k for k in now if k in old and old[k] != now[k]]
            if diff:
                raise SystemExit(f"[grid] {done} was made with different {diff}; use a new paths.out_dir "
                                 f"(or delete the old results) instead of mixing settings")
            log(f"[grid] skip {stem} (done)")
            continue
        tr.run_one(c, spec, s if s == "all" else int(s), sd, train_pool, test, classes, tcfg, models_root,
                   out_dir, device, log=log, meta=meta, subsets=subsets)

    # optional leave-one-signer-out inside the dictionary
    if eval_cfg.get("loso"):
        smap_csv = path_or_none(eval_cfg.get("signer_csv"), base)
        if smap_csv is None or not smap_csv.exists():
            log("[loso] eval.loso set but no signer_csv (word_id,signer_id): skipped")
        else:
            smap = {r["word_id"]: r["signer_id"] for r in csv.DictReader(open(smap_csv, encoding="utf-8"))}
            for e in train_pool:
                e.signer_id = smap.get(e.word_id, "")
            splits = ds.loso_splits(train_pool)
            if not splits:
                log("[loso] no word is signed by more than one signer: nothing to evaluate")
            for signer, trn, tst in splits:
                for c in names:
                    spec = dict(conds[c])
                    over = {**tdefaults, **(spec.pop("train", None) or {})}
                    tr.run_one(f"loso-{signer}-{c}", spec, "all", 0, trn, tst, classes, tr.TrainConfig(**over),
                               models_root, out_dir / "loso", device, log=log, meta=meta)

    # ---- collect ----
    rows = []
    for f in sorted(out_dir.glob("*__shots-*__seed-*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({k: v for k, v in r.items() if not isinstance(v, (dict, list))})
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    agg = tr.aggregate(rows, list(subsets))
    acols = list(dict.fromkeys(k for r in agg for k in r))
    with open(out_dir / "aggregate.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=acols)
        w.writeheader()
        w.writerows(agg)
    sub_names = [n for n in ["", *[f"_{s}" for s in subsets]] if f"top1{n}" in agg[0]]
    hdr = ["condition", "shots", "seeds"] + [f"{k}{n or '_all'} (n={agg[0].get(f'n_test{n}')})"
                                             for n in sub_names for k in ("top1", "top5")]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in agg:
        lines.append("| " + " | ".join([r["condition"], r["shots"], str(r["n_seeds"])] +
                                       [r[f"{k}{n}"] for n in sub_names for k in ("top1", "top5")]) + " |")
    md = "\n".join(lines)
    (out_dir / "aggregate.md").write_text(md + "\n", encoding="utf-8")
    log("\n" + md)


if __name__ == "__main__":
    main()
