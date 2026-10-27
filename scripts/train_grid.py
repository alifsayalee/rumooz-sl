"""Run the M3 fine-tuning grid (conditions x shots x seeds) from a YAML config, on CPU or GPU.

    .venv\\Scripts\\python scripts\\train_grid.py configs\\experiments\\m3_grid.yaml
    .venv\\Scripts\\python scripts\\train_grid.py configs\\experiments\\smoke_cpu.yaml
    python scripts/train_grid.py cfg.yaml --set paths.landmarks_root=/kaggle/input/rumooz-psl-landmarks \\
        --set train.epochs=50 --conditions include_stgcn raw_dpc --seeds 0

Outputs in <out_dir>: one JSON (+ predictions CSV + full class scores __logits.npy) per run, results.csv
(all runs found in the folder, so the grid is resumable: finished runs are skipped), aggregate.csv /
aggregate.md (mean ± sd over seeds, for all HFAD test clips and the `clean` / `full` subsets of
configs/test_subsets.json), data_report.json (hand presence per source, splitter methods,
missing files) and run_meta.json (date, git commit, data hash, resolved config).

M5 options (all opt-in; absent = M3 behaviour):
  data.split_overrides: configs/split_overrides.csv   re-cut takes (rumooz_ml.dataset.read_split_overrides)
  data.dedupe_duplicate_takes: true                   a video showing the same take twice counts once
  data.extra_variants: all_only | always              add the second dictionary videos (data.extra_variants_csv)
  conditions.<c>.shots: [...]                         per-condition shot list (default: the global `shots`)
  train.<M5 keys>                                     augmentations / two-stage fine-tuning (rumooz_ml.train.TrainConfig)
  conditions.<c>.extra_train: {name, kind, ...}       M7: clips added to every k-shot draw of that condition
                                                      (rumooz_ml.extra_train; e.g. HFAD / Hassan / INCLUDE clips)
  --workers N                                         N worker processes share the runs (claim files; GPUs
                                                      assigned round-robin); each run is seeded on its own: bit-identical
                                                      to a 1-worker run with the same torch CPU thread count
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from rumooz_ml import augment27 as aug27, dataset as ds, train as tr  # noqa: E402


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file + os.replace (several worker processes may write the same file)."""
    import time

    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(20):  # Windows refuses os.replace while another process holds the target
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2 * (i + 1))
    os.replace(tmp, path)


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


def same_settings(old: dict, now: dict) -> list[str]:
    """Keys of `now` whose value differs from the finished run's JSON `old`. Train settings added after that run
    was made (absent from its train_cfg) count as equal when they have their default value, so runs made before a
    new opt-in option existed still resume."""
    import rumooz_ml.train as _tr

    defaults = json.loads(json.dumps(asdict(_tr.TrainConfig()), default=str))
    diff = []
    for k, v in now.items():
        if k not in old:
            continue
        o = old[k]
        if k == "train_cfg" and isinstance(o, dict) and isinstance(v, dict):
            v = {kk: vv for kk, vv in v.items() if kk in o or vv != defaults.get(kk)}
        if o != v:
            diff.append(k)
    return diff


def run_cost(spec: dict, shots: str, epochs: int, per_word: float = 2.0, n_extra: int = 0) -> float:
    """Rough relative cost of one run (epochs x training clips x model factor), to start long runs first.
    `n_extra` (M7 extra_train clips) counts as n_extra / 100 clips per word."""
    n = (1.0 if str(shots) == "1" else per_word) + n_extra / 100.0
    slow = 1.7 if "sl_gcn" in str(spec.get("config", "")) else 1.0
    return float(epochs) * n * slow


def claim(out_dir: Path, stem: str) -> bool:
    """Atomically claim a run for this worker (False if another worker has it)."""
    try:
        fd = os.open(str(out_dir / f"{stem}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()}\n".encode())
    os.close(fd)
    return True


def spawn_workers(argv: list[str], n: int, out_dir: Path, log) -> list[int]:
    """Run this script `n` times in parallel (--claim --no-collect --worker-index i), GPUs round-robin.
    Returns the exit codes. Stale claim files (no JSON next to them) are removed first."""
    for c in out_dir.glob("*.claim"):
        if not (out_dir / (c.stem + ".json")).exists():
            c.unlink()
    try:
        import torch

        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        n_gpu = 0
    threads = max(1, (os.cpu_count() or 1) // n)
    procs = []
    for i in range(n):
        env = dict(os.environ)
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *argv, "--claim", "--no-collect",
               "--worker-index", str(i), "--threads", str(threads)]
        log(f"[workers] start worker {i} (gpu {i % n_gpu if n_gpu else 'none'}, {threads} cpu thread(s))")
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    log(f"[workers] exit codes {codes}")
    for c in out_dir.glob("*.claim"):  # finished (or failed: the caller re-runs what has no JSON)
        c.unlink()
    return codes


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted override")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--shots", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--root", default=str(ROOT), help="base for relative paths (repo root)")
    ap.add_argument("--dry-run", action="store_true", help="prepare data and list runs only")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes (default 1 = this process)")
    ap.add_argument("--claim", action="store_true", help="(worker) only run runs this process can claim")
    ap.add_argument("--no-collect", action="store_true", help="(worker) do not write results.csv / aggregate")
    ap.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads for this process")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    if a.threads:
        import torch

        torch.set_num_threads(a.threads)

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    # YAML anchors (e.g. one augmentation block shared by several conditions) load as ONE shared dict: copy
    # through JSON so a --set on one condition never changes another (no effect on configs without anchors)
    cfg = json.loads(json.dumps(cfg))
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
    wtag = "" if a.worker_index is None else f"w{a.worker_index}"
    log_f = open(out_dir / (f"train_grid.{wtag}.log" if wtag else "train_grid.log"), "a", encoding="utf-8")

    def log(msg: str) -> None:
        msg = f"[{wtag}] {msg}" if wtag else msg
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
    # M5 data options (all off unless set in the config)
    overrides_csv = path_or_none(data_cfg.get("split_overrides"), base)
    overrides = ds.read_split_overrides(overrides_csv) if overrides_csv else {}
    if overrides_csv and not overrides:
        raise SystemExit(f"[data] data.split_overrides {overrides_csv} not found or empty")
    variant_mode = str(data_cfg.get("extra_variants") or "off")
    if variant_mode not in ds.EXTRA_VARIANT_MODES:
        raise SystemExit(f"[data] data.extra_variants {variant_mode!r}: one of {ds.EXTRA_VARIANT_MODES}")
    variants_csv = path_or_none(data_cfg.get("extra_variants_csv", "configs/extra_variants.csv"), base) \
        if variant_mode != "off" else None
    variants = ds.read_extra_variants(variants_csv, landmarks_root) if variants_csv else []
    if variant_mode != "off" and not variants:
        raise SystemExit(f"[data] data.extra_variants={variant_mode} but no rows in {variants_csv}")
    select_kw = {}
    if data_cfg.get("dedupe_duplicate_takes"):
        select_kw["dedupe_duplicate_takes"] = True
    if variant_mode != "off":
        select_kw["extra_variants"] = variant_mode
    if overrides or variants or select_kw:
        log(f"[data] M5 options: split overrides for {len(overrides)} videos, extra variants {variant_mode} "
            f"({len(variants)} videos), select {select_kw}")
    kw = {}
    if overrides:
        kw["split_overrides"] = overrides
    if variants:
        kw["extra_variants"] = variants
    train_pool, test, report = ds.build_examples(pairs, lcfg, with_test=True, log=log, **kw)
    if variants:
        missing_v = [v["psl_npz"] for v in variants if not Path(v["psl_npz"]).exists()]
        if missing_v:
            raise SystemExit(f"[data] extra variant landmarks missing: {missing_v}")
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
    # opt-in second / third new-signer test sets (e.g. Hassan): scored by every trained model, never trained on
    extra_specs = eval_cfg.get("extra_test_sets") or []
    extra_tests = {}
    if extra_specs and test_on != "hfad":  # pilots (heldout_take) and smoke runs never touch the new-signer sets
        log(f"[data] eval.extra_test_sets ignored: eval.test_on={test_on!r} (only used with hfad)")
        extra_specs = []
    if extra_specs:
        from rumooz_ml import extra_tests as xt

        extra_tests = xt.load_test_sets(extra_specs, base, landmarks_root, lcfg, log=log)
        for n, ts in extra_tests.items():
            if not ts["examples"]:
                raise SystemExit(f"[data] extra test set {n}: no clips found ({len(ts['missing'])} npz missing, "
                                 f"first {ts['missing'][:1]}); attach its landmarks or drop it from the config")
    # opt-in extra TRAINING clips per condition (M7): loaded once per name, appended to every k-shot draw
    extra_train = {}
    for c, cspec in (cfg.get("conditions") or {}).items():
        xs = (cspec or {}).get("extra_train")
        if not xs or (a.conditions and c not in a.conditions):
            continue
        if xs["name"] in extra_train:
            continue
        from rumooz_ml import extra_train as xtr

        extra_train[xs["name"]] = xtr.load_extra_train(xs, base, landmarks_root, lcfg,
                                                       hfad_test=test if isinstance(test, list) else None, log=log)
    expect = data_cfg.get("expect_classes")
    if expect and len(classes) != int(expect):
        raise SystemExit(f"[data] {len(classes)} classes with landmarks, config expects {expect} "
                         f"(missing npz: {report['missing_npz'][:5]}); finish extraction or change data.expect_classes")
    extra_files = [p for p in (pairs_csv, subsets_json) if p]
    if overrides_csv:
        extra_files.append(overrides_csv)
    dh = data_hash(pairs + [{"psl_npz": v["psl_npz"]} for v in variants], extra_files)
    if select_kw:  # the training set changes with these switches: make the data hash say so
        dh = hashlib.sha1((dh + json.dumps(select_kw, sort_keys=True)).encode()).hexdigest()[:12]
    if not a.claim:  # workers leave the shared files to the parent process
        write_atomic(out_dir / "data_report.json", json.dumps({**report, "n_classes": len(classes),
                                                             "n_train_pool": len(train_pool),
                                                             "n_test": len(test) if isinstance(test, list) else test,
                                                             "data_hash": dh}, indent=1, default=str))

    # ---- runs ----
    tdefaults = cfg.get("train") or {}
    conds = cfg["conditions"]
    names = a.conditions or list(conds)
    shots_list = a.shots or [str(s) for s in cfg.get("shots", [1, 2, "all"])]
    seeds = a.seeds if a.seeds is not None else cfg.get("seeds", [0, 1, 2])
    max_per_word = max(sum(1 for e in train_pool if e.word_id == w) for w in classes)
    if select_kw:  # what 'all' really gives per word with the M5 data options
        max_per_word = max(sum(1 for e in ds.select_shots(train_pool, "all", 0, **select_kw) if e.word_id == w)
                           for w in classes)
    if cfg.get("skip_duplicate_shots", True) and "all" in shots_list and str(max_per_word) in shots_list:
        shots_list = [s for s in shots_list if s != "all"]
        log(f"[grid] 'all' == {max_per_word} examples per word for every word: skipping duplicate 'all' runs")
    meta = {"date": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": tr.git_commit(),
            "data_hash": dh, "config_file": str(a.config), "loader_cfg": asdict(lcfg)}
    if extra_tests:  # recorded, but NOT part of data_hash: adding a test set never blocks resuming a grid
        meta["extra_test_sets"] = {n: {"n_clips": len(ts["examples"]), "hash": ts["hash"]} for n, ts in extra_tests.items()}
    if not a.claim:
        write_atomic(out_dir / "run_meta.json", json.dumps({**meta, "config": cfg}, indent=1, default=str))
    known = {f.name for f in fields(tr.TrainConfig)}

    def cond_shots(c: str) -> list[str]:  # optional per-condition shot list (M5), intersected with --shots
        own = (conds[c] or {}).get("shots")
        if own is None:
            return shots_list
        own = [str(x) for x in own]
        bad_s = [x for x in own if x not in [str(y) for y in cfg.get("shots", [1, 2, "all"])]]
        if bad_s:
            raise SystemExit(f"conditions.{c}.shots {bad_s} not in the global shots {cfg.get('shots')}")
        return [x for x in own if x in shots_list]

    def tcfg_for(c: str):
        spec = dict(conds[c])
        spec.pop("shots", None)
        over = {**tdefaults, **(spec.pop("train", None) or {})}
        bad = set(over) - known
        if bad:
            raise SystemExit(f"unknown train keys {bad}")
        tcfg = tr.TrainConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in over.items()})
        if aug27.enabled(tcfg) and tcfg.aug_missing_xy is None:
            if lcfg.missing_xy is None:
                raise SystemExit(f"{c}: M5 augmentations need loader.missing_xy (the fixed missing-point spot)")
            tcfg.aug_missing_xy = tuple(float(v) for v in lcfg.missing_xy)
        return spec, tcfg

    runs = [(c, s, sd) for c in names for s in cond_shots(c) for sd in seeds]
    log(f"[grid] {len(runs)} runs: conditions={names} shots={shots_list} seeds={seeds}"
        + (" (per-condition shots: " + ", ".join(f"{c}={cond_shots(c)}" for c in names) + ")"
           if any("shots" in (conds[c] or {}) for c in names) else ""))
    if a.dry_run:
        return
    if a.workers > 1 and not a.claim:
        spawn_workers([x for x in raw_argv if x not in ("--claim", "--no-collect")], a.workers, out_dir, log)
    if a.claim:  # longest runs first, so the workers finish at about the same time
        runs.sort(key=lambda r: -run_cost(conds[r[0]], r[1], tcfg_for(r[0])[1].epochs, max_per_word,
                                          extra_train[conds[r[0]]["extra_train"]["name"]]["n"]
                                          if (conds[r[0]] or {}).get("extra_train") else 0))
    import time as _time

    stems = [f"{c}__shots-{s}__seed-{sd}" for c, s, sd in runs]
    n_done0 = sum((out_dir / f"{x}.json").exists() for x in stems)
    t_loop = _time.time()

    def progress() -> None:
        """'[k/N runs done, elapsed, ETA]' after every finished run (all workers count; rate = runs finished since
        this process started / its elapsed time), also written to <out_dir>/progress.txt."""
        k = sum((out_dir / f"{x}.json").exists() for x in stems)
        el = _time.time() - t_loop
        rate = (k - n_done0) / el if el > 0 else 0.0
        eta = (len(stems) - k) / rate if rate > 0 else float("nan")
        hm = (lambda x: "?" if x != x else f"{int(x // 3600)}:{int(x % 3600 // 60):02d}")
        line = f"[progress] [{k}/{len(stems)} runs done, elapsed {hm(el)}, ETA {hm(eta)}]"
        log(line)
        try:
            write_atomic(out_dir / "progress.txt", f"{dt.datetime.now().isoformat(timespec='seconds')} {line}\n")
        except OSError:
            pass

    for c, s, sd in runs:
        stem = f"{c}__shots-{s}__seed-{sd}"
        spec, tcfg = tcfg_for(c)
        done = out_dir / f"{stem}.json"
        if done.exists():
            # Resumable, but never silently mix runs made with different settings into one table.
            old = json.loads(done.read_text(encoding="utf-8"))
            now = json.loads(json.dumps({"train_cfg": asdict(tcfg), "spec": spec, "loader_cfg": asdict(lcfg),
                                         "data_hash": dh}, default=str))
            diff = same_settings(old, now)
            if diff:
                raise SystemExit(f"[grid] {done} was made with different {diff}; use a new paths.out_dir "
                                 f"(or delete the old results) instead of mixing settings")
            log(f"[grid] skip {stem} (done)")
            continue
        if a.claim and not claim(out_dir, stem):
            continue
        tr.run_one(c, spec, s if s == "all" else int(s), sd, train_pool, test, classes, tcfg, models_root,
                   out_dir, device, log=log, meta=meta, subsets=subsets, **({"select_kw": select_kw} if select_kw else {}),
                   **({"extra_tests": extra_tests} if extra_tests else {}),
                   **({"extra_train": extra_train[spec["extra_train"]["name"]]} if spec.get("extra_train") else {}))
        progress()
    if a.no_collect:
        return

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
    agg_names = list(subsets)
    if extra_tests:
        from rumooz_ml import extra_tests as xt

        # only names every collected run has (runs finished before the set was added lack them)
        agg_names += [n for n in xt.metric_names(extra_tests) if all(f"top1_{n}" in r for r in rows)]
    agg = tr.aggregate(rows, agg_names)
    acols = list(dict.fromkeys(k for r in agg for k in r))
    with open(out_dir / "aggregate.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=acols)
        w.writeheader()
        w.writerows(agg)
    sub_names = [n for n in ["", *[f"_{s}" for s in agg_names]] if f"top1{n}" in agg[0]]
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
