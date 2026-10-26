r"""Evaluate trained models on the Hassan Ahmad new-signer test set (run in .venv).

M3 saved NO model weights (results/kaggle_rumooz-m3-grid holds *.json / *__pred.csv / aggregates only), so the
M3 models cannot be re-scored on new clips. Two ways to evaluate Hassan from now on:
  (a) runs that save weights (M5: train.save_checkpoint -> <run>__model.pt): `score` below re-scores every saved
      model on the Hassan clips afterwards, locally or in a kernel; no retraining, nothing in the run changes;
  (b) inside a grid run: the opt-in config key `eval.extra_test_sets` (rumooz_ml/extra_tests.py) makes every trained
      model score the Hassan clips right after the HFAD clips (without the key nothing changes).
Both write <run>__hassan__pred.csv (+ __logits.npy), which `summarize` reads.

Sub-commands
  check      build the Hassan test set exactly as train_grid would (loader settings of --config) and report clips,
             hand presence, subsets; fails if an npz is missing
  config     print the YAML block / --set line a kernel needs
  score      DIR: every <run>__model.pt in DIR -> <run>__hassan__pred.csv / __logits.npy / __hassan.json
             (clips prepared with the loader settings saved in the model file)
  summarize  DIR: table of top-1 / top-5 on Hassan (all / clean / full) from a finished grid output folder
             (reads the top1_hassan* keys of every <run>.json, or recomputes them from <run>__hassan__pred.csv)

Usage: .venv\Scripts\python scripts\hassan_eval.py check [--config configs/experiments/m3_grid.yaml]
       .venv\Scripts\python scripts\hassan_eval.py config
       .venv\Scripts\python scripts\hassan_eval.py score results/<grid_out> [--models-root models/openhands]
       .venv\Scripts\python scripts\hassan_eval.py summarize results/<grid_out>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPEC = {"name": "hassan", "pairs_csv": "configs/hassan_test_pairs.csv",
        "subsets_json": "configs/hassan_test_subsets.json", "source": "hassan", "signer_id": "hassan"}


def config_text() -> str:
    flow = "[{name: hassan, pairs_csv: configs/hassan_test_pairs.csv, subsets_json: configs/hassan_test_subsets.json}]"
    return f"""# add under `eval:` of a grid config (eval.test_on must be hfad):
eval:
  extra_test_sets:
    - name: hassan
      pairs_csv: configs/hassan_test_pairs.csv
      subsets_json: configs/hassan_test_subsets.json

# or on the command line (train_grid.py / kaggle_train.py --grid-only pass it through):
--set 'eval.extra_test_sets={flow}'
# needs data/landmarks/hassan/*.npz under paths.landmarks_root (the landmarks dataset)"""


def check(config: str) -> None:
    import yaml

    from rumooz_ml import dataset as ds
    from rumooz_ml.extra_tests import load_test_set

    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    lcfg = ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in (cfg.get("loader") or {}).items()})
    lm_root = ROOT / (cfg.get("paths", {}).get("landmarks_root") or "data/landmarks")
    ts = load_test_set(SPEC, ROOT, lm_root, lcfg)
    if ts["missing"]:
        raise SystemExit(f"{len(ts['missing'])} npz missing: {ts['missing'][:3]}")
    rep = ds.hand_presence_report(ts["examples"])
    ours = {r["word_id"] for r in csv.DictReader(open(ROOT / "configs/test_pairs_100.csv", encoding="utf-8"))}
    bad = [e.word_id for e in ts["examples"] if e.word_id not in ours]
    print(json.dumps({"n_clips": len(ts["examples"]), "subsets": {k: len(v) for k, v in ts["subsets"].items()},
                      "hand_presence": rep, "frames": [int(e.x.shape[1]) for e in ts["examples"]],
                      "not_in_our_100": bad, "hash": ts["hash"]}, indent=1, default=str))


def score(out_dir: Path, models_root: Path, landmarks_root: Path, overwrite: bool = False) -> None:
    import torch

    from rumooz_ml import dataset as ds
    from rumooz_ml import train as tr
    from rumooz_ml.extra_tests import load_test_set

    files = sorted(Path(out_dir).glob("*__model.pt"))
    if not files:
        raise SystemExit(f"no *__model.pt in {out_dir} (runs need train.save_checkpoint: true)")
    sets = {}  # one prepared test set per loader config
    for f in files:
        stem = f.name[: -len("__model.pt")]
        pred_p = Path(out_dir) / f"{stem}__hassan__pred.csv"
        if pred_p.exists() and not overwrite:
            print("skip (done)", stem)
            continue
        model, kind, classes, blob = tr.load_run_model(f, models_root)
        lc = blob.get("loader_cfg") or {}
        key = json.dumps(lc, sort_keys=True)
        if key not in sets:
            lcfg = ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in lc.items()})
            sets[key] = load_test_set(SPEC, ROOT, landmarks_root, lcfg)
            if sets[key]["missing"]:
                raise SystemExit(f"{len(sets[key]['missing'])} Hassan npz missing: {sets[key]['missing'][:3]}")
        ts = sets[key]
        cid = {c: i for i, c in enumerate(classes)}
        xs = [e for e in ts["examples"] if e.word_id in cid]
        tcfg = blob.get("train_cfg") or {}
        logits = tr.predict(model, [e.x for e in xs], kind, torch.device("cpu"), tcfg.get("eval_pad", "none"),
                            tcfg.get("fixed_len", 64))
        y = [cid[e.word_id] for e in xs]
        m = tr.subset_metrics(logits, y, [e.word_id for e in xs], ts["subsets"])
        np.save(Path(out_dir) / f"{stem}__hassan__logits.npy", logits.numpy().astype(np.float32))
        top = logits.topk(min(5, logits.shape[1]), dim=1).indices.tolist()
        with open(pred_p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1", "top5_pred_word_ids"])
            for e, p in zip(xs, top):
                w.writerow([e.word_id, e.label, e.npz.name, e.start, e.end, int(classes[p[0]] == e.word_id),
                            "|".join(classes[i] for i in p)])
        (Path(out_dir) / f"{stem}__hassan.json").write_text(json.dumps(
            {"run": stem, "model_file": f.name, "test_set_hash": ts["hash"], "class_order": classes, **m},
            indent=1), encoding="utf-8")
        print(f"{stem}: Hassan top1 {m['top1']:.3f} top5 {m['top5']:.3f} (n={m['n_test']})", flush=True)


def summarize(out_dir: Path) -> None:
    subsets = {}
    sp = ROOT / SPEC["subsets_json"]
    if sp.exists():
        subsets = {k: set(map(str, v)) for k, v in json.loads(sp.read_text(encoding="utf-8")).items() if isinstance(v, list)}
    by = defaultdict(list)
    for f in sorted(Path(out_dir).glob("*__shots-*__seed-*__hassan__pred.csv")):
        stem = f.name[: -len("__hassan__pred.csv")]
        cond, shots, seed = stem.split("__")
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        r = {"all": [int(x["correct_top1"]) for x in rows],
             "all5": [int(x["word_id"] in x["top5_pred_word_ids"].split("|")) for x in rows]}
        for k, ids in subsets.items():
            r[k] = [int(x["correct_top1"]) for x in rows if x["word_id"] in ids]
            r[k + "5"] = [int(x["word_id"] in x["top5_pred_word_ids"].split("|")) for x in rows if x["word_id"] in ids]
        by[(cond, shots)].append({k: (float(np.mean(v)) if v else float("nan"), len(v)) for k, v in r.items()})
    if not by:
        raise SystemExit(f"no *__hassan__pred.csv in {out_dir}: was the grid run with eval.extra_test_sets?")
    cols = ["all", *subsets]
    print("| condition | shots | seeds | " + " | ".join(f"Hassan top1 {c} | top5 {c}" for c in cols) + " |")
    print("|" + "---|" * (3 + 2 * len(cols)))
    for (c, s), runs in sorted(by.items()):
        cells = []
        for col in cols:
            for k in (col, col + "5" if col != "all" else "all5"):
                a = np.array([r[k][0] for r in runs])
                cells.append(f"{100 * np.nanmean(a):.1f} ± {100 * (a.std(ddof=1) if len(a) > 1 else 0):.1f} (n={runs[0][k][1]})")
        print(f"| {c} | {s.replace('shots-', '')} | {len(runs)} | " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--config", default=str(ROOT / "configs/experiments/m3_grid.yaml"))
    sub.add_parser("config")
    sc = sub.add_parser("score")
    sc.add_argument("out_dir")
    sc.add_argument("--models-root", default=str(ROOT / "models" / "openhands"),
                    help="only to find OpenHands config.yaml files referenced relative to it")
    sc.add_argument("--landmarks-root", default=str(ROOT / "data" / "landmarks"))
    sc.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("out_dir")
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.config)
    elif a.cmd == "score":
        score(Path(a.out_dir), Path(a.models_root), Path(a.landmarks_root), a.overwrite)
    elif a.cmd == "config":
        print(config_text())
    else:
        summarize(Path(a.out_dir))


if __name__ == "__main__":
    main()
