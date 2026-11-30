"""Extra (second, third ...) new-signer test sets, evaluated next to the main HFAD test set. OPT-IN.

Nothing here runs unless a config sets `eval.extra_test_sets`, e.g. (M5 grid / future kernels):

    eval:
      extra_test_sets:
        - name: hassan                                   # metric suffix: top1_hassan, top1_hassan_clean, ...
          pairs_csv: configs/hassan_test_pairs.csv       # word_id, english_label, npz_path, start_frame, end_frame
          subsets_json: configs/hassan_test_subsets.json # optional: {"clean": [...], "full": [...]}
          landmarks_root: null                           # optional; default = paths.landmarks_root
          source: hassan                                 # Example.source (geometry fallback 1920x1080, 25 fps)
          signer_id: hassan

Pairs CSV contract (configs/hassan_test_pairs.csv): `npz_path` is relative to the repo (`data/landmarks/...`) or
to the landmarks root (`hassan/...`); it is resolved against the landmarks root, so the same CSV works on Kaggle.
`start_frame` / `end_frame` (inclusive, optional) select the active signing inside the npz.

The classifier is never trained, validated or tuned on these clips (they are test-only). The training data,
the main HFAD test set, its metrics and the run's data hash are unchanged; the extra sets only add keys
top1_<name>, top5_<name>, n_test_<name> (+ _<subset>) to each run's result and write
<stem>__<name>__logits.npy and <stem>__<name>__pred.csv next to it.
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path
from typing import Any

from .dataset import Example, LoaderConfig, geometry, load_npz, prepare_clip


def resolve_npz(npz_path: str, landmarks_root: Path) -> Path:
    """'data/landmarks/hassan/x.npz' or 'landmarks/hassan/x.npz' or 'hassan/x.npz' -> <landmarks_root>/hassan/x.npz;
    absolute paths are kept."""
    p = str(npz_path).replace("\\", "/")
    if Path(p).is_absolute():
        return Path(p)
    p = re.sub(r"^(data/)?landmarks/", "", p)
    return Path(landmarks_root) / p


def read_test_pairs(pairs_csv: str | Path) -> list[dict]:
    with open(pairs_csv, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


def load_test_set(spec: dict, base: Path, landmarks_root: Path, lcfg: LoaderConfig | None = None,
                  log=print) -> dict[str, Any]:
    """One extra test set -> {"name", "examples": [Example], "subsets": {name: set(word_ids)}, "missing": [...],
    "hash": str}. Rows without an npz file are reported in "missing" and skipped."""
    from .train import load_subsets

    name = str(spec["name"])
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"extra test set name {name!r}: use lower-case letters, digits, underscore")

    def rel(p):
        if p in (None, "", "null"):
            return None
        q = Path(p)
        return q if q.is_absolute() else Path(base) / q

    pairs_csv = rel(spec["pairs_csv"])
    root = rel(spec.get("landmarks_root")) or Path(landmarks_root)
    source = str(spec.get("source", name))
    signer = str(spec.get("signer_id", name))
    lcfg = lcfg or LoaderConfig()
    examples, missing = [], []
    h = hashlib.sha1(Path(pairs_csv).read_bytes())
    for r in read_test_pairs(pairs_csv):
        npz = resolve_npz(r["npz_path"], root)
        if not npz.exists():
            missing.append(str(npz))
            continue
        d = load_npz(npz)
        w, hgt, fps = geometry(d["meta"], source)
        s = int(r["start_frame"]) if str(r.get("start_frame", "")).strip() else None
        e = int(r["end_frame"]) if str(r.get("end_frame", "")).strip() else None
        x, st = prepare_clip(d["lm"], fps, w, hgt, s, e, d["t_ms"], d["vis"], lcfg)
        examples.append(Example(str(r["word_id"]), r.get("english_label", ""), source, npz, s, e, 1, signer,
                                "active" if s is not None else "whole", x, st))
        h.update(f"{npz.name}:{npz.stat().st_size};".encode())
    subsets = load_subsets(rel(spec.get("subsets_json")))
    log(f"[extra-test] {name}: {len(examples)} clips from {Path(pairs_csv).name}"
        + (f", {len(missing)} npz missing (first: {missing[0]})" if missing else "")
        + (", subsets " + ", ".join(f"{k}={len(v)}" for k, v in subsets.items()) if subsets else ""))
    return {"name": name, "examples": examples, "subsets": subsets, "missing": missing, "hash": h.hexdigest()[:12]}


def load_test_sets(specs: list[dict] | None, base: Path, landmarks_root: Path, lcfg: LoaderConfig | None = None,
                   log=print) -> dict[str, dict]:
    """eval.extra_test_sets (list of specs) -> {name: test set}. None / [] -> {} (feature off)."""
    out: dict[str, dict] = {}
    for spec in specs or []:
        ts = load_test_set(spec, base, landmarks_root, lcfg, log)
        if ts["name"] in out:
            raise ValueError(f"duplicate extra test set name {ts['name']!r}")
        out[ts["name"]] = ts
    return out


def metric_names(extra: dict[str, dict]) -> list[str]:
    """Suffix names for train.aggregate: ['hassan', 'hassan_clean', 'hassan_full', ...]."""
    names = []
    for n, ts in extra.items():
        names.append(n)
        names += [f"{n}_{s}" for s in ts.get("subsets", {})]
    return names


def rename_metrics(m: dict, name: str) -> dict:
    """subset_metrics keys -> extra-set keys: top1 -> top1_hassan, top1_clean -> top1_hassan_clean,
    n_test_clean -> n_test_hassan_clean."""
    out = {}
    for k, v in m.items():
        for base in ("top1", "top5", "n_test"):
            if k == base:
                out[f"{base}_{name}"] = v
                break
            if k.startswith(base + "_"):
                out[f"{base}_{name}_{k[len(base) + 1:]}"] = v
                break
    return out
