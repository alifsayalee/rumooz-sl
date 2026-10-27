"""Extra TRAINING clips added to every k-shot draw of a condition (M7). OPT-IN, per condition.

Nothing here runs unless a grid condition has an `extra_train` key, e.g. (configs/experiments/m7_grid.yaml):

    conditions:
      m7_add_hfad:   {..., extra_train: {name: hfad_all, kind: hfad}}
      m7_add_hassan: {..., extra_train: {name: hassan41, kind: pairs_csv, pairs_csv: configs/hassan_test_pairs.csv,
                                         source: hassan, signer_id: hassan}}
      m7_inc_all:    {..., extra_train: {name: include45_all, kind: prepared_npz, path: data/m7/m7_include45.npz}}
      m7_inc_run1:   {..., extra_train: {name: include45_run1, kind: prepared_npz, path: data/m7/m7_include45.npz,
                                         first_of_run_only: true}}

Kinds:
  hfad          every clip of the main HFAD test list (the 100 HFAD words, whole clips), prepared exactly as for testing
  pairs_csv     the clips of a test-pairs CSV (contract of rumooz_ml.extra_tests: word_id, english_label, npz_path,
                start_frame, end_frame), prepared exactly as that test set (e.g. Hassan's 41 clips)
  prepared_npz  already prepared (2, T, 27) float32 clips (scripts/m7_include_prep.py: X, lens, offsets, word_id,
                label, files, first_of_run); `first_of_run_only: true` keeps one clip per signer-session run per word

The extra clips are appended to the k-shot selection of the dictionary takes in EVERY run of that condition (same
clips for every seed), get the same augmentation as the dictionary clips (they go through the same training loop),
and must be labelled with one of the run's classes. A run whose extra clips come from a test set must not be
scored on that test set (the analysis drops it; the run's JSON lists `extra_train_sources`).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import Example

KINDS = ("hfad", "pairs_csv", "prepared_npz")


def _rel(p, base: Path) -> Path | None:
    if p in (None, "", "null"):
        return None
    q = Path(p)
    return q if q.is_absolute() else Path(base) / q


def load_prepared_npz(path: Path, first_of_run_only: bool = False, source: str = "include") -> list[Example]:
    import torch

    with np.load(path, allow_pickle=False) as z:
        X, lens, offs = z["X"], z["lens"], z["offsets"]
        wid, lab, files, first = z["word_id"], z["label"], z["files"], z["first_of_run"]
        out = []
        for i in range(len(lens)):
            if first_of_run_only and not bool(first[i]):
                continue
            x = torch.from_numpy(np.ascontiguousarray(X[offs[i]:offs[i] + lens[i]].transpose(1, 0, 2), dtype=np.float32))
            out.append(Example(str(wid[i]), str(lab[i]), source, Path(str(files[i])), None, None, 1, source,
                               "prepared", x, {"frames": int(lens[i])}))
    return out


def load_extra_train(spec: dict, base: Path, landmarks_root: Path, lcfg, hfad_test: list | None = None,
                     log=print) -> dict[str, Any]:
    """One `extra_train` spec -> {"name", "examples", "hash", "n", "words"}."""
    name, kind = str(spec["name"]), str(spec.get("kind", ""))
    if kind not in KINDS:
        raise ValueError(f"extra_train {name}: kind {kind!r} not in {KINDS}")
    h = hashlib.sha1(f"{name}:{kind}".encode())
    if kind == "hfad":
        if not hfad_test:
            raise ValueError(f"extra_train {name}: no HFAD clips (eval.test_on must be hfad)")
        ex = [Example(e.word_id, e.label, "hfad_train", e.npz, e.start, e.end, e.take, e.signer_id, e.split_method,
                      e.x, dict(e.stats)) for e in hfad_test]
        for e in ex:
            h.update(f"{e.npz.name}:{e.npz.stat().st_size};".encode())
    elif kind == "pairs_csv":
        from .extra_tests import load_test_set

        ts = load_test_set({"name": name, "pairs_csv": spec["pairs_csv"], "landmarks_root": spec.get("landmarks_root"),
                            "source": spec.get("source", name), "signer_id": spec.get("signer_id", name)},
                           base, landmarks_root, lcfg, log=log)
        if ts["missing"]:
            raise ValueError(f"extra_train {name}: {len(ts['missing'])} npz missing (first {ts['missing'][0]})")
        ex = ts["examples"]
        h.update(ts["hash"].encode())
    else:
        path = _rel(spec["path"], base)
        if path is None or not path.exists():
            raise ValueError(f"extra_train {name}: {path} not found")
        ex = load_prepared_npz(path, bool(spec.get("first_of_run_only")), str(spec.get("source", "include")))
        h.update(path.read_bytes())
        h.update(f"first_of_run_only={bool(spec.get('first_of_run_only'))}".encode())
    words = sorted({e.word_id for e in ex})
    log(f"[extra-train] {name} ({kind}): {len(ex)} clips, {len(words)} words")
    return {"name": name, "examples": ex, "hash": h.hexdigest()[:12], "n": len(ex), "words": words}
