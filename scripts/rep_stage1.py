r"""Dry check of the seven test sets of the plan docs/ml/HFAD_REP_PLAN.md (§3-4) before the freeze. NO model is run:
the plan reads Stage 1 from the grid's own `ctrl` runs (saved __model.pt files are half precision and cannot reproduce
the run's logits), so nothing is scored locally.

    .venv\Scripts\python -I scripts\rep_stage1.py check

For each test set: clips (must be exactly rep_common.EXPECTED_N), words, frames after the grid's own loader
(configs/experiments/rep/rep_grid.yaml `loader`), coverage of the 100 classes, the test-set hash train_grid will
record, and hand presence (rep_common.hand_presence: left / right hand found, at rest and while raised). Exits 1 if a
set is short or a Tasks file is not its legacy twin's frame for frame.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rep_common as rc  # noqa: E402


def grid_loader():
    import yaml

    from rumooz_ml import dataset as ds

    g = yaml.safe_load(rc.GRID_YAML.read_text(encoding="utf-8"))
    return ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in (g.get("loader") or {}).items()})


def spec(t: str) -> dict:
    csv_, sub, source, signer, _, _ = rc.TEST_SETS[t]
    return {"name": t, "pairs_csv": csv_, "subsets_json": sub, "source": source, "signer_id": signer}


def check(lm_root: Path = rc.LANDMARKS) -> int:
    from rumooz_ml.extra_tests import load_test_set

    lcfg = grid_loader()
    classes = {r["word_id"] for r in rc.read_rows("configs/test_pairs_100.csv")}
    rep, ok = {"loader_cfg": lcfg.__dict__}, True
    problems = rc.twin_problems([p for ps in rc.test_paths().values() for p in ps], lm_root)
    if problems:
        ok = False
        rep["twin_problems"] = problems[:20]
    for t in rc.TESTS:
        if t == "hfad":   # the grid's test_on: the same rows as a pairs_csv list (whole clips, source hfad)
            import csv
            import tempfile

            tmp = Path(tempfile.mkdtemp()) / "hfad.csv"
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["word_id", "english_label", "npz_path", "start_frame", "end_frame"],
                                   extrasaction="ignore", lineterminator="\n")
                w.writeheader()
                w.writerows(rc.test_rows("hfad"))
            sp = dict(spec(t), pairs_csv=str(tmp))
        else:
            sp = spec(t)
        ts = load_test_set(sp, ROOT, lm_root, lcfg, log=lambda m: None)
        ex = ts["examples"]
        frames = [int(e.x.shape[1]) for e in ex] or [0]
        words = sorted({e.word_id for e in ex})
        good = len(ex) == rc.EXPECTED_N[t] and not ts["missing"]
        ok &= good
        rep[t] = {"n_clips": len(ex), "expected": rc.EXPECTED_N[t], "missing": ts["missing"][:3], "n_words": len(words),
                  "words_not_in_classes": [w for w in words if w not in classes],
                  "frames_after_loader_min_median_max": [min(frames), int(np.median(frames)), max(frames)],
                  "test_set_hash": ts["hash"] if t != "hfad" else "(test_on)",
                  "hand_presence": {k: (round(v, 3) if isinstance(v, float) else v)
                                    for k, v in rc.hand_presence(t, lm_root).items()}}
    print(json.dumps(rep, indent=1, default=str))
    print("check " + ("ok" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check"])
    ap.parse_args(argv)
    sys.exit(check())


if __name__ == "__main__":
    main()
