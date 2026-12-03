r"""Test 6 (PSL_SENTENCE_PLAN.md, Addendum 12, C.4) for SAVED models, e.g. the stage-B models, so that old and new
models are read on the same sequences.

    .venv\Scripts\python -I scripts\psl_sent\c_eval_saved.py --runs <runs folder> --models B0_seed0,B1_R1_seed0 \
        [--set R1|R2|R3|ALL] [--points <psl_sent_b_points_v1.npz>] [--pieces data/manifests/psl_c_pieces.csv]

For each model (one at a time, CPU): the run's test 6 is built exactly as c_train_run.py builds it (300 sequences of
2 to 5 word pieces of the run's test-2 clips, seed 20261203) and decoded; prints WER, the share of sequences read
exactly right and the share with no answer. The set is the model's own set (arm B0, which has none: the test-2
clips of all 14 sentences, as set ALL), or --set for every model. Every set's test 6 uses test-2 clips only, and no
stage-B or stage-C run ever trained on a test-2 clip, so any model can be read on any set's test 6. Writes nothing
unless --out is given (then one test6_<model>.jsonl per model).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from b_predict import load_model  # noqa: E402
from c_train_run import read_lists, run_model, test6_items  # noqa: E402
from rumooz_ml.metrics import EditCounts, edit_counts  # noqa: E402
from rumooz_ml.psl_sent.b_data import B_FOLDS  # noqa: E402
from rumooz_ml.psl_sent.c_compose import PIECES  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402

PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
_CACHE: dict = {}


def items_for(rset, points, folds_dir, pieces):
    key = (rset, points, folds_dir, pieces)
    if key not in _CACHE:
        sets, t2, _ = read_lists(argparse.Namespace(folds_dir=folds_dir))
        _CACHE[key] = [(it["id"], it["ref"], to_features(it["seq"]))
                       for it in test6_items(points, pieces, sets, t2, rset)]
    return _CACHE[key]


@torch.no_grad()
def evaluate(model_dir: Path, rset_override, points, folds_dir, pieces) -> dict:
    model, tokens, settings = load_model(Path(model_dir))
    rset = rset_override or (settings.get("set") if settings.get("arm") != "B0" else None)
    rows, c, exact, empty = [], EditCounts(), 0, 0
    for pid, ref, feats in items_for(rset, points, folds_dir, pieces):
        hyp = run_model(model, feats, tokens, torch.device("cpu"))
        rows.append({"test": "test6", "id": pid, "ref": ref, "hyp": hyp, "n_frames": len(feats)})
        c = c + edit_counts(ref, hyp)
        exact += hyp == ref
        empty += not hyp
    del model
    n = len(rows)
    return {"arm": settings.get("arm"), "own_set": settings.get("set"), "test6_set": rset or "ALL (arm B0)",
            "sequences": n, "wer": c.wer if c.ref_len else None, "errors": c.errors, "ref_words": c.ref_len,
            "exact": exact, "exact_share": exact / n if n else None, "no_answer": empty, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder with one sub-folder per run (each holding model.pt)")
    ap.add_argument("--models", required=True, help="comma-separated run names, e.g. B0_seed0,B1_R1_seed0")
    ap.add_argument("--set", choices=["R1", "R2", "R3", "ALL"], default=None,
                    help="read every model on this set's test 6 (default: each model's own set)")
    ap.add_argument("--points", default=str(ROOT / PACK))
    ap.add_argument("--folds-dir", default=str(ROOT / B_FOLDS))
    ap.add_argument("--pieces", default=str(ROOT / PIECES))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None, help="write test6_<model>.jsonl here")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    for name in [m.strip() for m in a.models.split(",") if m.strip()]:
        d = Path(a.runs) / name
        if not (d / "model.pt").exists():
            print(f"{name}: no model.pt in {d}")
            return 2
        r = evaluate(d, a.set, a.points, a.folds_dir, a.pieces)
        wer = "n/a" if r["wer"] is None else f"{100 * r['wer']:.1f}%"
        ex = "n/a" if r["exact_share"] is None else f"{100 * r['exact_share']:.1f}%"
        print(f"{name} (arm {r['arm']}, set {r['own_set']}): test 6 on set {r['test6_set']}, {r['sequences']} "
              f"sequences: WER {wer} ({r['errors']} errors in {r['ref_words']} words); exactly right {r['exact']} "
              f"= {ex}; no answer {r['no_answer']}", flush=True)
        for row in r["rows"][:3]:
            print(f"      ref: {' '.join(row['ref'])}\n      hyp: {' '.join(row['hyp']) or '(nothing)'}")
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            with open(Path(a.out) / f"test6_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for row in r["rows"]:
                    f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
