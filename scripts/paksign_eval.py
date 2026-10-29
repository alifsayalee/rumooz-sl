r"""PakSign Version A (docs/ml/PAKSIGN_TEST_PLAN.md): score SAVED models on the 273 PakSign clips (run in .venv).

Sub-commands
  check   build the PakSign test set with the loader settings saved in a model file and report clips, frames, hand
          presence and class coverage. No model is run (the dry check of the plan, section 2 step 7).
  score   every <run>__model.pt in DIR matching --glob -> OUT/<run>__paksign__logits.npy / __pred.csv / .json.
          Refuses to run unless the plan's freeze addendum lists a SHA-256 for every frozen file and they all match
          (so no score can exist before the plan, the lists and the analysis are frozen).

Usage: .venv\Scripts\python -I scripts\paksign_eval.py check --model <one __model.pt>
       .venv\Scripts\python -I scripts\paksign_eval.py score <dir> --glob "*__shots-2__*" --out results/paksign_A/<name>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLAN = ROOT / "docs" / "ml" / "PAKSIGN_TEST_PLAN.md"
SPEC = {"name": "paksign", "pairs_csv": "configs/paksign_test.csv", "source": "paksign", "signer_id": "paksign"}
FREEZE_HEADING = "## Addendum 2"


def frozen_hashes() -> dict[str, str]:
    """{repo-relative path: sha256} from the plan's freeze addendum (lines: - `path` sha256 `hex`)."""
    text = PLAN.read_text(encoding="utf-8")
    if FREEZE_HEADING not in text:
        return {}
    sec = text.split(FREEZE_HEADING, 1)[1].split("\n## ", 1)[0]
    return dict(re.findall(r"`([^`]+)`\s+sha256\s+`([0-9a-f]{64})`", sec))


def text_sha256(path: Path) -> str:
    """SHA-256 of a text file with CRLF -> LF (git on Windows may rewrite line endings on checkout)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_frozen() -> None:
    want = frozen_hashes()
    if not want:
        raise SystemExit(f"refusing to score: {PLAN.name} has no '{FREEZE_HEADING}' freeze list yet")
    bad = [p for p, h in want.items() if text_sha256(ROOT / p) != h]
    if bad:
        raise SystemExit(f"refusing to score: frozen files changed since the freeze: {bad}")
    print(f"freeze check ok ({len(want)} files)")


def lcfg_from(blob: dict):
    from rumooz_ml import dataset as ds

    lc = blob.get("loader_cfg") or {}
    return ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in lc.items()})


def check(model_file: Path) -> None:
    import torch

    from rumooz_ml import dataset as ds
    from rumooz_ml.extra_tests import load_test_set

    blob = torch.load(model_file, map_location="cpu", weights_only=True)
    ts = load_test_set(SPEC, ROOT, ROOT / "data" / "landmarks", lcfg_from(blob))
    if ts["missing"]:
        raise SystemExit(f"{len(ts['missing'])} npz missing: {ts['missing'][:3]}")
    classes = blob.get("classes") or blob.get("class_order") or []
    words = sorted({e.word_id for e in ts["examples"]})
    frames = [int(e.x.shape[1]) for e in ts["examples"]]
    print(json.dumps({"n_clips": len(ts["examples"]), "words": words,
                      "words_not_in_model_classes": [w for w in words if classes and w not in classes],
                      "frames_min_median_max": [min(frames), int(np.median(frames)), max(frames)],
                      "hand_presence": ds.hand_presence_report(ts["examples"]), "test_set_hash": ts["hash"]},
                     indent=1, default=str))


def score(model_dir: Path, glob: str, out: Path, models_root: Path) -> None:
    import torch

    from rumooz_ml import train as tr
    from rumooz_ml.extra_tests import load_test_set

    check_frozen()
    files = sorted(Path(model_dir).glob(f"{glob}__model.pt" if not glob.endswith(".pt") else glob))
    if not files:
        raise SystemExit(f"no model files matching {glob} in {model_dir}")
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for f in files:
        stem = f.name[: -len("__model.pt")]
        model, kind, classes, blob = tr.load_run_model(f, models_root)
        key = json.dumps(blob.get("loader_cfg") or {}, sort_keys=True)
        if key not in sets:
            sets[key] = load_test_set(SPEC, ROOT, ROOT / "data" / "landmarks", lcfg_from(blob))
            if sets[key]["missing"]:
                raise SystemExit(f"{len(sets[key]['missing'])} PakSign npz missing")
        ts = sets[key]
        cid = {c: i for i, c in enumerate(classes)}
        xs = [e for e in ts["examples"] if e.word_id in cid]
        if len(xs) != len(ts["examples"]):
            raise SystemExit(f"{stem}: {len(ts['examples']) - len(xs)} PakSign clips have a word the model lacks")
        tcfg = blob.get("train_cfg") or {}
        logits = tr.predict(model, [e.x for e in xs], kind, torch.device("cpu"), tcfg.get("eval_pad", "none"),
                            tcfg.get("fixed_len", 64))
        np.save(out / f"{stem}__paksign__logits.npy", logits.numpy().astype(np.float32))
        top = logits.topk(min(5, logits.shape[1]), dim=1).indices.tolist()
        with open(out / f"{stem}__paksign__pred.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1", "top5_pred_word_ids"])
            for e, p in zip(xs, top):
                w.writerow([e.word_id, e.label, e.npz.name, e.start, e.end, int(classes[p[0]] == e.word_id),
                            "|".join(classes[i] for i in p)])
        (out / f"{stem}__paksign.json").write_text(json.dumps(
            {"run": stem, "model_file": str(f), "test_set_hash": ts["hash"], "class_order": classes}, indent=1),
            encoding="utf-8")
        print(f"scored {stem} ({len(xs)} clips)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--model", required=True, type=Path)
    s = sub.add_parser("score")
    s.add_argument("dir", type=Path)
    s.add_argument("--glob", default="*__shots-2__*")
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--models-root", type=Path, default=ROOT / "models" / "openhands")
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.model)
    else:
        score(a.dir, a.glob, a.out, a.models_root)


if __name__ == "__main__":
    main()
