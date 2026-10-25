"""Sanity check of the whole input pipeline on INCLUDE: evaluate the UNCHANGED OpenHands INCLUDE
checkpoints on INCLUDE's test split using OpenHands' own preprocessed pose pickles
(Zenodo 6674324, INCLUDE.zip -> Pose_Signs/*.pkl) with our loader + shim.
Target: close to the published 91.2% top-1 (ST-GCN on INCLUDE, OpenHands paper).

    .venv\\Scripts\\python scripts\\train_include_sanity.py [--models st_gcn sl_gcn dpc] [--limit N]

Variants (all with OpenHands' PoseSelect + CenterAndScaleNormalize):
  as_stored   pickle keypoints exactly as stored (x*1080, y*1920 "pixels", missing = 0), i.e.
              what OpenHands' INCLUDEDataset would feed from these Zenodo files
  normalised  our `prepare_clip` with gap filling OFF: 0 -> NaN, divide by vid_shape back to
              image-normalised coordinates, 16:9 canvas (no-op), 25 fps (no-op), NaN -> 0
  loader      `prepare_clip` with the max_gap_s=0.3 ablation (as `normalised` plus <= 0.3 s hand-gap
              interpolation; the default is now max_gap_s=0, i.e. `normalised` IS the default loader)
Evaluation: one clip per forward pass (no padding) and, for comparison, OpenHands' own
validation batching (batch 64, zero-padded to the longest clip in the batch).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rumooz_ml import dataset as ds, openhands_compat as oh, train as tr  # noqa: E402

M = ROOT / "models" / "openhands"
INC = ROOT / "data" / "external" / "openhands_poses" / "INCLUDE"
MODELS = {
    "st_gcn": ("full", M / "include_stgcn/include/st_gcn/config.yaml", M / "include_stgcn/include/st_gcn/epoch=215-step=23543.ckpt"),
    "sl_gcn": ("full", M / "include_slgcn/include/sl_gcn/config.yaml", M / "include_slgcn/include/sl_gcn/epoch=112-step=12203.ckpt"),
    "dpc": ("dpc", None, M / "include_dpc/epoch=153-step=8315.ckpt"),
}


def load_split(split_csv: Path, root: Path):
    rows = list(csv.DictReader(open(split_csv, newline="", encoding="utf-8")))
    out, skipped = [], 0
    for r in rows:
        p = (root / r["FilePath"]).with_suffix(".pkl")
        if "/Second (Number)/" in str(root / r["FilePath"]).replace("\\", "/"):
            skipped += 1  # OpenHands skips these too
            continue
        out.append((p, r["Word"]))
    return out, skipped


def prepare(path: Path, variant: str):

    with open(path, "rb") as f:
        d = ds._safe_pickle_load(f)
    kps = np.asarray(d["keypoints"], dtype=np.float32)[:, :, :2]
    if variant == "as_stored":
        x = ds.openhands_normalize(kps)
        return x, None
    h, w = d.get("vid_shape", (1080, 1920))
    lm = kps.copy()
    lm[(lm == 0).all(-1)] = np.nan
    # the pickles hold x * vid_shape[0] and y * vid_shape[1] (see report); undo -> image-normalised
    lm[..., 0] /= h
    lm[..., 1] /= w
    cfg = replace(ds.LoaderConfig(), max_gap_s=0.3 if variant == "loader" else 0.0)  # loader = with the 0.3 s gap-fill ablation
    x, st = ds.prepare_clip(lm, 25.0, int(w), int(h), cfg=cfg)
    return x, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["st_gcn", "sl_gcn", "dpc"])
    ap.add_argument("--variants", nargs="*", default=["as_stored", "normalised", "loader"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "include_sanity"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    train_csv = INC / "Train_Test_Split" / "train_include.csv"
    test_csv = INC / "Train_Test_Split" / "test_include.csv"
    classes = oh.include_class_names(train_csv)
    test_classes = oh.include_class_names(test_csv)
    print(f"classes: train {len(classes)}, test {len(test_classes)}, identical strings: {classes == test_classes}")
    items, skipped = load_split(test_csv, INC / "Pose_Signs")
    missing = [p for p, _ in items if not p.exists()]
    items = [(p, w) for p, w in items if p.exists()]
    if a.limit:
        items = items[:: max(1, len(items) // a.limit)][: a.limit]
    print(f"test clips: {len(items)} (skipped 'Second (Number)': {skipped}, pickle missing: {len(missing)})")
    # train_include.csv writes "1.Dog", test_include.csv "1. Dog": match ignoring whitespace.
    # (Checked: the sorted test words map 1:1 onto the same indices as the sorted train words,
    # so OpenHands' own validation, which sorts the test CSV, used consistent labels.)
    norm = lambda s: re.sub(r"\s+", "", s).lower()  # noqa: E731
    cid = {norm(c): i for i, c in enumerate(classes)}
    assert len(cid) == len(classes)
    same = sum(cid[norm(w)] == i for i, w in enumerate(test_classes))
    print(f"test words mapped onto train class order: {same}/{len(test_classes)} at the same index")
    y = [cid[norm(w)] for _, w in items]

    results = []
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for variant in a.variants:
        t0 = time.time()
        xs = [prepare(p, variant)[0] for p, _ in items]
        lens = np.array([x.shape[1] for x in xs])
        print(f"\n[{variant}] prepared {len(xs)} clips in {time.time() - t0:.0f}s; T median {np.median(lens):.0f} "
              f"(min {lens.min()}, max {lens.max()})")
        for name in a.models:
            kind, cfgp, ckpt = MODELS[name]
            if kind == "full":
                model, info = oh.load_pretrained(cfgp, ckpt)
            else:
                model, info = oh.load_dpc(ckpt)
            for eval_pad, bs in [("none", 1), ("batch_max", 64)]:
                if kind == "dpc" and eval_pad == "batch_max":
                    continue  # DPC input is always seq_len*num_seq = 100 frames, batching cannot change it
                t1 = time.time()
                if eval_pad == "none":
                    logits = tr.predict(model, xs, kind, "cpu", "none")
                else:
                    model.eval()
                    outs = []
                    with torch.no_grad():
                        for i in range(0, len(xs), bs):
                            outs.append(model(tr.collate(xs[i:i + bs], kind, "batch_max", 0)))
                    logits = torch.cat(outs)
                acc = tr.topk_accuracy(logits, y)
                r = {"variant": variant, "model": name, "eval": f"{eval_pad}(bs={bs})", "n": len(y), **acc,
                     "strict_load": info.get("missing") == [] and info.get("unexpected") == []}
                results.append(r)
                print(f"  {name:7s} eval={r['eval']:16s} top1={acc['top1']:.4f} top5={acc['top5']:.4f} "
                      f"({time.time() - t1:.0f}s)")
    (Path(a.out) / "include_sanity.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    with open(Path(a.out) / "include_sanity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"\nwritten {a.out}/include_sanity.csv")


if __name__ == "__main__":
    main()
