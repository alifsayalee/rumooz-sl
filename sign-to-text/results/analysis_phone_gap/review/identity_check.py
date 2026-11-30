"""Reviewer: is the gap 'base' / 'raw' input identical to the loader's own input for the same clip? Points only, NO
model. Compares gc.prepare(gc.load_raw(row)) with ds.prepare_clip(whole lm, start, end, t_ms) as build_examples does."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import gap_common as gc  # noqa: E402
from rumooz_ml import dataset as ds  # noqa: E402

P = gc.load_params()
cfg = ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in P["loader"].items()})
for name in ("hassan", "hfad", "p205", "paksign"):
    worst, nlen = 0.0, 0
    for r in gc.set_rows(name):
        d = ds.load_npz(gc.LANDMARKS / r["npz_path"])
        w, h, fps = ds.geometry(d["meta"], gc.source(name))
        s = int(r["start_frame"]) if str(r.get("start_frame", "")).strip() else None
        e = int(r["end_frame"]) if str(r.get("end_frame", "")).strip() else None
        ref, _ = ds.prepare_clip(d["lm"], fps, w, h, s, e, d["t_ms"], d["vis"], cfg)
        got = gc.prepare(gc.load_raw(r, name), cfg)
        if ref.shape != got.shape:
            nlen += 1
            continue
        worst = max(worst, float((ref - got).abs().max()))
    print(f"{name}: max |diff| {worst:.2e}; clips with a different length {nlen}")
