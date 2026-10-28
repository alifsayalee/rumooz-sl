"""Track A review: product-readiness checks of the J model (CPU, read-only, no training).

    .venv\\Scripts\\python results\\analysis_review_trackA\\product_check.py

1. Size and compute of the fine-tuned J network (parameters, fp16 file, FLOPs per clip, CPU latency).
2. Re-scoring: the saved J weights (<run>__model.pt, 2-shot seeds 0-2) re-score the local HFAD and Hassan landmark
   files through the repo's own loader; predictions must match the saved __pred.csv files.
3. Stress tests that a live phone pipeline will meet (label-free changes of the INPUT only, same models):
   - lower landmark frame rate: MediaPipe on a phone often runs at 10-15 fps, not 25 (frames kept by timestamp, the
     loader then resamples to 25 fps exactly as for every other clip);
   - Hassan clip boundaries: the four trims of scripts/analysis/m5_hassan_trim.py (tight, as used, loose, whole caption
     span with both repetitions) = how much a sign spotter's start/end errors cost.
   Same for asl_stgcn_C and J-noaug, as references.
Outputs: product_check.md / .json in this folder.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent

import torch  # noqa: E402

from rumooz_ml import dataset as ds  # noqa: E402
from rumooz_ml import hassan as H  # noqa: E402
from rumooz_ml import train as tr  # noqa: E402

R = ROOT / "results"
MODELS = {"J": (R / "kaggle_wania1_rumooz-m6-joint/results/m6j_grid", "joint_stgcn_C"),
          "J-noaug": (R / "kaggle_rumooz-m6-joint-noaug/results/m6j_grid", "joint_noaug_stgcn_C"),
          "asl_stgcn_C": (R / "kaggle_rumooz-m6a-asl-c/results/m6a_grid", "asl_stgcn_C")}
MROOT = ROOT / "models/openhands"
LAND = ROOT / "data/landmarks"
torch.set_grad_enabled(False)


def rcsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


HF = ds.read_pairs(ROOT / "configs/test_pairs_100.csv", LAND)
HA = rcsv(ROOT / "configs/hassan_test_pairs.csv")
SUB = {"hfad": json.loads((ROOT / "configs/test_subsets.json").read_text(encoding="utf-8")),
       "hassan": json.loads((ROOT / "configs/hassan_test_subsets.json").read_text(encoding="utf-8"))}
res = {}


def keep_fps(times_s: np.ndarray, target: float) -> np.ndarray:
    """Indices of the frames a camera/landmarker running at `target` fps would deliver (first frame of each 1/target bin)."""
    b = np.floor((times_s - times_s[0]) * target + 1e-9).astype(int)
    return np.flatnonzero(np.r_[True, np.diff(b) > 0])


def clip(d, w, h, fps, s, e, lcfg, fps_target=None):
    lm, t_ms, vis = d["lm"], d["t_ms"], d["vis"]
    if fps_target is None:
        return ds.prepare_clip(lm, fps, w, h, s, e, t_ms, vis, lcfg)[0]
    s = 0 if s is None else s
    e = len(lm) - 1 if e is None else e
    idx = np.arange(s, e + 1)
    times = (t_ms[idx] / 1000.0) if (t_ms is not None and len(t_ms) == len(lm)) else idx / fps
    k = idx[keep_fps(times, fps_target)]
    return ds.prepare_clip(lm[k], fps_target, w, h, None, None,
                           (t_ms[k] if (t_ms is not None and len(t_ms) == len(lm)) else k / fps * 1000.0),
                           (vis[k] if vis is not None else None), lcfg)[0]


lcfg = ds.LoaderConfig(target_fps=25.0, max_gap_s=0.0, canvas_aspect=1.7777778, missing_xy=(-3.78, -2.94))
# ---- test data (prepared exactly like the grid / hassan_eval)
hf_raw = [(r["word_id"], ds.load_npz(r["hfad_npz"])) for r in HF]
ha_raw = []
for r in HA:
    d = ds.load_npz((ROOT / r["npz_path"]) if (ROOT / r["npz_path"]).exists() else LAND / "hassan" / Path(r["npz_path"]).name)
    ha_raw.append((r["word_id"], d, int(r["start_frame"]), int(r["end_frame"])))
ref = H.rest_reference([H.wrist_rel(d["lm"], ds.geometry(d["meta"], "hassan")[2]) for _, d, _, _ in ha_raw])
TRIMS = {"pad0": dict(pick="first", pad_s=0.0), "as_used": dict(pick="first", pad_s=0.15),
         "pad0.5": dict(pick="first", pad_s=0.5), "span": dict(pick="span", pad_s=0.15)}
sets = {}
for tag, fpt in (("25fps (as tested)", None), ("15fps", 15.0), ("10fps", 10.0)):
    sets["hfad", tag] = [(w, clip(d, *ds.geometry(d["meta"], "hfad")[:3], None, None, lcfg, fpt)) for w, d in hf_raw]
    sets["hassan", tag] = [(w, clip(d, *ds.geometry(d["meta"], "hassan")[:3], s, e, lcfg, fpt)) for w, d, s, e in ha_raw]
trim_ok = 0
for tv, kw in TRIMS.items():
    xs = []
    for w, d, s0, e0 in ha_raw:
        W, Hh, fps = ds.geometry(d["meta"], "hassan")
        s, e, _, _ = H.active_range(d["lm"], fps, rest_ref=ref, **kw)
        if tv == "as_used":
            trim_ok += (s, e) == (s0, e0)
        xs.append((w, clip(d, W, Hh, fps, s, e, lcfg)))
    sets["hassan", f"trim {tv}"] = xs
res["trim_as_used_reproduces_config"] = f"{trim_ok}/{len(ha_raw)}"
res["median_frames"] = {f"{t} {v}": float(np.median([x.shape[1] for _, x in xs])) for (t, v), xs in sets.items()}

# ---- 1. size / compute (J, 2-shot seed 0)
f0 = MODELS["J"][0] / f"{MODELS['J'][1]}__shots-2__seed-0__model.pt"
model, kind, classes, blob = tr.load_run_model(f0, MROOT)
n_par = sum(p.numel() for p in model.parameters())
n_buf = sum(b.numel() for b in model.buffers())
res["params"] = n_par
res["buffers"] = n_buf
res["fp32_MB"] = round(4 * (n_par + n_buf) / 2**20, 2)
res["fp16_file_MB"] = round(f0.stat().st_size / 2**20, 2)
res["pretrain_ckpt_MB"] = round((R / "kaggle_wania1_rumooz-m6-joint/m6_joint_stgcn_pretrain/joint_stgcn/joint_stgcn.ckpt").stat().st_size / 2**20, 2)
try:
    from torch.utils.flop_counter import FlopCounterMode

    fl = {}
    for T in (25, 50, 100):
        with FlopCounterMode(display=False) as fc:
            model(torch.zeros(1, 2, T, 27))
        fl[T] = fc.get_total_flops()
    res["GFLOPs_per_clip"] = {f"T={T} frames ({T / 25:.0f} s at 25 fps)": round(v / 1e9, 3) for T, v in fl.items()}
except Exception as ex:  # noqa: BLE001
    res["GFLOPs_per_clip"] = f"flop counter failed: {ex}"
lat = {}
for th in (1, 4):
    torch.set_num_threads(th)
    for T in (50, 100):
        x = torch.randn(1, 2, T, 27)
        for _ in range(5):
            model(x)
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t0)
        lat[f"{th} thread(s), T={T}"] = round(1000 * float(np.median(ts)), 1)
res["cpu_latency_ms_median (this laptop, fp32 eager PyTorch)"] = lat
try:
    traced = torch.jit.trace(model, torch.randn(1, 2, 50, 27))
    a, b = traced(torch.randn(1, 2, 80, 27)), None
    res["torchscript_trace"] = "ok (traced at T=50 runs at T=80)"
except Exception as ex:  # noqa: BLE001
    res["torchscript_trace"] = f"failed: {ex}"
res["ops"] = sorted({type(m).__name__ for m in model.modules() if not list(m.children())})

# ---- 2 + 3. re-scoring and stress tests
pred_saved = {}
rows = []
for name, (d, cond) in MODELS.items():
    for sd in (0, 1, 2):
        stem = d / f"{cond}__shots-2__seed-{sd}"
        m, kind, classes, blob = tr.load_run_model(Path(f"{stem}__model.pt"), MROOT)
        assert blob["loader_cfg"]["missing_xy"] == [-3.78, -2.94] or tuple(blob["loader_cfg"]["missing_xy"]) == (-3.78, -2.94)
        saved = {"hfad": {r["word_id"]: r["top5_pred_word_ids"].split("|")[0] for r in rcsv(f"{stem}__pred.csv")},
                 "hassan": {r["word_id"]: r["top5_pred_word_ids"].split("|")[0] for r in rcsv(f"{stem}__hassan__pred.csv")}}
        for (test, var), xs in sets.items():
            lg = tr.predict(m, [x for _, x in xs], kind, torch.device("cpu"), "none", 64)
            pred = [classes[i] for i in lg.argmax(1).tolist()]
            words = [w for w, _ in xs]
            hit = np.array([p == w for p, w in zip(pred, words)], float)
            clean = np.array([w in set(SUB[test]["clean"]) for w in words])
            row = {"model": name, "seed": sd, "test": test, "variant": var, "top1_all": hit.mean(),
                   "top1_clean": hit[clean].mean()}
            if var == "25fps (as tested)":
                row["agree_with_saved_pred"] = float(np.mean([p == saved[test][w] for p, w in zip(pred, words)]))
            rows.append(row)
    print(f"done {name}", flush=True)

summary = {}
for r in rows:
    k = (r["model"], r["test"], r["variant"])
    summary.setdefault(k, []).append(r)
table = []
for (mname, test, var), rs in summary.items():
    table.append({"model": mname, "test": test, "variant": var,
                  "top1_all": round(100 * np.mean([r["top1_all"] for r in rs]), 1),
                  "top1_clean": round(100 * np.mean([r["top1_clean"] for r in rs]), 1),
                  "agree_with_saved": (round(100 * np.mean([r["agree_with_saved_pred"] for r in rs]), 1)
                                       if "agree_with_saved_pred" in rs[0] else "")})
res["stress"] = table
(OUT / "product_check.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
L = ["# J product-readiness checks (CPU, saved weights, no training)", "",
     "Generated by `product_check.py`. Models: 2-shot fine-tuned runs, seeds 0-2 (mean). Inputs: local landmark npz files "
     "through `rumooz_ml.dataset.prepare_clip` (the training loader).", "",
     f"- parameters {res['params']:,} (+{res['buffers']:,} buffer values); fp32 {res['fp32_MB']} MB; saved fp16 file {res['fp16_file_MB']} MB",
     f"- FLOPs per clip: {res['GFLOPs_per_clip']}",
     f"- CPU latency (median, eager PyTorch fp32, this laptop): {res['cpu_latency_ms_median (this laptop, fp32 eager PyTorch)']}",
     f"- TorchScript trace: {res['torchscript_trace']}; leaf ops: {', '.join(res['ops'])}",
     f"- Hassan 'as_used' trim reproduces the config cut for {res['trim_as_used_reproduces_config']} clips",
     f"- median frames at 25 fps: {res['median_frames']}", "",
     "| model | test | input variant | top-1 all | top-1 clean | % top-1 equal to saved pred.csv |", "|---|---|---|---|---|---|"]
for t in table:
    L.append(f"| {t['model']} | {t['test']} | {t['variant']} | {t['top1_all']} | {t['top1_clean']} | {t['agree_with_saved']} |")
(OUT / "product_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
