r"""Export a trained run model (<run>__model.pt) to ONNX for the phone app, and check the export against the
training pipeline. Guide for the app side: docs/ml/phone_export.md. No training, no new test-set use: the only
scores printed are a reproduction of numbers the run already recorded on HFAD-old.

What the exported model takes and gives:
  input  "points"  float32 [1, T, 27, 2]   the 27 points per frame at 25 fps, on the 16:9 canvas, NaN = missing
                                           (made by the app with the steps of scripts/phone_reference.py)
  output "logits"  float32 [1, K]          one score per word, in the order of labels.json
  output "probs"   float32 [1, K]          softmax of the logits

Inside the graph (so the app cannot get them wrong): missing -> 0, clip-level centring and scaling on the
shoulders (OpenHands CenterAndScaleNormalize), the fixed place for missing points (loader `missing_xy`), and the
ST-GCN. The graph convolution is written with MatMul instead of Einsum and the last pooling as a plain mean, so that
only common operators are used; phone_export checks that this changes nothing.

Checks done here (all on the 100 HFAD-old clips of the run's own test list):
  A. plain-Python app steps (phone_reference.py) == the numpy pipeline (rumooz_ml.dataset), point for point;
  B. the export wrapper == the training model fed by rumooz_ml.dataset.prepare_clip (largest logit difference);
  C. the wrapper's logits against the logits the Kaggle run saved (the saved weights are float16, so not equal);
  D. top-1 on those clips == the run JSON's recorded top1.
The ONNX file itself is checked by scripts/phone_check_onnx.py (onnxruntime, in its own environment).

usage:
  .venv\Scripts\python -I scripts\phone_export.py --run results\kaggle_alifsayali_rumooz-arm-ft\results\arm_grid\ctrl__shots-2__seed-0 --out models\phone\rumooz_j_v0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import phone_reference as ref  # noqa: E402

N_POINTS = 27
L_SH, R_SH = 3, 4                      # shoulders among the 27 points
VECTOR_WORDS = 6                       # clips written out in full as test vectors


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_wrapper(model, missing_xy):
    """The training model (encoder ST-GCN + FC decoder) wrapped for the phone. Returns an nn.Module."""
    import torch
    import torch.nn as nn

    enc, dec = model.encoder, model.decoder
    if dec.bn:
        raise ValueError("decoder with batch norm is not wired up")
    k_spatial, v, _ = enc.A.shape
    assert v == N_POINTS, v

    class PhoneModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.data_bn = enc.data_bn
            self.blocks = enc.st_gcn_networks
            self.classifier = dec.classifier
            imp = list(enc.edge_importance)
            # one fixed (K, V, V) matrix per block: A * edge importance
            for i in range(len(self.blocks)):
                a = (enc.A * imp[i]).detach().clone() if not isinstance(imp[i], int) else enc.A.detach().clone()
                self.register_buffer(f"adj{i}", a)
            self.register_buffer("missing", torch.tensor(missing_xy, dtype=torch.float32).view(1, 1, 1, 2))
            self.k = int(k_spatial)

        def normalise(self, points):
            """[1, T, 27, 2] with NaN -> [1, 2, T, 27], exactly prepare_clip's last two steps."""
            nan = torch.isnan(points)
            miss = nan.any(dim=-1, keepdim=True)                          # [1, T, 27, 1]
            x = torch.where(nan, torch.zeros_like(points), points)        # missing = 0 (OpenHands)
            p1, p2 = x[:, :, L_SH, :], x[:, :, R_SH, :]                    # [1, T, 2]
            centre = ((p1 + p2) / 2).mean(dim=1, keepdim=True)            # [1, 1, 2]
            dist = torch.sqrt(((p1 - p2) ** 2).sum(dim=-1)).mean(dim=1, keepdim=True)   # [1, 1]
            ok = dist > 0                                                  # upstream: "if scale is inf, do nothing"
            scale = torch.where(ok, 1.0 / torch.where(ok, dist, torch.ones_like(dist)), torch.ones_like(dist))
            centre = torch.where(ok.unsqueeze(-1), centre, torch.zeros_like(centre))
            x = (x - centre.unsqueeze(2)) * scale.view(1, 1, 1, 1)
            x = torch.where(miss, self.missing.expand_as(x), x)
            return x.permute(0, 3, 1, 2)

        def forward(self, points):
            x = self.normalise(points)                                     # [1, 2, T, 27]
            x = x.permute(0, 3, 1, 2).reshape(1, N_POINTS * 2, -1)          # NCTV -> N, V*C, T
            x = self.data_bn(x)
            x = x.reshape(1, N_POINTS, 2, -1).permute(0, 2, 3, 1)           # -> NCTV
            for i, block in enumerate(self.blocks):
                adj = getattr(self, f"adj{i}")
                res = block.residual(x)
                y = block.gcn.conv(x)                                      # [1, K*C, T, V]
                c = y.shape[1] // self.k
                y = y.reshape(1, self.k, c, -1, N_POINTS)
                z = torch.matmul(y[:, 0], adj[0])
                for j in range(1, self.k):
                    z = z + torch.matmul(y[:, j], adj[j])                  # = einsum("nkctv,kvw->nctw")
                x = block.relu(block.tcn(z) + res)
            feat = x.mean(dim=(2, 3))                                      # = avg_pool2d over all of T and V
            logits = self.classifier(feat)
            return logits, torch.softmax(logits, dim=-1)

    return PhoneModel().eval()


def clip_times(lm: np.ndarray, t_ms, fps: float) -> np.ndarray:
    """Frame times in seconds, as rumooz_ml.dataset.prepare_clip takes them."""
    if t_ms is not None and len(t_ms) == len(lm):
        return np.asarray(t_ms, np.float64) / 1000.0
    return np.arange(len(lm)) / float(fps)


def clip_rows(lm: np.ndarray, times: np.ndarray):
    """One whole clip -> (raw 75-point frames as lists with None, times in seconds as a list)."""
    xy = lm[:, :75, :2].astype(np.float64)
    frames = [[None if not np.isfinite(p[0]) else (float(p[0]), float(p[1])) for p in fr] for fr in xy]
    return frames, [float(t) for t in times]


def phone_like(lm: np.ndarray, seed: int):
    """A made-up phone recording from a real clip, to exercise the time resampling, the upright-frame canvas and
    missing hands: frame times near 30 fps with jitter, a 1080 x 1920 frame, the left hand lost for 5 frames and the
    right hand for 2. Only for arithmetic checks: the word the model then says means nothing."""
    rng = np.random.default_rng(seed)
    out = np.array(lm[:, :75], np.float32, copy=True)
    n = len(out)
    t_ms = np.cumsum(np.concatenate([[0.0], rng.uniform(26.0, 41.0, n - 1)]))
    a = int(rng.integers(3, max(4, n - 12)))
    out[a:a + 5, 33:54] = np.nan
    b = int(rng.integers(3, max(4, n - 6)))
    out[b:b + 2, 54:75] = np.nan
    return out, t_ms, 1080, 1920


def rows_to_array(rows: list) -> np.ndarray:
    return np.asarray(ref.to_flat_float32(rows), dtype=np.float32).reshape(1, len(rows), N_POINTS, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="path of a run without the suffix, e.g. .../ctrl__shots-2__seed-0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models-root", default=str(ROOT / "models" / "openhands"))
    ap.add_argument("--landmarks", default=str(ROOT / "data" / "landmarks"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--extra-points-check", default="hfad_rep/person255_front",
                    help="folder under --landmarks with clips of another frame rate / shape, for check A only")
    ap.add_argument("--onnx-site", default=str(ROOT / ".venv-export" / "Lib" / "site-packages"))
    a = ap.parse_args()

    import torch

    from rumooz_ml import dataset as ds
    from rumooz_ml import openhands_compat as oh
    from rumooz_ml import train as tr

    torch.set_num_threads(1)
    run = Path(a.run)
    run = run if run.is_absolute() else ROOT / run
    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    model_pt = run.with_name(run.name + "__model.pt")
    rec = json.loads(run.with_name(run.name + ".json").read_text(encoding="utf-8"))
    model, kind, classes, blob = tr.load_run_model(model_pt, models_root=Path(a.models_root))
    assert kind == "full", kind
    lc = dict(blob["loader_cfg"])
    assert lc["target_fps"] == ref.TARGET_FPS and float(lc["max_gap_s"]) == 0.0, lc
    assert abs(lc["canvas_aspect"] - ref.CANVAS_ASPECT) < 1e-6 and list(lc["xy_scale"]) == [1.0, 1.0], lc
    assert lc["vis_threshold"] is None and lc["missing_xy"] is not None, lc
    cfg = ds.LoaderConfig(target_fps=lc["target_fps"], max_gap_s=lc["max_gap_s"],
                          interp_parts=tuple(lc["interp_parts"]), canvas_aspect=lc["canvas_aspect"],
                          xy_scale=tuple(lc["xy_scale"]), vis_threshold=None, missing_xy=tuple(lc["missing_xy"]))
    assert list(oh.OPENHANDS_27) == ref.POINTS_27
    wrap = make_wrapper(model, tuple(lc["missing_xy"]))

    # the run's own main test list (HFAD-old), in the order of its saved logits
    with open(run.with_name(run.name + "__pred.csv"), newline="", encoding="utf-8") as f:
        pred_rows = list(csv.DictReader(f))
    saved = np.load(run.with_name(run.name + "__logits.npy"))
    assert saved.shape == (len(pred_rows), len(classes)), saved.shape
    cid = {c: i for i, c in enumerate(classes)}
    labels = {r["word_id"]: r["label"] for r in pred_rows}

    def app_points(lm, t_ms, fps, w, h, name):
        """Check A for one clip: plain-Python app steps against the numpy pipeline. -> (points, rows, frames, times,
        largest difference)."""
        times = clip_times(lm, t_ms, fps)
        xy = ds.to_canvas(np.array(lm[:, :75, :2], np.float32), w, h, cfg.canvas_aspect)
        xy = ds.resample_time(xy, times, cfg.target_fps)[:, oh.OPENHANDS_27]
        frames, tlist = clip_rows(lm, times)
        rows = ref.prepare(frames, tlist, w, h)
        pts = rows_to_array(rows)
        assert pts.shape[1] == xy.shape[0], (name, pts.shape, xy.shape)
        assert np.array_equal(np.isnan(pts[0]), np.isnan(xy)), f"missing pattern differs: {name}"
        return pts, rows, frames, tlist, float(np.nanmax(np.abs(pts[0] - xy)))

    def both_models(lm, t_ms, vis, fps, w, h, pts):
        """Check B for one clip: training model on prepare_clip's tensor against the wrapper on the app's points."""
        x_ref, _ = ds.prepare_clip(lm, fps, w, h, None, None, t_ms, vis, cfg)
        with torch.no_grad():
            logit_ref = model(x_ref[None]).float().numpy()[0]
            logit_w, prob_w = wrap(torch.from_numpy(pts))
        return logit_ref, logit_w.numpy()[0], prob_w.numpy()[0]

    def vector(name, word_id, label, w, h, tlist, frames, rows, logit_w, prob_w, note=""):
        top = np.argsort(-prob_w)[:3]
        return {"name": name, "note": note, "true_word_id": word_id, "true_label": label,
                "width": w, "height": h, "times_s": [float(t) for t in tlist],   # full precision: no rounding
                "frames75": [[None if p is None else [p[0], p[1]] for p in fr] for fr in frames],
                "points27": [[None if p is None else [float(np.float32(p[0])), float(np.float32(p[1]))]
                              for p in row] for row in rows],
                "logits": [float(v) for v in logit_w],
                "top3": [{"word_id": classes[j], "label": labels.get(classes[j], ""),
                          "prob": round(float(prob_w[j]), 5)} for j in top]}

    worst_pts = worst_wrap = worst_saved = 0.0
    n_top1 = n_agree_saved = 0
    lengths, vectors, all_inputs, all_logits, phone_vectors = [], [], [], [], []
    worst_pts_phone = worst_wrap_phone = 0.0
    for i, r in enumerate(pred_rows):
        d = ds.load_npz(Path(a.landmarks) / "hfad" / r["npz"])
        w, h, fps = ds.geometry(d["meta"], "hfad")
        pts, rows, frames, tlist, dp = app_points(d["lm"], d["t_ms"], fps, w, h, r["npz"])
        worst_pts = max(worst_pts, dp)
        logit_ref, logit_w, prob_w = both_models(d["lm"], d["t_ms"], d["vis"], fps, w, h, pts)
        worst_wrap = max(worst_wrap, float(np.abs(logit_w - logit_ref).max()))
        if i < 20:   # the same clip as a made-up phone recording (other frame times, upright frame, lost hands)
            lm2, t2, w2, h2 = phone_like(d["lm"], seed=i)
            pts2, rows2, frames2, tlist2, dp2 = app_points(lm2, t2, 30.0, w2, h2, r["npz"] + " phone-like")
            ref2, lw2, pw2 = both_models(lm2, t2, None, 30.0, w2, h2, pts2)
            worst_pts_phone = max(worst_pts_phone, dp2)
            worst_wrap_phone = max(worst_wrap_phone, float(np.abs(lw2 - ref2).max()))
            if i < VECTOR_WORDS // 2:
                phone_vectors.append(vector(r["npz"] + " (made-up phone timing)", r["word_id"], r["label"], w2, h2,
                                            tlist2, frames2, rows2, lw2, pw2,
                                            note="frame times near 30 fps with jitter, 1080x1920 frame, hands lost "
                                                 "for a few frames; arithmetic check only, the word means nothing"))
        worst_saved = max(worst_saved, float(np.abs(logit_w - saved[i]).max()))
        n_top1 += int(int(logit_w.argmax()) == cid[r["word_id"]])
        n_agree_saved += int(int(logit_w.argmax()) == int(saved[i].argmax()))
        lengths.append(pts.shape[1])
        all_inputs.append(pts[0])
        all_logits.append(logit_w)
        if i < VECTOR_WORDS:
            vectors.append(vector(r["npz"], r["word_id"], r["label"], w, h, tlist, frames, rows, logit_w, prob_w,
                                  note="real HFAD-old clip, 25 fps, 640x480"))
    vectors += phone_vectors

    # check A again on real clips that are NOT 25 fps and NOT 16:9 or 4:3 (points only, no model, nothing scored)
    extra = {"clips": 0, "max_abs_point_diff": 0.0, "folder": a.extra_points_check}
    xdir = Path(a.landmarks) / a.extra_points_check
    for p in (sorted(xdir.glob("*.npz"))[:40] if a.extra_points_check else []):
        d = ds.load_npz(p)
        w, h, fps = ds.geometry(d["meta"], "other")
        _, _, _, _, dp = app_points(d["lm"], d["t_ms"], fps, w, h, p.name)
        extra["clips"] += 1
        extra["max_abs_point_diff"] = max(extra["max_abs_point_diff"], dp)
        extra["frame"], extra["fps"] = [w, h], round(fps, 3)

    n = len(pred_rows)
    checks = {"clips": n,
              "A_app_steps_vs_numpy_pipeline_max_abs_point_diff": worst_pts,
              "B_wrapper_vs_training_model_max_abs_logit_diff": worst_wrap,
              "A_same_on_20_made_up_phone_recordings": worst_pts_phone,
              "B_same_on_20_made_up_phone_recordings": worst_wrap_phone,
              "A_same_on_real_clips_of_another_frame_rate_and_shape": extra,
              "C_wrapper_vs_logits_saved_by_the_kaggle_run_max_abs_diff": worst_saved,
              "C_same_first_guess_as_the_kaggle_run": f"{n_agree_saved} of {n}",
              "D_top1_here": n_top1 / n, "D_top1_recorded_in_run_json": rec["top1"],
              "frames_per_clip_min_median_max": [int(min(lengths)), float(np.median(lengths)), int(max(lengths))]}
    print(json.dumps(checks, indent=1))
    assert worst_pts < 1e-6 and worst_pts_phone < 1e-6 and extra["max_abs_point_diff"] < 1e-6, "check A failed"
    assert worst_wrap < 1e-3 and worst_wrap_phone < 1e-3, "check B failed"
    assert abs(n_top1 / n - rec["top1"]) < 1e-6, "check D failed"

    # ---- export (the TorchScript exporter; it needs the `onnx` package only to write the file) ----
    # The training environment (.venv) is left as it is: `onnx` lives in .venv-export and is added to the END of
    # the search path, so every package that .venv already has still comes from .venv.
    import importlib.util

    if importlib.util.find_spec("onnx") is None:
        site = Path(a.onnx_site)
        if not (site / "onnx").is_dir():
            raise SystemExit(f"the `onnx` package is not in {site}: see docs/ml/phone_export.md (set-up)")
        sys.path.append(str(site))
    onnx_path = out / "rumooz_j.onnx"
    example = torch.from_numpy(all_inputs[0][None])
    t0 = time.time()
    torch.onnx.export(wrap, (example,), str(onnx_path), input_names=["points"], output_names=["logits", "probs"],
                      dynamic_axes={"points": {1: "frames"}}, opset_version=a.opset, dynamo=False,
                      do_constant_folding=True)
    print(f"exported {onnx_path} ({onnx_path.stat().st_size} bytes) in {time.time() - t0:.1f} s")

    # ---- bundle ----
    with open(ROOT / "data" / "manifests" / "psl_dictionary_index.csv", newline="", encoding="utf-8") as f:
        idx = {r["word_id"]: r for r in csv.DictReader(f)}
    lab = [{"index": i, "word_id": c, "english": labels.get(c) or idx.get(c, {}).get("gloss", ""),
            "urdu": idx.get(c, {}).get("gloss_urdu", ""), "roman": idx.get(c, {}).get("gloss_roman", "")}
           for i, c in enumerate(classes)]
    (out / "labels.json").write_text(json.dumps(lab, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "test_vectors.json").write_text(json.dumps(
        {"note": "HFAD-old clips (CC BY 4.0), points only. frames75 = raw MediaPipe x, y (pose33|left21|right21), "
                 "null = not found. points27 = what the app must feed the model. logits/top3 = what must come out.",
         "vectors": vectors}) + "\n", encoding="utf-8")
    np.savez_compressed(out / "parity_100.npz", lengths=np.asarray(lengths, np.int32),
                        inputs=np.concatenate(all_inputs, axis=0), logits=np.stack(all_logits),
                        word_ids=np.asarray([r["word_id"] for r in pred_rows]))
    info = {"source_run": str(model_pt.relative_to(ROOT)).replace("\\", "/"), "source_run_sha256": sha256(model_pt),
            "run": {k: rec.get(k) for k in ("condition", "shots", "seed", "n_train", "git_commit", "data_hash")},
            "spec": blob["spec"], "loader_cfg": lc, "classes": len(classes),
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "onnx": {"file": onnx_path.name, "bytes": onnx_path.stat().st_size, "sha256": sha256(onnx_path),
                     "opset": a.opset, "exporter": "torch.onnx.export(dynamo=False)", "torch": torch.__version__},
            "input": {"name": "points", "shape": [1, "T", 27, 2], "dtype": "float32", "fps": ref.TARGET_FPS,
                      "missing": "NaN", "points_27_from_75": ref.POINTS_27},
            "outputs": ["logits [1, K]", "probs [1, K]"], "checks_torch": checks}
    (out / "export_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
