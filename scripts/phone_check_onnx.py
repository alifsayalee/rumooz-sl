r"""Check the exported ONNX model with onnxruntime, and time it on this computer.
Needs only numpy and onnxruntime (.venv-export); no torch, no rumooz_ml. Guide: docs/ml/phone_export.md.

Checks:
  1. test_vectors.json: the plain-Python app steps (scripts/phone_reference.py) turn `frames75` into `points27`,
     and the model turns `points27` into the stored logits and the stored top 3.
  2. parity_100.npz: all 100 clips of the export run: onnxruntime logits against the PyTorch wrapper's logits.
  3. The model accepts clips of any length (1 frame to 300 frames) and clips where every point is missing.
  4. Time for one clip of 25, 50, 75 and 100 frames on ONE CPU thread of this computer (not a phone).

usage: .venv-export\Scripts\python -I scripts\phone_check_onnx.py --dir models\phone\rumooz_j_v0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phone_reference as ref  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(d / "rumooz_j.onnx"), so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print("input", inp.name, inp.shape, inp.type, "| outputs", [(o.name, o.shape) for o in sess.get_outputs()])
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    res = {"onnxruntime": ort.__version__, "numpy": np.__version__}

    # 1. test vectors
    vec = json.loads((d / "test_vectors.json").read_text(encoding="utf-8"))["vectors"]
    worst_p = worst_l = 0.0
    top_ok = 0
    for v in vec:
        frames = [[None if p is None else (p[0], p[1]) for p in fr] for fr in v["frames75"]]
        rows = ref.prepare(frames, v["times_s"], v["width"], v["height"])
        got = np.asarray(ref.to_flat_float32(rows), np.float32).reshape(1, len(rows), 27, 2)
        want = np.asarray([[[np.nan, np.nan] if p is None else p for p in row] for row in v["points27"]], np.float32)
        assert got.shape[1:] == (len(v["points27"]), 27, 2), (got.shape, want.shape)
        assert np.array_equal(np.isnan(got[0]), np.isnan(want)), v["name"]
        worst_p = max(worst_p, float(np.nanmax(np.abs(got[0] - want))))
        logits, probs = sess.run(None, {"points": got})
        worst_l = max(worst_l, float(np.abs(logits[0] - np.asarray(v["logits"], np.float32)).max()))
        top = [labels[j]["word_id"] for j in np.argsort(-probs[0])[:3]]
        top_ok += int(top == [t["word_id"] for t in v["top3"]])
    res["vectors"] = {"n": len(vec), "max_abs_point_diff": worst_p, "max_abs_logit_diff": worst_l,
                      "same_top3": f"{top_ok} of {len(vec)}"}

    # 2. all 100 clips
    z = np.load(d / "parity_100.npz", allow_pickle=False)
    lengths, inputs, want = z["lengths"], z["inputs"], z["logits"]
    worst = 0.0
    same = 0
    s = 0
    for i, n in enumerate(lengths):
        x = inputs[s:s + n][None]
        s += n
        logits, _ = sess.run(None, {"points": x})
        worst = max(worst, float(np.abs(logits[0] - want[i]).max()))
        same += int(int(logits[0].argmax()) == int(want[i].argmax()))
    res["parity_100"] = {"clips": int(len(lengths)), "max_abs_logit_diff": worst,
                         "same_first_guess": f"{same} of {len(lengths)}"}

    # 3. odd inputs
    rng = np.random.default_rng(0)
    odd = {}
    for t in (1, 2, 9, 300):
        x = rng.normal(0.5, 0.1, (1, t, 27, 2)).astype(np.float32)
        logits, probs = sess.run(None, {"points": x})
        odd[f"{t}_frames"] = bool(np.isfinite(logits).all() and abs(float(probs.sum()) - 1) < 1e-4)
    x = np.full((1, 40, 27, 2), np.nan, np.float32)
    logits, probs = sess.run(None, {"points": x})
    odd["all_points_missing"] = bool(np.isfinite(logits).all())
    res["odd_inputs_give_finite_output"] = odd

    # 4. time on this computer, one thread
    timing = {}
    for t in (25, 50, 75, 100):
        x = inputs[:t][None] if len(inputs) >= t else rng.normal(0.5, 0.1, (1, t, 27, 2)).astype(np.float32)
        for _ in range(10):
            sess.run(None, {"points": x})
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            sess.run(None, {"points": x})
            ts.append((time.perf_counter() - t0) * 1000)
        timing[f"{t}_frames_ms_median"] = round(float(np.median(ts)), 2)
        timing[f"{t}_frames_ms_p95"] = round(float(np.quantile(ts, 0.95)), 2)
    res["time_one_cpu_thread_this_pc"] = timing

    print(json.dumps(res, indent=1))
    (d / "onnx_check.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    assert worst_p < 1e-6 and worst_l < 1e-3 and top_ok == len(vec), "test vectors do not match"
    assert worst < 1e-3 and same == len(lengths), "parity on the 100 clips failed"
    assert all(odd.values()), "an odd input gave a non-finite output"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
