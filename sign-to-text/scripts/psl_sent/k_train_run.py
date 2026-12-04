r"""ONE stage-K run (PSL_SENTENCE_PLAN.md, Addendum 20.2, the PakSign baseline): arm K0 (from scratch) or K1 (the
encoder of the stage-D demo model D1_ALL_seed0_8N, a NEW output layer of 52 signs + blank), protocol and fold:
  R 0..4    random 80:20 split of that seed (train on its training part, test on its test part)
  S P1..P5  leave that signer out (train on the other four, test on all of that signer's clips)
  V 0       the pilot: R0's training part minus its validation quarter, tested on the validation quarter

    python -I scripts/psl_sent/k_train_run.py --arm K1 --protocol R --fold 3 --steps 3000 \
        --points <psl_sent_k_points_v1.npz> --splits configs/psl_sent/k_splits.json \
        --init-model <D1_ALL_seed0_8N model.pt> --out <runs>/K1_R_seed3_3000

As stage D (d_train_run.py; functions of b_train_run.py are imported, no earlier file is changed): model
model.SignCTC (6 layers, width 256), CTC loss (label = the one sign), AdamW lr 3e-4, weight decay 0.01, ramp-up over
5 % of the steps then cosine to zero over --steps (b_train_run.lr_factor with total = --steps: stage D's schedule
scaled to the length), gradient clipping 1.0, batch 32, float32, exactly --steps steps, no early stopping.
Examples: k_data.KComposer (arm D1's per-clip variation of the kind `single`) over the run's TRAINING clips only,
read through a guarded pack that raises for every test clip. Test clips are read only after training.
K1: every `encoder.*` tensor of the init model is loaded (strict: all of them, same shapes); the CTC output layer
(and the unused reconstruction head) are new, drawn after torch.manual_seed(seed). The init model's SHA-256 must be
that of D1_ALL_seed0_8N (D_MODEL_SHA256) unless --any-init-model (tests only).
Run seed (training draws and the new layer): R -> the split seed, S Pk -> k - 1, V -> 0 (a choice; --seed overrides).

Writes (as stage D): model.pt (state dict, tokens, settings, model arguments; right after training), loss_curve.csv,
decoded.jsonl (one line per TEST clip: id, signer, sign, ref, top1, top5, top5_scores, hyp = the plain best-path
reading, n_frames), settings.json, inputs.json, done.json; failed.json on a failure.
top1 / top5: the signs whose ONE-sign label has the highest CTC log-likelihood for the clip (k_data.one_sign_scores).
Exit codes: 0 done, 2 refused (inputs disagree, a missing input, a folder with other files), 3 technical failure,
4 a guard fired.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import b_train_run as B  # noqa: E402
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, pick_device, sha256, train  # noqa: E402
from rumooz_ml.psl_sent.b_data import BGuard, ForbiddenClipError, RefusedError, pack_columns  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.k_data import (PACK, SPLITS, KComposer, SplitError, check_splits, one_sign_scores,  # noqa: E402
                                       read_splits, split_parts, top_k_signs)
from rumooz_ml.psl_sent.model import SignCTC, greedy_decode, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

ARMS = ("K0", "K1")
PROTOCOLS = ("R", "S", "V")
D_MODEL = "results/kaggle_alifsayali_rumooz-psl-sent-d/psl_sent_d_runs/D1_ALL_seed0_8N/model.pt"
D_MODEL_SHA256 = "69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59"
SMOKE_KW = {"d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64}


def run_seed(protocol: str, fold: str) -> int:
    if protocol == "R":
        return int(fold)
    if protocol == "S":
        return int(str(fold).lstrip("P")) - 1
    return 0


def run_name(arm: str, protocol: str, fold: str, steps: int) -> str:
    if protocol == "R":
        return f"{arm}_R_seed{fold}_{steps}"
    if protocol == "S":
        return f"{arm}_S_{fold}_{steps}"
    return f"{arm}_V_{steps}"


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + [Path(__file__).resolve(), HERE / "b_train_run.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


# ------------------------------------------------------------------ models
def encoder_from(path: str | Path, n_signs: int, seed: int) -> tuple[SignCTC, dict]:
    """K1: a SignCTC with `n_signs` outputs (+ blank) whose encoder is the saved model's encoder (strict: every
    encoder tensor, same shapes) and whose output layer is NEW (drawn after torch.manual_seed(seed)). The saved file
    is a stage-D model.pt: keys model_kwargs, state_dict, tokens, settings."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    kw = {k: v for k, v in d["model_kwargs"].items() if k != "n_signs"}
    torch.manual_seed(seed)
    model = SignCTC(n_signs, **kw)
    sd = d["state_dict"]
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    if not enc:
        raise RefusedError(f"{path}: no encoder tensors in the state dict")
    model.encoder.load_state_dict(enc, strict=True)
    info = {"path": str(path), "sha256": sha256(Path(path)), "model_kwargs": d["model_kwargs"],
            "tokens": len(d["tokens"]), "name": (d.get("settings") or {}).get("name"),
            "encoder_tensors_loaded": len(enc), "not_loaded": sorted(k for k in sd if not k.startswith("encoder.")),
            "new_output_layer": [n_signs + 1, int(model.ctc_head.in_features)]}
    return model, info


def make_model(a, n_signs: int, seed: int) -> tuple[SignCTC, dict, dict]:
    """-> (model, model kwargs without n_signs, init info or None)."""
    if a.arm == "K1":
        model, info = encoder_from(a.init_model, n_signs, seed)
        kw = {k: v for k, v in info["model_kwargs"].items() if k != "n_signs"}
        return model, kw, info
    torch.manual_seed(seed)
    kw = dict(SMOKE_KW) if a.smoke_model else {}
    return SignCTC(n_signs, **kw), kw, None


# ------------------------------------------------------------------ inputs
def check_inputs(a) -> tuple[dict, list[str], list[str], dict, list[str]]:
    """-> (splits, training ids, test ids, pack columns, tokens). Raises RefusedError."""
    for p in (a.points, a.splits):
        if not Path(p).exists():
            raise RefusedError(f"{p} missing")
    sp = read_splits(a.splits)
    bad = check_splits(sp)
    if bad:
        raise RefusedError("the splits file breaks the rules: " + "; ".join(bad[:5]))
    try:
        train_ids, test_ids = split_parts(sp, a.protocol, a.fold)
    except SplitError as e:
        raise RefusedError(str(e)) from e
    cols = pack_columns(a.points)
    tokens = list(sp["tokens"])
    keys = [str(k) for k in cols["key"]]
    if set(keys) != set(sp["clips"]) or len(keys) != len(set(keys)):
        raise RefusedError("the pack's clips are not the splits file's clips")
    if list(cols["info"].get("tokens") or []) != tokens:
        raise RefusedError("the pack's sign list is not the splits file's")
    for k, lem, sg in zip(keys, cols["lemma"], cols["signer"]):
        c = sp["clips"][k]
        if str(lem) != c["token"] or str(sg) != c["signer"]:
            raise RefusedError(f"clip {k}: pack says {lem}/{sg}, splits say {c['token']}/{c['signer']}")
    if a.arm == "K1":
        if not a.init_model or not Path(a.init_model).exists():
            raise RefusedError(f"arm K1 needs --init-model (the stage-D model.pt); {a.init_model} missing")
        if not a.any_init_model and sha256(Path(a.init_model)) != D_MODEL_SHA256:
            raise RefusedError(f"{a.init_model} is not D1_ALL_seed0_8N's model.pt (SHA-256 differs)")
        if a.smoke_model:
            raise RefusedError("--smoke-model with K1: the architecture is the init model's")
    return sp, train_ids, test_ids, cols, tokens


def build(a, sp, train_ids, test_ids, tokens, seed):
    test = set(test_ids)
    pack = PointsPack(a.points, guard=BGuard(test, {k: "test clip of this run" for k in test}))
    by_tok = {}
    for k in train_ids:
        if k in test:
            raise ForbiddenClipError(f"{k} is in both parts")
        by_tok.setdefault(sp["clips"][k]["token"], []).append(prepare(pack.raw(k)))
    comp = KComposer(by_tok, tokens, a.max_len, seed, forbidden_keys=test)
    info = {"training_clips": len(train_ids), "test_clips": len(test_ids), "training_signs": len(by_tok),
            "training_signers": sorted({sp["clips"][k]["signer"] for k in train_ids}),
            "test_signers": sorted({sp["clips"][k]["signer"] for k in test_ids})}
    print("training data:", json.dumps(info), flush=True)
    return comp, info


# ------------------------------------------------------------------ decoding (unguarded pack, after training)
@torch.no_grad()
def answer(model, feats: np.ndarray, tokens: list[str], device) -> dict:
    x = torch.from_numpy(feats)[None].to(device)
    logits, ol = model(x, torch.tensor([len(feats)], device=device))
    logp = logits[0, :int(ol[0])].float().log_softmax(-1).cpu().numpy()
    sc = one_sign_scores(logp)
    top = top_k_signs(sc, 5)
    hyp = [tokens[i - 1] for i in greedy_decode(logits, ol)[0]]
    return {"top1": tokens[top[0]], "top5": [tokens[i] for i in top],
            "top5_scores": [round(float(sc[i]), 4) for i in top], "hyp": hyp}


@torch.no_grad()
def decode(model, points: str, sp: dict, test_ids: list[str], tokens: list[str], device) -> list[dict]:
    model.eval()
    pack = PointsPack(points)
    rows = []
    for k in test_ids:
        c = sp["clips"][k]
        feats = to_features(prepare(pack.raw(k)).seq)
        r = {"id": k, "signer": c["signer"], "sign": c["sign"], "ref": c["token"]}
        r.update(answer(model, feats, tokens, device))
        r["n_frames"] = int(len(feats))
        rows.append(r)
    return rows


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    sp, train_ids, test_ids, cols, tokens = check_inputs(a)
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in B.OWN_FILES]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    seed = run_seed(a.protocol, a.fold) if a.seed is None else a.seed
    comp, info = build(a, sp, train_ids, test_ids, tokens, seed)
    model, kw, init = make_model(a, len(tokens), seed)
    model = model.to(device)
    out.mkdir(parents=True)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, stats = [], {"redrawn_too_long": 0, "kinds": {}}
    t_train0 = time.time()
    d = train(model, loader, a.steps, device, False, curve, stats, a.log_every)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_train0
    del loader, comp
    name = a.name or out.name
    settings = {"stage": "K", "name": name, "arm": a.arm, "protocol": a.protocol, "fold": str(a.fold), "seed": seed,
                "steps": a.steps, "batch": a.batch, "max_len": a.max_len, "amp": False, "workers": a.workers,
                "smoke_model": bool(a.smoke_model), "lr": B.LR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "variation": "k_data.KComposer = arm D1 kind single (B_AUG always; Addendum 10 strong variation 0.5)",
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "tokens": tokens, "init": init, "data": info,
                "example_kinds": stats["kinds"], "redrawn_too_long": stats["redrawn_too_long"],
                "train_seconds": round(t_train, 1), "steps_per_second": round(a.steps / max(t_train, 1e-9), 3)}
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    rows = decode(model, a.points, sp, test_ids, tokens, device)
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows)
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    inputs = {"points": {"path": str(a.points), "sha256": sha256(Path(a.points))},
              "splits": {"path": str(a.splits), "sha256": sha256(Path(a.splits))},
              "init_model": {"path": str(a.init_model), "sha256": init["sha256"]} if init else None,
              "code": code_hashes()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s "
          f"({settings['steps_per_second']} steps/s); decoded {len(rows)} test clips; kinds {stats['kinds']}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--protocol", choices=list(PROTOCOLS), required=True)
    ap.add_argument("--fold", default="0", help="R: split seed 0..4; S: held-out signer P1..P5; V: 0")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: R seed s -> s, S Pk -> k - 1, V -> 0")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--points", default=str(ROOT / PACK))
    ap.add_argument("--splits", default=str(ROOT / SPLITS))
    ap.add_argument("--init-model", default=str(ROOT / D_MODEL), help="K1: the stage-D model.pt (D1_ALL_seed0_8N)")
    ap.add_argument("--any-init-model", action="store_true", help="TESTS ONLY: skip the init model's SHA-256 check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke-model", action="store_true", help="K0 REHEARSAL / TESTS ONLY: 2 layers of width 32")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.protocol == "V":
        a.fold = "0"
    try:
        return run(a)
    except RefusedError as e:
        print(f"REFUSED: {e}", flush=True)
        return 2
    except ForbiddenClipError as e:
        _failed(a.out, e, True)
        print(f"GUARD STOPPED THE RUN: {e!r}", flush=True)
        return 4
    except Exception as e:  # noqa: BLE001
        _failed(a.out, e, False)
        print(f"TECHNICAL FAILURE: {e!r}", flush=True)
        return 3


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
