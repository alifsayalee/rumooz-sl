r"""ONE stage-L run (PSL_SENTENCE_PLAN.md, Addendum 29.4) on the frozen stage-K data and code, or (--decode-k-model) the
decode-only mode that writes all 52 one-sign scores of a saved stage-K model for its fold's test clips.

    python -I scripts/psl_sent/l_train_run.py --variant L3 --arm K1 --protocol S --fold P2 --steps 3000 \
        --points <psl_sent_k_points_v1.npz> --splits configs/psl_sent/k_splits.json \
        --init-model <D1_ALL_seed0_8N model.pt> --out <runs>/L3_K1_S_P2_3000

    python -I scripts/psl_sent/l_train_run.py --decode-k-model <psl_sent_k_runs>/K0_S_P1_3000/model.pt \
        --protocol S --fold P1 --decode-out results/psl_sent/stage_l/k0_base_scores/P1.jsonl \
        [--k-decoded <psl_sent_k_runs>/K0_S_P1_3000/decoded.jsonl]

Everything as k_train_run.py (its functions are imported: check_inputs, encoder_from, the training loop of
b_train_run, the guarded pack): model SignCTC, CTC loss, AdamW 3e-4, ramp-up 5 % then cosine, clipping 1.0, batch 32,
exactly --steps steps. What changes is only what l_data.VARIANTS says for the variant (the training plan, the pipeline,
the variation, the seed offset). Training clips are read ONLY through a PointsPack guarded by BGuard(forbidden), where
forbidden = the run's test clips (L5: also every clip of the 10 unknown signs); test clips are read only after
training, through an unguarded pack, with the same pipeline (no variation).

Writes: loss_curve.csv, decoded.jsonl (one line per TEST clip: id, signer, sign, ref, top1, top5, top5_scores, hyp,
n_frames, top_score, scores = all one-sign log-scores in the order of settings.json "tokens"; L5 also group and
ref_out), settings.json, inputs.json, done.json; failed.json on a failure. model.pt only with --save-model (the grid
decides on retries from done.json).
Exit codes: 0 done, 2 refused, 3 technical failure, 4 a guard fired.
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
import k_train_run as K  # noqa: E402
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, pick_device, sha256, train  # noqa: E402
from rumooz_ml.psl_sent.b_data import BGuard, ForbiddenClipError, RefusedError  # noqa: E402
from rumooz_ml.psl_sent.k_data import PACK, SPLITS, check_splits, one_sign_scores, read_splits, split_parts  # noqa: E402
from rumooz_ml.psl_sent.k_data import top_k_signs  # noqa: E402
from rumooz_ml.psl_sent.l_data import (OTHER, VARIANTS, LComposer, LPipeline, check_spec, pipeline_of,  # noqa: E402
                                       run_seed, training_plan, variation_of)
from rumooz_ml.psl_sent.model import SignCTC, greedy_decode, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

D_MODEL = K.D_MODEL


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + sorted(HERE.glob("l_*.py")) + \
        [HERE / "k_train_run.py", HERE / "b_train_run.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


# ------------------------------------------------------------------ training data (guarded)
def load_training(points: str, sp: dict, plan: dict, pipe: LPipeline, variation: str, max_len: int, seed: int):
    """-> (LComposer, info). Every training clip is read through a pack guarded by BGuard(plan['forbidden'])."""
    forb = plan["forbidden"]
    pack = PointsPack(points, guard=BGuard(forb, {k: "test clip or unknown sign of this run" for k in forb}))
    by_tok: dict[str, list] = {}
    for k in plan["train_ids"]:
        by_tok.setdefault(plan["target"][k], []).append(prepare(pack.raw(k)))
    comp = LComposer(by_tok, plan["out_tokens"], max_len, seed, forbidden_keys=forb, pipeline=pipe,
                     variation=variation)
    clips = sp["clips"]
    info = {"training_clips": len(plan["train_ids"]), "test_clips": len(plan["test_ids"]),
            "training_outputs": len(by_tok), "n_outputs": len(plan["out_tokens"]), "forbidden_clips": len(forb),
            "training_signers": sorted({clips[k]["signer"] for k in plan["train_ids"]}),
            "test_signers": sorted({clips[k]["signer"] for k in plan["test_ids"]}),
            "training_clips_per_output_min_max": [min(len(v) for v in by_tok.values()),
                                                  max(len(v) for v in by_tok.values())]}
    print("training data:", json.dumps(info), flush=True)
    return comp, info


def make_model(a, n_out: int, seed: int, pipe: LPipeline):
    """-> (model, kwargs without n_signs and in_dim, init info or None). K1 = stage K's encoder_from (new layer)."""
    if a.arm == "K1":
        if pipe.in_dim != 191:
            raise RefusedError("arm K1 needs the 191-number input of the stage-D encoder")
        model, info = K.encoder_from(a.init_model, n_out, seed)
        return model, {k: v for k, v in info["model_kwargs"].items() if k != "n_signs"}, info
    torch.manual_seed(seed)
    kw = dict(K.SMOKE_KW) if a.smoke_model else {}
    return SignCTC(n_out, in_dim=pipe.in_dim, **kw), kw, None


# ------------------------------------------------------------------ decoding (unguarded pack, after training)
@torch.no_grad()
def answer(model, feats: np.ndarray, tokens: list[str], device) -> dict:
    x = torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)
    logits, ol = model(x, torch.tensor([len(feats)], device=device))
    logp = logits[0, :int(ol[0])].float().log_softmax(-1).cpu().numpy()
    sc = one_sign_scores(logp)
    top = top_k_signs(sc, 5)
    hyp = [tokens[i - 1] for i in greedy_decode(logits, ol)[0]]
    return {"top1": tokens[top[0]], "top5": [tokens[i] for i in top],
            "top5_scores": [round(float(sc[i]), 4) for i in top], "hyp": hyp,
            "top_score": round(float(sc[top[0]]), 6), "scores": [round(float(v), 6) for v in sc]}


@torch.no_grad()
def decode(model, points: str, sp: dict, test_ids: list[str], tokens: list[str], device, pipe: LPipeline,
           plan: dict | None = None) -> list[dict]:
    model.eval()
    pack = PointsPack(points)
    rows = []
    for k in test_ids:
        c = sp["clips"][k]
        feats = pipe.test_features(prepare(pack.raw(k)).seq)
        r = {"id": k, "signer": c["signer"], "sign": c["sign"], "ref": c["token"]}
        if plan is not None and plan.get("l5_sets"):
            r["group"] = plan["group"][k]
            r["ref_out"] = plan_ref_out(plan, c["token"])
        r.update(answer(model, feats, tokens, device))
        r["n_frames"] = int(len(feats))
        rows.append(r)
    return rows


def plan_ref_out(plan: dict, token: str):
    """L5: the output a test clip should get (None for an unknown sign)."""
    outs = plan["out_tokens"]
    if token in outs:
        return token
    if OTHER in outs and token in plan["l5_sets"]["O"]:
        return OTHER
    return None


# ------------------------------------------------------------------ decode-only: a saved stage-K model, all scores
def decode_k(a) -> int:
    """All one-sign scores of a saved stage-K model.pt for the test clips of its fold (stage K's pipeline: the
    prepared clip as it is). Refuses a model whose settings name another protocol / fold or other tokens."""
    for p in (a.points, a.splits, a.decode_k_model):
        if not Path(p).exists():
            raise RefusedError(f"{p} missing")
    sp = read_splits(a.splits)
    bad = check_splits(sp)
    if bad:
        raise RefusedError("the splits file breaks the rules: " + "; ".join(bad[:5]))
    d = torch.load(a.decode_k_model, map_location="cpu", weights_only=True)
    st = d.get("settings") or {}
    if st.get("stage") != "K" or st.get("protocol") != a.protocol or str(st.get("fold")) != str(a.fold):
        raise RefusedError(f"{a.decode_k_model}: settings say stage {st.get('stage')} {st.get('protocol')} "
                           f"{st.get('fold')}, asked for K {a.protocol} {a.fold}")
    tokens = list(d["tokens"])
    if tokens != list(sp["tokens"]):
        raise RefusedError("the model's tokens are not the splits file's")
    kw = {k: v for k, v in d["model_kwargs"].items() if k != "n_signs"}
    model = SignCTC(len(tokens), **kw)
    model.load_state_dict(d["state_dict"], strict=True)
    device = pick_device(a.device)
    model = model.to(device)
    _, test_ids = split_parts(sp, a.protocol, a.fold)
    t0 = time.time()
    rows = decode(model, a.points, sp, test_ids, tokens, device, LPipeline())
    out = Path(a.decode_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {"kind": "stage-K model, all one-sign scores of its fold's test clips (l_train_run.py --decode-k-model)",
            "model": str(a.decode_k_model), "model_sha256": sha256(Path(a.decode_k_model)), "arm": st.get("arm"),
            "protocol": a.protocol, "fold": str(a.fold), "steps": st.get("steps"), "tokens": tokens,
            "n_clips": len(rows), "device": str(device), "seconds": round(time.time() - t0, 1),
            "points_sha256": sha256(Path(a.points)), "splits_sha256": sha256(Path(a.splits))}
    if a.k_decoded:
        kd = {}
        with open(a.k_decoded, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    kd[r["id"]] = r
        agree = sum(1 for r in rows if r["id"] in kd and kd[r["id"]]["top1"] == r["top1"])
        top5_same = sum(1 for r in rows if r["id"] in kd and kd[r["id"]]["top5"] == r["top5"])
        diffs = [abs(x - y) for r in rows if r["id"] in kd for x, y in zip(r["top5_scores"], kd[r["id"]]["top5_scores"])]
        meta["check_against_stage_k_decoded"] = {
            "file": str(a.k_decoded), "clips_in_both": sum(1 for r in rows if r["id"] in kd), "clips_here": len(rows),
            "clips_there": len(kd), "top1_agree": agree, "top5_lists_identical": top5_same,
            "max_abs_diff_top5_scores": round(max(diffs), 6) if diffs else None}
        print(f"check against {a.k_decoded}: top-1 agrees on {agree} of {len(rows)} clips; top-5 lists identical on "
              f"{top5_same}; largest top-5 score difference {meta['check_against_stage_k_decoded']['max_abs_diff_top5_scores']}",
              flush=True)
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"decoded {len(rows)} test clips of {a.protocol} {a.fold} in {meta['seconds']} s -> {out}", flush=True)
    return 0


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    try:
        check_spec(a.variant, a.arm, a.protocol, a.fold)
    except ValueError as e:
        raise RefusedError(str(e)) from e
    sp, _, _, _, _ = K.check_inputs(a)          # stage K's checks: splits rules, pack = splits, K1 init model
    plan = training_plan(a.variant, sp, a.protocol, a.fold)
    pipe, variation = pipeline_of(a.variant), variation_of(a.variant)
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in B.OWN_FILES | {"done.json"}]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    seed = run_seed(a.variant, a.protocol, a.fold) if a.seed is None else a.seed
    comp, info = load_training(a.points, sp, plan, pipe, variation, a.max_len, seed)
    tokens = plan["out_tokens"]
    model, kw, init = make_model(a, len(tokens), seed, pipe)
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
    settings = {"stage": "L", "name": name, "variant": a.variant, "arm": a.arm, "protocol": a.protocol,
                "fold": str(a.fold), "seed": seed, "spec": VARIANTS[a.variant], "pipeline": pipe.describe(),
                "variation": variation, "steps": a.steps, "batch": a.batch, "max_len": a.max_len, "amp": False,
                "workers": a.workers, "smoke_model": bool(a.smoke_model), "lr": B.LR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "tokens": tokens, "init": init, "data": info,
                "l5_sets": plan["l5_sets"], "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "steps_per_second": round(a.steps / max(t_train, 1e-9), 3), "model_saved": bool(a.save_model)}
    if a.save_model:
        torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                    "model_kwargs": {"n_signs": len(tokens), "in_dim": pipe.in_dim, **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    rows = decode(model, a.points, sp, plan["test_ids"], tokens, device, pipe, plan)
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
    ap.add_argument("--variant", choices=sorted(VARIANTS))
    ap.add_argument("--arm", choices=list(K.ARMS))
    ap.add_argument("--protocol", choices=["R", "S"], required=True)
    ap.add_argument("--fold", required=True, help="R: split seed; S: held-out signer P1..P5")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=None, help="default: stage K's seed of the fold + the variant's offset")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--points", default=str(ROOT / PACK))
    ap.add_argument("--splits", default=str(ROOT / SPLITS))
    ap.add_argument("--init-model", default=str(ROOT / D_MODEL), help="K1: the stage-D model.pt (D1_ALL_seed0_8N)")
    ap.add_argument("--any-init-model", action="store_true", help="TESTS ONLY: skip the init model's SHA-256 check")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke-model", action="store_true", help="K0 REHEARSAL / TESTS ONLY: 2 layers of width 32")
    ap.add_argument("--save-model", action="store_true", help="also write model.pt (not needed by the grid)")
    ap.add_argument("--decode-k-model", default=None, help="decode-only: a stage-K model.pt")
    ap.add_argument("--decode-out", default=None, help="decode-only: the .jsonl to write")
    ap.add_argument("--k-decoded", default=None, help="decode-only: stage K's decoded.jsonl, to compare top-1")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.decode_k_model:
        if not a.decode_out:
            ap.error("--decode-k-model needs --decode-out")
        try:
            return decode_k(a)
        except RefusedError as e:
            print(f"REFUSED: {e}", flush=True)
            return 2
    if not (a.variant and a.arm and a.out):
        ap.error("a training run needs --variant, --arm and --out")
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
