r"""ONE stage-V run (PSL_SENTENCE_PLAN.md, Addendum 35) on the frozen stage-K / stage-L / stage-W code.

    the word model (W34, as stage W's W.1 run "curve", arm c1):
    python -I scripts/psl_sent/v_train_run.py --setting w34 --variant FG1 --n 26 --order-seed 0 --steps 3000 \
        --extra <psl_sent_d_extra_v1.npz> --c1-model <C1_ALL_seed0 model.pt> --save-model --out <runs>/V1_FG1_n26_o0_3000
    PakSign from the PSL model (stage K's arm K1, protocol S):
    python -I scripts/psl_sent/v_train_run.py --setting paksign --variant G2 --fold P3 --steps 3000 \
        --k-points <psl_sent_k_points_v1.npz> --d-model <D1_ALL_seed0_8N model.pt> --out <runs>/V2_G2_K1_S_P3_3000

What a variant changes is only what v_data.VARIANTS says: the stage-L pipeline (l_data.LPipeline: gap filling before
the training variation, a group of points hidden after it; the same for the test clips) and the seed offset. Everything
else is the run it repeats:
  w34      = w_train_run.py --exp curve --arm c1 --n N --order-seed O: w_train_run.curve_inputs (stage D's input checks,
             w_curve.json rebuilt and compared, the C1_ALL_seed0 SHA-256), every W34 clip of the run's n signers read
             through a PointsPack guarded by every OTHER key of the extra pack, the persons check of curve_training,
             k_train_run.encoder_from (C1's encoder, a new output layer for the 81 words), the 853 test clips read after
             training through an unguarded pack. The composer is l_data.LComposer with the variant's pipeline (variant B:
             LPipeline() and variation 'k', which gives exactly KComposer's examples); seed = order seed + offset.
  paksign  = stage K's arm K1 on protocol S fold Pk: k_train_run.check_inputs (splits rules, pack = splits, the
             D1_ALL_seed0_8N SHA-256), v_data.paksign_plan, l_train_run.load_training (PointsPack guarded by
             BGuard(test clips of the fold), LComposer), encoder_from, l_train_run.decode (the variant's pipeline on the
             test clips); seed = k - 1 + offset.
Training: b_train_run.train (SignCTC, CTC loss, AdamW 3e-4, ramp-up 5 % then cosine, clipping 1.0, batch 32, float32,
exactly --steps steps).

Writes: loss_curve.csv, decoded.jsonl (one line per TEST clip; all one-sign scores in the order of settings.json
"tokens"), settings.json (with the variant and the pipeline), inputs.json (input and code hashes), done.json;
failed.json on a failure; model.pt only with --save-model (the grid gives it to the w34 n = 26 runs).
Exit codes: 0 done, 2 refused, 3 technical failure, 4 a guard fired.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import b_train_run as B  # noqa: E402
import k_train_run as K  # noqa: E402
import l_train_run as L  # noqa: E402
import w_train_run as WT  # noqa: E402
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, pick_device, sha256, train  # noqa: E402
from rumooz_ml.psl_sent.b_data import BGuard, ForbiddenClipError, RefusedError  # noqa: E402
from rumooz_ml.psl_sent.features import FEAT_DIM  # noqa: E402
from rumooz_ml.psl_sent.l_data import LComposer, LPipeline  # noqa: E402
from rumooz_ml.psl_sent.model import n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.v_data import (PAKSIGN_ARM, PLAN, SETTINGS, VARIANTS, W34_ARM, check_spec,  # noqa: E402
                                       describe, paksign_plan, pipeline_of, run_seed, variation_of)
from rumooz_ml.psl_sent.w_data import C1_MODEL, W_CURVE, curve_key  # noqa: E402

PACK_EXTRA = WT.PACK_EXTRA


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + sorted(HERE.glob("v_*.py")) + \
        [HERE / "w_train_run.py", HERE / "l_train_run.py", HERE / "k_train_run.py", HERE / "b_train_run.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


def make_composer(by_tok: dict, tokens: list, max_len: int, seed: int, forbidden, variant: str) -> LComposer:
    """The stage-V composer: l_data.LComposer with the variant's pipeline and stage K's variation."""
    return LComposer(by_tok, tokens, max_len, seed, forbidden_keys=forbidden, pipeline=pipeline_of(variant),
                     variation=variation_of(variant))


# ------------------------------------------------------------------ w34 (stage W's W.1 run, arm c1)
def w34_args(a) -> SimpleNamespace:
    """The arguments w_train_run.curve_inputs reads (arm c1: the C1_ALL_seed0 SHA-256 is checked there)."""
    return SimpleNamespace(extra=a.extra, signers=a.signers, words=a.words, curve_config=a.curve_config, arm=W34_ARM,
                           c1_model=a.c1_model, any_init_model=a.any_init_model, smoke_model=False, n=int(a.n),
                           order_seed=int(a.order_seed))


def w34_training(extra: str, plan: dict, seed: int, max_len: int, variant: str):
    """As w_train_run.curve_training, with the stage-V composer: every training clip read through a PointsPack guarded
    by plan['forbidden'] (every other key of the extra pack), then the persons check."""
    forb = plan["forbidden"]
    pack = PointsPack(extra, guard=BGuard(forb, {k: "not a W34 clip of this run's training signers" for k in forb}))
    by_tok: dict[str, list] = {}
    for k in plan["train_ids"]:
        by_tok.setdefault(plan["target"][k], []).append(prepare(pack.raw(k)))
    del pack
    comp = make_composer(by_tok, plan["out_tokens"], max_len, seed, forb, variant)
    persons = sorted({c.key.rsplit("/", 1)[-1].split("_sample")[0] for cl in comp.clips.values() for c in cl})
    if set(persons) - set(plan["signers"]):
        raise ForbiddenClipError(f"a training clip outside the run's signers: {sorted(set(persons) - set(plan['signers']))}")
    info = {"training_clips": len(plan["train_ids"]), "test_clips": len(plan["test_ids"]),
            "training_signers": plan["signers"], "training_persons_in_composer": persons,
            "training_words": len(by_tok), "n_outputs": len(plan["out_tokens"]), "forbidden_clips": len(forb),
            "tested_words_never_trained": sorted({plan["test_target"][k] for k in plan["test_ids"]
                                                  if plan["signer_count"][plan["test_target"][k]] == 0})}
    print("training data:", json.dumps({k: v for k, v in info.items() if k != "tested_words_never_trained"}), flush=True)
    return comp, info


@torch.no_grad()
def w34_decode(model, extra: str, plan: dict, tokens: list, device, pipe: LPipeline) -> list[dict]:
    """As w_train_run.curve_decode, with the variant's pipeline on the test clip (unguarded pack, after training)."""
    model.eval()
    pack = PointsPack(extra)
    rows = []
    for k in plan["test_ids"]:
        raw = pack.raw(k)
        feats = pipe.test_features(prepare(raw).seq)
        w = plan["test_target"][k]
        r = {"id": k, "signer": raw.signer, "person": plan["test_person"][k], "ref": w, "word": w,
             "n_train_signers": int(plan["signer_count"][w])}
        r.update(L.answer(model, feats, tokens, device))
        r["n_frames"] = int(len(feats))
        rows.append(r)
    return rows


# ------------------------------------------------------------------ paksign (stage K's arm K1, protocol S)
def paksign_args(a) -> SimpleNamespace:
    """The arguments k_train_run.check_inputs reads (arm K1: the D1_ALL_seed0_8N SHA-256 is checked there)."""
    return SimpleNamespace(points=a.k_points, splits=a.k_splits, protocol="S", fold=str(a.fold), arm=PAKSIGN_ARM,
                           init_model=a.d_model, any_init_model=a.any_init_model, smoke_model=False)


# ------------------------------------------------------------------ the run
def spec_ab(a) -> tuple[str, str]:
    return (str(a.n), str(a.order_seed)) if a.setting == "w34" else ("S", str(a.fold))


def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    x, y = spec_ab(a)
    try:
        check_spec(a.setting, a.variant, x, y)
    except (ValueError, TypeError) as e:
        raise RefusedError(str(e)) from e
    pipe, variation = pipeline_of(a.variant), variation_of(a.variant)
    if pipe.in_dim != FEAT_DIM:
        raise RefusedError(f"stage V keeps the {FEAT_DIM}-number input of the start models, not {pipe.in_dim}")
    if a.setting == "w34":
        wa = w34_args(a)
        _, _, _, plan = WT.curve_inputs(wa)     # stage D's checks, w_curve.json rebuilt, the C1 SHA-256
        init_path = a.c1_model
    else:
        ka = paksign_args(a)
        sp, _, _, _, _ = K.check_inputs(ka)     # splits rules, pack = splits, the D1_ALL_seed0_8N SHA-256
        plan = paksign_plan(sp, str(a.fold))
        init_path = a.d_model
    seed = run_seed(a.setting, a.variant, x, y) if a.seed is None else a.seed
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in B.OWN_FILES | {"done.json"}]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    if a.setting == "w34":
        comp, info = w34_training(a.extra, plan, seed, a.max_len, a.variant)
    else:
        comp, info = L.load_training(a.k_points, sp, plan, pipe, variation, a.max_len, seed)
    tokens = plan["out_tokens"]
    model, init = K.encoder_from(init_path, len(tokens), seed)
    kw = {k: v for k, v in init["model_kwargs"].items() if k != "n_signs"}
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
    gc.collect()
    name = a.name or out.name
    settings = {"stage": "V", "plan": PLAN, "name": name, "setting": a.setting, "variant": a.variant,
                "arm": W34_ARM if a.setting == "w34" else PAKSIGN_ARM, "seed": seed, "spec": VARIANTS[a.variant],
                "variant_description": describe(a.variant), "pipeline": pipe.describe(), "variation": variation,
                "steps": a.steps, "batch": a.batch, "max_len": a.max_len, "amp": False, "workers": a.workers,
                "lr": B.LR, "weight_decay": B.WEIGHT_DECAY, "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "tokens": tokens, "init": init, "data": info,
                "example_kinds": stats["kinds"], "redrawn_too_long": stats["redrawn_too_long"],
                "train_seconds": round(t_train, 1), "steps_per_second": round(a.steps / max(t_train, 1e-9), 3),
                "model_saved": bool(a.save_model)}
    if a.setting == "w34":
        settings.update({"n": int(a.n), "order_seed": int(a.order_seed), "curve_key": curve_key(a.n, a.order_seed),
                         "training_signers": plan["signers"], "signer_count": plan["signer_count"]})
    else:
        settings.update({"protocol": "S", "fold": str(a.fold)})
    if a.save_model:
        torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                    "pipeline": pipe.describe(), "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    if a.setting == "w34":
        rows = w34_decode(model, a.extra, plan, tokens, device, pipe)
    else:
        rows = L.decode(model, a.k_points, sp, plan["test_ids"], tokens, device, pipe)
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows)
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    if a.setting == "w34":
        inputs = {"extra": {"path": str(a.extra), "sha256": sha256(Path(a.extra))},
                  "d_signers": {"path": str(a.signers), "sha256": sha256(Path(a.signers))},
                  "d_words": {"path": str(a.words), "sha256": sha256(Path(a.words))},
                  "curve_config": {"path": str(a.curve_config), "sha256": sha256(Path(a.curve_config))}}
    else:
        inputs = {"k_points": {"path": str(a.k_points), "sha256": sha256(Path(a.k_points))},
                  "k_splits": {"path": str(a.k_splits), "sha256": sha256(Path(a.k_splits))}}
    inputs["init_model"] = {"path": init["path"], "sha256": init["sha256"]}
    inputs["code"] = code_hashes()
    if a.save_model:
        inputs["model_pt_sha256"] = sha256(out / "model.pt")
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s "
          f"({settings['steps_per_second']} steps/s); decoded {len(rows)} test clips; kinds {stats['kinds']}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=list(SETTINGS), required=True)
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--n", type=int, default=None, help="w34: number of training signers (26 or 8)")
    ap.add_argument("--order-seed", type=int, default=None, help="w34: signer order seed (0, 1, 2)")
    ap.add_argument("--fold", default=None, help="paksign: held-out PakSign signer P1..P5")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=None,
                    help="default: w34 -> order seed + offset; paksign Pk -> k - 1 + offset")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--extra", default=str(ROOT / PACK_EXTRA), help="w34: the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--curve-config", default=str(ROOT / W_CURVE))
    ap.add_argument("--c1-model", default=str(ROOT / C1_MODEL), help="w34: C1_ALL_seed0's model.pt")
    ap.add_argument("--k-points", default=str(ROOT / K.PACK), help="paksign: the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / K.SPLITS))
    ap.add_argument("--d-model", default=str(ROOT / K.D_MODEL), help="paksign: D1_ALL_seed0_8N's model.pt")
    ap.add_argument("--any-init-model", action="store_true", help="TESTS ONLY: skip the init model's SHA-256 check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-model", action="store_true", help="also write model.pt (the grid: w34 n = 26 runs)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.setting == "w34" and (a.n is None or a.order_seed is None or a.fold is not None):
        ap.error("--setting w34 needs --n and --order-seed (and no --fold)")
    if a.setting == "paksign" and (a.fold is None or a.n is not None or a.order_seed is not None):
        ap.error("--setting paksign needs --fold (and no --n / --order-seed)")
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
