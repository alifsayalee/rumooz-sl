r"""ONE stage-W run (PSL_SENTENCE_PLAN.md, Addendum 31) on the frozen stage-K / stage-L / stage-D code.

    W.1 (the signer curve):
    python -I scripts/psl_sent/w_train_run.py --exp curve --arm c1 --n 4 --order-seed 1 --steps 3000 \
        --extra <psl_sent_d_extra_v1.npz> --c1-model <C1_ALL_seed0 model.pt> --out <runs>/W1_c1_n04_o1_3000
    W.2 (PakSign with the rest of our word data):
    python -I scripts/psl_sent/w_train_run.py --exp paksign_plus --arm K1 --fold P3 --steps 3000 \
        --points <psl_sent_b_points_v1.npz> --extra <psl_sent_d_extra_v1.npz> --k-points <psl_sent_k_points_v1.npz> \
        --d-model <D1_ALL_seed0_8N model.pt> --out <runs>/W2_K1plus_S_P3_3000

As stage K (k_train_run.py; its functions are imported): model SignCTC, CTC loss with the one sign as label, AdamW 3e-4,
ramp-up 5 % then cosine to zero over --steps, clipping 1.0, batch 32, float32, exactly --steps steps, no early stopping.
Arms: scratch (a new SignCTC, drawn after torch.manual_seed(seed)); c1 (the encoder of C1_ALL_seed0, a new output layer:
k_train_run.encoder_from, as stage K's arm K1 loads D1_ALL_seed0_8N); K1 (W.2: stage K's K1 exactly).
W.1: outputs = the 81 W34 words; training clips = every W34 clip of the run's n signers (w_data.curve_plan, the run must
  be in configs/psl_sent/w_curve.json, which is rebuilt from the inputs and compared), read through a PointsPack
  guarded by every OTHER key of the extra pack; examples = k_data.KComposer; seed = the order seed. Test = the 853
  clips of the 8 test signers, read after training through an unguarded pack.
W.2: stage K's K1 on protocol S fold Pk (k_train_run.check_inputs: splits, pack, the D1_ALL_seed0_8N SHA-256), the
  PakSign training clips through stage K's guard (the fold's test clips), the other-source clips (w_paksign_plus.json,
  rebuilt and compared) through guards that refuse every key not on the list; examples = w_data.WPlusComposer; seed =
  stage K's seed of the fold (k - 1). Test = stage K's test clips of the fold.

Writes: loss_curve.csv, decoded.jsonl (one line per TEST clip; all one-sign scores in the order of settings.json
"tokens"; W.1 also person, word and n_train_signers), settings.json, inputs.json, done.json; failed.json on a failure.
model.pt only with --save-model. Exit codes: 0 done, 2 refused, 3 technical failure, 4 a guard fired.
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
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, pick_device, sha256, train  # noqa: E402
from rumooz_ml.psl_sent.b_data import BGuard, ForbiddenClipError, RefusedError, pack_columns  # noqa: E402
from rumooz_ml.psl_sent.d_data import extra_forbidden  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.k_data import KComposer  # noqa: E402
from rumooz_ml.psl_sent.l_data import LPipeline  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.w_data import (C1_MODEL, C1_MODEL_SHA256, CURVE_ARMS, EXPS, PLUS_SHARE, W_CURVE,  # noqa: E402
                                       W_PLUS, WPlusComposer, check_plus_lists, check_spec, check_w34_inputs,
                                       curve_doc_from, curve_key, curve_plan, plus_clip_lists, plus_doc_from,
                                       plus_seed, read_json, same_doc)

PACK_B = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
PACK_EXTRA = "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + sorted(HERE.glob("w_*.py")) + \
        [HERE / "k_train_run.py", HERE / "l_train_run.py", HERE / "b_train_run.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


def _w34_checked(a):
    signers, rows, problems = check_w34_inputs(a.extra, a.signers, a.words)
    if problems:
        raise RefusedError("; ".join(problems))
    return signers, rows


# ------------------------------------------------------------------ W.1 inputs and data
def curve_inputs(a):
    """-> (signers, rows, doc, plan). Raises RefusedError."""
    signers, rows = _w34_checked(a)
    if not Path(a.curve_config).exists():
        raise RefusedError(f"{a.curve_config} missing")
    doc = read_json(a.curve_config)
    again = curve_doc_from(a.extra, a.signers, signers, rows)
    if not same_doc(doc, again):
        raise RefusedError(f"{a.curve_config} is not what w_data.curve_doc gives for these inputs (rebuild it)")
    if a.arm == "c1":
        if not a.c1_model or not Path(a.c1_model).exists():
            raise RefusedError(f"arm c1 needs --c1-model (C1_ALL_seed0's model.pt); {a.c1_model} missing")
        if not a.any_init_model and sha256(Path(a.c1_model)) != C1_MODEL_SHA256:
            raise RefusedError(f"{a.c1_model} is not C1_ALL_seed0's model.pt (SHA-256 differs)")
        if a.smoke_model:
            raise RefusedError("--smoke-model with c1: the architecture is the init model's")
    plan = curve_plan(doc, rows, a.n, a.order_seed)
    return signers, rows, doc, plan


def curve_training(a, plan, seed):
    forb = plan["forbidden"]
    pack = PointsPack(a.extra, guard=BGuard(forb, {k: "not a W34 clip of this run's training signers" for k in forb}))
    by_tok: dict[str, list] = {}
    for k in plan["train_ids"]:
        by_tok.setdefault(plan["target"][k], []).append(prepare(pack.raw(k)))
    del pack
    comp = KComposer(by_tok, plan["out_tokens"], a.max_len, seed, forbidden_keys=forb)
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
def curve_decode(model, a, plan, tokens, device) -> list[dict]:
    model.eval()
    pack = PointsPack(a.extra)
    rows = []
    for k in plan["test_ids"]:
        raw = pack.raw(k)
        feats = to_features(prepare(raw).seq)
        w = plan["test_target"][k]
        r = {"id": k, "signer": raw.signer, "person": plan["test_person"][k], "ref": w, "word": w,
             "n_train_signers": int(plan["signer_count"][w])}
        r.update(L.answer(model, feats, tokens, device))
        r["n_frames"] = int(len(feats))
        rows.append(r)
    return rows


# ------------------------------------------------------------------ W.2 inputs and data
def plus_inputs(a):
    """-> (stage-K splits, train ids, test ids, tokens, signers, doc). Raises RefusedError."""
    ka = SimpleNamespace(points=a.k_points, splits=a.k_splits, protocol="S", fold=a.fold, arm="K1",
                         init_model=a.d_model, any_init_model=a.any_init_model, smoke_model=False)
    sp, train_ids, test_ids, _, tokens = K.check_inputs(ka)
    signers, rows = _w34_checked(a)
    for p in (a.points, a.plus_config):
        if not Path(p).exists():
            raise RefusedError(f"{p} missing")
    doc = read_json(a.plus_config)
    again = plus_doc_from(a.points, a.extra, a.k_splits, signers, rows)
    if not same_doc(doc, again):
        raise RefusedError(f"{a.plus_config} is not what w_data.plus_doc gives for these inputs (rebuild it)")
    if list(doc["words"]) != list(tokens):
        raise RefusedError("w_paksign_plus.json's words are not the PakSign sign list")
    bad = check_plus_lists(doc, sp["clips"].keys(), signers["test"])
    if bad:
        raise RefusedError("w_paksign_plus.json: " + "; ".join(bad[:5]))
    return sp, train_ids, test_ids, tokens, signers, doc


def plus_training(a, sp, train_ids, test_ids, tokens, signers, doc, seed):
    test = set(test_ids)
    kpack = PointsPack(a.k_points, guard=BGuard(test, {k: "PakSign test clip of this run" for k in test}))
    by_tok: dict[str, list] = {}
    for k in train_ids:
        if k in test:
            raise ForbiddenClipError(f"{k} is in both parts")
        by_tok.setdefault(sp["clips"][k]["token"], []).append(prepare(kpack.raw(k)))
    del kpack
    lists = plus_clip_lists(doc)
    allowed_b = {k for lst in lists.values() for s, k in lst if s in ("dict", "hfad")}
    allowed_e = {k for lst in lists.values() for s, k in lst if s == "w34"}
    bkeys = [str(k) for k in pack_columns(a.points)["key"]]
    ecols = pack_columns(a.extra)
    ekeys = [str(k) for k in ecols["key"]]
    from rumooz_ml.psl_sent.w_data import w34_rows
    ewhy = extra_forbidden([{k: v for k, v in r.items() if k not in ("word", "person")} for r in w34_rows(ecols)],
                           signers)
    if allowed_e & set(ewhy):
        raise ForbiddenClipError(f"other-source W34 clips of test signers / WLPSL: {sorted(allowed_e & set(ewhy))[:3]}")
    forb_b = (set(bkeys) - allowed_b) | test
    forb_e = (set(ekeys) - allowed_e) | set(ewhy) | test
    other: dict[str, list] = {}
    loaded = {"dict": 0, "hfad": 0, "w34": 0}
    for path, forb, srcs in ((a.extra, forb_e, ("w34",)), (a.points, forb_b, ("dict", "hfad"))):
        pack = PointsPack(path, guard=BGuard(forb, {k: "not an other-source clip of W.2" for k in forb}))
        for t, lst in lists.items():
            for s, k in lst:
                if s in srcs:
                    other.setdefault(t, []).append((s, prepare(pack.raw(k))))
                    loaded[s] += 1
        del pack
        gc.collect()
    # keep the document's order within a word: dict, hfad, w34
    order = {t: {k: i for i, (_, k) in enumerate(lst)} for t, lst in lists.items()}
    other = {t: sorted(v, key=lambda sc: order[t][sc[1].key]) for t, v in other.items()}
    allk = [c.key for v in by_tok.values() for c in v] + [c.key for v in other.values() for _, c in v]
    if len(set(allk)) != len(allk):
        raise ForbiddenClipError("a clip key occurs twice among the training clips")
    comp = WPlusComposer(by_tok, tokens, a.max_len, seed, forbidden_keys=test | set(ewhy), other_by_token=other,
                         test_persons=signers["test"], share=PLUS_SHARE)
    clips = sp["clips"]
    info = {"training_clips": len(train_ids), "test_clips": len(test_ids), "training_signs": len(by_tok),
            "training_signers": sorted({clips[k]["signer"] for k in train_ids}),
            "test_signers": sorted({clips[k]["signer"] for k in test_ids}),
            "other_source_clips_loaded": dict(loaded, total=sum(loaded.values())),
            "words_with_other_clips": len(comp.other), "share": PLUS_SHARE}
    print("training data:", json.dumps(info), flush=True)
    return comp, info


# ------------------------------------------------------------------ models
def make_model(a, n_out: int, seed: int):
    """-> (model, kwargs without n_signs, init info or None)."""
    if a.arm in ("c1", "K1"):
        path = a.c1_model if a.arm == "c1" else a.d_model
        model, info = K.encoder_from(path, n_out, seed)
        return model, {k: v for k, v in info["model_kwargs"].items() if k != "n_signs"}, info
    torch.manual_seed(seed)
    kw = dict(K.SMOKE_KW) if a.smoke_model else {}
    return SignCTC(n_out, **kw), kw, None


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    try:
        if a.exp == "curve":
            check_spec("curve", a.arm, str(a.n), str(a.order_seed))
        else:
            check_spec("paksign_plus", a.arm, "S", str(a.fold))
    except (ValueError, TypeError) as e:
        raise RefusedError(str(e)) from e
    if a.exp == "curve":
        signers, rows, doc, plan = curve_inputs(a)
        seed = int(a.order_seed) if a.seed is None else a.seed
    else:
        sp, train_ids, test_ids, tokens, signers, doc = plus_inputs(a)
        seed = plus_seed(a.fold) if a.seed is None else a.seed
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in B.OWN_FILES | {"done.json"}]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    if a.exp == "curve":
        comp, info = curve_training(a, plan, seed)
        tokens = plan["out_tokens"]
    else:
        comp, info = plus_training(a, sp, train_ids, test_ids, tokens, signers, doc, seed)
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
    gc.collect()
    name = a.name or out.name
    kinds = stats["kinds"]
    settings = {"stage": "W", "name": name, "exp": a.exp, "arm": a.arm, "seed": seed, "steps": a.steps,
                "batch": a.batch, "max_len": a.max_len, "amp": False, "workers": a.workers,
                "smoke_model": bool(a.smoke_model), "lr": B.LR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "variation": "k_data.KComposer = arm D1 kind single (B_AUG always; Addendum 10 strong variation 0.5)",
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "tokens": tokens, "init": init, "data": info, "example_kinds": kinds,
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "steps_per_second": round(a.steps / max(t_train, 1e-9), 3), "model_saved": bool(a.save_model)}
    if a.exp == "curve":
        settings.update({"n": int(a.n), "order_seed": int(a.order_seed), "curve_key": curve_key(a.n, a.order_seed),
                         "training_signers": plan["signers"], "signer_count": plan["signer_count"]})
    else:
        n_other = sum(v for k, v in kinds.items() if not k.startswith("paksign:"))
        settings.update({"protocol": "S", "fold": str(a.fold), "share": PLUS_SHARE,
                         "other_source_examples": n_other, "examples": sum(kinds.values()),
                         "other_source_share_of_examples": n_other / max(1, sum(kinds.values()))})
    if a.save_model:
        torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                    "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    if a.exp == "curve":
        rows_out = curve_decode(model, a, plan, tokens, device)
    else:
        rows_out = L.decode(model, a.k_points, sp, test_ids, tokens, device, LPipeline())
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows_out)
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    inputs = {"extra": {"path": str(a.extra), "sha256": sha256(Path(a.extra))},
              "d_signers": {"path": str(a.signers), "sha256": sha256(Path(a.signers))},
              "d_words": {"path": str(a.words), "sha256": sha256(Path(a.words))},
              "init_model": {"path": init["path"], "sha256": init["sha256"]} if init else None,
              "code": code_hashes()}
    if a.exp == "curve":
        inputs["curve_config"] = {"path": str(a.curve_config), "sha256": sha256(Path(a.curve_config))}
    else:
        inputs.update({"points": {"path": str(a.points), "sha256": sha256(Path(a.points))},
                       "k_points": {"path": str(a.k_points), "sha256": sha256(Path(a.k_points))},
                       "k_splits": {"path": str(a.k_splits), "sha256": sha256(Path(a.k_splits))},
                       "plus_config": {"path": str(a.plus_config), "sha256": sha256(Path(a.plus_config))}})
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s "
          f"({settings['steps_per_second']} steps/s); decoded {len(rows_out)} test clips; kinds {kinds}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPS), required=True)
    ap.add_argument("--arm", required=True, help="curve: scratch | c1; paksign_plus: K1")
    ap.add_argument("--n", type=int, default=None, help="curve: number of training signers (1, 2, 4, 8, 16, 26)")
    ap.add_argument("--order-seed", type=int, default=None, help="curve: signer order seed (0, 1, 2)")
    ap.add_argument("--fold", default=None, help="paksign_plus: held-out PakSign signer P1..P5")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=None, help="default: curve -> the order seed; paksign_plus Pk -> k - 1")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--extra", default=str(ROOT / PACK_EXTRA), help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--points", default=str(ROOT / PACK_B), help="paksign_plus: the stage-B pack (dict / hfad clips)")
    ap.add_argument("--k-points", default=str(ROOT / K.PACK), help="paksign_plus: the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / K.SPLITS))
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--curve-config", default=str(ROOT / W_CURVE))
    ap.add_argument("--plus-config", default=str(ROOT / W_PLUS))
    ap.add_argument("--c1-model", default=str(ROOT / C1_MODEL), help="arm c1: C1_ALL_seed0's model.pt")
    ap.add_argument("--d-model", default=str(ROOT / K.D_MODEL), help="arm K1: D1_ALL_seed0_8N's model.pt")
    ap.add_argument("--any-init-model", action="store_true", help="TESTS ONLY: skip the init model's SHA-256 check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke-model", action="store_true", help="scratch REHEARSAL / TESTS ONLY: 2 layers of width 32")
    ap.add_argument("--save-model", action="store_true", help="also write model.pt (not needed by the grid)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.exp == "curve" and (a.n is None or a.order_seed is None or a.arm not in CURVE_ARMS):
        ap.error("--exp curve needs --arm scratch|c1, --n and --order-seed")
    if a.exp == "paksign_plus" and (a.fold is None or a.arm != "K1"):
        ap.error("--exp paksign_plus needs --arm K1 and --fold")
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
