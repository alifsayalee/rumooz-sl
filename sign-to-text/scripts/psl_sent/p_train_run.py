r"""Stage P runs (PSL_SENTENCE_PLAN.md, Addendum 23).

  --run pre   P0_pre: the stage-D model (model.SignCTC, 6 layers, width 256) FROM SCRATCH with the 512 ASL + ISL
              outputs (+ blank) of configs/psl_sent/p_outputs.json, on the GISLR and INCLUDE packs:

    python -I scripts/psl_sent/p_train_run.py --run pre --packs <psl_sent_p_gislr_v1.npz> <psl_sent_p_include_v1.npz> \
        --steps 27658 --out <runs>/P0_pre

              Training as stage D (b_train_run.train: CTC loss, AdamW lr 3e-4, weight decay 0.01, ramp-up over 5 % of
              the steps then cosine to zero, gradient clipping 1.0, batch 32, float32, exactly --steps steps, no early
              stopping). Examples: p_data.make_pre_composer = k_data.KComposer (a sign drawn evenly over the signs,
              then one of its training clips evenly, the WHOLE clip, arm D1's variation of the kind `single`), over
              the training clips only, read through guarded packs that raise for every held-out clip (the 3 GISLR
              participants of p_outputs.json and INCLUDE's test list). After training (model.pt saved first) the
              held-out clips are read and answered as stage K answers (k_train_run.answer: the sign whose ONE-sign
              CTC label scores highest) -> pre_check.json (top-1 / top-5 per language) and pre_decoded.jsonl.
              pre_check is NOT a result (P.3). Seed 0 (training draws and the model's first weights).

  --run psl   P1_ALL_seed0_2N: EXACTLY `d_train_run.py --arm D1 --set ALL --seed 0 --steps 27658` (d_train_run.main is
              called; same data, lists, examples, schedule, learning rate, tests and decoded.jsonl), except that the
              model d_train_run builds (b_train_run.new_model, drawn at the same point of the same random stream) gets
              the ENCODER of --init (strict: every encoder.* tensor, same shapes); its output layer for the 6,420 PSL
              outputs (+ blank) stays new. Every argument after the stage-P ones is passed to d_train_run.py (points,
              extra, pools, n-sentences, pieces, batch, workers, device, --smoke-model ...). settings.json keeps
              stage 'D' and arm 'D1' (so scripts/psl_sent/d_score_runs.py reads the run unchanged) and gains a key
              'stage_p' (run name, the init model's SHA-256, what was loaded); inputs.json gains 'stage_p_init'.

    python -I scripts/psl_sent/p_train_run.py --run psl --init <runs>/P0_pre/model.pt --out <runs>/P1_ALL_seed0_2N \
        --points <psl_sent_b_points_v1.npz> --extra <psl_sent_d_extra_v1.npz> --pool-dir ... --d-pool-dir ... \
        --n-sentences 500000 --pieces ... --batch 32 --max-len 600 --workers 2

Exit codes as every stage: 0 done, 2 refused (inputs disagree or are missing), 3 technical failure, 4 a guard fired.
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
from rumooz_ml.psl_sent.b_data import ForbiddenClipError, RefusedError  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC, n_params  # noqa: E402
from rumooz_ml.psl_sent.p_data import (OUTPUTS, SRC_ASL, SRC_ISL, check_outputs, check_rows, held_out,  # noqa: E402
                                       load_training_clips, make_pre_composer, pack_rows, pre_check_items,
                                       read_outputs)

N = 13829
STEPS = 2 * N                                   # 27,658 (P.2)
PRE_NAME, PSL_NAME = "P0_pre", "P1_ALL_seed0_2N"
SMOKE_KW = {"d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64}   # = b_train_run.new_model's test model
PRE_OWN = B.OWN_FILES | {"pre_check.json", "pre_decoded.jsonl", "done.json"}
D_FIXED = ("--arm", "--set", "--seed")          # P1 is arm D1, set ALL, seed 0; never passed through


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + [Path(__file__).resolve()] + \
        [HERE / n for n in ("b_train_run.py", "c_train_run.py", "d_train_run.py", "k_train_run.py")]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


# ------------------------------------------------------------------ P0_pre
def pre_inputs(a):
    for p in [a.outputs, *a.packs]:
        if not Path(p).exists():
            raise RefusedError(f"{p} missing")
    cfg = read_outputs(a.outputs)
    tokens = list(cfg["tokens"])
    bad = check_outputs(tokens)
    rows = pack_rows(a.packs)
    bad += check_rows(rows, tokens)
    if bad:
        raise RefusedError("; ".join(bad))
    why = held_out(rows, cfg["gislr_held_out_participants"])
    return cfg, tokens, rows, why


@torch.no_grad()
def pre_check(model, items: list[dict], tokens: list[str], device) -> tuple[dict, list[dict]]:
    from k_train_run import answer
    model.eval()
    out, res = [], {}
    for it in items:
        r = {"id": it["key"], "source": it["source"], "signer": it["signer"], "ref": it["ref"]}
        r.update(answer(model, to_features(it["clip"].seq), tokens, device))
        r["n_frames"] = int(len(it["clip"].seq))
        out.append(r)
    for src, lang in ((SRC_ASL, "asl"), (SRC_ISL, "isl")):
        rr = [r for r in out if r["source"] == src]
        n = len(rr)
        t1 = sum(r["top1"] == r["ref"] for r in rr)
        t5 = sum(r["ref"] in r["top5"] for r in rr)
        own = sum(r["top1"].split(":")[0] == lang for r in rr)
        res[lang] = {"clips": n, "top1_correct": t1, "top1": t1 / n if n else None, "top5_correct": t5,
                     "top5": t5 / n if n else None, "top1_in_own_language": own / n if n else None,
                     "per_signer": {s: {"clips": sum(1 for r in rr if r["signer"] == s),
                                        "top1": sum(r["top1"] == r["ref"] for r in rr if r["signer"] == s)}
                                    for s in sorted({r["signer"] for r in rr})},
                     "chance_top1": 1 / len(tokens)}
    return res, out


def run_pre(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    cfg, tokens, rows, why = pre_inputs(a)
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in PRE_OWN]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    by_tok, cnt = load_training_clips(a.packs, rows, why)
    no_clip = [t for t in tokens if t not in by_tok]
    if no_clip and not a.allow_missing_outputs:
        raise RefusedError(f"{len(no_clip)} of {len(tokens)} outputs have no training clip (e.g. {no_clip[:3]}); "
                           "the run needs both packs (--allow-missing-outputs: rehearsal only)")
    comp = make_pre_composer(by_tok, tokens, a.max_len, a.seed, set(why))
    held = cfg["gislr_held_out_participants"]
    info = {"packs": [str(p) for p in a.packs], "clips_in_packs": len(rows), "held_out_clips": len(why),
            "held_out_gislr_participants": held, "training": cnt, "outputs_without_training_clip": len(no_clip),
            "training_signs": len(comp.single_tokens)}
    print("training data:", json.dumps(info), flush=True)
    torch.manual_seed(a.seed)
    kw = dict(SMOKE_KW) if a.smoke_model else {}
    model = SignCTC(len(tokens), **kw).to(device)
    out.mkdir(parents=True)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, stats = [], {"redrawn_too_long": 0, "kinds": {}}
    t0 = time.time()
    d = train(model, loader, a.steps, device, False, curve, stats, a.log_every)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t0
    del loader, comp, by_tok
    settings = {"stage": "P0", "name": a.name or out.name, "run": "pre", "seed": a.seed, "steps": a.steps,
                "batch": a.batch, "max_len": a.max_len, "amp": False, "workers": a.workers,
                "smoke_model": bool(a.smoke_model), "lr": B.LR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "examples": "p_data.make_pre_composer = k_data.KComposer (arm D1 kind single, whole clips)",
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "data": info, "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "steps_per_second": round(a.steps / max(t_train, 1e-9), 3)}
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    items = pre_check_items(a.packs, rows, why)
    res, dec = pre_check(model, items, tokens, device)
    res["note"] = "printed only to show that the first step learned something; NOT a result (Addendum 23, P.3)"
    (out / "pre_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(out / "pre_decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in dec:
            f.write(json.dumps(r) + "\n")
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    inputs = {"packs": [{"path": str(p), "sha256": sha256(Path(p))} for p in a.packs],
              "outputs": {"path": str(a.outputs), "sha256": sha256(Path(a.outputs))}, "code": code_hashes()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s; pre-check (NOT a result): "
          + "; ".join(f"{k} top-1 {v['top1_correct']}/{v['clips']}" for k, v in res.items() if isinstance(v, dict)),
          flush=True)
    return 0


# ------------------------------------------------------------------ P1_ALL_seed0_2N
def check_init(path: str | Path, smoke: bool) -> dict:
    """Refuses (RefusedError) unless `path` is a stage-P/D model.pt whose architecture is the one d_train_run will
    build (the 6-layer model, or the 2-layer test model with --smoke-model) and which has encoder tensors."""
    p = Path(path)
    if not p.exists():
        raise RefusedError(f"--init {p} missing")
    d = torch.load(p, map_location="cpu", weights_only=True)
    kw = {k: v for k, v in d.get("model_kwargs", {}).items() if k != "n_signs"}
    want = dict(SMOKE_KW) if smoke else {}
    if kw != want:
        raise RefusedError(f"--init {p.name} has model arguments {kw}; the run builds {want or 'the stage-D model'}")
    enc = [k for k in d["state_dict"] if k.startswith("encoder.")]
    if not enc:
        raise RefusedError(f"--init {p}: no encoder tensors")
    return {"path": str(p), "sha256": sha256(p), "name": (d.get("settings") or {}).get("name"),
            "stage": (d.get("settings") or {}).get("stage"), "steps": (d.get("settings") or {}).get("steps"),
            "model_kwargs": d.get("model_kwargs"), "init_tokens": len(d.get("tokens") or []),
            "encoder_tensors": len(enc), "not_loaded": sorted(k for k in d["state_dict"] if not k.startswith("encoder."))}


def install_init(D, init_path: str | Path, record: dict):
    """Replace d_train_run's model builder: the model is built exactly as before (b_train_run.new_model, same point
    of the random stream, so the new output layer is drawn as in D1_ALL_seed0_2N), then its encoder is overwritten
    with the init model's encoder (strict)."""
    base = B.new_model

    def new_model(a, n_out):
        model = base(a, n_out)
        sd = torch.load(init_path, map_location="cpu", weights_only=True)["state_dict"]
        enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        model.encoder.load_state_dict(enc, strict=True)
        record.update({"encoder_loaded": True, "output_layer": [int(model.ctc_head.out_features),
                                                                int(model.ctc_head.in_features)]})
        return model

    D.new_model = new_model
    return new_model


def run_psl(a, rest: list[str]) -> int:
    import d_train_run as D
    clash = [x for x in rest if x.split("=")[0] in D_FIXED]
    if clash:
        print(f"REFUSED: {clash}: P1 is arm D1, set ALL, seed 0", flush=True)
        return 2
    out = Path(a.out)
    smoke = "--smoke-model" in rest
    if not (out / "done.json").exists():
        try:
            init = check_init(a.init, smoke)
        except RefusedError as e:
            print(f"REFUSED: {e}", flush=True)
            return 2
    else:
        init = None
    record: dict = {}
    install_init(D, a.init, record)
    argv = ["--arm", "D1", "--set", "ALL", "--seed", "0", "--steps", str(a.steps), "--name", a.name or PSL_NAME,
            "--out", str(out), *rest]
    rc = D.main(argv)
    if rc == 0 and init is not None and (out / "settings.json").exists():
        st = json.loads((out / "settings.json").read_text(encoding="utf-8"))
        if "stage_p" not in st:
            st["stage_p"] = {"run": "P1", "plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 23",
                             "what": "d_train_run.py arm D1 set ALL seed 0, encoder from --init, new output layer",
                             "init": init, **record}
            (out / "settings.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
            inp = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
            inp["stage_p_init"] = {"path": init["path"], "sha256": init["sha256"]}
            inp["stage_p_code"] = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
                                   for p in (Path(__file__).resolve(), ROOT / "rumooz_ml/psl_sent/p_data.py")}
            (out / "inputs.json").write_text(json.dumps(inp, indent=1), encoding="utf-8")
    return rc


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("pre", "psl"), required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="psl: P0_pre's model.pt")
    # pre only
    ap.add_argument("--packs", nargs="*", default=[])
    ap.add_argument("--outputs", default=str(ROOT / OUTPUTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke-model", action="store_true", help="REHEARSAL / TESTS ONLY: 2 layers of width 32")
    ap.add_argument("--allow-missing-outputs", action="store_true", help="REHEARSAL ONLY: outputs without clips")
    if argv is None:
        argv = sys.argv[1:]
    run = None
    if "--run" in argv and argv.index("--run") + 1 < len(argv):
        run = argv[argv.index("--run") + 1]
    if run == "psl":                       # everything that is not a stage-P argument goes to d_train_run.py
        pp = argparse.ArgumentParser()
        pp.add_argument("--run", required=True)
        pp.add_argument("--steps", type=int, default=STEPS)
        pp.add_argument("--name", default=PSL_NAME)
        pp.add_argument("--out", required=True)
        pp.add_argument("--init", required=True)
        pp.add_argument("--threads", type=int, default=0)
        a, rest = pp.parse_known_args(argv)
        if a.threads:
            torch.set_num_threads(a.threads)
        return run_psl(a, rest)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if not a.packs:
        print("REFUSED: --run pre needs --packs", flush=True)
        return 2
    try:
        return run_pre(a)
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
