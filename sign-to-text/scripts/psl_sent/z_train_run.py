r"""Stage Z runs (PSL_SENTENCE_PLAN.md, Addendum 63): a starting model from ASL Citizen.

    python -I scripts/psl_sent/z_train_run.py --arm a --packs <psl_sent_z_aslc_v1.npz> \
        --outputs <z_outputs.json> --steps 27658 --out <runs>/Z0a
    python -I scripts/psl_sent/z_train_run.py --arm b --packs <psl_sent_z_aslc_v1.npz> <psl_sent_p_gislr_v1.npz> \
        <psl_sent_p_include_v1.npz> --outputs <z_outputs.json> --steps 27658 --out <runs>/Z0b

The stage-D model (model.SignCTC, 6 layers, width 256) FROM SCRATCH, trained exactly as P0_pre
(b_train_run.train: CTC loss, AdamW lr 3e-4, weight decay 0.01, ramp-up over 5 % of the steps then cosine to
zero, gradient clipping 1.0, batch 32, float32, exactly --steps steps, no early stopping; examples
p_data.make_pre_composer = k_data.KComposer: a sign drawn evenly over the signs, then one of its training clips
evenly, the WHOLE clip, arm D1's variation of the kind `single`), seed 0.
  arm a   outputs: the 2,731 ASL Citizen signs; clips: ASL Citizen's official train + validation lists
  arm b   outputs: arm a's + the 512 of stage P; clips: arm a's + stage P's GISLR and INCLUDE training clips
Held out, read through guarded packs that raise for every held-out clip, and answered only after training
(model.pt is saved first): ASL Citizen's official test list (11 signers); arm b also stage P's held-out clips.
-> check.json (top-1 / top-5 per source and per signer) and check_decoded.jsonl. The check is NOT a PSL result.
Exit codes as every stage: 0 done, 2 refused, 3 technical failure, 4 a guard fired.
"""
from __future__ import annotations

import argparse
import json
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
from rumooz_ml.psl_sent.p_data import make_pre_composer  # noqa: E402
from rumooz_ml.psl_sent.z_data import (ARMS, SRC_ASLC, check_items, check_rows, held_out, load_training_clips,  # noqa: E402
                                       pack_rows, tokens_of)

STEPS = 27658
SMOKE_KW = {"d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64}
OWN = B.OWN_FILES | {"check.json", "check_decoded.jsonl", "done.json"}


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + [Path(__file__).resolve()] + \
        [HERE / n for n in ("b_train_run.py", "k_train_run.py")]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


def inputs_of(a):
    for p in [a.outputs, *a.packs]:
        if not Path(p).exists():
            raise RefusedError(f"{p} missing")
    cfg = json.loads(Path(a.outputs).read_text(encoding="utf-8"))
    tokens = tokens_of(cfg, a.arm)
    rows = pack_rows(a.packs)
    bad = check_rows(rows, tokens, a.arm)
    if bad:
        raise RefusedError("; ".join(bad))
    why = held_out(rows, cfg["gislr_held_out_participants"])
    return cfg, tokens, rows, why


@torch.no_grad()
def check(model, a, rows, why, tokens: list[str], device) -> tuple[dict, list[dict]]:
    from k_train_run import answer
    model.eval()
    out = []
    for it in check_items(a.packs, rows, why, a.check_limit):
        r = {"id": it["key"], "source": it["source"], "signer": it["signer"], "ref": it["ref"]}
        r.update(answer(model, to_features(it["clip"].seq), tokens, device))
        r["n_frames"] = int(len(it["clip"].seq))
        out.append(r)
        if len(out) % 5000 == 0:
            print(f"  answered {len(out)} held-out clips", flush=True)
    res = {}
    for src in sorted({r["source"] for r in out}):
        rr = [r for r in out if r["source"] == src]
        n = len(rr)
        t1 = sum(r["top1"] == r["ref"] for r in rr)
        t5 = sum(r["ref"] in r["top5"] for r in rr)
        res[src] = {"clips": n, "top1_correct": t1, "top1": t1 / n, "top5_correct": t5, "top5": t5 / n,
                    "per_signer": {s: {"clips": sum(1 for r in rr if r["signer"] == s),
                                       "top1": sum(r["top1"] == r["ref"] for r in rr if r["signer"] == s)}
                                   for s in sorted({r["signer"] for r in rr})},
                    "chance_top1": 1 / len(tokens)}
    return res, out


def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    cfg, tokens, rows, why = inputs_of(a)
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in OWN]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    by_tok, cnt = load_training_clips(a.packs, rows, why)
    no_clip = [t for t in tokens if t not in by_tok]
    if no_clip and not a.allow_missing_outputs:
        raise RefusedError(f"{len(no_clip)} of {len(tokens)} outputs have no training clip (e.g. {no_clip[:3]}) "
                           "(--allow-missing-outputs: rehearsal only)")
    comp = make_pre_composer(by_tok, tokens, a.max_len, a.seed, set(why))
    info = {"arm": a.arm, "packs": [str(p) for p in a.packs], "clips_in_packs": len(rows), "held_out_clips": len(why),
            "held_out_aslc_test_clips": sum(1 for r in rows if r["source"] == SRC_ASLC and r["key"] in why),
            "training": cnt, "outputs_without_training_clip": len(no_clip), "training_signs": len(comp.single_tokens)}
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
    settings = {"stage": "Z0", "name": a.name or out.name, "arm": a.arm, "seed": a.seed, "steps": a.steps,
                "batch": a.batch, "max_len": a.max_len, "amp": False, "workers": a.workers,
                "smoke_model": bool(a.smoke_model), "lr": B.LR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "examples": "p_data.make_pre_composer = k_data.KComposer (arm D1 kind single, whole clips)",
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "data": info, "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "steps_per_second": round(a.steps / max(t_train, 1e-9), 3),
                "licence_note": "trained on ASL Citizen: research use only (Microsoft Research licence); private"}
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    res, dec = check(model, a, rows, why, tokens, device)
    res["note"] = "held-out signers of the starting data; NOT a PSL result (Addendum 63, Z.1)"
    (out / "check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(out / "check_decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in dec:
            f.write(json.dumps(r) + "\n")
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    inputs = {"packs": [{"path": str(p), "sha256": sha256(Path(p))} for p in a.packs],
              "outputs": {"path": str(a.outputs), "sha256": sha256(Path(a.outputs))}, "code": code_hashes()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s; check (NOT a PSL result): "
          + "; ".join(f"{k} top-1 {v['top1_correct']}/{v['clips']}" for k, v in res.items() if isinstance(v, dict)),
          flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--packs", nargs="+", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke-model", action="store_true", help="REHEARSAL / TESTS ONLY: 2 layers of width 32")
    ap.add_argument("--allow-missing-outputs", action="store_true", help="REHEARSAL ONLY: outputs without clips")
    ap.add_argument("--check-limit", type=int, default=0, help="REHEARSAL ONLY: first N held-out clips per source")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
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
    import os
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
