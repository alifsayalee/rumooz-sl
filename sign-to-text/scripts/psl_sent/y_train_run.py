r"""ONE stage-Y run (PSL_SENTENCE_PLAN.md, Addendum 41) on the frozen stage-B / D / K / W code.

    python -I scripts/psl_sent/y_train_run.py --arm path --cut A --seed-k 1 --steps 3000 \
        --extra <psl_sent_d_extra_v1.npz> --c1-model <C1_ALL_seed0 model.pt> --out <runs>/Y1_path_cA_s1_3000

As stage W arm c1 (w_train_run.py, exp curve): 81 outputs (the W34 words), the encoder of C1_ALL_seed0 with a new output
layer (k_train_run.encoder_from, SHA-256 checked), b_train_run.train (CTC loss with the one sign as label, AdamW 3e-4,
ramp-up 5 % then cosine to zero over --steps, clipping 1.0, batch 32, float32, exactly --steps steps). The inputs are
checked as stage W checks them (w_data.check_w34_inputs); configs/psl_sent/y_cut.json is rebuilt from the inputs and
compared (y_data.cut_doc) and its rules checked (y_data.check_cut).
Training clips = y_data.y_plan (rich words and j / z: every training-signer clip; poor words: the run's one signer, arm
real2 also the second), read through a PointsPack guarded by every OTHER key of the extra pack. The signer statistics
come from the RICH-word clips among them only (y_data.stats_from_clips); arms base and real2 compute them too (written
to settings.json, not used). Examples = y_data.YComposer; seed = s. Test = every W34 clip of the 8 test signers, read
after training through an unguarded pack; per clip: id, signer, person, ref, word, kind (poor / rich / other),
n_train_signers (of that word in this run), top-10 tokens and scores among the 81, the rank of the reference (1-based).

Writes: loss_curve.csv, decoded.jsonl, settings.json, inputs.json, done.json; failed.json on a failure. No model.pt.
Exit codes: 0 done, 2 refused, 3 technical failure, 4 a guard fired.
--max-test-clips N (SMOKE / REHEARSAL ONLY): the first N test clips of each kind (poor, rich, other). Recorded in
settings.json; the GPU grid never passes it.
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
from rumooz_ml.psl_sent.d_compose import person_of_key  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.k_data import one_sign_scores  # noqa: E402
from rumooz_ml.psl_sent.model import n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.w_data import check_w34_inputs  # noqa: E402
from rumooz_ml.psl_sent.y_data import (ARMS, C1_MODEL, C1_MODEL_SHA256, CUTS, KINDS, MADE_ARMS, MADE_SHARE,  # noqa: E402
                                       PLAN, Y_CUT, YComposer, check_cut, check_spec, check_tests_apart, clip_answer,
                                       cut_doc_from, cut_key, plan_counts, read_json_file, run_seed, same_doc,
                                       stats_from_clips, y_plan)

PACK_EXTRA = "kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz"
OWN = B.OWN_FILES | {"done.json"}


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + sorted(HERE.glob("y_*.py")) + \
        [HERE / "k_train_run.py", HERE / "b_train_run.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


# ------------------------------------------------------------------ inputs
def read_inputs(a) -> tuple[dict, list, dict, dict]:
    """-> (signers, rows, doc, plan). Raises RefusedError."""
    for p in (a.extra, a.signers, a.words):
        if not Path(p).exists():
            raise RefusedError(f"{p} missing")
    signers, rows, problems = check_w34_inputs(a.extra, a.signers, a.words)
    if problems:
        raise RefusedError("; ".join(problems))
    if not Path(a.cut_config).exists():
        raise RefusedError(f"{a.cut_config} missing")
    doc = read_json_file(a.cut_config)
    again = cut_doc_from(a.extra, a.signers, signers, rows)
    if not same_doc(doc, again):
        raise RefusedError(f"{a.cut_config} is not what y_data.cut_doc gives for these inputs (rebuild it)")
    bad = check_cut(doc)
    if bad:
        raise RefusedError("y_cut.json: " + "; ".join(bad[:5]))
    if not a.c1_model or not Path(a.c1_model).exists():
        raise RefusedError(f"--c1-model (C1_ALL_seed0's model.pt) missing: {a.c1_model}")
    if not a.any_init_model and sha256(Path(a.c1_model)) != C1_MODEL_SHA256:
        raise RefusedError(f"{a.c1_model} is not C1_ALL_seed0's model.pt (SHA-256 differs)")
    plan = y_plan(doc, rows, a.arm, a.cut, a.seed_k)
    check_tests_apart(plan["train_ids"], plan["test_ids"])
    return signers, rows, doc, plan


def training(a, plan: dict, seed: int):
    """Guarded training clips -> (YComposer, statistics, info)."""
    forb = plan["forbidden"]
    t0 = time.time()
    pack = PointsPack(a.extra, guard=BGuard(forb, {k: "not a training clip of this stage-Y run" for k in forb}))
    by_tok: dict[str, list] = {}
    for k in plan["train_ids"]:
        by_tok.setdefault(plan["target"][k], []).append(prepare(pack.raw(k)))
    del pack
    gc.collect()
    t_load = time.time() - t0
    for w, cl in by_tok.items():
        persons = {person_of_key(c.key) for c in cl}
        if not persons <= set(plan["allowed"][w]):
            raise ForbiddenClipError(f"{w}: a training clip of a signer not allowed: {sorted(persons - set(plan['allowed'][w]))}")
    t1 = time.time()
    stats = stats_from_clips(by_tok, plan["rich_words"])
    t_stats = time.time() - t1
    if set(stats.persons) & set(plan["test_person"].values()):
        raise ForbiddenClipError("a test signer has statistics")
    comp = YComposer(by_tok, plan["out_tokens"], a.max_len, seed, forbidden_keys=forb, arm=a.arm,
                     poor_words=plan["poor_words"], stats=stats, share=MADE_SHARE)
    counts = plan_counts(plan)
    info = dict(counts, training_words=len(by_tok), n_outputs=len(plan["out_tokens"]),
                load_seconds=round(t_load, 1), stats_seconds=round(t_stats, 1),
                one_signer=plan["one_signer"], second_signer=plan["second_signer"] if a.arm == "real2" else None,
                statistics=stats.summary(),
                one_signers_without_statistics=sorted({p for p in plan["one_signer"].values()
                                                       if p not in stats.persons}),
                expected_made_up_share=(MADE_SHARE * len(plan["poor_words"]) / len(comp.single_tokens)
                                        if a.arm in MADE_ARMS else 0.0))
    print("training data:", json.dumps({k: v for k, v in info.items()
                                        if k not in ("one_signer", "second_signer", "statistics")}), flush=True)
    print("statistics:", json.dumps({k: v for k, v in info["statistics"].items() if k != "signers"}), flush=True)
    return comp, stats, info


# ------------------------------------------------------------------ decoding (unguarded pack, after training)
def test_items(plan: dict, max_per_kind: int) -> list[str]:
    if not max_per_kind:
        return list(plan["test_ids"])
    out = []
    for kind in KINDS:
        out += [k for k in plan["test_ids"] if plan["test_kind"][k] == kind][:max_per_kind]
    return out


@torch.no_grad()
def decode(model, a, plan: dict, tokens: list[str], device) -> list[dict]:
    model.eval()
    idx = {t: i for i, t in enumerate(tokens)}
    pack = PointsPack(a.extra)
    rows = []
    for k in test_items(plan, a.max_test_clips):
        raw = pack.raw(k)
        feats = to_features(prepare(raw).seq)
        w = plan["test_target"][k]
        x = torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)
        logits, ol = model(x, torch.tensor([len(feats)], device=device))
        logp = logits[0, :int(ol[0])].float().log_softmax(-1).cpu().numpy()
        r = {"id": k, "signer": raw.signer, "person": plan["test_person"][k], "ref": w, "word": w,
             "kind": plan["test_kind"][k], "n_train_signers": int(plan["n_train_signers"][w])}
        r.update(clip_answer(one_sign_scores(logp), tokens, idx[w]))
        r["n_frames"] = int(len(feats))
        rows.append(r)
    del pack
    gc.collect()
    return rows


def quick(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        b = out.setdefault(r["kind"], [0, 0])
        b[0] += 1
        b[1] += int(r["rank"]) == 1
    return {k: f"top-1 {v[1]}/{v[0]} = {100 * v[1] / max(1, v[0]):.1f} %" for k, v in out.items()}


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    try:
        check_spec(a.arm, a.cut, a.seed_k)
    except (ValueError, TypeError) as e:
        raise RefusedError(str(e)) from e
    signers, rows, doc, plan = read_inputs(a)
    seed = run_seed(a.arm, a.cut, a.seed_k) if a.seed is None else a.seed
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in OWN]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    comp, stats, info = training(a, plan, seed)
    tokens = plan["out_tokens"]
    model, init = K.encoder_from(a.c1_model, len(tokens), seed)
    kw = {k: v for k, v in init["model_kwargs"].items() if k != "n_signs"}
    model = model.to(device)
    out.mkdir(parents=True)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, st = [], {"redrawn_too_long": 0, "kinds": {}}
    t_train0 = time.time()
    d = train(model, loader, a.steps, device, False, curve, st, a.log_every)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_train0
    del loader, comp, stats
    gc.collect()
    kinds = st["kinds"]
    n_ex = sum(kinds.values())
    n_made = sum(v for k, v in kinds.items() if not k.startswith("real:"))
    name = a.name or out.name
    settings = {"stage": "Y", "plan": PLAN, "name": name, "arm": a.arm, "cut": a.cut, "seed_k": int(a.seed_k),
                "cut_key": cut_key(a.cut, a.seed_k), "seed": seed, "steps": a.steps, "batch": a.batch,
                "max_len": a.max_len, "amp": False, "workers": a.workers, "lr": B.LR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "variation": ("y_data.YComposer = k_data.KComposer (arm D1 kind single: B_AUG always, Addendum 10 "
                              "strong variation 0.5); made-up arms: one coin 0.5 per poor-word example"),
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "tokens": tokens, "init": init, "model_kwargs": kw, "data": info,
                "poor_words": plan["poor_words"], "rich_words": plan["rich_words"], "kept_words": plan["kept_words"],
                "example_kinds": kinds, "examples": n_ex, "made_up_examples": n_made,
                "made_up_share_of_examples": n_made / max(1, n_ex),
                "redrawn_too_long": st["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "steps_per_second": round(a.steps / max(t_train, 1e-9), 3), "model_saved": False,
                "max_test_clips": a.max_test_clips}
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for s_, lo, lr in curve:
            f.write(f"{s_},{lo:.6f},{lr:.6e}\n")
    t0 = time.time()
    rows_out = decode(model, a, plan, tokens, device)
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows_out)
    settings["test_counts"] = {k: {"clips": sum(1 for v in plan["test_kind"].values() if v == k),
                                   "decoded": sum(1 for r in rows_out if r["kind"] == k)} for k in KINDS}
    settings["decode_seconds"] = round(time.time() - t0, 1)
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    inputs = {"extra": {"path": str(a.extra), "sha256": sha256(Path(a.extra))},
              "d_signers": {"path": str(a.signers), "sha256": sha256(Path(a.signers))},
              "d_words": {"path": str(a.words), "sha256": sha256(Path(a.words))},
              "cut_config": {"path": str(a.cut_config), "sha256": sha256(Path(a.cut_config))},
              "init_model": {"path": init["path"], "sha256": init["sha256"]}, "code": code_hashes()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s "
          f"({settings['steps_per_second']} steps/s); decoded {len(rows_out)} test clips; kinds {kinds}", flush=True)
    print("tests:", json.dumps(quick(rows_out)), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--cut", choices=list(CUTS), required=True)
    ap.add_argument("--seed-k", type=int, required=True, help="s = 0, 1, 2: the choice of the one signer (and the seed)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=None, help="training seed; default s")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--extra", default=str(ROOT / PACK_EXTRA), help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--cut-config", default=str(ROOT / Y_CUT))
    ap.add_argument("--c1-model", default=str(ROOT / C1_MODEL), help="C1_ALL_seed0's model.pt")
    ap.add_argument("--any-init-model", action="store_true", help="TESTS ONLY: skip the start model's SHA-256 check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-test-clips", type=int, default=0, help="SMOKE / REHEARSAL ONLY: first N test clips per kind")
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
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
