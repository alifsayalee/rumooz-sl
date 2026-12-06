r"""ONE stage-Y2 run (PSL_SENTENCE_PLAN.md, Addendum 49) on the frozen stage-Y and stage-X code.

    Y2.1 (W34, 81 outputs, stage Y's set-up):
    python -I scripts/psl_sent/y2_train_run.py --part y21 --arm mix --cut A --seed-k 1 --steps 3000 \
        --extra <psl_sent_d_extra_v1.npz> --c1-model <C1_ALL_seed0 model.pt> --out <runs>/Y2_mix_cA_s1_3000
    Y2.2 (the 6,420-word model, X1_p0_HFAD3's set-up):
    python -I scripts/psl_sent/y2_train_run.py --part y22 --arm path --steps 27658 --points <psl_sent_b_points_v1.npz> \
        --extra <psl_sent_d_extra_v1.npz> --k-points <psl_sent_k_points_v1.npz> --p0-model <P0_pre model.pt> \
        --out <runs>/Y2_big_path_HFAD3_27658

Y2.1 = y_train_run.py with y2_data.Y2Composer: the inputs are checked by y_train_run.read_inputs (stage W's input checks,
y_cut.json rebuilt and compared, C1_ALL_seed0's SHA-256), the training clips are y_data.y_plan of arm `path` (= stage Y's
base clips of that (cut, seed)), read through the same guarded pack; the statistics are y_data.stats_from_clips of the
rich words; the model is k_train_run.encoder_from(C1_ALL_seed0, 81, seed s); training b_train_run.train; decoding
y_train_run.decode (the same rows as stage Y). The order of the steps (composer, model, data loader) is stage Y's.
Y2.2 = x_train_run.py's X.1 path for arm p0, held out HFAD3, seed 0, with y2_data.Y22Composer instead of KComposer: the
inputs are checked by x_train_run.read_inputs (stage D's and stage K's checks), the plan is x_data.x1_plan (HFAD3), the
tests x_data.x1_tests, the clips x_train_run.own_training (guarded packs), the model x_train_run.make_x1_model (P0_pre,
SHA-256 checked), then torch.manual_seed(seed) and the data loader as in x_train_run; decoding x_train_run.decode_tests
with n_train_people (the same rows as X1_p0_HFAD3, so that run is the base line). Poor words = 1 training person, rich
words = 8 or more (y2_data.y22_words); statistics from the rich words' training clips only, without the clips of
y2_data.Y22_NO_STATS (y2_data.y22_stats).

Writes: loss_curve.csv, decoded.jsonl, settings.json (stage "Y2"), inputs.json, done.json; failed.json on a failure. No
model.pt. Exit codes: 0 done, 2 refused, 3 technical failure, 4 a guard fired.
--max-test-clips N (SMOKE / REHEARSAL ONLY; y21: first N per kind, y22: first N per test set). --smoke-subset N (y22,
LOCAL SMOKE ONLY: the first N own clips of each pack; poor words without a loaded clip are then left out). Both are
recorded in settings.json; the GPU grid passes neither.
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
import x_train_run as XT  # noqa: E402
import y_train_run as YT  # noqa: E402
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, pick_device, sha256, train  # noqa: E402
from rumooz_ml.psl_sent.b_data import BGuard, F_SETS, F_TEST2, F_TEST5, ForbiddenClipError, RefusedError  # noqa: E402
from rumooz_ml.psl_sent.d_compose import person_of_key  # noqa: E402
from rumooz_ml.psl_sent.d_data import D_SIGNERS, D_VOCAB, D_WORDS, EXTRA_PACK  # noqa: E402
from rumooz_ml.psl_sent.model import n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.x_data import (HFAD_SIGNERS, P0_MODEL, P0_MODEL_SHA256, X_HALVES, check_tests_apart,  # noqa: E402
                                       closed_sets, people_bin, x1_plan, x1_tests)
from rumooz_ml.psl_sent.y_data import (C1_MODEL, KINDS, Y_CUT, cut_key, plan_counts, stats_from_clips)  # noqa: E402
from rumooz_ml.psl_sent.y2_data import (PLAN, Y21_ARMS, Y21_BASE_ARM, Y21_SPEC, Y22_ARMS, Y22_HELD, Y22_SHARE,  # noqa: E402
                                        Y22_X_ARM, MADE_STREAM, X_BASE_RUN, Y2Composer, Y22Composer, check_spec,
                                        made_up_counts, person_map, run_seed, y22_counts, y22_stats, y22_words)

OWN = B.OWN_FILES | {"done.json"}


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + sorted(HERE.glob("y_*.py")) + \
        sorted(HERE.glob("x_*.py")) + sorted(HERE.glob("y2_*.py")) + [HERE / "k_train_run.py", HERE / "b_train_run.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


def prepare_out(out: Path) -> None:
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in OWN]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)


def write_curve(out: Path, curve) -> None:
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for s_, lo, lr in curve:
            f.write(f"{s_},{lo:.6f},{lr:.6e}\n")


def finish(out: Path, settings: dict, inputs: dict, rows: list[dict]) -> None:
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")


def common_settings(a, seed, device, model, t_train, st) -> dict:
    return {"stage": "Y2", "plan": PLAN, "name": a.name or Path(a.out).name, "part": a.part, "arm": a.arm, "seed": seed,
            "steps": a.steps, "batch": a.batch, "max_len": a.max_len, "amp": False, "workers": a.workers, "lr": B.LR,
            "weight_decay": B.WEIGHT_DECAY, "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
            "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
            "example_kinds": st["kinds"], "redrawn_too_long": st["redrawn_too_long"], "train_seconds": round(t_train, 1),
            "steps_per_second": round(a.steps / max(t_train, 1e-9), 3), "model_saved": False,
            "max_test_clips": a.max_test_clips}


# ------------------------------------------------------------------ Y2.1
def run_y21(a) -> int:
    out = Path(a.out)
    ya = argparse.Namespace(**{**vars(a), "arm": Y21_BASE_ARM})      # stage Y's checks and plan of arm path (= base clips)
    signers, rows, doc, plan = YT.read_inputs(ya)
    seed = run_seed("y21", a.arm, a.cut, a.seed_k) if a.seed is None else a.seed
    prepare_out(out)
    t_start = time.time()
    device = pick_device(a.device)
    # ---- training clips and statistics: as y_train_run.training
    forb = plan["forbidden"]
    t0 = time.time()
    pack = PointsPack(a.extra, guard=BGuard(forb, {k: "not a training clip of this stage-Y2 run" for k in forb}))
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
    comp = Y2Composer(by_tok, plan["out_tokens"], a.max_len, seed, forbidden_keys=forb, y2_arm=a.arm,
                      poor_words=plan["poor_words"], stats=stats)
    counts = plan_counts(plan)
    info = dict(counts, training_words=len(by_tok), n_outputs=len(plan["out_tokens"]), load_seconds=round(t_load, 1),
                stats_seconds=round(t_stats, 1), one_signer=plan["one_signer"], statistics=stats.summary(),
                one_signers_without_statistics=sorted({p for p in plan["one_signer"].values() if p not in stats.persons}),
                arm_spec=dict(Y21_SPEC[a.arm]), clips_of_round1_arm=Y21_BASE_ARM,
                expected_made_up_share=comp.share * len(plan["poor_words"]) / len(comp.single_tokens))
    print("training data:", json.dumps({k: v for k, v in info.items() if k not in ("one_signer", "statistics")}), flush=True)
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
    del loader, comp, stats, by_tok
    gc.collect()
    mc = made_up_counts(st["kinds"], a.arm)
    settings = common_settings(a, seed, device, model, t_train, st)
    settings.update({"cut": a.cut, "seed_k": int(a.seed_k), "cut_key": cut_key(a.cut, a.seed_k),
                     "variation": ("y2_data.Y2Composer = y_data.YComposer arm path (KComposer's compose / variation) "
                                   "with the arm's strength, share, donor draws and noise (y2_data.Y21_SPEC)"),
                     "n_tokens": len(tokens), "tokens": tokens, "init": init, "model_kwargs": kw, "data": info,
                     "poor_words": plan["poor_words"], "rich_words": plan["rich_words"],
                     "kept_words": plan["kept_words"], **mc})
    write_curve(out, curve)
    t0 = time.time()
    rows_out = YT.decode(model, a, plan, tokens, device)
    settings["n_decoded"] = len(rows_out)
    settings["test_counts"] = {k: {"clips": sum(1 for v in plan["test_kind"].values() if v == k),
                                   "decoded": sum(1 for r in rows_out if r["kind"] == k)} for k in KINDS}
    settings["decode_seconds"] = round(time.time() - t0, 1)
    settings["total_seconds"] = round(time.time() - t_start, 1)
    inputs = {"extra": {"path": str(a.extra), "sha256": sha256(Path(a.extra))},
              "d_signers": {"path": str(a.signers), "sha256": sha256(Path(a.signers))},
              "d_words": {"path": str(a.words), "sha256": sha256(Path(a.words))},
              "cut_config": {"path": str(a.cut_config), "sha256": sha256(Path(a.cut_config))},
              "init_model": {"path": init["path"], "sha256": init["sha256"]}, "code": code_hashes()}
    finish(out, settings, inputs, rows_out)
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s; decoded {len(rows_out)} "
          f"test clips; kinds {st['kinds']}", flush=True)
    print("tests:", json.dumps(YT.quick(rows_out)), flush=True)
    return 0


# ------------------------------------------------------------------ Y2.2
def run_y22(a) -> int:
    out = Path(a.out)
    ins = XT.read_inputs(a)
    tokens = ins["tokens"]
    XT.check_model_file(a.p0_model, P0_MODEL_SHA256, a.any_init_model, "P0_pre's model.pt")
    plan = x1_plan(ins["own"], ins["bcols"], ins["d_why"], ins["ewhy"], Y22_HELD)
    tests = x1_tests(ins["bcols"], ins["erows"], ins["signers"], ins["t5"], ins["sp"], tokens, Y22_HELD)
    closed = closed_sets(tests, "x1")
    check_tests_apart([r["key"] for r in plan["train"]], tests)
    pm = person_map(plan)
    poor_all, rich = y22_words(plan["people"])
    plan_y2 = y22_counts(plan)
    seed = run_seed("y22", a.arm) if a.seed is None else a.seed
    prepare_out(out)
    t_start = time.time()
    device = pick_device(a.device)
    counts = XT.plan_counts(plan)
    by_tok, loaded = XT.own_training(a, plan)
    poor = [w for w in poor_all if w in by_tok]
    if not a.smoke_subset and len(poor) != len(poor_all):
        raise TechnicalFailure(f"{len(poor_all) - len(poor)} poor words have no loaded clip")
    t1 = time.time()
    stats = y22_stats(by_tok, rich, person_of=pm.__getitem__)
    t_stats = time.time() - t1
    if set(stats.persons) & set(HFAD_SIGNERS):
        raise ForbiddenClipError("a held-out HFAD signer has statistics")
    if not a.smoke_subset and len(stats.persons) != plan_y2["signers_with_statistics"]:
        raise TechnicalFailure(f"{len(stats.persons)} signers with statistics, the plan counted "
                               f"{plan_y2['signers_with_statistics']}")
    comp = Y22Composer(by_tok, tokens, a.max_len, seed,
                       forbidden_keys=set(plan["forbidden_points"]) | set(plan["forbidden_extra"]), arm=a.arm,
                       poor_words=poor, stats=stats, person_of=pm.__getitem__, share=Y22_SHARE)
    hk = [it["ref"] for it in tests.get("heldout", [])]
    no_stats_clips = sum(1 for w in poor for c in by_tok[w] if pm[c.key] not in stats.persons)
    info = dict(counts, **loaded, held_out=Y22_HELD, composer_words=len(comp.single_tokens),
                heldout_test_clips=len(hk), heldout_test_words=len(set(hk)),
                heldout_words_by_training_people={lab: sum(1 for w in set(hk) if people_bin(plan["people"].get(w, 0)) == lab)
                                                  for lab in ("0", "1", "2", "3+")})
    info["test_clips"] = {n: len(v) for n, v in tests.items()}
    info["smoke_subset"] = a.smoke_subset
    y2 = {"poor_words": len(poor), "rich_words": len(rich), "poor_words_in_plan": len(poor_all),
          "poor_word_training_clips": sum(len(by_tok[w]) for w in poor),
          "rich_word_training_clips": sum(len(by_tok.get(w, [])) for w in rich),
          "signers_with_statistics": len(stats.persons), "signers_with_statistics_list": list(stats.persons),
          "dict_signer": plan_y2["dict_signer"], "dict_signer_has_statistics": plan_y2["dict_signer"] in stats.persons,
          "poor_word_clips_signer_without_statistics": no_stats_clips,
          "statistics": stats.summary(), "plan_counts": plan_y2, "share": Y22_SHARE, "made_stream": MADE_STREAM,
          "rule_signer_without_statistics": ("donor offset + shift + shape without the 'minus his own offset' step "
                                             "(y2_data.borrowed_parts own_missing='donor')"),
          "base_line_run": X_BASE_RUN}
    print("training data:", json.dumps(info), flush=True)
    print("stage Y2.2:", json.dumps({k: v for k, v in y2.items() if k not in ("statistics", "plan_counts",
                                                                                "signers_with_statistics_list")}),
          flush=True)
    model, kw, init = XT.make_x1_model(SimpleNamespace(arm=Y22_X_ARM, p0_model=a.p0_model), len(tokens), seed)
    model = model.to(device)
    out.mkdir(parents=True)
    torch.manual_seed(seed)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, st = [], {"redrawn_too_long": 0, "kinds": {}}
    t_train0 = time.time()
    d = train(model, loader, a.steps, device, False, curve, st, a.log_every)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_train0
    del loader, comp, by_tok, stats
    gc.collect()
    y2.update(made_up_counts(st["kinds"], a.arm))
    settings = common_settings(a, seed, device, model, t_train, st)
    settings.update({"x_part": "x1", "x_arm": Y22_X_ARM, "held_out": Y22_HELD,
                     "variation": ("y2_data.Y22Composer = k_data.KComposer (arm D1 kind single) for the word, the clip, "
                                   "compose and the variation; a poor-word example made-up with a coin 0.5 from a "
                                   "second generator"),
                     "n_tokens": len(tokens), "init": init, "data": info, "y2": y2, "closed_sets": closed,
                     "smoke_subset": a.smoke_subset})
    write_curve(out, curve)
    t0 = time.time()
    rows = XT.decode_tests(model, a, tests, closed, tokens, device, people=plan["people"])
    settings["n_decoded"] = len(rows)
    settings["test_counts"] = {n: {"clips": len(v), "decoded": min(len(v), a.max_test_clips or len(v))}
                               for n, v in tests.items()}
    settings["decode_seconds"] = round(time.time() - t0, 1)
    settings["total_seconds"] = round(time.time() - t_start, 1)
    inputs = {n: {"path": str(p), "sha256": sha256(Path(p))} for n, p in
              (("points", a.points), ("extra", a.extra), ("k_points", a.k_points), ("k_splits", a.k_splits),
               ("b_vocab", a.vocab), ("d_vocab", a.d_vocab), ("d_words", a.words), ("d_signers", a.signers))}
    inputs["lists"] = {n: sha256(Path(a.folds_dir) / n) for n in (F_SETS, F_TEST2, F_TEST5)}
    inputs["cslr_glosses"] = sha256(ROOT / "configs/psl_sent/cslr_glosses.csv")
    inputs["init_model"] = {"path": init["path"], "sha256": init["sha256"]} if init else None
    inputs["code"] = code_hashes()
    finish(out, settings, inputs, rows)
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s; decoded {len(rows)}; "
          f"made-up {y2['made_up_examples']} of {y2['examples']} examples ({y2['made_up_examples_signer_without_statistics']}"
          f" of a signer without statistics)", flush=True)
    print("tests:", json.dumps(XT.quick(rows)), flush=True)
    return 0


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    try:
        if a.part == "y21":
            check_spec("y21", a.arm, a.cut, a.seed_k)
        else:
            check_spec("y22", a.arm)
    except (ValueError, TypeError) as e:
        raise RefusedError(str(e)) from e
    if a.smoke_subset and a.part != "y22":
        raise RefusedError("--smoke-subset is for part y22 only")
    return run_y21(a) if a.part == "y21" else run_y22(a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["y21", "y22"], required=True)
    ap.add_argument("--arm", required=True, help=f"y21: {', '.join(Y21_ARMS)}; y22: {', '.join(Y22_ARMS)}")
    ap.add_argument("--cut", default=None, help="y21: A or B")
    ap.add_argument("--seed-k", type=int, default=None, help="y21: s = 0, 1, 2 (the one-signer draw and the seed)")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=None, help="training seed; default y21: s, y22: 0")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--extra", default=str(ROOT / EXTRA_PACK), help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--signers", default=str(ROOT / D_SIGNERS))
    ap.add_argument("--words", default=str(ROOT / D_WORDS))
    ap.add_argument("--cut-config", default=str(ROOT / Y_CUT))
    ap.add_argument("--c1-model", default=str(ROOT / C1_MODEL), help="y21: C1_ALL_seed0's model.pt")
    ap.add_argument("--points", default=str(ROOT / XT.PACK_B), help="y22: the stage-B pack")
    ap.add_argument("--k-points", default=str(ROOT / K.PACK), help="y22: the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / K.SPLITS))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--d-vocab", default=str(ROOT / D_VOCAB))
    ap.add_argument("--folds-dir", default=str(ROOT / "configs/psl_sent/b_folds"))
    ap.add_argument("--halves-config", default=str(ROOT / X_HALVES), help="(not read by y22; x_train_run's argument)")
    ap.add_argument("--p0-model", default=str(ROOT / P0_MODEL), help="y22: P0_pre's model.pt")
    ap.add_argument("--any-init-model", action="store_true", help="TESTS ONLY: skip the start model's SHA-256 check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-test-clips", type=int, default=0, help="SMOKE / REHEARSAL ONLY")
    ap.add_argument("--smoke-subset", type=int, default=0, help="y22 LOCAL SMOKE ONLY: first N own clips of each pack")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.part == "y21" and (a.cut is None or a.seed_k is None):
        ap.error("--part y21 needs --cut and --seed-k")
    if a.part == "y22" and (a.cut is not None or a.seed_k is not None):
        ap.error("--part y22 takes no --cut / --seed-k")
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
