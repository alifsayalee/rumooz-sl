r"""ONE stage-X run (PSL_SENTENCE_PLAN.md, Addendum 37) on the frozen stage-B / D / K / W code.

    X.1 (the big word model, a held-out HFAD signer or ALL):
    python -I scripts/psl_sent/x_train_run.py --part x1 --arm p0 --held-out person255 --steps 27658 \
        --points <psl_sent_b_points_v1.npz> --extra <psl_sent_d_extra_v1.npz> --k-points <psl_sent_k_points_v1.npz> \
        --p0-model <P0_pre model.pt> --out <runs>/X1_p0_person255_27658
    X.2 (D1_ALL_seed0_8N whole, PakSign fold Pk, trained half A or B):
    python -I scripts/psl_sent/x_train_run.py --part x2 --fold P3 --half A --steps 3000 \
        --points ... --extra ... --k-points ... --d-model <D1_ALL_seed0_8N model.pt> --out <runs>/X2_D1_P3_A_3000

Inputs are checked as stage D checks them (d_vocab.json extends b_vocab.json, the extra pack agrees with d_words.csv /
d_signers.json and d_signers.json is the D.3 split (w_data.check_w34_inputs), the lists b_sets / b_test2 / b_test5 fit
the stage-B pack (b_data.check_run_inputs)) and as stage K checks PakSign (k_train_run.check_inputs: splits rules,
pack = splits). The stage-D guard of arm D1 on set ALL is b_data.forbidden_for_run(cols, 'B1', ALL, ...) and
d_data.extra_forbidden, unchanged; x_data adds the held-out signer and every clip that is not a training clip.
  x1  training clips = x_data.x1_plan (D1_ALL's single-sign clips minus the held-out signer), read through guarded
      packs; examples = k_data.KComposer over all 6,420 outputs. Arm p0: k_train_run.encoder_from(P0_pre) (SHA-256
      checked; a new output layer drawn after torch.manual_seed(seed)); arm scratch: SignCTC(6,420) drawn after
      torch.manual_seed(seed). The PakSign pack is opened only to decode, after training.
  x2  D1_ALL_seed0_8N loaded WHOLE (strict; SHA-256 and sign list checked); the tests are decoded with it first
      (decoded_before.jsonl); training clips = x_data.x2_plan: the own clips of X.1's ALL run plus the PakSign clips
      of the trained half from the four training signers (the PakSign pack refuses every other clip); examples =
      x_data.XMixComposer (share 0.5); after training the tests again (decoded_after.jsonl).
Training: b_train_run.train (CTC loss with the one sign as label, AdamW 3e-4, ramp-up 5 % then cosine to zero over
--steps, clipping 1.0, batch 32, float32, exactly --steps steps). Tests: k_data.one_sign_scores over all 6,420
outputs; per clip: id, test, signer, person, ref, top-10 tokens and scores, rank of the reference (1-based), the
closed answer (best among the words of x_data.closed_sets, stored once in settings.json); x1 also n_train_people;
x2 T sets also half_top1 (best among the 22 words of the clip's half).

Writes: loss_curve.csv, decoded.jsonl (x2: decoded_before.jsonl and decoded_after.jsonl), settings.json, inputs.json
(input and code hashes), done.json; failed.json on a failure; model.pt only with --save-model (the grid: X.1 ALL).
Exit codes: 0 done, 2 refused, 3 technical failure, 4 a guard fired.
--max-test-clips N (SMOKE / REHEARSAL ONLY): the first N clips of each test set. --smoke-subset N (LOCAL SMOKE ONLY):
only the first N own training clips of each pack are loaded. Both are recorded in settings.json; the GPU grid passes
neither.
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
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, pick_device, sha256, train  # noqa: E402
from rumooz_ml.psl_sent.b_data import (B_FOLDS, F_SETS, F_TEST2, F_TEST5, BGuard, ForbiddenClipError,  # noqa: E402
                                       RefusedError, check_run_inputs, forbidden_for_run, load_vocab_tokens,
                                       pack_columns, read_cslr, read_folds)
from rumooz_ml.psl_sent.c_compose import ALL as C_ALL, sets_with_all  # noqa: E402
from rumooz_ml.psl_sent.d_data import (D_SIGNERS, D_VOCAB, D_WORDS, EXTRA_PACK, check_d_vocab,  # noqa: E402
                                       extra_forbidden)
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.k_data import KComposer, one_sign_scores  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.w_data import check_w34_inputs  # noqa: E402
from rumooz_ml.psl_sent.x_data import (ALL, P0_MODEL, P0_MODEL_SHA256, PLAN, X2_SHARE, X_HALVES,  # noqa: E402
                                       XMixComposer, check_halves, check_spec, check_tests_apart, clip_answer,
                                       closed_sets, halves_doc_from, own_word_clips, people_bin, read_json_file,
                                       run_seed, same_doc, x1_plan, x1_tests, x2_plan, x2_tests)

PACK_B = B.PACK
OWN = B.OWN_FILES | {"done.json", "decoded_before.jsonl", "decoded_after.jsonl"}


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + sorted(HERE.glob("x_*.py")) + \
        [HERE / "k_train_run.py", HERE / "b_train_run.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


# ------------------------------------------------------------------ inputs (stage D's and stage K's checks)
def read_inputs(a) -> dict:
    """Every input check of the run; raises RefusedError. -> the columns, rows, lists, guards and splits."""
    for p in (a.points, a.extra, a.k_points, a.k_splits, a.vocab, a.d_vocab, a.words, a.signers):
        if not Path(p).exists():
            raise RefusedError(f"{p} missing")
    miss = [n for n in (F_SETS, F_TEST2, F_TEST5) if not (Path(a.folds_dir) / n).exists()]
    if miss:
        raise RefusedError(f"list(s) missing in {a.folds_dir}: {miss}")
    problems = []
    b_tokens = load_vocab_tokens(ROOT, a.vocab)
    dv = json.loads(Path(a.d_vocab).read_text(encoding="utf-8"))
    tokens = list(dv["tokens"])
    problems += check_d_vocab(tokens, b_tokens)
    if (dv.get("stage_d") or {}).get("base_vocab_sha256") != sha256(Path(a.vocab)):
        problems.append("d_vocab.json was made from another b_vocab.json")
    signers, wrows, pp = check_w34_inputs(a.extra, a.signers, a.words)
    problems += pp
    erows = [{k: v for k, v in r.items() if k not in ("word", "person")} for r in wrows]
    tok = set(tokens)
    bad_tok = sorted({r["lemma"] for r in erows if r["lemma"] and r["lemma"] not in tok})
    if bad_tok:
        problems.append(f"extra-pack tokens outside d_vocab.json: {bad_tok[:5]}")
    sets, t2, t5 = read_folds(a.folds_dir)
    sets = sets_with_all(sets, {n: s.tokens for n, s in read_cslr(ROOT).items()})
    bcols = pack_columns(a.points)
    problems += check_run_inputs(a.points, a.vocab, bcols, sets, t2, t5)
    ka = SimpleNamespace(points=a.k_points, splits=a.k_splits, protocol="S",
                         fold=a.fold if a.part == "x2" else "P1", arm="K0", init_model=None, any_init_model=True,
                         smoke_model=False)
    sp = K.check_inputs(ka)[0]                    # splits rules, pack = splits (raises RefusedError)
    if problems:
        raise RefusedError("; ".join(problems[:6]))
    d_why = forbidden_for_run(bcols, "B1", C_ALL, sets, t2, t5)      # the stage-D guard of D1 on set ALL
    ewhy = extra_forbidden(erows, signers)
    own = own_word_clips(bcols, erows, d_why, ewhy, tokens)
    return {"tokens": tokens, "signers": signers, "erows": erows, "bcols": bcols, "t5": t5, "sp": sp,
            "d_why": d_why, "ewhy": ewhy, "own": own}


def read_halves(a) -> dict:
    if not Path(a.halves_config).exists():
        raise RefusedError(f"{a.halves_config} missing")
    doc = read_json_file(a.halves_config)
    again = halves_doc_from(a.k_splits, a.d_vocab)
    if not same_doc(doc, again):
        raise RefusedError(f"{a.halves_config} is not what x_data.halves_doc gives for these inputs (rebuild it)")
    bad = check_halves(doc)
    if bad:
        raise RefusedError("x_halves.json: " + "; ".join(bad))
    return doc


def check_model_file(path, want_sha: str, any_model: bool, what: str) -> None:
    if not path or not Path(path).exists():
        raise RefusedError(f"{what} missing: {path}")
    if not any_model and sha256(Path(path)) != want_sha:
        raise RefusedError(f"{path} is not {what} (SHA-256 differs)")


# ------------------------------------------------------------------ models
def load_whole(path, tokens: list[str]) -> tuple[SignCTC, dict]:
    """X.2: the saved model WHOLE (encoder, output layer and the unused reconstruction head; strict). Its sign list
    must be `tokens` in the same order."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    if list(d["tokens"]) != list(tokens):
        raise RefusedError(f"{path}: its sign list is not d_vocab.json's")
    kw = {k: v for k, v in d["model_kwargs"].items() if k != "n_signs"}
    model = SignCTC(len(tokens), **kw)
    model.load_state_dict(d["state_dict"], strict=True)
    info = {"path": str(path), "sha256": sha256(Path(path)), "model_kwargs": d["model_kwargs"], "tokens": len(tokens),
            "name": (d.get("settings") or {}).get("name"), "loaded": "whole (strict)",
            "tensors_loaded": len(d["state_dict"])}
    return model, info


def make_x1_model(a, n_out: int, seed: int) -> tuple[SignCTC, dict, dict | None]:
    """-> (model, model kwargs without n_signs, init info or None)."""
    if a.arm == "p0":
        model, info = K.encoder_from(a.p0_model, n_out, seed)
        kw = {k: v for k, v in info["model_kwargs"].items() if k != "n_signs"}
        if kw:
            raise RefusedError(f"P0_pre has model arguments {kw}; the arms must have the same (stage-D) model")
        return model, kw, info
    torch.manual_seed(seed)
    return SignCTC(n_out), {}, None


# ------------------------------------------------------------------ training data (guarded packs)
def load_clips(path: str, rows: list[dict], forbidden: dict, what: str) -> dict[str, list]:
    pack = PointsPack(path, guard=BGuard(forbidden, forbidden))
    by_tok: dict[str, list] = {}
    for r in rows:
        by_tok.setdefault(r["token"], []).append(prepare(pack.raw(r["key"])))
    del pack
    gc.collect()
    return by_tok


def merge(*dicts) -> dict[str, list]:
    out: dict[str, list] = {}
    for d in dicts:
        for t, cl in d.items():
            out.setdefault(t, []).extend(cl)
    return out


def own_training(a, plan: dict) -> tuple[dict, dict]:
    """The own word clips of the plan through the guarded stage-B and extra packs (--smoke-subset: only the first N
    of each pack). -> (token -> prepared clips, counts)."""
    pr = [r for r in plan["train"] if r["pack"] == "points"]
    er = [r for r in plan["train"] if r["pack"] == "extra"]
    if a.smoke_subset:
        pr, er = pr[:a.smoke_subset], er[:a.smoke_subset]
    t0 = time.time()
    bt = load_clips(a.points, pr, plan["forbidden_points"], "stage-B pack")
    et = load_clips(a.extra, er, plan["forbidden_extra"], "extra pack")
    by_tok = merge(bt, et)
    cnt = {"points_clips_loaded": len(pr), "extra_clips_loaded": len(er), "words_loaded": len(by_tok),
           "seconds": round(time.time() - t0, 1)}
    return by_tok, cnt


def plan_counts(plan: dict) -> dict:
    tr = plan["train"]
    src = {}
    for r in tr:
        src[r["source"]] = src.get(r["source"], 0) + 1
    return {"own_training_clips": len(tr), "own_training_words": len({r["token"] for r in tr}),
            "own_clips_by_source": src, "own_training_people": len({(r["source"], r["person"]) for r in tr}),
            "forbidden_points": len(plan["forbidden_points"]), "forbidden_extra": len(plan["forbidden_extra"])}


# ------------------------------------------------------------------ decoding (unguarded packs, never while training)
@torch.no_grad()
def answer(model, feats: np.ndarray, tokens: list[str], device, ref_i: int, closed_idx, extra_closed=None) -> dict:
    x = torch.from_numpy(np.ascontiguousarray(feats))[None].to(device)
    logits, ol = model(x, torch.tensor([len(feats)], device=device))
    logp = logits[0, :int(ol[0])].float().log_softmax(-1).cpu().numpy()
    return clip_answer(one_sign_scores(logp), tokens, ref_i, closed_idx, extra_closed)


@torch.no_grad()
def decode_tests(model, a, tests: dict, closed: dict, tokens: list[str], device, people: dict | None = None,
                 halves: dict | None = None) -> list[dict]:
    """Every test clip (the first --max-test-clips of each set), one pack open at a time."""
    model.eval()
    idx = {t: i for i, t in enumerate(tokens)}
    cidx = {name: [idx[w] for w in ws] for name, ws in closed.items()}
    hidx = {h: [idx[w] for w in halves[h]] for h in ("A", "B")} if halves else {}
    todo = []
    for name, items in tests.items():
        todo += items[:a.max_test_clips] if a.max_test_clips else items
    paths = {"points": a.points, "extra": a.extra, "k_points": a.k_points}
    got = {}
    for pk in ("points", "extra", "k_points"):
        mine = [it for it in todo if it["pack"] == pk]
        if not mine:
            continue
        pack = PointsPack(paths[pk])
        for it in mine:
            feats = to_features(prepare(pack.raw(it["id"])).seq)
            extra = None
            if halves and it["test"] in ("T1", "T2", "T3"):
                extra = {"half_top1": hidx["A"] if it["ref"] in halves["A"] else hidx["B"]}
            r = {"test": it["test"], "id": it["id"], "signer": it["signer"], "person": it["person"], "ref": it["ref"],
                 "word": it["word"]}
            r.update(answer(model, feats, tokens, device, idx[it["ref"]], cidx[it["test"]], extra))
            r["n_frames"] = int(len(feats))
            if people is not None:
                r["n_train_people"] = int(people.get(it["ref"], 0))
            got[(it["test"], it["id"])] = r
        del pack
        gc.collect()
    return [got[(it["test"], it["id"])] for it in todo]


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def quick(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        b = out.setdefault(r["test"], [0, 0, 0])
        b[0] += 1
        b[1] += int(r["rank"]) == 1
        b[2] += r["closed_top1"] == r["ref"]
    return {k: f"top-1 {v[1]}/{v[0]}, closed {v[2]}/{v[0]}" for k, v in out.items()}


# ------------------------------------------------------------------ the run
def spec_ab(a) -> tuple[str, str]:
    return (str(a.arm), str(a.held_out)) if a.part == "x1" else (str(a.fold), str(a.half))


def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    x, y = spec_ab(a)
    try:
        check_spec(a.part, x, y)
    except (ValueError, TypeError) as e:
        raise RefusedError(str(e)) from e
    if a.save_model and not (a.part == "x1" and y == ALL):
        raise RefusedError("--save-model: only X.1's ALL run saves its model")
    ins = read_inputs(a)
    tokens = ins["tokens"]
    halves = None
    if a.part == "x1":
        if a.arm == "p0":
            check_model_file(a.p0_model, P0_MODEL_SHA256, a.any_init_model, "P0_pre's model.pt")
        plan = x1_plan(ins["own"], ins["bcols"], ins["d_why"], ins["ewhy"], y)
        tests = x1_tests(ins["bcols"], ins["erows"], ins["signers"], ins["t5"], ins["sp"], tokens, y)
        closed = closed_sets(tests, "x1")
        check_tests_apart([r["key"] for r in plan["train"]], tests)
    else:
        check_model_file(a.d_model, K.D_MODEL_SHA256, a.any_init_model, "D1_ALL_seed0_8N's model.pt")
        halves = read_halves(a)
        plan = x2_plan(ins["own"], ins["sp"], halves, x, y)
        plan.update(forbidden_points=x1_plan(ins["own"], ins["bcols"], ins["d_why"], ins["ewhy"], ALL)["forbidden_points"],
                    forbidden_extra=dict(ins["ewhy"]))
        tests = x2_tests(ins["sp"], ins["erows"], ins["signers"], halves, x, y)
        closed = closed_sets(tests, "x2", halves)
        check_tests_apart([r["key"] for r in plan["train"]] + plan["pak_train"], tests)
    seed = run_seed(a.part, x, y) if a.seed is None else a.seed
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in OWN]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    counts = plan_counts(plan)
    rows_before = None
    if a.part == "x2":
        model, init = load_whole(a.d_model, tokens)
        kw = {k: v for k, v in init["model_kwargs"].items() if k != "n_signs"}
        model = model.to(device)
        t0 = time.time()
        rows_before = decode_tests(model, a, tests, closed, tokens, device, halves=halves)
        print(f"before (the start model, {time.time() - t0:.0f} s):", json.dumps(quick(rows_before)), flush=True)
    by_tok, loaded = own_training(a, plan)
    if a.part == "x1":
        comp = KComposer(by_tok, tokens, a.max_len, seed,
                         forbidden_keys=set(plan["forbidden_points"]) | set(plan["forbidden_extra"]))
        hk = [it["ref"] for it in tests.get("heldout", [])]
        info = dict(counts, **loaded, held_out=y, composer_words=len(comp.single_tokens),
                    heldout_test_clips=len(hk), heldout_test_words=len(set(hk)),
                    heldout_words_by_training_people={lab: sum(1 for w in set(hk)
                                                               if people_bin(plan["people"].get(w, 0)) == lab)
                                                      for lab in ("0", "1", "2", "3+")})
    else:
        fp = plan["forbidden_paksign"]
        kpack = PointsPack(a.k_points, guard=BGuard(fp, fp))
        pak: dict[str, list] = {}
        for k in plan["pak_train"]:
            pak.setdefault(plan["pak_target"][k], []).append(prepare(kpack.raw(k)))
        del kpack
        gc.collect()
        forb = set(plan["forbidden_points"]) | set(plan["forbidden_extra"]) | set(fp)
        comp = XMixComposer(by_tok, pak, tokens, a.max_len, seed, forbidden_keys=forb, share=X2_SHARE)
        info = dict(counts, **loaded, composer_words=len(comp.single_tokens), paksign_training_clips=len(plan["pak_train"]),
                    paksign_training_words=len(pak), paksign_training_signers=sorted(
                        {ins["sp"]["clips"][k]["signer"] for k in plan["pak_train"]}),
                    forbidden_paksign=len(fp), trained_words=plan["trained_words"], share=X2_SHARE)
    info["test_clips"] = {n: len(v) for n, v in tests.items()}
    info["smoke_subset"] = a.smoke_subset
    print("training data:", json.dumps({k: v for k, v in info.items() if k != "trained_words"}), flush=True)
    if a.part == "x1":
        model, kw, init = make_x1_model(a, len(tokens), seed)
        model = model.to(device)
    out.mkdir(parents=True)
    torch.manual_seed(seed)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, stats = [], {"redrawn_too_long": 0, "kinds": {}}
    t_train0 = time.time()
    d = train(model, loader, a.steps, device, False, curve, stats, a.log_every)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_train0
    del loader, comp, by_tok
    gc.collect()
    name = a.name or out.name
    settings = {"stage": "X", "plan": PLAN, "name": name, "part": a.part, "seed": seed, "steps": a.steps,
                "batch": a.batch, "max_len": a.max_len, "amp": False, "workers": a.workers, "lr": B.LR,
                "weight_decay": B.WEIGHT_DECAY, "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP,
                "schedule": "b_train_run.lr_factor(step, total=steps): ramp-up 5 %, cosine to zero",
                "variation": "k_data.KComposer (arm D1 kind single)" if a.part == "x1" else
                             "x_data.XMixComposer (coin 0.5: PakSign or own; then KComposer's compose / variation)",
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "init": init, "data": info, "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "steps_per_second": round(a.steps / max(t_train, 1e-9), 3), "model_saved": bool(a.save_model),
                "closed_sets": closed, "max_test_clips": a.max_test_clips, "smoke_subset": a.smoke_subset}
    if a.part == "x1":
        settings.update({"arm": a.arm, "held_out": y})
    else:
        settings.update({"fold": x, "half": y, "arm": "D1_whole", "halves": {"A": halves["A"], "B": halves["B"]}})
    if a.save_model:
        torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                    "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    t0 = time.time()
    if a.part == "x1":
        rows = decode_tests(model, a, tests, closed, tokens, device, people=plan["people"])
        write_rows(out / "decoded.jsonl", rows)
        settings["n_decoded"] = len(rows)
    else:
        rows = decode_tests(model, a, tests, closed, tokens, device, halves=halves)
        write_rows(out / "decoded_before.jsonl", rows_before)
        write_rows(out / "decoded_after.jsonl", rows)
        settings["n_decoded"] = {"before": len(rows_before), "after": len(rows)}
        print("after:", json.dumps(quick(rows)), flush=True)
    settings["test_counts"] = {n: {"clips": len(v), "decoded": min(len(v), a.max_test_clips or len(v))}
                               for n, v in tests.items()}
    settings["decode_seconds"] = round(time.time() - t0, 1)
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    inputs = {n: {"path": str(p), "sha256": sha256(Path(p))} for n, p in
              (("points", a.points), ("extra", a.extra), ("k_points", a.k_points), ("k_splits", a.k_splits),
               ("b_vocab", a.vocab), ("d_vocab", a.d_vocab), ("d_words", a.words), ("d_signers", a.signers))}
    inputs["lists"] = {n: sha256(Path(a.folds_dir) / n) for n in (F_SETS, F_TEST2, F_TEST5)}
    inputs["cslr_glosses"] = sha256(ROOT / "configs/psl_sent/cslr_glosses.csv")
    if a.part == "x2":
        inputs["halves_config"] = {"path": str(a.halves_config), "sha256": sha256(Path(a.halves_config))}
    inputs["init_model"] = {"path": init["path"], "sha256": init["sha256"]} if init else None
    inputs["code"] = code_hashes()
    if a.save_model:
        inputs["model_pt_sha256"] = sha256(out / "model.pt")
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; {a.steps} steps in {t_train:.0f} s "
          f"({settings['steps_per_second']} steps/s); decoded {settings['n_decoded']}; kinds {stats['kinds']}",
          flush=True)
    if a.part == "x1":
        print("tests:", json.dumps(quick(rows)), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["x1", "x2"], required=True)
    ap.add_argument("--arm", default=None, help="x1: p0 or scratch")
    ap.add_argument("--held-out", default=None, help="x1: hfad_m1, person205, person255, ALL or HFAD3")
    ap.add_argument("--fold", default=None, help="x2: held-out PakSign signer P1..P5")
    ap.add_argument("--half", default=None, help="x2: the trained half A or B")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: x1 -> 0; x2 Pk -> k - 1")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--points", default=str(ROOT / PACK_B), help="the stage-B pack")
    ap.add_argument("--extra", default=str(ROOT / EXTRA_PACK), help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--k-points", default=str(ROOT / K.PACK), help="the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / K.SPLITS))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--d-vocab", default=str(ROOT / D_VOCAB))
    ap.add_argument("--words", default=str(ROOT / D_WORDS))
    ap.add_argument("--signers", default=str(ROOT / D_SIGNERS))
    ap.add_argument("--folds-dir", default=str(ROOT / B_FOLDS))
    ap.add_argument("--halves-config", default=str(ROOT / X_HALVES))
    ap.add_argument("--p0-model", default=str(ROOT / P0_MODEL), help="x1 arm p0: P0_pre's model.pt")
    ap.add_argument("--d-model", default=str(ROOT / K.D_MODEL), help="x2: D1_ALL_seed0_8N's model.pt")
    ap.add_argument("--any-init-model", action="store_true", help="TESTS ONLY: skip the start model's SHA-256 check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-model", action="store_true", help="also write model.pt (the grid: X.1 ALL)")
    ap.add_argument("--max-test-clips", type=int, default=0, help="SMOKE / REHEARSAL ONLY: first N clips per test set")
    ap.add_argument("--smoke-subset", type=int, default=0, help="LOCAL SMOKE ONLY: first N own clips of each pack")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.part == "x1" and (a.arm is None or a.held_out is None or a.fold is not None or a.half is not None):
        ap.error("--part x1 needs --arm and --held-out (and no --fold / --half)")
    if a.part == "x2" and (a.fold is None or a.half is None or a.arm is not None or a.held_out is not None):
        ap.error("--part x2 needs --fold and --half (and no --arm / --held-out)")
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
