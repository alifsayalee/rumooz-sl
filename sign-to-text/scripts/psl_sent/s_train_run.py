r"""ONE stage-S run (PSL_SENTENCE_PLAN.md, Addendum 21): S0 (arm D1 unchanged, control) or S1 (arm D1 + the kind
sent_real, real psl.org.pk sentences of the T group), both starting from the demo model.

    python -I scripts/psl_sent/s_train_run.py --arm S1 --seed 0 --steps 27658 --name S1_ALL_seed0_2N \
        --init <D1_ALL_seed0_8N/model.pt> --batch 32 --max-len 600 --points <psl_sent_b_points_v1.npz> \
        --extra <psl_sent_d_extra_v1.npz> --pool-dir configs/psl_sent/c_pools --d-pool-dir configs/psl_sent/d_pools \
        --n-sentences 500000 --out <runs>/S1_ALL_seed0_2N

Everything is stage D's (scripts/psl_sent/d_train_run.py, imported, not changed): the same inputs and their checks,
the same four written-sentence lists (2,000,000 sentences for seed 0), the same W34 guard, the same model, loss,
optimiser, batch and schedule SHAPE (5 % linear warm-up, then cosine to 0 over --steps). Differences:
  - --init: every weight of the given model.pt is loaded (strict; the same sign list, so the output layer is kept;
    refused when its sign list is not configs/psl_sent/d_vocab.json); the model is built from the init file's own
    model_kwargs;
  - the peak learning rate is one third of stage D's (b_train_run.LR / 3);
  - S1: the pack is read through a guard whose forbidden list is stage D's (b_data.forbidden_for_run: every
    psl.org.pk clip) minus exactly the T clips of configs/psl_sent/s_split.json; the composer is
    s_compose.SComposer built on stage D's D1 composer. S0 builds stage D's D1 composer and nothing else.
  - the split file is checked at run start: it must be what s_data.make_split gives for the draft, the twins, the
    sign list and the pack (refused, exit 2, otherwise);
  - decoding: everything d_train_run.decode decodes (tests 2, 4, 5, 6 as stage C on set ALL, tests 7, 8, 9), test 3
    restricted to the psl.org.pk clips whose sentence is in none of T, U, X (group `other` of the split), and
      test10  every clip of a U sentence, whole, ref = its draft label;
      test11  every clip of an X sentence (twins), whole, ref = its draft label.
Exit codes as stage D: 0 done, 2 refused (nothing written), 3 technical failure, 4 guard stop.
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
from torch import nn  # noqa: E402

import b_train_run as B  # noqa: E402
import c_train_run as CT  # noqa: E402
import d_train_run as DT  # noqa: E402
from b_train_run import ExampleSet, TechnicalFailure, _failed, collate, pick_device, sha256  # noqa: E402
from rumooz_ml.psl_sent.b_data import (B_FOLDS, F_SETS, F_TEST2, F_TEST5, BannedRunError, BGuard,  # noqa: E402
                                       ForbiddenClipError, RefusedError, forbidden_for_run, pack_columns)
from rumooz_ml.psl_sent.c_compose import ALL, PIECES  # noqa: E402
from rumooz_ml.psl_sent.d_data import D_SIGNERS, D_VOCAB, D_WORDS, EXTRA_PACK  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.s_compose import S_ARMS, SComposer  # noqa: E402
from rumooz_ml.psl_sent.s_data import (GLOSS_DRAFT, S_SPLIT, TWINS, fesf_clips, keys_of, make_split,  # noqa: E402
                                       read_gloss, read_split, same_split, sentence_of_key, split_groups, twin_ids)

LR_DIVISOR = 3
PEAK_LR = B.LR / LR_DIVISOR


def code_hashes() -> dict:
    h = DT.code_hashes()
    for p in (Path(__file__).resolve(), HERE / "d_train_run.py", ROOT / "rumooz_ml/psl_sent/s_compose.py",
              ROOT / "rumooz_ml/psl_sent/s_data.py"):
        h[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256(p)
    return h


# ------------------------------------------------------------------ the split
def check_split(a) -> tuple[dict, list[str]]:
    """(split document, problems). The file must equal the rule's output on the current inputs."""
    problems = []
    for p in (a.split, a.gloss, a.twins, a.d_vocab):
        if not Path(p).exists():
            problems.append(f"{p} missing")
    if problems:
        return {}, problems
    doc = read_split(a.split)
    tokens = json.loads(Path(a.d_vocab).read_text(encoding="utf-8"))["tokens"]
    with np.load(a.points, allow_pickle=False) as z:
        clips = fesf_clips(z["key"], z["source"])
    try:
        again = make_split(read_gloss(a.gloss), tokens, twin_ids(a.twins), clips)
    except ValueError as e:
        return doc, [f"the split rule fails on the current inputs: {e}"]
    diff = same_split(doc, again)
    if diff:
        problems.append(f"{a.split} is not the S.1 split of the current draft / twins / sign list / pack: {diff[:3]}")
    return doc, problems


def s_forbidden(why: dict, doc: dict, cols: dict) -> dict:
    """Stage D's forbidden list minus exactly the T clips; checks that every other psl.org.pk clip stays on it."""
    t_keys = keys_of(doc, "T")
    fesf = {str(k) for k, s in zip(cols["key"], cols["source"]) if str(s) == "fesf"}
    if not t_keys <= fesf:
        raise RefusedError(f"T clips that are not psl.org.pk clips of the pack: {sorted(t_keys - fesf)[:3]}")
    if not fesf <= set(why):
        raise RefusedError("stage D's forbidden list does not hold every psl.org.pk clip")
    out = {k: v for k, v in why.items() if k not in t_keys}
    left = fesf - t_keys
    if not left <= set(out) or set(out) & t_keys:
        raise ForbiddenClipError("the stage-S forbidden list is wrong")
    return out


def build(a, arm: str, seed: int):
    """-> (composer, tokens, info). S0: stage D's D1 composer. S1: the same, plus the T clips through the S guard."""
    doc, problems = check_split(a)
    if problems:
        raise RefusedError("; ".join(problems))
    comp, tokens, info = DT.build(a, "D1", seed)
    info["split"] = {"file": Path(a.split).name, "sha256": sha256(Path(a.split)), "counts": doc["counts"]}
    if arm == "S0":
        return comp, tokens, info
    cols = pack_columns(a.points)
    sets, t2, t5 = CT.read_lists(a)
    why_d = forbidden_for_run(cols, "B1", ALL, sets, t2, t5)          # what stage D's run refuses
    why = s_forbidden(why_d, doc, cols)
    pack = PointsPack(a.points, guard=BGuard(why, why))
    groups = split_groups(doc)
    sent_clips, labels = {}, {}
    for sid, e in groups["T"].items():
        for k in e["clips"]:
            if sentence_of_key(k) != sid:
                raise ForbiddenClipError(f"split: clip {k} filed under sentence {sid}")
            sent_clips.setdefault(sid, []).append(prepare(pack.raw(k)))
        labels[sid] = tuple(e["label"])
    del pack
    s = SComposer(comp, sent_clips, labels, keys_of(doc, "T"), list(groups["T"]), why)
    info["sent_real"] = dict(s.sent_summary(), forbidden_clips_s=len(why),
                             fesf_clips_still_forbidden=sum(1 for k in why if k.startswith("fesf/")))
    print("sent_real:", json.dumps(info["sent_real"]), flush=True)
    return s, tokens, info


# ------------------------------------------------------------------ the model
def load_init(path: str | Path, tokens: list[str]) -> tuple[SignCTC, dict]:
    """The init model with every weight loaded (strict). RefusedError when its sign list is not `tokens`."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    if list(d["tokens"]) != list(tokens):
        raise RefusedError(f"the init model's sign list ({len(d['tokens'])} outputs) is not the run's ({len(tokens)})")
    kw = dict(d["model_kwargs"])
    if kw.get("n_signs") != len(tokens):
        raise RefusedError(f"init model_kwargs n_signs {kw.get('n_signs')} != {len(tokens)}")
    model = SignCTC(**kw)
    missing, unexpected = model.load_state_dict(d["state_dict"], strict=True)
    sd = model.state_dict()
    if set(sd) != set(d["state_dict"]) or any(not torch.equal(sd[k], d["state_dict"][k]) for k in sd):
        raise TechnicalFailure("the init weights were not all taken over")
    info = {"path": str(path), "sha256": sha256(Path(path)), "model_kwargs": kw, "tensors": len(sd),
            "numbers": int(sum(v.numel() for v in sd.values())),
            "init_settings": {k: (d.get("settings") or {}).get(k) for k in ("name", "arm", "steps", "seed", "stage")}}
    return model, info


def train(model, loader, steps, device, amp, curve, stats, log_every, peak_lr=PEAK_LR):
    """b_train_run.train with the peak learning rate as a parameter (same optimiser, schedule shape, clip, loss)."""
    total = int(steps)
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=B.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: B.lr_factor(s, total))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch.amp, "GradScaler") else \
        torch.cuda.amp.GradScaler(enabled=amp)
    model.train()
    acc, n_acc, done, t0 = 0.0, 0, 0, time.time()
    for step, (x, lens, tgt, tl, kinds, redraws) in enumerate(loader):
        if step >= steps:
            break
        stats["redrawn_too_long"] += int(redraws)
        for k in kinds:
            stats["kinds"][k] = stats["kinds"].get(k, 0) + 1
        x, lens = x.to(device), lens.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits, ol = model(x, lens)
            loss = ctc(logits.float().log_softmax(-1).transpose(0, 1), tgt.to(device), ol, tl.to(device))
        if not torch.isfinite(loss):
            raise TechnicalFailure(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), B.GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        sched.step()
        acc += float(loss.detach())
        n_acc += 1
        done = step + 1
        if done % log_every == 0 or done == steps:
            curve.append((done, acc / n_acc, sched.get_last_lr()[0]))
            print(f"step {done}/{steps} loss {acc / n_acc:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{done / max(1e-9, time.time() - t0):.2f} steps/s, re-drawn {stats['redrawn_too_long']}", flush=True)
            acc, n_acc = 0.0, 0
    if n_acc:
        curve.append((done, acc / n_acc, sched.get_last_lr()[0]))
    return done


# ------------------------------------------------------------------ tests 10 and 11, restricted test 3
def s_test_items(points: str, doc: dict, pack=None) -> list[dict]:
    """[{'test', 'id', 'group', 'ref', 'feats'}]: test10 = every U clip, test11 = every X clip, read whole (as test 3
    reads its clips), ref = the draft label. Unguarded pack (decoding only)."""
    pack = pack or PointsPack(points)
    out = []
    for test, g in (("test10", "U"), ("test11", "X")):
        for e in sorted(split_groups(doc)[g].values(), key=lambda e: int(e["id"])):
            for k in e["clips"]:
                out.append({"test": test, "id": k, "group": f"fesf:{e['id']}", "ref": list(e["label"]),
                            "feats": to_features(prepare(pack.raw(k)).seq)})
    return out


def restrict_test3(rows: list[dict], doc: dict) -> tuple[list[dict], int]:
    """Drops the test-3 rows of sentences in T, U or X. -> (rows, number dropped)."""
    other = keys_of(doc, "other")
    keep = [r for r in rows if r["test"] != "test3" or r["id"] in other]
    return keep, len(rows) - len(keep)


@torch.no_grad()
def decode(model, a, tokens, device, with_test8: bool, doc: dict):
    rows = DT.decode(model, a, tokens, device, with_test8)
    rows, dropped = restrict_test3(rows, doc)
    model.eval()
    for it in s_test_items(a.points, doc):
        rows.append({"test": it["test"], "id": it["id"], "sentence": None, "group": it["group"], "ref": it["ref"],
                     "hyp": CT.run_model(model, it["feats"], tokens, device), "n_frames": len(it["feats"])})
    return rows, dropped


# ------------------------------------------------------------------ the run
def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    CT.read_lists(a)
    if not Path(a.init).exists():
        raise RefusedError(f"init model {a.init} missing")
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in B.OWN_FILES]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    t_start = time.time()
    device = pick_device(a.device)
    torch.manual_seed(a.seed)
    tokens0 = json.loads(Path(a.d_vocab).read_text(encoding="utf-8"))["tokens"]
    model, init_info = load_init(a.init, tokens0)               # refuses before the data is built
    comp, tokens, info = build(a, a.arm, a.seed)
    if list(tokens) != list(tokens0):
        raise RefusedError("the run's sign list differs from d_vocab.json")
    model = model.to(device)
    info["diagnostics_first_examples"] = DT.diagnostics(comp, a.diag_examples) if a.diag_examples else None
    print("diagnostics:", json.dumps(info["diagnostics_first_examples"]), flush=True)
    out.mkdir(parents=True)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, stats = [], {"redrawn_too_long": 0, "kinds": {}}
    d = train(model, loader, a.steps, device, a.amp, curve, stats, a.log_every, PEAK_LR)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_start
    del loader, comp
    kw = init_info["model_kwargs"]
    smoke = set(kw) != {"n_signs"}
    settings = {"stage": "S", "name": a.name or out.name, "arm": a.arm, "recipe": "D1" if a.arm == "S0" else
                "D1 + sent_real 0.10 (from written)", "set": ALL, "seed": a.seed, "steps": a.steps, "batch": a.batch,
                "max_len": a.max_len, "amp": a.amp, "workers": a.workers, "smoke_model": smoke,
                "n_sentences": a.n_sentences, "n_sentence_lists": len(info["sentence_lists"]),
                "n_sentences_total": info["sentences_total"], "init": init_info,
                "lr": PEAK_LR, "lr_stage_d": B.LR, "lr_divisor": LR_DIVISOR, "weight_decay": B.WEIGHT_DECAY,
                "warmup_frac": B.WARMUP_FRAC, "grad_clip": B.GRAD_CLIP, "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "data": info, "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1),
                "test8_dropped": bool(info["wlpsl_findings"])}
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings, "model_kwargs": kw},
               out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    doc = read_split(a.split)
    rows, dropped = decode(model, a, tokens, device, not info["wlpsl_findings"], doc)
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows)
    settings["test3_rows_dropped_in_T_U_X"] = dropped
    settings["decoded_per_test"] = {t: sum(1 for r in rows if r["test"] == t) for t in sorted({r["test"] for r in rows})}
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    fd = Path(a.folds_dir)
    inputs = {"points": {"path": str(a.points), "sha256": sha256(Path(a.points))},
              "extra_points": {"path": str(a.extra), "sha256": sha256(Path(a.extra))},
              "vocab": {"path": str(a.vocab), "sha256": sha256(Path(a.vocab))},
              "d_vocab": {"path": str(a.d_vocab), "sha256": sha256(Path(a.d_vocab))},
              "words": sha256(Path(a.words)), "signers": sha256(Path(a.signers)),
              "split": {"path": str(a.split), "sha256": sha256(Path(a.split))},
              "gloss": sha256(Path(a.gloss)), "twins": sha256(Path(a.twins)),
              "init": {"path": str(a.init), "sha256": init_info["sha256"]},
              "lists": {n: sha256(fd / n) for n in (F_SETS, F_TEST2, F_TEST5)},
              "sentence_lists": [{"file": x["file"], "sha256": x["sha256"]} for x in info["sentence_lists"]],
              "pieces": {"path": str(a.pieces), "sha256": info["pieces"]["sha256"]},
              "labels": {p: sha256(ROOT / p) for p in ("configs/psl_sent/cslr_glosses.csv",
                                                      "data/manifests/psl_word_table.csv")},
              "code": code_hashes()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s; decoded {settings['decoded_per_test']}; "
          f"example kinds {stats['kinds']}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(S_ARMS), required=True)
    ap.add_argument("--set", choices=[ALL], default=ALL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--init", required=True, help="model.pt to start from (D1_ALL_seed0_8N)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="refused unless --force-amp (the plan runs without AMP)")
    ap.add_argument("--force-amp", action="store_true")
    ap.add_argument("--points", default=str(ROOT / B.PACK))
    ap.add_argument("--extra", default=str(ROOT / EXTRA_PACK))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--d-vocab", default=str(ROOT / D_VOCAB))
    ap.add_argument("--words", default=str(ROOT / D_WORDS))
    ap.add_argument("--signers", default=str(ROOT / D_SIGNERS))
    ap.add_argument("--split", default=str(ROOT / S_SPLIT))
    ap.add_argument("--gloss", default=str(ROOT / GLOSS_DRAFT))
    ap.add_argument("--twins", default=str(ROOT / TWINS))
    ap.add_argument("--folds-dir", default=str(ROOT / B_FOLDS))
    ap.add_argument("--pool-dir", default=str(ROOT / "configs/psl_sent/c_pools"))
    ap.add_argument("--d-pool-dir", default=str(ROOT / DT.D_POOLS))
    ap.add_argument("--n-sentences", type=int, default=500_000, help="written sentences used from EACH list")
    ap.add_argument("--pieces", default=str(ROOT / PIECES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--diag-examples", type=int, default=DT.DIAG_EXAMPLES)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.amp and not a.force_amp:
        print("REFUSED: --amp (the plan runs in float32; add --force-amp to override)", flush=True)
        return 2
    if a.amp and not (a.device.startswith("cuda") or (a.device == "auto" and torch.cuda.is_available())):
        a.amp = False
    try:
        return run(a)
    except RefusedError as e:
        print(f"REFUSED: {e}", flush=True)
        return 2
    except (ForbiddenClipError, BannedRunError) as e:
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
