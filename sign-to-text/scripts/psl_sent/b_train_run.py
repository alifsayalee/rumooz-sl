r"""ONE stage-B run (PSL_SENTENCE_PLAN.md, Addendum 7 v2, B.4): arm B0 (no held-out set) or B1 on R1 / R2 / R3, seed.

    python -I scripts/psl_sent/b_train_run.py --arm B1 --set R1 --seed 0 --steps N --batch 32 --max-len 600 \
        --points <psl_sent_b_points_v1.npz> --out <runs>/B1_R1_seed0
    python -I scripts/psl_sent/b_train_run.py --arm B0 --seed 0 --steps N ... --out <runs>/B0_seed0

Training: CTC, AdamW lr 3e-4, ramp-up over 5 % of the steps then cosine to zero, gradient clipping 1.0, exactly N
steps (stage A's schedule); model = stage A's (model.SignCTC), output layer as wide as configs/psl_sent/b_vocab.json.
Examples: rumooz_ml/psl_sent/b_compose.BComposer; written sentences from the pool FILE of the run's seed
(configs/psl_sent/b_pools/b_pool_seed<k>.json.gz, made once on the laptop by b_sentence_pool.py). At the start it
refuses (exit 2, nothing written) when b_sets.json was made from another pack, a test-2 / test-5 id is not in the
pack, b_vocab.json and the pack come from different clip indexes, the freeze gate is not passed, or the pool was
made for another vocabulary / pack. Every clip a run must not train on (b_data.
forbidden_for_run: HFAD real sentences, all psl.org.pk sentences, test-5 second repetitions, and for B1 the held-out
sentences and the test-2 clips, for B0 every real clip) is refused by the guarded pack (raises).
Then, with an UNGUARDED pack opened only after training, it decodes and writes raw outputs (no score):
  decoded.jsonl  test 'cslr' (B0: all 652 clips) or 'test1' + 'test2' (B1); 'test3' (all psl.org.pk sentence clips),
                 'test4' (HFAD real sentences with a sign list, lemmas), 'test5' (held-out second repetitions)
  model.pt       state dict + tokens + settings + model arguments (torch.save), written right after training,
                 before decoding; loads with torch.load(weights_only=True)
  loss_curve.csv, settings.json, inputs.json (SHA-256 of pack, vocabulary, lists, labels, word table, code), done.json
Exit codes: 0 done, 2 refused (an input check above, a missing list, a label outside the vocabulary, a folder
holding other files, timing without GPU, --amp without --force-amp), 3 technical failure, 4 a guard fired.
Timing mode: --timing [--minutes 40]: arm B1 on R1, seed 0, no test loader, prints steps, steps/s, loss; no model kept.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from rumooz_ml.psl_sent.b_compose import BComposer  # noqa: E402
from rumooz_ml.psl_sent.b_data import (B_FOLDS, F_SETS, F_TEST2, F_TEST5, WHOLE_VIDEO_FLAGS,  # noqa: E402
                                       BannedRunError, BGuard, ForbiddenClipError, RefusedError, check_run_inputs,
                                       forbidden_for_run, load_vocab_tokens, make_ban, pack_columns, read_cslr,
                                       read_folds)
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.model import SignCTC, greedy_decode, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.tight import tight_cut_raw  # noqa: E402

LR, WEIGHT_DECAY, WARMUP_FRAC, GRAD_CLIP = 3e-4, 0.01, 0.05, 1.0
TIMING_NOMINAL_STEPS = 20000
PACK = "kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz"
OWN_FILES = {"decoded.jsonl", "loss_curve.csv", "settings.json", "inputs.json", "failed.json", "model.pt"}


class TechnicalFailure(RuntimeError):
    pass


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hashes() -> dict:
    files = sorted((ROOT / "rumooz_ml" / "psl_sent").glob("*.py")) + [ROOT / "rumooz_ml" / "metrics.py",
                                                                       Path(__file__).resolve()]
    files += [ROOT / p for p in ("scripts/psl_sent/b_sentence_pool.py", "scripts/psl_sent/sentences.py",
                                 "scripts/psl_sent/sent_common.py", "scripts/psl_sent/sent_lexicon.py",
                                 "scripts/psl_sent/sent_vocab.py")]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files if p.exists()}


# ------------------------------------------------------------------ data
class ExampleSet(torch.utils.data.Dataset):
    def __init__(self, comp: BComposer, n_items: int):
        self.c, self.n = comp, int(n_items)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        f, toks, kind, redraws = self.c.example_counted(i, 0)
        return f, self.c.labels(toks), kind, redraws


def collate(batch):
    lens = torch.tensor([len(b[0]) for b in batch], dtype=torch.long)
    x = torch.zeros(len(batch), int(lens.max()), batch[0][0].shape[1])
    for i, b in enumerate(batch):
        x[i, :len(b[0])] = torch.from_numpy(b[0])
    tgt = torch.tensor([t for b in batch for t in b[1]], dtype=torch.long)
    tl = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    kinds = [b[2] for b in batch]
    return x, lens, tgt, tl, kinds, sum(b[3] for b in batch)


def lr_factor(step: int, total: int) -> float:
    warm = max(1, int(round(WARMUP_FRAC * total)))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


def train(model, loader, steps, device, amp, curve, stats, log_every, deadline=None, schedule_steps=None):
    total = int(schedule_steps or steps)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch.amp, "GradScaler") else \
        torch.cuda.amp.GradScaler(enabled=amp)
    model.train()
    acc, n_acc, done, t0 = 0.0, 0, 0, time.time()
    for step, (x, lens, tgt, tl, kinds, redraws) in enumerate(loader):
        if step >= steps or (deadline is not None and time.time() >= deadline):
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
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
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


def build(a, arm: str, rset: str | None, seed: int):
    """Guarded training data. Returns (composer, tokens, info). Raises RefusedError (exit 2) when the lists, the
    vocabulary or the sentence pool were made for another pack / clip index, or the freeze gate is not passed."""
    from b_sentence_pool import pool_path, read_pool
    cs = read_cslr(ROOT)
    missing = [n for n in (F_SETS, F_TEST2, F_TEST5) if not (Path(a.folds_dir) / n).exists()]
    if missing:
        raise RefusedError(f"list(s) missing in {a.folds_dir}: {missing}; run b_make_test_lists.py first")
    sets, t2, t5 = read_folds(a.folds_dir)
    tokens = load_vocab_tokens(ROOT, a.vocab)
    cols = pack_columns(a.points)
    problems = check_run_inputs(a.points, a.vocab, cols, sets, t2, t5)
    pp = pool_path(a.pool_dir, seed)
    if not pp.exists():
        problems.append(f"sentence pool {pp} missing: run b_sentence_pool.py")
        pool = None
    else:
        pool = read_pool(pp)
        if pool.get("vocab_sha256") != sha256(Path(a.vocab)) or pool.get("pack_sha256") != sha256(Path(a.points)):
            problems.append(f"sentence pool {pp.name} was made for another vocabulary or pack: run b_sentence_pool.py")
    if problems:
        raise RefusedError("; ".join(problems))
    why = forbidden_for_run(cols, arm, rset, sets, t2, t5)
    guard = BGuard(why, why)
    pack = PointsPack(a.points, guard=guard)
    tok = set(tokens)
    clips_by_lemma, tight, n_tight = {}, {}, 0
    real_clips: dict[int, list] = {}
    train_sents = set(sets["sets"][rset]["training"]) if rset else set()
    whole = set()
    for k, s, lem, g, fl in zip(cols["key"], cols["source"], cols["lemma"], cols["group"], cols["flags"]):
        k, s, lem, g = str(k), str(s), str(lem), str(g)
        if k in why:
            continue
        if s in ("dict", "hfad") and lem in tok:
            raw = pack.raw(k)
            c = prepare(raw)
            tc = tight_cut_raw(raw)
            tight[k] = None if tc.fallback else (c.prepared.to25(tc.start), c.prepared.to25(tc.end))
            n_tight += tight[k] is not None
            clips_by_lemma.setdefault(lem, []).append(c)
            if {f.split(":")[0] for f in str(fl).split(";") if f} & set(WHOLE_VIDEO_FLAGS):
                whole.add(k)
        elif s == "cslr" and arm == "B1":
            no = int(g.split(":")[1])
            if no in train_sents:
                real_clips.setdefault(no, []).append(prepare(pack.raw(k)))
    ban = make_ban(ROOT)
    labels = {n: cs[n].tokens for n in cs}
    for n in real_clips:
        miss = [t for t in labels[n] if t not in tok]
        if miss:
            raise RefusedError(f"label of sentence {n} has tokens outside the vocabulary: {miss}")
    sents = [tuple(s) for s in pool["sentences"]][: a.n_sentences]
    pool_info = {"file": pp.name, "sha256": sha256(pp), "sentences": len(sents), "built_in_seconds": pool.get("seconds"),
                 "counts": pool.get("counts")}
    comp = BComposer(arm, clips_by_lemma, tight, sents, ban, tokens, a.max_len, seed,
                     real_clips=real_clips or None, real_labels=labels if arm == "B1" else None,
                     whole_video_keys=whole)
    info = {"single_sign_clips": sum(len(v) for v in clips_by_lemma.values()), "lemmas_with_clips": len(clips_by_lemma),
            "whole_video_clips_single_only": len(whole), "tight_cuts": n_tight,
            "real_training_clips": {str(k): len(v) for k, v in sorted(real_clips.items())},
            "forbidden_clips": len(why), "sentence_pool": pool_info}
    print("training data:", json.dumps(info), flush=True)
    return comp, tokens, info


def new_model(a, n_out: int) -> SignCTC:
    if getattr(a, "smoke_model", False):
        return SignCTC(n_out, d_model=32, n_layers=2, n_heads=2, ff=64)
    return SignCTC(n_out)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ------------------------------------------------------------------ decoding (unguarded pack, after training)
@torch.no_grad()
def decode(model, a, arm, rset, tokens, device):
    cs = read_cslr(ROOT)
    sets, t2, t5 = read_folds(a.folds_dir)
    cols = pack_columns(a.points)
    pack = PointsPack(a.points)
    meta = {str(k): (str(s), str(g), str(lab)) for k, s, g, lab in
            zip(cols["key"], cols["source"], cols["group"], cols["label"])}
    model.eval()

    def run(key):
        feats = to_features(prepare(pack.raw(key)).seq)
        x = torch.from_numpy(feats)[None].to(device)
        logits, ol = model(x, torch.tensor([len(feats)], device=device))
        return [tokens[i - 1] for i in greedy_decode(logits, ol)[0]], len(feats)

    todo = []
    held = set(sets["sets"][rset]["held_out"]) if rset else set()
    t2ids = {k for no, ids in t2["clips"].items() if int(no) not in held for k in ids}
    for k, (s, g, lab) in meta.items():
        if s == "cslr":
            no = int(g.split(":")[1])
            if arm == "B0":
                todo.append(("cslr", k, no))
            elif no in held:
                todo.append(("test1", k, no))
            elif k in t2ids:
                todo.append(("test2", k, no))
        elif s == "fesf":
            todo.append(("test3", k, None))
        elif s == "hfad_sentence" and lab:
            todo.append(("test4", k, None))
    for it in t5["items"]:
        todo.append(("test5", it["clip_id"], None))
    rows = []
    for test, k, no in todo:
        s, g, lab = meta[k]
        hyp, n = run(k)
        ref = list(cs[no].tokens) if no is not None else (json.loads(lab) if lab else
                                                          [next(i["lemma"] for i in t5["items"] if i["clip_id"] == k)]
                                                          if test == "test5" else None)
        rows.append({"test": test, "id": k, "sentence": no, "group": g, "ref": ref, "hyp": hyp, "n_frames": n})
    return rows


# ------------------------------------------------------------------ modes
def timing(a) -> int:
    device = pick_device(a.device)
    if device.type != "cuda" and not a.smoke_model:
        print("REFUSED: timing needs the GPU (N is set by GPU time)", flush=True)
        return 2
    torch.manual_seed(0)
    comp, tokens, info = build(a, "B1", "R1", 0)
    model = new_model(a, len(tokens)).to(device)
    big = 10 ** 9
    loader = torch.utils.data.DataLoader(ExampleSet(comp, big * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, stats = [], {"redrawn_too_long": 0, "kinds": {}}
    t0 = time.time()
    done = train(model, loader, big, device, a.amp, curve, stats, a.log_every, deadline=t0 + a.minutes * 60,
                 schedule_steps=TIMING_NOMINAL_STEPS)
    el = time.time() - t0
    msg = {"mode": "timing", "arm": "B1", "set": "R1", "device": str(device),
           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "minutes": a.minutes,
           "seconds": round(el, 1), "steps_done": done, "steps_per_second": round(done / max(el, 1e-9), 4),
           "last_training_loss": curve[-1][1] if curve else None, "batch": a.batch, "max_len": a.max_len,
           "amp": a.amp, "workers": a.workers, "example_kinds": stats["kinds"],
           "redrawn_too_long": stats["redrawn_too_long"], "data": info}
    print("TIMING " + json.dumps(msg), flush=True)
    del model, loader
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "timing.json").write_text(json.dumps(msg, indent=1), encoding="utf-8")
    return 0


def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    missing = [n for n in (F_SETS, F_TEST2, F_TEST5) if not (Path(a.folds_dir) / n).exists()]
    if missing:
        print(f"REFUSED: list(s) missing in {a.folds_dir}: {missing}; run b_make_test_lists.py first", flush=True)
        return 2
    if out.exists():
        other = [p.name for p in out.iterdir() if p.name not in OWN_FILES]
        if other:
            raise RefusedError(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t_start = time.time()
    device = pick_device(a.device)
    torch.manual_seed(a.seed)
    comp, tokens, info = build(a, a.arm, a.set, a.seed)
    model = new_model(a, len(tokens)).to(device)
    loader = torch.utils.data.DataLoader(ExampleSet(comp, a.steps * a.batch), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, collate_fn=collate, drop_last=True)
    curve, stats = [], {"redrawn_too_long": 0, "kinds": {}}
    d = train(model, loader, a.steps, device, a.amp, curve, stats, a.log_every)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_start
    del loader, comp
    kw = {"d_model": 32, "n_layers": 2, "n_heads": 2, "ff": 64} if a.smoke_model else {}
    settings = {"arm": a.arm, "set": a.set, "seed": a.seed, "steps": a.steps, "batch": a.batch, "max_len": a.max_len,
                "amp": a.amp, "workers": a.workers, "smoke_model": bool(a.smoke_model), "n_sentences": a.n_sentences,
                "lr": LR, "weight_decay": WEIGHT_DECAY, "warmup_frac": WARMUP_FRAC, "grad_clip": GRAD_CLIP,
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": str(torch.__version__), "numpy": str(np.__version__), "n_params": int(n_params(model)),
                "n_tokens": len(tokens), "data": info, "example_kinds": stats["kinds"],
                "redrawn_too_long": stats["redrawn_too_long"], "train_seconds": round(t_train, 1)}
    # the model is saved straight after training, BEFORE decoding (a crash while decoding keeps it)
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "settings": settings,
                "model_kwargs": {"n_signs": len(tokens), **kw}}, out / "model.pt")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step,loss,lr\n")
        for st, lo, lr in curve:
            f.write(f"{st},{lo:.6f},{lr:.6e}\n")
    rows = decode(model, a, a.arm, a.set, tokens, device)
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    settings["n_decoded"] = len(rows)
    settings["decoded_per_test"] = {t: sum(1 for r in rows if r["test"] == t) for t in sorted({r["test"] for r in rows})}
    settings["total_seconds"] = round(time.time() - t_start, 1)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    fd = Path(a.folds_dir)
    inputs = {"points": {"path": str(a.points), "sha256": sha256(Path(a.points))},
              "vocab": {"path": str(a.vocab), "sha256": sha256(Path(a.vocab))},
              "lists": {n: sha256(fd / n) for n in (F_SETS, F_TEST2, F_TEST5)},
              "sentence_pool": {"file": info["sentence_pool"]["file"], "sha256": info["sentence_pool"]["sha256"]},
              "labels": {p: sha256(ROOT / p) for p in ("configs/psl_sent/cslr_glosses.csv",
                                                      "data/manifests/psl_word_table.csv")},
              "code": code_hashes()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["B0", "B1"])
    ap.add_argument("--set", choices=["R1", "R2", "R3"], default=None, help="held-out set (B1 only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="refused unless --force-amp (the plan runs without AMP)")
    ap.add_argument("--force-amp", action="store_true")
    ap.add_argument("--points", default=str(ROOT / PACK))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--folds-dir", default=str(ROOT / B_FOLDS))
    ap.add_argument("--pool-dir", default=str(ROOT / "configs/psl_sent/b_pools"),
                    help="sentence pools made by b_sentence_pool.py (b_pool_seed<k>.json.gz)")
    ap.add_argument("--n-sentences", type=int, default=100_000, help="written sentences used from the pool file")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke-model", action="store_true", help="LOCAL TESTS ONLY: 2 layers of width 32")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--minutes", type=float, default=40.0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.amp and not a.force_amp:
        print("REFUSED: --amp (the plan runs in float32; add --force-amp to override)", flush=True)
        return 2
    if a.amp and not (a.device.startswith("cuda") or (a.device == "auto" and torch.cuda.is_available())):
        a.amp = False
    if not a.timing:
        if a.arm is None or not a.steps or not a.out:
            ap.error("--arm, --steps and --out are needed (or --timing)")
        if (a.arm == "B1") != (a.set is not None):
            ap.error("B1 needs --set R1|R2|R3; B0 takes no --set")
    try:
        return timing(a) if a.timing else run(a)
    except RefusedError as e:                                  # nothing is written: the inputs are not right
        print(f"REFUSED: {e}", flush=True)
        return 2
    except (ForbiddenClipError, BannedRunError) as e:
        if a.out:
            _failed(a.out, e, True)
        print(f"GUARD STOPPED THE RUN: {e!r}", flush=True)
        return 4
    except Exception as e:  # noqa: BLE001
        if a.out:
            _failed(a.out, e, False)
        print(f"TECHNICAL FAILURE: {e!r}", flush=True)
        return 3


def _failed(out, e, guard):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "failed.json").write_text(json.dumps({"error": repr(e), "guard": guard, "traceback": traceback.format_exc()},
                                                indent=1), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
