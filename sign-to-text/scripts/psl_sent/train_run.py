r"""ONE stage-A run (PSL_SENTENCE_PLAN.md v2 section 5): arm (W, R, S, SM; stage A2: S2, S2M) x fold x seed.

Stage A2 (Addendum 4): S2 / S2M = S / SM with tight cuts at the inner boundaries of multi-sign examples
(rumooz_ml/psl_sent/tight.py); settings.json then also holds "tight_cut" (fallback counts, median tight length).

    python -I scripts/psl_sent/train_run.py --arm S --fold 1 --seed 0 --steps N --batch 32 --max-len 600 \
        --points <pack.npz> --sentences <psl_sentences_hfad_v0.jsonl> --out <runs>/S_fold1_seed0

Trains with the fixed schedule (AdamW, lr 3e-4, linear ramp-up over 5% of the steps, cosine decay to zero,
exactly N steps, no early stopping; arm SM = N steps of masked rebuilding, then N steps of arm S's training
from that encoder), then writes ONLY raw outputs into --out:
  decoded.jsonl   one line per test clip / test sentence: test, id, signer, ref (copied from the frozen list),
                  hyp (decoded sign sequence), n_frames
  loss_curve.csv  phase, step, mean training loss over the last --log-every steps, learning rate
  settings.json   every setting, torch / device, parameter count, sentence counts
  inputs.json     SHA-256 of the point pack, fold files, sentence file and code
  done.json       written last; a folder without it is an unfinished run
It computes NO score. A technical failure (crash, not-a-number loss, out of memory) writes failed.json and
exits with code 3; run_grid.py repeats such a run with the same settings.

Timing mode (sets N, plan section 5):
    python -I scripts/psl_sent/train_run.py --timing --minutes 20 --batch 32 --max-len 600 --points ... --sentences ...
trains arm S on fold 1 (seed 0) for the given minutes, prints steps done, steps per second and training loss,
then deletes its model. It has no test loader: the test lists are never opened in this mode.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from rumooz_ml.psl_sent import schema as S  # noqa: E402
from rumooz_ml.psl_sent.compose import (SENTENCE_ARMS, TIGHT_ARMS, TrainComposer, contained_runs,  # noqa: E402
                                        load_sentences, pretrain_mask)
from rumooz_ml.psl_sent.tight import tight_cuts_for_pool  # noqa: E402
from rumooz_ml.psl_sent.folds import (BanList, BannedSequenceError, FoldGuard, ForbiddenFileError,  # noqa: E402
                                      TrainPool, load_vocab)
from rumooz_ml.psl_sent.model import SignCTC, greedy_decode, n_params  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack  # noqa: E402

LR, WEIGHT_DECAY, WARMUP_FRAC, GRAD_CLIP = 3e-4, 0.01, 0.05, 1.0
TIMING_NOMINAL_STEPS = 20000          # schedule length used only to shape the lr during a timing run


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
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files}


# ------------------------------------------------------------------ data
class ExampleSet(torch.utils.data.Dataset):
    """Item i = training example i of the run (deterministic for a seed, whatever the worker count)."""

    def __init__(self, composer: TrainComposer, n_items: int, phase: int, with_mask: bool):
        self.c, self.n, self.phase, self.with_mask = composer, int(n_items), int(phase), with_mask

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        feats, glosses, redraws = self.c.example_counted(i, self.phase)
        mask = None
        if self.with_mask:
            mask = pretrain_mask(len(feats), np.random.default_rng([self.c.seed, self.phase, int(i), 7]))
        return feats, self.c.labels(glosses), mask, redraws


def collate(batch):
    """-> x, lengths, targets, target lengths, mask, number of re-drawn (too long) examples in the batch."""
    redraws = sum(b[3] for b in batch)
    return _collate([b[:3] for b in batch]) + (redraws,)


def _collate(batch):
    lens = torch.tensor([len(b[0]) for b in batch], dtype=torch.long)
    t = int(lens.max())
    f = batch[0][0].shape[1]
    x = torch.zeros(len(batch), t, f)
    m = torch.zeros(len(batch), t, f, dtype=torch.bool)
    for i, (feats, _, mask) in enumerate(batch):
        x[i, :len(feats)] = torch.from_numpy(feats)
        if mask is not None:
            m[i, :len(feats)] = torch.from_numpy(mask)
    tgt = torch.tensor([lab for b in batch for lab in b[1]], dtype=torch.long)
    tl = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    return x, lens, tgt, tl, m


def make_loader(ds, batch, workers):
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                                       collate_fn=collate, drop_last=True, pin_memory=False)


# ------------------------------------------------------------------ training
def lr_factor(step: int, total: int) -> float:
    warm = max(1, int(round(WARMUP_FRAC * total)))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


def _scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_phase(model, loader, steps, kind, device, amp, curve, phase_name, log_every, deadline=None,
                schedule_steps=None, stats=None):
    """kind 'ctc' or 'recon'. Returns steps done. Raises TechnicalFailure on a non-finite loss.
    stats (dict): gets '<phase>_redrawn_too_long' = examples drawn again because they exceeded --max-len."""
    stats = {} if stats is None else stats
    key = f"{phase_name}_redrawn_too_long"
    stats[key] = 0
    total = int(schedule_steps or steps)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = _scaler(amp)
    model.train()
    acc, n_acc, done, t0 = 0.0, 0, 0, time.time()
    for step, (x, lens, tgt, tl, m, redraws) in enumerate(loader):
        if step >= steps or (deadline is not None and time.time() >= deadline):
            break
        stats[key] += int(redraws)
        x, lens = x.to(device, non_blocking=True), lens.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            if kind == "ctc":
                logits, ol = model(x, lens)
                lp = logits.float().log_softmax(-1).transpose(0, 1)
                loss = ctc(lp, tgt.to(device), ol, tl.to(device))
            else:
                m = m.to(device)
                rec = model.reconstruct(x.masked_fill(m, 0.0), lens)[:, :x.shape[1]].float()
                loss = ((rec - x) ** 2)[m].mean()
        if not torch.isfinite(loss):
            raise TechnicalFailure(f"non-finite loss at {phase_name} step {step}")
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
            n_acc = max(n_acc, 1)
            curve.append((phase_name, done, acc / n_acc, sched.get_last_lr()[0]))
            print(f"[{phase_name}] step {done}/{steps} loss {acc / n_acc:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{done / max(1e-9, time.time() - t0):.2f} steps/s, re-drawn (too long) {stats[key]}", flush=True)
            acc, n_acc = 0.0, 0
    if n_acc:
        curve.append((phase_name, done, acc / n_acc, sched.get_last_lr()[0]))
    return done


def build_training(a, fold, arm, seed):
    folds_dir = Path(a.folds_dir)
    vocab = load_vocab(folds_dir)
    guard = FoldGuard.from_file(folds_dir / S.f_forbidden(fold), fold)
    ban = BanList.from_file(folds_dir / S.F_BANNED)
    pack = PointsPack(a.points, guard=guard)
    pool = TrainPool(pack, guard, fold, vocab)
    sentences, counts = (None, None)
    if arm in SENTENCE_ARMS:
        sentences, counts = load_sentences(a.sentences, vocab, ban)
        counts["contained_runs"] = {" ".join(b): contained_runs(sentences, b) for b in sorted(ban.seqs)}
    tight, tight_stats = (None, None)
    if arm in TIGHT_ARMS:                 # stage A2: tight cuts from the raw packed points, cached in memory
        tight, tight_stats = tight_cuts_for_pool(pool, pack)
        print(f"tight cuts: {json.dumps(tight_stats)}", flush=True)
    comp = TrainComposer(arm, pool, ban, sentences, a.max_len, seed, tight=tight)
    comp.tight_stats = tight_stats
    del pack
    return vocab, comp, counts, pool


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ------------------------------------------------------------------ test decoding (opened only after training)
@torch.no_grad()
def decode_tests(model, a, fold, vocab, device):
    from rumooz_ml.psl_sent.compose import compose_test_sentence
    from rumooz_ml.psl_sent.features import to_features
    from rumooz_ml.psl_sent.pack import prepare

    folds_dir = Path(a.folds_dir)
    tests = json.loads((folds_dir / S.f_tests(fold)).read_text(encoding="utf-8"))
    pack = PointsPack(a.points)                       # unguarded: test clips are read here, never in training
    cache = {}

    def clip(key):
        if key not in cache:
            cache[key] = prepare(pack.raw(key))
        return cache[key]

    def run(feats):
        x = torch.from_numpy(feats)[None].to(device)
        logits, ol = model(x, torch.tensor([len(feats)], device=device))
        return [vocab[i - 1] for i in greedy_decode(logits, ol)[0]]

    model.eval()
    rows = []
    for test in ("test1", "test1_unscored", "test4", "test3"):
        for it in tests[test]:
            feats = to_features(clip(it["key"]).seq)             # whole clip, never cut
            rows.append({"test": test, "id": it["id"], "signer": it["signer"], "ref": it["ref"],
                         "hyp": run(feats), "n_frames": int(len(feats))})
    t2 = folds_dir / S.f_test2(fold)
    if not t2.exists():
        raise FileNotFoundError(t2)
    with open(t2, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            feats = compose_test_sentence([clip(k) for k in it["keys"]])
            rows.append({"test": "test2_" + it["kind"], "id": it["id"], "signer": it["signer"],
                         "ref": it["ref"], "hyp": run(feats), "n_frames": int(len(feats))})
    return rows, tests


# ------------------------------------------------------------------ modes
def new_model(a, n_signs: int) -> SignCTC:
    """The plan's model; --smoke-model (local tests only) = 2 layers of width 32."""
    if getattr(a, "smoke_model", False):
        return SignCTC(n_signs, d_model=32, n_layers=2, n_heads=2, ff=64)
    return SignCTC(n_signs)


def timing(a) -> int:
    device = pick_device(a.device)
    if device.type != "cuda" and not getattr(a, "smoke_model", False):
        print("REFUSED: timing needs the GPU (N is set by GPU time)", flush=True)
        return 2
    torch.manual_seed(0)
    vocab, comp, counts, _ = build_training(a, 1, "S", 0)
    model = new_model(a, len(vocab)).to(device)
    big = 10 ** 9
    loader = make_loader(ExampleSet(comp, big * a.batch, 0, False), a.batch, a.workers)
    curve, stats = [], {}
    t0 = time.time()
    done = train_phase(model, loader, big, "ctc", device, a.amp, curve, "timing", a.log_every,
                       deadline=t0 + a.minutes * 60.0, schedule_steps=TIMING_NOMINAL_STEPS, stats=stats)
    el = time.time() - t0
    last = curve[-1][2] if curve else float("nan")
    msg = {"mode": "timing", "arm": "S", "fold": 1, "device": str(device),
           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
           "minutes": a.minutes, "seconds": round(el, 1), "steps_done": done,
           "steps_per_second": round(done / max(el, 1e-9), 4), "last_training_loss": last,
           "batch": a.batch, "max_len": a.max_len, "amp": a.amp, "workers": a.workers,
           "redrawn_too_long": stats.get("timing_redrawn_too_long", 0)}
    print("TIMING " + json.dumps(msg), flush=True)
    del model, loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "timing.json").write_text(json.dumps(msg, indent=1), encoding="utf-8")
    return 0


def run(a) -> int:
    out = Path(a.out)
    if (out / "done.json").exists():
        print(f"already done: {out}")
        return 0
    missing = [n for n in (S.f_tests(a.fold), S.f_test2(a.fold)) if not (Path(a.folds_dir) / n).exists()]
    if missing:                           # checked BEFORE training (the lists are opened only after it)
        print(f"REFUSED: test list(s) missing in {a.folds_dir}: {missing}; run make_test_lists.py first", flush=True)
        return 2
    if out.exists():                      # an unfinished earlier attempt: clear only this run's own files
        own = {"decoded.jsonl", "loss_curve.csv", "settings.json", "inputs.json", "failed.json"}
        other = [p.name for p in out.iterdir() if p.name not in own]
        if other:
            raise SystemExit(f"refusing to clear {out}: it holds files that are not run outputs {other[:5]}")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t_start = time.time()
    device = pick_device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    vocab, comp, counts, pool = build_training(a, a.fold, a.arm, a.seed)
    model = new_model(a, len(vocab)).to(device)
    curve, stats = [], {}
    n_items = a.steps * a.batch
    tight_stats = comp.tight_stats
    if a.arm in ("SM", "S2M"):            # S2M pre-trains on S2's sequences (same composer)
        loader = make_loader(ExampleSet(comp, n_items, 1, True), a.batch, a.workers)
        d = train_phase(model, loader, a.steps, "recon", device, a.amp, curve, "pretrain", a.log_every, stats=stats)
        if d != a.steps:
            raise TechnicalFailure(f"pre-training stopped after {d} of {a.steps} steps")
    loader = make_loader(ExampleSet(comp, n_items, 0, False), a.batch, a.workers)
    d = train_phase(model, loader, a.steps, "ctc", device, a.amp, curve, "ctc", a.log_every, stats=stats)
    if d != a.steps:
        raise TechnicalFailure(f"training stopped after {d} of {a.steps} steps")
    t_train = time.time() - t_start
    del loader, comp, pool
    rows, tests = decode_tests(model, a, a.fold, vocab, device)
    with open(out / "decoded.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "loss_curve.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("phase,step,loss,lr\n")
        for ph, st, lo, lr in curve:
            f.write(f"{ph},{st},{lo:.6f},{lr:.6e}\n")
    settings = {"arm": a.arm, "fold": a.fold, "fold_name": S.FOLD_NAME[a.fold], "seed": a.seed,
                "test_signer": S.FOLD_TEST_SIGNER[a.fold], "steps": a.steps, "batch": a.batch,
                "max_len": a.max_len, "smoke_model": bool(getattr(a, "smoke_model", False)), "lr": LR, "weight_decay": WEIGHT_DECAY, "warmup_frac": WARMUP_FRAC,
                "grad_clip": GRAD_CLIP, "amp": a.amp, "workers": a.workers, "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": torch.__version__, "numpy": np.__version__, "n_params": n_params(model),
                "vocab_size": len(vocab), "sentence_counts": counts, "redraw_counts": stats,
                "train_seconds": round(t_train, 1),
                "total_seconds": round(time.time() - t_start, 1), "n_decoded": len(rows)}
    if a.arm in TIGHT_ARMS:
        settings["tight_cut"] = tight_stats
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    folds_dir = Path(a.folds_dir)
    inputs = {"points": {"path": str(a.points), "sha256": sha256(Path(a.points))}, "fold_files": {}, "code": code_hashes()}
    for name in (S.F_VOCAB, S.F_BANNED, S.f_forbidden(a.fold), S.f_tests(a.fold), S.f_test2(a.fold)):
        p = folds_dir / name
        inputs["fold_files"][name] = sha256(p) if p.exists() else None
    if a.arm in SENTENCE_ARMS:
        inputs["sentences"] = {"path": str(a.sentences), "sha256": sha256(Path(a.sentences))}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")
    del model
    (out / "done.json").write_text(json.dumps({"ok": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                   encoding="utf-8")
    print(f"done {out} in {time.time() - t_start:.0f} s")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["W", "R", "S", "SM", "S2", "S2M"])
    ap.add_argument("--fold", type=int, choices=[1, 2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, help="N (from the timing run, written in the freeze addendum)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600, help="frames at 25 fps; longer examples are drawn again")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=2, help="data loader worker processes (0 = none)")
    ap.add_argument("--amp", action="store_true", help="float16 autocast on CUDA (timing and grid must agree)")
    ap.add_argument("--points", default=str(ROOT / S.PACK_PATH))
    ap.add_argument("--folds-dir", default=str(ROOT / S.FOLDS_DIR))
    ap.add_argument("--sentences", default=str(ROOT / S.SENTENCES))
    ap.add_argument("--out", default=None)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--smoke-model", action="store_true", help="LOCAL TESTS ONLY: 2 layers of width 32")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--minutes", type=float, default=20.0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.amp and not (a.device.startswith("cuda") or (a.device == "auto" and torch.cuda.is_available())):
        a.amp = False
    if a.timing:
        return timing(a)
    if a.arm is None or a.fold is None or not a.steps or not a.out:
        ap.error("--arm, --fold, --steps and --out are needed (or --timing)")
    try:
        return run(a)
    except (ForbiddenFileError, BannedSequenceError) as e:     # a leak guard fired: never repeated
        _failed(a.out, e, guard=True)
        print(f"LEAK GUARD STOPPED THE RUN: {e!r}", flush=True)
        return 4
    except Exception as e:  # noqa: BLE001  crash, not-a-number loss, out of memory = technical failure
        _failed(a.out, e, guard=False)
        print(f"TECHNICAL FAILURE: {e!r}", flush=True)
        return 3


def _failed(out, e, guard):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "failed.json").write_text(json.dumps({"error": repr(e), "leak_guard": guard,
                                                 "traceback": traceback.format_exc()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
