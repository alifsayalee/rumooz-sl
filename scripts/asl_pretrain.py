"""Condition (d): pretrain OpenHands' ST-GCN (the include_stgcn architecture: 27 nodes, x/y, FC head) from scratch
on ASL (Google GISLR, Kaggle `asl-signs`: 94,477 sequences, 250 signs, 21 signers) and save a checkpoint that
`openhands_compat.load_pretrained` loads like the INCLUDE ones (strict head swap to the 100 PSL classes).

Two steps (the first GISLR session spent 12 h reading parquets from the mounted dataset and wrote nothing):
  1. scripts/asl_prep.py (CPU kernel rumooz-m4-asl-prep): parquets -> prepared chunks asl_prep_chunk_NNN.npz
  2. this script (GPU kernel rumooz-m4-asl-pretrain): train from those chunks.

    python scripts/asl_pretrain.py --prepared auto --out /kaggle/working/asl_pretrain       # Kaggle
    .venv\\Scripts\\python scripts\\asl_pretrain.py --prepared results/asl_prep_local --epochs 2 --workers 0 \\
        --out results/asl_pretrain_smoke                                                    # local smoke test

Input = asl_prep.py output (same loader as the PSL fine-tuning: 16:9 canvas from 480x640, 25 fps, no gap
filling, OpenHands PoseSelect(27) + CenterAndScaleNormalize, missing points at (-3.78, -2.94)).
Handedness (`--mirror signer`, default): MediaPipe labels hands by the body it sees, so a signer whose dominant hand
is labelled left_hand is either left-handed or was recorded mirrored (indistinguishable). PSL signers are
right-dominant with the dominant hand labelled right_hand, so every signer whose sequences are mostly
left-dominant (more frames with the left hand than the right) gets the mirrored version of all their sequences.
Split: signer-independent, `--val-signers` participants (seeded) held out for validation.
Training: batches zero-padded to the longest clip of the batch (OpenHands collate; batches of similar length by
default), train.augment (shear 0.1, rotation 0.1, scale 0.1, time stretch 0.2), Adam, warm-up + cosine, label
smoothing, AMP. Validation in eval mode WITHOUT padding (clips of equal length batched together = one at a time).

Safeguards: every log line is flushed; after every epoch status.json (epoch, val top-1, elapsed, ETA), history and
asl_stgcn_last.ckpt (model + optimizer + scheduler state) are written, and asl_stgcn/asl_stgcn.ckpt whenever val
top-1 improves. The training budget (--time-budget-h) counts from the training start; after epoch 1 the planned
epochs are cut to fit the budget (the cosine schedule is re-planned; below --min-epochs the run stops with the reason
in summary.md); no epoch starts that would end after --hard-stop-h of wall time. `--resume auto` continues from an
asl_stgcn_last.ckpt in --out or under the input root (an earlier session's output attached).

Outputs in --out: asl_stgcn/asl_stgcn.ckpt (+ config.yaml), asl_stgcn_last.ckpt, history.csv/.json, status.json,
data_report.json, summary.md, curves.png, asl_pretrain.log.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml import asl_data as asl  # noqa: E402

ON_KAGGLE = Path("/kaggle/working").exists()
STGCN_CONFIG_REL = "include_stgcn/include/st_gcn/config.yaml"
MANIFEST = "asl_prep_manifest.json"
LAST_CKPT = "asl_stgcn_last.ckpt"


# ---------------------------------------------------------------------------------------------
# Prepared data (scripts/asl_prep.py chunks)
# ---------------------------------------------------------------------------------------------

def find_prepared(arg: str, input_root: Path) -> Path:
    """Folder holding asl_prep_manifest.json: the given folder, or (auto) the first one under the input root."""
    from rumooz_ml import kaggle_setup as ks

    if arg != "auto":
        p = Path(arg)
        return p.parent if p.is_file() else p
    hits = ks.find_files(input_root, MANIFEST)
    if not hits:
        raise SystemExit(f"--prepared auto: no {MANIFEST} under {input_root} (attach the rumooz-m4-asl-prep output)")
    return hits[0].parent


def mirror_decisions(pids: list[str], nl: np.ndarray, nr: np.ndarray, mode: str) -> tuple[dict[str, bool], dict]:
    """Per signer: share of sequences with more left- than right-hand frames -> mirror if > 0.5 (mode 'signer')."""
    by = defaultdict(lambda: {"n": 0, "left_dom": 0, "right_dom": 0, "lh_frames": 0, "rh_frames": 0})
    for p, l, r in zip(pids, nl, nr):
        s = by[p]
        s["n"] += 1
        s["left_dom"] += int(l > r)
        s["right_dom"] += int(r > l)
        s["lh_frames"] += int(l)
        s["rh_frames"] += int(r)
    stats, dec = {}, {}
    for pid, s in sorted(by.items(), key=lambda kv: (len(kv[0]), kv[0])):
        share = s["left_dom"] / max(1, s["left_dom"] + s["right_dom"])
        dec[pid] = (mode == "all") or (mode == "signer" and share > 0.5)
        stats[pid] = {**s, "left_dominant_share": round(share, 4), "mirrored": dec[pid]}
    return dec, stats


def load_prepared(folder: Path, mirror: str, allow_partial: bool = False):
    """-> xs (list of (2, T, 27) float32), ys, pids, classes, report (incl. per-signer handedness + decisions)."""
    man = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if not man.get("complete") and not allow_partial:
        raise SystemExit(f"{folder / MANIFEST}: preparation incomplete (pass --allow-partial to train on what exists)")
    parts = []
    for name in man["chunks"]:
        f = folder / name
        if not f.exists():
            if allow_partial:
                continue
            raise SystemExit(f"missing chunk {f}")
        with np.load(f, allow_pickle=False) as z:
            parts.append({k: z[k] for k in ("idx", "y", "pid", "lens", "nl", "nr", "X0", "X1")})
    pids = [str(p) for c in parts for p in c["pid"]]
    nl = np.concatenate([c["nl"] for c in parts])
    nr = np.concatenate([c["nr"] for c in parts])
    dec, stats = mirror_decisions(pids, nl, nr, mirror)
    xs, ys, k = [], [], 0
    for c in parts:
        offs = np.concatenate([[0], np.cumsum(c["lens"])])
        for j in range(len(c["lens"])):
            X = c["X1"] if dec[pids[k]] else c["X0"]
            xs.append(np.ascontiguousarray(X[offs[j]:offs[j + 1]].transpose(1, 0, 2), dtype=np.float32))
            ys.append(int(c["y"][j]))
            k += 1
    report = {"prepared_from": str(folder), "manifest": {k2: v for k2, v in man.items() if k2 not in ("classes", "errors")},
              "n_sequences": len(xs), "mirror_mode": mirror, "signers": stats}
    return xs, ys, pids, man["classes"], report


# ---------------------------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------------------------

class AugDataset:
    def __init__(self, xs, ys, tcfg, augment: bool):
        self.xs, self.ys, self.tcfg, self.aug = xs, ys, tcfg, augment

    def __len__(self):
        return len(self.xs)

    def __getitem__(self, i):
        import torch

        from rumooz_ml import train as tr

        x = torch.from_numpy(self.xs[i])
        if self.aug:
            x = tr.augment(x, self.tcfg)
        return x, self.ys[i]


class BucketBatchSampler:
    """Batches of similar length (less zero padding, ~5x less compute than random batches on GISLR's
    heavy-tailed lengths: median 17 frames, p95 ~105). Each epoch: random permutation -> pools of
    `pool_batches` batches -> each pool sorted by length and cut into batches -> all batches shuffled."""

    def __init__(self, lengths, batch_size: int, seed: int = 0, pool_batches: int = 50):
        self.lengths = np.asarray(lengths)
        self.bs, self.pool = batch_size, batch_size * pool_batches
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.lengths)
        return sum(min(self.pool, n - p) // self.bs for p in range(0, n, self.pool))

    def __iter__(self):
        perm = self.rng.permutation(len(self.lengths))
        batches = []
        for p in range(0, len(perm), self.pool):
            chunk = perm[p:p + self.pool]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [chunk[b:b + self.bs].tolist() for b in range(0, len(chunk) - self.bs + 1, self.bs)]
        for i in self.rng.permutation(len(batches)):
            yield batches[i]


def _collate(batch):
    import torch

    from rumooz_ml import train as tr

    xs, ys = zip(*batch)
    return tr.collate(list(xs), "full", "batch_max", 0), torch.tensor(ys, dtype=torch.long)


def _worker_init(wid):
    import random

    import torch

    s = (torch.initial_seed() + wid) % 2**32
    np.random.seed(s)
    random.seed(s)


def evaluate(model, xs, ys, device, amp: bool, max_batch: int = 256) -> dict:
    """Eval mode, no padding: clips of the same length are batched together (identical to one at a time)."""
    import torch

    model.eval()
    by = defaultdict(list)
    for i, x in enumerate(xs):
        by[x.shape[1]].append(i)
    logits = [None] * len(xs)
    with torch.no_grad():
        for _, idx in sorted(by.items()):
            for b in range(0, len(idx), max_batch):
                ii = idx[b:b + max_batch]
                xb = torch.from_numpy(np.stack([xs[i] for i in ii])).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    out = model(xb).float().cpu()
                for k, i in enumerate(ii):
                    logits[i] = out[k]
    L = torch.stack(logits)
    y = torch.tensor(ys)
    loss = float(torch.nn.functional.cross_entropy(L, y))
    top = L.topk(5, dim=1).indices
    return {"loss": loss, "top1": float((top[:, 0] == y).float().mean()),
            "top5": float((top == y[:, None]).any(1).float().mean())}


def save_checkpoint(path: Path, model, meta: dict) -> None:
    import torch

    sd = {f"model.{k}": v.detach().cpu() for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": sd, **meta}, tmp)
    os.replace(tmp, path)


def plot_curves(hist: list[dict], out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train loss (augmented)")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="val loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(ep, [100 * h["train_top1"] for h in hist], label="train top-1 (augmented)")
    ax[1].plot(ep, [100 * h["val_top1"] for h in hist], label="val top-1 (held-out signers)")
    ax[1].plot(ep, [100 * h["val_top5"] for h in hist], label="val top-5")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("%")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default="auto", help="asl_prep.py output folder, or 'auto' (search the input root)")
    ap.add_argument("--allow-partial", action="store_true", help="train on an incomplete preparation")
    ap.add_argument("--input-root", help="Kaggle input root (default $RUMOOZ_KAGGLE_INPUT, else /kaggle/input)")
    ap.add_argument("--models-root", help="folder with include_stgcn/ (default: local models/openhands, else "
                                          "downloaded to <scratch>/models/openhands)")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--val-signers", type=int, default=3)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mirror", choices=["signer", "none", "all"], default="signer")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--min-epochs", type=int, default=15, help="stop (with reason) if the budget fits fewer")
    ap.add_argument("--patience", type=int, default=20, help="early stopping on val top-1 (epochs)")
    ap.add_argument("--time-budget-h", type=float, default=9.0, help="training budget, from the training start")
    ap.add_argument("--hard-stop-h", type=float, default=10.5, help="no epoch may end after this much wall time")
    ap.add_argument("--resume", default="auto", help="'auto' (asl_stgcn_last.ckpt in --out or the input root), "
                                                     "a path, or 'no'")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--batching", choices=["bucket", "random"], default="bucket",
                    help="bucket = batches of similar length (fast); random = OpenHands-style random batches")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-final-check", action="store_true", help="skip the reload check (probe runs)")
    a = ap.parse_args(argv)

    import torch

    from rumooz_ml import kaggle_setup as ks
    from rumooz_ml import openhands_compat as oh
    from rumooz_ml import train as tr

    t_start = time.time()
    out = Path(a.out) if a.out else (Path("/kaggle/working/asl_pretrain") if ON_KAGGLE else ROOT / "results/asl_pretrain")
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "asl_pretrain.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    def status(**kw) -> None:
        (out / "status.json").write_text(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"),
                                                     "wall_s": round(time.time() - t_start), **kw}, indent=1))

    def fail(reason: str) -> int:
        log(f"STOP: {reason}")
        status(state="stopped", reason=reason)
        (out / "summary.md").write_text("# M4 ASL pretraining STOPPED\n\n" + reason + "\n", encoding="utf-8")
        return 1

    device = tr.auto_device()
    log(f"=== asl_pretrain commit={tr.git_commit()} device={device} args={vars(a)}")
    status(state="loading")

    # ---- inputs ----
    input_root = ks.kaggle_input_root(a.input_root)
    prepared = find_prepared(a.prepared, input_root)
    if a.models_root:
        models_root = Path(a.models_root)
    elif (ROOT / "models/openhands" / STGCN_CONFIG_REL).exists():
        models_root = ROOT / "models/openhands"
    else:
        models_root = ks.prepare_checkpoints(ks.scratch_root() / "models" / "openhands", names=["include_stgcn"], log=log)
    cfg_path = models_root / STGCN_CONFIG_REL
    t0 = time.time()
    xs, ys, pids, classes, report = load_prepared(prepared, a.mirror, a.allow_partial)
    lens = np.array([x.shape[1] for x in xs])
    report["frames"] = {"mean": float(lens.mean()), "median": float(np.median(lens)), "p95": float(np.percentile(lens, 95)),
                        "max": int(lens.max())}
    log(f"[data] {len(xs)} sequences from {prepared} in {time.time() - t0:.0f} s; frames mean {lens.mean():.1f} "
        f"median {np.median(lens):.0f} p95 {np.percentile(lens, 95):.0f} max {lens.max()}")
    log("[hands] per signer (left-dominant share -> mirrored): " +
        ", ".join(f"{p}: {s['left_dominant_share']:.2f}{'->M' if s['mirrored'] else ''}" for p, s in report["signers"].items()))

    # ---- split ----
    _, _, val_signers = asl.signer_split([{"participant_id": p} for p in pids], a.val_signers, a.split_seed)
    vs = set(val_signers)
    tr_i = [i for i, p in enumerate(pids) if p not in vs]
    va_i = [i for i, p in enumerate(pids) if p in vs]
    report["split"] = {"kind": "signer-independent", "val_signers": val_signers, "n_train": len(tr_i),
                       "n_val": len(va_i), "split_seed": a.split_seed,
                       "train_signs": len({ys[i] for i in tr_i}), "val_signs": len({ys[i] for i in va_i})}
    log(f"[split] val signers {val_signers}: train {len(tr_i)} / val {len(va_i)} sequences")
    (out / "data_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # ---- model, optimiser ----
    if device.type == "cuda":
        log(f"GPU {torch.cuda.get_device_name(0)}")
    tr.seed_everything(a.seed, deterministic=False)
    model = oh.build_model(cfg_path, len(classes)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    tcfg = tr.TrainConfig(shear_std=0.1, rotation_std=0.1, scale_std=0.1, time_stretch=0.2)
    train_ds = AugDataset([xs[i] for i in tr_i], [ys[i] for i in tr_i], tcfg, augment=True)
    val_x, val_y = [xs[i] for i in va_i], [ys[i] for i in va_i]
    common = dict(num_workers=a.workers, collate_fn=_collate, worker_init_fn=_worker_init,
                  pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    if a.batching == "bucket":
        sampler = BucketBatchSampler([xs[i].shape[1] for i in tr_i], a.batch_size, seed=a.seed)
        loader = torch.utils.data.DataLoader(train_ds, batch_sampler=sampler, **common)
    else:
        loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, **common)
    spe = len(loader)
    plan = {"epochs": a.epochs}  # mutable: the cosine schedule follows plan["epochs"] (re-planned after epoch 1)
    warm = int(a.warmup_epochs * spe)

    def lr_factor(s: int) -> float:
        total = max(1, plan["epochs"] * spe)
        if s < warm:
            return (s + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    amp = device.type == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    log(f"[model] ST-GCN (include_stgcn config) {n_params / 1e6:.2f} M params, {len(classes)} classes; "
        f"{spe} steps/epoch ({a.batching} batches of {a.batch_size}), amp={amp}")

    ck_dir = out / "asl_stgcn"
    ck_dir.mkdir(exist_ok=True)
    shutil.copy2(cfg_path, ck_dir / "config.yaml")
    meta_common = {"classes": classes, "num_class": len(classes), "source": "GISLR asl-signs (CC BY 4.0)",
                   "architecture_config": STGCN_CONFIG_REL, "loader": report["manifest"].get("loader"),
                   "mirror_mode": a.mirror, "mirrored_signers": [p for p, v in report["signers"].items() if v["mirrored"]],
                   "split": report["split"], "gislr_frame": list(asl.GISLR_FRAME), "gislr_fps": asl.GISLR_FPS,
                   "args": vars(a), "git_commit": tr.git_commit(), "train_cfg": asdict(tcfg)}

    # ---- resume ----
    hist, best, best_ep, bad, start_ep, train_s_before = [], -1.0, -1, 0, 1, 0.0
    if a.resume != "no":
        cands = [Path(a.resume)] if a.resume != "auto" else [out / LAST_CKPT] + ks.find_files(input_root, LAST_CKPT)
        src = next((c for c in cands if c.is_file()), None)
        if src is not None:
            ck = torch.load(src, map_location="cpu", weights_only=False)
            if ck.get("split", {}).get("val_signers") != val_signers or ck.get("num_class") != len(classes):
                return fail(f"resume checkpoint {src} has a different split / class count: refusing to mix runs")
            model.load_state_dict({k[len("model."):]: v for k, v in ck["state_dict"].items()})
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            sampler_state = ck.get("sampler_rng")
            if a.batching == "bucket" and sampler_state is not None:
                sampler.rng.bit_generator.state = sampler_state
            hist, best, best_ep, bad = ck["hist"], ck["best"], ck["best_ep"], ck["bad"]
            plan["epochs"] = ck["plan_epochs"]
            start_ep = ck["epoch"] + 1
            train_s_before = ck.get("train_seconds", 0.0)
            if not (ck_dir / "asl_stgcn.ckpt").exists():
                best_src = next((p for p in ([src.parent / "asl_stgcn" / "asl_stgcn.ckpt"] +
                                             ks.find_files(input_root, "asl_stgcn.ckpt")) if p.is_file()), None)
                if best_src:
                    shutil.copy2(best_src, ck_dir / "asl_stgcn.ckpt")
            log(f"[resume] from {src}: epoch {ck['epoch']} done, best val top-1 {100 * best:.2f} (epoch {best_ep}), "
                f"plan {plan['epochs']} epochs")

    # ---- train ----
    t_train = time.time()
    last_ep_s = None
    ep = start_ep
    while ep <= plan["epochs"]:
        train_el = train_s_before + time.time() - t_train
        if last_ep_s and (time.time() - t_start + last_ep_s) / 3600 > a.hard_stop_h:
            log(f"[train] hard stop: another epoch (~{last_ep_s / 60:.1f} min) would end after {a.hard_stop_h} h wall")
            break
        if train_el / 3600 > a.time_budget_h:
            log(f"[train] training budget {a.time_budget_h} h used: stopping before epoch {ep}")
            break
        t_ep = time.time()
        model.train()
        tot, hit, n, skipped = 0.0, 0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(xb)
                loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
                sched.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(yb)
            hit += int((logits.argmax(1) == yb).sum())
            n += len(yb)
            steps_done = n // max(1, a.batch_size)
            if steps_done % (100 if ep == start_ep else 500) == 0:  # heartbeat: a stall shows up in the log
                el = time.time() - t_ep
                log(f"  [epoch {ep}] step {steps_done}/{spe} ({el:.0f} s, ~{el / max(steps_done, 1) * spe / 60:.1f} min/epoch) "
                    f"loss {tot / max(n, 1):.3f}")
        v = evaluate(model, val_x, val_y, device, amp)
        last_ep_s = time.time() - t_ep
        h = {"epoch": ep, "train_loss": tot / max(n, 1), "train_top1": hit / max(n, 1), "val_loss": v["loss"],
             "val_top1": v["top1"], "val_top5": v["top5"], "lr": opt.param_groups[0]["lr"],
             "seconds": round(last_ep_s, 1), "skipped_steps": skipped}
        hist.append(h)
        improved = v["top1"] > best
        if improved:
            best, best_ep, bad = v["top1"], ep, 0
            save_checkpoint(ck_dir / "asl_stgcn.ckpt", model, {**meta_common, "epoch": ep, "val_top1": v["top1"],
                                                                "val_top5": v["top5"], "val_loss": v["loss"]})
        else:
            bad += 1
        # ---- re-plan after the first epoch of this session: fit the budget ----
        if ep == start_ep:
            train_el = train_s_before + time.time() - t_train
            fit_budget = int((a.time_budget_h * 3600 - train_el) // last_ep_s) + ep
            fit_wall = int((a.hard_stop_h * 3600 - (time.time() - t_start)) // last_ep_s) + ep
            fit = min(fit_budget, fit_wall)
            log(f"[check] epoch {ep}: {last_ep_s / 60:.1f} min/epoch -> {plan['epochs']} epochs need "
                f"{(plan['epochs'] - ep) * last_ep_s / 3600 + train_el / 3600:.2f} h of training; budget fits {fit}")
            if fit < plan["epochs"]:
                if fit < a.min_epochs:
                    return fail(f"at {last_ep_s / 60:.1f} min/epoch only {fit} epochs fit the budget "
                                f"({a.time_budget_h} h training, {a.hard_stop_h} h wall) < --min-epochs {a.min_epochs}")
                log(f"[check] re-planned: {plan['epochs']} -> {fit} epochs (cosine schedule follows)")
                plan["epochs"] = fit
        train_el = train_s_before + time.time() - t_train
        eta_s = (plan["epochs"] - ep) * last_ep_s
        save_checkpoint(out / LAST_CKPT, model, {
            **meta_common, "epoch": ep, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(), "hist": hist, "best": best, "best_ep": best_ep, "bad": bad,
            "plan_epochs": plan["epochs"], "train_seconds": train_el,
            "sampler_rng": sampler.rng.bit_generator.state if a.batching == "bucket" else None})
        status(state="training", epoch=ep, planned_epochs=plan["epochs"], val_top1=round(100 * v["top1"], 2),
               val_top5=round(100 * v["top5"], 2), best_val_top1=round(100 * best, 2), best_epoch=best_ep,
               epoch_s=round(last_ep_s), train_elapsed_h=round(train_el / 3600, 2), eta_h=round(eta_s / 3600, 2),
               n_train=len(tr_i), n_val=len(va_i))
        log(f"[epoch {ep}/{plan['epochs']}] train loss {h['train_loss']:.3f} top1 {100 * h['train_top1']:.1f} | val loss "
            f"{v['loss']:.3f} top1 {100 * v['top1']:.2f} top5 {100 * v['top5']:.2f}{' *' if improved else ''} | "
            f"lr {h['lr']:.2e} | {last_ep_s:.0f} s | ETA {eta_s / 3600:.2f} h")
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(h))
            w.writeheader()
            w.writerows(hist)
        (out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
        if bad >= a.patience:
            log(f"[train] early stop: no val top-1 improvement for {a.patience} epochs (best {100 * best:.2f} at {best_ep})")
            break
        ep += 1
    train_s = train_s_before + time.time() - t_train
    plot_curves(hist, out / "curves.png")
    if not hist or best_ep < 1:
        return fail("no epoch finished: no checkpoint")
    finished = hist[-1]["epoch"] >= plan["epochs"] or bad >= a.patience

    reload_txt = ""
    if not a.no_final_check:  # the checkpoint must load exactly like the INCLUDE ones (strict head swap)
        _, info = oh.load_pretrained(cfg_path, ck_dir / "asl_stgcn.ckpt", num_class=100)
        m250, info250 = oh.load_pretrained(cfg_path, ck_dir / "asl_stgcn.ckpt")
        re = evaluate(m250.to(device), val_x, val_y, device, amp)
        reload_txt = f"; reloaded checkpoint val top-1 {100 * re['top1']:.2f}% (head swap to 100: missing {info['missing']})"
        log(f"[check] reload ok{reload_txt}")
    best_h = next(h for h in hist if h["epoch"] == best_ep)
    lines = [f"# M4 ASL (GISLR) pretraining of ST-GCN{'' if finished else ' (NOT finished: resume to continue)'}", "",
             f"Generated {dt.datetime.now().isoformat(timespec='seconds')}, commit {tr.git_commit()}, device "
             f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else device}", "",
             f"- data: {len(xs)} prepared sequences ({prepared}), {len(classes)} signs; manifest: "
             f"{report['manifest'].get('n_missing_files')} files missing, complete={report['manifest'].get('complete')}",
             f"- split: signer-independent, val signers {val_signers}: {len(tr_i)} train / {len(va_i)} val sequences",
             f"- mirror mode `{a.mirror}`: mirrored signers {meta_common['mirrored_signers']}",
             f"- model: OpenHands ST-GCN, include_stgcn config, {n_params / 1e6:.2f} M params",
             f"- training: {len(hist)} epochs done of {plan['epochs']} planned (asked {a.epochs}, patience {a.patience}), "
             f"{a.batching} batches of {a.batch_size}, Adam lr {a.lr}, cosine, label smoothing {a.label_smoothing}, amp {amp}",
             f"- **best val top-1 {100 * best:.2f}%** (top-5 {100 * best_h['val_top5']:.2f}%) at epoch {best_ep}{reload_txt}",
             f"- time: {np.mean([h['seconds'] for h in hist]) / 60:.1f} min/epoch, training {train_s / 3600:.2f} h "
             f"(all sessions), this session wall {(time.time() - t_start) / 3600:.2f} h", "",
             "Checkpoint: `asl_stgcn/asl_stgcn.ckpt` (+ `asl_stgcn/config.yaml`), loadable with "
             "`openhands_compat.load_pretrained(config, ckpt, num_class=100)` (strict head swap).", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    status(state="done" if finished else "budget_reached", epoch=hist[-1]["epoch"], planned_epochs=plan["epochs"],
           best_val_top1=round(100 * best, 2), best_epoch=best_ep, n_train=len(tr_i), n_val=len(va_i),
           train_elapsed_h=round(train_s / 3600, 2))
    log("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
