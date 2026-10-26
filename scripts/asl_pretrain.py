"""Condition (d): pretrain OpenHands' ST-GCN (the include_stgcn architecture: 27 nodes, x/y, FC head) from scratch
on ASL (Google GISLR, Kaggle `asl-signs`: 94,477 sequences, 250 signs, 21 signers) and save a checkpoint that
`openhands_compat.load_pretrained` loads like the INCLUDE ones (strict head swap to the 100 PSL classes).

    # Kaggle (kernel rumooz-m4-asl-pretrain; GISLR data + rumooz-code attached, GPU, Internet ON):
    python /kaggle/input/.../rumooz-code/scripts/asl_pretrain.py
    # local smoke test on a few downloaded parquets (CPU, minutes):
    .venv\\Scripts\\python scripts\\asl_pretrain.py --data-root data/external/asl_signs/sample/asl-signs \\
        --train-csv data/external/asl_signs/mirror_meta/asl-signs/train.csv --allow-missing --epochs 2 \\
        --val-signers 3 --workers 0 --out results/asl_pretrain_smoke

Pipeline (identical to the PSL fine-tuning input, configs/experiments/m3_grid.yaml `loader`):
  parquet -> (T, 543, 3) via rumooz_ml.asl_data (type + landmark_index mapping, NaN = missing)
  -> handedness canonicalisation per signer (`--mirror signer`, see below)
  -> dataset.prepare_clip: canvas step for the GISLR frame (asl_data.GISLR_FRAME), 25 fps, no gap filling,
     OpenHands PoseSelect(27) + CenterAndScaleNormalize, missing points at missing_xy (-3.78, -2.94)
  -> training: batches zero-padded to the longest clip of the batch (OpenHands collate; batches of similar
     length by default, `--batching random` = random batches), train.augment (shear 0.1,
     rotation 0.1, scale 0.1, time stretch 0.2), Adam, cosine schedule, label smoothing.
Split: signer-independent: `--val-signers` participants (seeded) are held out for validation (early stopping and
the reported accuracy); the rest train. Validation runs in eval mode WITHOUT padding (clips of equal length are
batched together, which gives exactly the one-clip-at-a-time numbers, as in the M3 evaluation).

Handedness: MediaPipe labels hands by the body it sees, so a signer whose dominant hand is labelled left_hand is
either left-handed or was recorded mirrored; the two cannot be told apart from landmarks. PSL signers in our data
are right-dominant with the dominant hand labelled right_hand. `--mirror signer` mirrors (asl_data.mirror_lm) all
sequences of a signer whose sequences are mostly left-dominant (more frames with the left hand detected than the
right), so every ASL signer looks right-dominant like PSL. `--mirror none` keeps the data as is (ablation).

Outputs in --out (default /kaggle/working/asl_pretrain on Kaggle, else results/asl_pretrain):
  asl_stgcn/asl_stgcn.ckpt   best validation top-1 (state_dict with `model.` prefix, classes, epoch, metrics)
  asl_stgcn/config.yaml      the include_stgcn OpenHands config (same architecture)
  history.csv / history.json per epoch: train loss / top-1, val loss / top-1 / top-5, lr, seconds
  prep_report.json           data checks (counts, missing files, lengths, per-signer handedness, mirror decisions)
  summary.md, curves.png, asl_pretrain.log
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
from rumooz_ml import dataset as ds  # noqa: E402

ON_KAGGLE = Path("/kaggle/working").exists()
STGCN_CONFIG_REL = "include_stgcn/include/st_gcn/config.yaml"
# Loader settings: keep identical to configs/experiments/m3_grid.yaml / m4_grid.yaml `loader`.
LOADER = dict(target_fps=25.0, max_gap_s=0.0, canvas_aspect=16 / 9, missing_xy=(-3.78, -2.94))


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

def find_gislr_root(input_root: Path, max_depth: int = 5) -> Path:
    """Folder holding train.csv AND train_landmark_files/ under the Kaggle input root (breadth-first; never
    descends into train_landmark_files)."""
    frontier = [Path(input_root)]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / "train.csv").is_file() and (d / "train_landmark_files").is_dir():
                return d
            nxt += sorted(c for c in d.iterdir() if c.is_dir() and not c.name.startswith(".")
                          and c.name != "train_landmark_files")
        frontier = nxt
    raise SystemExit(f"no GISLR data (train.csv + train_landmark_files/) under {input_root}: attach the asl-signs "
                     "data (competition or the mirror dataset)")


def _prep_one(args):
    """Worker: one parquet -> (index, x_plain, x_mirrored, n_left_frames, n_right_frames, n_frames_raw) or an error."""
    i, path, max_frames = args
    try:
        cfg = ds.LoaderConfig(**LOADER)
        lm, frames = asl.read_parquet(path)
        nl = int((~np.isnan(lm[:, 33:54, 0]).all(1)).sum())
        nr = int((~np.isnan(lm[:, 54:75, 0]).all(1)).sum())
        w, h = asl.GISLR_FRAME
        t_ms = asl.frames_to_ms(frames)
        x0, _ = ds.prepare_clip(lm, asl.GISLR_FPS, w, h, t_ms=t_ms, cfg=cfg)
        x1, _ = ds.prepare_clip(asl.mirror_lm(lm), asl.GISLR_FPS, w, h, t_ms=t_ms, cfg=cfg)
        if max_frames and x0.shape[1] > max_frames:
            import torch
            idx = torch.linspace(0, x0.shape[1] - 1, max_frames).round().long()
            x0, x1 = x0[:, idx], x1[:, idx]
        return i, x0.numpy(), x1.numpy(), nl, nr, len(lm), None
    except Exception as e:  # reported, never silently dropped
        return i, None, None, 0, 0, 0, f"{type(e).__name__}: {e}"


def _pool_init():
    import torch

    torch.set_num_threads(1)


def prepare_all(rows: list[dict], root: Path, workers: int, max_frames: int, log) -> tuple[list, dict]:
    import multiprocessing as mp

    jobs = [(i, str(root / r["path"]), max_frames) for i, r in enumerate(rows)]
    out = [None] * len(rows)
    errors = []
    t0 = time.time()
    if workers > 0:
        ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
        with ctx.Pool(workers, initializer=_pool_init) as pool:
            for k, res in enumerate(pool.imap_unordered(_prep_one, jobs, chunksize=64)):
                out[res[0]] = res
                if (k + 1) % 10000 == 0:
                    log(f"[prep] {k + 1}/{len(jobs)} ({time.time() - t0:.0f} s)")
    else:
        for k, j in enumerate(jobs):
            res = _prep_one(j)
            out[res[0]] = res
    for res in out:
        if res[6] is not None:
            errors.append({"path": rows[res[0]]["path"], "error": res[6]})
    log(f"[prep] {len(rows)} sequences in {time.time() - t0:.0f} s, {len(errors)} errors")
    return out, {"errors": errors[:50], "n_errors": len(errors), "prep_seconds": round(time.time() - t0, 1)}


def mirror_decisions(rows: list[dict], prepped: list, mode: str) -> tuple[dict[str, bool], dict]:
    """Per signer: share of sequences with more left- than right-hand frames -> mirror if > 0.5 (mode 'signer')."""
    by = defaultdict(lambda: {"n": 0, "left_dom": 0, "right_dom": 0, "lh_frames": 0, "rh_frames": 0, "frames": 0})
    for r, p in zip(rows, prepped):
        if p[6] is not None:
            continue
        s = by[r["participant_id"]]
        s["n"] += 1
        s["left_dom"] += int(p[3] > p[4])
        s["right_dom"] += int(p[4] > p[3])
        s["lh_frames"] += p[3]
        s["rh_frames"] += p[4]
        s["frames"] += p[5]
    stats = {}
    dec = {}
    for pid, s in sorted(by.items(), key=lambda kv: (len(kv[0]), kv[0])):
        share = s["left_dom"] / max(1, s["left_dom"] + s["right_dom"])
        stats[pid] = {**s, "left_dominant_share": round(share, 4),
                      "lh_rate": round(s["lh_frames"] / max(1, s["frames"]), 4),
                      "rh_rate": round(s["rh_frames"] / max(1, s["frames"]), 4)}
        dec[pid] = (mode == "all") or (mode == "signer" and share > 0.5)
        stats[pid]["mirrored"] = dec[pid]
    return dec, stats


# ---------------------------------------------------------------------------------------------
# Training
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


PREPARED_NAME = "asl_prepared.npz"


def load_parquets(a, data_root: Path, train_csv: Path, log):
    """train.csv + parquets -> (xs list of (2, T, 27) float32, ys, pids, classes, report), mirror decision applied."""
    rows_all = asl.read_train_csv(train_csv)
    report: dict = {"train_csv": str(train_csv), "n_rows_csv": len(rows_all),
                    "n_signs_csv": len(asl.sign_classes(rows_all)),
                    "n_participants_csv": len({r["participant_id"] for r in rows_all})}
    # one directory listing per participant folder instead of 94k stat calls (slow on a mounted dataset)
    listed: dict[str, set] = {}
    for d in sorted({str(Path(r["path"]).parent) for r in rows_all}):
        try:
            listed[d] = {e.name for e in os.scandir(data_root / d) if e.is_file()}
        except FileNotFoundError:
            listed[d] = set()
    exists = [Path(r["path"]).name in listed[str(Path(r["path"]).parent)] for r in rows_all]
    missing = [r["path"] for r, e in zip(rows_all, exists) if not e]
    report["n_missing_files"] = len(missing)
    report["missing_examples"] = missing[:20]
    log(f"[data] train.csv: {len(rows_all)} rows, {report['n_signs_csv']} signs, {report['n_participants_csv']} "
        f"participants; {len(missing)} parquet files missing")
    if len(missing) > a.max_missing and not a.allow_missing:
        raise SystemExit(f"{len(missing)} parquet files listed in train.csv are missing (e.g. {missing[:3]}); "
                         "the data source is incomplete (pass --allow-missing to train on the rest)")
    if len(rows_all) != asl.NUM_SEQUENCES and not (a.limit or a.allow_missing):
        log(f"[data] WARNING expected {asl.NUM_SEQUENCES} sequences, train.csv has {len(rows_all)}")
    rows = [r for r, e in zip(rows_all, exists) if e]
    if a.limit:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), size=min(a.limit, len(rows)), replace=False))]
    classes = asl.sign_classes(rows_all)  # always the full 250 so the head size never depends on --limit
    cid = {c: i for i, c in enumerate(classes)}

    # ---- prepare ----
    prepped, prep_rep = prepare_all(rows, data_root, a.workers, a.max_frames, log)
    report.update(prep_rep)
    dec, signer_stats = mirror_decisions(rows, prepped, a.mirror)
    report["signers"] = signer_stats
    report["mirror_mode"] = a.mirror
    log("[hands] per signer (left-dominant share -> mirrored): " +
        ", ".join(f"{p}: {s['left_dominant_share']:.2f}{'->M' if s['mirrored'] else ''}" for p, s in signer_stats.items()))
    keep = [k for k, p in enumerate(prepped) if p[6] is None]
    xs = [prepped[k][2] if dec[rows[k]["participant_id"]] else prepped[k][1] for k in keep]
    ys = [cid[rows[k]["sign"]] for k in keep]
    pids = [rows[k]["participant_id"] for k in keep]
    del prepped
    lens = np.array([x.shape[1] for x in xs])
    report["frames_after_resampling"] = {"mean": float(lens.mean()), "median": float(np.median(lens)),
                                         "p95": float(np.percentile(lens, 95)), "max": int(lens.max()),
                                         "min": int(lens.min()), "capped_at": a.max_frames}
    log(f"[data] {len(xs)} sequences ready; frames at 25 fps mean {lens.mean():.1f} median {np.median(lens):.0f} "
        f"p95 {np.percentile(lens, 95):.0f} max {lens.max()}")

    report["mirror_mode"] = a.mirror
    return xs, ys, pids, classes, report


def save_prepared(path: Path, xs, ys, pids, classes, report) -> None:
    """Prepared tensors in one npz (float16, concatenated over time) so a GPU session can skip the parquets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([x.shape[1] for x in xs], dtype=np.int32)
    X = np.concatenate([x.transpose(1, 0, 2) for x in xs]).astype(np.float16)  # (sum T, 2, 27)
    np.savez(path, X=X, lens=lens, y=np.array(ys, dtype=np.int16), pid=np.array(pids),
             classes=np.array(classes), report=json.dumps(report))


def load_prepared(path: Path):
    with np.load(path, allow_pickle=False) as z:
        X, lens = z["X"].astype(np.float32), z["lens"]
        ys, pids, classes = z["y"].astype(int).tolist(), [str(p) for p in z["pid"]], [str(c) for c in z["classes"]]
        report = json.loads(str(z["report"]))
    offs = np.concatenate([[0], np.cumsum(lens)])
    xs = [np.ascontiguousarray(X[offs[i]:offs[i + 1]].transpose(1, 0, 2)) for i in range(len(lens))]
    report["prepared_from"] = str(path)
    return xs, ys, pids, classes, report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="folder with train_landmark_files/ (default: searched under the input root)")
    ap.add_argument("--train-csv", help="default <data-root>/train.csv")
    ap.add_argument("--input-root", help="Kaggle input root (default $RUMOOZ_KAGGLE_INPUT, else /kaggle/input)")
    ap.add_argument("--models-root", help="folder with include_stgcn/ (default: local models/openhands, else "
                                          "downloaded to <scratch>/models/openhands)")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--allow-missing", action="store_true", help="skip train.csv rows whose parquet is missing")
    ap.add_argument("--max-missing", type=int, default=0,
                    help="tolerate up to N missing parquet files (skipped, reported); more -> stop")
    ap.add_argument("--limit", type=int, help="use only N sequences (smoke tests)")
    ap.add_argument("--val-signers", type=int, default=3)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mirror", choices=["signer", "none", "all"], default="signer")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=20, help="early stopping on val top-1 (epochs)")
    ap.add_argument("--time-budget-h", type=float, default=8.0, help="stop starting epochs after this (training)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=256, help="longer clips are uniformly subsampled (rare)")
    ap.add_argument("--batching", choices=["bucket", "random"], default="bucket",
                    help="bucket = batches of similar length (fast); random = OpenHands-style random batches")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--save-prepared", help=f"also write the prepared tensors to this file ({PREPARED_NAME})")
    ap.add_argument("--prep-only", action="store_true", help="stop after preparing (CPU session: no GPU quota)")
    ap.add_argument("--prepared", help=f"train from a {PREPARED_NAME} instead of the parquets ('auto' = search the "
                                        "input root, e.g. an attached prep kernel output)")
    a = ap.parse_args(argv)

    import torch

    from rumooz_ml import kaggle_setup as ks
    from rumooz_ml import openhands_compat as oh
    from rumooz_ml import train as tr

    out = Path(a.out) if a.out else (Path("/kaggle/working/asl_pretrain") if ON_KAGGLE else ROOT / "results/asl_pretrain")
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "asl_pretrain.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    t_start = time.time()
    device = tr.auto_device()
    log(f"=== asl_pretrain commit={tr.git_commit()} device={device} args={vars(a)}")

    # ---- inputs ----
    input_root = ks.kaggle_input_root(a.input_root)
    prepared = None
    if a.prepared:
        prepared = Path(a.prepared) if a.prepared != "auto" else next(iter(ks.find_files(input_root, PREPARED_NAME)), None)
        if prepared is None or not prepared.is_file():
            raise SystemExit(f"--prepared {a.prepared}: no {PREPARED_NAME} found (under {input_root})")
    data_root = train_csv = None
    if prepared is None:
        data_root = Path(a.data_root) if a.data_root else find_gislr_root(input_root)
        train_csv = Path(a.train_csv) if a.train_csv else data_root / "train.csv"
    if a.models_root:
        models_root = Path(a.models_root)
    elif (ROOT / "models/openhands" / STGCN_CONFIG_REL).exists():
        models_root = ROOT / "models/openhands"
    else:
        models_root = ks.prepare_checkpoints(ks.scratch_root() / "models" / "openhands", names=["include_stgcn"], log=log)
    cfg_path = models_root / STGCN_CONFIG_REL
    log(f"data {prepared or data_root} csv {train_csv} config {cfg_path}")

    if prepared is not None:
        xs, ys, pids, classes, report = load_prepared(prepared)
        log(f"[data] {len(xs)} prepared sequences from {prepared} (mirror mode {report.get('mirror_mode')})")
    else:
        xs, ys, pids, classes, report = load_parquets(a, data_root, train_csv, log)
        if a.save_prepared:
            save_prepared(Path(a.save_prepared), xs, ys, pids, classes, report)
            log(f"[data] prepared data saved to {a.save_prepared}")
    if a.prep_only:
        (out / "prep_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        log(f"[data] --prep-only: done in {(time.time() - t_start) / 60:.1f} min")
        return
    cid = {c: i for i, c in enumerate(classes)}
    lens = np.array([x.shape[1] for x in xs])

    # ---- split ----
    if False:
        pass

    # ---- split ----
    split_rows = [{"participant_id": p} for p in pids]
    _, _, val_signers = asl.signer_split(split_rows, a.val_signers, a.split_seed)
    vs = set(val_signers)
    tr_i = [i for i, p in enumerate(pids) if p not in vs]
    va_i = [i for i, p in enumerate(pids) if p in vs]
    report["split"] = {"kind": "signer-independent", "val_signers": val_signers, "n_train": len(tr_i),
                       "n_val": len(va_i), "split_seed": a.split_seed,
                       "train_signs": len({ys[i] for i in tr_i}), "val_signs": len({ys[i] for i in va_i})}
    log(f"[split] val signers {val_signers}: train {len(tr_i)} / val {len(va_i)} sequences")
    (out / "prep_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # ---- model ----
    if device.type == "cuda":  # first CUDA call only after the worker pool (fork) is done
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
    steps_per_epoch = len(loader)
    total = max(1, a.epochs * steps_per_epoch)
    warm = int(a.warmup_epochs * steps_per_epoch)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp = device.type == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    log(f"[model] ST-GCN (include_stgcn config) {n_params / 1e6:.2f} M params, {len(classes)} classes; "
        f"{steps_per_epoch} steps/epoch ({a.batching} batches of {a.batch_size}), amp={amp}")

    ck_dir = out / "asl_stgcn"
    ck_dir.mkdir(exist_ok=True)
    shutil.copy2(cfg_path, ck_dir / "config.yaml")
    meta_common = {"classes": classes, "num_class": len(classes), "source": "GISLR asl-signs (CC BY 4.0)",
                   "architecture_config": STGCN_CONFIG_REL, "loader": LOADER, "mirror_mode": report.get("mirror_mode"),
                   "mirrored_signers": [p for p, v in report.get("signers", {}).items() if v.get("mirrored")],
                   "split": report["split"],
                   "gislr_frame": list(asl.GISLR_FRAME), "gislr_fps": asl.GISLR_FPS, "args": vars(a),
                   "git_commit": tr.git_commit(), "train_cfg": asdict(tcfg)}
    hist, best, best_ep, bad = [], -1.0, -1, 0
    t_train = time.time()
    for ep in range(1, a.epochs + 1):
        if (time.time() - t_start) / 3600 > a.time_budget_h:
            log(f"[train] time budget {a.time_budget_h} h reached before epoch {ep}: stopping")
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
        v = evaluate(model, val_x, val_y, device, amp)
        h = {"epoch": ep, "train_loss": tot / max(n, 1), "train_top1": hit / max(n, 1), "val_loss": v["loss"],
             "val_top1": v["top1"], "val_top5": v["top5"], "lr": opt.param_groups[0]["lr"],
             "seconds": round(time.time() - t_ep, 1), "skipped_steps": skipped}
        hist.append(h)
        improved = v["top1"] > best
        if improved:
            best, best_ep, bad = v["top1"], ep, 0
            save_checkpoint(ck_dir / "asl_stgcn.ckpt", model, {**meta_common, "epoch": ep, "val_top1": v["top1"],
                                                                "val_top5": v["top5"], "val_loss": v["loss"]})
        else:
            bad += 1
        log(f"[epoch {ep}/{a.epochs}] train loss {h['train_loss']:.3f} top1 {100 * h['train_top1']:.1f} | val loss "
            f"{v['loss']:.3f} top1 {100 * v['top1']:.2f} top5 {100 * v['top5']:.2f}{' *' if improved else ''} | "
            f"lr {h['lr']:.2e} | {h['seconds']:.0f} s")
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(h))
            w.writeheader()
            w.writerows(hist)
        if bad >= a.patience:
            log(f"[train] early stop: no val top-1 improvement for {a.patience} epochs (best {100 * best:.2f} at {best_ep})")
            break
    train_s = time.time() - t_train
    (out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    plot_curves(hist, out / "curves.png")

    if not hist or best_ep < 1:
        msg = f"no epoch finished (time budget {a.time_budget_h} h used up by data preparation?): no checkpoint"
        (out / "summary.md").write_text("# M4 ASL pretraining FAILED\n\n" + msg + "\n", encoding="utf-8")
        raise SystemExit(msg)
    # ---- check the checkpoint loads exactly like the INCLUDE ones (strict head swap to 100 classes) ----
    m100, info = oh.load_pretrained(cfg_path, ck_dir / "asl_stgcn.ckpt", num_class=100)
    m250, info250 = oh.load_pretrained(cfg_path, ck_dir / "asl_stgcn.ckpt")
    re = evaluate(m250.to(device), val_x, val_y, device, amp)
    log(f"[check] reload: 250-class strict load {info250['missing']} / head swap to 100 missing={info['missing']}; "
        f"reloaded val top-1 {100 * re['top1']:.2f}")
    wall = time.time() - t_start
    lines = ["# M4 ASL (GISLR) pretraining of ST-GCN", "",
             f"Generated {dt.datetime.now().isoformat(timespec='seconds')}, commit {tr.git_commit()}, device "
             f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else device}", "",
             f"- data: {len(xs)} sequences ({report['n_rows_csv']} in train.csv, {report['n_missing_files']} files missing, "
             f"{report.get('n_errors')} unreadable), {len(classes)} signs",
             f"- split: signer-independent, val signers {val_signers}: {len(tr_i)} train / {len(va_i)} val sequences",
             f"- mirror mode `{a.mirror}`: mirrored signers {meta_common['mirrored_signers']}",
             f"- model: OpenHands ST-GCN, include_stgcn config, {n_params / 1e6:.2f} M params",
             f"- training: {len(hist)} epochs (max {a.epochs}, patience {a.patience}), {a.batching} batches of {a.batch_size}, Adam lr {a.lr}, "
             f"cosine, label smoothing {a.label_smoothing}, amp {amp}",
             f"- **best val top-1 {100 * best:.2f}%** (top-5 {100 * hist[best_ep - 1]['val_top5']:.2f}%) at epoch {best_ep}; "
             f"reloaded checkpoint val top-1 {100 * re['top1']:.2f}%",
             f"- time: data preparation {report.get('prep_seconds', 0) / 60:.1f} min (this session: "
             f"{'loaded prepared file' if prepared else 'from parquets'}), training {train_s / 3600:.2f} h, "
             f"wall {wall / 3600:.2f} h", "",
             "Checkpoint: `asl_stgcn/asl_stgcn.ckpt` (+ `asl_stgcn/config.yaml`), loadable with "
             "`openhands_compat.load_pretrained(config, ckpt, num_class=100)` (strict head swap).", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
