"""Training / evaluation loop for fine-tuning OpenHands pose models on PSL (CPU or GPU).

Conditions are described by a small spec (from the experiment YAML), so new backbones
(e.g. an ASL-pretrained model, step d) only need a new `kind` in `build_condition`:

    kind: openhands   config: <OpenHands config.yaml>   ckpt: <.ckpt> or null (= from scratch)
    kind: dpc         ckpt: <raw_dpc or include_dpc .ckpt>   pretrain_cfg: <optional yaml>

Batch norm and padding (OpenHands pads every batch with zero frames to the longest clip; the
released ST-GCN `data_bn` statistics imply ~41% padding):
  - training: batch norm in train mode (normal `model.train()`), batches padded the same way
    as upstream (`pad_mode: batch_max`, zeros appended at the end) or to a fixed length;
  - evaluation: `model.eval()` and one clip per forward pass, no padding (`eval_pad: none`),
    so a test score never depends on which other clips share its batch. Unchanged INCLUDE
    checkpoints, no recalibration: ST-GCN 91.05% (bs 1) vs 90.93% (OpenHands' padded batch-64
    validation, = the checkpoint's own logged val_acc), but SL-GCN 88.85% vs 94.24%, so for
    models trained on padded batches the padding is part of what they learned. A fixed padded
    length (`pad_mode: fixed` + `eval_pad: fixed`) is available for comparison. Recorded in every result.
  - optional (`bn_recalibrate`, default OFF): `recalibrate_bn` re-estimates every BN layer's running
    statistics on the training clips fed exactly like the evaluation (one unpadded clip at a time;
    training clips only, so no leakage). It looked good on the 3-word overfit smoke test, but on a
    real pilot (include_stgcn, 100 words, 1-shot, 30 epochs, scored on the unused dictionary take)
    it HALVED accuracy: 26.1% top-1 / 51.1% top-5 with the running statistics from training vs
    13.0% / 33.7% recalibrated (training-set loss 2.38 vs 3.24): the layers after each BN were
    trained on padded-batch statistics, and swapping in unpadded ones shifts every feature.
  - DPC models always take a fixed 100 frames (10 windows x 10, front zero padding), the input
    that reproduces include_dpc's own logged INCLUDE val_acc (94.98%; 6 windows: 75.0%).
"""
from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import augment27 as aug27
from . import openhands_compat as oh


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-3                 # head (and whole model when training from scratch)
    backbone_lr_mult: float = 0.1    # pretrained backbone lr = lr * mult
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    pad_mode: str = "batch_max"      # batch_max (OpenHands collate) | fixed
    fixed_len: int = 64
    eval_pad: str = "none"           # none (batch size 1) | fixed
    # augmentation (applied after normalisation, like OpenHands' configs)
    shear_std: float = 0.1
    rotation_std: float = 0.1
    scale_std: float = 0.1
    time_stretch: float = 0.2        # factor drawn from U(1-x, 1+x), nearest-frame resampling
    augment: bool = True
    bn_recalibrate: bool = False     # re-estimate BN running stats on unpadded training clips (hurt in the pilot)
    grad_clip: float = 5.0
    log_every: int = 1
    # ---- M5 (all off by default; then training is exactly the M3 loop) ----
    # augmentations on the normalised 27-point clip (rumooz_ml/augment27.py), applied before the M3 ones
    aug_missing_xy: tuple[float, float] | None = None  # missing-point spot; train_grid copies loader.missing_xy
    mirror_p: float = 0.0            # swap left/right + flip x
    stretch_p: float = 0.0           # body proportions (head, upper arm, forearm, hand) ~ N(1, stretch_std)
    stretch_std: float = 0.1
    bottom_crop_p: float = 0.0       # hands below a random line y0 ~ U(bottom_crop_y) become missing
    bottom_crop_y: tuple[float, float] = (0.8, 2.2)
    bottom_crop_pose: bool = False
    hand_drop_p: float = 0.0         # one or both hands missing for a random stretch of frames
    hand_drop_both_p: float = 0.3
    hand_drop_frac: tuple[float, float] = (0.1, 0.6)
    jitter_std: float = 0.0          # Gaussian noise on present points (shoulder widths)
    frame_drop_p: float = 0.0        # drop frames at random (rate ~ U(0, frame_drop_max))
    frame_drop_max: float = 0.2
    # two-stage fine-tuning (pretrained models only): stage 1 trains only the new head with the backbone frozen
    # for freeze_epochs (or round(freeze_frac * epochs)) of the `epochs`; stage 2 trains everything as usual
    # (head lr, backbone lr * backbone_lr_mult), with a fresh optimiser and cosine schedule per stage
    freeze_epochs: int = 0
    freeze_frac: float = 0.0
    stage1_lr: float | None = None   # head lr in stage 1 (default: lr)
    stage1_bn_eval: bool = True      # stage 1: frozen backbone in eval mode (its BN statistics stay fixed)
    # save the final weights as <run>__model.pt (fp16 state_dict + class order + spec + configs), to score new
    # test sets later without retraining (load with train.load_run_model). Off by default.
    save_checkpoint: bool = False


def n_freeze_epochs(cfg: TrainConfig) -> int:
    """Stage-1 (frozen backbone) epochs: freeze_epochs, else round(freeze_frac * epochs); never all epochs."""
    n = int(cfg.freeze_epochs) if cfg.freeze_epochs else int(round(float(cfg.freeze_frac) * cfg.epochs))
    return max(0, min(n, cfg.epochs - 1)) if n > 0 else 0


def auto_device(pref: str | None = None):
    import torch

    if pref and pref != "auto":
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed python / numpy / torch and (on GPU) ask for deterministic cuDNN / cuBLAS kernels, so a
    rerun of the same (condition, shots, seed) gives the same numbers. `warn_only` keeps ops without
    a deterministic CUDA kernel running (they only warn)."""
    import os

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed by deterministic cuBLAS
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def env_info() -> dict:
    """Library versions and device, stored with every run."""
    import platform

    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda if torch.cuda.is_available() else None}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def git_commit(repo: Path | None = None) -> str:
    """Short commit hash, with '-dirty' if tracked files have uncommitted changes."""
    repo = Path(repo or oh.REPO_ROOT)
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo,
                                    stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                        stderr=subprocess.DEVNULL, text=True).strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        f = repo / "GIT_COMMIT"  # written by scripts/package_for_kaggle.py
        return f.read_text(encoding="utf-8").strip() if f.exists() else "unknown"


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------

def resolve(p: str | None, root: Path) -> Path | None:
    if p is None:
        return None
    q = Path(p)
    return q if q.is_absolute() else Path(root) / q


def build_condition(spec: dict, num_class: int, models_root: Path) -> tuple[Any, str, dict]:
    """-> (model, input_kind 'full'|'dpc', load info). Every pretrained load goes through the
    strict loaders in openhands_compat (only the classifier may be missing)."""
    kind = spec.get("kind", "openhands")
    if kind == "openhands":
        cfg = resolve(spec["config"], models_root)
        if spec.get("ckpt"):
            model, info = oh.load_pretrained(cfg, resolve(spec["ckpt"], models_root), num_class=num_class)
            info["pretrained"] = True
        else:
            model, info = oh.build_model(cfg, num_class), {"pretrained": False}
        return model, "full", info
    if kind == "dpc":
        kw = {}
        if spec.get("pretrain_cfg"):
            kw["pretrain_cfg"] = resolve(spec["pretrain_cfg"], oh.REPO_ROOT)
        if spec.get("ckpt"):
            model, info = oh.load_dpc(resolve(spec["ckpt"], models_root), num_class=num_class,
                                      head_dropout=spec.get("head_dropout", 0.5), **kw)
            info["pretrained"] = True
        else:
            model = oh.build_dpc_finetuner(num_class, head_dropout=spec.get("head_dropout", 0.5), **kw)
            info = {"pretrained": False}
        return model, "dpc", info
    raise ValueError(f"unknown model kind {kind!r} (add it in rumooz_ml/train.py build_condition)")


def init_new_head(model, how: str | None) -> None:
    """Optional re-initialisation of the freshly created classifier (spec `head_init`).
    Upstream FC init is N(0, sqrt(2/num_class)) = std 0.14 for 100 classes; on top of a trained
    encoder that gives a first-epoch loss of ~9-13 (chance = 4.6), i.e. large early gradients into
    the pretrained backbone. 'zero' starts every class at equal logits (loss = ln K)."""
    if how in (None, "upstream"):
        return
    import torch

    lin = model.decoder.classifier if hasattr(model, "decoder") else model.final_fc[1]
    with torch.no_grad():
        if how == "zero":
            lin.weight.zero_()
            lin.bias.zero_()
        elif how.startswith("normal:"):
            lin.weight.normal_(0.0, float(how.split(":", 1)[1]))
            lin.bias.zero_()
        else:
            raise ValueError(f"head_init {how!r} (upstream | zero | normal:<std>)")


HEAD_PREFIXES = ("decoder.", "final_fc.", "final_bn.")


def head_parameters(model) -> tuple[list, list]:
    """(head params, backbone params). Head = OpenHands FC classifier or DPC final_bn/final_fc."""
    head, body = [], []
    for name, p in model.named_parameters():
        (head if name.startswith(HEAD_PREFIXES) else body).append(p)
    return head, body


def _backbone_eval_head_train(model) -> None:
    """Stage 1 of two-stage fine-tuning: everything in eval mode except the head modules."""
    model.eval()
    for name, mod in model.named_children():
        if f"{name}." in HEAD_PREFIXES:
            mod.train()


# ---------------------------------------------------------------------------------------------
# Augmentation and batching
# ---------------------------------------------------------------------------------------------

def time_stretch(x, factor: float):
    """(C, T, V) -> (C, round(T*factor), V) by nearest-frame index sampling (no blending, so
    OpenHands' 'missing' points are never mixed with real ones)."""
    import torch

    t = x.shape[1]
    n = max(2, int(round(t * factor)))
    idx = torch.linspace(0, t - 1, n).round().long()
    return x[:, idx]


def augment(x, cfg: TrainConfig):
    """Temporal + spatial augmentation on a normalised (2, T, 27) clip. Shear and rotation are
    OpenHands' own transforms (same as their INCLUDE configs). Their ScaleTransform draws the
    y-scale from N(0, std) (mean 0, a bug), so scaling is done here: isotropic N(1, std)."""
    import torch

    oh.install_stubs()
    from openhands.datasets.pose_transforms import RotatationTransform, ShearTransform

    if aug27.enabled(cfg):  # M5 augmentations (off by default: no random numbers drawn, M3 path unchanged)
        x = aug27.apply(x, cfg)
    if cfg.time_stretch > 0:
        x = time_stretch(x, float(np.random.uniform(1 - cfg.time_stretch, 1 + cfg.time_stretch)))
    d = {"frames": x.clone()}
    if cfg.shear_std > 0:
        d = ShearTransform(cfg.shear_std)(d)
    if cfg.rotation_std > 0:
        d = RotatationTransform(cfg.rotation_std)(d)
    x = d["frames"]
    if cfg.scale_std > 0:
        x = x * float(np.random.normal(1.0, cfg.scale_std))
    return x.to(torch.float32)


def pad_to(x, n: int):
    """(C, T, V) -> (C, n, V): zeros appended at the end (OpenHands collate) or uniform
    temporal subsampling if longer (PoseUniformSubsampling)."""
    import torch

    c, t, v = x.shape
    if t == n:
        return x
    if t > n:
        idx = torch.linspace(0, t - 1, n).long()
        return x[:, idx]
    return torch.cat([x, torch.zeros(c, n - t, v, dtype=x.dtype)], dim=1)


def collate(xs: list, input_kind: str, pad_mode: str, fixed_len: int):
    import torch

    if input_kind == "dpc":
        return torch.stack([oh.to_dpc_windows(x) for x in xs])
    if pad_mode == "fixed":
        return torch.stack([pad_to(x, fixed_len) for x in xs])
    if pad_mode in ("batch_max", "none"):
        n = max(x.shape[1] for x in xs)
        return torch.stack([pad_to(x, n) for x in xs])
    raise ValueError(pad_mode)


# ---------------------------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------------------------

def train_model(model, train_x: list, train_y: list[int], input_kind: str, cfg: TrainConfig,
                device, pretrained: bool, log=print) -> dict[str, list[float]]:
    """Plain supervised fine-tuning; returns {"epoch": mean loss per epoch, "step": loss per step}.

    Two-stage option (M5, pretrained models only, `freeze_epochs` / `freeze_frac` > 0): the first stage trains
    only the head (backbone parameters frozen, backbone in eval mode if `stage1_bn_eval`) with its own Adam at
    `stage1_lr` and a cosine schedule over the stage; then stage 2 is the normal loop over the remaining epochs.
    With no freezing this is exactly the M3 loop (one stage, same optimiser, schedule and random draws)."""
    import torch

    model.to(device)
    head, body = head_parameters(model)
    n = len(train_x)
    steps_per_epoch = max(1, math.ceil(n / cfg.batch_size))
    n_freeze = n_freeze_epochs(cfg) if (pretrained and body) else 0
    if (cfg.freeze_epochs or cfg.freeze_frac) and not n_freeze:
        log("  two-stage fine-tuning requested but the model is not pretrained (or has no backbone): one stage")
    stages = ([("head", n_freeze)] if n_freeze else []) + [("all", cfg.epochs - n_freeze)]
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    y_all = torch.tensor(train_y, dtype=torch.long)
    curve, steps = [], []
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    n_skipped = 0
    ep = -1
    for stage, n_ep in stages:
        if stage == "head":
            for p_ in body:
                p_.requires_grad_(False)
            opt = torch.optim.Adam([{"params": head, "lr": cfg.stage1_lr or cfg.lr}], weight_decay=cfg.weight_decay)
            log(f"  stage 1: head only for {n_ep} epochs (lr {cfg.stage1_lr or cfg.lr}, backbone frozen"
                f"{', eval mode' if cfg.stage1_bn_eval else ''})")
        else:
            if n_freeze:
                for p_ in body:
                    p_.requires_grad_(True)
                log(f"  stage 2: all layers for {n_ep} epochs")
            groups = [{"params": head, "lr": cfg.lr}]
            if body:
                groups.append({"params": body, "lr": cfg.lr * (cfg.backbone_lr_mult if pretrained else 1.0)})
            opt = torch.optim.Adam(groups, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep * steps_per_epoch))
        ep, n_skipped = _epochs(model, train_x, y_all, input_kind, cfg, device, opt, sched, loss_fn, bns, n_ep,
                                ep, stage, steps_per_epoch, curve, steps, n_skipped, log)
    if n_skipped:
        log(f"  WARNING skipped {n_skipped} steps with a non-finite loss")
    return {"epoch": curve, "step": steps, "skipped": n_skipped}


def _epochs(model, train_x, y_all, input_kind, cfg, device, opt, sched, loss_fn, bns, n_ep, ep, stage,
            steps_per_epoch, curve, steps, n_skipped, log):
    """`n_ep` epochs of the training loop (the M3 loop body). Returns (last global epoch index, n_skipped)."""
    import torch

    n = len(train_x)
    for _ in range(n_ep):
        ep += 1
        model.train()  # batch norm in train mode while fine-tuning
        if stage == "head" and cfg.stage1_bn_eval:
            _backbone_eval_head_train(model)
        perm = np.random.permutation(n)
        tot, cnt = 0.0, 0
        for b in range(steps_per_epoch):
            idx = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            if len(idx) < 2:  # BatchNorm cannot train on a single sample
                continue
            xs = [augment(train_x[i], cfg) if cfg.augment else train_x[i] for i in idx]
            xb = collate(xs, input_kind, cfg.pad_mode, cfg.fixed_len).to(device)
            yb = y_all[idx].to(device)
            bn_state = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                # OpenHands' SL-GCN DropGraph divides by mask.sum(), which is 0 when every joint of
                # the batch is dropped (likely with tiny batches) -> NaN. Skip the step and undo the
                # BN running-stat update of that forward pass.
                for m, (rm, rv) in zip(bns, bn_state):
                    m.running_mean.copy_(rm)
                    m.running_var.copy_(rv)
                n_skipped += 1
                sched.step()
                continue
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            steps.append(float(loss))
            tot += float(loss) * len(idx)
            cnt += len(idx)
        curve.append(tot / max(cnt, 1))
        if cfg.log_every and (ep % cfg.log_every == 0 or ep == cfg.epochs - 1):
            log(f"  epoch {ep + 1}/{cfg.epochs} loss {curve[-1]:.4f}")
    return ep, n_skipped


def predict(model, xs: list, input_kind: str, device, eval_pad: str = "none", fixed_len: int = 64,
            batch_size: int = 1):
    """Logits (N, K) with the model in eval mode. eval_pad 'none' runs one clip at a time."""
    import torch

    model.to(device).eval()
    out = []
    bs = 1 if (eval_pad == "none" and input_kind != "dpc") else batch_size
    with torch.no_grad():
        for i in range(0, len(xs), bs):
            xb = collate(xs[i:i + bs], input_kind, "fixed" if eval_pad == "fixed" else "batch_max", fixed_len)
            out.append(model(xb.to(device)).float().cpu())
    return torch.cat(out) if out else torch.zeros(0)


def recalibrate_bn(model, xs: list, input_kind: str, device, cfg: TrainConfig) -> int:
    """Exact batch-norm recalibration ("precise BN") for the evaluation protocol.

    During fine-tuning BN runs in train mode on zero-padded batches, so its running statistics
    mix padding frames and batch-to-batch noise, while evaluation feeds one unpadded clip at a
    time. Here every BN layer, in forward order, gets the exact population mean/variance of its
    input over all (clip, frame, joint) positions of the (un-augmented) training clips, fed one
    at a time exactly as in `predict`, with all earlier layers already recalibrated. One pass
    over the training clips per BN layer. Returns the number of BN layers updated."""
    import torch

    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not xs or not bns:
        return 0
    model.to(device).eval()
    pad = "fixed" if cfg.eval_pad == "fixed" else "batch_max"
    batches = [collate([x], input_kind, pad, cfg.fixed_len).to(device) for x in xs]
    for bn in bns:
        acc = {"s": 0.0, "ss": 0.0, "n": 0}

        def hook(mod, inp, acc=acc):
            x = inp[0].detach().double()
            dims = [0] + list(range(2, x.dim()))
            acc["s"] = acc["s"] + x.sum(dims)
            acc["ss"] = acc["ss"] + (x * x).sum(dims)
            acc["n"] += x.numel() // x.shape[1]

        h = bn.register_forward_pre_hook(hook)
        with torch.no_grad():
            for xb in batches:
                model(xb)
        h.remove()
        mean = acc["s"] / acc["n"]
        var = (acc["ss"] / acc["n"] - mean * mean).clamp_min(0) * acc["n"] / max(acc["n"] - 1, 1)
        bn.running_mean.copy_(mean.to(bn.running_mean.dtype))
        bn.running_var.copy_(var.to(bn.running_var.dtype))
    return len(bns)


def eval_loss(model, xs: list, y: list[int], input_kind: str, device, cfg: TrainConfig) -> float:
    """Cross-entropy on (xs, y) in eval mode, without augmentation (deterministic)."""
    import torch

    if not xs:
        return float("nan")
    logits = predict(model, xs, input_kind, device, cfg.eval_pad, cfg.fixed_len)
    return float(torch.nn.functional.cross_entropy(logits, torch.tensor(y)))


def topk_accuracy(logits, y: list[int], ks=(1, 5)) -> dict[str, float]:
    import torch

    if len(y) == 0:
        return {f"top{k}": float("nan") for k in ks}
    yt = torch.tensor(y)
    res = {}
    for k in ks:
        kk = min(k, logits.shape[1])
        hit = (logits.topk(kk, dim=1).indices == yt[:, None]).any(dim=1).float().mean()
        res[f"top{k}"] = float(hit)
    return res


def load_subsets(path: str | Path | None) -> dict[str, set[str]]:
    """configs/test_subsets.json -> {"clean": {...word_ids}, "full": {...}} (lists of word ids
    only; other keys such as `note` / `excluded` are ignored). Missing file -> {}."""
    if not path or not Path(path).exists():
        return {}
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: {str(w) for w in v} for k, v in d.items() if isinstance(v, list)}


def subset_metrics(logits, y: list[int], word_ids: list[str], subsets: dict[str, set[str]]) -> dict:
    """top1/top5/n_test on all test clips, plus top1_<name>/top5_<name>/n_test_<name> per subset.
    The classifier always scores all training classes; a subset only filters the test clips."""
    acc = topk_accuracy(logits, y)
    out = {"top1": acc["top1"], "top5": acc["top5"], "n_test": len(y)}
    for name, ids in subsets.items():
        keep = [i for i, w in enumerate(word_ids) if w in ids]
        a = topk_accuracy(logits[keep], [y[i] for i in keep]) if keep else {"top1": float("nan"), "top5": float("nan")}
        out.update({f"top1_{name}": a["top1"], f"top5_{name}": a["top5"], f"n_test_{name}": len(keep)})
    return out


def run_one(condition: str, spec: dict, shots, seed: int, train_pool: list, test: list, classes: list[str],
            cfg: TrainConfig, models_root: Path, out_dir: Path | None = None, device=None,
            log=print, meta: dict | None = None, subsets: dict[str, set[str]] | None = None,
            select_kw: dict | None = None, extra_tests: dict[str, dict] | None = None,
            extra_train: dict | None = None) -> dict:
    """Train one (condition, shots, seed) and evaluate top-1/top-5 on `test` (and its subsets).
    `classes` are word ids; returns a flat result dict (also written as JSON if out_dir, with the full
    class scores of every test clip in <stem>__logits.npy: rows = clips in __pred.csv order, columns =
    `classes`, stored in the JSON as "class_order").
    `select_kw` (M5): dataset.select_shots options (dedupe_duplicate_takes, extra_variants).
    `extra_tests` (opt-in, rumooz_ml.extra_tests.load_test_sets): more test-only sets (e.g. the Hassan new
    signer) scored by the same trained model AFTER the main test set; adds top1_<name>/top5_<name>/n_test_<name>
    (+ subsets) and writes <stem>__<name>__logits.npy / __pred.csv. None = unchanged behaviour.
    `extra_train` (opt-in, M7, rumooz_ml.extra_train.load_extra_train): clips appended to the k-shot selection (same
    clips for every seed, same training loop and augmentation). None = unchanged behaviour."""
    from .dataset import select_shots

    device = device or auto_device()
    seed_everything(seed)
    cid = {c: i for i, c in enumerate(classes)}
    tr = select_shots(train_pool, shots, seed, **(select_kw or {}))
    n_main = len(tr)
    if extra_train:
        bad = sorted({e.word_id for e in extra_train["examples"]} - set(cid))
        if bad:
            raise ValueError(f"extra_train {extra_train['name']}: word ids not among the classes: {bad[:10]}")
        tr = tr + list(extra_train["examples"])
    if isinstance(test, str) and test == "heldout_take":
        # Pilot protocol (choosing epochs / lr without touching HFAD): evaluate on the dictionary
        # takes NOT selected for training (e.g. the other take in 1-shot mode). Same signer and
        # video, so optimistic; use it only for relative decisions. Second-variant videos (M5) are
        # never test clips, so the pilot test set is the same with or without them.
        chosen = {id(e) for e in tr}
        test = [e for e in train_pool if id(e) not in chosen and not e.stats.get("duplicate_take")
                and not getattr(e, "variant", 0)]
    test = [e for e in test if e.word_id in cid]
    t0 = time.time()
    model, input_kind, info = build_condition(spec, len(classes), models_root)
    init_new_head(model, spec.get("head_init"))
    log(f"[run] {condition} shots={shots} seed={seed} n_train={len(tr)} n_test={len(test)} "
        f"classes={len(classes)} device={device} load={ {k: v for k, v in info.items() if k != 'dropped'} }")
    tr_x, tr_y = [e.x for e in tr], [cid[e.word_id] for e in tr]
    loss_before = eval_loss(model, tr_x, tr_y, input_kind, device, cfg)
    losses = train_model(model, tr_x, tr_y, input_kind, cfg, device, info.get("pretrained", False), log=log)
    loss_after_raw = eval_loss(model, tr_x, tr_y, input_kind, device, cfg)
    n_bn = recalibrate_bn(model, tr_x, input_kind, device, cfg) if cfg.bn_recalibrate else 0
    loss_after = eval_loss(model, tr_x, tr_y, input_kind, device, cfg) if n_bn else loss_after_raw
    curve = losses["epoch"]
    logits = predict(model, [e.x for e in test], input_kind, device, cfg.eval_pad, cfg.fixed_len)
    y = [cid[e.word_id] for e in test]
    res = {"condition": condition, "shots": str(shots), "seed": seed,
           **subset_metrics(logits, y, [e.word_id for e in test], subsets or {}),
           "n_train": len(tr), "n_classes": len(classes),
           **({"n_train_main": n_main, "n_extra_train": len(tr) - n_main, "extra_train_name": extra_train["name"],
               "extra_train_hash": extra_train["hash"]} if extra_train else {}),
           "first_loss": curve[0] if curve else float("nan"), "final_loss": curve[-1] if curve else float("nan"),
           "skipped_steps": losses["skipped"], "train_loss_before": loss_before, "train_loss_after": loss_after,
           "train_loss_after_no_recal": loss_after_raw, "bn_recalibrated_layers": n_bn,
           "first_step_loss": losses["step"][0] if losses["step"] else float("nan"),
           "last_step_loss": losses["step"][-1] if losses["step"] else float("nan"),
           "seconds": round(time.time() - t0, 1), "eval_pad": cfg.eval_pad, "device": str(device)}
    extra_out = {}
    for xname, xset in (extra_tests or {}).items():
        from .extra_tests import rename_metrics

        xs = [e for e in xset["examples"] if e.word_id in cid]
        xlog = predict(model, [e.x for e in xs], input_kind, device, cfg.eval_pad, cfg.fixed_len) if xs else None
        xy = [cid[e.word_id] for e in xs]
        if xs:
            res.update(rename_metrics(subset_metrics(xlog, xy, [e.word_id for e in xs], xset.get("subsets") or {}),
                                      xname))
        else:
            res.update({f"top1_{xname}": float("nan"), f"top5_{xname}": float("nan"), f"n_test_{xname}": 0})
        extra_out[xname] = (xs, xlog)
        log(f"[result-extra] {condition} shots={shots} seed={seed} {xname}: top1/top5 "
            f"{res[f'top1_{xname}']:.3f}/{res[f'top5_{xname}']:.3f} (n={len(xs)})"
            + "".join(f" {sn}: {res[f'top1_{xname}_{sn}']:.3f}/{res[f'top5_{xname}_{sn}']:.3f}"
                      f" (n={res[f'n_test_{xname}_{sn}']})" for sn in (xset.get("subsets") or {}) if xs))
    subs = " ".join(f"{n}: {res[f'top1_{n}']:.3f}/{res[f'top5_{n}']:.3f} (n={res[f'n_test_{n}']})" for n in (subsets or {}))
    log(f"[result] {condition} shots={shots} seed={seed}: all top1/top5 {res['top1']:.3f}/{res['top5']:.3f} "
        f"(n={res['n_test']}) {subs} | train-set loss (eval mode, no aug) {loss_before:.3f}->{loss_after_raw:.3f} (after BN recal {loss_after:.3f}); epoch loss {res['first_loss']:.3f}->{res['final_loss']:.3f}, "
        f"step loss {res['first_step_loss']:.3f}->{res['last_step_loss']:.3f} ({res['seconds']}s)")
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{condition}__shots-{shots}__seed-{seed}"
        rec = {**res, "loss_curve": curve, "step_losses": losses["step"], "train_cfg": asdict(cfg), "spec": spec,
               "load_info": info, "env": env_info(), "class_order": list(classes),
               "train_clips": [f"{e.npz.name}#{e.take}" for e in tr], **(meta or {})}
        if select_kw:
            rec["select_kw"] = dict(select_kw)
        if cfg.save_checkpoint:
            save_run_model(out_dir / f"{stem}__model.pt", model, input_kind, classes, condition, spec, cfg,
                           meta=meta, shots=shots, seed=seed)
            rec["model_file"] = f"{stem}__model.pt"
        np.save(out_dir / f"{stem}__logits.npy", logits.numpy().astype(np.float32) if len(test) else
                np.zeros((0, len(classes)), np.float32))
        (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        pred = logits.topk(min(5, logits.shape[1]), dim=1).indices.tolist() if len(test) else []
        with open(out_dir / f"{stem}__pred.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["word_id", "label", "npz", "correct_top1", "top5_pred_word_ids"])
            for e, p in zip(test, pred):
                w.writerow([e.word_id, e.label, e.npz.name, int(classes[p[0]] == e.word_id),
                            "|".join(classes[i] for i in p)])
        for xname, (xs, xlog) in extra_out.items():
            np.save(out_dir / f"{stem}__{xname}__logits.npy", xlog.numpy().astype(np.float32) if xs else
                    np.zeros((0, len(classes)), np.float32))
            xpred = xlog.topk(min(5, xlog.shape[1]), dim=1).indices.tolist() if xs else []
            with open(out_dir / f"{stem}__{xname}__pred.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["word_id", "label", "npz", "start_frame", "end_frame", "correct_top1",
                            "top5_pred_word_ids"])
                for e, p in zip(xs, xpred):
                    w.writerow([e.word_id, e.label, e.npz.name, e.start, e.end, int(classes[p[0]] == e.word_id),
                                "|".join(classes[i] for i in p)])
    return res


def save_run_model(path: Path, model, input_kind: str, classes: list[str], condition: str, spec: dict,
                   cfg: TrainConfig, meta: dict | None = None, shots=None, seed=None) -> None:
    """Final weights of a run: floating-point tensors as fp16 (integer buffers, e.g. BN num_batches_tracked,
    unchanged), plus what is needed to rebuild and use the model: class order, condition spec, input kind,
    train / loader config, commit and data hash. Written via a temp file + rename."""
    import torch

    sd = {k: (v.detach().to("cpu", torch.float16) if v.is_floating_point() else v.detach().cpu())
          for k, v in model.state_dict().items()}
    blob = {"format": "rumooz-run-model/1", "state_dict": sd, "class_order": list(classes), "condition": condition,
            "spec": spec, "input_kind": input_kind, "train_cfg": asdict(cfg), "shots": str(shots), "seed": seed,
            "loader_cfg": (meta or {}).get("loader_cfg"), "git_commit": (meta or {}).get("git_commit"),
            "data_hash": (meta or {}).get("data_hash")}
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)


def load_run_model(path: str | Path, models_root: Path | None = None, device=None):
    """<run>__model.pt -> (model in eval mode, float32, on device; input_kind; class_order; the saved dict).
    The architecture is rebuilt from the saved spec WITHOUT its pretrained checkpoint (every weight comes from
    the file); models_root is only needed to find an OpenHands config.yaml given relative to it. Prepare test
    clips with dataset.prepare_clip(..., cfg=LoaderConfig(**blob["loader_cfg"])) and score with train.predict."""
    import torch

    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    spec = dict(blob["spec"], ckpt=None)
    model, kind, _ = build_condition(spec, len(blob["class_order"]), Path(models_root or "."))
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in blob["state_dict"].items()})
    model.to(device or "cpu").eval()
    return model, kind, blob["class_order"], blob


def aggregate(rows: list[dict], subsets: list[str] = ()) -> list[dict]:
    """mean +- sd (sample sd, ddof=1) over seeds per (condition, shots), for all test clips and
    every subset (columns top1_<subset>_mean etc.)."""
    from collections import defaultdict

    by = defaultdict(list)
    for r in rows:
        by[(r["condition"], str(r["shots"]))].append(r)
    sd = (lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0)
    out = []
    for (c, s), rs in sorted(by.items()):
        row = {"condition": c, "shots": s, "n_seeds": len(rs)}
        for suffix in [""] + [f"_{n}" for n in subsets]:
            if f"top1{suffix}" not in rs[0]:
                continue
            row[f"n_test{suffix}"] = rs[0].get(f"n_test{suffix}")
            for k in ("top1", "top5"):
                a = np.array([float(r[f"{k}{suffix}"]) for r in rs])
                row[f"{k}{suffix}_mean"] = float(a.mean())
                row[f"{k}{suffix}_sd"] = sd(a)
                row[f"{k}{suffix}"] = f"{100 * a.mean():.1f} ± {100 * sd(a):.1f}"
        out.append(row)
    return out
