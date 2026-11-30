"""Use AI4Bharat OpenHands' own model code + checkpoints without `pip install OpenHands`.

Why a shim: `pip install OpenHands` pulls pytorch-lightning 1.x, pytorchvideo, hydra,
timm, transformers, mediapipe, albumentations ... (docs/requirements.txt), much of which
no longer installs cleanly on Python 3.12 / torch 2.x. The ST-GCN / SL-GCN encoders and the
FC decoder only need `torch`, `numpy` and `omegaconf`, but the package `__init__`s import
everything (e.g. `openhands/models/encoder/__init__.py` imports timm and pytorchvideo,
`openhands/models/decoder/__init__.py` imports transformers). So we register *empty*
package stubs for `openhands`, `openhands.models`, ... that point at the cloned source
directories; Python then imports only the leaf modules we ask for (st_gcn.py,
graph_utils.py, fc.py, network.py, pose_transforms.py). No file in third_party is changed.

Checkpoints are PyTorch-Lightning files: weights under `state_dict` with a `model.`
prefix (`model.encoder.*`, `model.decoder.*`).

Input expected by the INCLUDE checkpoints (from their config.yaml + datasets/isolated/base.py):
- MediaPipe Holistic (legacy, model_complexity=2) keypoints, 75 points = pose 33 | left 21 | right 21
  (OpenHands stores pose|face|lh|rh and drops face: kps[:, :33] + kps[:, 501:]);
- x, y only (pose_use_z_axis=False, no confidences) -> in_channels = 2;
- missing parts are ZEROS in OpenHands (we use NaN; convert with nan->0);
- PoseSelect(mediapipe_holistic_minimal_27) then CenterAndScaleNormalize(shoulders = points 3, 4
  of the 27, clip-level mean centre, scale = 1 / mean shoulder distance);
- tensor layout (N, C=2, T, V=27); no fixed T (the encoder global-average-pools over time).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENHANDS_DIR = REPO_ROOT / "third_party" / "OpenHands"

# openhands/datasets/pose_transforms.py, PoseSelect.KEYPOINT_PRESETS["mediapipe_holistic_minimal_27"]
# Indices into the 75-point array pose33 | lhand21 | rhand21 (= the first 75 rows of our 543 layout).
OPENHANDS_27 = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54,
                58, 59, 62, 63, 66, 67, 70, 71, 74]

_HAND = {0: "wrist", 4: "thumb_tip", 5: "index_mcp", 8: "index_tip", 9: "middle_mcp",
         12: "middle_tip", 13: "ring_mcp", 16: "ring_tip", 17: "pinky_mcp", 20: "pinky_tip"}
_POSE = {0: "nose", 2: "l_eye", 5: "r_eye", 11: "l_shoulder", 12: "r_shoulder", 13: "l_elbow", 14: "r_elbow"}


def _name(i: int) -> str:
    if i < 33:
        return _POSE[i]
    if i < 54:
        return "lh_" + _HAND[i - 33]
    return "rh_" + _HAND[i - 54]


OPENHANDS_27_NAMES = [_name(i) for i in OPENHANDS_27]

# Graph edges from include_stgcn config.yaml (indices into the 27 points).
OPENHANDS_27_EDGES = [[2, 0], [1, 0], [0, 3], [0, 4], [3, 5], [4, 6], [5, 7], [6, 17], [7, 8], [7, 9],
                      [9, 10], [7, 11], [11, 12], [7, 13], [13, 14], [7, 15], [15, 16], [17, 18], [17, 19],
                      [19, 20], [17, 21], [21, 22], [17, 23], [23, 24], [17, 25], [25, 26]]


def _stub_package(name: str, path: Path) -> None:
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]  # makes it a package without running its __init__.py
    mod.__package__ = name
    sys.modules[name] = mod


def install_stubs(openhands_dir: Path = OPENHANDS_DIR) -> None:
    pkg = openhands_dir / "openhands"
    if not pkg.is_dir():
        raise FileNotFoundError(f"OpenHands not found at {openhands_dir}; "
                                "git clone https://github.com/AI4Bharat/OpenHands third_party/OpenHands")
    for name, sub in [("openhands", ""), ("openhands.models", "models"),
                      ("openhands.models.encoder", "models/encoder"),
                      ("openhands.models.encoder.graph", "models/encoder/graph"),
                      ("openhands.models.decoder", "models/decoder"),
                      ("openhands.models.ssl", "models/ssl"),
                      ("openhands.datasets", "datasets")]:
        _stub_package(name, pkg / sub)


def build_model(config_path: str | Path, num_class: int, in_channels: int = 2):
    """Encoder + decoder exactly as OpenHands' `get_model` would build them (st-gcn or decoupled-gcn, fc)."""
    install_stubs()
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(config_path)).model
    enc_type = cfg.encoder.type
    if enc_type == "st-gcn":
        from openhands.models.encoder.graph.st_gcn import STGCN as Enc
    elif enc_type == "decoupled-gcn":
        from openhands.models.encoder.graph.decoupled_gcn import DecoupledGCN as Enc
    else:
        raise ValueError(f"encoder {enc_type} not wired up in the shim")
    encoder = Enc(in_channels=in_channels, **cfg.encoder.params)
    if cfg.decoder.type != "fc":
        raise ValueError(f"decoder {cfg.decoder.type} not wired up in the shim")
    from openhands.models.decoder.fc import FC
    from openhands.models.network import Network

    decoder = FC(n_features=encoder.n_out_features, num_class=num_class, **cfg.decoder.params)
    return Network(encoder, decoder)


def _stub_pickle_module():
    """The .ckpt files pickle PL 1.4 callback objects (ModelCheckpoint, EarlyStopping state).
    Without pytorch_lightning installed `torch.load` fails with ModuleNotFoundError, so
    classes that cannot be imported are replaced by plain dict subclasses. Only the
    `state_dict` tensors are used."""
    import pickle

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ModuleNotFoundError, AttributeError):
                return type(name, (dict,), {
                    "__setstate__": lambda self, s: self.update(s if isinstance(s, dict) else {"_state": s})})

    mod = types.ModuleType("_openhands_ckpt_pickle")
    mod.Unpickler = _Unpickler
    mod.load = pickle.load
    return mod


def load_checkpoint(ckpt_path: str | Path) -> dict:
    """Full Lightning checkpoint dict (epoch, global_step, state_dict, ...), CPU, no PL needed."""
    import torch

    return torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=_stub_pickle_module())


def checkpoint_state_dict(ckpt_path: str | Path) -> dict:
    ck = load_checkpoint(ckpt_path)
    sd = ck.get("state_dict", ck)
    return {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}


def include_class_names(split_csv: str | Path) -> list[str]:
    """Class order used by the released INCLUDE checkpoints: sorted set of the `Word`
    column of train_include.csv (openhands/datasets/isolated/include.py, read_glosses)."""
    import csv

    with open(split_csv, newline="", encoding="utf-8") as f:
        return sorted({r["Word"] for r in csv.DictReader(f)})


def num_classes_in_checkpoint(sd: dict) -> int:
    return int(sd["decoder.classifier.weight"].shape[0])


class StrictLoadError(RuntimeError):
    """Raised when checkpoint keys do not match the model exactly (beyond the allowed head swap)."""


def strict_load(model, sd: dict, allowed_missing=frozenset(), drop_keys=frozenset()) -> dict:
    """Load `sd` into `model` and fail loudly on any key mismatch.

    `drop_keys` are removed from the checkpoint first (the old 263-class head, or DPC's unused
    prediction head). After that the missing keys must be EXACTLY `allowed_missing` (not a
    subset: if a key we expect to be re-initialised is somehow present, something is off),
    there must be no unexpected keys and no shape mismatches. Never a blanket `strict=False`."""
    sd = {k: v for k, v in sd.items() if k not in drop_keys}
    own = model.state_dict()
    bad_shape = [k for k, v in sd.items() if k in own and tuple(own[k].shape) != tuple(v.shape)]
    if bad_shape:
        raise StrictLoadError(f"shape mismatch for {bad_shape[:5]} (+{max(0, len(bad_shape) - 5)} more)")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing, unexpected = set(missing), set(unexpected)
    if unexpected:
        raise StrictLoadError(f"unexpected keys in checkpoint: {sorted(unexpected)[:10]}")
    if missing != set(allowed_missing):
        raise StrictLoadError(f"missing keys {sorted(missing)[:10]} != allowed {sorted(allowed_missing)}")
    return {"missing": sorted(missing), "unexpected": [], "dropped": sorted(drop_keys)}


FC_HEAD_KEYS = frozenset({"decoder.classifier.weight", "decoder.classifier.bias"})


def load_pretrained(config_path: str | Path, ckpt_path: str | Path, num_class: int | None = None):
    """Build the model (encoder + FC decoder) and load OpenHands weights.

    Same number of classes as the checkpoint -> fully strict load.
    Different `num_class` (fine-tuning on PSL) -> the old classifier is dropped and the load
    asserts that the ONLY missing keys are `decoder.classifier.{weight,bias}` and that there
    are no unexpected keys (`strict_load`)."""
    sd = checkpoint_state_dict(ckpt_path)
    n_ckpt = num_classes_in_checkpoint(sd)
    num_class = num_class or n_ckpt
    model = build_model(config_path, num_class)
    if num_class == n_ckpt:
        info = strict_load(model, sd)
    else:
        present = {k for k in sd if k.startswith("decoder.classifier.")}
        if present != FC_HEAD_KEYS:
            raise StrictLoadError(f"checkpoint classifier keys {sorted(present)} != {sorted(FC_HEAD_KEYS)}")
        info = strict_load(model, sd, allowed_missing=FC_HEAD_KEYS, drop_keys=FC_HEAD_KEYS)
    info["ckpt_classes"] = n_ckpt
    return model, info


# ---------------------------------------------------------------------------------------------
# DPC (self-supervised "SL-DPC", openhands/models/ssl/dpc_rnn.py)
#
# How OpenHands fine-tunes DPC (models/loader.py `load_ssl_backbone`, examples/configs/*/
# pose_finetune_dpc.yaml): a `DPC_RNN_Finetuner` is built from the *pretraining* config's
# `model` block (pred_steps + encoder = ST-GCN "STModel", spatial partition, A = 3x27x27), the
# pretrained `conv_encoder.*` (ST-GCN) and `agg.*` (GRU) weights are copied in, and a new
# BatchNorm1d(256) + Dropout + Linear(256, num_class) head is trained (lr 1e-5..1e-4, Adam).
# Input is windowed: (N, W=10, C=2, T=10, V=27) (see DPC_NUM_SEQ). Each 10-frame window goes through the ST-GCN
# (global-pooled to 256-d), ReLU, a GRU runs over the 6 window embeddings, and the last GRU
# output -> BN -> FC. The isolated dataset builds the windows AFTER the clip-level transforms:
# zero-pad at the front to seq_len*num_seq frames if shorter, keep the first ones if longer
# (datasets/isolated/base.py). The pretext head `network_pred.*` is not used.
#
# Upstream dpc_rnn.py cannot be used as is (no file in third_party is changed):
#  - it does not even parse on Python 3 (`encoder` without default after defaulted params);
#  - DPC_RNN_Finetuner.__init__ uses an undefined name `dropout` (NameError);
#  - load_weights_from_pretrained iterates the top-level Lightning dict, not its `state_dict`,
#    so it would load nothing and silently keep random weights.
# So `DPCFinetuner` below is a line-by-line copy of DPC_RNN_Finetuner (same submodule names,
# so checkpoint keys match exactly) built on their own `models/ssl/st_gcn.STModel`, and weights
# go through `strict_load`.
# ---------------------------------------------------------------------------------------------

DPC_PRETRAIN_CFG = OPENHANDS_DIR / "examples" / "ssl" / "pretrain_dpc_stgcn.yaml"
# Window count: the example YAML (examples/configs/include/pose_finetune_dpc.yaml) says num_seq 6
# (60 frames), but the released include_dpc checkpoint was NOT trained / validated that way: on the
# INCLUDE test split it scores 75.00% with 6 windows and 94.98% with 10 windows (100 frames, front
# zero pad) = exactly the val_acc logged inside the checkpoint (ModelCheckpoint best_model_score
# 0.9498). 10 is also WindowedDatasetPickle's default. Per-window normalisation (57.5%), back
# padding (48.3%), resampling to 60 frames (61.4%) or 2x downsampling (56.3%), all tried with 6
# windows, do not reproduce it.
DPC_SEQ_LEN, DPC_NUM_SEQ = 10, 10
DPC_FC_KEYS = frozenset({"final_fc.1.weight", "final_fc.1.bias"})
DPC_BN_KEYS = frozenset({f"final_bn.{k}" for k in ("weight", "bias", "running_mean", "running_var")})  # torch fills num_batches_tracked itself
DPC_PRED_KEYS = frozenset({f"network_pred.{i}.{k}" for i in (0, 2) for k in ("weight", "bias")})


def build_dpc_finetuner(num_class: int, pretrain_cfg: str | Path = DPC_PRETRAIN_CFG,
                        in_channels: int = 2, head_dropout: float = 0.5):
    """DPC_RNN_Finetuner (openhands/models/ssl/dpc_rnn.py) re-created with identical module
    names: conv_encoder (STModel), agg (GRU), final_bn (BatchNorm1d), final_fc (Dropout, Linear).
    The head dropout is not given anywhere upstream (the name is undefined); 0.5 as in the
    original DPC code (TengdaHan/DPC)."""
    install_stubs()
    import torch.nn as nn
    import torch.nn.functional as F
    from omegaconf import OmegaConf

    from openhands.models.ssl.st_gcn import STModel

    cfg = OmegaConf.load(str(pretrain_cfg)).model
    if cfg.encoder.type != "st-gcn":
        raise ValueError(f"DPC encoder {cfg.encoder.type} not wired up in the shim")
    hidden_dim = int(cfg.get("hidden_dim", 256))
    enc_params = OmegaConf.to_container(cfg.encoder.params)

    class DPCFinetuner(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_class = num_class
            self.feature_size = hidden_dim
            self.conv_encoder = STModel(in_channels=in_channels, hidden_dim=hidden_dim, **enc_params)
            self.agg = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
            self.final_bn = nn.BatchNorm1d(hidden_dim)
            self.final_bn.weight.data.fill_(1)
            self.final_bn.bias.data.zero_()
            self.final_fc = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(hidden_dim, num_class))
            for name, param in self.final_fc.named_parameters():  # upstream _initialize_weights
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1)

        def forward(self, block):  # (B, W, C, T, V)
            b, n, c, t, v = block.shape
            feature = F.relu(self.conv_encoder(block.view(b * n, c, t, v)))
            context, _ = self.agg(feature.view(b, n, self.feature_size))
            context = self.final_bn(context[:, -1, :])
            return self.final_fc(context).view(b, self.num_class)

    return DPCFinetuner()


def load_dpc(ckpt_path: str | Path, num_class: int | None = None,
             pretrain_cfg: str | Path = DPC_PRETRAIN_CFG, head_dropout: float = 0.5):
    """Load the raw self-supervised DPC checkpoint (no classifier) or the INCLUDE fine-tuned
    DPC checkpoint into a `DPC_RNN_Finetuner`, with exact key bookkeeping:
      raw_dpc:      drop network_pred.* (pretext head); missing must be final_bn.* + final_fc.1.*
      include_dpc:  same classes -> fully strict; else drop final_fc.1.*, missing = final_fc.1.*"""
    sd = checkpoint_state_dict(ckpt_path)
    if "final_fc.1.weight" not in sd:  # raw self-supervised checkpoint
        if not DPC_PRED_KEYS <= set(sd):
            raise StrictLoadError("raw DPC checkpoint without network_pred.*: unknown layout")
        if num_class is None:
            raise ValueError("raw DPC checkpoint has no classifier: pass num_class")
        model = build_dpc_finetuner(num_class, pretrain_cfg, head_dropout=head_dropout)
        info = strict_load(model, sd, allowed_missing=DPC_FC_KEYS | DPC_BN_KEYS, drop_keys=DPC_PRED_KEYS)
        n_ckpt = 0
    else:
        n_ckpt = int(sd["final_fc.1.weight"].shape[0])
        num_class = num_class or n_ckpt
        model = build_dpc_finetuner(num_class, pretrain_cfg, head_dropout=head_dropout)
        if num_class == n_ckpt:
            info = strict_load(model, sd)
        else:
            info = strict_load(model, sd, allowed_missing=DPC_FC_KEYS, drop_keys=DPC_FC_KEYS)
    info["ckpt_classes"] = n_ckpt
    return model, info


def to_dpc_windows(x, seq_len: int = DPC_SEQ_LEN, num_seq: int = DPC_NUM_SEQ):
    """(C, T, V) clip (already normalised) -> (W, C, seq_len, V), exactly like
    BaseIsolatedDataset.__getitem_pose: zero-pad at the FRONT to seq_len*num_seq frames,
    or keep the first seq_len*num_seq frames."""
    import torch

    c, t, v = x.shape
    n = seq_len * num_seq
    if t < n:
        x = torch.cat([torch.zeros(c, n - t, v, dtype=x.dtype), x], dim=1)
    else:
        x = x[:, :n]
    return x.reshape(c, num_seq, seq_len, v).permute(1, 0, 2, 3).contiguous()


def to_openhands_input(lm: np.ndarray):
    """Our (T, 543, 3) NaN layout -> OpenHands tensor (2, T, 27), using OpenHands' own transforms."""
    import torch

    install_stubs()
    from openhands.datasets.pose_transforms import CenterAndScaleNormalize, PoseSelect

    kps = np.nan_to_num(lm[:, :75, :2].astype(np.float32), nan=0.0)  # OpenHands: missing = 0
    data = {"frames": torch.tensor(kps).permute(2, 0, 1)}  # (C, T, V)
    data = PoseSelect(preset="mediapipe_holistic_minimal_27")(data)
    data = CenterAndScaleNormalize(reference_points_preset="shoulder_mediapipe_holistic_minimal_27")(data)
    return data["frames"]
