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


def load_pretrained(config_path: str | Path, ckpt_path: str | Path, num_class: int | None = None,
                    strict: bool = True):
    """Build the model and load OpenHands weights. If `num_class` differs from the checkpoint
    (fine-tuning on PSL), the classifier layer is left freshly initialised."""
    sd = checkpoint_state_dict(ckpt_path)
    n_ckpt = num_classes_in_checkpoint(sd)
    model = build_model(config_path, num_class or n_ckpt)
    if num_class and num_class != n_ckpt:
        sd = {k: v for k, v in sd.items() if not k.startswith("decoder.classifier.")}
        strict = False
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    return model, {"missing": list(missing), "unexpected": list(unexpected), "ckpt_classes": n_ckpt}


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
