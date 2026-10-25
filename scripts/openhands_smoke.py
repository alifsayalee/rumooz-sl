"""Smoke test: build OpenHands ST-GCN (+ SL-GCN) from their own code, load the INCLUDE
checkpoints, run a forward pass on a dummy tensor (and, if given, on a real PSL .npz).

    .venv\\Scripts\\python scripts\\openhands_smoke.py [--npz data\\landmarks\\...\\1306-pen.npz]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from rumooz_ml import openhands_compat as oh  # noqa: E402

M = ROOT / "models" / "openhands"
MODELS = {
    "st_gcn": (M / "include_stgcn/include/st_gcn/config.yaml", M / "include_stgcn/include/st_gcn/epoch=215-step=23543.ckpt"),
    "sl_gcn": (M / "include_slgcn/include/sl_gcn/config.yaml", M / "include_slgcn/include/sl_gcn/epoch=112-step=12203.ckpt"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="*", default=[])
    a = ap.parse_args()
    torch.manual_seed(0)
    classes = oh.include_class_names(M / "include_metadata/Train_Test_Split/train_include.csv")
    print(f"INCLUDE classes from train_include.csv: {len(classes)} (first: {classes[:3]})")

    for name, (cfg, ckpt) in MODELS.items():
        model, info = oh.load_pretrained(cfg, ckpt)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n[{name}] loaded strict: missing={info['missing']} unexpected={info['unexpected']} "
              f"classes={info['ckpt_classes']} params={n_params:,}")
        x = torch.randn(2, 2, 64, 27)  # (N, C=x/y, T, V=27)
        with torch.no_grad():
            y = model(x)
        print(f"  dummy input {tuple(x.shape)} -> logits {tuple(y.shape)}, finite={bool(torch.isfinite(y).all())}")
        # fine-tune head swap check (e.g. 100 PSL words)
        m2, info2 = oh.load_pretrained(cfg, ckpt, num_class=100)
        with torch.no_grad():
            y2 = m2.eval()(x)
        print(f"  head swapped to 100 classes: logits {tuple(y2.shape)}, missing={info2['missing']}")

        for f in a.npz:
            from rumooz_ml.landmarks import load_clip

            lm, meta = load_clip(f)
            inp = oh.to_openhands_input(lm).unsqueeze(0)
            with torch.no_grad():
                p = model(inp).softmax(-1)[0]
            top = p.topk(5)
            print(f"  {Path(f).name}: input {tuple(inp.shape)}; ISL top-5 (meaningless for PSL, just a sanity run): "
                  + ", ".join(f"{classes[i]} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))


if __name__ == "__main__":
    main()
