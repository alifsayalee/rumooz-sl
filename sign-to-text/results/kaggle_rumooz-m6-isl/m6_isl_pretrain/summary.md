# M6 pretraining of ST-GCN `isl_stgcn` (include)

Generated 2026-10-27T08:57:51, commit 21cb5b5, device Tesla T4

- data: 4284 prepared sequences (/kaggle/input/datasets/alifsayali/rumooz-include-prep/include_prep_manifest.json), 263 signs; manifest: 0 files missing, complete=True
- split: official (the dataset's own train / test lists), val signers []: 3468 train / 816 val sequences
- mirror mode `none (dataset manifest: whole upper body in frame: the frame-count handedness rule fails; by wrist travel most clips are right-dominant and no session block has a left majority)`: mirrored signers []
- model: OpenHands ST-GCN, include_stgcn config, 2.93 M params
- training: 112 epochs done of 120 planned (asked 120, patience 20), bucket batches of 64, Adam lr 0.001, cosine, label smoothing 0.1, amp True
- **best val top-1 94.73%** (top-5 99.39%) at epoch 92; reloaded checkpoint val top-1 94.73% (head swap to 100: missing ['decoder.classifier.bias', 'decoder.classifier.weight'])
- time: 0.2 min/epoch, training 0.29 h (all sessions), this session wall 0.29 h

Checkpoint: `isl_stgcn/isl_stgcn.ckpt` (+ `isl_stgcn/config.yaml`), loadable with `openhands_compat.load_pretrained(config, ckpt, num_class=100)` (strict head swap).
