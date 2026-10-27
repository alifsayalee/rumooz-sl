# M6 pretraining of ST-GCN `joint_stgcn` (gislr + include)

Generated 2026-10-27T14:31:32, commit 21cb5b5, device Tesla T4

- data (gislr): 94477 prepared sequences (/kaggle/input/notebooks/wania1/rumooz-m4-asl-prep/asl_prep), 250 signs; manifest: 0 files missing, complete=True
- split: signer-independent, val signers ['30680', '34503', '49445']: 81626 train / 12851 val sequences
- mirror mode `signer`: mirrored signers ['16069', '22343', '27610', '32319', '34503', '36257', '37055', '55372', '61333']
- data (include): 4284 prepared sequences (/kaggle/input/datasets/wania1/rumooz-include-prep/include_prep_manifest.json), 263 signs; manifest: 0 files missing, complete=True
- split: official (the dataset's own train / test lists), val signers []: 3468 train / 816 val sequences, repeated x3 per epoch
- mirror mode `none (dataset manifest: whole upper body in frame: the frame-count handedness rule fails; by wrist travel most clips are right-dominant and no session block has a left majority)`: mirrored signers []
- model: OpenHands ST-GCN, include_stgcn config, 2.99 M params, one output block (head) per source: [{'source': 'gislr', 'offset': 0, 'n_classes': 250}, {'source': 'include', 'offset': 250, 'n_classes': 263}]
- training: 120 epochs done of 120 planned (asked 120, patience 20), bucket batches of 64, AdamW lr 0.001, weight decay 0.05, cosine, label smoothing 0.1, amp True, augmentation preset m5
- **best val top-1 74.26%** (top-5 86.92%) at epoch 113 (mean over sources: gislr 51.58%, include 96.94%); reloaded checkpoint val top-1 gislr 51.58%, include 96.94% (head swap to 100: missing ['decoder.classifier.bias', 'decoder.classifier.weight'])
- time: 2.3 min/epoch, training 4.66 h (all sessions), this session wall 4.67 h

Checkpoint: `joint_stgcn/joint_stgcn.ckpt` (+ `joint_stgcn/config.yaml`), loadable with `openhands_compat.load_pretrained(config, ckpt, num_class=100)` (strict head swap).
