# M4 ASL (GISLR) pretraining of ST-GCN

Generated 2026-10-26T20:29:43, commit 7324f2a, device Tesla T4

- data: 94477 prepared sequences (/kaggle/input/notebooks/wania1/rumooz-m4-asl-prep/asl_prep), 250 signs; manifest: 0 files missing, complete=True
- split: signer-independent, val signers ['30680', '34503', '49445']: 81626 train / 12851 val sequences
- mirror mode `signer`: mirrored signers ['16069', '22343', '27610', '32319', '34503', '36257', '37055', '55372', '61333']
- model: OpenHands ST-GCN, include_stgcn config, 2.92 M params
- training: 88 epochs done of 120 planned (asked 120, patience 20), bucket batches of 64, Adam lr 0.001, cosine, label smoothing 0.1, amp True
- **best val top-1 47.37%** (top-5 69.51%) at epoch 68; reloaded checkpoint val top-1 47.37% (head swap to 100: missing ['decoder.classifier.bias', 'decoder.classifier.weight'])
- time: 1.8 min/epoch, training 2.64 h (all sessions), this session wall 2.65 h

Checkpoint: `asl_stgcn/asl_stgcn.ckpt` (+ `asl_stgcn/config.yaml`), loadable with `openhands_compat.load_pretrained(config, ckpt, num_class=100)` (strict head swap).
