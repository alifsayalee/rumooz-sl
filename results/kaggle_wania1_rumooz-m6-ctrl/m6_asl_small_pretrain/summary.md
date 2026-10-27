# M6 pretraining of ST-GCN `asl_small_stgcn` (gislr)

Generated 2026-10-27T11:13:55, commit 21cb5b5, device Tesla T4

- data: 94477 prepared sequences (/kaggle/input/notebooks/wania1/rumooz-m4-asl-prep/asl_prep), 250 signs; manifest: 0 files missing, complete=True
- split: signer-independent, val signers ['30680', '34503', '49445']: 3500 train / 12851 val sequences (training subset: {'signers': ['2044', '4718', '22343', '27610', '28656', '32319', '55372'], 'per_class': 14, 'seed': 0, 'n_train_before': 81626, 'classes_covered': 250})
- mirror mode `signer`: mirrored signers ['16069', '22343', '27610', '32319', '34503', '36257', '37055', '55372', '61333']
- model: OpenHands ST-GCN, include_stgcn config, 2.92 M params
- training: 78 epochs done of 120 planned (asked 120, patience 20), bucket batches of 64, Adam lr 0.001, cosine, label smoothing 0.1, amp True
- **best val top-1 10.70%** (top-5 26.81%) at epoch 58; reloaded checkpoint val top-1 10.70% (head swap to 100: missing ['decoder.classifier.bias', 'decoder.classifier.weight'])
- time: 0.2 min/epoch, training 0.24 h (all sessions), this session wall 0.25 h

Checkpoint: `asl_small_stgcn/asl_small_stgcn.ckpt` (+ `asl_small_stgcn/config.yaml`), loadable with `openhands_compat.load_pretrained(config, ckpt, num_class=100)` (strict head swap).
