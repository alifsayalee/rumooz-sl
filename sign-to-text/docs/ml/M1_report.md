# M1 record (25 Oct 2026): repo, environments, OpenHands, 3-video smoke test

## Repo
`D:\rumooz` = repo root (handover `ml/` contents at root, `docs/ml/` under `docs/`).
Hard-coded `prot2` / `C:\Users\pc\Desktop\prot2` / `ml/...` paths fixed in CLAUDE.md, README,
HANDOFF_BRIEF, PROJECT_CONTEXT, data_format; historical handover files (`docs/ml/handover/`) and the
Sep status note got a note instead of a rewrite. Versions: `docs/ml/env_versions.md`. Setup: `scripts/setup_env.ps1`.

## Tests
Handover suite: 37/37 passed unchanged (no fixes needed). Added `tests/test_openhands_compat.py` (3 tests): 40/40.

## OpenHands (commit b9ccf9e, checkpoints_v1)
| zip | contents | model |
|---|---|---|
| include_stgcn | config.yaml + epoch=215-step=23543.ckpt | ST-GCN, 27 nodes, strategy "distance" (A = 2x27x27), in_channels 2, FC head 263 classes, 2.93 M params |
| include_slgcn | config.yaml + epoch=112-step=12203.ckpt | decoupled-GCN (SL-GCN), 27 nodes, FC 263, 4.71 M params |
| include_dpc | epoch=153-step=8315.ckpt (no config) | DPC fine-tuned on INCLUDE: `conv_encoder` ST-GCN (A = 3x27x27, spatial) + GRU agg + `final_fc` 263 |
| raw_dpc | epoch=499-step=308499.ckpt (no config) | self-supervised DPC pretraining (no classifier); config in `examples/ssl/pretrain_dpc_stgcn.yaml` |
| include_metadata | INCLUDE train/test split CSVs (3475 / 817 rows; INCLUDE-50 too) | class order = sorted set of `Word` in train_include.csv (263) |

Transforms (both yaml): `PoseSelect(mediapipe_holistic_minimal_27)` -> `CenterAndScaleNormalize(shoulder_mediapipe_holistic_minimal_27)`
(27-pt indices 3, 4; clip-level mean centre; scale 1/mean shoulder distance); train adds Shear(0.1) + Rotation(0.1).
Inputs are x, y only (no z, no confidence); missing landmarks are 0 in OpenHands (we store NaN -> convert).
DPC fine-tune uses windows seq_len 10 x num_seq 6.

What it took to run a forward pass (`scripts/openhands_smoke.py`, `rumooz_ml/openhands_compat.py`):
1. No `pip install OpenHands` (it pulls PL 1.x, pytorchvideo, hydra, timm, transformers...). Only extra dep: `omegaconf`.
2. Package `__init__`s import timm / pytorchvideo / transformers, so the shim registers empty package stubs pointing
   at `third_party/OpenHands/openhands/...` and imports only leaf modules (st_gcn, decoupled_gcn, fc, network, pose_transforms).
3. `.ckpt` files pickle PL 1.4 `ModelCheckpoint` / `EarlyStopping` objects; `torch.load` fails without pytorch_lightning.
   The shim passes a `pickle_module` whose Unpickler replaces unimportable classes with dict stubs.
4. Strip the `model.` prefix from state_dict keys. Strict load: no missing / unexpected keys for ST-GCN and SL-GCN.
5. Dummy (2, 2, 64, 27) -> (2, 263) logits; head swap to 100 classes works. Real PSL npz -> (1, 2, T, 27) runs.
No files in third_party were modified (harmless `SyntaxWarning: invalid escape sequence '\_'` from their docstrings).

## 3-video smoke test
Crawl: Playwright reads `<video>.currentSrc` (cloudfront 720p MP4). The server-rendered HTML also contains the URL
and a JSON blob (Urdu, roman Urdu, `videos` list), so a plain GET works as well (cross-checked, identical URLs).

| video | dur | fps | frames | pose | L hand | R hand | splitter |
|---|---|---|---|---|---|---|---|
| 1306-pen | 8.92 s | 24.78 (25 with 1 dropped frame) | 221 | 98% | 0% | 37% | rest (41-95, 135-179) |
| 1273-book | 9.48 s | 24.79 | 235 | 98% | 25% | 45% | rest (9-102, 131-195): rep 1 starts too early |
| 1448-red | 9.32 s | 24.79 | 231 | 99% | 65% | 68% | rest (37-85, 130-181) |

Fix after review: the splitter now uses a wrist only while that hand is detected (gaps of 0.3 s or less closed, then
widened by 0.2 s; other frames get h = -3.0) and trims fade frames. book is now rest (35-102, 131-195); pen and red
are unchanged. Plots: `data/qc/m1_fixed/*_motion.png` (local only: QC images are no longer committed).

Extraction speed: ~250 s per 9 s clip per process with 3 workers in parallel (model_complexity=2 on 720p, CPU).

Oddities (from the contact sheets): fade from / to black (first and last frames black: pose 0); a picture of the object
top-right; burned-in English word fading in, then Urdu; not mirrored (labels consistent: MediaPipe left hand on the
signer's left arm in 98-100% of frames); one person per video. pen + book: same adult woman, framed to the hips, so at
rest her hands are OUT of frame (low hand rates, and pose wrists are hallucinated at the chest, which made the book
splitter start at frame 9). red: a different signer, a young boy in school uniform, smaller in frame, hands at rest visible.
OpenHands 27-point mapping checked on all 3 (nose, eyes, shoulders, elbows, 10 points per hand; left/right correct).
