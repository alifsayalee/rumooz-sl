# M6: fair ISL-vs-ASL pretraining controls, then joint ASL+ISL pretraining

Question: why did `asl_stgcn` (ST-GCN pretrained by us on GISLR, 94k clips) reach 56% clean top-1 on the HFAD
signer while OpenHands' `include_stgcn` (ISL, ~3.5k clips) reached 13%? The comparison mixes four things:
language (ASL vs ISL), data size (94k vs 3.5k clips), pipeline / recipe (ours vs OpenHands') and the
missing-hand profile of the data. M6 separates them with two controls and then trains the product candidate J.

## Controls (same architecture, same recipe = `scripts/asl_pretrain.py` defaults, i.e. exactly M4)

| model | pretraining data | what it isolates |
|---|---|---|
| `include_stgcn` | INCLUDE, OpenHands' pipeline and recipe (released checkpoint) | reference |
| C-ISL `isl_stgcn` | INCLUDE (3,468 train clips, 263 signs), our pipeline + M4 recipe | C-ISL - include_stgcn = pipeline + recipe |
| C-ASL-small `asl_small_stgcn` | GISLR subset: 7 training signers, 250 signs x 14 clips = 3,500 clips | C-ASL-small - C-ISL = language at equal size |
| `asl_stgcn` | full GISLR (81,626 train clips, 18 signers) | asl_stgcn - C-ASL-small = data size |

- **INCLUDE preparation** (`scripts/include_prep.py`, local CPU, 33 s): OpenHands' pose pickles (x * 1080, y * 1920,
  swapped) are divided back to image-normalised coordinates exactly as `scripts/train_include_sanity.py`
  (`normalised`, which reproduced 91% with the released checkpoint), then the same `dataset.prepare_clip` as
  GISLR / PSL / HFAD: 16:9 canvas, 25 fps, no gap filling, missing points at (-3.78, -2.94), max 256 frames. Output
  = the asl_prep chunk format (as recorded + mirrored), private Kaggle dataset `rumooz-include-prep`.
- **Split.** INCLUDE has no signer ids (7 signers), so its own train / test lists are used (3,468 / 816 clips,
  'Second (Number)' skipped as in OpenHands; no clip in both). This validation is NOT signer-independent, so
  C-ISL's val accuracy is not comparable to the GISLR held-out-signer numbers; the PSL test is the comparison.
- **Handedness.** The GISLR rule (more frames with the left hand -> mirror the signer) fails on INCLUDE: the
  whole upper body is in frame, the resting hand is detected more often than the moving one (66% of clips look
  "left-dominant" by frame counts). By wrist travel 83% of clips are right-dominant and no recording-session block
  (video numbers in blocks of 250) has a left majority (max 39%), so there is no left-handed or mirrored signer:
  INCLUDE is not mirrored (`"mirror": "none"` in its manifest, which asl_pretrain.py applies to that source).
- **C-ASL-small** (`asl_pretrain.py --subset-signers 7 --subset-per-class 14 --subset-seed 0`): same 3 held-out
  validation signers as M4; the training subset draws 14 clips per sign round-robin over 7 seeded training
  signers (INCLUDE: 7 signers, ~13 clips per sign).
- **Fine-tuning:** M3 protocol as in M4 (`configs/experiments/m6_ctrl_grid.yaml`: M3 settings, 200 epochs,
  shots 1 / 2, seeds 0-2, weights saved), with `include_stgcn` re-run in the same grid for Hassan scoring.
  `asl_stgcn` and `stgcn_scratch` with saved weights come from the Track-A run `m6a_m3proto`.

## Joint pretraining J (product candidate)

`asl_pretrain.py --prepared auto auto-include --repeat 1 3 --aug-preset m5 --optimizer adamw --weight-decay 0.05`

- **Label space: one head per dataset** (one output layer of 250 + 263 columns; softmax and cross-entropy per
  block, so a GISLR clip competes only with GISLR signs). Why not a union vocabulary: ASL and ISL are unrelated
  languages, and the same English gloss ("dog", "mother") is a different sign in each, so merging glosses would
  put different signs in one class (label noise). The heads are dropped at fine-tuning anyway (strict head swap),
  so only the shared backbone matters.
- **Mixing:** INCLUDE's training set appears 3 times per epoch (~10.4k of ~92k items, 11%), so the smaller,
  longer, two-handed, full-body ISL clips are not drowned by GISLR.
- **Regularisation** (the ASL pretraining overfit: 99.9% train vs 47% val): the M5 rung-B augmentations of
  `rumooz_ml/augment27.py` (body stretch, bottom crop, hand dropout, jitter, frame drop; no random mirror, since
  handedness is canonicalised), AdamW weight decay 0.05 on weights (not biases / norm parameters), label
  smoothing 0.1 kept.
- **Validation:** held-out signers of GISLR (the M4 three) and INCLUDE's test list; model selection and early
  stopping on their mean top-1.
- **Fine-tuning:** M5 rung C (augmentation + two-stage), M5 pilot (budgets 200 / 400 / 600, seeds 0-1, held-out
  dictionary take) then shots 1 / 2, seeds 0-2 (`configs/experiments/m6_joint_{pilot,grid}.yaml`).
- Optional J-noaug: the same data and heads with the plain M4 recipe (no augmentation, no weight decay).

## Kaggle

`scripts/m6_kaggle_kernels.py` writes script kernels (private, Internet on) that fail fast without GPU / internet,
print a heartbeat every 2 min, keep `m6_progress.json`, give every step the time left before a hard stop at
10.75 h and terminate a step still running then. Pretraining writes status / history / checkpoints every epoch
and resumes from an attached earlier output. Kernels: `rumooz-m6-gislr-prep` (CPU), `rumooz-m6-isl`,
`rumooz-m6-ctrl`, `rumooz-m6-joint`, `rumooz-m6-joint-noaug`.

Results and interpretation: `results/analysis_m6/FINDINGS_M6.md`.
