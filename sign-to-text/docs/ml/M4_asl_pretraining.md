# M4: condition (d), ST-GCN pretrained on ASL (GISLR)

Question: does a model pretrained on a large but unrelated sign language (ASL) help as much as, or more than, the
related ISL (INCLUDE, condition b)? Vandendriessche et al. (2025) suggest that a big, varied vocabulary can matter
more than how closely the languages are related.

## Data source

Google's "Isolated Sign Language Recognition" data (GISLR, Kaggle competition `asl-signs`): 94,477 sequences,
250 signs, 21 Deaf signers, MediaPipe Holistic landmarks (543 points per frame) in one parquet per sequence.
Licence CC BY 4.0.

- The competition files can be listed, but downloading or attaching them gives 403 until the account owner accepts
  the competition rules. We did not accept them on the user's behalf.
- Used instead: the public mirror **`carolineyyy/merged-islr-data`** (Kaggle licence field "unknown"; the content
  is the CC BY 4.0 GISLR data). Its `asl-signs/` folder holds the original `train.csv` (6,439,210 bytes: the same
  size as the competition file, 94,477 rows, 250 signs, 21 participants) and `train_landmark_files/`. The 4
  parquets we compared have exactly the sizes in the competition listing. The mirror also holds extra, non-GISLR
  files (`merged_train.csv`, 2,050 signs, 140 participants). We never read them: only the rows of the original
  `train.csv` are loaded.
- Completeness is checked at run time. `scripts/asl_pretrain.py` checks that every `train.csv` path exists, and
  `prep_report.json` records the count. The Kaggle run tolerates at most 500 missing files (`--max-missing`).
- If the rules are accepted later, `scripts/asl_kaggle_kernels.py --competition` attaches the competition data
  instead.

## Converter (`rumooz_ml/asl_data.py`)

- **Rows.** Parquet rows map to our layout `(T, 543, 3)` (pose 33 | left hand 21 | right hand 21 | face 468) by
  `type` and `landmark_index`, never by row position:

  | type | rows in our layout |
  |---|---|
  | pose | `0 + i` |
  | left_hand | `33 + i` |
  | right_hand | `54 + i` |
  | face | `75 + i` |

  An unknown type, an index out of range, or a duplicated (frame, type, index) all raise an error. NaN stays
  NaN.
- **Frames.** T is the set of distinct frame numbers. Timestamps are `(frame - first) / 30 fps`, so any gap stays a
  gap. `dataset.prepare_clip` then resamples to 25 fps, the same as for every other source.
- **Face.** The face is skipped on read; training uses only the first 75 points.
- **Tests.** Unit tests on a synthetic parquet are in `tests/test_asl_data.py`. They cover the mapping, NaN
  handling, gaps, mirroring, the split, and the checkpoint round trip.

## Checks against PSL / HFAD / INCLUDE (`scripts/asl_check_convention.py`)

Sample: 213 GISLR sequences (about 10 per signer), 80 PSL, 80 HFAD and 150 INCLUDE clips. Full numbers are in
`results/m4_asl_convention.json`.

| | GISLR | PSL | HFAD | INCLUDE |
|---|---|---|---|---|
| frames with l_shoulder x > r_shoulder x | 100% | 100% | 100% | 100% |
| clips whose dominant hand is labelled right_hand | 58% | 89% | 90% | (both hands visible) |
| shoulder width (x) / eye-to-shoulder height (y) | 2.06 | 0.84 | 1.10 | 0.82 |
| same ratio times the known W/H | (W/H unknown) | 1.50 | 1.47 | 1.46 |

**Left / right.** A mirror cannot be seen in the geometry. MediaPipe labels the body it sees, so even in a
mirrored video the "left shoulder" lies on the image right. Only handedness can show it.

GISLR signers are almost all clearly one-handed in the labels. 13 of the 21 have the dominant hand labelled
right_hand, like PSL. The other 8 (16069, 22343, 27610, 32319, 34503, 36257, 55372, 61333) have it labelled
left_hand. 37055 is mixed: 4 of 10 clips right-dominant in this sample.

We cannot tell a left-handed signer from a mirrored recording. 38% is far above the share of left-handed people,
so most are probably mirrored selfie recordings. For pretraining the difference does not matter: we canonicalise
handedness **per signer**. All sequences of a signer whose clips are mostly left-dominant go through `mirror_lm`
(x -> 1 - x, hand blocks swapped, pose left/right pairs swapped). Every signer then looks like PSL. The setting is
`--mirror signer`; `none` is the ablation. The decision is recomputed on all sequences at run time and written to
`prep_report.json`.

**Aspect.** The body ratio times the known W/H is a stable constant: 1.46 to 1.50 across three datasets with two
different frame shapes. For GISLR this gives W/H = 1.47 / 2.06 = 0.71 (per signer 0.60 to 0.80), so the videos are
portrait. We use 3:4 portrait (480 x 640, W/H 0.75), the nearest standard frame. 9:16 (0.56) is clearly off.

After the canvas step and normalisation, the eye-to-shoulder height is 1.14 shoulder widths on GISLR, 1.13 on PSL
and 1.21 on HFAD. The median skeletons overlap, with the dominant hand on the same side.

## Run 1 failed: lessons (26 Oct 2026)

The first pretrain kernel (one GPU notebook: read all parquets, then train) ran for the full 12 h with an empty
log and 0 B of output. Most likely the 94k small parquet reads from the mounted 53 GB mirror never finished, and
nothing was visible because the notebook's `!python` cell showed no output while running. Changes:

- **Speed probe** (`scripts/asl_prep.py --probe 950`, CPU kernel `rumooz-m4-asl-probe`): benchmarks the read paths
  (raw bytes, pyarrow with a type filter, pyarrow with the needed columns only), prepares about 1% of the files with
  `os.cpu_count()` workers and trains 2 CPU epochs. It prints files/s and the projected totals (`probe.json`).
- **Preparation as its own CPU kernel** (`rumooz-m4-asl-prep`, no GPU quota). It writes chunks of 10k sequences
  (`asl_prep_chunk_NNN.npz`, both the recorded and the mirrored version) plus a manifest.
  - It reports a running count and ETA, and stops (keeping finished chunks, with the reason in `summary.md`) if
    the projected time after 2,000 files or after any chunk exceeds the budget.
  - Chunks from an earlier session's attached output are reused.
- **GPU training** reads the chunks (`--prepared auto`).
  - After every epoch it writes `status.json` (epoch, val top-1, elapsed, ETA), `asl_stgcn_last.ckpt` (model,
    optimiser, scheduler) and the best checkpoint.
  - The budget is counted from the training start (9.5 h), with a hard wall stop at 10.5 h. After epoch 1 the
    planned epochs are cut to fit the budget (the cosine schedule follows); if fewer than 15 fit, the run stops.
  - `--resume auto` continues from an attached earlier output.
- **Kernels.** Probe, prep and pretrain are Kaggle *script* kernels run with `PYTHONUNBUFFERED=1`, with every log
  line flushed. `asl_kaggle_kernels.py --user/--data-owner/--prep-owner` writes them for any account.

## Pretraining (`scripts/asl_pretrain.py`, Kaggle kernel `rumooz-m4-asl-pretrain`)

- **Model.** OpenHands ST-GCN built from the include_stgcn `config.yaml`: 27 nodes, x/y, 2.92 M parameters, FC head
  with 250 classes. It is trained from scratch.
- **Input.** Identical to the M3 loader: 16:9 canvas, 25 fps, no gap filling, `missing_xy` (-3.78, -2.94), OpenHands
  PoseSelect + CenterAndScaleNormalize. Augmentation is `train.augment` (shear 0.1, rotation 0.1, scale 0.1, time
  stretch 0.2).
- **Split.** Signer-independent, with 3 participants held out for validation (seeded). There is no official split:
  the competition test set is hidden.
- **Training.**
  - Adam, lr 1e-3, 1 warm-up epoch, then cosine decay; label smoothing 0.1; batch 64.
  - Batches group clips of similar length. GISLR lengths are heavy-tailed (median 17 frames at 25 fps, p95 about
    105), so random batches would be mostly zero padding. Each batch is still padded to its longest clip, as in
    OpenHands.
  - AMP fp16. At most 120 epochs, early stopping after 20 epochs without a gain in val top-1, and a time budget of
    8 h.
- **Validation.** Eval mode, no padding: clips of equal length are batched together, which gives the same result
  as one clip at a time.
- **Checkpoint.** `asl_stgcn/asl_stgcn.ckpt` holds the `state_dict` with a `model.` prefix, plus classes, epoch and
  metrics, next to `config.yaml`. `openhands_compat.load_pretrained(config, ckpt, num_class=100)` loads it with the
  strict head swap: the only missing keys are `decoder.classifier.*`. The script checks this at the end, and so does
  a unit test.

### Result (kernel `wania1/rumooz-m4-asl-pretrain`, T4, 26-27 Oct 2026)

- **Probe** (CPU, 4 cores, 950 files): pyarrow reading only the needed columns takes 9.3 ms per file (28.6 ms with
  the type filter used before). Preparation runs at 49 files/s, 0.53 h projected. CPU training: 88 s per 1k
  sequences.
- **Preparation** (`wania1/rumooz-m4-asl-prep`, CPU): 94,477 sequences, 0 missing, 0 unreadable, 40 min at
  39 files/s. The mirror is complete.
- **Handedness on all sequences.** Mirrored signers: 16069, 22343, 27610, 32319, 34503, 36257, 37055 (0.56),
  55372 and 61333. Left-dominant shares are 0.82 to 1.00, except 37055.
- **Training.**
  - Validation signers 30680, 34503 and 49445: 81,626 train and 12,851 val sequences.
  - 1.8 min per epoch, 2.6 h in total.
  - Early stop after 88 of 120 planned epochs (20 epochs without improvement).
- **Best val top-1 47.4%, top-5 69.5%, at epoch 68.** The checkpoint reloads with the strict head swap.
- **Below the 60-70% target, with strong overfitting.** Training top-1 reaches 99.9% while val top-1 swings
  between 32% and 47% from epoch to epoch. The probable causes are the small landmarks-only input (27 points: no
  lips or face, which GISLR solutions rely on) and 18 training signers.
- **Caveat.** The checkpoint was chosen on the same noisy validation set, so 47.4% is slightly optimistic.

## Fine-tuning (kernel `rumooz-m4-grid`)

- **Configs.** `configs/experiments/m4_pilot.yaml` and `m4_grid.yaml` are the M3 settings with only two
  conditions: `asl_stgcn` (`ckpt: asl_stgcn/asl_stgcn.ckpt`, backbone lr x 0.1 like condition b) and
  `stgcn_scratch` as the in-run reference.
- **Checkpoint.** `kaggle_train.py --own-checkpoint asl_stgcn` copies the attached pretrain output to
  `<models>/asl_stgcn/`.
- **Pipeline.** `kaggle_pipeline.py --tag m4` writes `m4_selection.json`, `m4_grid/`, `m4_final_aggregate.md` and
  the other outputs.
- **Protocol.** Identical to M3. The pilot chooses epochs from {30, 100, 200} on the held-out dictionary take
  (never HFAD). The grid runs shots {1, 2} x seeds {0, 1, 2} and is scored on HFAD all / full / clean.

## Results

(filled in after the Kaggle runs)
