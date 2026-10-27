# Condition (d): ST-GCN pretrained on ASL

Date: 27 Oct 2026. Kaggle T4, account wania1. Commit 4634b47.
- Tables: `d_table.md`, `contrasts_d.md`, `accuracy_ci.csv`, `gislr_overlap.csv` in this folder.
- Raw results: `results/kaggle_rumooz-m4-grid/results/`.

## What was done

- **Pretraining:**
  - We took the same ST-GCN as condition (b) and trained it from scratch on Google's ASL landmark data (GISLR: 94,477 clips, 250 signs, 21 signers).
  - We used our own input pipeline: 27 OpenHands points, 25 fps, a 16:9 canvas, a fixed spot for missing points, and left-dominant signers mirrored to match PSL.
  - It reached 47.4% top-1 / 69.5% top-5 on 3 held-out ASL signers, stopping early at epoch 88 after 2.6 h.
  - It overfits GISLR: 99.9% on training data.
- **Fine-tuning:** exactly the M3 protocol: no M5 augmentation, the pilot chose the epochs (200), 1 and 2 examples per word, 3 seeds, scored on the HFAD Lahore signer.
- **Reproduction check:** the in-run `stgcn_scratch` reproduced M3 exactly.

## Results on the new HFAD signer (mean ± sd over 3 seeds, %)

| condition | shots | top-1 all (100) | top-1 full (93) | top-1 clean (48) | top-5 clean |
|---|---|---|---|---|---|
| asl_stgcn | 1 | 35.3 ± 1.5 | 36.6 ± 1.1 | 55.6 ± 2.4 | 74.3 ± 4.8 |
| asl_stgcn | 2 | 39.0 ± 1.7 | 40.1 ± 2.5 | 56.2 ± 4.2 | 74.3 ± 3.2 |
| M3 include_dpc (best ISL) | 2 | 17.7 | 19.0 | 28.5 | 58.3 |
| M3 include_stgcn (same architecture, ISL) | 2 | 9.3 | 10.0 | 13.2 | 28.5 |
| M3 stgcn_scratch | 2 | 6.0 | 6.5 | 9.0 | 21.5 |

For reference, the best M5 result, ISL plus augmentation and two-stage training, is 42.4% clean top-1 for include_dpc C.

## Statistics

Paired over words, sign-flip permutation, bootstrap CI, Holm correction within each group of 6 tests.

**2 shots, clean top-1:**

| asl_stgcn vs | difference |
|---|---|
| scratch | +47.2 pp |
| include_stgcn | +43.1 pp |
| include_dpc | +27.8 pp (95% CI +14.6 to +41.0) |

**2 shots, all words top-1:** +33.0, +29.7 and +21.3 against the same three.

All 36 tests are significant after Holm; the weakest is top-5 clean vs include_dpc (p = 0.02).

## Shared vocabulary does not explain it

33 of the 100 PSL words are also GISLR signs. asl_stgcn is not better on those: 27–31% top-1, against 39–43% on the other 67 words (p = 0.20 / 0.25).

## Cautions (important)

1. **Not a clean "ASL vs ISL" comparison.** Besides the language, condition (d) differs from the INCLUDE checkpoints in several ways:
   - about **20× more pretraining clips** and more signers;
   - **our own preprocessing pipeline and training recipe**, the same as for PSL, while the OpenHands checkpoints were trained with theirs;
   - handedness canonicalisation.

   The control experiment is an ST-GCN trained on INCLUDE with exactly the same script and pipeline. The INCLUDE pose files are already available locally.
2. The ASL model is a **single pretraining run** and overfits GISLR.
3. The test is still **one HFAD signer**, and the clean subset has only 48 words. Same-sign judgements need a PSL-fluent reviewer.
4. M5's augmentation and two-stage training have **not yet** been applied to the ASL model.

## Bottom line

A model pretrained on a **large, varied, unrelated** sign language (ASL) gave the best new-signer accuracy so far:
- **56% top-1 / 74% top-5 on clean words**, about double the best M3 ISL model and well above the best M5 ISL model;
- even with 1 example per word.

This agrees with Vandendriessche et al. (2025): vocabulary size and variety can matter more than language relatedness. Until the INCLUDE same-pipeline control is run, we cannot say how much of the gain comes from ASL itself and how much from more data and a matched pipeline.
