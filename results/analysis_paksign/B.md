# PakSign Version B: leave one PakSign signer out

Plan: docs/ml/PAKSIGN_TEST_PLAN.md (frozen before scoring). J + rung C, 2-shot, seeds 0-2. Each pak_loso_Pk
run is used only on signer Pk (asserted: none of Pk's clips in its train_clips).

## Primary (pre-registered decision rule)

pak_loso minus pak_dup, 11-way top-1 on the held-out signer, per fold (points):

- P1: +63.0
- P2: +59.4
- P3: +46.7
- P4: +62.8
- P5: +53.9

Mean of the 5 folds: **+57.2 points**; folds above 0: 5/5. Approximate 95% interval (two-way bootstrap): +34.3 to +78.1.

**Decision: HELPED** (helped = mean > 0 and at least 4 of 5 folds > 0).

## Reported, not deciding

| comparison | metric | mean of 5 folds (points) | folds > 0 |
|---|---|---|---|
| pak_loso - pak_dup | t11 | +57.2 | 5/5 |
| pak_loso - pak_dup | top1 | +72.3 | 5/5 |
| pak_loso - pak_dup | top5 | +62.4 | 5/5 |
| pak_loso - pak_dup | t11, clear6 | +40.8 | 5/5 |
| pak_loso - pak_ctrl | t11 | +53.2 | 5/5 |
| pak_loso - pak_ctrl | top1 | +71.4 | 5/5 |
| pak_loso - pak_ctrl | top5 | +60.0 | 5/5 |
| pak_loso - pak_ctrl | t11, clear6 | +35.8 | 5/5 |

Absolute levels (cell-weighted, %):

| condition | top-1 | top-5 | 11-way | share of top-1 guesses on the 11 words |
|---|---|---|---|---|
| pak_ctrl | 20.4 | 38.2 | 39.0 | 28.2 |
| pak_dup | 19.5 | 35.8 | 35.1 | 29.5 |
| pak_loso (held-out signer) | 91.8 | 98.2 | 92.2 | 99.3 |

HFAD and Hassan clips of the 11 words, 11-way top-1 (mean over runs; descriptive):

- pak_ctrl on HFAD: 72.7 (n clips per run 11)
- pak_ctrl on Hassan: 100.0 (n clips per run 4)
- pak_dup on HFAD: 72.7 (n clips per run 11)
- pak_dup on Hassan: 91.7 (n clips per run 4)
- pak_loso on HFAD: 78.8 (n clips per run 11)
- pak_loso on Hassan: 91.7 (n clips per run 4)

Reproducibility check (not a result): pak_ctrl top-1 20.4 vs saved J (commit 21cb5b5, fp16) 20.4.
