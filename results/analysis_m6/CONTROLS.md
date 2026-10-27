# M6 controls: what made asl_stgcn better (interim, 27 Oct 2026)

Runs: C-ISL `alifsayali/rumooz-m6-isl` (T4, 0.3 h), C-ASL-small + M3-protocol grid `wania1/rumooz-m6-ctrl` (T4 x2,
1.2 h), code commit 21cb5b5. Hassan scored locally from the saved weights (`scripts/hassan_eval.py score`).
asl_stgcn / stgcn_scratch with weights: Track-A run `m6a_m3proto`. Full tables: `tables.md`, `accuracy.csv`,
`contrasts.csv` (`scripts/m6_stats.py`); missing hands: `missing_hands.md`.

## Pretraining

| model | data | val (what) | val top-1 |
|---|---|---|---|
| C-ISL `isl_stgcn` | INCLUDE 3,468 train clips, our pipeline + M4 recipe | INCLUDE test list (same 7 signers) | 94.7% (OpenHands ST-GCN: 91.2%) |
| C-ASL-small `asl_small_stgcn` | GISLR 3,500 clips (7 signers x 250 signs x 14) | 3 held-out GISLR signers | 10.7% |
| asl_stgcn (M4) | GISLR 81,626 clips (18 signers) | same 3 signers | 47.4% |

## Fine-tuned on PSL (M3 protocol), mean ± sd over seeds 0-2, %

| model | shots | HFAD all | HFAD full | HFAD clean | HFAD clean top-5 | Hassan all top-1 | Hassan all top-5 |
|---|---|---|---|---|---|---|---|
| include_stgcn (OpenHands; M6 re-run = M3 exactly) | 2 | 9.3 ± 0.6 | 10.0 ± 0.6 | 13.2 ± 3.2 | 28.5 ± 4.3 | 8.1 ± 5.1 | 22.8 ± 3.7 |
| C-ISL isl_stgcn | 2 | 14.3 ± 0.6 | 15.4 ± 0.6 | 19.4 ± 3.2 | 32.6 ± 2.4 | 17.9 ± 1.4 | 35.8 ± 5.6 |
| C-ASL-small asl_small_stgcn | 2 | 25.3 ± 2.5 | 27.2 ± 2.7 | 41.0 ± 3.2 | 65.3 ± 4.8 | 18.7 ± 6.1 | 39.0 ± 2.4 |
| asl_stgcn (full GISLR) | 2 | 39.0 ± 1.7 | 40.1 ± 2.5 | 56.2 ± 4.2 | 74.3 ± 3.2 | 24.4 ± 0.0 | 50.4 ± 7.8 |
| stgcn_scratch | 2 | 6.0 ± 0.0 | 6.5 ± 0.0 | 9.0 ± 3.2 | 21.5 ± 2.4 | 3.3 ± 1.4 | 19.5 ± 4.9 |

1-shot rows and Hassan clean / full: `tables.md`.

## Paired contrasts (HFAD, top-1, Holm over the 6 control tests per subset x metric)

| contrast (what it isolates) | shots | all words | clean words |
|---|---|---|---|
| C-ISL - include_stgcn (pipeline + recipe) | 1 / 2 | +3.0 (p_Holm 0.30) / +5.0 (0.05) | +3.5 (0.49) / +6.2 (0.22) |
| C-ASL-small - C-ISL (language, equal size) | 1 / 2 | +8.7 (0.035) / +11.0 (0.030) | +18.8 (0.002) / +21.5 (0.015) |
| asl_stgcn - C-ASL-small (data size) | 1 / 2 | +14.7 (0.0002) / +13.7 (0.009) | +21.5 (0.002) / +15.3 (0.10) |

On Hassan (41 words): pipeline +9.8 / +9.8 (all words, p 0.05, Holm 0.28), language +0.8 / +0.8 (p 1.0), size
+4.9 / +5.7 (p 0.4); no control contrast survives Holm there.

## Reading

- **Pipeline + recipe: small.** Our pipeline reproduces INCLUDE (94.7% vs 91.2%) and transfers a little better than
  OpenHands' checkpoint (+3 to +6 points on HFAD, +10 on Hassan), not significant after Holm.
- **Dataset at equal size: large on HFAD, nil on Hassan.** 3.5k GISLR clips beat 3.5k INCLUDE clips by +9 to +11
  (all) and +19 to +22 (clean) points on HFAD, although C-ASL-small is a far weaker ASL classifier (10.7% val). On
  Hassan the two are level. The per-word HFAD gain is unrelated to how often HFAD's hands are missing (Spearman
  +0.05, p 0.71), so it is not simply missing-hand robustness word by word. "Language" here means the whole
  dataset: ASL vs ISL, but also short phone selfie clips with the non-dominant hand often out of frame vs long
  full-body studio clips, and many more signers per sign in GISLR. Signers are matched (7 vs 7).
- **Data size: large.** 94k vs 3.5k GISLR clips: +14 to +15 (all) and +15 to +22 (clean) points on HFAD; +5 to
  +6 on Hassan (not significant).
- So the 28-point clean-word lead of asl_stgcn over include_stgcn on HFAD splits roughly into pipeline ~5,
  dataset/language ~20 and size ~15-20 (the steps are not additive exactly). On Hassan the ordering is the same
  but the dataset step vanishes.

Cautions: one pretraining run per control; INCLUDE validation is not signer-independent (C-ISL may fit INCLUDE's 7
signers; its val number is not comparable); C-ASL-small used the M4 recipe unchanged (78 epochs, early stop) on
3.5k clips; Hassan has 41 words (one word = 2.4 points; clean = 18 words).
