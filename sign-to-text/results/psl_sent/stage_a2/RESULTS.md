# PSL sentence model, stage A2: results

Plan: docs/ml/PSL_SENTENCE_PLAN.md v2. Written by scripts/psl_sent/score_runs.py from the saved run outputs only. WER = share of signs wrong, missing or extra (can exceed 100%). Strict counting is the main one; lenient counts forms of one word as the same sign.

Stage A2 (Addendum 4): S2 and S2M are S and SM with tight cuts at inner boundaries. W, R, S and SM are the frozen stage-A runs read from results/kaggle_alifsayali_rumooz-psl-sent_grid/psl_sent_runs. The real HFAD sentences are a DEVELOPMENT set since Addendum 4.

Runs found: 20 of 20.
Same point pack in every run: True; same code in every run: False.

Stage A group: same code in every run of this group: True.
Stage A2 group: same code in every run of this group: True.
Code differs between the groups only in: rumooz_ml/psl_sent/compose.py, rumooz_ml/psl_sent/tight.py, scripts/psl_sent/train_run.py.

| A2 run | clips | tight cut | fallback | median tight length (frames, own rate / 25 fps) |
|---|---|---|---|---|
| S2_fold1_seed0 | 1550 | 1550 | 0 | 39.0 / 32.0 |
| S2_fold1_seed1 | 1550 | 1550 | 0 | 39.0 / 32.0 |
| S2_fold2_seed0 | 1550 | 1550 | 0 | 35.0 / 32.0 |
| S2_fold3_seed0 | 1550 | 1550 | 0 | 32.0 / 30.0 |
| S2M_fold1_seed0 | 1550 | 1550 | 0 | 39.0 / 32.0 |
| S2M_fold2_seed0 | 1550 | 1550 | 0 | 35.0 / 32.0 |
| S2M_fold3_seed0 | 1550 | 1550 | 0 | 32.0 / 30.0 |

## Seed check (arm S, fold 1 (hfad_m1, different framing), seeds 0 and 1, real sentences)

Gates comparisons between two stage-A arms (W, R, S, SM).
The two seeds differ by 7.7 points (strict; lenient 7.7). Below 10 points: these comparisons may be made.

## Seed check (arm S2, fold 1 (hfad_m1, different framing), seeds 0 and 1, real sentences)

Gates comparisons that involve S2 or S2M.
The two seeds differ by 3.8 points (strict; lenient 3.8). Below 10 points: these comparisons may be made.

## Q1: how well does each arm read REAL signed sentences of a person it never saw? (test 1)

Pooled over the three folds = 30 clips, 78 signs; one sign is about 1.3 points. The range is over the folds. Below 80.8% means the model reads signs rather than guessing.

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 100.0% | 100.0% | 100.0% | 100.0% (78/78) | 100.0% to 100.0% | 30 / 48 / 0 |
| R | 96.2% | 100.0% | 96.2% | 97.4% (76/78) | 96.2% to 100.0% | 25 / 51 / 0 |
| S | 84.6% | 100.0% | 96.2% | 93.6% (73/78) | 84.6% to 100.0% | 16 / 57 / 0 |
| SM | 76.9% | 92.3% | 96.2% | 88.5% (69/78) | 76.9% to 96.2% | 23 / 46 / 0 |
| S2 | 76.9% | 100.0% | 96.2% | 91.0% (71/78) | 76.9% to 100.0% | 21 / 49 / 1 |
| S2M | 69.2% | 92.3% | 100.0% | 87.2% (68/78) | 69.2% to 100.0% | 22 / 45 / 1 |
| reference: always 'that aaia(came)' | 80.8% | 80.8% | 80.8% | 80.8% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient (forms of one word count as the same sign):

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 100.0% | 96.2% | 100.0% | 98.7% (77/78) | 96.2% to 100.0% | 29 / 48 / 0 |
| R | 96.2% | 100.0% | 96.2% | 97.4% (76/78) | 96.2% to 100.0% | 25 / 51 / 0 |
| S | 84.6% | 96.2% | 92.3% | 91.0% (71/78) | 84.6% to 96.2% | 14 / 57 / 0 |
| SM | 76.9% | 92.3% | 96.2% | 88.5% (69/78) | 76.9% to 96.2% | 23 / 46 / 0 |
| S2 | 76.9% | 96.2% | 92.3% | 88.5% (69/78) | 76.9% to 96.2% | 19 / 49 / 1 |
| S2M | 65.4% | 92.3% | 96.2% | 84.6% (66/78) | 65.4% to 96.2% | 20 / 45 / 1 |
| reference: always 'that aaia(came)' | 61.5% | 61.5% | 61.5% | 61.5% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Q2: comparisons between arms (test 1, seed 0)

'X beats Y' only if X is lower in all three folds (a tie is not lower), the pooled difference is at least 10 points, AND the paired bootstrap over the 30 clips (10,000 resamples) gives a 95% range of WER(X) - WER(Y) entirely below 0. Note: SM had twice the training time of S, and S2M twice that of S2.

| X | Y | lower in all folds | pooled diff (points, + = X better) | bootstrap 95% range of X - Y | strict verdict | lenient verdict |
|---|---|---|---|---|---|---|
| W | R | False | -2.6 | +0.0 to +6.4 | cannot tell with 30 clips whether W beats R | cannot tell with 30 clips whether W beats R |
| W | S | False | -6.4 | +1.3 to +12.7 | cannot tell with 30 clips whether W beats S | cannot tell with 30 clips whether W beats S |
| W | SM | False | -11.5 | +5.1 to +18.8 | cannot tell with 30 clips whether W beats SM | cannot tell with 30 clips whether W beats SM |
| W | S2 | False | -9.0 | +1.5 to +17.2 | cannot tell with 30 clips whether W beats S2 | cannot tell with 30 clips whether W beats S2 |
| W | S2M | False | -12.8 | +4.8 to +21.6 | cannot tell with 30 clips whether W beats S2M | cannot tell with 30 clips whether W beats S2M |
| R | W | False | +2.6 | -6.4 to +0.0 | cannot tell with 30 clips whether R beats W | cannot tell with 30 clips whether R beats W |
| R | S | False | -3.8 | -1.4 to +8.9 | cannot tell with 30 clips whether R beats S | cannot tell with 30 clips whether R beats S |
| R | SM | False | -9.0 | +2.5 to +15.6 | cannot tell with 30 clips whether R beats SM | cannot tell with 30 clips whether R beats SM |
| R | S2 | False | -6.4 | -1.4 to +15.1 | cannot tell with 30 clips whether R beats S2 | cannot tell with 30 clips whether R beats S2 |
| R | S2M | False | -10.3 | +2.5 to +18.7 | cannot tell with 30 clips whether R beats S2M | cannot tell with 30 clips whether R beats S2M |
| S | W | False | +6.4 | -12.7 to -1.3 | cannot tell with 30 clips whether S beats W | cannot tell with 30 clips whether S beats W |
| S | R | False | +3.8 | -8.9 to +1.4 | cannot tell with 30 clips whether S beats R | cannot tell with 30 clips whether S beats R |
| S | SM | False | -5.1 | +1.2 to +10.8 | cannot tell with 30 clips whether S beats SM | cannot tell with 30 clips whether S beats SM |
| S | S2 | False | -2.6 | -2.7 to +8.9 | cannot tell with 30 clips whether S beats S2 | cannot tell with 30 clips whether S beats S2 |
| S | S2M | False | -6.4 | +0.0 to +14.1 | cannot tell with 30 clips whether S beats S2M | cannot tell with 30 clips whether S beats S2M |
| SM | W | True | +11.5 | -18.8 to -5.1 | SM beats W | SM beats W |
| SM | R | False | +9.0 | -15.6 to -2.5 | cannot tell with 30 clips whether SM beats R | cannot tell with 30 clips whether SM beats R |
| SM | S | False | +5.1 | -10.8 to -1.2 | cannot tell with 30 clips whether SM beats S | cannot tell with 30 clips whether SM beats S |
| SM | S2 | False | +2.6 | -10.5 to +5.3 | cannot tell with 30 clips whether SM beats S2 | cannot tell with 30 clips whether SM beats S2 |
| SM | S2M | False | -1.3 | -5.9 to +9.1 | cannot tell with 30 clips whether SM beats S2M | cannot tell with 30 clips whether SM beats S2M |
| S2 | W | False | +9.0 | -17.2 to -1.5 | cannot tell with 30 clips whether S2 beats W | cannot tell with 30 clips whether S2 beats W |
| S2 | R | False | +6.4 | -15.1 to +1.4 | cannot tell with 30 clips whether S2 beats R | cannot tell with 30 clips whether S2 beats R |
| S2 | S | False | +2.6 | -8.9 to +2.7 | cannot tell with 30 clips whether S2 beats S | cannot tell with 30 clips whether S2 beats S |
| S2 | SM | False | -2.6 | -5.3 to +10.5 | cannot tell with 30 clips whether S2 beats SM | cannot tell with 30 clips whether S2 beats SM |
| S2 | S2M | False | -3.8 | -2.4 to +10.7 | cannot tell with 30 clips whether S2 beats S2M | cannot tell with 30 clips whether S2 beats S2M |
| S2M | W | False | +12.8 | -21.6 to -4.8 | cannot tell with 30 clips whether S2M beats W | S2M beats W |
| S2M | R | False | +10.3 | -18.7 to -2.5 | cannot tell with 30 clips whether S2M beats R | cannot tell with 30 clips whether S2M beats R |
| S2M | S | False | +6.4 | -14.1 to +0.0 | cannot tell with 30 clips whether S2M beats S | cannot tell with 30 clips whether S2M beats S |
| S2M | SM | False | +1.3 | -9.1 to +5.9 | cannot tell with 30 clips whether S2M beats SM | cannot tell with 30 clips whether S2M beats SM |
| S2M | S2 | False | +3.8 | -10.7 to +2.4 | cannot tell with 30 clips whether S2M beats S2 | cannot tell with 30 clips whether S2M beats S2 |

- Strict and lenient differ for 'S2M beats W': strict says cannot tell with 30 clips whether S2M beats W; lenient says S2M beats W.
- S does not beat W by the rule: stitching has not been shown to matter here.

## Missing signs on the held-out person's real sentences (test 1, pooled, strict)

| arm | missing signs (deletions) | of signs |
|---|---|---|
| W | 48 | 78 |
| R | 51 | 78 |
| S | 57 | 78 |
| SM | 46 | 78 |
| S2 | 49 | 78 |
| S2M | 45 | 78 |

## Stage A2: the two questions asked in advance (Addendum 4)

- (1) S2, test 1 pooled: 91.0% against the 'that aaia(came)' line 80.8%: NOT below the line.
- (1) S2, test 4 pooled: 65.4% against the 'that aaia(came)' line 80.8%: below the line.
- (1) S2M, test 1 pooled: 87.2% against the 'that aaia(came)' line 80.8%: NOT below the line.
- (1) S2M, test 4 pooled: 69.9% against the 'that aaia(came)' line 80.8%: below the line.
- (2) Does S2 beat S by the rule of section 6? Strict: cannot tell with 30 clips whether S2 beats S; lenient: cannot tell with 30 clips whether S2 beats S.
- (2) Does S2M beat SM by the rule of section 6? Strict: cannot tell with 30 clips whether S2M beats SM; lenient: cannot tell with 30 clips whether S2M beats SM.

## Stitched sentences, written order (test 2)

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 98.4% | 98.3% | 99.1% | 98.6% (14274/14475) | 98.3% to 99.1% | 2946 / 11328 / 0 |
| R | 57.9% | 87.9% | 86.5% | 77.5% (11211/14475) | 57.9% to 87.9% | 4716 / 6485 / 10 |
| S | 37.7% | 77.5% | 77.0% | 64.1% (9275/14475) | 37.7% to 77.5% | 4103 / 5148 / 24 |
| SM | 33.9% | 66.2% | 89.7% | 63.3% (9157/14475) | 33.9% to 89.7% | 6016 / 3113 / 28 |
| S2 | 32.4% | 71.9% | 75.3% | 59.8% (8662/14475) | 32.4% to 75.3% | 4169 / 4282 / 211 |
| S2M | 33.8% | 75.2% | 77.1% | 62.0% (8979/14475) | 33.8% to 77.1% | 4029 / 4820 / 130 |
| reference: always 'that aaia(came)' | 96.3% | 96.3% | 96.3% | 96.3% | | |
| reference: always 'that' | 96.6% | 96.6% | 96.6% | 96.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 98.4% | 98.3% | 99.1% | 98.6% (14270/14475) | 98.3% to 99.1% | 2942 / 11328 / 0 |
| R | 57.4% | 87.9% | 85.8% | 77.1% (11153/14475) | 57.4% to 87.9% | 4642 / 6493 / 18 |
| S | 37.0% | 77.1% | 75.9% | 63.3% (9164/14475) | 37.0% to 77.1% | 3992 / 5148 / 24 |
| SM | 33.8% | 66.0% | 88.2% | 62.7% (9070/14475) | 33.8% to 88.2% | 5885 / 3135 / 50 |
| S2 | 31.8% | 70.8% | 74.2% | 58.9% (8525/14475) | 31.8% to 74.2% | 4010 / 4293 / 222 |
| S2M | 32.5% | 74.4% | 76.6% | 61.1% (8851/14475) | 32.5% to 76.6% | 3887 / 4827 / 137 |
| reference: always 'that aaia(came)' | 95.3% | 95.3% | 95.3% | 95.3% | | |
| reference: always 'that' | 96.6% | 96.6% | 96.6% | 96.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Stitched sentences, random order (test 2)

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 97.1% | 97.0% | 98.4% | 97.5% (14111/14475) | 97.0% to 98.4% | 2796 / 11310 / 5 |
| R | 56.5% | 77.9% | 77.5% | 70.6% (10223/14475) | 56.5% to 77.9% | 4366 / 5832 / 25 |
| S | 54.5% | 79.6% | 83.6% | 72.6% (10509/14475) | 54.5% to 83.6% | 4647 / 5826 / 36 |
| SM | 57.7% | 73.0% | 89.4% | 73.4% (10623/14475) | 57.7% to 89.4% | 6391 / 4191 / 41 |
| S2 | 57.2% | 78.7% | 80.2% | 72.1% (10431/14475) | 57.2% to 80.2% | 5469 / 4663 / 299 |
| S2M | 57.6% | 78.1% | 79.4% | 71.7% (10378/14475) | 57.6% to 79.4% | 5111 / 5031 / 236 |
| reference: always 'that aaia(came)' | 99.8% | 99.8% | 99.8% | 99.8% | | |
| reference: always 'that' | 99.9% | 99.9% | 99.9% | 99.9% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 97.1% | 97.0% | 98.3% | 97.5% (14109/14475) | 97.0% to 98.3% | 2794 / 11310 / 5 |
| R | 56.3% | 77.9% | 77.3% | 70.5% (10204/14475) | 56.3% to 77.9% | 4343 / 5834 / 27 |
| S | 54.4% | 79.6% | 83.6% | 72.5% (10499/14475) | 54.4% to 83.6% | 4633 / 5828 / 38 |
| SM | 57.6% | 73.0% | 89.0% | 73.2% (10593/14475) | 57.6% to 89.0% | 6359 / 4192 / 42 |
| S2 | 57.0% | 78.7% | 79.9% | 71.9% (10405/14475) | 57.0% to 79.9% | 5433 / 4668 / 304 |
| S2M | 57.3% | 78.1% | 79.2% | 71.5% (10353/14475) | 57.3% to 79.2% | 5084 / 5032 / 237 |
| reference: always 'that aaia(came)' | 99.2% | 99.2% | 99.2% | 99.2% | | |
| reference: always 'that' | 99.9% | 99.9% | 99.9% | 99.9% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Real sentences of the two training people (test 4)

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 98.1% | 88.5% | 96.2% | 94.2% (147/156) | 88.5% to 98.1% | 48 / 99 / 0 |
| R | 86.5% | 86.5% | 82.7% | 85.3% (133/156) | 82.7% to 86.5% | 40 / 93 / 0 |
| S | 82.7% | 76.9% | 75.0% | 78.2% (122/156) | 75.0% to 82.7% | 37 / 85 / 0 |
| SM | 78.8% | 82.7% | 76.9% | 79.5% (124/156) | 76.9% to 82.7% | 35 / 89 / 0 |
| S2 | 65.4% | 61.5% | 69.2% | 65.4% (102/156) | 61.5% to 69.2% | 30 / 71 / 1 |
| S2M | 75.0% | 63.5% | 71.2% | 69.9% (109/156) | 63.5% to 75.0% | 41 / 66 / 2 |
| reference: always 'that aaia(came)' | 80.8% | 80.8% | 80.8% | 80.8% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 96.2% | 88.5% | 92.3% | 92.3% (144/156) | 88.5% to 96.2% | 45 / 99 / 0 |
| R | 86.5% | 82.7% | 82.7% | 84.0% (131/156) | 82.7% to 86.5% | 38 / 93 / 0 |
| S | 80.8% | 76.9% | 75.0% | 77.6% (121/156) | 75.0% to 80.8% | 36 / 85 / 0 |
| SM | 75.0% | 78.8% | 75.0% | 76.3% (119/156) | 75.0% to 78.8% | 30 / 89 / 0 |
| S2 | 65.4% | 57.7% | 69.2% | 64.1% (100/156) | 57.7% to 69.2% | 28 / 71 / 1 |
| S2M | 73.1% | 63.5% | 71.2% | 69.2% (108/156) | 63.5% to 73.1% | 38 / 67 / 3 |
| reference: always 'that aaia(came)' | 61.5% | 61.5% | 61.5% | 61.5% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Single signs of the held-out person (test 3): share with the right sign as the only output

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | pooled, lenient |
|---|---|---|---|---|---|
| W | 47.6% | 35.1% | 24.8% | 35.8% (833/2325) | 36.1% |
| R | 60.3% | 31.2% | 29.2% | 40.2% (935/2325) | 40.3% |
| S | 57.4% | 29.9% | 22.6% | 36.6% (852/2325) | 36.8% |
| SM | 53.9% | 34.5% | 15.9% | 34.8% (808/2325) | 35.0% |
| S2 | 65.7% | 36.4% | 24.8% | 42.3% (983/2325) | 42.3% |
| S2M | 57.4% | 34.6% | 25.5% | 39.2% (911/2325) | 39.4% |

Arm S, fold 1 (hfad_m1, different framing), seed 1 (seed check only, not in the tables above): test 1 WER 76.9% (20/26).

Arm S2, fold 1 (hfad_m1, different framing), seed 1 (seed check only, not in the tables above): test 1 WER 73.1% (19/26).

## Training sentences that contain a real test sentence as a run of signs (reported, not acted on)

| real sentence | S_fold1_seed0 | S_fold1_seed1 | S_fold2_seed0 | S_fold3_seed0 | S2_fold1_seed0 | S2_fold1_seed1 | S2_fold2_seed0 | S2_fold3_seed0 | S2M_fold1_seed0 | S2M_fold2_seed0 | S2M_fold3_seed0 | SM_fold1_seed0 | SM_fold2_seed0 | SM_fold3_seed0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aap ka name what is | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| apna(zati) work kro | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| i(me) aaun | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| that aaei(came) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| that aaey | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| that aaia(came) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| that gia tha | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tm aao | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| we aaein | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| we jaein gy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## The real sentences and what each arm said

### fold 1 (hfad_m1, different framing)

| clip | true signs | W (seed 0) | R (seed 0) | S (seed 0) | SM (seed 0) | S2 (seed 0) | S2M (seed 0) | S (seed 1) | S2 (seed 1) |
|---|---|---|---|---|---|---|---|---|---|
| pk-hfad-1_aap-ka-nam-kya(what)-hy | aap ka name what is | whom | duty | is | dikha is | aap ka is | ka untruth is | apricot is | aap ka guava is |
| pk-hfad-1_apna(zati)-kam-kro | apna(zati) work kro | meri | gy | kro | mera kro | kro | apny kro | ga(will) kro | kro |
| pk-hfad-1_hm(we)-aaein | we aaein | meri | ignore | meri | (nothing) | (nothing) | (nothing) | (nothing) | rhin(-ing-auxiliary-verb) |
| pk-hfad-1_hm(we)-jaein-gy | we jaein gy | butter | thief | (nothing) | i(me) mery | we | we jaein gy walk | we gy | iran tmhein gy |
| pk-hfad-1_main(i)-aaun | i(me) aaun | jaun | (nothing) | (nothing) | (nothing) | (nothing) | (nothing) | (nothing) | salt sharpener |
| pk-hfad-1_tm-aao | tm aao | thy | feminine | (nothing) | (nothing) | evening | story | o(single-handed-letter) | evening |
| pk-hfad-1_wo-aaei(came) | that aaei(came) | blue | thy | suaad | tha | accounting | story | tmhari | aaei(came) |
| pk-hfad-1_wo-aaey | that aaey | there | alif-mad | there | that | lemon | that | there | lemon |
| pk-hfad-1_wo-aaia(came) | that aaia(came) | blue | tmhara | tha | aaia(came) | 5 | kesa | 100000 | tha |
| pk-hfad-1_wo-gia-tha | that gia tha | verse(quran) | that suaad i(single-handed-letter) | that ga(will) tha | that t(single-handed-letter) tha | that near ka tha | that tha tha | that suaad tha | that tomorrow ka tha |
| pk-hfad-1_allah-hm(us)-pr-rehm-amen (no sign list, not scored) | ? | volcano | (nothing) | (nothing) | fashion | allah we fashion fashion | guardianship we i(double-handed-letter) fashion | we | goat staffroom fashion |
| pk-hfad-1_hmari-zban-ki-grh-khol (no sign list, not scored) | ? | irrigation | wealth | hmari wealth | hmari has(chuki) | hmari wealth | hmari white | hmari | hmari yellow wealth |
| pk-hfad-1_hmary-ilm-mein(in)-azafh-amen (no sign list, not scored) | ? | sindh | hmary sindh | hmary stubbornness fashion | hmary fashion | hmary fashionable in fashion | hmary reconcile fashion | hmary sindh | hmary fashionable in sindh |

### fold 2 (person205)

| clip | true signs | W (seed 0) | R (seed 0) | S (seed 0) | SM (seed 0) | S2 (seed 0) | S2M (seed 0) |
|---|---|---|---|---|---|---|---|
| pk-hfad-1_aap-ka-nam-kya(what)-hy | aap ka name what is | museum | allah | mountain | rumor | goat | blessing |
| pk-hfad-1_apna(zati)-kam-kro | apna(zati) work kro | noise | prophet | defamation | prophet | (nothing) | (nothing) |
| pk-hfad-1_hm(we)-aaein | we aaein | us(we) | (nothing) | rainbow | (nothing) | (nothing) | (nothing) |
| pk-hfad-1_hm(we)-jaein-gy | we jaein gy | meri | (nothing) | us(we) | ab sea | us(we) | (nothing) |
| pk-hfad-1_main(i)-aaun | i(me) aaun | rebellion | green-chilli | again | khalu | student | (nothing) |
| pk-hfad-1_tm-aao | tm aao | nonsense | unnecessary | unnecessary | c(single-handed-letter) | unnecessary | zakat |
| pk-hfad-1_wo-aaei(came) | that aaei(came) | (nothing) | (nothing) | (nothing) | zoein | (nothing) | unnecessary |
| pk-hfad-1_wo-aaey | that aaey | ginger | brothers-son | airplane | that | (nothing) | that |
| pk-hfad-1_wo-aaia(came) | that aaia(came) | gia | goat | moon | aaia(came) | masculine | ethnicity |
| pk-hfad-1_wo-gia-tha | that gia tha | mountain | (nothing) | (nothing) | stars | dikha | that apostle |
| pk-hfad-1_allah-hm(us)-pr-rehm-amen (no sign list, not scored) | ? | castle | unwell | unwell | blessing | unwell | unwell |
| pk-hfad-1_hmari-zban-ki-grh-khol (no sign list, not scored) | ? | stroll stroll | noise | defamation jeans-pants | irrigation | (nothing) | q(double-handed-letter) |
| pk-hfad-1_hmary-ilm-mein(in)-azafh-amen (no sign list, not scored) | ? | calendar | college castle | yogurt bag(noun) | tea | us(we) in | hmara yogurt in bag(noun) |

### fold 3 (person255)

| clip | true signs | W (seed 0) | R (seed 0) | S (seed 0) | SM (seed 0) | S2 (seed 0) | S2M (seed 0) |
|---|---|---|---|---|---|---|---|
| pk-hfad-1_aap-ka-nam-kya(what)-hy | aap ka name what is | ethnicity grave(burial) | apna(zati) | is | is | cartoon mera is | rha(-ing-auxiliary-verb) book |
| pk-hfad-1_apna(zati)-kam-kro | apna(zati) work kro | post-office | apna(zati) gujranwala | (nothing) | s(double-handed-letter) | (nothing) | (nothing) |
| pk-hfad-1_hm(we)-aaein | we aaein | emergency | (nothing) | (nothing) | busy | (nothing) | minute(unit-of-time) |
| pk-hfad-1_hm(we)-jaein-gy | we jaein gy | fraud | minute(unit-of-time) | (nothing) | minute(unit-of-time) | minute(unit-of-time) minute(unit-of-time) march(month) | tortoise |
| pk-hfad-1_main(i)-aaun | i(me) aaun | alarm(clock) | alarm(clock) | alarm(clock) | spoiled | alarm(clock) | workshy |
| pk-hfad-1_tm-aao | tm aao | alif-mad | tmhary | (nothing) | alif-mad | (nothing) | tmhary |
| pk-hfad-1_wo-aaei(came) | that aaei(came) | tmhary | tmhary | aaey | ny | aaey | aaey |
| pk-hfad-1_wo-aaey | that aaey | tmhary | tmhary | tmhary | ny | tmhary | tmhary |
| pk-hfad-1_wo-aaia(came) | that aaia(came) | tmhary | 100000 | (nothing) | ny | a(single-handed-letter) | alif-mad |
| pk-hfad-1_wo-gia-tha | that gia tha | garden | 10000000 | (nothing) | australia | a(single-handed-letter) | mera australia |
| pk-hfad-1_allah-hm(us)-pr-rehm-amen (no sign list, not scored) | ? | ethnicity | (nothing) | (nothing) | assembly(congregation) | d(double-handed-letter) | (nothing) |
| pk-hfad-1_hmari-zban-ki-grh-khol (no sign list, not scored) | ? | verse(quran) | apni | hmari make | make | hmari make make | hmari does(krti) stadium |
| pk-hfad-1_hmary-ilm-mein(in)-azafh-amen (no sign list, not scored) | ? | foundation foundation | post-office milk foundation | post-office | assembly(congregation) | hmary in sindh | (nothing) |

