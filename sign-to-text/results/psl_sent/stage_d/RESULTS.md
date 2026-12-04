# PSL sentence model, stage D: results (numbers only)

Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addenda 15 and 16. Written by scripts/psl_sent/d_score_runs.py from the saved run outputs only.

## New signers (tests 7, 8, 9) and the psl.org.pk sentences (test 3)

| run | arm | steps | test 7 exact: all | shared-output words | own-output words | test 8 exact: all words | test 8: dictionary-only words | test 9 WER | test 9 exact | test 3 WER vs label | test 3 spotting recall / precision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D0_ALL_seed0_2N | D0 | 27658 | 47.6% (406/853) | 52.5% (361/687) | 27.1% (45/166) | 11.5% (24/208) | 3.6% (6/168) | 63.2% | 7.7% (23/300) | 98.8% (434 clips) | 1.9% / 4.7% |
| D0_ALL_seed0_4N | D0 | 55316 | 62.6% (534/853) | 64.0% (440/687) | 56.6% (94/166) | 14.9% (31/208) | 7.7% (13/168) | 52.7% | 13.3% (40/300) | 98.0% (434 clips) | 2.8% / 7.2% |
| D1_ALL_seed0_2N | D1 | 27658 | 44.8% (382/853) | 48.9% (336/687) | 27.7% (46/166) | 9.6% (20/208) | 3.0% (5/168) | 66.2% | 7.0% (21/300) | 98.3% (434 clips) | 2.3% / 5.8% |
| D1_ALL_seed0_8N | D1 | 110632 | 74.3% (634/853) | 72.9% (501/687) | 80.1% (133/166) | 13.0% (27/208) | 6.5% (11/168) | 45.6% | 19.7% (59/300) | 98.0% (434 clips) | 2.2% / 5.2% |
| D2_ALL_seed0_2N | D2 | 27658 | 50.4% (430/853) | 53.7% (369/687) | 36.7% (61/166) | 11.5% (24/208) | 4.8% (8/168) | 69.4% | 5.0% (15/300) | 98.6% (434 clips) | 1.5% / 3.5% |
| base line C1_ALL_seed0 | C1 | 27658 | 2.3% (20/853) | 2.9% (20/687) | 0.0% (0/166) | 7.7% (16/208) | 3.6% (6/168) | 96.1% | 0.0% (0/300) | 99.3% (434 clips) | 0.9% / 2.4% |

## Tests 2, 4, 5, 6 (as stage C, set ALL)

| run | test 2 exact | test 2 content WER | test 5 right | test 6 WER | test 6 exact | test 4 WER |
|---|---|---|---|---|---|---|
| D0_ALL_seed0_2N | 81.5% | 9.2% | 87.0% (261/300) | 16.4% | 52.7% | 62.8% |
| D0_ALL_seed0_4N | 82.3% | 9.2% | 91.7% (275/300) | 16.1% | 54.3% | 65.4% |
| D1_ALL_seed0_2N | 80.8% | 10.2% | 85.3% (256/300) | 17.9% | 52.7% | 64.1% |
| D1_ALL_seed0_8N | 82.3% | 9.9% | 96.3% (289/300) | 15.2% | 58.3% | 52.6% |
| D2_ALL_seed0_2N | 83.1% | 9.9% | 89.3% (268/300) | 16.5% | 52.7% | 60.3% |
| base line C1_ALL_seed0 (stage C) | 80.8% | 10.6% | 88.3% (265/300) | 18.3% | 50.7% | 59.0% |

## Test 7 per test signer (exactly right)

| run | w34_Person_001 | w34_Person_007 | w34_Person_013 | w34_Person_017 | w34_Person_020 | w34_Person_021 | w34_Person_026 | w34_Person_032 |
|---|---|---|---|---|---|---|---|---|
| D0_ALL_seed0_2N | 41.9% (90/215) | 43.1% (31/72) | 68.1% (49/72) | 40.5% (30/74) | 61.1% (44/72) | 50.0% (36/72) | 49.5% (107/216) | 31.7% (19/60) |
| D0_ALL_seed0_4N | 62.3% (134/215) | 54.2% (39/72) | 79.2% (57/72) | 59.5% (44/74) | 72.2% (52/72) | 73.6% (53/72) | 54.2% (117/216) | 63.3% (38/60) |
| D1_ALL_seed0_2N | 39.1% (84/215) | 38.9% (28/72) | 62.5% (45/72) | 41.9% (31/74) | 56.9% (41/72) | 48.6% (35/72) | 43.5% (94/216) | 40.0% (24/60) |
| D1_ALL_seed0_8N | 77.7% (167/215) | 75.0% (54/72) | 87.5% (63/72) | 70.3% (52/74) | 75.0% (54/72) | 80.6% (58/72) | 65.3% (141/216) | 75.0% (45/60) |
| D2_ALL_seed0_2N | 40.0% (86/215) | 43.1% (31/72) | 73.6% (53/72) | 47.3% (35/74) | 69.4% (50/72) | 59.7% (43/72) | 49.5% (107/216) | 41.7% (25/60) |

## Example kinds drawn in training

| run | share of real kinds | share varied strongly (of the other kinds) | kinds |
|---|---|---|---|
| D0_ALL_seed0_2N | 20.1% | 0.0% | {"piece_mix": 221438, "piece_seq": 221390, "written": 159080, "real_plus": 44263, "random": 52447, "real": 88744, "single": 53107, "real_pair": 44587} |
| D0_ALL_seed0_4N | 20.1% | 0.0% | {"piece_mix": 442672, "piece_seq": 442857, "written": 318637, "real_plus": 88498, "random": 104735, "real": 177502, "single": 106247, "real_pair": 88964} |
| D1_ALL_seed0_2N | 20.1% | 18.6% | {"piece_mix": 221641, "piece_seq": 221549, "written+strong": 79283, "written": 79689, "real_plus": 44298, "random": 26189, "real": 88804, "single": 26586, "random+strong": 25840, "real_pair": 44611, "single+strong": 26566} |
| D1_ALL_seed0_8N | 20.0% | 18.6% | {"piece_mix": 887239, "piece_seq": 886342, "written+strong": 317725, "written": 319758, "real_plus": 176713, "random": 105059, "real": 354392, "single": 106240, "random+strong": 102749, "real_pair": 177798, "single+strong": 106209} |
| D2_ALL_seed0_2N | 20.0% | 18.8% | {"piece_mix": 221233, "piece_seq": 221111, "written": 79470, "written+strong": 79454, "real_plus": 44212, "random": 26408, "real": 88636, "random+strong": 26960, "single": 26529, "real_pair": 44528, "single+strong": 26515} |
