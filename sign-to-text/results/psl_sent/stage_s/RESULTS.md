# PSL sentence model, stage S: results (numbers, S.4 rule applied mechanically)

Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addendum 21. Written by scripts/psl_sent/s_score_runs.py from the saved run outputs only. Labels are Claude's draft glosses (unchecked) in training and test.

## Tests 10 (U, unseen sentences) and 11 (X, twins) against the draft labels

| run | test | clips | WER | exactly right | signs found anywhere | avg answer length | avg label length |
|---|---|---|---|---|---|---|---|
| base line D1_ALL_seed0_8N | test10 | 58 | 97.9% | 0 (0.0%) | 4/188 (2.1%) | 1.03 | 3.24 |
| base line D1_ALL_seed0_8N | test11 | 24 | 95.6% | 0 (0.0%) | 3/68 (4.4%) | 1.00 | 2.83 |
| S0_ALL_seed0_2N | test10 | 58 | 98.9% | 0 (0.0%) | 2/188 (1.1%) | 1.07 | 3.24 |
| S0_ALL_seed0_2N | test11 | 24 | 95.6% | 1 (4.2%) | 3/68 (4.4%) | 1.04 | 2.83 |
| S1_ALL_seed0_2N | test10 | 58 | 81.9% | 1 (1.7%) | 35/188 (18.6%) | 1.28 | 3.24 |
| S1_ALL_seed0_2N | test11 | 24 | 72.1% | 2 (8.3%) | 19/68 (27.9%) | 1.08 | 2.83 |

## Tests 2, 5, 6, 7 and the limits (D.7 / S.4)

| run | test 2 exact (>= 75.8 %) | test 5 right (>= 83.3 %) | test 6 WER (<= 23.3 %) | test 7 all (>= 69.3 %) | all limits kept | test 3 (other sentences) WER vs label |
|---|---|---|---|---|---|---|
| D1_ALL_seed0_8N (stage D) | 82.3% | 96.3% | 15.2% | 74.3% | | |
| S0_ALL_seed0_2N | 83.1% kept | 94.3% kept | 14.7% kept | 76.2% kept | True | 98.6% (222 clips) |
| S1_ALL_seed0_2N | 80.8% kept | 94.7% kept | 16.7% kept | 75.5% kept | True | 87.8% (222 clips) |

## S.4 reading of test 10 (S1 against S0)

- WER: S0 98.9%, S1 81.9%; lower in S1 by 17.0% -> **helps**
- signs found: S0 1.1%, S1 18.6%; higher in S1 by 17.6% -> **helps**
- S1 keeps all limits: True

## Example kinds drawn in training

| run | sent_real drawn | kinds |
|---|---|---|
| S0_ALL_seed0_2N | 0 | {"piece_mix": 221641, "piece_seq": 221549, "written+strong": 79283, "written": 79689, "real_plus": 44298, "random": 26189, "real": 88804, "single": 26586, "random+strong": 25840, "real_pair": 44611, "single+strong": 26566} |
| S1_ALL_seed0_2N | 88350 | {"piece_mix": 221603, "piece_seq": 221507, "sent_real+strong": 44141, "written": 35311, "real_plus": 44290, "written+strong": 35454, "random": 26190, "real": 88781, "sent_real": 44209, "single": 26579, "random+strong": 25830, "real_pair": 44602, "single+strong": 26559} |
