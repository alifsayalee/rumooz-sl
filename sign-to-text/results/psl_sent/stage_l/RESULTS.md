# Stage L: five ideas from the papers on PakSign (PSL_SENTENCE_PLAN.md, Addendum 29.4): results

Made by scripts/psl_sent/l_score_runs.py from `results\kaggle_alifsayali_rumooz-psl-sent-l\psl_sent_l_runs` (52 of 57 runs done, 3000 steps), the stage-K results `D:\rumooz\sign-to-text\results\psl_sent\stage_k\results.json` and the K0 base-line scores `D:\rumooz\sign-to-text\results\psl_sent\stage_l\k0_base_scores`. Top-1 in percent of the test clips.

**Missing runs (5); the readings that need them are withheld:** L2_K0_S_P1_3000, L2_K0_S_P2_3000, L2_K0_S_P3_3000, L2_K0_S_P4_3000, L2_K0_S_P5_3000

## L1 no variation, L2 smoothing and speed, L3 gap filling (protocol S)

Reading (29.4): mean of the five signers minus the stage-K base line of the same arm; >= +3 helps, <= -3 hurts, between: no difference.

| test | arm | P1 | P2 | P3 | P4 | P5 | mean | base line (stage K) | difference | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | K0 | 63.85 | 56.76 | 71.54 | 61.73 | 61.87 | 63.15 | 64.49 | -1.34 | no difference |
| L1 | K1 | 75.77 | 75.29 | 80.38 | 68.31 | 74.32 | 74.82 | 78.25 | -3.43 | hurts |
| L2 | K0 | - | - | - | - | - | - | 64.49 | - | withheld |
| L3 | K0 | 70.38 | 71.04 | 76.15 | 60.49 | 67.32 | 69.08 | 64.49 | 4.59 | helps |
| L3 | K1 | 83.85 | 77.22 | 86.54 | 74.07 | 82.49 | 80.83 | 78.25 | 2.58 | no difference |

Stage-K base line per signer: K0 P1 63.85, P2 69.88, P3 70.00, P4 58.02, P5 60.70; K1 P1 84.23, P2 76.06, P3 84.23, P4 72.02, P5 74.71

## L4 voting over groups of points (arm K0, protocol S)

Votes: the 52 one-sign log-scores per clip added, the best sign taken. groups = G1 (right hand + body) + G2 (left hand + body) + G3 (both hands, no body) + base line; seeds = three K0 models on all points (seeds + 100, + 200, + 300) + base line. Reading (29.4): groups - seeds >= +2 groups above seeds, <= -2 groups below seeds, between: no difference.

| fold | base line | G1 | G2 | G3 | S100 | S200 | S300 | groups vote | seeds vote |
|---|---|---|---|---|---|---|---|---|---|
| P1 | 63.85 | 71.92 | 39.62 | 62.69 | 67.31 | 66.92 | 66.54 | 71.54 | 69.23 |
| P2 | 69.88 | 71.43 | 55.21 | 69.11 | 71.81 | 70.27 | 68.34 | 78.76 | 71.81 |
| P3 | 70.00 | 75.00 | 61.54 | 68.46 | 71.92 | 73.85 | 71.15 | 78.46 | 74.23 |
| P4 | 58.02 | 67.90 | 40.33 | 57.20 | 64.61 | 59.26 | 62.14 | 66.67 | 65.84 |
| P5 | 60.70 | 66.15 | 46.69 | 60.70 | 59.92 | 65.76 | 62.26 | 71.98 | 64.59 |
| mean | 64.49 | 70.48 | 48.68 | 63.63 | 67.12 | 67.21 | 66.09 | 73.48 | 69.14 |

Base line mean from the score files 64.49; stage K's own K0 protocol-S mean 64.49.
groups - seeds: 4.34 points: groups above seeds.

## L5 unknown signs (arm K1, random split 0)

**L5a** (trained on 42 signs B + O; test: 206 known clips, 50 clips of the 10 unknown signs U)

- top-1 on the known clips: 97.57 % (201 of 206)

| score | area under the ROC curve (known vs unknown) | threshold | known kept | unknown rejected |
|---|---|---|---|---|
| top one-sign score | 0.9451 | -0.0229 | 95.15 % | 74.00 % |
| top score / frames | 0.9429 | -0.0004 | 95.15 % | 72.00 % |

Threshold: the known clips' 95 % point (the ceil(0.95 n)-th highest known score); a clip is accepted when its score is at or above it.

**L5b** (trained on the 32 signs B plus one output OTHER = the 10 signs O; 33 outputs)

| test group | clips | answered OTHER |
|---|---|---|
| B (known, own output) | 157 | 0.64 % (1) |
| O (other, seen as one class) | 49 | 95.92 % (47) |
| U (unknown, never seen) | 50 | 32.00 % (16) |

- top-1 on B: 96.18 % (151 of 157)

Sign sets (numpy default_rng(20261205)): U = afraid, autumn, brother, calm, cold, complete, early, future, happy, night; O = appreciate, ask, baby, come, fail, knock, pass, say, scissors, see; B = the other 32.
