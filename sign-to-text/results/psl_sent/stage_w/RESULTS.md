# Stage W: results (PSL_SENTENCE_PLAN.md, Addendum 31)

Made by scripts/psl_sent/w_score_runs.py from the run folders in `results\kaggle_alifsayali_rumooz-psl-sent-w\psl_sent_w_runs` (3000 steps). Accuracies in percent of the test clips; top-1 = the output whose one-sign label has the highest CTC score.

## W.1 The signer curve (853 clips of the 8 test signers, 79 words; 81 outputs)

Read as a description; no pass mark.

### arm scratch: top-1 against n

| n | order 0 | order 1 | order 2 | mean | min | max |
|---|---|---|---|---|---|---|
| 1 | 25.91 | 26.03 | 44.31 | 32.08 | 25.91 | 44.31 |
| 2 | 53.22 | 28.49 | 54.16 | 45.29 | 28.49 | 54.16 |
| 4 | 58.73 | 65.18 | 68.82 | 64.24 | 58.73 | 68.82 |
| 8 | 70.22 | 70.81 | 75.03 | 72.02 | 70.22 | 75.03 |
| 16 | 74.56 | - | - | - | - | - |
| 26 | 82.65 | - | - | - | - | - |

Top-1 against the number of the run's training signers who signed that word, pooled over the 14 runs:

| signers of the word | clips | correct | top-1 |
|---|---|---|---|
| 0 | 2188 | 0 | 0.00 |
| 1 | 3882 | 2466 | 63.52 |
| 2 | 1244 | 866 | 69.61 |
| 3-4 | 2790 | 2027 | 72.65 |
| 5-8 | 987 | 750 | 75.99 |
| 9+ | 851 | 699 | 82.14 |

Top-1 against the number of the run's training signers who signed that word, the n = 26 run alone:

| signers of the word | clips | correct | top-1 |
|---|---|---|---|
| 0 | 0 | 0 | - |
| 1 | 0 | 0 | - |
| 2 | 0 | 0 | - |
| 3-4 | 0 | 0 | - |
| 5-8 | 14 | 14 | 100.00 |
| 9+ | 839 | 691 | 82.36 |

### arm c1: top-1 against n

| n | order 0 | order 1 | order 2 | mean | min | max |
|---|---|---|---|---|---|---|
| 1 | 29.43 | 27.08 | 48.89 | 35.13 | 27.08 | 48.89 |
| 2 | 66.00 | 32.83 | 62.95 | 53.93 | 32.83 | 66.00 |
| 4 | 68.70 | 80.66 | 79.95 | 76.44 | 68.70 | 80.66 |
| 8 | 82.42 | 88.51 | 86.75 | 85.89 | 82.42 | 88.51 |
| 16 | 89.92 | - | - | - | - | - |
| 26 | 93.08 | - | - | - | - | - |

Top-1 against the number of the run's training signers who signed that word, pooled over the 14 runs:

| signers of the word | clips | correct | top-1 |
|---|---|---|---|
| 0 | 2188 | 0 | 0.00 |
| 1 | 3882 | 2873 | 74.01 |
| 2 | 1244 | 1037 | 83.36 |
| 3-4 | 2790 | 2402 | 86.09 |
| 5-8 | 987 | 889 | 90.07 |
| 9+ | 851 | 793 | 93.18 |

Top-1 against the number of the run's training signers who signed that word, the n = 26 run alone:

| signers of the word | clips | correct | top-1 |
|---|---|---|---|
| 0 | 0 | 0 | - |
| 1 | 0 | 0 | - |
| 2 | 0 | 0 | - |
| 3-4 | 0 | 0 | - |
| 5-8 | 14 | 13 | 92.86 |
| 9+ | 839 | 781 | 93.09 |

## W.2 PakSign, unseen signer, with the rest of our PSL word data (protocol S)

| run | P1 | P2 | P3 | P4 | P5 | mean |
|---|---|---|---|---|---|---|
| W.2 (K1 + other sources) | 83.46 (217/260) | 76.45 (198/259) | 83.08 (216/260) | 74.90 (182/243) | 80.54 (207/257) | 79.69 |
| stage K, K1 | 84.23 | 76.06 | 84.23 | 72.02 | 74.71 | 78.25 |

Top-5 mean: 95.46. Share of training examples from other sources per run: P1 0.443, P2 0.441, P3 0.441, P4 0.442, P5 0.440.

Difference (W.2 mean - K1 mean): 1.44 points. Rule of W.2: 3 points or more up = more PSL word data from other people helps a new signer. Reading: not shown to help: less than 3 points up (and less than 3 down).
