# Stage K, the PakSign baseline: results (PSL_SENTENCE_PLAN.md, Addendum 20.2)

Made by scripts/psl_sent/k_score_runs.py from the run folders in `results\kaggle_alifsayali_rumooz-psl-sent-k\psl_sent_k_runs`. Accuracies in percent of the test clips. top-1 / top-5: the signs whose one-sign label has the highest CTC score; exact: the plain best-path reading is exactly the sign.

## Choosing the length (protocol V: R0's training part minus its validation quarter, tested on the quarter)

| arm | steps | validation top-1 | top-5 | exact | n |
|---|---|---|---|---|---|
| K0 | 1500 | 81.25 | 98.44 | 78.12 | 256 |
| K0 | 3000 | 86.33 | 98.83 | 84.77 | 256 |
| K0 | 6000 | 84.77 | 98.44 | 80.47 | 256 |
| K1 | 1500 | 96.09 | 99.61 | 96.09 | 256 |
| K1 | 3000 | 96.88 | 100.00 | 96.88 | 256 |
| K1 | 6000 | 96.09 | 99.61 | 96.09 | 256 |

Chosen lengths (best validation top-1, a tie goes to the shorter): K0 3000, K1 3000

## Protocol R (5 random 80:20 splits, drawn within every sign)

| arm | steps | seed 0 top-1 | seed 1 top-1 | seed 2 top-1 | seed 3 top-1 | seed 4 top-1 | top-1 mean | top-1 SD | exact mean | exact SD | top-5 mean | top-5 SD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K0 | 3000 | 87.89 | 91.80 | 89.45 | 88.67 | 89.84 | 89.53 | 1.47 | 88.28 | 2.07 | 99.22 | 0.62 |
| K1 | 3000 | 97.27 | 98.05 | 97.27 | 97.27 | 99.22 | 97.81 | 0.86 | 97.73 | 0.93 | 99.77 | 0.35 |

SD = sample standard deviation (n - 1) over the 5 seeds.

## Protocol S (leave one signer out)

| arm | steps | P1 top-1 | P2 top-1 | P3 top-1 | P4 top-1 | P5 top-1 | top-1 mean | exact mean | top-5 mean |
|---|---|---|---|---|---|---|---|---|---|
| K0 | 3000 | 63.85 | 69.88 | 70.00 | 58.02 | 60.70 | 64.49 | 63.86 | 92.23 |
| K1 | 3000 | 84.23 | 76.06 | 84.23 | 72.02 | 74.71 | 78.25 | 78.25 | 95.17 |

| arm | P1 exact | P2 exact | P3 exact | P4 exact | P5 exact | P1 top-5 | P2 top-5 | P3 top-5 | P4 top-5 | P5 top-5 | P1 n | P2 n | P3 n | P4 n | P5 n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K0 | 63.08 | 69.88 | 70.00 | 56.79 | 59.53 | 90.38 | 91.89 | 95.00 | 89.71 | 94.16 | 260 | 259 | 260 | 243 | 257 |
| K1 | 84.23 | 76.06 | 84.23 | 72.02 | 74.71 | 98.85 | 94.21 | 98.46 | 90.53 | 93.77 | 260 | 259 | 260 | 243 | 257 |

## The reading rule of 20.2 (applied mechanically)

Paper: 90.49 +- 0.72. On protocol R: "above" = our mean - our SD > 91.21; "at Ma'am's level" = our mean >= 89.77; below 89.77 = "not reached". K1 against K0: a gap below 2 points is not read as a difference. Protocol S is reported, not judged.

| arm | R top-1 mean | R top-1 SD | mean - SD | reading |
|---|---|---|---|---|
| K0 | 89.53 | 1.47 | 88.06 | not reached |
| K1 | 97.81 | 0.86 | 96.96 | above |

K1 - K0 on R (top-1 means): 8.28 points: K1 above K0.
