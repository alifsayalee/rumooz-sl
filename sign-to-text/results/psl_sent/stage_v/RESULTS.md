# Stage V: gap filling and voting on the word models (PSL_SENTENCE_PLAN.md, Addendum 35): results

Made by scripts/psl_sent/v_score_runs.py from `results\kaggle_alifsayali_rumooz-psl-sent-v\psl_sent_v_runs` (77 of 77 stage-V runs done, 3000 steps) and the base lines: stage W `D:\rumooz\sign-to-text\results\kaggle_alifsayali_rumooz-psl-sent-w\psl_sent_w_runs`, the K1 scores `D:\rumooz\sign-to-text\results\psl_sent\stage_v\k1_base_scores`, stage L `D:\rumooz\sign-to-text\results\kaggle_alifsayali_rumooz-psl-sent-l\psl_sent_l_runs` (3000 steps). Top-1 in percent of the test clips (correct / clips).

Readings (V.3, fixed before the runs): F - base, each vote - base, filled groups - groups vote, filled groups - F: >= +3 points helps, <= -3 hurts, between no difference; groups vote - seeds vote: >= +2 the groups add something beyond voting, <= -2 groups below seeds, between no difference. Means are plain means of the per-run percentages. Turned right = base line wrong and vote right; turned wrong = base line right and vote wrong (summed over the runs).

## W34, 26 training signers (order 0)

### Single models

| model | o0 | mean |
|---|---|---|
| base line | 93.08 (794/853) | 93.08 |
| B | 93.32 (796/853) | 93.32 |
| F | 92.85 (792/853) | 92.85 |
| G1 | 94.37 (805/853) | 94.37 |
| G2 | 71.98 (614/853) | 71.98 |
| G3 | 91.91 (784/853) | 91.91 |
| S100 | 87.57 (747/853) | 87.57 |
| S200 | 92.97 (793/853) | 92.97 |
| S300 | 93.55 (798/853) | 93.55 |
| FG1 | 94.37 (805/853) | 94.37 |
| FG2 | 72.45 (618/853) | 72.45 |
| FG3 | 90.62 (773/853) | 90.62 |

### Votes

| vote | o0 | mean | turned right | turned wrong |
|---|---|---|---|---|
| seeds vote (base + S100 + S200 + S300) | 93.90 (801/853) | 93.90 | 14 | 7 |
| groups vote (base + G1 + G2 + G3) | 95.90 (818/853) | 95.90 | 28 | 4 |
| filled groups vote (F + FG1 + FG2 + FG3) | 95.43 (814/853) | 95.43 | 24 | 4 |
| seeds vote with B (B + S100 + S200 + S300) | 93.90 (801/853) | 93.90 | 12 | 7 |
| groups vote with B (B + G1 + G2 + G3) | 95.90 (818/853) | 95.90 | 26 | 4 |

### Readings

| comparison | difference (points) | reading |
|---|---|---|
| filling F minus base | -0.23 | no difference |
| seeds vote minus base | 0.82 | no difference |
| groups vote minus base | 2.81 | no difference |
| filled groups vote minus base | 2.34 | no difference |
| groups vote minus seeds vote | 1.99 | no difference |
| filled groups minus groups vote | -0.47 | no difference |
| filled groups minus F | 2.58 | no difference |

**B (the repeat of the stage-W run, with a model file):** 93.32 (796/853); stage W reported 93.08 % (794/853); the stage-W run read here 93.08 (794/853); B - stage W: 0.23 points (no mark). The votes with B in place of the stage-W run are in the votes table (their turned counts are against B).

## W34, 8 training signers (orders 0, 1, 2)

### Single models

| model | o0 | o1 | o2 | mean |
|---|---|---|---|---|
| base line | 82.42 (703/853) | 88.51 (755/853) | 86.75 (740/853) | 85.89 |
| F | 80.66 (688/853) | 88.63 (756/853) | 83.82 (715/853) | 84.37 |
| G1 | 81.83 (698/853) | 88.63 (756/853) | 87.22 (744/853) | 85.89 |
| G2 | 57.09 (487/853) | 63.42 (541/853) | 62.13 (530/853) | 60.88 |
| G3 | 82.65 (705/853) | 85.81 (732/853) | 84.29 (719/853) | 84.25 |
| S100 | 75.62 (645/853) | 88.75 (757/853) | 86.05 (734/853) | 83.47 |
| S200 | 83.59 (713/853) | 88.98 (759/853) | 85.93 (733/853) | 86.17 |
| S300 | 82.88 (707/853) | 89.33 (762/853) | 85.23 (727/853) | 85.81 |

### Votes

| vote | o0 | o1 | o2 | mean | turned right | turned wrong |
|---|---|---|---|---|---|---|
| seeds vote (base + S100 + S200 + S300) | 83.70 (714/853) | 90.50 (772/853) | 87.22 (744/853) | 87.14 | 78 | 46 |
| groups vote (base + G1 + G2 + G3) | 86.52 (738/853) | 91.68 (782/853) | 90.74 (774/853) | 89.64 | 127 | 31 |

### Readings

| comparison | difference (points) | reading |
|---|---|---|
| filling F minus base | -1.52 | no difference |
| seeds vote minus base | 1.25 | no difference |
| groups vote minus base | 3.75 | helps |
| groups vote minus seeds vote | 2.50 | the groups add something beyond voting |

## PakSign from the PSL model (K1, protocol S)

### Single models

| model | P1 | P2 | P3 | P4 | P5 | mean |
|---|---|---|---|---|---|---|
| base line | 84.23 (219/260) | 76.06 (197/259) | 84.23 (219/260) | 72.02 (175/243) | 74.71 (192/257) | 78.25 |
| F (stage L, L3_K1) | 83.85 (218/260) | 77.22 (200/259) | 86.54 (225/260) | 74.07 (180/243) | 82.49 (212/257) | 80.83 |
| G1 | 84.62 (220/260) | 78.38 (203/259) | 88.46 (230/260) | 64.20 (156/243) | 85.21 (219/257) | 80.17 |
| G2 | 59.62 (155/260) | 63.32 (164/259) | 59.23 (154/260) | 43.62 (106/243) | 59.92 (154/257) | 57.14 |
| G3 | 75.00 (195/260) | 67.57 (175/259) | 76.54 (199/260) | 63.37 (154/243) | 68.87 (177/257) | 70.27 |
| S100 | 81.15 (211/260) | 78.76 (204/259) | 83.46 (217/260) | 66.67 (162/243) | 79.38 (204/257) | 77.88 |
| S200 | 80.00 (208/260) | 75.29 (195/259) | 84.23 (219/260) | 72.02 (175/243) | 75.10 (193/257) | 77.33 |
| S300 | 82.69 (215/260) | 77.61 (201/259) | 80.77 (210/260) | 74.90 (182/243) | 77.43 (199/257) | 78.68 |
| FG1 | 85.38 (222/260) | 78.38 (203/259) | 88.85 (231/260) | 74.90 (182/243) | 85.21 (219/257) | 82.54 |
| FG2 | 59.62 (155/260) | 63.71 (165/259) | 67.69 (176/260) | 41.98 (102/243) | 60.70 (156/257) | 58.74 |
| FG3 | 78.08 (203/260) | 69.50 (180/259) | 79.23 (206/260) | 62.96 (153/243) | 63.04 (162/257) | 70.56 |

### Votes

| vote | P1 | P2 | P3 | P4 | P5 | mean | turned right | turned wrong |
|---|---|---|---|---|---|---|---|---|
| seeds vote (base + S100 + S200 + S300) | 83.85 (218/260) | 79.92 (207/259) | 83.85 (218/260) | 74.07 (180/243) | 78.60 (202/257) | 80.06 | 50 | 27 |
| groups vote (base + G1 + G2 + G3) | 86.54 (225/260) | 79.92 (207/259) | 87.69 (228/260) | 76.54 (186/243) | 84.44 (217/257) | 83.03 | 77 | 16 |
| filled groups vote (F + FG1 + FG2 + FG3) | 87.69 (228/260) | 81.08 (210/259) | 90.77 (236/260) | 77.78 (189/243) | 85.60 (220/257) | 84.58 | 105 | 24 |

### Readings

| comparison | difference (points) | reading |
|---|---|---|
| filling F minus base | 2.58 | no difference |
| seeds vote minus base | 1.81 | no difference |
| groups vote minus base | 4.78 | helps |
| filled groups vote minus base | 6.34 | helps |
| groups vote minus seeds vote | 2.97 | the groups add something beyond voting |
| filled groups minus groups vote | 1.56 | no difference |
| filled groups minus F | 3.75 | helps |
