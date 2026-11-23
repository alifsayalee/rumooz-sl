# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\real1`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `D:\rumooz\results\kaggle_alifsayali_rumooz-st-ft\results\st_grid`): **reproduction exact**

- ctrl__shots-2__seed-0: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- ctrl__shots-2__seed-1: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- ctrl__shots-2__seed-2: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- ctrl__shots-2__seed-3: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- ctrl__shots-2__seed-4: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- ctrl__shots-2__seed-5: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- dup__shots-2__seed-0: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- dup__shots-2__seed-1: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- dup__shots-2__seed-2: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- dup__shots-2__seed-3: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- dup__shots-2__seed-4: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- dup__shots-2__seed-5: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- pair__shots-0__seed-0: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- pair__shots-0__seed-1: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- pair__shots-0__seed-2: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- pair__shots-0__seed-3: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- pair__shots-0__seed-4: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- pair__shots-0__seed-5: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)

# Stage 1: person205 as a TEST signer (the grid's ctrl runs, never trained on person205)

## Q1 (primary): the extractor alone, delta = RR(Tasks points) - RR(legacy points), same clips

- delta = **-0.0052** (SE 0.0131 = sqrt(boot 0.0109^2 + seed 0.000314 / 6); threshold 1.645 SE = 0.0215; reliably detected: 0.0325)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0417 | 0.0126 | 0.000234 | 0.0141 | 0.0231 | -0.028, -0.033, -0.030, -0.068, -0.050, -0.040 |
| hassan | +0.0313 | 0.0206 | 0.000881 | 0.0239 | 0.0394 | +0.068, +0.012, +0.051, +0.051, -0.009, +0.014 |
| **summary** | -0.0052 | 0.0109 | 0.000314 | 0.0131 | 0.0215 | +0.020, -0.010, +0.011, -0.008, -0.030, -0.013 |

**Q1: no clear extractor effect** (not "no effect": the smallest effect this test reliably detects is 0.0325 RR)

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.3460 | [0.2801, 0.4144] | 0.2567 | 0.4250 | 0.3877 |
| p205_cut | Tasks (maintainer), cut | 0.2873 | [0.2307, 0.3462] | 0.1967 | 0.3667 | 0.2971 |
| hfad_t | Tasks (ours) | 0.4877 | [0.4103, 0.5658] | 0.3983 | 0.5800 | 0.6076 |
| hfad | legacy | 0.5294 | [0.4453, 0.6134] | 0.4500 | 0.6083 | 0.6597 |
| hassan_t | Tasks (ours) | 0.4853 | [0.3810, 0.5916] | 0.3618 | 0.6057 | 0.6204 |
| hassan | legacy | 0.4539 | [0.3318, 0.5800] | 0.3415 | 0.5691 | 0.6111 |
| paksign | PakSign authors' Holistic | 0.2901 | [0.1036, 0.5125] | 0.2004 | 0.3812 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | -0.1417 | 0.0222 |
| extractor (hfad_t - hfad) | -0.0417 | 0.0141 |
| rest frames (p205_cut - p205) | -0.0587 | 0.0096 |

No rule is attached to Q2. If Stage 0 finds person205 is HFAD-old's signer or a dictionary signer, p205 reads as "new recording", not "unseen signer" (plan §3).

## Hand presence per test set (share of frames with the hand found; frozen test files, no model)

| test set | clips | frames | left: all / rest / raised | right: all / rest / raised |
|---|---|---|---|---|
| hfad | 100 | 1 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| hassan | 41 | 1 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| paksign | 273 | 1 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| hfad_t | 100 | 1 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| hassan_t | 41 | 1 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| p205 | 100 | 1 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |
| p205_cut | 100 | 1 | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 |

## Per word on p205 (rank of the true word among 100, median over seeds)

| word | median rank | mean RR | same-sign flag | hands |
|---|---|---|---|---|
| year | 1.0 | 0.917 | different | two |
| desk | 1.0 | 1.000 | same | two |
| black | 1.0 | 0.917 | same | one |
| grey | 1.0 | 0.917 | same | one |
| mother | 1.0 | 0.833 | same | one |
| 10 | 1.0 | 1.000 | same | one |
| Cartoon | 1.0 | 0.875 | same | two |
| give | 1.0 | 0.917 | same | one |
| help | 1.0 | 1.000 | same | two |
| make | 1.0 | 1.000 | same | two |
| difficult | 1.0 | 0.917 | same | one |
| name | 1.0 | 1.000 | same | one |
| One | 1.0 | 1.000 | variant | one |
| eight | 1.0 | 0.917 | variant | one |
| crow | 1.0 | 0.917 | same | two |
| five | 1.0 | 0.774 | variant | one |
| nine | 1.0 | 0.736 | variant | one |
| seven | 1.0 | 0.889 | same | one |
| Good | 1.0 | 0.774 | same | one |
| Week | 1.0 | 1.000 | variant | one |
| Friday | 1.5 | 0.660 | same | two |
| book | 1.5 | 0.700 | variant | two |
| fail | 1.5 | 0.660 | same | one |
| brother | 1.5 | 0.612 | same | one |
| people | 1.5 | 0.722 | same | two |
| sister | 1.5 | 0.623 | same | one |
| wife | 1.5 | 0.608 | same | two |
| examination | 2.0 | 0.639 | same | two |
| walk | 2.0 | 0.576 | different | one |
| Tomorrow | 2.0 | 0.520 | variant | one |
| teacher | 2.5 | 0.433 | same | one |
| month | 3.0 | 0.496 | same | one |
| Four | 3.0 | 0.384 | variant | one |
| boy | 3.5 | 0.394 | variant | one |
| husband | 3.5 | 0.387 | same | two |
| cow | 3.5 | 0.385 | variant | one |
| student | 3.5 | 0.473 | same | two |
| girl | 4.0 | 0.368 | variant | one |
| elephant | 4.0 | 0.489 | same | one |
| classroom | 4.5 | 0.437 | variant | two |
| Urdu | 4.5 | 0.355 | variant | one |
| daughter | 5.0 | 0.371 | variant | two |
| new | 6.0 | 0.325 | same | two |
| pink | 6.5 | 0.181 | same | one |
| our | 7.5 | 0.186 | variant | one |
| work | 7.5 | 0.173 | same | one |
| minute | 8.0 | 0.281 | same | two |
| library | 9.0 | 0.258 | variant | one |
| House | 9.0 | 0.155 | variant | two |
| See | 9.5 | 0.109 | same | one |
| dog | 10.0 | 0.172 | variant | two |
| beautiful | 10.0 | 0.263 | same | one |
| when? | 11.5 | 0.245 | same | one |
| school | 12.0 | 0.137 | variant | one |
| son | 12.0 | 0.101 | variant | one |
| blue | 12.5 | 0.142 | same | one |
| day | 13.0 | 0.089 | same | two |
| red | 13.0 | 0.171 | same | one |
| Airplane | 13.0 | 0.125 | variant | one |
| welcome | 13.5 | 0.134 | variant | two |
| today | 14.5 | 0.144 | same | one |
| notebook | 17.5 | 0.073 | same | one |
| what? | 18.5 | 0.066 | variant | one |
| who? | 22.5 | 0.202 | same | one |
| university | 23.0 | 0.079 | same | two |
| morning | 29.0 | 0.045 | variant | one |
| principal | 29.5 | 0.060 | variant | two |
| timetable | 31.0 | 0.042 | variant | one |
| Garden | 31.5 | 0.091 | same | one |
| doctor | 32.5 | 0.135 | variant | one |
| TRUE | 33.0 | 0.035 | variant | one |
| night | 33.5 | 0.040 | variant | two |
| busy | 36.5 | 0.052 | variant | two |
| evening | 37.5 | 0.038 | same | one |
| here | 38.0 | 0.042 | variant | one |
| first | 38.5 | 0.029 | variant | one |
| all | 39.5 | 0.030 | variant | two |
| Now | 40.0 | 0.030 | variant | one |
| pen | 41.5 | 0.027 | variant | one |
| we | 41.5 | 0.046 | same | one |
| Six | 44.0 | 0.021 | variant | one |
| Start | 44.0 | 0.027 | variant | two |
| sharpener | 48.0 | 0.044 | same | two |
| pencil | 49.0 | 0.029 | variant | one |
| wait | 49.5 | 0.020 | variant | two |
| calculator | 50.5 | 0.021 | variant | two |
| yellow | 51.0 | 0.024 | same | one |
| white | 51.5 | 0.020 | variant | one |
| mine | 57.0 | 0.020 | different | one |
| science | 58.0 | 0.018 | variant | one |
| come | 59.0 | 0.017 | variant | one |
| you | 59.5 | 0.033 | same | one |
| Peacock | 65.0 | 0.019 | variant | two |
| wrong | 65.5 | 0.042 | different | two |
| go | 68.5 | 0.017 | variant | two |
| how? | 70.5 | 0.016 | different | two |
| brown | 72.0 | 0.021 | variant | two |
| easy | 81.5 | 0.018 | variant | one |
| english | 81.5 | 0.019 | variant | one |
| do | 85.5 | 0.014 | variant | one |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.3720 | 0.3877 | 0.5294 | 0.4500 | 0.6083 | 0.6597 | 0.4539 | 0.3415 | 0.5691 | 0.6111 | 0.2901 | 0.2004 | 0.3812 | 0.3802 | 0.4877 | 0.3983 | 0.5800 | 0.6076 | 0.4853 | 0.3618 | 0.6057 | 0.6204 | 0.3460 | 0.2567 | 0.4250 | 0.3877 | 0.2873 | 0.1967 | 0.3667 | 0.2971 |
| dup | 0.3915 | 0.3865 | 0.5387 | 0.4683 | 0.6033 | 0.6910 | 0.4834 | 0.3821 | 0.5691 | 0.7037 | 0.2996 | 0.2053 | 0.3929 | 0.3921 | 0.4966 | 0.4100 | 0.5833 | 0.6215 | 0.4734 | 0.3496 | 0.6016 | 0.5926 | 0.3476 | 0.2550 | 0.4267 | 0.4022 | 0.2929 | 0.2033 | 0.3700 | 0.3188 |
| rep | 0.3720 | 0.3738 | 0.5294 | 0.4500 | 0.6083 | 0.6597 | 0.4539 | 0.3415 | 0.5691 | 0.6111 | 0.2901 | 0.2004 | 0.3812 | 0.3802 | 0.4869 | 0.3983 | 0.5800 | 0.6007 | 0.4576 | 0.3333 | 0.5935 | 0.5926 | - | - | - | - | - | - | - | - |
| pair | 0.3622 | 0.3686 | 0.5301 | 0.4550 | 0.6000 | 0.6771 | 0.4475 | 0.3333 | 0.5488 | 0.6204 | 0.2768 | 0.1865 | 0.3638 | 0.3737 | 0.4739 | 0.3800 | 0.5650 | 0.5764 | 0.4604 | 0.3374 | 0.5935 | 0.5648 | 0.3474 | 0.2617 | 0.4117 | 0.3841 | 0.2944 | 0.2117 | 0.3700 | 0.3152 |
| pair_t | 0.3622 | 0.3722 | 0.5301 | 0.4550 | 0.6000 | 0.6771 | 0.4475 | 0.3333 | 0.5488 | 0.6204 | 0.2768 | 0.1865 | 0.3638 | 0.3737 | 0.4856 | 0.4017 | 0.5717 | 0.6111 | 0.4675 | 0.3496 | 0.5976 | 0.5926 | 0.3325 | 0.2400 | 0.4200 | 0.3696 | 0.2809 | 0.1900 | 0.3617 | 0.2971 |
| dup_t | 0.3464 | 0.3553 | 0.5879 | 0.5083 | 0.6617 | 0.6875 | 0.4830 | 0.3943 | 0.5691 | 0.7037 | 0.2098 | 0.1341 | 0.2665 | 0.3489 | 0.5384 | 0.4367 | 0.6617 | 0.6181 | 0.5008 | 0.3943 | 0.6341 | 0.6852 | 0.3678 | 0.2517 | 0.4933 | 0.3370 | 0.3010 | 0.1883 | 0.4083 | 0.2500 |
| rep_t | 0.3594 | 0.3666 | 0.5938 | 0.5083 | 0.6850 | 0.7083 | 0.4872 | 0.3902 | 0.5691 | 0.7222 | 0.2317 | 0.1531 | 0.2867 | 0.3780 | 0.5626 | 0.4700 | 0.6600 | 0.6597 | 0.5015 | 0.3943 | 0.6179 | 0.7037 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 3707 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **-0.0195** (SE 0.0133 = sqrt(boot 0.0103^2 + seed max(0.000391, 0.00042) / 6); threshold 1.645 SE = 0.0219; reliably detected: 0.0331)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | -0.0295 | 0.0147 | 0.000867 | 0.0190 | 0.0313 | +0.004, -0.004, -0.054, -0.030, -0.020, -0.072 |
| paksign | -0.0095 | 0.0143 | 0.001011 | 0.0193 | 0.0317 | -0.034, +0.011, +0.025, -0.058, +0.013, -0.014 |
| **summary** | -0.0195 | 0.0103 | 0.000391 | 0.0133 | 0.0219 | -0.015, +0.003, -0.015, -0.044, -0.004, -0.043 |

- hfad (same dictionary as the added signer; no part in any rule): d_t -0.0093, SE_t 0.0073

**Q3: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **+0.0113** (SE 0.0165 = sqrt(boot 0.0120^2 + seed max(0.000772, 0.000522) / 6); threshold 1.645 SE = 0.0271; reliably detected: 0.0411)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | +0.0007 | 0.0173 | 0.002127 | 0.0256 | 0.0421 | -0.010, +0.050, +0.067, -0.033, -0.036, -0.035 |
| paksign | +0.0219 | 0.0154 | 0.000634 | 0.0185 | 0.0305 | +0.025, +0.017, +0.033, +0.063, +0.006, -0.011 |
| **summary** | +0.0113 | 0.0120 | 0.000772 | 0.0165 | 0.0271 | +0.008, +0.033, +0.050, +0.015, -0.015, -0.023 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t +0.0242, SE_t 0.0131

**Q5: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0000 | 0.0073 | 0.0121 |
| hassan | +0.0000 | 0.0107 | 0.0177 |
| paksign | +0.0000 | 0.0148 | 0.0244 |
| hfad_t | +0.0117 | 0.0109 | 0.0180 |
| hassan_t | +0.0072 | 0.0237 | 0.0389 |
| p205 | -0.0149 | 0.0162 | 0.0267 |
| p205_cut | -0.0135 | 0.0120 | 0.0197 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f +0.0013 (SE 0.0070, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0000 (SE 0.0083, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = UNCLEAR; Q5 = UNCLEAR (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.0000 (harm below -0.0207)
- paksign all-words top-1, rep - ctrl: +0.0000 (harm below -0.0225)
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **+0.0000** (SE 0.0098 = sqrt(boot 0.0000^2 + seed max(0.000581, 0.00042) / 6); threshold 1.645 SE = 0.0162; reliably detected: 0.0245)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0000 | 0.0000 | 0.000841 | 0.0118 | 0.0195 | +0.024, -0.023, -0.013, +0.004, +0.042, -0.034 |
| paksign | +0.0000 | 0.0000 | 0.000725 | 0.0110 | 0.0181 | +0.035, +0.002, -0.001, -0.043, +0.020, -0.012 |
| **summary** | +0.0000 | 0.0000 | 0.000581 | 0.0098 | 0.0162 | +0.029, -0.011, -0.007, -0.020, +0.031, -0.023 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | -0.0295 | +0.0007 |
| P1 | -0.0257 | +0.0388 |
| P2 | -0.0071 | +0.0325 |
| P3 | +0.0037 | +0.0119 |
| P4 | -0.0153 | +0.0122 |
| P5 | -0.0031 | +0.0142 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.107 | 0.142 | 0.269 | 0.117 | 0.118 | 0.115 | 0.108 |
| dup | 0.107 | 0.142 | 0.294 | 0.127 | 0.130 | 0.110 | 0.102 |
| rep | 0.107 | 0.142 | 0.269 | 0.112 | 0.130 | - | - |
| pair | 0.107 | 0.171 | 0.273 | 0.110 | 0.150 | 0.105 | 0.105 |
| pair_t | 0.107 | 0.171 | 0.273 | 0.125 | 0.126 | 0.085 | 0.098 |
| dup_t | 0.122 | 0.065 | 0.165 | 0.117 | 0.093 | 0.123 | 0.133 |
| rep_t | 0.107 | 0.098 | 0.187 | 0.110 | 0.122 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | 0.0833 | - | - | 0.0833 |
| different | rep_t - dup_t | 5 | - | 0.0333 | - | 0.0333 |
| same | rep - dup | 46 | -0.0318 | - | -0.0082 | -0.0200 |
| same | rep_t - dup_t | 46 | - | -0.0046 | 0.0121 | 0.0037 |
| variant | rep - dup | 49 | -0.0328 | - | -0.0110 | -0.0219 |
| variant | rep_t - dup_t | 49 | - | 0.0048 | 0.0337 | 0.0192 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | -0.0439 | - | -0.0028 | -0.0234 |
| one | rep_t - dup_t | 65 | - | -0.0121 | 0.0268 | 0.0074 |
| two | rep - dup | 35 | 0.0053 | - | -0.0395 | -0.0171 |
| two | rep_t - dup_t | 35 | - | 0.0315 | -0.0001 | 0.0157 |
