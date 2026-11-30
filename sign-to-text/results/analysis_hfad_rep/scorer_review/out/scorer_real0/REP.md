# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\real0`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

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

- delta = **-0.0584** (SE 0.0148 = sqrt(boot 0.0127^2 + seed 0.000348 / 6); threshold 1.645 SE = 0.0243; reliably detected: 0.0368)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0421 | 0.0131 | 0.000251 | 0.0146 | 0.0240 | -0.018, -0.034, -0.049, -0.066, -0.044, -0.042 |
| hassan | -0.0747 | 0.0212 | 0.001091 | 0.0251 | 0.0413 | -0.069, -0.030, -0.104, -0.049, -0.119, -0.077 |
| **summary** | -0.0584 | 0.0127 | 0.000348 | 0.0148 | 0.0243 | -0.044, -0.032, -0.076, -0.057, -0.081, -0.059 |

**Q1: the Tasks extractor costs accuracy**

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.2917 | [0.2324, 0.3541] | 0.2017 | 0.3617 | 0.3080 |
| p205_cut | Tasks (maintainer), cut | 0.2875 | [0.2298, 0.3476] | 0.2017 | 0.3717 | 0.3188 |
| hfad_t | Tasks (ours) | 0.4873 | [0.4100, 0.5646] | 0.3917 | 0.5783 | 0.6215 |
| hfad | legacy | 0.5294 | [0.4453, 0.6134] | 0.4500 | 0.6083 | 0.6597 |
| hassan_t | Tasks (ours) | 0.3793 | [0.2811, 0.4826] | 0.2642 | 0.5285 | 0.4722 |
| hassan | legacy | 0.4539 | [0.3318, 0.5800] | 0.3415 | 0.5691 | 0.6111 |
| paksign | PakSign authors' Holistic | 0.2901 | [0.1036, 0.5125] | 0.2004 | 0.3812 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | -0.1956 | 0.0234 |
| extractor (hfad_t - hfad) | -0.0421 | 0.0146 |
| rest frames (p205_cut - p205) | -0.0042 | 0.0062 |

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
| desk | 1.0 | 0.917 | same | two |
| black | 1.0 | 0.917 | same | one |
| grey | 1.0 | 0.854 | same | one |
| Cartoon | 1.0 | 0.767 | same | two |
| give | 1.0 | 0.917 | same | one |
| help | 1.0 | 1.000 | same | two |
| make | 1.0 | 0.867 | same | two |
| name | 1.0 | 1.000 | same | one |
| One | 1.0 | 1.000 | variant | one |
| eight | 1.0 | 0.889 | variant | one |
| crow | 1.0 | 0.889 | same | two |
| seven | 1.0 | 0.806 | same | one |
| Week | 1.0 | 0.917 | variant | one |
| book | 1.5 | 0.679 | variant | two |
| 10 | 1.5 | 0.694 | same | one |
| difficult | 1.5 | 0.694 | same | one |
| five | 1.5 | 0.722 | variant | one |
| nine | 1.5 | 0.646 | variant | one |
| Good | 1.5 | 0.700 | same | one |
| Friday | 2.0 | 0.572 | same | two |
| examination | 2.0 | 0.614 | same | two |
| mother | 2.0 | 0.589 | same | one |
| people | 2.0 | 0.644 | same | two |
| year | 2.5 | 0.456 | different | two |
| fail | 2.5 | 0.503 | same | one |
| brother | 2.5 | 0.518 | same | one |
| teacher | 3.0 | 0.372 | same | one |
| walk | 3.0 | 0.303 | different | one |
| Tomorrow | 3.0 | 0.477 | variant | one |
| husband | 4.0 | 0.332 | same | two |
| sister | 4.5 | 0.468 | same | one |
| student | 4.5 | 0.442 | same | two |
| month | 5.0 | 0.344 | same | one |
| boy | 5.0 | 0.334 | variant | one |
| wife | 5.5 | 0.335 | same | two |
| Urdu | 6.0 | 0.297 | variant | one |
| elephant | 6.5 | 0.419 | same | one |
| classroom | 7.0 | 0.395 | variant | two |
| Four | 7.0 | 0.438 | variant | one |
| cow | 7.5 | 0.124 | variant | one |
| pink | 8.0 | 0.121 | same | one |
| girl | 8.0 | 0.169 | variant | one |
| beautiful | 8.0 | 0.216 | same | one |
| dog | 9.0 | 0.166 | variant | two |
| library | 9.5 | 0.153 | variant | one |
| work | 10.0 | 0.148 | same | one |
| new | 10.0 | 0.150 | same | two |
| minute | 10.5 | 0.214 | same | two |
| daughter | 12.5 | 0.325 | variant | two |
| son | 12.5 | 0.066 | variant | one |
| House | 13.0 | 0.106 | variant | two |
| See | 13.0 | 0.083 | same | one |
| our | 14.0 | 0.117 | variant | one |
| red | 14.5 | 0.141 | same | one |
| blue | 15.5 | 0.096 | same | one |
| Airplane | 15.5 | 0.256 | variant | one |
| day | 19.5 | 0.059 | same | two |
| today | 19.5 | 0.062 | same | one |
| school | 23.0 | 0.091 | variant | one |
| when? | 24.5 | 0.204 | same | one |
| welcome | 27.0 | 0.104 | variant | two |
| principal | 29.5 | 0.057 | variant | two |
| university | 30.0 | 0.050 | same | two |
| what? | 30.5 | 0.040 | variant | one |
| notebook | 33.5 | 0.049 | same | one |
| night | 35.5 | 0.042 | variant | two |
| morning | 36.0 | 0.037 | variant | one |
| Garden | 37.0 | 0.077 | same | one |
| pen | 38.5 | 0.024 | variant | one |
| doctor | 39.0 | 0.072 | variant | one |
| timetable | 40.0 | 0.033 | variant | one |
| who? | 41.0 | 0.194 | same | one |
| busy | 42.5 | 0.043 | variant | two |
| here | 42.5 | 0.033 | variant | one |
| we | 43.0 | 0.033 | same | one |
| calculator | 44.5 | 0.022 | variant | two |
| evening | 45.5 | 0.020 | same | one |
| first | 45.5 | 0.023 | variant | one |
| all | 48.5 | 0.024 | variant | two |
| sharpener | 50.5 | 0.036 | same | two |
| TRUE | 52.0 | 0.026 | variant | one |
| wait | 54.0 | 0.019 | variant | two |
| Start | 56.5 | 0.020 | variant | two |
| pencil | 57.0 | 0.022 | variant | one |
| Now | 57.5 | 0.024 | variant | one |
| Six | 62.0 | 0.019 | variant | one |
| yellow | 64.5 | 0.019 | same | one |
| you | 65.5 | 0.017 | same | one |
| come | 68.0 | 0.016 | variant | one |
| wrong | 68.0 | 0.028 | different | two |
| Peacock | 68.0 | 0.017 | variant | two |
| science | 70.5 | 0.016 | variant | one |
| mine | 72.0 | 0.018 | different | one |
| go | 75.0 | 0.016 | variant | two |
| white | 75.5 | 0.014 | variant | one |
| brown | 77.0 | 0.015 | variant | two |
| easy | 80.5 | 0.019 | variant | one |
| english | 82.5 | 0.015 | variant | one |
| how? | 84.0 | 0.014 | different | two |
| do | 87.5 | 0.012 | variant | one |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.3720 | 0.3347 | 0.5294 | 0.4500 | 0.6083 | 0.6597 | 0.4539 | 0.3415 | 0.5691 | 0.6111 | 0.2901 | 0.2004 | 0.3812 | 0.3802 | 0.4873 | 0.3917 | 0.5783 | 0.6215 | 0.3793 | 0.2642 | 0.5285 | 0.4722 | 0.2917 | 0.2017 | 0.3617 | 0.3080 | 0.2875 | 0.2017 | 0.3717 | 0.3188 |
| dup | 0.3915 | 0.3520 | 0.5387 | 0.4683 | 0.6033 | 0.6910 | 0.4834 | 0.3821 | 0.5691 | 0.7037 | 0.2996 | 0.2053 | 0.3929 | 0.3921 | 0.4967 | 0.4067 | 0.5950 | 0.6215 | 0.4044 | 0.2886 | 0.5325 | 0.5370 | 0.3015 | 0.2167 | 0.3817 | 0.3333 | 0.2902 | 0.2033 | 0.3650 | 0.3152 |
| rep | 0.3594 | 0.3375 | 0.5938 | 0.5083 | 0.6850 | 0.7083 | 0.4872 | 0.3902 | 0.5691 | 0.7222 | 0.2317 | 0.1531 | 0.2867 | 0.3780 | 0.5580 | 0.4650 | 0.6450 | 0.6493 | 0.4434 | 0.3374 | 0.5488 | 0.6389 | - | - | - | - | - | - | - | - |
| pair | 0.3622 | 0.3320 | 0.5301 | 0.4550 | 0.6000 | 0.6771 | 0.4475 | 0.3333 | 0.5488 | 0.6204 | 0.2768 | 0.1865 | 0.3638 | 0.3737 | 0.4851 | 0.3950 | 0.5667 | 0.6076 | 0.3871 | 0.2764 | 0.5122 | 0.4630 | 0.2955 | 0.2100 | 0.3600 | 0.3261 | 0.2958 | 0.2100 | 0.3600 | 0.3188 |
| pair_t | 0.3464 | 0.3245 | 0.5879 | 0.5083 | 0.6617 | 0.6875 | 0.4830 | 0.3943 | 0.5691 | 0.7037 | 0.2098 | 0.1341 | 0.2665 | 0.3489 | 0.5455 | 0.4450 | 0.6417 | 0.6111 | 0.4391 | 0.3293 | 0.5650 | 0.6204 | 0.3156 | 0.2117 | 0.4300 | 0.2935 | 0.3056 | 0.1983 | 0.4183 | 0.2754 |
| dup_t | 0.3622 | 0.3398 | 0.5301 | 0.4550 | 0.6000 | 0.6771 | 0.4475 | 0.3333 | 0.5488 | 0.6204 | 0.2768 | 0.1865 | 0.3638 | 0.3737 | 0.4852 | 0.3983 | 0.5733 | 0.5972 | 0.4029 | 0.2886 | 0.5407 | 0.5278 | 0.2869 | 0.1983 | 0.3667 | 0.3116 | 0.2842 | 0.1983 | 0.3633 | 0.3007 |
| rep_t | 0.3464 | 0.3266 | 0.5879 | 0.5083 | 0.6617 | 0.6875 | 0.4830 | 0.3943 | 0.5691 | 0.7037 | 0.2098 | 0.1341 | 0.2665 | 0.3489 | 0.5416 | 0.4433 | 0.6483 | 0.6181 | 0.4434 | 0.3537 | 0.5325 | 0.6389 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **-0.0320** (SE 0.0228 = sqrt(boot 0.0212^2 + seed max(0.000326, 0.00042) / 6); threshold 1.645 SE = 0.0374; reliably detected: 0.0567)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0038 | 0.0250 | 0.001176 | 0.0287 | 0.0472 | +0.054, +0.027, +0.000, +0.007, -0.040, -0.026 |
| paksign | -0.0678 | 0.0359 | 0.002461 | 0.0412 | 0.0678 | -0.151, -0.038, -0.031, -0.108, -0.036, -0.044 |
| **summary** | -0.0320 | 0.0212 | 0.000326 | 0.0228 | 0.0374 | -0.048, -0.005, -0.016, -0.050, -0.038, -0.035 |

- hfad (same dictionary as the added signer; no part in any rule): d_t +0.0551, SE_t 0.0231

**Q3: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **-0.0132** (SE 0.0330 = sqrt(boot 0.0286^2 + seed max(0.001612, 0.000522) / 6); threshold 1.645 SE = 0.0542; reliably detected: 0.0821)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | +0.0406 | 0.0361 | 0.002209 | 0.0409 | 0.0672 | -0.032, +0.065, +0.101, +0.068, +0.022, +0.019 |
| paksign | -0.0670 | 0.0455 | 0.001338 | 0.0479 | 0.0787 | -0.137, -0.052, -0.047, -0.041, -0.049, -0.076 |
| **summary** | -0.0132 | 0.0286 | 0.001612 | 0.0330 | 0.0542 | -0.085, +0.006, +0.027, +0.014, -0.013, -0.029 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t +0.0564, SE_t 0.0232

**Q5: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0577 | 0.0260 | 0.0427 |
| hassan | +0.0355 | 0.0370 | 0.0609 |
| paksign | -0.0670 | 0.0474 | 0.0779 |
| hfad_t | +0.0604 | 0.0237 | 0.0390 |
| hassan_t | +0.0520 | 0.0308 | 0.0506 |
| p205 | +0.0200 | 0.0193 | 0.0317 |
| p205_cut | +0.0098 | 0.0190 | 0.0312 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f +0.0441 (SE 0.0171, no floor) -> **Training on Tasks points helps reading Tasks points**
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0087 (SE 0.0218, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = UNCLEAR; Q5 = UNCLEAR (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.0488 (harm below -0.0637)
- paksign all-words top-1, rep - ctrl: -0.0473 (harm below -0.0710)
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **-0.0126** (SE 0.0232 = sqrt(boot 0.0217^2 + seed max(0.000086, 0.00042) / 6); threshold 1.645 SE = 0.0382; reliably detected: 0.0578)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0332 | 0.0236 | 0.000572 | 0.0255 | 0.0420 | +0.073, +0.008, +0.042, +0.040, +0.023, +0.013 |
| paksign | -0.0583 | 0.0370 | 0.000606 | 0.0383 | 0.0630 | -0.082, -0.047, -0.057, -0.093, -0.029, -0.043 |
| **summary** | -0.0126 | 0.0217 | 0.000086 | 0.0232 | 0.0382 | -0.004, -0.019, -0.007, -0.026, -0.003, -0.015 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.0038 | +0.0406 |
| P1 | -0.0969 | -0.1068 |
| P2 | -0.0506 | -0.0513 |
| P3 | -0.0920 | -0.0955 |
| P4 | -0.0365 | -0.0205 |
| P5 | -0.0632 | -0.0608 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.107 | 0.142 | 0.269 | 0.113 | 0.106 | 0.102 | 0.093 |
| dup | 0.107 | 0.142 | 0.294 | 0.117 | 0.126 | 0.103 | 0.105 |
| rep | 0.107 | 0.098 | 0.187 | 0.115 | 0.102 | - | - |
| pair | 0.107 | 0.171 | 0.273 | 0.110 | 0.138 | 0.115 | 0.113 |
| pair_t | 0.122 | 0.065 | 0.165 | 0.112 | 0.106 | 0.122 | 0.118 |
| dup_t | 0.107 | 0.171 | 0.273 | 0.107 | 0.142 | 0.117 | 0.107 |
| rep_t | 0.122 | 0.065 | 0.165 | 0.108 | 0.081 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | 0.0833 | - | - | 0.0833 |
| different | rep_t - dup_t | 5 | - | 0.4028 | - | 0.4028 |
| same | rep - dup | 46 | -0.0132 | - | -0.0284 | -0.0208 |
| same | rep_t - dup_t | 46 | - | 0.0262 | -0.0247 | 0.0007 |
| variant | rep - dup | 49 | 0.0183 | - | -0.1151 | -0.0484 |
| variant | rep_t - dup_t | 49 | - | 0.0375 | -0.1177 | -0.0401 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | -0.0236 | - | -0.0477 | -0.0356 |
| one | rep_t - dup_t | 65 | - | 0.0066 | -0.0600 | -0.0267 |
| two | rep - dup | 35 | 0.0699 | - | -0.1587 | -0.0444 |
| two | rep_t - dup_t | 35 | - | 0.1227 | -0.0983 | 0.0122 |
