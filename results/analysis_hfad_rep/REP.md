# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md)

Grid: `results\kaggle_alifsayali_rumooz-rep-ft\results\rep_grid`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.
Unexpected run files in the grid folder (not read by any rule): none.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `D:\rumooz\results\kaggle_alifsayali_rumooz-st-ft\results\st_grid`): **reproduction approximate**

- ctrl__shots-2__seed-0: logits differ (hfad max |diff| 1.41; hassan max |diff| 0.975; paksign max |diff| 1.91)
- ctrl__shots-2__seed-1: logits differ (hfad max |diff| 1.4; hassan max |diff| 1.61; paksign max |diff| 1.42)
- ctrl__shots-2__seed-2: logits differ (hfad max |diff| 1.99; hassan max |diff| 1.26; paksign max |diff| 1.4)
- ctrl__shots-2__seed-3: logits differ (hfad max |diff| 1.05; hassan max |diff| 1.38; paksign max |diff| 1.35)
- ctrl__shots-2__seed-4: logits differ (hfad max |diff| 1.79; hassan max |diff| 1.95; paksign max |diff| 1.57)
- ctrl__shots-2__seed-5: logits differ (hfad max |diff| 1.49; hassan max |diff| 2.72; paksign max |diff| 1.77)
- dup__shots-2__seed-0: logits differ (hfad max |diff| 2.76; hassan max |diff| 2.47; paksign max |diff| 2.47)
- dup__shots-2__seed-1: logits differ (hfad max |diff| 1.96; hassan max |diff| 3.32; paksign max |diff| 3.1)
- dup__shots-2__seed-2: logits differ (hfad max |diff| 2.79; hassan max |diff| 3.35; paksign max |diff| 2)
- dup__shots-2__seed-3: logits differ (hfad max |diff| 3.07; hassan max |diff| 2.44; paksign max |diff| 3.4)
- dup__shots-2__seed-4: logits differ (hfad max |diff| 2.39; hassan max |diff| 3.42; paksign max |diff| 2.98)
- dup__shots-2__seed-5: logits differ (hfad max |diff| 2.44; hassan max |diff| 2.18; paksign max |diff| 2.97)
- pair__shots-0__seed-0: logits differ (hfad max |diff| 1.39; hassan max |diff| 2.11; paksign max |diff| 1.96)
- pair__shots-0__seed-1: logits differ (hfad max |diff| 1.14; hassan max |diff| 1.6; paksign max |diff| 1.43)
- pair__shots-0__seed-2: logits differ (hfad max |diff| 1.88; hassan max |diff| 2.3; paksign max |diff| 1.68)
- pair__shots-0__seed-3: logits differ (hfad max |diff| 1.19; hassan max |diff| 1.55; paksign max |diff| 1.25)
- pair__shots-0__seed-4: logits differ (hfad max |diff| 1.1; hassan max |diff| 1.76; paksign max |diff| 1.5)
- pair__shots-0__seed-5: logits differ (hfad max |diff| 1.47; hassan max |diff| 1.74; paksign max |diff| 1.37)

Logits are not bit-identical; list hashes, settings, data hash and code commit are as frozen, so the analysis goes on with this grid's own contrasts (plan §7). Largest logit difference 3.42; clips with an identical top-5: 40.3%.

# Stage 1: person205 as a TEST signer (the grid's ctrl runs, never trained on person205)

## Q1 (primary): the extractor alone, delta = RR(Tasks points) - RR(legacy points), same clips

- delta = **-0.0152** (SE 0.0079 = sqrt(boot 0.0071^2 + seed 0.000078 / 6); threshold 1.645 SE = 0.0131; reliably detected: 0.0198)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0140 | 0.0080 | 0.000075 | 0.0087 | 0.0143 | -0.010, -0.024, -0.001, -0.017, -0.022, -0.009 |
| hassan | -0.0163 | 0.0115 | 0.000180 | 0.0128 | 0.0210 | -0.029, -0.003, -0.006, -0.014, -0.037, -0.010 |
| **summary** | -0.0152 | 0.0071 | 0.000078 | 0.0079 | 0.0131 | -0.019, -0.013, -0.003, -0.015, -0.029, -0.010 |

**Q1: the Tasks extractor costs accuracy**

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.4584 | [0.3786, 0.5416] | 0.3683 | 0.5450 | 0.6014 |
| p205_cut | Tasks (maintainer), cut | 0.4431 | [0.3664, 0.5252] | 0.3483 | 0.5367 | 0.5833 |
| hfad_t | Tasks (ours) | 0.5182 | [0.4345, 0.6024] | 0.4383 | 0.5850 | 0.6354 |
| hfad | legacy | 0.5322 | [0.4475, 0.6163] | 0.4533 | 0.6083 | 0.6667 |
| hassan_t | Tasks (ours) | 0.4345 | [0.3173, 0.5568] | 0.3252 | 0.5569 | 0.5741 |
| hassan | legacy | 0.4508 | [0.3296, 0.5774] | 0.3374 | 0.5691 | 0.5926 |
| paksign | PakSign authors' Holistic | 0.2898 | [0.1030, 0.5116] | 0.2038 | 0.3830 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | -0.0599 | 0.0282 |
| extractor (hfad_t - hfad) | -0.0140 | 0.0087 |
| rest frames (p205_cut - p205) | -0.0152 | 0.0110 |

No rule is attached to Q2. If Stage 0 finds person205 is HFAD-old's signer or a dictionary signer, p205 reads as "new recording", not "unseen signer" (plan §3).

## Hand presence per test set (share of frames with the hand found; frozen test files, no model)

| test set | clips | frames | left: all / rest / raised | right: all / rest / raised |
|---|---|---|---|---|
| hfad | 100 | 4812 | 0.20 / 0.03 / 0.27 | 0.62 / 0.10 / 0.86 |
| hassan | 41 | 3710 | 1.00 / 0.97 / 1.00 | 0.98 / 0.95 / 0.98 |
| paksign | 273 | 27243 | 0.68 / 0.71 / 0.65 | 0.71 / 0.74 / 0.68 |
| hfad_t | 100 | 4812 | 0.20 / 0.02 / 0.28 | 0.62 / 0.10 / 0.84 |
| hassan_t | 41 | 3710 | 0.99 / 0.99 / 0.99 | 0.99 / 0.99 / 0.99 |
| p205 | 100 | 6781 | 0.91 / 0.92 / 0.89 | 0.78 / 0.81 / 0.74 |
| p205_cut | 100 | 4066 | 0.86 / 0.75 / 0.89 | 0.69 / 0.51 / 0.74 |

## Per word on p205 (rank of the true word among 100, median over seeds)

| word | median rank | mean RR | same-sign flag | hands |
|---|---|---|---|---|
| Friday | 1.0 | 0.833 | same | two |
| month | 1.0 | 1.000 | same | one |
| book | 1.0 | 1.000 | variant | two |
| desk | 1.0 | 1.000 | same | two |
| examination | 1.0 | 1.000 | same | two |
| fail | 1.0 | 0.917 | same | one |
| black | 1.0 | 1.000 | same | one |
| grey | 1.0 | 1.000 | same | one |
| pink | 1.0 | 1.000 | same | one |
| boy | 1.0 | 0.833 | variant | one |
| brother | 1.0 | 1.000 | same | one |
| daughter | 1.0 | 1.000 | variant | two |
| girl | 1.0 | 1.000 | variant | one |
| husband | 1.0 | 1.000 | same | two |
| mother | 1.0 | 1.000 | same | one |
| people | 1.0 | 1.000 | same | two |
| sister | 1.0 | 1.000 | same | one |
| wife | 1.0 | 1.000 | same | two |
| elephant | 1.0 | 1.000 | same | one |
| 10 | 1.0 | 1.000 | same | one |
| student | 1.0 | 1.000 | same | two |
| teacher | 1.0 | 1.000 | same | one |
| our | 1.0 | 1.000 | variant | one |
| we | 1.0 | 1.000 | same | one |
| Cartoon | 1.0 | 1.000 | same | two |
| when? | 1.0 | 1.000 | same | one |
| give | 1.0 | 1.000 | same | one |
| make | 1.0 | 1.000 | same | two |
| difficult | 1.0 | 1.000 | same | one |
| name | 1.0 | 1.000 | same | one |
| One | 1.0 | 1.000 | variant | one |
| eight | 1.0 | 1.000 | variant | one |
| crow | 1.0 | 1.000 | same | two |
| seven | 1.0 | 1.000 | same | one |
| Four | 1.0 | 1.000 | variant | one |
| Good | 1.0 | 1.000 | same | one |
| welcome | 1.5 | 0.750 | variant | two |
| come | 2.0 | 0.556 | variant | one |
| five | 2.0 | 0.667 | variant | one |
| Week | 2.0 | 0.583 | variant | one |
| Garden | 2.5 | 0.364 | same | one |
| minute | 3.0 | 0.375 | same | two |
| school | 3.0 | 0.325 | variant | one |
| cow | 3.0 | 0.542 | variant | one |
| TRUE | 3.0 | 0.361 | variant | one |
| today | 3.5 | 0.347 | same | one |
| notebook | 3.5 | 0.311 | same | one |
| help | 4.0 | 0.292 | same | two |
| beautiful | 4.0 | 0.265 | same | one |
| son | 4.5 | 0.247 | variant | one |
| Urdu | 4.5 | 0.203 | variant | one |
| work | 5.0 | 0.226 | same | one |
| new | 5.0 | 0.334 | same | two |
| Tomorrow | 5.0 | 0.206 | variant | one |
| red | 6.0 | 0.241 | same | one |
| first | 6.0 | 0.175 | variant | one |
| english | 6.0 | 0.154 | variant | one |
| See | 6.0 | 0.199 | same | one |
| Airplane | 6.5 | 0.160 | variant | one |
| principal | 7.0 | 0.145 | variant | two |
| morning | 7.5 | 0.126 | variant | one |
| Start | 7.5 | 0.148 | variant | two |
| classroom | 8.0 | 0.133 | variant | two |
| Now | 8.5 | 0.138 | variant | one |
| House | 8.5 | 0.119 | variant | two |
| year | 10.5 | 0.095 | different | two |
| blue | 10.5 | 0.103 | same | one |
| who? | 11.5 | 0.088 | same | one |
| day | 12.0 | 0.084 | same | two |
| dog | 12.0 | 0.078 | variant | two |
| wrong | 12.0 | 0.112 | different | two |
| doctor | 13.5 | 0.072 | variant | one |
| library | 14.0 | 0.073 | variant | one |
| what? | 14.0 | 0.078 | variant | one |
| nine | 15.5 | 0.061 | variant | one |
| calculator | 16.5 | 0.063 | variant | two |
| university | 19.0 | 0.057 | same | two |
| sharpener | 21.5 | 0.045 | same | two |
| Peacock | 22.5 | 0.052 | variant | two |
| pencil | 23.5 | 0.046 | variant | one |
| busy | 24.0 | 0.049 | variant | two |
| timetable | 24.5 | 0.041 | variant | one |
| how? | 26.0 | 0.036 | different | two |
| here | 29.0 | 0.034 | variant | one |
| mine | 38.5 | 0.027 | different | one |
| you | 39.0 | 0.025 | same | one |
| pen | 46.5 | 0.022 | variant | one |
| wait | 49.5 | 0.020 | variant | two |
| white | 50.5 | 0.020 | variant | one |
| do | 51.0 | 0.019 | variant | one |
| walk | 53.0 | 0.019 | different | one |
| yellow | 56.0 | 0.018 | same | one |
| brown | 57.0 | 0.017 | variant | two |
| go | 61.0 | 0.017 | variant | two |
| science | 64.0 | 0.015 | variant | one |
| easy | 68.0 | 0.016 | variant | one |
| Six | 70.5 | 0.015 | variant | one |
| all | 72.0 | 0.014 | variant | two |
| evening | 77.5 | 0.014 | same | one |
| night | 89.0 | 0.012 | variant | two |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.3703 | 0.3621 | 0.5322 | 0.4533 | 0.6083 | 0.6667 | 0.4508 | 0.3374 | 0.5691 | 0.5926 | 0.2898 | 0.2038 | 0.3830 | 0.3737 | 0.5182 | 0.4383 | 0.5850 | 0.6354 | 0.4345 | 0.3252 | 0.5569 | 0.5741 | 0.4584 | 0.3683 | 0.5450 | 0.6014 | 0.4431 | 0.3483 | 0.5367 | 0.5833 |
| dup | 0.3874 | 0.3779 | 0.5364 | 0.4667 | 0.6033 | 0.6806 | 0.4774 | 0.3740 | 0.5732 | 0.6852 | 0.2973 | 0.2063 | 0.3899 | 0.3911 | 0.5308 | 0.4600 | 0.6000 | 0.6597 | 0.4585 | 0.3496 | 0.5772 | 0.6389 | 0.4701 | 0.3750 | 0.5683 | 0.6014 | 0.4541 | 0.3567 | 0.5567 | 0.6123 |
| rep | 0.4127 | 0.4021 | 0.8470 | 0.7800 | 0.9350 | 0.8507 | 0.5301 | 0.4146 | 0.6504 | 0.6481 | 0.2954 | 0.1933 | 0.4046 | 0.4226 | 0.8290 | 0.7550 | 0.9267 | 0.8160 | 0.5088 | 0.3902 | 0.6341 | 0.6481 | - | - | - | - | - | - | - | - |
| pair | 0.3625 | 0.3574 | 0.5291 | 0.4533 | 0.5967 | 0.6771 | 0.4477 | 0.3374 | 0.5488 | 0.6204 | 0.2774 | 0.1883 | 0.3655 | 0.3697 | 0.5196 | 0.4450 | 0.5900 | 0.6562 | 0.4373 | 0.3211 | 0.5528 | 0.5741 | 0.4685 | 0.3767 | 0.5517 | 0.6196 | 0.4459 | 0.3467 | 0.5400 | 0.5833 |
| pair_t | 0.3646 | 0.3491 | 0.5410 | 0.4650 | 0.5917 | 0.6806 | 0.4718 | 0.3821 | 0.5528 | 0.6667 | 0.2575 | 0.1703 | 0.3521 | 0.3731 | 0.5326 | 0.4633 | 0.5733 | 0.6806 | 0.4407 | 0.3415 | 0.5325 | 0.5926 | 0.4671 | 0.3683 | 0.5717 | 0.6341 | 0.4530 | 0.3500 | 0.5600 | 0.6014 |
| dup_t | 0.3461 | 0.3354 | 0.5334 | 0.4567 | 0.5850 | 0.6701 | 0.4576 | 0.3577 | 0.5528 | 0.6759 | 0.2346 | 0.1612 | 0.2887 | 0.3529 | 0.5269 | 0.4600 | 0.5717 | 0.6736 | 0.4362 | 0.3293 | 0.5325 | 0.5833 | 0.4638 | 0.3700 | 0.5567 | 0.6413 | 0.4520 | 0.3517 | 0.5517 | 0.6087 |
| rep_t | 0.3656 | 0.3551 | 0.8329 | 0.7500 | 0.9350 | 0.7917 | 0.4857 | 0.3618 | 0.6301 | 0.6667 | 0.2456 | 0.1473 | 0.3349 | 0.3885 | 0.8153 | 0.7300 | 0.9200 | 0.7917 | 0.4646 | 0.3455 | 0.5854 | 0.6204 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **+0.0254** (SE 0.0339 = sqrt(boot 0.0327^2 + seed max(0.000473, 0.00042) / 6); threshold 1.645 SE = 0.0557; reliably detected: 0.0844)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0526 | 0.0459 | 0.000545 | 0.0469 | 0.0771 | +0.086, +0.063, +0.052, +0.020, +0.033, +0.061 |
| paksign | -0.0019 | 0.0463 | 0.000793 | 0.0477 | 0.0785 | -0.014, +0.005, +0.017, -0.052, +0.006, +0.026 |
| **summary** | +0.0254 | 0.0327 | 0.000473 | 0.0339 | 0.0557 | +0.036, +0.034, +0.035, -0.016, +0.020, +0.044 |

- hfad (same dictionary as the added signer; no part in any rule): d_t +0.3106, SE_t 0.0372

**Q3: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **+0.0197** (SE 0.0355 = sqrt(boot 0.0343^2 + seed max(0.000183, 0.000522) / 6); threshold 1.645 SE = 0.0585; reliably detected: 0.0885)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | +0.0284 | 0.0451 | 0.000524 | 0.0460 | 0.0758 | +0.032, +0.063, +0.035, -0.005, +0.033, +0.013 |
| paksign | +0.0110 | 0.0504 | 0.000210 | 0.0508 | 0.0835 | +0.022, +0.023, -0.006, +0.014, -0.009, +0.022 |
| **summary** | +0.0197 | 0.0343 | 0.000183 | 0.0355 | 0.0585 | +0.027, +0.043, +0.014, +0.004, +0.012, +0.017 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t +0.2883, SE_t 0.0357

**Q5: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0118 | 0.0073 | 0.0120 |
| hassan | +0.0241 | 0.0201 | 0.0331 |
| paksign | -0.0199 | 0.0167 | 0.0275 |
| hfad_t | +0.0130 | 0.0105 | 0.0173 |
| hassan_t | +0.0034 | 0.0198 | 0.0325 |
| p205 | -0.0015 | 0.0126 | 0.0208 |
| p205_cut | +0.0071 | 0.0113 | 0.0186 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f +0.0050 (SE 0.0097, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0053 (SE 0.0089, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = UNCLEAR; Q5 = UNCLEAR (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.0772 (harm below -0.1008)
- paksign all-words top-1, rep - ctrl: -0.0105 (harm below -0.0809)
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **+0.0424** (SE 0.0358 = sqrt(boot 0.0347^2 + seed max(0.000468, 0.00042) / 6); threshold 1.645 SE = 0.0589; reliably detected: 0.0891)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0793 | 0.0473 | 0.000505 | 0.0482 | 0.0792 | +0.096, +0.051, +0.077, +0.054, +0.093, +0.104 |
| paksign | +0.0056 | 0.0505 | 0.000643 | 0.0515 | 0.0847 | +0.041, +0.010, -0.009, -0.034, +0.007, +0.018 |
| **summary** | +0.0424 | 0.0347 | 0.000468 | 0.0358 | 0.0589 | +0.069, +0.030, +0.034, +0.010, +0.050, +0.061 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.0526 | +0.0284 |
| P1 | -0.0231 | -0.0162 |
| P2 | +0.0065 | +0.0533 |
| P3 | -0.0038 | +0.0376 |
| P4 | -0.0446 | +0.0127 |
| P5 | +0.0553 | -0.0325 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.108 | 0.146 | 0.280 | 0.125 | 0.126 | 0.107 | 0.100 |
| dup | 0.108 | 0.146 | 0.286 | 0.135 | 0.138 | 0.098 | 0.098 |
| rep | 0.103 | 0.179 | 0.254 | 0.102 | 0.175 | - | - |
| pair | 0.108 | 0.163 | 0.274 | 0.132 | 0.159 | 0.112 | 0.107 |
| pair_t | 0.100 | 0.134 | 0.228 | 0.122 | 0.126 | 0.083 | 0.085 |
| dup_t | 0.112 | 0.122 | 0.208 | 0.128 | 0.114 | 0.098 | 0.098 |
| rep_t | 0.112 | 0.146 | 0.182 | 0.095 | 0.114 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | -0.5236 | - | - | -0.5236 |
| different | rep_t - dup_t | 5 | - | -0.8069 | - | -0.8069 |
| same | rep - dup | 46 | 0.0577 | - | -0.0043 | 0.0267 |
| same | rep_t - dup_t | 46 | - | 0.0644 | -0.0071 | 0.0286 |
| variant | rep - dup | 49 | 0.0774 | - | 0.0009 | 0.0391 |
| variant | rep_t - dup_t | 49 | - | 0.0325 | 0.0327 | 0.0326 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.0871 | - | -0.0233 | 0.0319 |
| one | rep_t - dup_t | 65 | - | 0.0381 | -0.0088 | 0.0147 |
| two | rep - dup | 35 | -0.0306 | - | 0.0942 | 0.0318 |
| two | rep_t - dup_t | 35 | - | 0.0048 | 0.0998 | 0.0523 |
