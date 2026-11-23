# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\syn_floor_inactive`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `grids\syn_floor_inactive_ref`): **reproduction exact**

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

- delta = **-0.0565** (SE 0.0431 = sqrt(boot 0.0339^2 + seed 0.004241 / 6); threshold 1.645 SE = 0.0709; reliably detected: 0.1073)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.1371 | 0.0363 | 0.030031 | 0.0795 | 0.1308 | -0.331, -0.024, -0.319, +0.115, -0.170, -0.093 |
| hassan | +0.0241 | 0.0563 | 0.022632 | 0.0833 | 0.1371 | +0.128, -0.010, +0.219, -0.130, -0.160, +0.098 |
| **summary** | -0.0565 | 0.0339 | 0.004241 | 0.0431 | 0.0709 | -0.101, -0.017, -0.050, -0.008, -0.165, +0.002 |

**Q1: no clear extractor effect** (not "no effect": the smallest effect this test reliably detects is 0.1073 RR)

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.3231 | [0.2801, 0.3669] | 0.2200 | 0.4217 | 0.1848 |
| p205_cut | Tasks (maintainer), cut | 0.4579 | [0.4080, 0.5082] | 0.3567 | 0.5550 | 0.3261 |
| hfad_t | Tasks (ours) | 0.3339 | [0.2867, 0.3830] | 0.2367 | 0.4183 | 0.2431 |
| hfad | legacy | 0.4710 | [0.4190, 0.5235] | 0.3567 | 0.5933 | 0.3785 |
| hassan_t | Tasks (ours) | 0.4369 | [0.3542, 0.5209] | 0.3211 | 0.5528 | 0.3241 |
| hassan | legacy | 0.4128 | [0.3402, 0.4881] | 0.2927 | 0.5407 | 0.3148 |
| paksign | PakSign authors' Holistic | 0.5126 | [0.4558, 0.5624] | 0.4002 | 0.6390 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | -0.0108 | 0.0851 |
| extractor (hfad_t - hfad) | -0.1371 | 0.0795 |
| rest frames (p205_cut - p205) | +0.1347 | 0.0796 |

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
| minute | 1.0 | 0.682 | same | two |
| book | 1.0 | 0.676 | variant | two |
| classroom | 1.0 | 0.753 | variant | two |
| school | 1.0 | 0.722 | variant | one |
| sharpener | 1.0 | 0.719 | same | two |
| pink | 1.0 | 0.683 | same | one |
| girl | 1.0 | 0.703 | variant | one |
| Urdu | 1.0 | 0.714 | variant | one |
| when? | 1.0 | 0.753 | same | one |
| easy | 1.0 | 0.697 | variant | one |
| name | 1.0 | 0.746 | same | one |
| english | 1.0 | 0.741 | variant | one |
| Start | 1.0 | 0.806 | variant | two |
| brother | 1.5 | 0.598 | same | one |
| go | 1.5 | 0.750 | variant | two |
| examination | 2.0 | 0.595 | same | two |
| pencil | 2.0 | 0.608 | variant | one |
| Now | 2.0 | 0.625 | variant | one |
| wrong | 2.0 | 0.546 | different | two |
| black | 2.5 | 0.461 | same | one |
| grey | 2.5 | 0.556 | same | one |
| Airplane | 2.5 | 0.556 | variant | one |
| pen | 3.0 | 0.557 | variant | one |
| welcome | 3.0 | 0.495 | variant | two |
| elephant | 3.5 | 0.373 | same | one |
| our | 4.0 | 0.456 | variant | one |
| eight | 4.0 | 0.378 | variant | one |
| five | 4.0 | 0.321 | variant | one |
| doctor | 4.5 | 0.200 | variant | one |
| come | 4.5 | 0.219 | variant | one |
| wait | 4.5 | 0.378 | variant | two |
| university | 5.0 | 0.379 | same | two |
| night | 5.5 | 0.442 | variant | two |
| beautiful | 5.5 | 0.426 | same | one |
| library | 6.0 | 0.446 | variant | one |
| new | 6.0 | 0.288 | same | two |
| month | 6.5 | 0.292 | same | one |
| calculator | 6.5 | 0.321 | variant | two |
| day | 7.0 | 0.185 | same | two |
| desk | 7.0 | 0.300 | same | two |
| blue | 7.0 | 0.260 | same | one |
| science | 7.0 | 0.228 | variant | one |
| first | 7.0 | 0.395 | variant | one |
| Garden | 7.0 | 0.387 | same | one |
| work | 7.0 | 0.301 | same | one |
| Friday | 7.5 | 0.172 | same | two |
| Week | 7.5 | 0.290 | variant | one |
| white | 8.0 | 0.342 | variant | one |
| mother | 8.5 | 0.184 | same | one |
| cow | 9.0 | 0.160 | variant | one |
| busy | 9.0 | 0.400 | variant | two |
| make | 9.5 | 0.262 | same | two |
| people | 10.0 | 0.242 | same | two |
| give | 10.0 | 0.134 | same | one |
| evening | 11.0 | 0.258 | same | one |
| One | 11.0 | 0.437 | variant | one |
| notebook | 11.5 | 0.126 | same | one |
| boy | 12.0 | 0.125 | variant | one |
| TRUE | 12.0 | 0.373 | variant | one |
| today | 12.5 | 0.090 | same | one |
| son | 12.5 | 0.392 | variant | one |
| daughter | 13.5 | 0.174 | variant | two |
| Four | 13.5 | 0.209 | variant | one |
| we | 15.0 | 0.248 | same | one |
| here | 16.0 | 0.251 | variant | one |
| timetable | 16.5 | 0.153 | variant | one |
| Good | 16.5 | 0.285 | same | one |
| See | 17.5 | 0.103 | same | one |
| dog | 18.5 | 0.159 | variant | two |
| Peacock | 18.5 | 0.049 | variant | two |
| Cartoon | 19.5 | 0.207 | same | two |
| teacher | 20.5 | 0.274 | same | one |
| Tomorrow | 21.5 | 0.197 | variant | one |
| brown | 23.5 | 0.212 | variant | two |
| nine | 25.0 | 0.375 | variant | one |
| seven | 25.0 | 0.136 | same | one |
| red | 26.5 | 0.270 | same | one |
| who? | 26.5 | 0.131 | same | one |
| student | 28.5 | 0.278 | same | two |
| how? | 30.5 | 0.045 | different | two |
| help | 31.0 | 0.037 | same | two |
| Six | 31.0 | 0.231 | variant | one |
| 10 | 31.5 | 0.268 | same | one |
| you | 31.5 | 0.068 | same | one |
| sister | 32.0 | 0.067 | same | one |
| husband | 33.0 | 0.193 | same | two |
| what? | 35.0 | 0.264 | variant | one |
| crow | 39.5 | 0.102 | same | two |
| fail | 44.5 | 0.061 | same | one |
| yellow | 44.5 | 0.029 | same | one |
| wife | 44.5 | 0.062 | same | two |
| all | 45.0 | 0.060 | variant | two |
| mine | 45.5 | 0.031 | different | one |
| difficult | 58.0 | 0.023 | same | one |
| year | 61.5 | 0.193 | different | two |
| do | 68.0 | 0.015 | variant | one |
| morning | 70.5 | 0.020 | variant | one |
| House | 78.0 | 0.099 | variant | two |
| principal | 83.0 | 0.022 | variant | two |
| walk | 92.0 | 0.012 | different | one |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.4627 | 0.4747 | 0.4710 | 0.3567 | 0.5933 | 0.3785 | 0.4128 | 0.2927 | 0.5407 | 0.3148 | 0.5126 | 0.4002 | 0.6390 | 0.6691 | 0.3339 | 0.2367 | 0.4183 | 0.2431 | 0.4369 | 0.3211 | 0.5528 | 0.3241 | 0.3231 | 0.2200 | 0.4217 | 0.1848 | 0.4579 | 0.3567 | 0.5550 | 0.3261 |
| dup | 0.4169 | 0.4159 | 0.4420 | 0.3350 | 0.5483 | 0.3576 | 0.3368 | 0.2358 | 0.4390 | 0.2130 | 0.4971 | 0.3887 | 0.6152 | 0.6580 | 0.4027 | 0.3117 | 0.4867 | 0.3229 | 0.3347 | 0.2358 | 0.4146 | 0.2407 | 0.2605 | 0.1667 | 0.3400 | 0.1449 | 0.4344 | 0.3333 | 0.5367 | 0.2971 |
| rep | 0.4828 | 0.3723 | 0.4091 | 0.2983 | 0.5183 | 0.3299 | 0.4594 | 0.3374 | 0.5772 | 0.3333 | 0.5063 | 0.4010 | 0.6133 | 0.6329 | 0.4687 | 0.3583 | 0.5950 | 0.3785 | 0.2384 | 0.1341 | 0.3293 | 0.1389 | - | - | - | - | - | - | - | - |
| pair | 0.4209 | 0.4398 | 0.3638 | 0.2617 | 0.4617 | 0.2951 | 0.3178 | 0.2236 | 0.4024 | 0.2593 | 0.5240 | 0.4194 | 0.6360 | 0.6509 | 0.4020 | 0.2900 | 0.5150 | 0.3056 | 0.3556 | 0.2358 | 0.4675 | 0.2037 | 0.3182 | 0.2067 | 0.4283 | 0.2065 | 0.3974 | 0.2917 | 0.5117 | 0.2717 |
| pair_t | 0.3813 | 0.3718 | 0.4854 | 0.3767 | 0.6000 | 0.3993 | 0.3244 | 0.2154 | 0.4309 | 0.2222 | 0.4382 | 0.3315 | 0.5507 | 0.5901 | 0.3516 | 0.2433 | 0.4617 | 0.2361 | 0.3053 | 0.1951 | 0.4187 | 0.2407 | 0.3623 | 0.2617 | 0.4567 | 0.2391 | 0.4295 | 0.3117 | 0.5433 | 0.2935 |
| dup_t | 0.4903 | 0.4730 | 0.3779 | 0.2650 | 0.4917 | 0.2951 | 0.4716 | 0.3699 | 0.5691 | 0.3981 | 0.5089 | 0.4030 | 0.6170 | 0.6430 | 0.3364 | 0.2400 | 0.4183 | 0.2465 | 0.4370 | 0.3333 | 0.5488 | 0.3519 | 0.3111 | 0.2100 | 0.4117 | 0.1957 | 0.4004 | 0.3050 | 0.4833 | 0.2899 |
| rep_t | 0.5064 | 0.4718 | 0.5546 | 0.4550 | 0.6567 | 0.4757 | 0.5459 | 0.4431 | 0.6748 | 0.4352 | 0.4669 | 0.3578 | 0.5851 | 0.6145 | 0.3369 | 0.2250 | 0.4483 | 0.2187 | 0.4767 | 0.3618 | 0.6138 | 0.3611 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **+0.0659** (SE 0.0815 = sqrt(boot 0.0123^2 + seed max(0.038927, 0.00042) / 6); threshold 1.645 SE = 0.1340; reliably detected: 0.2029)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.1226 | 0.0220 | 0.084333 | 0.1206 | 0.1984 | +0.340, +0.087, +0.027, +0.407, -0.390, +0.266 |
| paksign | +0.0092 | 0.0108 | 0.043413 | 0.0857 | 0.1410 | +0.269, -0.287, +0.216, +0.025, -0.059, -0.109 |
| **summary** | +0.0659 | 0.0123 | 0.038927 | 0.0815 | 0.1340 | +0.304, -0.100, +0.122, +0.216, -0.225, +0.078 |

- hfad (same dictionary as the added signer; no part in any rule): d_t -0.0329, SE_t 0.0359

**Q3: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **-0.0012** (SE 0.0339 = sqrt(boot 0.0121^2 + seed max(0.006032, 0.000522) / 6); threshold 1.645 SE = 0.0558; reliably detected: 0.0845)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | +0.0396 | 0.0213 | 0.032784 | 0.0769 | 0.1265 | -0.116, -0.029, +0.110, -0.194, +0.250, +0.216 |
| paksign | -0.0420 | 0.0118 | 0.011361 | 0.0451 | 0.0742 | -0.031, -0.073, -0.091, +0.108, +0.034, -0.200 |
| **summary** | -0.0012 | 0.0121 | 0.006032 | 0.0339 | 0.0558 | -0.074, -0.051, +0.010, -0.043, +0.142, +0.008 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t +0.0005, SE_t 0.0655

**Q5: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.1216 | 0.0660 | 0.1086 |
| hassan | +0.0066 | 0.0779 | 0.1281 |
| paksign | -0.0858 | 0.0581 | 0.0955 |
| hfad_t | -0.0503 | 0.0250 | 0.0411 |
| hassan_t | -0.0503 | 0.0716 | 0.1178 |
| p205 | +0.0441 | 0.0899 | 0.1478 |
| p205_cut | +0.0322 | 0.0638 | 0.1049 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f -0.0189 (SE 0.0437, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0142 (SE 0.0335, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = UNCLEAR; Q5 = UNCLEAR (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.0447 (harm below -0.1622)
- paksign all-words top-1, rep - ctrl: +0.0008 (harm below -0.0973)
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **+0.0201** (SE 0.0668 = sqrt(boot 0.0106^2 + seed max(0.026079, 0.00042) / 6); threshold 1.645 SE = 0.1098; reliably detected: 0.1663)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0466 | 0.0174 | 0.051264 | 0.0941 | 0.1547 | +0.193, +0.024, -0.154, +0.319, -0.275, +0.174 |
| paksign | -0.0063 | 0.0116 | 0.017877 | 0.0558 | 0.0918 | +0.189, -0.020, -0.046, -0.081, -0.185, +0.103 |
| **summary** | +0.0201 | 0.0106 | 0.026079 | 0.0668 | 0.1098 | +0.191, +0.002, -0.100, +0.119, -0.230, +0.139 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.1226 | +0.0396 |
| P1 | +0.0064 | -0.0450 |
| P2 | +0.0211 | -0.0449 |
| P3 | +0.0185 | -0.0605 |
| P4 | +0.0064 | -0.0295 |
| P5 | -0.0064 | -0.0302 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.098 | 0.089 | 0.454 | 0.112 | 0.118 | 0.118 | 0.117 |
| dup | 0.087 | 0.093 | 0.443 | 0.117 | 0.098 | 0.120 | 0.127 |
| rep | 0.093 | 0.110 | 0.465 | 0.115 | 0.142 | - | - |
| pair | 0.090 | 0.077 | 0.480 | 0.112 | 0.142 | 0.122 | 0.102 |
| pair_t | 0.092 | 0.118 | 0.403 | 0.092 | 0.102 | 0.125 | 0.120 |
| dup_t | 0.103 | 0.093 | 0.465 | 0.115 | 0.110 | 0.095 | 0.113 |
| rep_t | 0.098 | 0.065 | 0.427 | 0.137 | 0.126 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | -0.0470 | - | - | -0.0470 |
| different | rep_t - dup_t | 5 | - | -0.0013 | - | -0.0013 |
| same | rep - dup | 46 | 0.1500 | - | 0.0069 | 0.0785 |
| same | rep_t - dup_t | 46 | - | 0.0443 | -0.0479 | -0.0018 |
| variant | rep - dup | 49 | 0.1013 | - | 0.0119 | 0.0566 |
| variant | rep_t - dup_t | 49 | - | 0.0367 | -0.0351 | 0.0008 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.1205 | - | 0.0048 | 0.0626 |
| one | rep_t - dup_t | 65 | - | 0.0269 | -0.0425 | -0.0078 |
| two | rep - dup | 35 | 0.1278 | - | 0.0291 | 0.0785 |
| two | rep_t - dup_t | 35 | - | 0.0705 | -0.0401 | 0.0152 |
