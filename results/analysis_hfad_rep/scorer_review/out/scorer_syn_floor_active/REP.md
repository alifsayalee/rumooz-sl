# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\syn_floor_active`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `grids\syn_floor_active_ref`): **reproduction exact**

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

- delta = **-0.0570** (SE 0.0411 = sqrt(boot 0.0356^2 + seed 0.002513 / 6); threshold 1.645 SE = 0.0676; reliably detected: 0.1023)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0374 | 0.0387 | 0.003981 | 0.0465 | 0.0765 | -0.070, -0.024, +0.026, -0.039, -0.142, +0.024 |
| hassan | -0.0765 | 0.0580 | 0.004911 | 0.0647 | 0.1064 | -0.104, -0.194, -0.070, -0.058, -0.051, +0.018 |
| **summary** | -0.0570 | 0.0356 | 0.002513 | 0.0411 | 0.0676 | -0.087, -0.109, -0.022, -0.048, -0.096, +0.021 |

**Q1: no clear extractor effect** (not "no effect": the smallest effect this test reliably detects is 0.1023 RR)

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.4241 | [0.3690, 0.4777] | 0.3117 | 0.5467 | 0.2826 |
| p205_cut | Tasks (maintainer), cut | 0.4562 | [0.4000, 0.5121] | 0.3517 | 0.5733 | 0.3152 |
| hfad_t | Tasks (ours) | 0.4200 | [0.3645, 0.4758] | 0.3200 | 0.5217 | 0.3438 |
| hfad | legacy | 0.4574 | [0.4034, 0.5117] | 0.3383 | 0.5850 | 0.3750 |
| hassan_t | Tasks (ours) | 0.4099 | [0.3251, 0.4971] | 0.2886 | 0.5325 | 0.3333 |
| hassan | legacy | 0.4865 | [0.4010, 0.5729] | 0.3780 | 0.6016 | 0.3981 |
| paksign | PakSign authors' Holistic | 0.5075 | [0.4454, 0.5629] | 0.4020 | 0.6232 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | +0.0041 | 0.0472 |
| extractor (hfad_t - hfad) | -0.0374 | 0.0465 |
| rest frames (p205_cut - p205) | +0.0321 | 0.0411 |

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
| minute | 1.0 | 0.728 | same | two |
| book | 1.0 | 0.743 | variant | two |
| classroom | 1.0 | 0.778 | variant | two |
| examination | 1.0 | 0.732 | same | two |
| school | 1.0 | 0.806 | variant | one |
| sharpener | 1.0 | 0.889 | same | two |
| black | 1.0 | 1.000 | same | one |
| grey | 1.0 | 0.741 | same | one |
| pink | 1.0 | 0.844 | same | one |
| brother | 1.0 | 0.722 | same | one |
| girl | 1.0 | 0.917 | variant | one |
| Now | 1.0 | 0.867 | variant | one |
| elephant | 1.0 | 0.684 | same | one |
| Urdu | 1.0 | 0.875 | variant | one |
| our | 1.0 | 0.703 | variant | one |
| welcome | 1.0 | 0.917 | variant | two |
| when? | 1.0 | 0.765 | same | one |
| go | 1.0 | 0.833 | variant | two |
| beautiful | 1.0 | 0.765 | same | one |
| easy | 1.0 | 0.806 | variant | one |
| wrong | 1.0 | 0.742 | different | two |
| name | 1.0 | 0.783 | same | one |
| english | 1.0 | 1.000 | variant | one |
| Start | 1.0 | 0.889 | variant | two |
| pen | 1.5 | 0.644 | variant | one |
| pencil | 1.5 | 0.690 | variant | one |
| busy | 1.5 | 0.617 | variant | two |
| five | 1.5 | 0.642 | variant | one |
| library | 2.0 | 0.608 | variant | one |
| night | 2.0 | 0.521 | variant | two |
| son | 2.0 | 0.440 | variant | one |
| wait | 2.0 | 0.607 | variant | two |
| Airplane | 2.5 | 0.501 | variant | one |
| calculator | 2.5 | 0.484 | variant | two |
| Garden | 2.5 | 0.449 | same | one |
| eight | 2.5 | 0.584 | variant | one |
| notebook | 3.0 | 0.479 | same | one |
| white | 3.0 | 0.571 | variant | one |
| doctor | 3.0 | 0.378 | variant | one |
| Week | 3.0 | 0.559 | variant | one |
| university | 3.5 | 0.502 | same | two |
| month | 3.5 | 0.433 | same | one |
| first | 3.5 | 0.478 | variant | one |
| come | 3.5 | 0.481 | variant | one |
| desk | 4.0 | 0.536 | same | two |
| boy | 4.0 | 0.352 | variant | one |
| mother | 4.0 | 0.218 | same | one |
| One | 4.0 | 0.538 | variant | one |
| day | 4.5 | 0.356 | same | two |
| evening | 4.5 | 0.310 | same | one |
| blue | 5.0 | 0.336 | same | one |
| daughter | 5.0 | 0.285 | variant | two |
| Friday | 5.5 | 0.215 | same | two |
| new | 5.5 | 0.416 | same | two |
| cow | 6.0 | 0.248 | variant | one |
| give | 6.0 | 0.315 | same | one |
| TRUE | 6.0 | 0.371 | variant | one |
| Tomorrow | 6.0 | 0.251 | variant | one |
| science | 6.5 | 0.237 | variant | one |
| people | 7.0 | 0.406 | same | two |
| teacher | 8.0 | 0.305 | same | one |
| red | 8.5 | 0.241 | same | one |
| here | 8.5 | 0.285 | variant | one |
| seven | 9.5 | 0.273 | same | one |
| Four | 10.0 | 0.389 | variant | one |
| brown | 11.0 | 0.169 | variant | two |
| nine | 11.5 | 0.324 | variant | one |
| make | 12.0 | 0.431 | same | two |
| Good | 12.0 | 0.438 | same | one |
| timetable | 12.5 | 0.263 | variant | one |
| work | 13.0 | 0.380 | same | one |
| See | 13.0 | 0.098 | same | one |
| student | 14.0 | 0.370 | same | two |
| Cartoon | 14.0 | 0.222 | same | two |
| dog | 15.5 | 0.168 | variant | two |
| help | 16.5 | 0.081 | same | two |
| today | 17.5 | 0.243 | same | one |
| who? | 17.5 | 0.129 | same | one |
| Six | 18.0 | 0.097 | variant | one |
| wife | 18.5 | 0.217 | same | two |
| what? | 21.0 | 0.243 | variant | one |
| we | 22.0 | 0.190 | same | one |
| all | 24.5 | 0.171 | variant | two |
| yellow | 25.5 | 0.078 | same | one |
| Peacock | 26.5 | 0.139 | variant | two |
| fail | 27.0 | 0.069 | same | one |
| 10 | 27.5 | 0.185 | same | one |
| you | 28.5 | 0.083 | same | one |
| husband | 29.0 | 0.096 | same | two |
| sister | 35.0 | 0.051 | same | one |
| mine | 35.0 | 0.032 | different | one |
| crow | 36.0 | 0.117 | same | two |
| year | 39.5 | 0.084 | different | two |
| how? | 47.0 | 0.043 | different | two |
| difficult | 58.5 | 0.024 | same | one |
| morning | 59.5 | 0.018 | variant | one |
| do | 63.5 | 0.016 | variant | one |
| principal | 65.5 | 0.021 | variant | two |
| House | 68.5 | 0.032 | variant | two |
| walk | 91.0 | 0.013 | different | one |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.4970 | 0.4587 | 0.4574 | 0.3383 | 0.5850 | 0.3750 | 0.4865 | 0.3780 | 0.6016 | 0.3981 | 0.5075 | 0.4020 | 0.6232 | 0.6479 | 0.4200 | 0.3200 | 0.5217 | 0.3438 | 0.4099 | 0.2886 | 0.5325 | 0.3333 | 0.4241 | 0.3117 | 0.5467 | 0.2826 | 0.4562 | 0.3517 | 0.5733 | 0.3152 |
| dup | 0.4980 | 0.4622 | 0.4563 | 0.3367 | 0.5817 | 0.3681 | 0.4877 | 0.3780 | 0.5976 | 0.3889 | 0.5083 | 0.4038 | 0.6259 | 0.6527 | 0.4165 | 0.3133 | 0.5217 | 0.3333 | 0.4160 | 0.3008 | 0.5488 | 0.3241 | 0.4221 | 0.3117 | 0.5417 | 0.2790 | 0.4571 | 0.3533 | 0.5750 | 0.3261 |
| rep | 0.5593 | 0.4890 | 0.4594 | 0.3467 | 0.5783 | 0.3819 | 0.5502 | 0.4390 | 0.6748 | 0.4352 | 0.5685 | 0.4632 | 0.6794 | 0.7030 | 0.4175 | 0.3133 | 0.5217 | 0.3333 | 0.4095 | 0.2886 | 0.5325 | 0.3333 | - | - | - | - | - | - | - | - |
| pair | 0.4957 | 0.4630 | 0.4595 | 0.3433 | 0.5867 | 0.3819 | 0.4847 | 0.3740 | 0.6057 | 0.3889 | 0.5067 | 0.4002 | 0.6220 | 0.6473 | 0.4194 | 0.3167 | 0.5200 | 0.3403 | 0.4194 | 0.3049 | 0.5488 | 0.3426 | 0.4246 | 0.3133 | 0.5400 | 0.2826 | 0.4574 | 0.3533 | 0.5717 | 0.3261 |
| pair_t | 0.4970 | 0.4604 | 0.4616 | 0.3450 | 0.5900 | 0.3785 | 0.4859 | 0.3740 | 0.6179 | 0.3704 | 0.5080 | 0.4044 | 0.6210 | 0.6473 | 0.4195 | 0.3183 | 0.5233 | 0.3333 | 0.4127 | 0.2967 | 0.5366 | 0.3426 | 0.4229 | 0.3117 | 0.5450 | 0.2862 | 0.4572 | 0.3517 | 0.5667 | 0.3225 |
| dup_t | 0.4981 | 0.4610 | 0.4601 | 0.3433 | 0.5733 | 0.3819 | 0.4877 | 0.3780 | 0.6057 | 0.3889 | 0.5085 | 0.4032 | 0.6202 | 0.6479 | 0.4196 | 0.3167 | 0.5250 | 0.3368 | 0.4135 | 0.2967 | 0.5488 | 0.3333 | 0.4233 | 0.3133 | 0.5417 | 0.2826 | 0.4627 | 0.3583 | 0.5767 | 0.3297 |
| rep_t | 0.5284 | 0.5212 | 0.4600 | 0.3450 | 0.5833 | 0.3785 | 0.4893 | 0.3821 | 0.6138 | 0.3981 | 0.5674 | 0.4632 | 0.6758 | 0.7012 | 0.4153 | 0.3100 | 0.5267 | 0.3229 | 0.4750 | 0.3496 | 0.6220 | 0.3704 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **+0.0613** (SE 0.0099 = sqrt(boot 0.0053^2 + seed max(0.000085, 0.00042) / 6); threshold 1.645 SE = 0.0163; reliably detected: 0.0247)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0624 | 0.0083 | 0.000318 | 0.0110 | 0.0182 | +0.076, +0.075, +0.051, +0.047, +0.084, +0.042 |
| paksign | +0.0602 | 0.0067 | 0.000006 | 0.0067 | 0.0111 | +0.064, +0.061, +0.061, +0.057, +0.058, +0.060 |
| **summary** | +0.0613 | 0.0053 | 0.000085 | 0.0099 | 0.0163 | +0.070, +0.068, +0.056, +0.052, +0.071, +0.051 |

- hfad (same dictionary as the added signer; no part in any rule): d_t +0.0031, SE_t 0.0036

**Q3: HELPED**

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **+0.0602** (SE 0.0108 = sqrt(boot 0.0054^2 + seed max(0.000059, 0.000522) / 6); threshold 1.645 SE = 0.0177; reliably detected: 0.0269)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | +0.0615 | 0.0096 | 0.000169 | 0.0110 | 0.0181 | +0.056, +0.059, +0.070, +0.075, +0.069, +0.040 |
| paksign | +0.0589 | 0.0053 | 0.000059 | 0.0062 | 0.0101 | +0.065, +0.058, +0.065, +0.047, +0.065, +0.053 |
| **summary** | +0.0602 | 0.0054 | 0.000059 | 0.0108 | 0.0177 | +0.061, +0.059, +0.068, +0.061, +0.067, +0.046 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t -0.0043, SE_t 0.0047

**Q5: HELPED**

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0021 | 0.0035 | 0.0057 |
| hassan | +0.0011 | 0.0113 | 0.0186 |
| paksign | +0.0014 | 0.0039 | 0.0065 |
| hfad_t | +0.0001 | 0.0038 | 0.0062 |
| hassan_t | -0.0067 | 0.0082 | 0.0135 |
| p205 | -0.0017 | 0.0042 | 0.0069 |
| p205_cut | -0.0002 | 0.0037 | 0.0062 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f -0.0028 (SE 0.0028, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0015 (SE 0.0042, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = HELPED; Q5 = HELPED (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.0610 (harm below -0.0351)
- paksign all-words top-1, rep - ctrl: +0.0612 (harm below -0.0155)
- **person205 joins the training recipe**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **+0.0623** (SE 0.0098 = sqrt(boot 0.0050^2 + seed max(0.000116, 0.00042) / 6); threshold 1.645 SE = 0.0161; reliably detected: 0.0243)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0637 | 0.0082 | 0.000411 | 0.0116 | 0.0191 | +0.085, +0.051, +0.046, +0.047, +0.093, +0.059 |
| paksign | +0.0610 | 0.0059 | 0.000006 | 0.0060 | 0.0099 | +0.064, +0.059, +0.058, +0.063, +0.061, +0.062 |
| **summary** | +0.0623 | 0.0050 | 0.000116 | 0.0098 | 0.0161 | +0.074, +0.055, +0.052, +0.055, +0.077, +0.060 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.0624 | +0.0615 |
| P1 | +0.0575 | +0.0606 |
| P2 | +0.0593 | +0.0489 |
| P3 | +0.0781 | +0.0663 |
| P4 | +0.0462 | +0.0569 |
| P5 | +0.0599 | +0.0619 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.083 | 0.098 | 0.462 | 0.115 | 0.098 | 0.120 | 0.110 |
| dup | 0.083 | 0.098 | 0.462 | 0.117 | 0.098 | 0.127 | 0.103 |
| rep | 0.082 | 0.098 | 0.520 | 0.115 | 0.102 | - | - |
| pair | 0.085 | 0.098 | 0.460 | 0.117 | 0.093 | 0.122 | 0.110 |
| pair_t | 0.080 | 0.102 | 0.465 | 0.115 | 0.106 | 0.123 | 0.113 |
| dup_t | 0.085 | 0.093 | 0.464 | 0.120 | 0.102 | 0.120 | 0.110 |
| rep_t | 0.082 | 0.089 | 0.518 | 0.122 | 0.106 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | 0.0833 | - | - | 0.0833 |
| different | rep_t - dup_t | 5 | - | 0.0212 | - | 0.0212 |
| same | rep - dup | 46 | 0.0816 | - | 0.0631 | 0.0723 |
| same | rep_t - dup_t | 46 | - | 0.0610 | 0.0634 | 0.0622 |
| variant | rep - dup | 49 | 0.0401 | - | 0.0567 | 0.0484 |
| variant | rep_t - dup_t | 49 | - | 0.0641 | 0.0536 | 0.0589 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.0672 | - | 0.0617 | 0.0645 |
| one | rep_t - dup_t | 65 | - | 0.0648 | 0.0599 | 0.0623 |
| two | rep - dup | 35 | 0.0509 | - | 0.0533 | 0.0521 |
| two | rep_t - dup_t | 35 | - | 0.0536 | 0.0546 | 0.0541 |
