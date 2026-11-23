# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\nb_q4t_above`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `grids\nb_q4t_above_ref`): **reproduction exact**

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

- delta = **-0.0485** (SE 0.0412 = sqrt(boot 0.0354^2 + seed 0.002681 / 6); threshold 1.645 SE = 0.0678; reliably detected: 0.1026)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0875 | 0.0358 | 0.010314 | 0.0548 | 0.0901 | -0.236, -0.014, -0.143, +0.044, -0.130, -0.045 |
| hassan | -0.0095 | 0.0593 | 0.005349 | 0.0664 | 0.1093 | +0.057, -0.066, +0.044, -0.031, -0.117, +0.056 |
| **summary** | -0.0485 | 0.0354 | 0.002681 | 0.0412 | 0.0678 | -0.090, -0.040, -0.050, +0.007, -0.124, +0.006 |

**Q1: no clear extractor effect** (not "no effect": the smallest effect this test reliably detects is 0.1026 RR)

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.3479 | [0.3025, 0.3942] | 0.2383 | 0.4600 | 0.1993 |
| p205_cut | Tasks (maintainer), cut | 0.4318 | [0.3801, 0.4839] | 0.3250 | 0.5450 | 0.2935 |
| hfad_t | Tasks (ours) | 0.3430 | [0.2940, 0.3934] | 0.2417 | 0.4267 | 0.2500 |
| hfad | legacy | 0.4304 | [0.3806, 0.4818] | 0.3033 | 0.5617 | 0.3229 |
| hassan_t | Tasks (ours) | 0.4033 | [0.3201, 0.4887] | 0.2886 | 0.5041 | 0.2870 |
| hassan | legacy | 0.4128 | [0.3382, 0.4891] | 0.2927 | 0.5122 | 0.3148 |
| paksign | PakSign authors' Holistic | 0.4763 | [0.4174, 0.5270] | 0.3644 | 0.6004 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | +0.0049 | 0.0577 |
| extractor (hfad_t - hfad) | -0.0875 | 0.0548 |
| rest frames (p205_cut - p205) | +0.0839 | 0.0522 |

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
| classroom | 1.0 | 0.756 | variant | two |
| sharpener | 1.0 | 0.778 | same | two |
| grey | 1.0 | 0.756 | same | one |
| pink | 1.0 | 0.725 | same | one |
| girl | 1.0 | 0.718 | variant | one |
| Urdu | 1.0 | 0.778 | variant | one |
| when? | 1.0 | 0.725 | same | one |
| go | 1.0 | 0.833 | variant | two |
| easy | 1.0 | 0.715 | variant | one |
| name | 1.0 | 0.746 | same | one |
| english | 1.0 | 0.806 | variant | one |
| Start | 1.0 | 0.875 | variant | two |
| minute | 1.5 | 0.604 | same | two |
| book | 1.5 | 0.597 | variant | two |
| pencil | 1.5 | 0.644 | variant | one |
| welcome | 1.5 | 0.660 | variant | two |
| wait | 1.5 | 0.607 | variant | two |
| school | 2.0 | 0.635 | variant | one |
| black | 2.0 | 0.528 | same | one |
| brother | 2.0 | 0.516 | same | one |
| our | 2.0 | 0.596 | variant | one |
| wrong | 2.0 | 0.479 | different | two |
| examination | 2.5 | 0.608 | same | two |
| Airplane | 2.5 | 0.567 | variant | one |
| Now | 2.5 | 0.569 | variant | one |
| pen | 3.0 | 0.569 | variant | one |
| elephant | 3.0 | 0.481 | same | one |
| beautiful | 3.0 | 0.487 | same | one |
| eight | 3.0 | 0.413 | variant | one |
| Week | 3.5 | 0.377 | variant | one |
| five | 4.0 | 0.453 | variant | one |
| library | 4.5 | 0.461 | variant | one |
| university | 4.5 | 0.359 | same | two |
| first | 4.5 | 0.421 | variant | one |
| come | 4.5 | 0.240 | variant | one |
| busy | 4.5 | 0.433 | variant | two |
| month | 5.0 | 0.449 | same | one |
| desk | 5.0 | 0.323 | same | two |
| calculator | 5.0 | 0.435 | variant | two |
| night | 5.5 | 0.444 | variant | two |
| white | 5.5 | 0.461 | variant | one |
| doctor | 5.5 | 0.224 | variant | one |
| TRUE | 6.0 | 0.402 | variant | one |
| blue | 6.5 | 0.341 | same | one |
| science | 6.5 | 0.285 | variant | one |
| Garden | 6.5 | 0.396 | same | one |
| day | 7.0 | 0.272 | same | two |
| evening | 7.0 | 0.192 | same | one |
| daughter | 7.5 | 0.204 | variant | two |
| mother | 7.5 | 0.231 | same | one |
| One | 8.0 | 0.393 | variant | one |
| Friday | 8.5 | 0.164 | same | two |
| notebook | 8.5 | 0.145 | same | one |
| give | 8.5 | 0.195 | same | one |
| people | 9.5 | 0.275 | same | two |
| son | 9.5 | 0.440 | variant | one |
| cow | 9.5 | 0.172 | variant | one |
| make | 10.0 | 0.324 | same | two |
| new | 10.0 | 0.379 | same | two |
| boy | 11.5 | 0.266 | variant | one |
| we | 12.5 | 0.258 | same | one |
| Four | 13.0 | 0.287 | variant | one |
| Good | 13.0 | 0.219 | same | one |
| teacher | 13.5 | 0.373 | same | one |
| See | 13.5 | 0.117 | same | one |
| red | 14.0 | 0.254 | same | one |
| here | 15.0 | 0.259 | variant | one |
| today | 16.5 | 0.115 | same | one |
| brown | 16.5 | 0.225 | variant | two |
| work | 16.5 | 0.294 | same | one |
| dog | 17.0 | 0.156 | variant | two |
| Cartoon | 19.5 | 0.222 | same | two |
| timetable | 19.5 | 0.230 | variant | one |
| Tomorrow | 19.5 | 0.208 | variant | one |
| Peacock | 20.5 | 0.068 | variant | two |
| nine | 22.0 | 0.274 | variant | one |
| student | 22.5 | 0.230 | same | two |
| seven | 23.0 | 0.142 | same | one |
| you | 23.5 | 0.073 | same | one |
| who? | 23.5 | 0.079 | same | one |
| husband | 24.0 | 0.085 | same | two |
| sister | 24.0 | 0.058 | same | one |
| Six | 24.0 | 0.220 | variant | one |
| how? | 26.0 | 0.035 | different | two |
| yellow | 31.0 | 0.028 | same | one |
| all | 33.0 | 0.065 | variant | two |
| help | 35.5 | 0.048 | same | two |
| fail | 37.5 | 0.045 | same | one |
| mine | 39.0 | 0.031 | different | one |
| wife | 39.5 | 0.067 | same | two |
| 10 | 40.0 | 0.347 | same | one |
| what? | 40.5 | 0.348 | variant | one |
| crow | 41.5 | 0.193 | same | two |
| year | 56.5 | 0.090 | different | two |
| morning | 59.5 | 0.019 | variant | one |
| difficult | 60.5 | 0.021 | same | one |
| do | 64.5 | 0.016 | variant | one |
| principal | 74.0 | 0.017 | variant | two |
| House | 75.0 | 0.036 | variant | two |
| walk | 86.0 | 0.012 | different | one |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.4446 | 0.4398 | 0.4304 | 0.3033 | 0.5617 | 0.3229 | 0.4128 | 0.2927 | 0.5122 | 0.3148 | 0.4763 | 0.3644 | 0.6004 | 0.6323 | 0.3430 | 0.2417 | 0.4267 | 0.2500 | 0.4033 | 0.2886 | 0.5041 | 0.2870 | 0.3479 | 0.2383 | 0.4600 | 0.1993 | 0.4318 | 0.3250 | 0.5450 | 0.2935 |
| dup | 0.4292 | 0.4088 | 0.4245 | 0.3017 | 0.5550 | 0.3299 | 0.3792 | 0.2683 | 0.5041 | 0.2500 | 0.4793 | 0.3723 | 0.5895 | 0.6345 | 0.3791 | 0.2817 | 0.4800 | 0.3160 | 0.3384 | 0.2276 | 0.4472 | 0.2222 | 0.3087 | 0.2083 | 0.4067 | 0.1920 | 0.4121 | 0.2983 | 0.5267 | 0.2609 |
| rep | 0.4181 | 0.3614 | 0.4121 | 0.2983 | 0.5267 | 0.3160 | 0.3890 | 0.2480 | 0.5407 | 0.2500 | 0.4473 | 0.3349 | 0.5691 | 0.5899 | 0.4175 | 0.3100 | 0.5333 | 0.3403 | 0.2755 | 0.1504 | 0.3943 | 0.1759 | - | - | - | - | - | - | - | - |
| pair | 0.4308 | 0.4248 | 0.3841 | 0.2717 | 0.4950 | 0.2986 | 0.3748 | 0.2764 | 0.4756 | 0.3056 | 0.4868 | 0.3776 | 0.5941 | 0.6194 | 0.3811 | 0.2667 | 0.4967 | 0.2882 | 0.3627 | 0.2439 | 0.4837 | 0.2500 | 0.3375 | 0.2233 | 0.4583 | 0.2174 | 0.4012 | 0.2867 | 0.5217 | 0.2609 |
| pair_t | 0.4211 | 0.4125 | 0.4471 | 0.3300 | 0.5750 | 0.3472 | 0.4026 | 0.3008 | 0.4959 | 0.3241 | 0.4396 | 0.3293 | 0.5558 | 0.6004 | 0.4168 | 0.3017 | 0.5367 | 0.3021 | 0.3854 | 0.2480 | 0.5203 | 0.2870 | 0.4189 | 0.3050 | 0.5350 | 0.2790 | 0.4149 | 0.3017 | 0.5267 | 0.2899 |
| dup_t | 0.4616 | 0.4410 | 0.3937 | 0.2783 | 0.5133 | 0.3160 | 0.4471 | 0.3415 | 0.5610 | 0.3426 | 0.4761 | 0.3632 | 0.5879 | 0.6109 | 0.3482 | 0.2433 | 0.4567 | 0.2604 | 0.4058 | 0.2927 | 0.5366 | 0.2963 | 0.3372 | 0.2317 | 0.4267 | 0.2174 | 0.4168 | 0.3150 | 0.5200 | 0.3007 |
| rep_t | 0.4534 | 0.4046 | 0.4826 | 0.3683 | 0.6050 | 0.4062 | 0.4792 | 0.3699 | 0.6138 | 0.3704 | 0.4277 | 0.3184 | 0.5269 | 0.5796 | 0.3364 | 0.2233 | 0.4467 | 0.2188 | 0.3814 | 0.2520 | 0.5244 | 0.2593 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **-0.0111** (SE 0.0434 = sqrt(boot 0.0117^2 + seed max(0.010484, 0.00042) / 6); threshold 1.645 SE = 0.0714; reliably detected: 0.1081)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0098 | 0.0197 | 0.021390 | 0.0629 | 0.1034 | +0.132, +0.030, +0.005, +0.157, -0.254, -0.011 |
| paksign | -0.0320 | 0.0135 | 0.011294 | 0.0454 | 0.0747 | +0.107, -0.173, +0.066, -0.022, -0.055, -0.115 |
| **summary** | -0.0111 | 0.0117 | 0.010484 | 0.0434 | 0.0714 | +0.120, -0.072, +0.036, +0.068, -0.154, -0.063 |

- hfad (same dictionary as the added signer; no part in any rule): d_t -0.0124, SE_t 0.0244

**Q3: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **-0.0364** (SE 0.0198 = sqrt(boot 0.0115^2 + seed max(0.001563, 0.000522) / 6); threshold 1.645 SE = 0.0326; reliably detected: 0.0493)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | -0.0244 | 0.0199 | 0.007195 | 0.0400 | 0.0657 | -0.100, -0.020, +0.026, -0.146, +0.084, +0.010 |
| paksign | -0.0484 | 0.0121 | 0.002804 | 0.0248 | 0.0408 | -0.039, -0.069, -0.071, +0.025, -0.009, -0.126 |
| **summary** | -0.0364 | 0.0115 | 0.001563 | 0.0198 | 0.0326 | -0.070, -0.044, -0.023, -0.061, +0.037, -0.058 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t -0.0118, SE_t 0.0330

**Q5: HURT**

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0629 | 0.0423 | 0.0695 |
| hassan | +0.0279 | 0.0452 | 0.0743 |
| paksign | -0.0472 | 0.0340 | 0.0558 |
| hfad_t | +0.0358 | 0.0219 | 0.0361 |
| hassan_t | +0.0227 | 0.0517 | 0.0850 |
| p205 | +0.0814 | 0.0546 | 0.0899 |
| p205_cut | +0.0137 | 0.0383 | 0.0630 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f +0.0466 (SE 0.0274, no floor) -> **Training on Tasks points helps reading Tasks points**
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0145 (SE 0.0208, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = UNCLEAR; Q5 = HURT (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: -0.0447 (harm below -0.0919)
- paksign all-words top-1, rep - ctrl: -0.0295 (harm below -0.0524)
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **-0.0264** (SE 0.0349 = sqrt(boot 0.0097^2 + seed max(0.006726, 0.00042) / 6); threshold 1.645 SE = 0.0573; reliably detected: 0.0868)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | -0.0239 | 0.0153 | 0.014739 | 0.0519 | 0.0853 | +0.040, -0.008, -0.114, +0.145, -0.204, -0.001 |
| paksign | -0.0290 | 0.0130 | 0.004272 | 0.0297 | 0.0488 | +0.072, -0.036, -0.060, -0.060, -0.111, +0.021 |
| **summary** | -0.0264 | 0.0097 | 0.006726 | 0.0349 | 0.0573 | +0.056, -0.022, -0.087, +0.042, -0.157, +0.010 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.0098 | -0.0244 |
| P1 | -0.0469 | -0.0374 |
| P2 | -0.0090 | -0.0594 |
| P3 | -0.0313 | -0.0712 |
| P4 | -0.0249 | -0.0349 |
| P5 | -0.0479 | -0.0391 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.098 | 0.089 | 0.421 | 0.108 | 0.118 | 0.110 | 0.125 |
| dup | 0.085 | 0.089 | 0.428 | 0.115 | 0.098 | 0.115 | 0.127 |
| rep | 0.087 | 0.106 | 0.404 | 0.120 | 0.134 | - | - |
| pair | 0.092 | 0.081 | 0.443 | 0.110 | 0.138 | 0.123 | 0.102 |
| pair_t | 0.090 | 0.114 | 0.400 | 0.098 | 0.098 | 0.123 | 0.122 |
| dup_t | 0.102 | 0.098 | 0.432 | 0.125 | 0.106 | 0.100 | 0.108 |
| rep_t | 0.095 | 0.061 | 0.388 | 0.137 | 0.134 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | -0.0798 | - | - | -0.0798 |
| different | rep_t - dup_t | 5 | - | -0.0531 | - | -0.0531 |
| same | rep - dup | 46 | 0.0140 | - | -0.0394 | -0.0127 |
| same | rep_t - dup_t | 46 | - | -0.0167 | -0.0516 | -0.0342 |
| variant | rep - dup | 49 | 0.0098 | - | -0.0231 | -0.0066 |
| variant | rep_t - dup_t | 49 | - | -0.0314 | -0.0446 | -0.0380 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.0126 | - | -0.0402 | -0.0138 |
| one | rep_t - dup_t | 65 | - | -0.0334 | -0.0471 | -0.0402 |
| two | rep - dup | 35 | 0.0030 | - | 0.0051 | 0.0041 |
| two | rep_t - dup_t | 35 | - | -0.0028 | -0.0544 | -0.0286 |
