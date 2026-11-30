# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\syn_ties`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `grids\syn_ties_ref`): **reproduction exact**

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

- delta = **-0.0645** (SE 0.0384 = sqrt(boot 0.0350^2 + seed 0.001490 / 6); threshold 1.645 SE = 0.0631; reliably detected: 0.0955)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.1018 | 0.0374 | 0.002272 | 0.0422 | 0.0693 | -0.180, -0.084, -0.071, -0.058, -0.140, -0.077 |
| hassan | -0.0272 | 0.0578 | 0.003710 | 0.0629 | 0.1035 | -0.015, -0.088, -0.107, +0.051, -0.023, +0.019 |
| **summary** | -0.0645 | 0.0350 | 0.001490 | 0.0384 | 0.0631 | -0.098, -0.086, -0.089, -0.004, -0.081, -0.029 |

**Q1: the Tasks extractor costs accuracy**

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.4338 | [0.3812, 0.4859] | 0.3267 | 0.5417 | 0.2971 |
| p205_cut | Tasks (maintainer), cut | 0.4685 | [0.4159, 0.5211] | 0.3517 | 0.5733 | 0.3188 |
| hfad_t | Tasks (ours) | 0.3700 | [0.3179, 0.4244] | 0.2683 | 0.4600 | 0.2708 |
| hfad | legacy | 0.4718 | [0.4201, 0.5246] | 0.3483 | 0.6000 | 0.3785 |
| hassan_t | Tasks (ours) | 0.4344 | [0.3520, 0.5176] | 0.3171 | 0.5691 | 0.2963 |
| hassan | legacy | 0.4616 | [0.3816, 0.5416] | 0.3374 | 0.5854 | 0.3981 |
| paksign | PakSign authors' Holistic | 0.5059 | [0.4405, 0.5630] | 0.3954 | 0.6317 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | +0.0638 | 0.0469 |
| extractor (hfad_t - hfad) | -0.1018 | 0.0422 |
| rest frames (p205_cut - p205) | +0.0347 | 0.0441 |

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
| minute | 1.0 | 0.705 | same | two |
| classroom | 1.0 | 0.778 | variant | two |
| examination | 1.0 | 0.792 | same | two |
| pencil | 1.0 | 0.889 | variant | one |
| school | 1.0 | 0.889 | variant | one |
| sharpener | 1.0 | 0.917 | same | two |
| black | 1.0 | 1.000 | same | one |
| grey | 1.0 | 0.783 | same | one |
| pink | 1.0 | 0.754 | same | one |
| brother | 1.0 | 0.694 | same | one |
| girl | 1.0 | 0.764 | variant | one |
| Now | 1.0 | 0.746 | variant | one |
| Urdu | 1.0 | 0.917 | variant | one |
| our | 1.0 | 0.711 | variant | one |
| welcome | 1.0 | 0.833 | variant | two |
| when? | 1.0 | 0.728 | same | one |
| go | 1.0 | 0.806 | variant | two |
| easy | 1.0 | 0.889 | variant | one |
| name | 1.0 | 0.861 | same | one |
| english | 1.0 | 1.000 | variant | one |
| Start | 1.0 | 0.917 | variant | two |
| book | 1.5 | 0.621 | variant | two |
| pen | 1.5 | 0.681 | variant | one |
| elephant | 1.5 | 0.610 | same | one |
| wrong | 1.5 | 0.694 | different | two |
| eight | 1.5 | 0.667 | variant | one |
| Week | 1.5 | 0.628 | variant | one |
| night | 2.0 | 0.512 | variant | two |
| calculator | 2.0 | 0.530 | variant | two |
| wait | 2.0 | 0.607 | variant | two |
| library | 2.5 | 0.597 | variant | one |
| Airplane | 2.5 | 0.568 | variant | one |
| beautiful | 2.5 | 0.576 | same | one |
| university | 3.0 | 0.399 | same | two |
| month | 3.0 | 0.515 | same | one |
| blue | 3.0 | 0.500 | same | one |
| white | 3.0 | 0.492 | variant | one |
| mother | 3.0 | 0.476 | same | one |
| science | 3.0 | 0.415 | variant | one |
| Garden | 3.0 | 0.477 | same | one |
| busy | 3.0 | 0.491 | variant | two |
| TRUE | 3.0 | 0.465 | variant | one |
| day | 3.5 | 0.394 | same | two |
| desk | 3.5 | 0.539 | same | two |
| red | 3.5 | 0.376 | same | one |
| come | 3.5 | 0.477 | variant | one |
| five | 3.5 | 0.476 | variant | one |
| daughter | 4.0 | 0.271 | variant | two |
| people | 4.0 | 0.438 | same | two |
| first | 4.5 | 0.540 | variant | one |
| teacher | 4.5 | 0.454 | same | one |
| son | 5.0 | 0.460 | variant | one |
| cow | 5.0 | 0.316 | variant | one |
| evening | 5.5 | 0.232 | same | one |
| here | 5.5 | 0.325 | variant | one |
| Friday | 6.0 | 0.304 | same | two |
| notebook | 6.0 | 0.222 | same | one |
| doctor | 6.0 | 0.329 | variant | one |
| we | 7.0 | 0.305 | same | one |
| make | 7.0 | 0.444 | same | two |
| See | 7.0 | 0.202 | same | one |
| One | 7.5 | 0.533 | variant | one |
| Four | 7.5 | 0.318 | variant | one |
| give | 8.0 | 0.402 | same | one |
| Good | 8.0 | 0.414 | same | one |
| boy | 8.5 | 0.397 | variant | one |
| timetable | 8.5 | 0.281 | variant | one |
| sister | 10.0 | 0.091 | same | one |
| brown | 10.5 | 0.301 | variant | two |
| dog | 11.5 | 0.156 | variant | two |
| new | 11.5 | 0.385 | same | two |
| work | 12.5 | 0.298 | same | one |
| Six | 12.5 | 0.265 | variant | one |
| student | 14.5 | 0.245 | same | two |
| Cartoon | 15.0 | 0.234 | same | two |
| nine | 15.0 | 0.294 | variant | one |
| Tomorrow | 15.0 | 0.172 | variant | one |
| husband | 15.5 | 0.116 | same | two |
| seven | 16.0 | 0.258 | same | one |
| Peacock | 16.5 | 0.092 | variant | two |
| who? | 17.0 | 0.097 | same | one |
| you | 17.5 | 0.083 | same | one |
| wife | 19.0 | 0.097 | same | two |
| today | 20.0 | 0.280 | same | one |
| fail | 21.0 | 0.057 | same | one |
| how? | 21.5 | 0.043 | different | two |
| help | 24.0 | 0.064 | same | two |
| yellow | 27.0 | 0.040 | same | one |
| what? | 29.5 | 0.354 | variant | one |
| mine | 30.5 | 0.037 | different | one |
| crow | 33.0 | 0.216 | same | two |
| all | 35.0 | 0.096 | variant | two |
| 10 | 38.5 | 0.349 | same | one |
| year | 42.0 | 0.152 | different | two |
| morning | 49.0 | 0.021 | variant | one |
| do | 54.0 | 0.022 | variant | one |
| difficult | 57.5 | 0.025 | same | one |
| principal | 63.0 | 0.022 | variant | two |
| House | 66.0 | 0.061 | variant | two |
| walk | 82.0 | 0.014 | different | one |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.4838 | 0.4702 | 0.4718 | 0.3483 | 0.6000 | 0.3785 | 0.4616 | 0.3374 | 0.5854 | 0.3981 | 0.5059 | 0.3954 | 0.6317 | 0.5917 | 0.3700 | 0.2683 | 0.4600 | 0.2708 | 0.4344 | 0.3171 | 0.5691 | 0.2963 | 0.4338 | 0.3267 | 0.5417 | 0.2971 | 0.4685 | 0.3517 | 0.5733 | 0.3188 |
| dup | 0.4923 | 0.4598 | 0.4677 | 0.3433 | 0.6000 | 0.3681 | 0.4677 | 0.3537 | 0.6016 | 0.3426 | 0.5169 | 0.4093 | 0.6335 | 0.6048 | 0.4220 | 0.3133 | 0.5300 | 0.3611 | 0.4027 | 0.2602 | 0.5610 | 0.2593 | 0.4023 | 0.2883 | 0.5167 | 0.2500 | 0.4579 | 0.3417 | 0.5800 | 0.3261 |
| rep | 0.5682 | 0.4809 | 0.4650 | 0.3517 | 0.5883 | 0.3819 | 0.5605 | 0.4512 | 0.6789 | 0.4815 | 0.5760 | 0.4642 | 0.6905 | 0.6584 | 0.4301 | 0.3200 | 0.5483 | 0.3403 | 0.3859 | 0.2520 | 0.5366 | 0.2963 | - | - | - | - | - | - | - | - |
| pair | 0.4955 | 0.4727 | 0.4627 | 0.3367 | 0.5917 | 0.3750 | 0.4786 | 0.3699 | 0.5976 | 0.4074 | 0.5124 | 0.4065 | 0.6242 | 0.5913 | 0.4352 | 0.3217 | 0.5600 | 0.3368 | 0.4331 | 0.3049 | 0.5772 | 0.3148 | 0.4285 | 0.3167 | 0.5500 | 0.2862 | 0.4646 | 0.3450 | 0.5933 | 0.3152 |
| pair_t | 0.4985 | 0.4552 | 0.4817 | 0.3700 | 0.5950 | 0.3889 | 0.4908 | 0.3862 | 0.5894 | 0.4074 | 0.5061 | 0.3921 | 0.6325 | 0.5996 | 0.4159 | 0.3017 | 0.5383 | 0.3090 | 0.4043 | 0.2683 | 0.5488 | 0.2963 | 0.4294 | 0.3117 | 0.5533 | 0.2935 | 0.4647 | 0.3550 | 0.5733 | 0.3333 |
| dup_t | 0.5005 | 0.4786 | 0.4717 | 0.3567 | 0.5933 | 0.3889 | 0.4846 | 0.3780 | 0.5935 | 0.3981 | 0.5164 | 0.4093 | 0.6224 | 0.5921 | 0.4160 | 0.2983 | 0.5417 | 0.3090 | 0.4409 | 0.3293 | 0.5732 | 0.3426 | 0.4133 | 0.2900 | 0.5433 | 0.2681 | 0.4820 | 0.3850 | 0.5733 | 0.3732 |
| rep_t | 0.4874 | 0.4602 | 0.4955 | 0.3833 | 0.6167 | 0.4271 | 0.4811 | 0.3740 | 0.6138 | 0.3704 | 0.4936 | 0.3857 | 0.6111 | 0.5743 | 0.4013 | 0.2867 | 0.5200 | 0.2778 | 0.4267 | 0.3008 | 0.5610 | 0.3148 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 20980 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **+0.0759** (SE 0.0175 = sqrt(boot 0.0130^2 + seed max(0.000816, 0.00042) / 6); threshold 1.645 SE = 0.0288; reliably detected: 0.0435)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0928 | 0.0225 | 0.002659 | 0.0308 | 0.0506 | +0.051, +0.134, +0.162, +0.118, +0.052, +0.041 |
| paksign | +0.0590 | 0.0135 | 0.000926 | 0.0184 | 0.0302 | +0.093, +0.044, +0.068, +0.043, +0.091, +0.015 |
| **summary** | +0.0759 | 0.0130 | 0.000816 | 0.0175 | 0.0288 | +0.072, +0.089, +0.115, +0.080, +0.072, +0.028 |

- hfad (same dictionary as the added signer; no part in any rule): d_t -0.0027, SE_t 0.0121

**Q3: HELPED**

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **-0.0185** (SE 0.0146 = sqrt(boot 0.0111^2 + seed max(0.000539, 0.000522) / 6); threshold 1.645 SE = 0.0240; reliably detected: 0.0364)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | -0.0142 | 0.0186 | 0.002599 | 0.0279 | 0.0459 | -0.030, -0.009, +0.063, -0.038, +0.016, -0.087 |
| paksign | -0.0227 | 0.0118 | 0.000375 | 0.0142 | 0.0234 | -0.010, -0.017, -0.054, -0.000, -0.019, -0.036 |
| **summary** | -0.0185 | 0.0111 | 0.000539 | 0.0146 | 0.0240 | -0.020, -0.013, +0.004, -0.019, -0.001, -0.062 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t -0.0147, SE_t 0.0175

**Q5: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0190 | 0.0185 | 0.0304 |
| hassan | +0.0123 | 0.0247 | 0.0407 |
| paksign | -0.0063 | 0.0165 | 0.0271 |
| hfad_t | -0.0192 | 0.0227 | 0.0374 |
| hassan_t | -0.0288 | 0.0270 | 0.0444 |
| p205 | +0.0009 | 0.0206 | 0.0340 |
| p205_cut | +0.0002 | 0.0181 | 0.0297 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f -0.0157 (SE 0.0138, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0083 (SE 0.0092, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = HELPED; Q5 = UNCLEAR (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.1138 (harm below -0.0798)
- paksign all-words top-1, rep - ctrl: +0.0689 (harm below -0.0366)
- **person205 joins the training recipe**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **+0.0845** (SE 0.0147 = sqrt(boot 0.0120^2 + seed max(0.000435, 0.00042) / 6); threshold 1.645 SE = 0.0241; reliably detected: 0.0365)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.0989 | 0.0193 | 0.001875 | 0.0262 | 0.0431 | +0.101, +0.145, +0.076, +0.157, +0.056, +0.059 |
| paksign | +0.0700 | 0.0152 | 0.000166 | 0.0161 | 0.0265 | +0.090, +0.067, +0.062, +0.058, +0.082, +0.061 |
| **summary** | +0.0845 | 0.0120 | 0.000435 | 0.0147 | 0.0241 | +0.095, +0.106, +0.069, +0.107, +0.069, +0.060 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.0928 | -0.0142 |
| P1 | +0.0388 | -0.0137 |
| P2 | +0.0805 | -0.0405 |
| P3 | +0.0732 | -0.0222 |
| P4 | +0.0534 | -0.0062 |
| P5 | +0.0493 | -0.0309 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.090 | 0.081 | 0.380 | 0.103 | 0.126 | 0.097 | 0.105 |
| dup | 0.087 | 0.081 | 0.381 | 0.105 | 0.081 | 0.118 | 0.103 |
| rep | 0.070 | 0.098 | 0.449 | 0.112 | 0.110 | - | - |
| pair | 0.087 | 0.081 | 0.402 | 0.100 | 0.130 | 0.108 | 0.115 |
| pair_t | 0.095 | 0.130 | 0.369 | 0.098 | 0.102 | 0.113 | 0.125 |
| dup_t | 0.085 | 0.106 | 0.397 | 0.117 | 0.106 | 0.100 | 0.123 |
| rep_t | 0.075 | 0.061 | 0.371 | 0.120 | 0.122 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | -0.2014 | - | - | -0.2014 |
| different | rep_t - dup_t | 5 | - | -0.0214 | - | -0.0214 |
| same | rep - dup | 46 | 0.1191 | - | 0.0503 | 0.0847 |
| same | rep_t - dup_t | 46 | - | -0.0107 | -0.0273 | -0.0190 |
| variant | rep - dup | 49 | 0.0793 | - | 0.0696 | 0.0744 |
| variant | rep_t - dup_t | 49 | - | -0.0177 | -0.0173 | -0.0175 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.1041 | - | 0.0571 | 0.0806 |
| one | rep_t - dup_t | 65 | - | -0.0146 | -0.0231 | -0.0188 |
| two | rep - dup | 35 | 0.0656 | - | 0.0679 | 0.0668 |
| two | rep_t - dup_t | 35 | - | -0.0133 | -0.0211 | -0.0172 |
