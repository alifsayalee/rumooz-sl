# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\nb_harm_above`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `grids\nb_harm_above_ref`): **reproduction exact**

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

- delta = **-0.0332** (SE 0.0380 = sqrt(boot 0.0237^2 + seed 0.005295 / 6); threshold 1.645 SE = 0.0625; reliably detected: 0.0946)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0844 | 0.0255 | 0.010368 | 0.0487 | 0.0802 | -0.216, +0.013, -0.162, +0.034, -0.137, -0.038 |
| hassan | +0.0180 | 0.0396 | 0.009303 | 0.0559 | 0.0919 | +0.084, -0.024, +0.012, +0.036, -0.140, +0.140 |
| **summary** | -0.0332 | 0.0237 | 0.005295 | 0.0380 | 0.0625 | -0.066, -0.006, -0.075, +0.035, -0.139, +0.051 |

**Q1: no clear extractor effect** (not "no effect": the smallest effect this test reliably detects is 0.0946 RR)

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.3575 | [0.3252, 0.3891] | 0.2383 | 0.4717 | 0.2319 |
| p205_cut | Tasks (maintainer), cut | 0.4077 | [0.3751, 0.4406] | 0.2750 | 0.5617 | 0.2681 |
| hfad_t | Tasks (ours) | 0.3414 | [0.3072, 0.3751] | 0.2183 | 0.4617 | 0.2153 |
| hfad | legacy | 0.4257 | [0.3890, 0.4625] | 0.2867 | 0.5967 | 0.2986 |
| hassan_t | Tasks (ours) | 0.3980 | [0.3477, 0.4496] | 0.2561 | 0.5203 | 0.2500 |
| hassan | legacy | 0.3801 | [0.3278, 0.4347] | 0.2358 | 0.5041 | 0.2500 |
| paksign | PakSign authors' Holistic | 0.6867 | [0.6429, 0.7220] | 0.5653 | 0.8410 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | +0.0161 | 0.0537 |
| extractor (hfad_t - hfad) | -0.0844 | 0.0487 |
| rest frames (p205_cut - p205) | +0.0502 | 0.0520 |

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
| girl | 1.0 | 0.692 | variant | one |
| when? | 1.0 | 0.725 | same | one |
| easy | 1.0 | 0.704 | variant | one |
| name | 1.0 | 0.723 | same | one |
| grey | 1.5 | 0.649 | same | one |
| pink | 1.5 | 0.596 | same | one |
| wait | 1.5 | 0.624 | variant | two |
| Start | 1.5 | 0.654 | variant | two |
| minute | 2.0 | 0.568 | same | two |
| classroom | 2.0 | 0.545 | variant | two |
| pen | 2.0 | 0.600 | variant | one |
| sister | 2.0 | 0.550 | same | one |
| Urdu | 2.0 | 0.596 | variant | one |
| sharpener | 2.5 | 0.486 | same | two |
| brother | 2.5 | 0.485 | same | one |
| Airplane | 2.5 | 0.564 | variant | one |
| mother | 2.5 | 0.567 | same | one |
| elephant | 2.5 | 0.568 | same | one |
| science | 2.5 | 0.472 | variant | one |
| Friday | 3.0 | 0.386 | same | two |
| black | 3.0 | 0.402 | same | one |
| calculator | 3.0 | 0.487 | variant | two |
| our | 3.0 | 0.467 | variant | one |
| Garden | 3.0 | 0.459 | same | one |
| english | 3.0 | 0.435 | variant | one |
| examination | 3.5 | 0.489 | same | two |
| pencil | 3.5 | 0.472 | variant | one |
| dog | 3.5 | 0.464 | variant | two |
| wrong | 3.5 | 0.375 | different | two |
| school | 4.0 | 0.555 | variant | one |
| husband | 4.0 | 0.314 | same | two |
| busy | 4.0 | 0.441 | variant | two |
| desk | 4.5 | 0.332 | same | two |
| go | 4.5 | 0.399 | variant | two |
| One | 4.5 | 0.427 | variant | one |
| night | 5.0 | 0.446 | variant | two |
| people | 5.0 | 0.433 | same | two |
| how? | 5.0 | 0.443 | different | two |
| TRUE | 5.0 | 0.416 | variant | one |
| five | 5.0 | 0.301 | variant | one |
| book | 5.5 | 0.442 | variant | two |
| cow | 5.5 | 0.318 | variant | one |
| we | 5.5 | 0.334 | same | one |
| welcome | 5.5 | 0.422 | variant | two |
| eight | 5.5 | 0.347 | variant | one |
| blue | 6.0 | 0.345 | same | one |
| son | 6.0 | 0.451 | variant | one |
| you | 6.0 | 0.286 | same | one |
| come | 6.5 | 0.184 | variant | one |
| red | 7.0 | 0.308 | same | one |
| teacher | 7.0 | 0.406 | same | one |
| Week | 7.0 | 0.268 | variant | one |
| month | 7.5 | 0.332 | same | one |
| See | 7.5 | 0.207 | same | one |
| university | 8.0 | 0.253 | same | two |
| boy | 8.0 | 0.313 | variant | one |
| beautiful | 8.0 | 0.395 | same | one |
| library | 8.5 | 0.415 | variant | one |
| day | 8.5 | 0.263 | same | two |
| today | 8.5 | 0.300 | same | one |
| all | 8.5 | 0.396 | variant | two |
| make | 8.5 | 0.412 | same | two |
| evening | 9.0 | 0.139 | same | one |
| brown | 9.0 | 0.350 | variant | two |
| first | 9.0 | 0.380 | variant | one |
| Cartoon | 9.0 | 0.278 | same | two |
| daughter | 9.5 | 0.187 | variant | two |
| Four | 9.5 | 0.302 | variant | one |
| give | 10.0 | 0.120 | same | one |
| new | 10.0 | 0.379 | same | two |
| here | 10.0 | 0.310 | variant | one |
| Peacock | 10.5 | 0.175 | variant | two |
| yellow | 11.0 | 0.094 | same | one |
| timetable | 11.5 | 0.265 | variant | one |
| Good | 11.5 | 0.312 | same | one |
| notebook | 12.5 | 0.085 | same | one |
| white | 12.5 | 0.176 | variant | one |
| doctor | 12.5 | 0.094 | variant | one |
| difficult | 12.5 | 0.140 | same | one |
| crow | 12.5 | 0.261 | same | two |
| seven | 13.0 | 0.294 | same | one |
| Now | 13.5 | 0.289 | variant | one |
| Six | 13.5 | 0.264 | variant | one |
| 10 | 15.0 | 0.382 | same | one |
| wife | 16.0 | 0.291 | same | two |
| morning | 18.0 | 0.075 | variant | one |
| fail | 18.0 | 0.088 | same | one |
| who? | 18.5 | 0.115 | same | one |
| help | 19.5 | 0.077 | same | two |
| nine | 21.0 | 0.274 | variant | one |
| Tomorrow | 21.0 | 0.206 | variant | one |
| work | 22.0 | 0.263 | same | one |
| student | 23.0 | 0.230 | same | two |
| do | 23.5 | 0.050 | variant | one |
| what? | 25.0 | 0.356 | variant | one |
| walk | 26.0 | 0.053 | different | one |
| mine | 28.5 | 0.042 | different | one |
| principal | 29.5 | 0.115 | variant | two |
| House | 33.0 | 0.266 | variant | two |
| year | 45.5 | 0.263 | different | two |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.5334 | 0.5424 | 0.4257 | 0.2867 | 0.5967 | 0.2986 | 0.3801 | 0.2358 | 0.5041 | 0.2500 | 0.6867 | 0.5653 | 0.8410 | 0.8390 | 0.3414 | 0.2183 | 0.4617 | 0.2153 | 0.3980 | 0.2561 | 0.5203 | 0.2500 | 0.3575 | 0.2383 | 0.4717 | 0.2319 | 0.4077 | 0.2750 | 0.5617 | 0.2681 |
| dup | 0.3843 | 0.3873 | 0.4064 | 0.2717 | 0.5550 | 0.2951 | 0.3266 | 0.1870 | 0.4715 | 0.1759 | 0.4420 | 0.3079 | 0.5903 | 0.6333 | 0.3903 | 0.2617 | 0.5200 | 0.2812 | 0.3325 | 0.2073 | 0.4512 | 0.2222 | 0.3191 | 0.1983 | 0.4267 | 0.1775 | 0.3920 | 0.2650 | 0.5200 | 0.2609 |
| rep | 0.5794 | 0.4356 | 0.3885 | 0.2583 | 0.5183 | 0.2639 | 0.5470 | 0.4065 | 0.7236 | 0.3704 | 0.6118 | 0.4893 | 0.7604 | 0.7719 | 0.4269 | 0.2883 | 0.5767 | 0.3160 | 0.2595 | 0.1301 | 0.3780 | 0.1481 | - | - | - | - | - | - | - | - |
| pair | 0.3911 | 0.4069 | 0.3719 | 0.2533 | 0.4883 | 0.2812 | 0.3261 | 0.2073 | 0.4350 | 0.2130 | 0.4561 | 0.3192 | 0.6022 | 0.6220 | 0.3923 | 0.2533 | 0.5350 | 0.2708 | 0.3577 | 0.2236 | 0.5081 | 0.2222 | 0.3346 | 0.2083 | 0.4650 | 0.2246 | 0.3751 | 0.2333 | 0.5333 | 0.2428 |
| pair_t | 0.3741 | 0.3603 | 0.4306 | 0.3000 | 0.5867 | 0.2951 | 0.3389 | 0.1951 | 0.4837 | 0.2222 | 0.4093 | 0.2768 | 0.5525 | 0.6008 | 0.3638 | 0.2350 | 0.5000 | 0.2222 | 0.3114 | 0.1829 | 0.4350 | 0.1944 | 0.3738 | 0.2483 | 0.5150 | 0.2500 | 0.3968 | 0.2633 | 0.5417 | 0.2681 |
| dup_t | 0.4197 | 0.4270 | 0.3746 | 0.2417 | 0.5167 | 0.2604 | 0.3984 | 0.2602 | 0.5488 | 0.2593 | 0.4411 | 0.3069 | 0.5889 | 0.6192 | 0.3476 | 0.2183 | 0.4817 | 0.2188 | 0.4129 | 0.2927 | 0.5244 | 0.2685 | 0.3404 | 0.2167 | 0.4517 | 0.2283 | 0.3789 | 0.2517 | 0.5017 | 0.2681 |
| rep_t | 0.4273 | 0.3742 | 0.4865 | 0.3467 | 0.6383 | 0.3611 | 0.4679 | 0.3455 | 0.5854 | 0.3056 | 0.3866 | 0.2531 | 0.5285 | 0.5624 | 0.3387 | 0.2067 | 0.4633 | 0.2153 | 0.3619 | 0.2195 | 0.5122 | 0.2037 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **+0.1951** (SE 0.0495 = sqrt(boot 0.0133^2 + seed max(0.013674, 0.00042) / 6); threshold 1.645 SE = 0.0815; reliably detected: 0.1234)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.2204 | 0.0227 | 0.025937 | 0.0696 | 0.1144 | +0.330, +0.200, +0.168, +0.401, -0.059, +0.283 |
| paksign | +0.1697 | 0.0123 | 0.019578 | 0.0584 | 0.0961 | +0.349, -0.035, +0.299, +0.176, +0.136, +0.093 |
| **summary** | +0.1951 | 0.0133 | 0.013674 | 0.0495 | 0.0815 | +0.340, +0.083, +0.233, +0.289, +0.038, +0.188 |

- hfad (same dictionary as the added signer; no part in any rule): d_t -0.0179, SE_t 0.0269

**Q3: HELPED**

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **-0.0528** (SE 0.0230 = sqrt(boot 0.0114^2 + seed max(0.002395, 0.000522) / 6); threshold 1.645 SE = 0.0379; reliably detected: 0.0573)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | -0.0510 | 0.0190 | 0.014547 | 0.0528 | 0.0868 | -0.179, -0.054, +0.005, -0.211, +0.076, +0.056 |
| paksign | -0.0545 | 0.0150 | 0.005080 | 0.0327 | 0.0538 | -0.042, -0.081, -0.098, +0.051, -0.007, -0.150 |
| **summary** | -0.0528 | 0.0114 | 0.002395 | 0.0230 | 0.0379 | -0.110, -0.068, -0.047, -0.080, +0.035, -0.047 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t -0.0089, SE_t 0.0422

**Q5: HURT**

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0587 | 0.0458 | 0.0754 |
| hassan | +0.0128 | 0.0526 | 0.0866 |
| paksign | -0.0468 | 0.0397 | 0.0652 |
| hfad_t | -0.0285 | 0.0212 | 0.0349 |
| hassan_t | -0.0463 | 0.0423 | 0.0695 |
| p205 | +0.0391 | 0.0607 | 0.0998 |
| p205_cut | +0.0217 | 0.0390 | 0.0641 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f -0.0119 (SE 0.0244, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0082 (SE 0.0227, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = HELPED; Q5 = HURT (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.1707 (harm below -0.1198)
- paksign all-words top-1, rep - ctrl: -0.0760 (harm below -0.0735) **HARM**
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **+0.0460** (SE 0.0438 = sqrt(boot 0.0120^2 + seed max(0.010627, 0.00042) / 6); threshold 1.645 SE = 0.0720; reliably detected: 0.1090)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.1669 | 0.0197 | 0.021611 | 0.0632 | 0.1039 | +0.233, +0.135, +0.003, +0.343, -0.004, +0.291 |
| paksign | -0.0749 | 0.0130 | 0.007148 | 0.0369 | 0.0607 | +0.066, -0.102, -0.100, -0.098, -0.185, -0.032 |
| **summary** | +0.0460 | 0.0120 | 0.010627 | 0.0438 | 0.0720 | +0.149, +0.017, -0.048, +0.123, -0.095, +0.130 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.2204 | -0.0510 |
| P1 | +0.1612 | -0.0348 |
| P2 | +0.1866 | -0.0683 |
| P3 | +0.1805 | -0.0695 |
| P4 | +0.1574 | -0.0582 |
| P5 | +0.1630 | -0.0417 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.103 | 0.093 | 0.607 | 0.120 | 0.114 | 0.108 | 0.118 |
| dup | 0.100 | 0.102 | 0.372 | 0.117 | 0.106 | 0.112 | 0.118 |
| rep | 0.097 | 0.093 | 0.546 | 0.120 | 0.142 | - | - |
| pair | 0.103 | 0.089 | 0.398 | 0.112 | 0.142 | 0.120 | 0.097 |
| pair_t | 0.100 | 0.118 | 0.353 | 0.095 | 0.110 | 0.132 | 0.122 |
| dup_t | 0.115 | 0.098 | 0.385 | 0.117 | 0.102 | 0.098 | 0.102 |
| rep_t | 0.117 | 0.057 | 0.338 | 0.145 | 0.142 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | 0.0569 | - | - | 0.0569 |
| different | rep_t - dup_t | 5 | - | 0.0265 | - | 0.0265 |
| same | rep - dup | 46 | 0.2652 | - | 0.1646 | 0.2149 |
| same | rep_t - dup_t | 46 | - | -0.0600 | -0.0537 | -0.0568 |
| variant | rep - dup | 49 | 0.1795 | - | 0.1759 | 0.1777 |
| variant | rep_t - dup_t | 49 | - | -0.0451 | -0.0555 | -0.0503 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.2246 | - | 0.1660 | 0.1953 |
| one | rep_t - dup_t | 65 | - | -0.0620 | -0.0526 | -0.0573 |
| two | rep - dup | 35 | 0.2103 | - | 0.1866 | 0.1985 |
| two | rep_t - dup_t | 35 | - | -0.0245 | -0.0633 | -0.0439 |
