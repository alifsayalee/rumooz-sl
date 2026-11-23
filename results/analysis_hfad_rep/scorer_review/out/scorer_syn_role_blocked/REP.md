# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\syn_role_blocked`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `grids\syn_role_blocked_ref`): **reproduction exact**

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

- delta = **-0.0263** (SE 0.0347 = sqrt(boot 0.0241^2 + seed 0.003756 / 6); threshold 1.645 SE = 0.0572; reliably detected: 0.0865)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0373 | 0.0252 | 0.004073 | 0.0363 | 0.0596 | -0.134, +0.019, +0.012, -0.023, -0.099, +0.000 |
| hassan | -0.0152 | 0.0398 | 0.011678 | 0.0594 | 0.0978 | +0.020, -0.084, -0.139, +0.108, -0.102, +0.105 |
| **summary** | -0.0263 | 0.0241 | 0.003756 | 0.0347 | 0.0572 | -0.057, -0.032, -0.063, +0.043, -0.100, +0.052 |

**Q1: no clear extractor effect** (not "no effect": the smallest effect this test reliably detects is 0.0865 RR)

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.3859 | [0.3510, 0.4194] | 0.2617 | 0.5017 | 0.2645 |
| p205_cut | Tasks (maintainer), cut | 0.3754 | [0.3439, 0.4080] | 0.2367 | 0.5200 | 0.2283 |
| hfad_t | Tasks (ours) | 0.3583 | [0.3234, 0.3935] | 0.2367 | 0.4867 | 0.2361 |
| hfad | legacy | 0.3957 | [0.3610, 0.4305] | 0.2583 | 0.5550 | 0.2812 |
| hassan_t | Tasks (ours) | 0.3593 | [0.3111, 0.4082] | 0.2154 | 0.5000 | 0.2130 |
| hassan | legacy | 0.3745 | [0.3233, 0.4268] | 0.2276 | 0.5041 | 0.2685 |
| paksign | PakSign authors' Holistic | 0.8065 | [0.7706, 0.8413] | 0.7160 | 0.9190 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | +0.0275 | 0.0361 |
| extractor (hfad_t - hfad) | -0.0373 | 0.0363 |
| rest frames (p205_cut - p205) | -0.0105 | 0.0318 |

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
| grey | 1.0 | 0.739 | same | one |
| pink | 1.0 | 0.697 | same | one |
| girl | 1.0 | 0.707 | variant | one |
| Urdu | 1.0 | 0.774 | variant | one |
| when? | 1.0 | 0.703 | same | one |
| easy | 1.0 | 0.728 | variant | one |
| name | 1.0 | 0.733 | same | one |
| classroom | 1.5 | 0.612 | variant | two |
| pen | 1.5 | 0.667 | variant | one |
| elephant | 1.5 | 0.598 | same | one |
| our | 1.5 | 0.607 | variant | one |
| Start | 1.5 | 0.632 | variant | two |
| mother | 2.0 | 0.583 | same | one |
| sister | 2.0 | 0.566 | same | one |
| calculator | 2.0 | 0.530 | variant | two |
| science | 2.0 | 0.562 | variant | one |
| wait | 2.0 | 0.607 | variant | two |
| english | 2.0 | 0.597 | variant | one |
| minute | 2.5 | 0.555 | same | two |
| pencil | 2.5 | 0.516 | variant | one |
| sharpener | 2.5 | 0.496 | same | two |
| Airplane | 2.5 | 0.568 | variant | one |
| busy | 2.5 | 0.496 | variant | two |
| examination | 3.0 | 0.496 | same | two |
| black | 3.0 | 0.436 | same | one |
| brother | 3.0 | 0.472 | same | one |
| dog | 3.0 | 0.490 | variant | two |
| TRUE | 3.0 | 0.461 | variant | one |
| wrong | 3.0 | 0.410 | different | two |
| desk | 3.5 | 0.534 | same | two |
| school | 3.5 | 0.554 | variant | one |
| husband | 3.5 | 0.358 | same | two |
| Garden | 3.5 | 0.459 | same | one |
| go | 3.5 | 0.502 | variant | two |
| night | 4.0 | 0.455 | variant | two |
| red | 4.0 | 0.344 | same | one |
| people | 4.0 | 0.439 | same | two |
| Week | 4.0 | 0.304 | variant | one |
| Friday | 4.5 | 0.464 | same | two |
| blue | 4.5 | 0.380 | same | one |
| cow | 4.5 | 0.358 | variant | one |
| teacher | 4.5 | 0.454 | same | one |
| we | 4.5 | 0.426 | same | one |
| eight | 4.5 | 0.376 | variant | one |
| five | 4.5 | 0.423 | variant | one |
| daughter | 5.0 | 0.214 | variant | two |
| how? | 5.0 | 0.277 | different | two |
| welcome | 5.0 | 0.433 | variant | two |
| month | 5.5 | 0.436 | same | one |
| son | 5.5 | 0.459 | variant | one |
| One | 5.5 | 0.431 | variant | one |
| See | 5.5 | 0.222 | same | one |
| day | 6.0 | 0.278 | same | two |
| here | 6.0 | 0.320 | variant | one |
| university | 6.5 | 0.267 | same | two |
| first | 6.5 | 0.405 | variant | one |
| brown | 7.0 | 0.439 | variant | two |
| you | 7.0 | 0.303 | same | one |
| come | 7.0 | 0.202 | variant | one |
| beautiful | 7.0 | 0.405 | same | one |
| evening | 7.5 | 0.141 | same | one |
| boy | 7.5 | 0.397 | variant | one |
| Cartoon | 7.5 | 0.316 | same | two |
| Four | 7.5 | 0.314 | variant | one |
| library | 8.0 | 0.408 | variant | one |
| Six | 8.0 | 0.280 | variant | one |
| book | 8.5 | 0.437 | variant | two |
| make | 8.5 | 0.413 | same | two |
| all | 9.0 | 0.437 | variant | two |
| timetable | 9.5 | 0.261 | variant | one |
| Good | 9.5 | 0.301 | same | one |
| notebook | 10.5 | 0.101 | same | one |
| wife | 10.5 | 0.247 | same | two |
| difficult | 10.5 | 0.172 | same | one |
| today | 11.0 | 0.297 | same | one |
| crow | 11.0 | 0.377 | same | two |
| Now | 11.5 | 0.324 | variant | one |
| fail | 12.0 | 0.097 | same | one |
| white | 12.0 | 0.292 | variant | one |
| yellow | 13.5 | 0.107 | same | one |
| new | 13.5 | 0.374 | same | two |
| seven | 13.5 | 0.379 | same | one |
| give | 15.0 | 0.205 | same | one |
| Peacock | 15.0 | 0.219 | variant | two |
| doctor | 16.0 | 0.143 | variant | one |
| morning | 17.0 | 0.098 | variant | one |
| who? | 17.5 | 0.082 | same | one |
| work | 18.0 | 0.264 | same | one |
| nine | 18.0 | 0.277 | variant | one |
| 10 | 19.0 | 0.364 | same | one |
| what? | 19.0 | 0.360 | variant | one |
| student | 20.0 | 0.218 | same | two |
| help | 20.0 | 0.092 | same | two |
| do | 20.5 | 0.059 | variant | one |
| Tomorrow | 20.5 | 0.132 | variant | one |
| principal | 25.0 | 0.067 | variant | two |
| mine | 27.5 | 0.049 | different | one |
| House | 29.5 | 0.270 | variant | two |
| walk | 31.0 | 0.074 | different | one |
| year | 39.5 | 0.182 | different | two |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.5905 | 0.5829 | 0.3957 | 0.2583 | 0.5550 | 0.2812 | 0.3745 | 0.2276 | 0.5041 | 0.2685 | 0.8065 | 0.7160 | 0.9190 | 0.9158 | 0.3583 | 0.2367 | 0.4867 | 0.2361 | 0.3593 | 0.2154 | 0.5000 | 0.2130 | 0.3859 | 0.2617 | 0.5017 | 0.2645 | 0.3754 | 0.2367 | 0.5200 | 0.2283 |
| dup | 0.4048 | 0.3835 | 0.3968 | 0.2633 | 0.5283 | 0.2986 | 0.3929 | 0.2683 | 0.5081 | 0.2685 | 0.4167 | 0.2855 | 0.5655 | 0.6121 | 0.3744 | 0.2383 | 0.5150 | 0.2812 | 0.3504 | 0.2195 | 0.5000 | 0.2222 | 0.3657 | 0.2400 | 0.4900 | 0.2319 | 0.3766 | 0.2450 | 0.5200 | 0.2572 |
| rep | 0.5804 | 0.4614 | 0.3894 | 0.2583 | 0.5217 | 0.2674 | 0.5505 | 0.4065 | 0.7195 | 0.4074 | 0.6103 | 0.4806 | 0.7689 | 0.7758 | 0.3844 | 0.2567 | 0.5250 | 0.2743 | 0.3125 | 0.1748 | 0.4309 | 0.1852 | - | - | - | - | - | - | - | - |
| pair | 0.4057 | 0.3934 | 0.3969 | 0.2750 | 0.5317 | 0.2986 | 0.3914 | 0.2764 | 0.5041 | 0.2963 | 0.4201 | 0.2834 | 0.5616 | 0.5885 | 0.3792 | 0.2400 | 0.5183 | 0.2674 | 0.3667 | 0.2317 | 0.5163 | 0.2222 | 0.3611 | 0.2267 | 0.5183 | 0.2355 | 0.3777 | 0.2317 | 0.5483 | 0.2464 |
| pair_t | 0.4085 | 0.3724 | 0.4032 | 0.2750 | 0.5467 | 0.2812 | 0.4061 | 0.2683 | 0.5528 | 0.2963 | 0.4110 | 0.2749 | 0.5689 | 0.6006 | 0.3673 | 0.2333 | 0.5083 | 0.2292 | 0.3338 | 0.1992 | 0.4715 | 0.2130 | 0.3816 | 0.2450 | 0.5400 | 0.2536 | 0.3808 | 0.2483 | 0.5233 | 0.2572 |
| dup_t | 0.3975 | 0.4034 | 0.3905 | 0.2583 | 0.5283 | 0.2882 | 0.3814 | 0.2480 | 0.5244 | 0.2593 | 0.4135 | 0.2816 | 0.5556 | 0.5931 | 0.3628 | 0.2267 | 0.5100 | 0.2326 | 0.3933 | 0.2764 | 0.5163 | 0.2593 | 0.3611 | 0.2317 | 0.5083 | 0.2355 | 0.3903 | 0.2567 | 0.5317 | 0.2717 |
| rep_t | 0.4038 | 0.3705 | 0.4197 | 0.2867 | 0.5667 | 0.2917 | 0.4060 | 0.2764 | 0.5366 | 0.2500 | 0.4015 | 0.2665 | 0.5485 | 0.5721 | 0.3503 | 0.2233 | 0.4833 | 0.2257 | 0.3396 | 0.2033 | 0.4837 | 0.2037 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **+0.1756** (SE 0.0194 = sqrt(boot 0.0130^2 + seed max(0.001235, 0.00042) / 6); threshold 1.645 SE = 0.0318; reliably detected: 0.0482)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.1576 | 0.0223 | 0.002498 | 0.0303 | 0.0498 | +0.206, +0.199, +0.186, +0.161, +0.089, +0.104 |
| paksign | +0.1937 | 0.0139 | 0.001285 | 0.0202 | 0.0332 | +0.255, +0.152, +0.209, +0.182, +0.193, +0.171 |
| **summary** | +0.1756 | 0.0130 | 0.001235 | 0.0194 | 0.0318 | +0.231, +0.176, +0.198, +0.171, +0.141, +0.138 |

- hfad (same dictionary as the added signer; no part in any rule): d_t -0.0074, SE_t 0.0181

**Q3: HELPED**

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **-0.0329** (SE 0.0148 = sqrt(boot 0.0116^2 + seed max(0.000461, 0.000522) / 6); threshold 1.645 SE = 0.0244; reliably detected: 0.0370)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | -0.0538 | 0.0204 | 0.002516 | 0.0289 | 0.0475 | -0.138, -0.033, -0.002, -0.089, -0.023, -0.037 |
| paksign | -0.0120 | 0.0124 | 0.000239 | 0.0139 | 0.0229 | -0.003, -0.017, -0.023, +0.008, -0.004, -0.034 |
| **summary** | -0.0329 | 0.0116 | 0.000461 | 0.0148 | 0.0244 | -0.070, -0.025, -0.013, -0.040, -0.014, -0.036 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t -0.0126, SE_t 0.0159

**Q5: HURT**

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0063 | 0.0255 | 0.0420 |
| hassan | +0.0148 | 0.0218 | 0.0359 |
| paksign | -0.0091 | 0.0180 | 0.0296 |
| hfad_t | -0.0120 | 0.0219 | 0.0360 |
| hassan_t | -0.0329 | 0.0223 | 0.0367 |
| p205 | +0.0205 | 0.0199 | 0.0328 |
| p205_cut | +0.0031 | 0.0166 | 0.0274 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f -0.0081 (SE 0.0107, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0040 (SE 0.0120, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = HELPED; Q5 = HURT (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.1789 (harm below -0.0753)
- paksign all-words top-1, rep - ctrl: -0.2354 (harm below -0.0387) **HARM**
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **-0.0101** (SE 0.0162 = sqrt(boot 0.0117^2 + seed max(0.000750, 0.00042) / 6); threshold 1.645 SE = 0.0266; reliably detected: 0.0403)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.1760 | 0.0194 | 0.002055 | 0.0268 | 0.0441 | +0.191, +0.208, +0.128, +0.211, +0.110, +0.209 |
| paksign | -0.1962 | 0.0133 | 0.000571 | 0.0165 | 0.0272 | -0.168, -0.215, -0.174, -0.187, -0.229, -0.205 |
| **summary** | -0.0101 | 0.0117 | 0.000750 | 0.0162 | 0.0266 | +0.012, -0.003, -0.023, +0.012, -0.059, +0.002 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.1576 | -0.0538 |
| P1 | +0.1871 | -0.0088 |
| P2 | +0.2128 | -0.0233 |
| P3 | +0.2112 | -0.0264 |
| P4 | +0.1725 | -0.0046 |
| P5 | +0.1847 | +0.0030 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.105 | 0.098 | 0.741 | 0.120 | 0.114 | 0.105 | 0.108 |
| dup | 0.098 | 0.089 | 0.351 | 0.112 | 0.102 | 0.115 | 0.118 |
| rep | 0.097 | 0.110 | 0.537 | 0.118 | 0.146 | - | - |
| pair | 0.100 | 0.077 | 0.369 | 0.110 | 0.142 | 0.122 | 0.098 |
| pair_t | 0.103 | 0.118 | 0.352 | 0.090 | 0.110 | 0.135 | 0.125 |
| dup_t | 0.110 | 0.098 | 0.361 | 0.122 | 0.106 | 0.103 | 0.105 |
| rep_t | 0.115 | 0.057 | 0.350 | 0.145 | 0.142 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | -0.0438 | - | - | -0.0438 |
| different | rep_t - dup_t | 5 | - | -0.1093 | - | -0.1093 |
| same | rep - dup | 46 | 0.1844 | - | 0.1886 | 0.1865 |
| same | rep_t - dup_t | 46 | - | -0.0540 | -0.0149 | -0.0344 |
| variant | rep - dup | 49 | 0.1385 | - | 0.1997 | 0.1691 |
| variant | rep_t - dup_t | 49 | - | -0.0507 | -0.0086 | -0.0296 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.1633 | - | 0.1896 | 0.1764 |
| one | rep_t - dup_t | 65 | - | -0.0612 | -0.0099 | -0.0355 |
| two | rep - dup | 35 | 0.1437 | - | 0.2120 | 0.1779 |
| two | rep_t - dup_t | 35 | - | -0.0359 | -0.0215 | -0.0287 |
