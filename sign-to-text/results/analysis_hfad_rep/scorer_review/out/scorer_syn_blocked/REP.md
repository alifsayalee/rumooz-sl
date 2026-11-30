# HFAD replication plan: results (docs/ml/HFAD_REP_PLAN.md, draft v2)

Grid: `grids\syn_blocked`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: no list clip is a clip of a test set its arm is scored on (test set, full relative path); every run trained on exactly its frozen list (names, counts, extra_train_hash) and scored exactly the frozen clips of every test set.
rep / rep_t are never scored on p205 / p205_cut: cells dropped {'rep': ['p205', 'p205_cut'], 'rep_t': ['p205', 'p205_cut']}.

## Reproduction gates (ctrl, dup, pair seeds 0-5 vs `grids\syn_blocked_ref`): **reproduction exact**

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

- delta = **-0.0340** (SE 0.0400 = sqrt(boot 0.0343^2 + seed 0.002528 / 6); threshold 1.645 SE = 0.0658; reliably detected: 0.0995)

| test set | delta_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | -0.0453 | 0.0364 | 0.003233 | 0.0432 | 0.0710 | -0.134, -0.013, -0.024, -0.008, -0.099, +0.005 |
| hassan | -0.0226 | 0.0570 | 0.006243 | 0.0655 | 0.1077 | +0.016, -0.093, -0.119, +0.048, -0.059, +0.073 |
| **summary** | -0.0340 | 0.0343 | 0.002528 | 0.0400 | 0.0658 | -0.059, -0.053, -0.071, +0.020, -0.079, +0.039 |

**Q1: no clear extractor effect** (not "no effect": the smallest effect this test reliably detects is 0.0995 RR)

## Q2 (descriptive): the new recording, next to HFAD-old in both extractor versions

| test set | points | RR | 95% interval (words) | top-1 | top-5 | clean top-1 |
|---|---|---|---|---|---|---|
| p205 | Tasks (maintainer) | 0.3721 | [0.3228, 0.4212] | 0.2600 | 0.4900 | 0.2355 |
| p205_cut | Tasks (maintainer), cut | 0.4121 | [0.3604, 0.4643] | 0.2983 | 0.5300 | 0.2681 |
| hfad_t | Tasks (ours) | 0.3579 | [0.3067, 0.4108] | 0.2550 | 0.4500 | 0.2500 |
| hfad | legacy | 0.4033 | [0.3542, 0.4543] | 0.2750 | 0.5367 | 0.2951 |
| hassan_t | Tasks (ours) | 0.3780 | [0.2992, 0.4575] | 0.2642 | 0.4797 | 0.2222 |
| hassan | legacy | 0.4006 | [0.3238, 0.4789] | 0.2724 | 0.5041 | 0.2963 |
| paksign | PakSign authors' Holistic | 0.4417 | [0.3832, 0.4912] | 0.3265 | 0.5610 | - |

| gap | value | SE (words + seeds) |
|---|---|---|
| recording and person (p205 - hfad_t) | +0.0141 | 0.0442 |
| extractor (hfad_t - hfad) | -0.0453 | 0.0432 |
| rest frames (p205_cut - p205) | +0.0400 | 0.0378 |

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
| classroom | 1.0 | 0.764 | variant | two |
| examination | 1.0 | 0.729 | same | two |
| pencil | 1.0 | 0.769 | variant | one |
| sharpener | 1.0 | 0.889 | same | two |
| grey | 1.0 | 0.756 | same | one |
| pink | 1.0 | 0.754 | same | one |
| girl | 1.0 | 0.764 | variant | one |
| Urdu | 1.0 | 0.917 | variant | one |
| our | 1.0 | 0.700 | variant | one |
| when? | 1.0 | 0.726 | same | one |
| go | 1.0 | 0.806 | variant | two |
| easy | 1.0 | 0.764 | variant | one |
| name | 1.0 | 0.764 | same | one |
| english | 1.0 | 0.917 | variant | one |
| Start | 1.0 | 0.792 | variant | two |
| minute | 1.5 | 0.610 | same | two |
| book | 1.5 | 0.605 | variant | two |
| school | 1.5 | 0.694 | variant | one |
| black | 1.5 | 0.750 | same | one |
| brother | 1.5 | 0.605 | same | one |
| Now | 1.5 | 0.642 | variant | one |
| elephant | 1.5 | 0.598 | same | one |
| welcome | 1.5 | 0.708 | variant | two |
| pen | 2.0 | 0.621 | variant | one |
| wrong | 2.0 | 0.560 | different | two |
| Airplane | 2.5 | 0.568 | variant | one |
| eight | 2.5 | 0.458 | variant | one |
| university | 3.0 | 0.390 | same | two |
| month | 3.0 | 0.506 | same | one |
| wait | 3.0 | 0.568 | variant | two |
| beautiful | 3.0 | 0.488 | same | one |
| Week | 3.0 | 0.494 | variant | one |
| calculator | 3.5 | 0.387 | variant | two |
| busy | 3.5 | 0.367 | variant | two |
| five | 3.5 | 0.462 | variant | one |
| come | 4.0 | 0.277 | variant | one |
| library | 4.5 | 0.477 | variant | one |
| night | 4.5 | 0.451 | variant | two |
| desk | 4.5 | 0.447 | same | two |
| daughter | 4.5 | 0.232 | variant | two |
| day | 5.0 | 0.300 | same | two |
| mother | 5.0 | 0.234 | same | one |
| science | 5.0 | 0.384 | variant | one |
| TRUE | 5.0 | 0.417 | variant | one |
| white | 5.5 | 0.442 | variant | one |
| first | 5.5 | 0.425 | variant | one |
| evening | 6.0 | 0.180 | same | one |
| Garden | 6.0 | 0.413 | same | one |
| blue | 6.5 | 0.323 | same | one |
| son | 7.0 | 0.449 | variant | one |
| doctor | 7.0 | 0.211 | variant | one |
| teacher | 7.0 | 0.414 | same | one |
| notebook | 7.5 | 0.186 | same | one |
| red | 7.5 | 0.192 | same | one |
| people | 7.5 | 0.290 | same | two |
| One | 8.5 | 0.418 | variant | one |
| Friday | 9.0 | 0.275 | same | two |
| here | 9.5 | 0.277 | variant | one |
| cow | 10.0 | 0.198 | variant | one |
| Good | 10.5 | 0.299 | same | one |
| make | 11.0 | 0.407 | same | two |
| See | 11.0 | 0.184 | same | one |
| give | 11.5 | 0.298 | same | one |
| Four | 12.0 | 0.293 | variant | one |
| brown | 12.5 | 0.242 | variant | two |
| boy | 13.0 | 0.291 | variant | one |
| new | 13.0 | 0.376 | same | two |
| timetable | 13.5 | 0.229 | variant | one |
| Six | 13.5 | 0.121 | variant | one |
| we | 14.5 | 0.280 | same | one |
| work | 15.0 | 0.280 | same | one |
| Cartoon | 16.5 | 0.231 | same | two |
| husband | 18.0 | 0.070 | same | two |
| sister | 18.0 | 0.061 | same | one |
| dog | 18.0 | 0.146 | variant | two |
| student | 18.0 | 0.221 | same | two |
| seven | 18.5 | 0.156 | same | one |
| nine | 19.5 | 0.263 | variant | one |
| Tomorrow | 20.0 | 0.142 | variant | one |
| who? | 21.0 | 0.073 | same | one |
| today | 22.5 | 0.140 | same | one |
| Peacock | 26.0 | 0.078 | variant | two |
| you | 27.0 | 0.064 | same | one |
| fail | 28.5 | 0.043 | same | one |
| how? | 29.5 | 0.033 | different | two |
| wife | 31.5 | 0.081 | same | two |
| help | 34.0 | 0.053 | same | two |
| yellow | 36.0 | 0.033 | same | one |
| what? | 37.5 | 0.349 | variant | one |
| mine | 39.0 | 0.031 | different | one |
| all | 39.5 | 0.087 | variant | two |
| crow | 40.0 | 0.213 | same | two |
| 10 | 48.5 | 0.346 | same | one |
| year | 54.5 | 0.078 | different | two |
| morning | 55.0 | 0.019 | variant | one |
| difficult | 61.0 | 0.021 | same | one |
| do | 63.0 | 0.018 | variant | one |
| principal | 72.0 | 0.017 | variant | two |
| House | 73.5 | 0.031 | variant | two |
| walk | 86.5 | 0.013 | different | one |

# Stage 2: person205 as a TRAINING signer

Counted test sets (plan §6): Q3 ['hassan', 'paksign'], Q5 ['hassan_t', 'paksign']. HFAD never counts: hfad / hfad_t are reported separately, labelled "same dictionary as the added signer".

## Levels (optimistic: HFAD / Hassan reused ~26 times, PakSign 4)

| arm | q3 summary rr | q5 summary rr | hfad rr | hfad top1 | hfad top5 | hfad top1 clean | hassan rr | hassan top1 | hassan top5 | hassan top1 clean | paksign rr | paksign top1 | paksign top5 | paksign t11 | hfad_t rr | hfad_t top1 | hfad_t top5 | hfad_t top1 clean | hassan_t rr | hassan_t top1 | hassan_t top5 | hassan_t top1 clean | p205 rr | p205 top1 | p205 top5 | p205 top1 clean | p205_cut rr | p205_cut top1 | p205_cut top5 | p205_cut top1 clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.4212 | 0.4099 | 0.4033 | 0.2750 | 0.5367 | 0.2951 | 0.4006 | 0.2724 | 0.5041 | 0.2963 | 0.4417 | 0.3265 | 0.5610 | 0.5905 | 0.3579 | 0.2550 | 0.4500 | 0.2500 | 0.3780 | 0.2642 | 0.4797 | 0.2222 | 0.3721 | 0.2600 | 0.4900 | 0.2355 | 0.4121 | 0.2983 | 0.5300 | 0.2681 |
| dup | 0.4366 | 0.4003 | 0.4153 | 0.2983 | 0.5367 | 0.3194 | 0.4194 | 0.3089 | 0.5325 | 0.3056 | 0.4537 | 0.3398 | 0.5719 | 0.6212 | 0.3579 | 0.2450 | 0.4683 | 0.2743 | 0.3469 | 0.2114 | 0.5000 | 0.2130 | 0.3511 | 0.2417 | 0.4567 | 0.2101 | 0.3981 | 0.2817 | 0.5267 | 0.2536 |
| rep | 0.5813 | 0.3205 | 0.4079 | 0.2917 | 0.5267 | 0.3229 | 0.8464 | 0.7764 | 0.9268 | 0.7685 | 0.3162 | 0.2097 | 0.4145 | 0.4461 | 0.3756 | 0.2717 | 0.4667 | 0.2917 | 0.3247 | 0.2033 | 0.4390 | 0.2500 | - | - | - | - | - | - | - | - |
| pair | 0.4364 | 0.4116 | 0.4032 | 0.2867 | 0.5200 | 0.3160 | 0.4135 | 0.3089 | 0.5366 | 0.3333 | 0.4593 | 0.3521 | 0.5687 | 0.5927 | 0.3660 | 0.2517 | 0.4717 | 0.2743 | 0.3640 | 0.2480 | 0.4756 | 0.2315 | 0.3617 | 0.2467 | 0.4900 | 0.2355 | 0.4034 | 0.2833 | 0.5333 | 0.2536 |
| pair_t | 0.4490 | 0.3889 | 0.4225 | 0.3083 | 0.5517 | 0.3264 | 0.4546 | 0.3577 | 0.5447 | 0.3796 | 0.4435 | 0.3289 | 0.5713 | 0.6046 | 0.3641 | 0.2550 | 0.4783 | 0.2465 | 0.3343 | 0.2073 | 0.4715 | 0.2407 | 0.3683 | 0.2550 | 0.4900 | 0.2283 | 0.4054 | 0.2967 | 0.5100 | 0.2826 |
| dup_t | 0.4409 | 0.4205 | 0.4157 | 0.3083 | 0.5233 | 0.3368 | 0.4271 | 0.3171 | 0.5285 | 0.3426 | 0.4546 | 0.3414 | 0.5699 | 0.5887 | 0.3568 | 0.2417 | 0.4867 | 0.2569 | 0.3865 | 0.2805 | 0.5244 | 0.2870 | 0.3516 | 0.2367 | 0.4617 | 0.2174 | 0.4272 | 0.3250 | 0.5267 | 0.3152 |
| rep_t | 0.5032 | 0.3155 | 0.4274 | 0.3117 | 0.5400 | 0.3403 | 0.4300 | 0.3252 | 0.5407 | 0.3333 | 0.5764 | 0.4719 | 0.6905 | 0.7176 | 0.3406 | 0.2233 | 0.4483 | 0.2222 | 0.0546 | 0.0122 | 0.0691 | 0.0278 | - | - | - | - | - | - | - | - |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 29310

## Q3: d = rep - dup on ['hassan', 'paksign'] (RR)

- d = **+0.1448** (SE 0.0222 = sqrt(boot 0.0156^2 + seed max(0.001508, 0.00042) / 6); threshold 1.645 SE = 0.0365; reliably detected: 0.0553)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.4270 | 0.0282 | 0.003912 | 0.0380 | 0.0625 | +0.438, +0.333, +0.500, +0.486, +0.421, +0.384 |
| paksign | -0.1375 | 0.0134 | 0.000827 | 0.0178 | 0.0293 | -0.095, -0.162, -0.132, -0.156, -0.114, -0.167 |
| **summary** | +0.1448 | 0.0156 | 0.001508 | 0.0222 | 0.0365 | +0.171, +0.086, +0.184, +0.165, +0.154, +0.108 |

- hfad (same dictionary as the added signer; no part in any rule): d_t -0.0074, SE_t 0.0124

**Q3: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q5: d = rep_t - dup_t on ['hassan_t', 'paksign'] (RR)

- d = **-0.1050** (SE 0.0209 = sqrt(boot 0.0186^2 + seed max(0.000549, 0.000522) / 6); threshold 1.645 SE = 0.0343; reliably detected: 0.0520)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan_t | -0.3319 | 0.0332 | 0.002225 | 0.0383 | 0.0631 | -0.338, -0.308, -0.269, -0.317, -0.349, -0.410 |
| paksign | +0.1218 | 0.0144 | 0.000121 | 0.0151 | 0.0248 | +0.143, +0.115, +0.114, +0.118, +0.124, +0.116 |
| **summary** | -0.1050 | 0.0186 | 0.000549 | 0.0209 | 0.0343 | -0.098, -0.096, -0.077, -0.099, -0.112, -0.147 |

- hfad_t (same dictionary as the added signer; no part in any rule): d_t -0.0162, SE_t 0.0129

**Q5: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q4 (secondary, a table): f = pair_t - pair (RR; SE_t = bootstrap + var / 6)

| test set | f_t | SE_t | 1.645 SE_t |
|---|---|---|---|
| hfad | +0.0192 | 0.0193 | 0.0318 |
| hassan | +0.0411 | 0.0250 | 0.0412 |
| paksign | -0.0158 | 0.0145 | 0.0238 |
| hfad_t | -0.0019 | 0.0184 | 0.0303 |
| hassan_t | -0.0297 | 0.0305 | 0.0502 |
| p205 | +0.0066 | 0.0185 | 0.0304 |
| p205_cut | +0.0020 | 0.0200 | 0.0330 |

- Tasks group ['hfad_t', 'hassan_t', 'p205']: mean f -0.0083 (SE 0.0116, no floor) -> no clear help on Tasks points
- Old group ['hfad', 'hassan', 'paksign']: mean f +0.0148 (SE 0.0114, no floor) -> no clear cost on the old points
- The extractor used in the product is a team decision; Q1 and Q4 only inform it.

## Role decision for person205 (plan §6)

- Q3 = UNCLEAR; Q5 = UNCLEAR (Q5 cannot admit him on its own)
- hassan all-words top-1, rep - ctrl: +0.5041 (harm below -0.0812)
- paksign all-words top-1, rep - ctrl: -0.1168 (harm below -0.0363) **HARM**
- **person205 stays a TEST signer (kept out of the product training)**
- Either way Stage 1 stands as the current model's score on person205.

## Also reported (descriptive, not decisive)

### rep - ctrl (the practical total effect, RR)

- d = **+0.1602** (SE 0.0220 = sqrt(boot 0.0168^2 + seed max(0.001206, 0.00042) / 6); threshold 1.645 SE = 0.0362; reliably detected: 0.0548)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hassan | +0.4458 | 0.0298 | 0.003562 | 0.0385 | 0.0634 | +0.482, +0.344, +0.433, +0.517, +0.429, +0.470 |
| paksign | -0.1254 | 0.0154 | 0.000361 | 0.0173 | 0.0284 | -0.100, -0.133, -0.158, -0.122, -0.118, -0.121 |
| **summary** | +0.1602 | 0.0168 | 0.001206 | 0.0220 | 0.0362 | +0.191, +0.106, +0.138, +0.197, +0.156, +0.174 |

### Q3 per person (RR): Hassan and each PakSign person; Q5 alongside

| person | rep - dup | rep_t - dup_t |
|---|---|---|
| Hassan | +0.4270 | -0.3319 |
| P1 | -0.1595 | +0.1217 |
| P2 | -0.1384 | +0.0988 |
| P3 | -0.1315 | +0.1163 |
| P4 | -0.1163 | +0.1286 |
| P5 | -0.1415 | +0.1435 |

### Share of top-1 guesses on PakSign's 11 words, per arm and test set

| arm | hfad | hassan | paksign | hfad_t | hassan_t | p205 | p205_cut |
|---|---|---|---|---|---|---|---|
| ctrl | 0.095 | 0.093 | 0.388 | 0.115 | 0.114 | 0.108 | 0.128 |
| dup | 0.088 | 0.081 | 0.397 | 0.110 | 0.102 | 0.113 | 0.117 |
| rep | 0.090 | 0.106 | 0.293 | 0.120 | 0.142 | - | - |
| pair | 0.090 | 0.085 | 0.421 | 0.110 | 0.138 | 0.125 | 0.107 |
| pair_t | 0.087 | 0.122 | 0.400 | 0.092 | 0.102 | 0.127 | 0.120 |
| dup_t | 0.098 | 0.098 | 0.412 | 0.125 | 0.106 | 0.108 | 0.107 |
| rep_t | 0.095 | 0.057 | 0.527 | 0.132 | 0.146 | - | - |
| (true share of those words) | 0.110 | 0.098 | 1.000 | 0.110 | 0.098 | 0.110 | 0.110 |

### d by the true word's `same_sign` (RR; per counted test set and their mean)

| same_sign | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| different | rep - dup | 5 | 0.2361 | - | - | 0.2361 |
| different | rep_t - dup_t | 5 | - | -0.0640 | - | -0.0640 |
| same | rep - dup | 46 | 0.4617 | - | -0.1441 | 0.1588 |
| same | rep_t - dup_t | 46 | - | -0.3608 | 0.1348 | -0.1130 |
| variant | rep - dup | 49 | 0.3986 | - | -0.1295 | 0.1345 |
| variant | rep_t - dup_t | 49 | - | -0.3140 | 0.1061 | -0.1039 |

### d by the true word's `hands` (RR; per counted test set and their mean)

| hands | contrast | words | hassan | hassan_t | paksign | mean of counted |
|---|---|---|---|---|---|---|
| one | rep - dup | 65 | 0.4605 | - | -0.1462 | 0.1572 |
| one | rep_t - dup_t | 65 | - | -0.3491 | 0.1312 | -0.1090 |
| two | rep - dup | 35 | 0.3459 | - | -0.0983 | 0.1238 |
| two | rep_t - dup_t | 35 | - | -0.2901 | 0.0795 | -0.1053 |
