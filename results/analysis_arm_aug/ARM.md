# Arm-position augmentation: results (docs/ml/ARM_AUG_PLAN.md)

Grid: `results\kaggle_alifsayali_rumooz-arm-ft\results\arm_grid`; checkpoint J. Values are RR (0-1) or shares; seeds 0-5 averaged per clip; PakSign (both versions): mean over its 5 people of their cell-weighted means. Code commit(s) of the runs: ['00eb6ac'].

Leak guard: no training clip (copy or not) is a test clip; every training copy comes from a dictionary training take, every elbow test copy from its test clip; dup / arm_sym / arm_pak add the same clips; every run trained on exactly its frozen list and scored exactly the frozen clips of every test set.
Unexpected run files in the grid folder (not read by any rule): none.

## Reproduction gates (ctrl, dup seeds 0-5 vs `D:\rumooz\results\kaggle_alifsayali_rumooz-rep-ft\results\rep_grid`): **reproduction exact**

- ctrl__shots-2__seed-0: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- ctrl__shots-2__seed-1: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- ctrl__shots-2__seed-2: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- ctrl__shots-2__seed-3: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- ctrl__shots-2__seed-4: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- ctrl__shots-2__seed-5: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- dup__shots-2__seed-0: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- dup__shots-2__seed-1: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- dup__shots-2__seed-2: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- dup__shots-2__seed-3: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- dup__shots-2__seed-4: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)
- dup__shots-2__seed-5: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0; p205 max |diff| 0)

## Levels (optimistic: HFAD / Hassan reused many times; PakSign: seventh scored use)

| arm | hfad rr | hfad top1 | hfad top5 | hassan rr | hassan top1 | hassan top5 | paksign rr | paksign top1 | paksign top5 | paksign t11 | p205 rr | p205 top1 | p205 top5 | paksign_cut rr | paksign_cut top1 | paksign_cut top5 | paksign_cut t11 | hfad_elb rr | hfad_elb top1 | hfad_elb top5 | hassan_elb rr | hassan_elb top1 | hassan_elb top5 | p205_elb rr | p205_elb top1 | p205_elb top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.5322 | 0.4533 | 0.6083 | 0.4508 | 0.3374 | 0.5691 | 0.2898 | 0.2038 | 0.3830 | 0.3737 | 0.4584 | 0.3683 | 0.5450 | 0.3203 | 0.2414 | 0.3909 | 0.3978 | 0.5117 | 0.4133 | 0.6067 | 0.4064 | 0.2927 | 0.5325 | 0.4436 | 0.3517 | 0.5500 |
| dup | 0.5364 | 0.4667 | 0.6033 | 0.4774 | 0.3740 | 0.5732 | 0.2973 | 0.2063 | 0.3899 | 0.3911 | 0.4701 | 0.3750 | 0.5683 | 0.3230 | 0.2339 | 0.4097 | 0.4107 | 0.5185 | 0.4350 | 0.6100 | 0.4273 | 0.3171 | 0.5325 | 0.4636 | 0.3700 | 0.5733 |
| arm_sym | 0.5346 | 0.4617 | 0.6067 | 0.4572 | 0.3496 | 0.5650 | 0.2997 | 0.2105 | 0.3869 | 0.3873 | 0.4668 | 0.3667 | 0.5650 | 0.3168 | 0.2293 | 0.3952 | 0.4038 | 0.5214 | 0.4400 | 0.6083 | 0.4126 | 0.3008 | 0.5122 | 0.4696 | 0.3767 | 0.5733 |
| arm_pak | 0.5378 | 0.4683 | 0.6033 | 0.4679 | 0.3577 | 0.5813 | 0.3290 | 0.2432 | 0.4115 | 0.4065 | 0.4829 | 0.3933 | 0.5767 | 0.3398 | 0.2491 | 0.4236 | 0.4198 | 0.5323 | 0.4567 | 0.5983 | 0.4413 | 0.3293 | 0.5366 | 0.4752 | 0.3850 | 0.5700 |
| dup3 | 0.5249 | 0.4467 | 0.5933 | 0.4604 | 0.3577 | 0.5610 | 0.2627 | 0.1792 | 0.3446 | 0.3663 | 0.4711 | 0.3883 | 0.5533 | 0.2941 | 0.2174 | 0.3626 | 0.3794 | 0.4864 | 0.3900 | 0.5800 | 0.3823 | 0.2683 | 0.5041 | 0.4541 | 0.3733 | 0.5367 |
| arm_sym3 | 0.5376 | 0.4650 | 0.5967 | 0.4297 | 0.3252 | 0.5569 | 0.2687 | 0.1915 | 0.3396 | 0.3424 | 0.4673 | 0.3783 | 0.5483 | 0.2999 | 0.2281 | 0.3675 | 0.3713 | 0.5214 | 0.4367 | 0.6000 | 0.3841 | 0.2642 | 0.5122 | 0.4626 | 0.3733 | 0.5433 |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 37008

## Q0 (mechanism, primary, HIGH dose): does arm_sym3 reduce the cost of the elbow step on the clean sets, against dup3?

C = RR(set) - RR(set_elb), paired by clip (the same clips with PakSign's elbow position imitated).

| test set | C(dup3) | C(arm_sym3) | D = C(dup3) - C(arm_sym3) | SE_t(D) |
|---|---|---|---|---|
| hfad | +0.0385 | +0.0162 | +0.0223 | 0.0119 |
| hassan | +0.0781 | +0.0456 | +0.0325 | 0.0222 |
| p205 | +0.0170 | +0.0047 | +0.0123 | 0.0117 |
| **summary** | +0.0446 (SE 0.0119) | +0.0222 (SE 0.0094) | **+0.0224** (SE 0.0099) | |

- REDUCED needs C(dup3) > 1.645 SE (+0.0446 vs 0.0195) and D > 1.645 SE = 0.0163 (seed term max(var 0.000148, floor 8.8e-05) / 6); reliably detected: 0.0246; "partly reduced" if C(arm_sym3) > 1.645 SE (+0.0222 vs 0.0155)
- NOT REDUCED needs C(dup3) > 1.645 SE (+0.0446 vs 0.0195) and C(arm_sym3) - 0.5 C(dup3) = -0.0001 > 1.645 SE = 0.0125
- share of the cost removed, D / C(dup3): 0.50

**Q0: REDUCED (partly reduced)**

### Q0 at the low dose (secondary: arm_sym against dup; a second dose point, never a verdict on its own)

| test set | C(dup) | C(arm_sym) | D = C(dup) - C(arm_sym) | SE_t(D) |
|---|---|---|---|---|
| hfad | +0.0179 | +0.0132 | +0.0048 | 0.0101 |
| hassan | +0.0502 | +0.0446 | +0.0056 | 0.0160 |
| p205 | +0.0065 | -0.0027 | +0.0093 | 0.0102 |
| **summary** | +0.0249 (SE 0.0101) | +0.0183 (SE 0.0076) | **+0.0065** (SE 0.0075) | |

- D(low) = +0.0065 (SE 0.0075); description by the same logic, not a verdict: UNCLEAR

**Dose reading (descriptive, no test attached): dose-response consistent** (D high +0.0224 vs D low +0.0065; "consistent" = the high-dose D is larger)

### Q0 alongside (descriptive): arm_pak against dup; C(ctrl)

| test set | C(dup) | C(arm_pak) | D = C(dup) - C(arm_pak) | SE_t(D) |
|---|---|---|---|---|
| hfad | +0.0179 | +0.0055 | +0.0125 | 0.0102 |
| hassan | +0.0502 | +0.0267 | +0.0235 | 0.0126 |
| p205 | +0.0065 | +0.0077 | -0.0012 | 0.0106 |
| **summary** | +0.0249 (SE 0.0101) | +0.0133 (SE 0.0079) | **+0.0116** (SE 0.0071) | |


- C(ctrl) summary +0.0265 (SE 0.0094); the phone-gap diagnostic measured +0.0201 (SE 0.0076) for the same step and the same six ctrl models (local, half-precision weights)
- arm_pak is trained toward the very position the elbow sets imitate, so its Q0 is close to true by construction; it is shown, not judged.

## Q1 (primary, the product question, HIGH dose): d = arm_sym3 - dup3 on paksign (RR)

- d = **+0.0061** (SE 0.0183 = sqrt(boot 0.0144^2 + seed max(0.000071, 0.00077) / 6); threshold 1.645 SE = 0.0301; reliably detected: 0.0455)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| paksign | +0.0061 | 0.0144 | 0.000071 | 0.0148 | 0.0243 | +0.009, +0.015, +0.012, +0.007, +0.002, -0.008 |
| **summary** | +0.0061 | 0.0144 | 0.000071 | 0.0183 | 0.0301 | +0.009, +0.015, +0.012, +0.007, +0.002, -0.008 |

- clean sets ['hassan', 'p205'] (no harm allowed): summary -0.0172 (SE 0.0102; harm if below -0.0168); per set hassan -0.0307 (SE 0.0197), p205 -0.0038 (SE 0.0084)
- hfad (reported, never counted): +0.0127 (SE 0.0066)
- paksign top-1: +0.0123 (SE 0.0186)

**Q1: UNCLEAR** (UNCLEAR is not "no effect"; plan §6 states it as the likely outcome)

## Q1_LOW (secondary, LOW dose: quantities only, no verdict): d = arm_sym - dup on paksign (RR)

- d = **+0.0024** (SE 0.0138 = sqrt(boot 0.0078^2 + seed max(0.000486, 0.00077) / 6); threshold 1.645 SE = 0.0226; reliably detected: 0.0342)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| paksign | +0.0024 | 0.0078 | 0.000486 | 0.0119 | 0.0196 | -0.001, -0.015, +0.020, -0.030, +0.011, +0.029 |
| **summary** | +0.0024 | 0.0078 | 0.000486 | 0.0138 | 0.0226 | -0.001, -0.015, +0.020, -0.030, +0.011, +0.029 |

- clean sets ['hassan', 'p205'] (no harm allowed): summary -0.0118 (SE 0.0095; harm if below -0.0155); per set hassan -0.0202 (SE 0.0177), p205 -0.0033 (SE 0.0086)
- hfad (reported, never counted): -0.0018 (SE 0.0051)
- paksign top-1: +0.0042 (SE 0.0150)

## Q2 (supporting; tuned to the test set POINTS): d = arm_pak - dup on paksign (RR)

- d = **+0.0317** (SE 0.0168 = sqrt(boot 0.0124^2 + seed max(0.000191, 0.00077) / 6); threshold 1.645 SE = 0.0276; reliably detected: 0.0418)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| paksign | +0.0317 | 0.0124 | 0.000191 | 0.0136 | 0.0224 | +0.008, +0.040, +0.040, +0.030, +0.026, +0.045 |
| **summary** | +0.0317 | 0.0124 | 0.000191 | 0.0168 | 0.0276 | +0.008, +0.040, +0.040, +0.030, +0.026, +0.045 |

- clean sets ['hassan', 'p205'] (no harm allowed): summary +0.0016 (SE 0.0070; harm if below -0.0115); per set hassan -0.0095 (SE 0.0111), p205 +0.0127 (SE 0.0087)
- hfad (reported, never counted): +0.0014 (SE 0.0046)
- paksign top-1: +0.0370 (SE 0.0179)

**Q2: HELPED**

## Q3 (supporting, test-time): paksign_cut - paksign, the same clips cut with rule R1 (RR)

| arm | d | SE | 1.645 SE | reading |
|---|---|---|---|---|
| ctrl | +0.0305 | 0.0279 | 0.0458 | no clear effect |
| dup (shown) | +0.0257 | 0.0234 | 0.0384 | no clear effect |
| arm_sym (shown) | +0.0171 | 0.0193 | 0.0318 | no clear effect |
| arm_pak (shown) | +0.0108 | 0.0193 | 0.0317 | no clear effect |
| dup3 (shown) | +0.0315 | 0.0213 | 0.0350 | no clear effect |
| arm_sym3 | +0.0312 | 0.0219 | 0.0360 | no clear effect |

- Under ctrl this re-measures the diagnostic's +0.0312 (SE 0.0272) with the same six models at full precision; it is not a new test of the cut. Under arm_sym3 the models are new; the clips are the same.

## Role rule (plan §6)

- arm_sym3 - ctrl on paksign (point estimate): -0.0211 -> NOT above 0
- Q1 (high dose) = UNCLEAR; Q0 (high dose) = REDUCED; dose-response consistent; Q2 = HELPED (Q2 and the low dose cannot change the recipe on their own)
- **the arm-position augmentation does NOT join the product recipe**

## Also reported (descriptive, not decisive)

### arm_sym3 - ctrl on paksign (the practical total)

- d = **-0.0211** (SE 0.0300 = sqrt(boot 0.0276^2 + seed max(0.000819, 0.00077) / 6); threshold 1.645 SE = 0.0493; reliably detected: 0.0747)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| paksign | -0.0211 | 0.0276 | 0.000819 | 0.0300 | 0.0493 | -0.005, -0.041, -0.013, -0.066, +0.015, -0.017 |
| **summary** | -0.0211 | 0.0276 | 0.000819 | 0.0300 | 0.0493 | -0.005, -0.041, -0.013, -0.066, +0.015, -0.017 |

### Per PakSign person (RR, aggregate over that person's clips)

| person | arm_sym3 - dup3 | arm_sym - dup | arm_pak - dup |
|---|---|---|---|
| P1 | +0.0449 | +0.0196 | +0.0502 |
| P2 | +0.0001 | -0.0116 | +0.0116 |
| P3 | -0.0055 | +0.0022 | +0.0381 |
| P4 | +0.0089 | +0.0054 | +0.0405 |
| P5 | -0.0182 | -0.0036 | +0.0181 |
