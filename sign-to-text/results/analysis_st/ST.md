# Spreadthesign plan: results (docs/ml/SPREADTHESIGN_FT_PLAN.md)

Grid: `results\kaggle_alifsayali_rumooz-st-ft\results\st_grid`; checkpoint J (`joint_stgcn/joint_stgcn.ckpt`). Values are reciprocal rank (RR, 0-1) or shares; seeds 0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means.

Leak guard: every run trained on exactly its frozen list (names, counts, extra_train_hash); no list clip is a test clip by full relative path.

## Reproduction gate (ctrl seeds 0-2 vs `D:\rumooz\results\kaggle_wania1_rumooz-paksign\results\paksign_grid` pak_ctrl)

- seed 0: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- seed 1: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)
- seed 2: identical (hfad max |diff| 0; hassan max |diff| 0; paksign max |diff| 0)

## Levels (optimistic: HFAD / Hassan reused ~25 times)

| arm | summary rr | hfad rr | hassan rr | paksign rr | hfad top1 | hfad top1 clean | hassan top1 | hassan top1 clean | paksign top1 | paksign top5 | paksign t11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | 0.4245 | 0.5294 | 0.4539 | 0.2901 | 0.4500 | 0.6597 | 0.3415 | 0.6111 | 0.2004 | 0.3812 | 0.3802 |
| dup | 0.4405 | 0.5387 | 0.4834 | 0.2996 | 0.4683 | 0.6910 | 0.3821 | 0.7037 | 0.2053 | 0.3929 | 0.3921 |
| st | 0.4376 | 0.5938 | 0.4872 | 0.2317 | 0.5083 | 0.7083 | 0.3902 | 0.7222 | 0.1531 | 0.2867 | 0.3780 |
| pair | 0.4182 | 0.5301 | 0.4475 | 0.2768 | 0.4550 | 0.6771 | 0.3333 | 0.6204 | 0.1865 | 0.3638 | 0.3737 |
| mix | 0.4269 | 0.5879 | 0.4830 | 0.2098 | 0.5083 | 0.6875 | 0.3943 | 0.7037 | 0.1341 | 0.2665 | 0.3489 |

Rows where another word has exactly the true word's logit (a tie counts for the model): 0 of 12420

## Q1: one ST clip per word vs repeating a dictionary clip (d = st - dup, RR)

- d = **-0.0030** (SE 0.0171 = sqrt(boot 0.0161^2 + seed max(0.000182, 0.000139) / 6); threshold 1.645 SE = 0.0281)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | +0.0551 | 0.0222 | 0.000240 | 0.0231 | 0.0380 | +0.044, +0.038, +0.070, +0.040, +0.069, +0.069 |
| hassan | +0.0038 | 0.0250 | 0.001176 | 0.0287 | 0.0472 | +0.054, +0.027, +0.000, +0.007, -0.040, -0.026 |
| paksign | -0.0678 | 0.0359 | 0.002461 | 0.0412 | 0.0678 | -0.151, -0.038, -0.031, -0.108, -0.036, -0.044 |
| **summary** | -0.0030 | 0.0161 | 0.000182 | 0.0171 | 0.0281 | -0.017, +0.009, +0.013, -0.020, -0.002, -0.000 |

**Q1: UNCLEAR** (UNCLEAR is not "no effect": the design detects about 0.036 RR reliably)

## Q2: second person vs second take (e = mix - pair, RR)

- e = **+0.0087** (SE 0.0218 = sqrt(boot 0.0210^2 + seed max(0.000207, 0.000139) / 6); threshold 1.645 SE = 0.0359)

| test set | e_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | +0.0577 | 0.0255 | 0.000134 | 0.0260 | 0.0427 | +0.059, +0.044, +0.058, +0.078, +0.057, +0.050 |
| hassan | +0.0355 | 0.0357 | 0.000549 | 0.0370 | 0.0609 | +0.021, +0.057, +0.029, +0.041, +0.001, +0.064 |
| paksign | -0.0670 | 0.0455 | 0.001055 | 0.0474 | 0.0779 | -0.034, -0.091, -0.070, -0.091, -0.096, -0.021 |
| **summary** | +0.0087 | 0.0210 | 0.000207 | 0.0218 | 0.0359 | +0.016, +0.003, +0.006, +0.009, -0.013, +0.031 |

**Q2: UNCLEAR -> no clear difference**

## st - ctrl (the practical total effect, RR; reported, not decisive)

- d = **+0.0131** (SE 0.0170 = sqrt(boot 0.0163^2 + seed max(0.000080, 0.000139) / 6); threshold 1.645 SE = 0.0279)

| test set | d_t | SE_boot,t | seed var | SE_t | 1.645 SE_t | per seed |
|---|---|---|---|---|---|---|
| hfad | +0.0644 | 0.0219 | 0.000087 | 0.0222 | 0.0366 | +0.071, +0.050, +0.072, +0.057, +0.072, +0.064 |
| hassan | +0.0332 | 0.0236 | 0.000572 | 0.0255 | 0.0420 | +0.073, +0.008, +0.042, +0.040, +0.023, +0.013 |
| paksign | -0.0583 | 0.0370 | 0.000606 | 0.0383 | 0.0630 | -0.082, -0.047, -0.057, -0.093, -0.029, -0.043 |
| **summary** | +0.0131 | 0.0163 | 0.000080 | 0.0170 | 0.0279 | +0.021, +0.004, +0.019, +0.001, +0.022, +0.012 |

## Product rule

- Q1 = UNCLEAR
- hfad all-words top-1, st - ctrl: +0.0583 (harm below -0.0439)
- hassan all-words top-1, st - ctrl: +0.0488 (harm below -0.0637)
- paksign all-words top-1, st - ctrl: -0.0473 (harm below -0.0710)
- **ST clips do not join the product recipe**

## Secondary (descriptive, not decisive)

### Hassan alone (already cut to the sign)

- d (st - dup) +0.0038, SE_t 0.0287; e (mix - pair) +0.0355, SE_t 0.0370

### By the true word's same-sign flag (RR)

| flag | contrast | hfad | hassan | paksign | mean |
|---|---|---|---|---|---|
| same | d = st - dup | +0.0421 | +0.0368 | -0.0783 | +0.0002 |
| same | e = mix - pair | +0.0591 | +0.0825 | -0.0779 | +0.0212 |
| variant | d = st - dup | +0.1016 | -0.0669 | -0.0385 | -0.0012 |
| variant | e = mix - pair | +0.0627 | -0.0472 | -0.0125 | +0.0010 |
| none | d = st - dup | -0.0003 | -0.1738 | -0.0428 | -0.0723 |
| none | e = mix - pair | -0.0148 | -0.2973 | -0.0888 | -0.1337 |

### Per person (RR / top-1)

| person | ctrl | dup | st | pair | mix | d = st - dup | e = mix - pair |
|---|---|---|---|---|---|---|---|
| HFAD | 0.529 / 0.450 | 0.539 / 0.468 | 0.594 / 0.508 | 0.530 / 0.455 | 0.588 / 0.508 | +0.0551 | +0.0577 |
| Hassan | 0.454 / 0.341 | 0.483 / 0.382 | 0.487 / 0.390 | 0.448 / 0.333 | 0.483 / 0.394 | +0.0038 | +0.0355 |
| P1 | 0.300 / 0.212 | 0.325 / 0.236 | 0.228 / 0.152 | 0.296 / 0.200 | 0.190 / 0.118 | -0.0969 | -0.1068 |
| P2 | 0.240 / 0.158 | 0.247 / 0.158 | 0.196 / 0.127 | 0.215 / 0.130 | 0.164 / 0.094 | -0.0506 | -0.0513 |
| P3 | 0.405 / 0.312 | 0.402 / 0.291 | 0.310 / 0.215 | 0.393 / 0.303 | 0.298 / 0.200 | -0.0920 | -0.0955 |
| P4 | 0.150 / 0.035 | 0.165 / 0.060 | 0.129 / 0.054 | 0.137 / 0.035 | 0.117 / 0.043 | -0.0365 | -0.0205 |
| P5 | 0.356 / 0.285 | 0.359 / 0.282 | 0.296 / 0.218 | 0.342 / 0.264 | 0.282 / 0.215 | -0.0632 | -0.0608 |

### Share of top-1 guesses on the 3 words without an ST clip (day, brother, Urdu)

| arm | hfad | hassan | paksign |
|---|---|---|---|
| ctrl | 0.038 | 0.049 | 0.092 |
| dup | 0.033 | 0.041 | 0.078 |
| st | 0.033 | 0.024 | 0.073 |
| pair | 0.033 | 0.061 | 0.083 |
| mix | 0.032 | 0.008 | 0.060 |
| (true share of those words) | 0.030 | 0.049 | 0.092 |
