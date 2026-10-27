# M7: role flip and INCLUDE shared signs on asl_stgcn_C (2-shot, seeds 0-2, paired over test words)

## HFAD: accuracy, mean over seeds (± sd over seeds), 95% CI over words

| condition | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) | top1 hassan41 (n=41) | top5 hassan41 (n=41) | top1 borrowed (n=45) | top5 borrowed (n=45) | top1 other (n=55) | top5 other (n=55) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl (1a = 2a) | 37.3 ± 1.2 [28, 47] | 57.7 ± 0.6 [48, 67] | 38.4 ± 1.6 [29, 48] | 59.9 ± 0.6 [50, 70] | 56.2 ± 2.1 [43, 69] | 82.6 ± 1.2 [72, 92] | 54.5 ± 1.4 [40, 68] | 74.0 ± 1.4 [60, 86] | 40.0 ± 2.2 [27, 53] | 65.2 ± 1.3 [51, 79] | 35.2 ± 1.0 [23, 48] | 51.5 ± 1.0 [38, 64] |
| 1c +Hassan | 43.3 ± 2.1 [34, 53] | 62.3 ± 0.6 [53, 71] | 45.2 ± 1.9 [35, 55] | 64.9 ± 0.6 [55, 74] | 64.6 ± 3.6 [51, 77] | 81.2 ± 2.1 [70, 91] | 69.9 ± 2.8 [56, 83] | 90.2 ± 0.0 [80, 98] | 43.7 ± 3.4 [30, 58] | 71.1 ± 0.0 [58, 84] | 43.0 ± 1.0 [30, 56] | 55.2 ± 1.0 [42, 68] |
| 2b +INCLUDE all | 43.0 ± 3.0 [34, 52] | 58.0 ± 1.7 [49, 67] | 44.4 ± 2.7 [35, 54] | 60.2 ± 1.9 [50, 70] | 66.0 ± 4.3 [53, 78] | 80.6 ± 1.2 [69, 91] | 52.8 ± 3.7 [38, 67] | 78.9 ± 1.4 [66, 90] | 51.9 ± 6.8 [39, 65] | 73.3 ± 2.2 [60, 85] | 35.8 ± 1.0 [24, 48] | 45.5 ± 1.8 [33, 58] |
| 2c +INCLUDE 1/run | 43.0 ± 1.0 [34, 53] | 59.3 ± 1.5 [50, 69] | 45.2 ± 1.1 [35, 55] | 61.6 ± 1.6 [52, 71] | 66.7 ± 2.1 [53, 79] | 81.9 ± 1.2 [71, 92] | 55.3 ± 2.8 [41, 70] | 79.7 ± 1.4 [67, 91] | 54.1 ± 1.3 [40, 69] | 74.8 ± 3.4 [62, 87] | 33.9 ± 1.0 [22, 46] | 46.7 ± 1.0 [33, 60] |
| m6a asl_stgcn_C | 37.3 ± 1.2 [28, 47] | 57.7 ± 0.6 [48, 67] | 38.4 ± 1.6 [29, 48] | 59.9 ± 0.6 [50, 70] | 56.2 ± 2.1 [43, 69] | 82.6 ± 1.2 [72, 92] | 54.5 ± 1.4 [40, 68] | 74.0 ± 1.4 [60, 86] | 40.0 ± 2.2 [27, 53] | 65.2 ± 1.3 [51, 79] | 35.2 ± 1.0 [23, 48] | 51.5 ± 1.0 [38, 64] |

## HFAD: paired contrasts (A - B, percentage points)

| family | subset | metric | A | B | A % | B % | diff | 95% CI words | 95% CI words x seeds | p perm | p Holm | words A/B better |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 HFAD top1 (3 tests) | hassan41 (n=41) | top1 | 1c +Hassan | ctrl (1a = 2a) | 69.9 | 54.5 | +15.4 | +1.6 to +29.3 | +1.6 to +29.3 | 0.048 | 0.145 | 10/4 |
| E1 HFAD top1 (3 tests) | all (n=100) | top1 | 1c +Hassan | ctrl (1a = 2a) | 43.3 | 37.3 | +6.0 | -0.0 to +12.7 | -1.0 to +13.0 | 0.085 | 0.171 | 13/8 |
| E1 HFAD top1 (3 tests) | clean (n=48) | top1 | 1c +Hassan | ctrl (1a = 2a) | 64.6 | 56.2 | +8.3 | +0.0 to +17.4 | -0.7 to +18.8 | 0.089 | 0.171 | 8/3 |
| extra (no Holm) | full (n=93) | top1 | 1c +Hassan | ctrl (1a = 2a) | 45.2 | 38.4 | +6.8 | +0.4 to +13.6 | -0.4 to +14.3 | 0.067 |  | 13/7 |
| E2 hfad top1 (6 tests) | all (n=100) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 43.0 | 37.3 | +5.7 | -3.0 to +14.3 | -3.7 to +14.7 | 0.226 | 0.820 | 18/9 |
| E2 hfad top1 (6 tests) | full (n=93) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 44.4 | 38.4 | +6.1 | -3.2 to +15.1 | -3.9 to +16.1 | 0.226 | 0.820 | 18/9 |
| E2 hfad top1 (6 tests) | clean (n=48) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 66.0 | 56.2 | +9.7 | -4.2 to +23.6 | -4.9 to +25.0 | 0.217 | 0.820 | 13/5 |
| E2 hfad top1 (6 tests) | all (n=100) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 43.0 | 37.3 | +5.7 | -2.0 to +13.7 | -2.7 to +14.3 | 0.191 | 0.820 | 14/9 |
| E2 hfad top1 (6 tests) | full (n=93) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 45.2 | 38.4 | +6.8 | -1.4 to +15.4 | -1.8 to +15.4 | 0.137 | 0.820 | 14/8 |
| E2 hfad top1 (6 tests) | clean (n=48) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 66.7 | 56.2 | +10.4 | -1.4 to +22.9 | -2.8 to +23.6 | 0.141 | 0.820 | 9/4 |
| extra (no Holm) | borrowed (n=45) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 51.9 | 40.0 | +11.9 | -3.7 to +27.4 | -5.9 to +29.6 | 0.186 |  | 12/6 |
| extra (no Holm) | other (n=55) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 35.8 | 35.2 | +0.6 | -7.9 to +8.5 | -7.9 to +9.1 | 1.000 |  | 6/3 |
| extra (no Holm) | borrowed (n=45) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 54.1 | 40.0 | +14.1 | -0.7 to +29.6 | -1.5 to +29.6 | 0.095 |  | 11/5 |
| extra (no Holm) | other (n=55) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 33.9 | 35.2 | -1.2 | -7.9 to +4.8 | -8.5 to +6.1 | 0.844 |  | 3/4 |
| reproduction (no Holm) | all (n=100) | top1 | ctrl (1a = 2a) | m6a asl_stgcn_C | 37.3 | 37.3 | +0.0 | +0.0 to +0.0 | -3.0 to +2.7 | 1.000 |  | 0/0 |
| reproduction (no Holm) | clean (n=48) | top1 | ctrl (1a = 2a) | m6a asl_stgcn_C | 56.2 | 56.2 | +0.0 | +0.0 to +0.0 | -4.9 to +4.2 | 1.000 |  | 0/0 |
| E1 HFAD top5 (3 tests) | hassan41 (n=41) | top5 | 1c +Hassan | ctrl (1a = 2a) | 90.2 | 74.0 | +16.3 | +4.9 to +29.3 | +4.9 to +29.3 | 0.016 | 0.047 | 7/1 |
| E1 HFAD top5 (3 tests) | all (n=100) | top5 | 1c +Hassan | ctrl (1a = 2a) | 62.3 | 57.7 | +4.7 | -0.7 to +10.3 | -0.7 to +10.7 | 0.139 | 0.277 | 8/6 |
| E1 HFAD top5 (3 tests) | clean (n=48) | top5 | 1c +Hassan | ctrl (1a = 2a) | 81.2 | 82.6 | -1.4 | -6.9 to +4.9 | -8.3 to +4.9 | 0.875 | 0.875 | 1/3 |
| extra (no Holm) | full (n=93) | top5 | 1c +Hassan | ctrl (1a = 2a) | 64.9 | 59.9 | +5.0 | -0.7 to +11.5 | -1.4 to +11.5 | 0.139 |  | 8/6 |
| E2 hfad top5 (6 tests) | all (n=100) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 58.0 | 57.7 | +0.3 | -7.0 to +7.7 | -7.3 to +7.7 | 1.000 | 1.000 | 9/9 |
| E2 hfad top5 (6 tests) | full (n=93) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 60.2 | 59.9 | +0.4 | -7.5 to +8.2 | -7.9 to +8.2 | 1.000 | 1.000 | 9/9 |
| E2 hfad top5 (6 tests) | clean (n=48) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 80.6 | 82.6 | -2.1 | -12.5 to +8.3 | -12.5 to +8.3 | 0.844 | 1.000 | 3/5 |
| E2 hfad top5 (6 tests) | all (n=100) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 59.3 | 57.7 | +1.7 | -5.0 to +8.3 | -5.3 to +8.7 | 0.700 | 1.000 | 8/8 |
| E2 hfad top5 (6 tests) | full (n=93) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 61.6 | 59.9 | +1.8 | -5.4 to +9.0 | -5.7 to +9.0 | 0.700 | 1.000 | 8/8 |
| E2 hfad top5 (6 tests) | clean (n=48) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 81.9 | 82.6 | -0.7 | -10.4 to +9.0 | -10.4 to +9.0 | 1.000 | 1.000 | 3/5 |
| extra (no Holm) | borrowed (n=45) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 73.3 | 65.2 | +8.1 | -5.9 to +22.2 | -6.7 to +23.0 | 0.336 |  | 9/4 |
| extra (no Holm) | other (n=55) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 45.5 | 51.5 | -6.1 | -12.1 to -1.2 | -12.7 to -0.6 | 0.062 |  | 0/5 |
| extra (no Holm) | borrowed (n=45) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 74.8 | 65.2 | +9.6 | -3.0 to +23.0 | -3.0 to +23.0 | 0.203 |  | 8/4 |
| extra (no Holm) | other (n=55) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 46.7 | 51.5 | -4.8 | -10.3 to -0.6 | -10.9 to +0.0 | 0.125 |  | 0/4 |
| reproduction (no Holm) | all (n=100) | top5 | ctrl (1a = 2a) | m6a asl_stgcn_C | 57.7 | 57.7 | +0.0 | +0.0 to +0.0 | -1.7 to +1.7 | 1.000 |  | 0/0 |
| reproduction (no Holm) | clean (n=48) | top5 | ctrl (1a = 2a) | m6a asl_stgcn_C | 82.6 | 82.6 | +0.0 | +0.0 to +0.0 | -2.1 to +2.8 | 1.000 |  | 0/0 |

## HFAD: difference-in-differences, borrowed (45) vs other words

| family | within | metric | A - B | n borrowed / other | change borrowed | change other | DiD | 95% CI | p perm | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 DiD hfad top1 (2 tests) | all | top1 | 2b +INCLUDE all - ctrl (1a = 2a) | 45 / 55 | +11.9 | +0.6 | +11.2 | -6.4 to +29.6 | 0.223 | 0.223 |
| E2 DiD hfad top1 (2 tests) | all | top1 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 45 / 55 | +14.1 | -1.2 | +15.3 | -1.6 to +32.1 | 0.067 | 0.134 |
| extra (no Holm) | clean | top1 | 2b +INCLUDE all - ctrl (1a = 2a) | 21 / 27 | +15.9 | +4.9 | +10.9 | -19.9 to +41.3 | 0.506 |  |
| extra (no Holm) | clean | top1 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 21 / 27 | +22.2 | +1.2 | +21.0 | -6.7 to +47.4 | 0.128 |  |
| E2 DiD hfad top5 (2 tests) | all | top5 | 2b +INCLUDE all - ctrl (1a = 2a) | 45 / 55 | +8.1 | -6.1 | +14.2 | -0.9 to +29.9 | 0.057 | 0.073 |
| E2 DiD hfad top5 (2 tests) | all | top5 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 45 / 55 | +9.6 | -4.8 | +14.5 | +0.7 to +28.6 | 0.036 | 0.073 |
| extra (no Holm) | clean | top5 | 2b +INCLUDE all - ctrl (1a = 2a) | 21 / 27 | +4.8 | -7.4 | +12.2 | -9.5 to +34.9 | 0.339 |  |
| extra (no Holm) | clean | top5 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 21 / 27 | +7.9 | -7.4 | +15.3 | -4.8 to +36.7 | 0.183 |  |

## HASSAN: accuracy, mean over seeds (± sd over seeds), 95% CI over words

| condition | top1 all (n=41) | top5 all (n=41) | top1 full (n=39) | top5 full (n=39) | top1 clean (n=18) | top5 clean (n=18) | top1 borrowed (n=24) | top5 borrowed (n=24) | top1 other (n=17) | top5 other (n=17) |
|---|---|---|---|---|---|---|---|---|---|---|
| ctrl (1a = 2a) | 25.2 ± 3.7 [14, 37] | 49.6 ± 1.4 [35, 64] | 26.5 ± 3.9 [15, 39] | 49.6 ± 1.5 [35, 64] | 51.9 ± 6.4 [31, 72] | 87.0 ± 3.2 [70, 100] | 19.4 ± 2.4 [7, 35] | 50.0 ± 0.0 [31, 69] | 33.3 ± 6.8 [14, 53] | 49.0 ± 3.4 [27, 71] |
| 1b +HFAD | 30.1 ± 1.4 [17, 45] | 58.5 ± 2.4 [44, 72] | 31.6 ± 1.5 [18, 46] | 59.0 ± 2.6 [44, 74] | 55.6 ± 0.0 [33, 78] | 83.3 ± 0.0 [67, 100] | 20.8 ± 0.0 [4, 38] | 54.2 ± 4.2 [36, 72] | 43.1 ± 3.4 [20, 67] | 64.7 ± 0.0 [41, 88] |
| 2b +INCLUDE all | 9.8 ± 2.4 [2, 19] | 39.0 ± 0.0 [25, 53] | 7.7 ± 2.6 [1, 16] | 38.5 ± 0.0 [25, 53] | 16.7 ± 5.6 [4, 33] | 51.9 ± 6.4 [30, 74] | 12.5 ± 4.2 [3, 26] | 51.4 ± 2.4 [33, 69] | 5.9 ± 0.0 [0, 18] | 21.6 ± 3.4 [6, 41] |
| 2c +INCLUDE 1/run | 13.8 ± 5.1 [5, 24] | 37.4 ± 5.1 [24, 52] | 12.0 ± 5.3 [4, 21] | 36.8 ± 5.3 [23, 51] | 20.4 ± 6.4 [6, 39] | 51.9 ± 3.2 [30, 74] | 19.4 ± 8.7 [7, 35] | 47.2 ± 8.7 [29, 65] | 5.9 ± 0.0 [0, 18] | 23.5 ± 0.0 [6, 47] |
| m6a asl_stgcn_C | 25.2 ± 3.7 [14, 37] | 49.6 ± 1.4 [35, 64] | 26.5 ± 3.9 [15, 39] | 49.6 ± 1.5 [35, 64] | 51.9 ± 6.4 [31, 72] | 87.0 ± 3.2 [70, 100] | 19.4 ± 2.4 [7, 35] | 50.0 ± 0.0 [31, 69] | 33.3 ± 6.8 [14, 53] | 49.0 ± 3.4 [27, 71] |

## HASSAN: paired contrasts (A - B, percentage points)

| family | subset | metric | A | B | A % | B % | diff | 95% CI words | 95% CI words x seeds | p perm | p Holm | words A/B better |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 Hassan top1 (3 tests) | all (n=41) | top1 | 1b +HFAD | ctrl (1a = 2a) | 30.1 | 25.2 | +4.9 | -1.6 to +12.2 | -3.3 to +14.6 | 0.285 | 0.855 | 6/3 |
| E1 Hassan top1 (3 tests) | full (n=39) | top1 | 1b +HFAD | ctrl (1a = 2a) | 31.6 | 26.5 | +5.1 | -1.7 to +12.8 | -3.4 to +15.4 | 0.285 | 0.855 | 6/3 |
| E1 Hassan top1 (3 tests) | clean (n=18) | top1 | 1b +HFAD | ctrl (1a = 2a) | 55.6 | 51.9 | +3.7 | -7.4 to +18.5 | -11.1 to +20.4 | 0.844 | 0.855 | 3/3 |
| E2 hassan top1 (6 tests) | all (n=41) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 9.8 | 25.2 | -15.4 | -26.8 to -4.1 | -28.5 to -3.3 | 0.017 | 0.051 | 1/11 |
| E2 hassan top1 (6 tests) | full (n=39) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 7.7 | 26.5 | -18.8 | -29.9 to -9.4 | -30.8 to -7.7 | 0.0010 | 0.0059 | 0/11 |
| E2 hassan top1 (6 tests) | clean (n=18) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 16.7 | 51.9 | -35.2 | -53.7 to -16.7 | -59.3 to -13.0 | 0.0039 | 0.020 | 0/9 |
| E2 hassan top1 (6 tests) | all (n=41) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 13.8 | 25.2 | -11.4 | -23.6 to +0.0 | -25.2 to +2.4 | 0.093 | 0.093 | 3/10 |
| E2 hassan top1 (6 tests) | full (n=39) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 12.0 | 26.5 | -14.5 | -25.6 to -4.3 | -28.2 to -0.9 | 0.021 | 0.051 | 2/10 |
| E2 hassan top1 (6 tests) | clean (n=18) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 20.4 | 51.9 | -31.5 | -50.0 to -14.8 | -53.7 to -11.1 | 0.0078 | 0.031 | 0/8 |
| extra (no Holm) | borrowed (n=24) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 12.5 | 19.4 | -6.9 | -20.8 to +6.9 | -22.2 to +8.3 | 0.438 |  | 1/5 |
| extra (no Holm) | other (n=17) | top1 | 2b +INCLUDE all | ctrl (1a = 2a) | 5.9 | 33.3 | -27.5 | -47.1 to -9.8 | -49.0 to -7.8 | 0.031 |  | 0/6 |
| extra (no Holm) | borrowed (n=24) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 19.4 | 19.4 | -0.0 | -12.5 to +13.9 | -16.7 to +18.1 | 1.000 |  | 3/4 |
| extra (no Holm) | other (n=17) | top1 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 5.9 | 33.3 | -27.5 | -47.1 to -9.8 | -49.0 to -7.8 | 0.031 |  | 0/6 |
| reproduction (no Holm) | all (n=41) | top1 | ctrl (1a = 2a) | m6a asl_stgcn_C | 25.2 | 25.2 | +0.0 | +0.0 to +0.0 | -7.3 to +7.3 | 1.000 |  | 0/0 |
| reproduction (no Holm) | clean (n=18) | top1 | ctrl (1a = 2a) | m6a asl_stgcn_C | 51.9 | 51.9 | +0.0 | +0.0 to +0.0 | -14.8 to +13.0 | 1.000 |  | 0/0 |
| E1 Hassan top5 (3 tests) | all (n=41) | top5 | 1b +HFAD | ctrl (1a = 2a) | 58.5 | 49.6 | +8.9 | +0.8 to +17.9 | +0.0 to +19.5 | 0.080 | 0.240 | 9/2 |
| E1 Hassan top5 (3 tests) | full (n=39) | top5 | 1b +HFAD | ctrl (1a = 2a) | 59.0 | 49.6 | +9.4 | +0.9 to +18.8 | +0.0 to +20.5 | 0.080 | 0.240 | 9/2 |
| E1 Hassan top5 (3 tests) | clean (n=18) | top5 | 1b +HFAD | ctrl (1a = 2a) | 83.3 | 87.0 | -3.7 | -11.1 to +0.0 | -16.7 to +0.0 | 1.000 | 1.000 | 0/1 |
| E2 hassan top5 (6 tests) | all (n=41) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 39.0 | 49.6 | -10.6 | -26.0 to +4.1 | -26.0 to +4.9 | 0.212 | 0.472 | 5/10 |
| E2 hassan top5 (6 tests) | full (n=39) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 38.5 | 49.6 | -11.1 | -26.5 to +4.3 | -27.4 to +4.3 | 0.212 | 0.472 | 5/10 |
| E2 hassan top5 (6 tests) | clean (n=18) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 51.9 | 87.0 | -35.2 | -57.4 to -14.8 | -59.3 to -13.0 | 0.016 | 0.094 | 0/7 |
| E2 hassan top5 (6 tests) | all (n=41) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 37.4 | 49.6 | -12.2 | -26.0 to +0.8 | -27.6 to +2.4 | 0.118 | 0.472 | 4/9 |
| E2 hassan top5 (6 tests) | full (n=39) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 36.8 | 49.6 | -12.8 | -27.4 to +1.7 | -28.2 to +2.6 | 0.118 | 0.472 | 4/9 |
| E2 hassan top5 (6 tests) | clean (n=18) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 51.9 | 87.0 | -35.2 | -55.6 to -14.8 | -57.4 to -14.8 | 0.016 | 0.094 | 0/7 |
| extra (no Holm) | borrowed (n=24) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 51.4 | 50.0 | +1.4 | -19.4 to +22.2 | -18.1 to +23.6 | 1.000 |  | 5/4 |
| extra (no Holm) | other (n=17) | top5 | 2b +INCLUDE all | ctrl (1a = 2a) | 21.6 | 49.0 | -27.5 | -47.1 to -9.8 | -49.0 to -9.8 | 0.031 |  | 0/6 |
| extra (no Holm) | borrowed (n=24) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 47.2 | 50.0 | -2.8 | -20.8 to +15.3 | -22.2 to +18.1 | 0.898 |  | 4/4 |
| extra (no Holm) | other (n=17) | top5 | 2c +INCLUDE 1/run | ctrl (1a = 2a) | 23.5 | 49.0 | -25.5 | -45.1 to -7.8 | -47.1 to -7.8 | 0.062 |  | 0/5 |
| reproduction (no Holm) | all (n=41) | top5 | ctrl (1a = 2a) | m6a asl_stgcn_C | 49.6 | 49.6 | +0.0 | +0.0 to +0.0 | -4.1 to +4.1 | 1.000 |  | 0/0 |
| reproduction (no Holm) | clean (n=18) | top5 | ctrl (1a = 2a) | m6a asl_stgcn_C | 87.0 | 87.0 | +0.0 | +0.0 to +0.0 | -7.4 to +7.4 | 1.000 |  | 0/0 |

## HASSAN: difference-in-differences, borrowed (45) vs other words

| family | within | metric | A - B | n borrowed / other | change borrowed | change other | DiD | 95% CI | p perm | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 DiD hassan top1 (2 tests) | all | top1 | 2b +INCLUDE all - ctrl (1a = 2a) | 24 / 17 | -6.9 | -27.5 | +20.5 | -2.1 to +44.4 | 0.099 | 0.099 |
| E2 DiD hassan top1 (2 tests) | all | top1 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 24 / 17 | -0.0 | -27.5 | +27.5 | +5.4 to +51.5 | 0.029 | 0.057 |
| extra (no Holm) | clean | top1 | 2b +INCLUDE all - ctrl (1a = 2a) | 12 / 6 | -22.2 | -61.1 | +38.9 | -2.8 to +77.8 | 0.077 |  |
| extra (no Holm) | clean | top1 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 12 / 6 | -16.7 | -61.1 | +44.4 | +2.8 to +80.6 | 0.037 |  |
| E2 DiD hassan top5 (2 tests) | all | top5 | 2b +INCLUDE all - ctrl (1a = 2a) | 24 / 17 | +1.4 | -27.5 | +28.8 | +1.8 to +56.9 | 0.065 | 0.130 |
| E2 DiD hassan top5 (2 tests) | all | top5 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 24 / 17 | -2.8 | -25.5 | +22.7 | -2.7 to +49.8 | 0.131 | 0.131 |
| extra (no Holm) | clean | top5 | 2b +INCLUDE all - ctrl (1a = 2a) | 12 / 6 | -27.8 | -50.0 | +22.2 | -25.0 to +66.7 | 0.492 |  |
| extra (no Holm) | clean | top5 | 2c +INCLUDE 1/run - ctrl (1a = 2a) | 12 / 6 | -27.8 | -50.0 | +22.2 | -25.0 to +66.7 | 0.403 |  |

## Borrowed words that got worse with INCLUDE (2b vs control; 9 of 45)

A hint for a PSL-fluent reviewer (the ISL sign may differ from the PSL sign), not a decision.

| word | HFAD subset | HFAD top-1 ctrl -> 2b | HFAD d p(true) | Hassan subset | Hassan top-1 ctrl -> 2b | Hassan d p(true) | flag |
|---|---|---|---|---|---|---|---|
| school | full | 0.667 -> 0.0 | -0.2504 | - | - -> - | - | top-1 down: hfad |
| pink | clean | 1.0 -> 0.333 | -0.4919 | clean | 0.667 -> 0.0 | -0.2458 | top-1 down: hfad, hassan |
| mother | clean | 1.0 -> 0.0 | -0.8241 | clean | 0.0 -> 0.0 | 0.11 | top-1 down: hfad |
| girl | full | 0.667 -> 0.0 | -0.0406 | full | 0.0 -> 0.0 | -0.0273 | top-1 down: hfad |
| husband | clean | 1.0 -> 0.0 | -0.7698 | clean | 0.333 -> 0.0 | 0.0034 | top-1 down: hfad, hassan |
| wife | clean | 1.0 -> 1.0 | -0.0716 | clean | 1.0 -> 0.667 | -0.2306 | top-1 down: hassan |
| Friday | clean | 1.0 -> 1.0 | 0.0831 | clean | 0.333 -> 0.0 | -0.3469 | top-1 down: hassan |
| minute | clean | 1.0 -> 0.0 | -0.3115 | clean | 0.0 -> 0.0 | -0.0024 | top-1 down: hfad |
| Good | clean | 1.0 -> 1.0 | -0.0099 | clean | 1.0 -> 0.0 | -0.6039 | top-1 down: hassan |

## EXPLORATORY (post-hoc, not pre-registered): prior shift towards the borrowed classes

| test | condition | quantity | value % | n | 95% CI | p perm |
|---|---|---|---|---|---|---|
| hfad | ctrl (1a = 2a) | share of top-1 predictions in the 45 borrowed classes | 40.0 | 100 |  |  |
| hfad | ctrl (1a = 2a) | non-borrowed clips predicted as a borrowed class | 23.6 | 55 |  |  |
| hfad | ctrl (1a = 2a) | 45-way closed-set top-1 on borrowed clips | 46.7 | 45 |  |  |
| hfad | 1c +Hassan | share of top-1 predictions in the 45 borrowed classes | 45.7 | 100 |  |  |
| hfad | 1c +Hassan | non-borrowed clips predicted as a borrowed class | 24.2 | 55 |  |  |
| hfad | 1c +Hassan | 45-way closed-set top-1 on borrowed clips | 50.4 | 45 |  |  |
| hfad | 2b +INCLUDE all | share of top-1 predictions in the 45 borrowed classes | 72.0 | 100 |  |  |
| hfad | 2b +INCLUDE all | non-borrowed clips predicted as a borrowed class | 55.8 | 55 |  |  |
| hfad | 2b +INCLUDE all | 45-way closed-set top-1 on borrowed clips | 52.6 | 45 |  |  |
| hfad | 2c +INCLUDE 1/run | share of top-1 predictions in the 45 borrowed classes | 69.0 | 100 |  |  |
| hfad | 2c +INCLUDE 1/run | non-borrowed clips predicted as a borrowed class | 53.9 | 55 |  |  |
| hfad | 2c +INCLUDE 1/run | 45-way closed-set top-1 on borrowed clips | 54.1 | 45 |  |  |
| hfad | 1c +Hassan | 45-way closed-set top-1: change vs ctrl (pp) | 3.7 | 45 | -8.9 to +17.0 | 0.654 |
| hfad | 2b +INCLUDE all | 45-way closed-set top-1: change vs ctrl (pp) | 5.9 | 45 | -10.4 to +22.2 | 0.550 |
| hfad | 2c +INCLUDE 1/run | 45-way closed-set top-1: change vs ctrl (pp) | 7.4 | 45 | -8.1 to +23.0 | 0.409 |
| hassan | ctrl (1a = 2a) | share of top-1 predictions in the 45 borrowed classes | 55.3 | 41 |  |  |
| hassan | ctrl (1a = 2a) | non-borrowed clips predicted as a borrowed class | 25.5 | 17 |  |  |
| hassan | ctrl (1a = 2a) | 45-way closed-set top-1 on borrowed clips | 30.6 | 24 |  |  |
| hassan | 1b +HFAD | share of top-1 predictions in the 45 borrowed classes | 52.0 | 41 |  |  |
| hassan | 1b +HFAD | non-borrowed clips predicted as a borrowed class | 9.8 | 17 |  |  |
| hassan | 1b +HFAD | 45-way closed-set top-1 on borrowed clips | 26.4 | 24 |  |  |
| hassan | 2b +INCLUDE all | share of top-1 predictions in the 45 borrowed classes | 88.6 | 41 |  |  |
| hassan | 2b +INCLUDE all | non-borrowed clips predicted as a borrowed class | 74.5 | 17 |  |  |
| hassan | 2b +INCLUDE all | 45-way closed-set top-1 on borrowed clips | 12.5 | 24 |  |  |
| hassan | 2c +INCLUDE 1/run | share of top-1 predictions in the 45 borrowed classes | 82.9 | 41 |  |  |
| hassan | 2c +INCLUDE 1/run | non-borrowed clips predicted as a borrowed class | 68.6 | 17 |  |  |
| hassan | 2c +INCLUDE 1/run | 45-way closed-set top-1 on borrowed clips | 19.4 | 24 |  |  |
| hassan | 1b +HFAD | 45-way closed-set top-1: change vs ctrl (pp) | -4.2 | 24 | -15.3 to +4.2 | 0.688 |
| hassan | 2b +INCLUDE all | 45-way closed-set top-1: change vs ctrl (pp) | -18.1 | 24 | -31.9 to -6.9 | 0.016 |
| hassan | 2c +INCLUDE 1/run | 45-way closed-set top-1: change vs ctrl (pp) | -11.1 | 24 | -25.0 to +2.8 | 0.195 |

Weaker hint (top-1 not down, but the true-class probability fell on every test signer with the word): pen, student, red, evening, night, beautiful.
