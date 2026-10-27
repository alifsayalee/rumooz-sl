# M6a: ASL-pretrained ST-GCN with the M5 rungs (paired over test words)

## HFAD: accuracy (mean over seeds 0-2, %; 95% CI over words)

| condition | shots | top1 all | top5 all | top1 full | top5 full | top1 clean | top5 clean |
|---|---|---|---|---|---|---|---|
| asl_stgcn (M3 protocol) | 1 | 35.3 ± 1.5 (n=100) | 53.3 ± 2.5 (n=100) | 36.6 ± 1.1 (n=93) | 55.2 ± 3.3 (n=93) | 55.6 ± 2.4 (n=48) | 74.3 ± 4.8 (n=48) |
| asl_stgcn (M3 protocol) | 2 | 39.0 ± 1.7 (n=100) | 54.0 ± 1.0 (n=100) | 40.1 ± 2.5 (n=93) | 55.6 ± 1.2 (n=93) | 56.2 ± 4.2 (n=48) | 74.3 ± 3.2 (n=48) |
| asl_stgcn (M4 run) | 1 | 35.3 ± 1.5 (n=100) | 53.3 ± 2.5 (n=100) | 36.6 ± 1.1 (n=93) | 55.2 ± 3.3 (n=93) | 55.6 ± 2.4 (n=48) | 74.3 ± 4.8 (n=48) |
| asl_stgcn (M4 run) | 2 | 39.0 ± 1.7 (n=100) | 54.0 ± 1.0 (n=100) | 40.1 ± 2.5 (n=93) | 55.6 ± 1.2 (n=93) | 56.2 ± 4.2 (n=48) | 74.3 ± 3.2 (n=48) |
| include_dpc_B (M5) | 1 | 19.7 ± 1.5 (n=100) | 44.0 ± 0.0 (n=100) | 21.1 ± 1.6 (n=93) | 46.2 ± 0.0 (n=93) | 33.3 ± 3.6 (n=48) | 59.0 ± 3.2 (n=48) |
| include_dpc_B (M5) | 2 | 24.3 ± 2.5 (n=100) | 49.0 ± 1.0 (n=100) | 26.2 ± 2.7 (n=93) | 52.0 ± 1.6 (n=93) | 38.2 ± 3.2 (n=48) | 66.0 ± 1.2 (n=48) |
| include_dpc_C (M5) | 1 | 21.0 ± 2.6 (n=100) | 46.3 ± 1.5 (n=100) | 22.6 ± 2.8 (n=93) | 49.1 ± 1.6 (n=93) | 34.7 ± 3.2 (n=48) | 64.6 ± 3.6 (n=48) |
| include_dpc_C (M5) | 2 | 25.3 ± 0.6 (n=100) | 47.0 ± 4.0 (n=100) | 27.2 ± 0.6 (n=93) | 50.2 ± 4.3 (n=93) | 42.4 ± 1.2 (n=48) | 69.4 ± 3.2 (n=48) |
| include_slgcn_B (M5) | 1 | 15.3 ± 1.5 (n=100) | 38.7 ± 2.1 (n=100) | 16.5 ± 1.6 (n=93) | 41.2 ± 2.5 (n=93) | 23.6 ± 4.3 (n=48) | 54.2 ± 3.6 (n=48) |
| include_slgcn_B (M5) | 2 | 22.0 ± 3.5 (n=100) | 43.0 ± 3.0 (n=100) | 23.3 ± 4.1 (n=93) | 45.9 ± 3.8 (n=93) | 32.6 ± 2.4 (n=48) | 55.6 ± 7.3 (n=48) |
| include_slgcn_C (M5) | 1 | 21.3 ± 0.6 (n=100) | 43.0 ± 3.5 (n=100) | 22.9 ± 0.6 (n=93) | 46.2 ± 3.7 (n=93) | 34.0 ± 1.2 (n=48) | 63.9 ± 5.2 (n=48) |
| include_slgcn_C (M5) | 2 | 24.7 ± 1.2 (n=100) | 45.0 ± 2.0 (n=100) | 26.5 ± 1.2 (n=93) | 48.4 ± 2.2 (n=93) | 36.8 ± 1.2 (n=48) | 65.3 ± 3.2 (n=48) |
| stgcn_scratch (M3 protocol) | 1 | 4.3 ± 0.6 (n=100) | 16.3 ± 2.9 (n=100) | 4.7 ± 0.6 (n=93) | 17.2 ± 2.8 (n=93) | 5.6 ± 3.2 (n=48) | 16.7 ± 2.1 (n=48) |
| stgcn_scratch (M3 protocol) | 2 | 6.0 ± 0.0 (n=100) | 17.7 ± 2.5 (n=100) | 6.5 ± 0.0 (n=93) | 18.6 ± 2.2 (n=93) | 9.0 ± 3.2 (n=48) | 21.5 ± 2.4 (n=48) |

## HFAD: paired contrasts (A - B)

| family | subset | metric | A | B | A % | B % | diff (pp) | 95% CI | p perm | p Holm | words A/B better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 35.3 | 21.0 | +14.3 | +7.0 to +21.7 | 0.0003 |  | 29/9 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 39.0 | 25.3 | +13.7 | +4.7 to +22.3 | 0.0040 |  | 25/11 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 35.3 | 21.3 | +14.0 | +6.7 to +21.3 | 0.0004 |  | 33/8 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 39.0 | 24.7 | +14.3 | +4.7 to +24.0 | 0.0066 |  | 28/10 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 35.3 | 35.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 39.0 | 39.0 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 53.3 | 46.3 | +7.0 | -1.7 to +15.7 | 0.138 |  | 29/17 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 54.0 | 47.0 | +7.0 | -2.0 to +15.7 | 0.139 |  | 28/17 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 53.3 | 43.0 | +10.3 | +1.0 to +19.7 | 0.041 |  | 33/15 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 54.0 | 45.0 | +9.0 | -0.3 to +18.3 | 0.068 |  | 26/14 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 53.3 | 53.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 54.0 | 54.0 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 36.6 | 22.6 | +14.0 | +6.5 to +21.9 | 0.0006 |  | 27/9 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 40.1 | 27.2 | +12.9 | +3.6 to +22.2 | 0.010 |  | 23/11 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 36.6 | 22.9 | +13.6 | +5.7 to +21.5 | 0.0011 |  | 31/8 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 40.1 | 26.5 | +13.6 | +3.2 to +24.0 | 0.015 |  | 26/10 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 36.6 | 36.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 40.1 | 40.1 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 55.2 | 49.1 | +6.1 | -3.2 to +15.1 | 0.229 |  | 26/17 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 55.6 | 50.2 | +5.4 | -3.6 to +14.7 | 0.285 |  | 25/17 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 55.2 | 46.2 | +9.0 | -1.1 to +19.0 | 0.092 |  | 30/15 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 55.6 | 48.4 | +7.2 | -2.5 to +16.8 | 0.162 |  | 23/14 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 55.2 | 55.2 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 55.6 | 55.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 55.6 | 34.7 | +20.8 | +8.3 to +33.3 | 0.0030 |  | 18/6 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 56.2 | 42.4 | +13.9 | -0.7 to +28.5 | 0.091 |  | 15/9 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 55.6 | 34.0 | +21.5 | +9.7 to +33.3 | 0.0010 |  | 22/4 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 56.2 | 36.8 | +19.4 | +4.2 to +34.0 | 0.019 |  | 17/5 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 55.6 | 55.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 56.2 | 56.2 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 74.3 | 64.6 | +9.7 | -2.8 to +22.2 | 0.173 |  | 13/6 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 74.3 | 69.4 | +4.9 | -7.6 to +17.4 | 0.530 |  | 12/9 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 74.3 | 63.9 | +10.4 | -3.5 to +24.3 | 0.192 |  | 15/8 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 74.3 | 65.3 | +9.0 | -4.2 to +22.2 | 0.231 |  | 13/7 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 74.3 | 74.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 74.3 | 74.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |

## HASSAN: accuracy (mean over seeds 0-2, %; 95% CI over words)

| condition | shots | top1 all | top5 all | top1 full | top5 full | top1 clean | top5 clean |
|---|---|---|---|---|---|---|---|
| asl_stgcn (M3 protocol) | 1 | 22.0 ± 6.5 (n=41) | 42.3 ± 6.1 (n=41) | 22.2 ± 6.5 (n=39) | 41.9 ± 6.5 (n=39) | 38.9 ± 11.1 (n=18) | 61.1 ± 9.6 (n=18) |
| asl_stgcn (M3 protocol) | 2 | 24.4 ± 0.0 (n=41) | 50.4 ± 7.8 (n=41) | 24.8 ± 1.5 (n=39) | 50.4 ± 8.2 (n=39) | 42.6 ± 3.2 (n=18) | 77.8 ± 14.7 (n=18) |
| include_dpc_B (M5) | 1 | 15.4 ± 2.8 (n=41) | 35.0 ± 3.7 (n=41) | 16.2 ± 3.0 (n=39) | 34.2 ± 3.9 (n=39) | 31.5 ± 3.2 (n=18) | 50.0 ± 5.6 (n=18) |
| include_dpc_B (M5) | 2 | 15.4 ± 1.4 (n=41) | 33.3 ± 5.1 (n=41) | 13.7 ± 1.5 (n=39) | 32.5 ± 5.3 (n=39) | 27.8 ± 5.6 (n=18) | 48.1 ± 3.2 (n=18) |
| include_dpc_C (M5) | 1 | 12.2 ± 2.4 (n=41) | 25.2 ± 6.1 (n=41) | 12.8 ± 2.6 (n=39) | 24.8 ± 6.5 (n=39) | 25.9 ± 6.4 (n=18) | 42.6 ± 8.5 (n=18) |
| include_dpc_C (M5) | 2 | 12.2 ± 0.0 (n=41) | 24.4 ± 2.4 (n=41) | 12.8 ± 0.0 (n=39) | 23.1 ± 2.6 (n=39) | 27.8 ± 0.0 (n=18) | 37.0 ± 6.4 (n=18) |
| include_slgcn_B (M5) | 1 | 21.1 ± 1.4 (n=41) | 36.6 ± 0.0 (n=41) | 22.2 ± 1.5 (n=39) | 38.5 ± 0.0 (n=39) | 29.6 ± 3.2 (n=18) | 55.6 ± 0.0 (n=18) |
| include_slgcn_B (M5) | 2 | 20.3 ± 3.7 (n=41) | 37.4 ± 5.1 (n=41) | 21.4 ± 3.9 (n=39) | 39.3 ± 5.3 (n=39) | 25.9 ± 3.2 (n=18) | 51.9 ± 11.6 (n=18) |
| include_slgcn_C (M5) | 1 | 25.2 ± 1.4 (n=41) | 41.5 ± 6.5 (n=41) | 26.5 ± 1.5 (n=39) | 43.6 ± 6.8 (n=39) | 38.9 ± 5.6 (n=18) | 63.0 ± 11.6 (n=18) |
| include_slgcn_C (M5) | 2 | 26.8 ± 2.4 (n=41) | 47.2 ± 1.4 (n=41) | 25.6 ± 2.6 (n=39) | 47.0 ± 1.5 (n=39) | 35.2 ± 3.2 (n=18) | 63.0 ± 3.2 (n=18) |
| stgcn_scratch (M3 protocol) | 1 | 1.6 ± 1.4 (n=41) | 15.4 ± 2.8 (n=41) | 1.7 ± 1.5 (n=39) | 15.4 ± 2.6 (n=39) | 3.7 ± 3.2 (n=18) | 25.9 ± 3.2 (n=18) |
| stgcn_scratch (M3 protocol) | 2 | 3.3 ± 1.4 (n=41) | 19.5 ± 4.9 (n=41) | 3.4 ± 1.5 (n=39) | 18.8 ± 3.9 (n=39) | 7.4 ± 3.2 (n=18) | 35.2 ± 3.2 (n=18) |

## HASSAN: paired contrasts (A - B)

| family | subset | metric | A | B | A % | B % | diff (pp) | 95% CI | p perm | p Holm | words A/B better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 22.0 | 12.2 | +9.8 | -2.4 to +22.0 | 0.167 |  | 10/3 |
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 24.4 | 12.2 | +12.2 | -0.0 to +24.4 | 0.086 |  | 11/2 |
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 22.0 | 25.2 | -3.3 | -13.8 to +7.3 | 0.662 |  | 4/7 |
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 24.4 | 26.8 | -2.4 | -14.6 to +9.8 | 0.802 |  | 5/7 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 42.3 | 25.2 | +17.1 | +3.3 to +30.9 | 0.030 |  | 19/5 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 50.4 | 24.4 | +26.0 | +12.2 to +39.8 | 0.0008 |  | 20/5 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 42.3 | 41.5 | +0.8 | -13.0 to +15.4 | 1.000 |  | 10/11 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 50.4 | 47.2 | +3.3 | -8.1 to +15.4 | 0.693 |  | 10/9 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 22.2 | 12.8 | +9.4 | -3.4 to +22.2 | 0.207 |  | 9/3 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 24.8 | 12.8 | +12.0 | -0.9 to +24.8 | 0.109 |  | 10/2 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 22.2 | 26.5 | -4.3 | -14.5 to +6.8 | 0.557 |  | 3/7 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 24.8 | 25.6 | -0.9 | -13.7 to +12.0 | 1.000 |  | 5/6 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 41.9 | 24.8 | +17.1 | +2.6 to +31.6 | 0.038 |  | 18/5 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 50.4 | 23.1 | +27.4 | +13.7 to +41.9 | 0.0009 |  | 20/5 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 41.9 | 43.6 | -1.7 | -15.4 to +12.0 | 0.907 |  | 9/11 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 50.4 | 47.0 | +3.4 | -9.4 to +16.2 | 0.694 |  | 10/9 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 38.9 | 25.9 | +13.0 | -13.0 to +38.9 | 0.414 |  | 7/3 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 42.6 | 27.8 | +14.8 | -11.1 to +38.9 | 0.336 |  | 7/2 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 38.9 | 38.9 | +0.0 | -20.4 to +22.2 | 1.000 |  | 3/4 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 42.6 | 35.2 | +7.4 | -14.8 to +31.5 | 0.656 |  | 4/3 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 61.1 | 42.6 | +18.5 | -9.3 to +44.4 | 0.245 |  | 9/3 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 77.8 | 37.0 | +40.7 | +16.7 to +64.8 | 0.0095 |  | 10/3 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 61.1 | 63.0 | -1.9 | -24.1 to +22.2 | 1.000 |  | 4/7 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 77.8 | 63.0 | +14.8 | -1.9 to +35.2 | 0.211 |  | 5/3 |

