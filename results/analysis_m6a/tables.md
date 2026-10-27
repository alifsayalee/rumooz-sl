# M6a: ASL-pretrained ST-GCN with the M5 rungs (paired over test words)

## HFAD: accuracy (mean over seeds 0-2, %; 95% CI over words)

| condition | shots | top1 all | top5 all | top1 full | top5 full | top1 clean | top5 clean |
|---|---|---|---|---|---|---|---|
| asl_stgcn (M3 protocol) | 1 | 35.3 ± 1.5 (n=100) | 53.3 ± 2.5 (n=100) | 36.6 ± 1.1 (n=93) | 55.2 ± 3.3 (n=93) | 55.6 ± 2.4 (n=48) | 74.3 ± 4.8 (n=48) |
| asl_stgcn (M3 protocol) | 2 | 39.0 ± 1.7 (n=100) | 54.0 ± 1.0 (n=100) | 40.1 ± 2.5 (n=93) | 55.6 ± 1.2 (n=93) | 56.2 ± 4.2 (n=48) | 74.3 ± 3.2 (n=48) |
| asl_stgcn (M4 run) | 1 | 35.3 ± 1.5 (n=100) | 53.3 ± 2.5 (n=100) | 36.6 ± 1.1 (n=93) | 55.2 ± 3.3 (n=93) | 55.6 ± 2.4 (n=48) | 74.3 ± 4.8 (n=48) |
| asl_stgcn (M4 run) | 2 | 39.0 ± 1.7 (n=100) | 54.0 ± 1.0 (n=100) | 40.1 ± 2.5 (n=93) | 55.6 ± 1.2 (n=93) | 56.2 ± 4.2 (n=48) | 74.3 ± 3.2 (n=48) |
| asl_stgcn_B | 1 | 34.7 ± 1.5 (n=100) | 55.7 ± 2.5 (n=100) | 35.8 ± 1.6 (n=93) | 58.1 ± 2.2 (n=93) | 56.2 ± 5.5 (n=48) | 79.2 ± 0.0 (n=48) |
| asl_stgcn_B | 2 | 37.0 ± 1.0 (n=100) | 56.0 ± 1.0 (n=100) | 38.7 ± 1.1 (n=93) | 58.1 ± 1.1 (n=93) | 59.0 ± 4.3 (n=48) | 77.8 ± 2.4 (n=48) |
| asl_stgcn_C | 1 | 36.3 ± 1.5 (n=100) | 55.7 ± 1.5 (n=100) | 37.6 ± 1.9 (n=93) | 57.7 ± 1.6 (n=93) | 58.3 ± 2.1 (n=48) | 78.5 ± 1.2 (n=48) |
| asl_stgcn_C | 2 | 37.3 ± 1.2 (n=100) | 57.7 ± 0.6 (n=100) | 38.4 ± 1.6 (n=93) | 59.9 ± 0.6 (n=93) | 56.2 ± 2.1 (n=48) | 82.6 ± 1.2 (n=48) |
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
| Holm | all (n=100) | top1 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 34.7 | 35.3 | -0.7 | -5.0 to +3.7 | 0.885 | 1.000 | 12/13 |
| Holm | all (n=100) | top1 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 34.7 | 21.0 | +13.7 | +6.3 to +21.0 | 0.0005 | 0.0046 | 30/9 |
| Holm | all (n=100) | top1 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 34.7 | 21.3 | +13.3 | +5.3 to +21.3 | 0.0021 | 0.019 | 32/11 |
| Holm | all (n=100) | top1 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 36.3 | 35.3 | +1.0 | -4.7 to +6.7 | 0.823 | 1.000 | 16/15 |
| Holm | all (n=100) | top1 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 36.3 | 21.0 | +15.3 | +7.7 to +23.7 | 0.0004 | 0.0046 | 26/9 |
| Holm | all (n=100) | top1 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 36.3 | 21.3 | +15.0 | +7.3 to +23.0 | 0.0003 | 0.0040 | 28/7 |
| Holm | all (n=100) | top1 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 37.0 | 39.0 | -2.0 | -7.3 to +3.3 | 0.552 | 1.000 | 12/12 |
| Holm | all (n=100) | top1 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 37.0 | 25.3 | +11.7 | +4.0 to +19.7 | 0.0054 | 0.043 | 24/9 |
| Holm | all (n=100) | top1 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 37.0 | 24.7 | +12.3 | +2.7 to +21.7 | 0.016 | 0.081 | 28/13 |
| Holm | all (n=100) | top1 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 37.3 | 39.0 | -1.7 | -8.0 to +4.7 | 0.683 | 1.000 | 10/13 |
| Holm | all (n=100) | top1 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 37.3 | 25.3 | +12.0 | +3.3 to +20.7 | 0.0095 | 0.059 | 23/8 |
| Holm | all (n=100) | top1 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 37.3 | 24.7 | +12.7 | +3.7 to +22.0 | 0.0085 | 0.059 | 24/7 |
| extra | all (n=100) | top1 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 36.3 | 34.7 | +1.7 | -3.7 to +6.7 | 0.615 |  | 16/12 |
| extra | all (n=100) | top1 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 37.3 | 37.0 | +0.3 | -5.3 to +6.0 | 1.000 |  | 12/12 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 35.3 | 21.0 | +14.3 | +7.3 to +21.7 | 0.0003 |  | 29/9 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 39.0 | 25.3 | +13.7 | +4.7 to +22.7 | 0.0043 |  | 25/11 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 35.3 | 21.3 | +14.0 | +6.7 to +21.3 | 0.0004 |  | 33/8 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 39.0 | 24.7 | +14.3 | +4.7 to +24.0 | 0.0070 |  | 28/10 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 35.3 | 35.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | all (n=100) | top1 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 39.0 | 39.0 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| Holm | all (n=100) | top5 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 55.7 | 53.3 | +2.3 | -1.7 to +6.7 | 0.354 | 1.000 | 16/11 |
| Holm | all (n=100) | top5 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 55.7 | 46.3 | +9.3 | +0.7 to +18.0 | 0.046 | 0.276 | 28/16 |
| Holm | all (n=100) | top5 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 55.7 | 43.0 | +12.7 | +4.3 to +21.0 | 0.0041 | 0.049 | 32/11 |
| Holm | all (n=100) | top5 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 55.7 | 53.3 | +2.3 | -3.3 to +8.0 | 0.492 | 1.000 | 19/16 |
| Holm | all (n=100) | top5 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 55.7 | 46.3 | +9.3 | +1.0 to +17.7 | 0.039 | 0.273 | 24/12 |
| Holm | all (n=100) | top5 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 55.7 | 43.0 | +12.7 | +4.3 to +21.0 | 0.0052 | 0.057 | 29/9 |
| Holm | all (n=100) | top5 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 56.0 | 54.0 | +2.0 | -1.0 to +5.7 | 0.341 | 1.000 | 9/6 |
| Holm | all (n=100) | top5 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 56.0 | 47.0 | +9.0 | +0.7 to +17.7 | 0.052 | 0.276 | 26/15 |
| Holm | all (n=100) | top5 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 56.0 | 45.0 | +11.0 | +2.3 to +19.7 | 0.018 | 0.158 | 25/12 |
| Holm | all (n=100) | top5 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 57.7 | 54.0 | +3.7 | -1.3 to +9.0 | 0.219 | 0.876 | 14/9 |
| Holm | all (n=100) | top5 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 57.7 | 47.0 | +10.7 | +2.0 to +19.3 | 0.025 | 0.196 | 22/9 |
| Holm | all (n=100) | top5 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 57.7 | 45.0 | +12.7 | +4.3 to +21.3 | 0.0052 | 0.057 | 21/7 |
| extra | all (n=100) | top5 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 55.7 | 55.7 | +0.0 | -4.0 to +3.7 | 1.000 |  | 9/7 |
| extra | all (n=100) | top5 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 57.7 | 56.0 | +1.7 | -2.3 to +5.7 | 0.531 |  | 10/6 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 53.3 | 46.3 | +7.0 | -1.7 to +15.7 | 0.137 |  | 29/17 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 54.0 | 47.0 | +7.0 | -1.7 to +15.7 | 0.140 |  | 28/17 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 53.3 | 43.0 | +10.3 | +1.0 to +19.7 | 0.040 |  | 33/15 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 54.0 | 45.0 | +9.0 | -0.0 to +18.0 | 0.067 |  | 26/14 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 53.3 | 53.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | all (n=100) | top5 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 54.0 | 54.0 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| Holm | full (n=93) | top1 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 35.8 | 36.6 | -0.7 | -5.4 to +3.9 | 0.882 | 1.000 | 11/12 |
| Holm | full (n=93) | top1 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 35.8 | 22.6 | +13.3 | +5.7 to +20.8 | 0.0013 | 0.013 | 28/9 |
| Holm | full (n=93) | top1 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 35.8 | 22.9 | +12.9 | +4.7 to +21.5 | 0.0043 | 0.039 | 30/11 |
| Holm | full (n=93) | top1 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 37.6 | 36.6 | +1.1 | -4.7 to +6.8 | 0.814 | 1.000 | 15/14 |
| Holm | full (n=93) | top1 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 37.6 | 22.6 | +15.1 | +6.8 to +23.7 | 0.0010 | 0.011 | 24/9 |
| Holm | full (n=93) | top1 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 37.6 | 22.9 | +14.7 | +6.8 to +22.9 | 0.0007 | 0.0087 | 26/7 |
| Holm | full (n=93) | top1 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 38.7 | 40.1 | -1.4 | -7.2 to +3.9 | 0.713 | 1.000 | 12/11 |
| Holm | full (n=93) | top1 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 38.7 | 27.2 | +11.5 | +3.2 to +20.1 | 0.011 | 0.088 | 22/9 |
| Holm | full (n=93) | top1 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 38.7 | 26.5 | +12.2 | +2.2 to +22.6 | 0.027 | 0.140 | 26/13 |
| Holm | full (n=93) | top1 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 38.4 | 40.1 | -1.8 | -8.6 to +4.7 | 0.680 | 1.000 | 9/12 |
| Holm | full (n=93) | top1 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 38.4 | 27.2 | +11.1 | +2.2 to +20.1 | 0.021 | 0.140 | 21/8 |
| Holm | full (n=93) | top1 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 38.4 | 26.5 | +11.8 | +2.5 to +21.1 | 0.020 | 0.140 | 22/7 |
| extra | full (n=93) | top1 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 37.6 | 35.8 | +1.8 | -3.6 to +7.2 | 0.609 |  | 15/11 |
| extra | full (n=93) | top1 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 38.4 | 38.7 | -0.4 | -6.5 to +5.7 | 1.000 |  | 10/12 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 36.6 | 22.6 | +14.0 | +6.8 to +21.5 | 0.0005 |  | 27/9 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 40.1 | 27.2 | +12.9 | +3.6 to +22.2 | 0.010 |  | 23/11 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 36.6 | 22.9 | +13.6 | +5.7 to +21.1 | 0.0011 |  | 31/8 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 40.1 | 26.5 | +13.6 | +3.6 to +23.7 | 0.014 |  | 26/10 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 36.6 | 36.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | full (n=93) | top1 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 40.1 | 40.1 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| Holm | full (n=93) | top5 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 58.1 | 55.2 | +2.9 | -1.4 to +7.5 | 0.273 | 0.720 | 16/10 |
| Holm | full (n=93) | top5 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 58.1 | 49.1 | +9.0 | -0.4 to +18.3 | 0.073 | 0.489 | 26/16 |
| Holm | full (n=93) | top5 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 58.1 | 46.2 | +11.8 | +3.2 to +20.4 | 0.011 | 0.130 | 30/11 |
| Holm | full (n=93) | top5 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 57.7 | 55.2 | +2.5 | -3.6 to +8.6 | 0.488 | 0.720 | 18/15 |
| Holm | full (n=93) | top5 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 57.7 | 49.1 | +8.6 | -0.0 to +17.2 | 0.070 | 0.489 | 22/12 |
| Holm | full (n=93) | top5 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 57.7 | 46.2 | +11.5 | +2.9 to +20.1 | 0.014 | 0.153 | 27/9 |
| Holm | full (n=93) | top5 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 58.1 | 55.6 | +2.5 | -0.7 to +6.1 | 0.240 | 0.720 | 9/5 |
| Holm | full (n=93) | top5 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 58.1 | 50.2 | +7.9 | -1.1 to +16.8 | 0.105 | 0.527 | 24/15 |
| Holm | full (n=93) | top5 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 58.1 | 48.4 | +9.7 | +1.1 to +18.6 | 0.044 | 0.395 | 23/12 |
| Holm | full (n=93) | top5 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 59.9 | 55.6 | +4.3 | -1.1 to +10.0 | 0.173 | 0.691 | 14/8 |
| Holm | full (n=93) | top5 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 59.9 | 50.2 | +9.7 | +0.4 to +19.0 | 0.051 | 0.407 | 20/9 |
| Holm | full (n=93) | top5 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 59.9 | 48.4 | +11.5 | +2.9 to +20.4 | 0.014 | 0.153 | 19/7 |
| extra | full (n=93) | top5 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 57.7 | 58.1 | -0.4 | -4.7 to +3.6 | 1.000 |  | 8/7 |
| extra | full (n=93) | top5 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 59.9 | 58.1 | +1.8 | -2.5 to +6.1 | 0.531 |  | 10/6 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 55.2 | 49.1 | +6.1 | -3.2 to +15.4 | 0.230 |  | 26/17 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 55.6 | 50.2 | +5.4 | -3.6 to +14.3 | 0.284 |  | 25/17 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 55.2 | 46.2 | +9.0 | -0.7 to +18.6 | 0.093 |  | 30/15 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 55.6 | 48.4 | +7.2 | -2.2 to +16.5 | 0.163 |  | 23/14 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 55.2 | 55.2 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | full (n=93) | top5 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 55.6 | 55.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| Holm | clean (n=48) | top1 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 56.2 | 55.6 | +0.7 | -6.2 to +7.6 | 1.000 | 1.000 | 7/6 |
| Holm | clean (n=48) | top1 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 56.2 | 34.7 | +21.5 | +9.7 to +33.3 | 0.0016 | 0.017 | 22/6 |
| Holm | clean (n=48) | top1 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 56.2 | 34.0 | +22.2 | +9.0 to +35.4 | 0.0025 | 0.023 | 23/6 |
| Holm | clean (n=48) | top1 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 58.3 | 55.6 | +2.8 | -6.9 to +11.8 | 0.675 | 1.000 | 10/7 |
| Holm | clean (n=48) | top1 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 58.3 | 34.7 | +23.6 | +10.4 to +37.5 | 0.0020 | 0.020 | 19/7 |
| Holm | clean (n=48) | top1 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 58.3 | 34.0 | +24.3 | +12.5 to +36.8 | 0.0004 | 0.0044 | 19/2 |
| Holm | clean (n=48) | top1 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 59.0 | 56.2 | +2.8 | -4.2 to +10.4 | 0.585 | 1.000 | 8/6 |
| Holm | clean (n=48) | top1 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 59.0 | 42.4 | +16.7 | +3.5 to +29.9 | 0.023 | 0.138 | 16/7 |
| Holm | clean (n=48) | top1 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 59.0 | 36.8 | +22.2 | +6.9 to +37.5 | 0.0091 | 0.063 | 19/7 |
| Holm | clean (n=48) | top1 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 56.2 | 56.2 | +0.0 | -10.4 to +10.4 | 1.000 | 1.000 | 6/7 |
| Holm | clean (n=48) | top1 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 56.2 | 42.4 | +13.9 | -0.7 to +29.2 | 0.092 | 0.461 | 15/7 |
| Holm | clean (n=48) | top1 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 56.2 | 36.8 | +19.4 | +6.9 to +32.6 | 0.0070 | 0.056 | 15/2 |
| extra | clean (n=48) | top1 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 58.3 | 56.2 | +2.1 | -7.6 to +11.8 | 0.785 |  | 10/8 |
| extra | clean (n=48) | top1 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 56.2 | 59.0 | -2.8 | -13.2 to +7.6 | 0.707 |  | 7/10 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 55.6 | 34.7 | +20.8 | +8.3 to +33.3 | 0.0030 |  | 18/6 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 56.2 | 42.4 | +13.9 | -0.7 to +29.2 | 0.089 |  | 15/9 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 55.6 | 34.0 | +21.5 | +9.7 to +33.3 | 0.0013 |  | 22/4 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 56.2 | 36.8 | +19.4 | +4.9 to +34.0 | 0.019 |  | 17/5 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 55.6 | 55.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | clean (n=48) | top1 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 56.2 | 56.2 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| Holm | clean (n=48) | top5 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 79.2 | 74.3 | +4.9 | +0.0 to +11.1 | 0.145 | 0.578 | 7/2 |
| Holm | clean (n=48) | top5 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 79.2 | 64.6 | +14.6 | +2.1 to +27.8 | 0.043 | 0.369 | 15/5 |
| Holm | clean (n=48) | top5 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 79.2 | 63.9 | +15.3 | +2.8 to +27.8 | 0.028 | 0.307 | 15/6 |
| Holm | clean (n=48) | top5 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 78.5 | 74.3 | +4.2 | -4.2 to +12.5 | 0.427 | 0.750 | 9/6 |
| Holm | clean (n=48) | top5 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 78.5 | 64.6 | +13.9 | +2.1 to +25.7 | 0.041 | 0.369 | 13/4 |
| Holm | clean (n=48) | top5 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 78.5 | 63.9 | +14.6 | +2.8 to +27.1 | 0.033 | 0.333 | 15/5 |
| Holm | clean (n=48) | top5 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 77.8 | 74.3 | +3.5 | -0.7 to +9.0 | 0.375 | 0.750 | 3/1 |
| Holm | clean (n=48) | top5 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 77.8 | 69.4 | +8.3 | -4.2 to +20.8 | 0.246 | 0.737 | 12/8 |
| Holm | clean (n=48) | top5 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 77.8 | 65.3 | +12.5 | +0.7 to +24.3 | 0.060 | 0.417 | 13/6 |
| Holm | clean (n=48) | top5 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 82.6 | 74.3 | +8.3 | +0.7 to +16.7 | 0.081 | 0.423 | 9/3 |
| Holm | clean (n=48) | top5 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 82.6 | 69.4 | +13.2 | +0.0 to +26.4 | 0.070 | 0.423 | 12/3 |
| Holm | clean (n=48) | top5 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 82.6 | 65.3 | +17.4 | +6.3 to +29.2 | 0.0062 | 0.074 | 13/2 |
| extra | clean (n=48) | top5 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 78.5 | 79.2 | -0.7 | -7.6 to +6.2 | 1.000 |  | 4/4 |
| extra | clean (n=48) | top5 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 82.6 | 77.8 | +4.9 | -1.4 to +11.1 | 0.195 |  | 7/2 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 74.3 | 64.6 | +9.7 | -2.8 to +22.9 | 0.171 |  | 13/6 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 74.3 | 69.4 | +4.9 | -7.6 to +18.1 | 0.531 |  | 12/9 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 74.3 | 63.9 | +10.4 | -3.5 to +24.3 | 0.191 |  | 15/8 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 74.3 | 65.3 | +9.0 | -4.2 to +22.2 | 0.231 |  | 13/7 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 1-shot | asl_stgcn (M4 run) 1-shot | 74.3 | 74.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| extra | clean (n=48) | top5 | asl_stgcn (M3 protocol) 2-shot | asl_stgcn (M4 run) 2-shot | 74.3 | 74.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |

## HASSAN: accuracy (mean over seeds 0-2, %; 95% CI over words)

| condition | shots | top1 all | top5 all | top1 full | top5 full | top1 clean | top5 clean |
|---|---|---|---|---|---|---|---|
| asl_stgcn (M3 protocol) | 1 | 22.0 ± 6.5 (n=41) | 42.3 ± 6.1 (n=41) | 22.2 ± 6.5 (n=39) | 41.9 ± 6.5 (n=39) | 38.9 ± 11.1 (n=18) | 61.1 ± 9.6 (n=18) |
| asl_stgcn (M3 protocol) | 2 | 24.4 ± 0.0 (n=41) | 50.4 ± 7.8 (n=41) | 24.8 ± 1.5 (n=39) | 50.4 ± 8.2 (n=39) | 42.6 ± 3.2 (n=18) | 77.8 ± 14.7 (n=18) |
| asl_stgcn_B | 1 | 22.8 ± 7.5 (n=41) | 45.5 ± 3.7 (n=41) | 23.9 ± 7.8 (n=39) | 45.3 ± 3.9 (n=39) | 44.4 ± 11.1 (n=18) | 72.2 ± 5.6 (n=18) |
| asl_stgcn_B | 2 | 23.6 ± 3.7 (n=41) | 52.0 ± 3.7 (n=41) | 23.1 ± 2.6 (n=39) | 52.1 ± 3.9 (n=39) | 42.6 ± 3.2 (n=18) | 79.6 ± 6.4 (n=18) |
| asl_stgcn_C | 1 | 21.1 ± 2.8 (n=41) | 46.3 ± 4.2 (n=41) | 22.2 ± 3.0 (n=39) | 46.2 ± 4.4 (n=39) | 42.6 ± 6.4 (n=18) | 77.8 ± 5.6 (n=18) |
| asl_stgcn_C | 2 | 25.2 ± 3.7 (n=41) | 49.6 ± 1.4 (n=41) | 26.5 ± 3.9 (n=39) | 49.6 ± 1.5 (n=39) | 51.9 ± 6.4 (n=18) | 87.0 ± 3.2 (n=18) |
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
| Holm | all (n=41) | top1 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 22.8 | 22.0 | +0.8 | -6.5 to +8.9 | 1.000 | 1.000 | 6/8 |
| Holm | all (n=41) | top1 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 22.8 | 12.2 | +10.6 | -1.6 to +22.8 | 0.133 | 1.000 | 13/5 |
| Holm | all (n=41) | top1 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 22.8 | 25.2 | -2.4 | -14.6 to +9.8 | 0.803 | 1.000 | 8/9 |
| Holm | all (n=41) | top1 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 21.1 | 22.0 | -0.8 | -8.9 to +8.1 | 1.000 | 1.000 | 5/8 |
| Holm | all (n=41) | top1 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 21.1 | 12.2 | +8.9 | -4.1 to +22.0 | 0.241 | 1.000 | 11/5 |
| Holm | all (n=41) | top1 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 21.1 | 25.2 | -4.1 | -17.1 to +9.8 | 0.645 | 1.000 | 7/11 |
| Holm | all (n=41) | top1 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 23.6 | 24.4 | -0.8 | -9.8 to +7.3 | 1.000 | 1.000 | 8/5 |
| Holm | all (n=41) | top1 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 23.6 | 12.2 | +11.4 | -0.8 to +23.6 | 0.104 | 1.000 | 11/3 |
| Holm | all (n=41) | top1 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 23.6 | 26.8 | -3.3 | -14.6 to +8.1 | 0.686 | 1.000 | 6/7 |
| Holm | all (n=41) | top1 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 25.2 | 24.4 | +0.8 | -8.9 to +11.4 | 1.000 | 1.000 | 6/8 |
| Holm | all (n=41) | top1 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 25.2 | 12.2 | +13.0 | -0.8 to +26.8 | 0.097 | 1.000 | 11/3 |
| Holm | all (n=41) | top1 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 25.2 | 26.8 | -1.6 | -17.1 to +14.6 | 0.921 | 1.000 | 8/9 |
| extra | all (n=41) | top1 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 21.1 | 22.8 | -1.6 | -7.3 to +4.1 | 0.781 |  | 4/5 |
| extra | all (n=41) | top1 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 25.2 | 23.6 | +1.6 | -7.3 to +11.4 | 0.868 |  | 7/7 |
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 22.0 | 12.2 | +9.8 | -2.4 to +22.0 | 0.167 |  | 10/3 |
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 24.4 | 12.2 | +12.2 | -0.0 to +24.4 | 0.086 |  | 11/2 |
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 22.0 | 25.2 | -3.3 | -13.8 to +7.3 | 0.662 |  | 4/7 |
| extra | all (n=41) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 24.4 | 26.8 | -2.4 | -14.6 to +10.6 | 0.802 |  | 5/7 |
| Holm | all (n=41) | top5 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 45.5 | 42.3 | +3.3 | -4.1 to +10.6 | 0.529 | 1.000 | 10/6 |
| Holm | all (n=41) | top5 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 45.5 | 25.2 | +20.3 | +8.1 to +32.5 | 0.0029 | 0.032 | 21/5 |
| Holm | all (n=41) | top5 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 45.5 | 41.5 | +4.1 | -8.1 to +16.3 | 0.613 | 1.000 | 11/9 |
| Holm | all (n=41) | top5 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 46.3 | 42.3 | +4.1 | -5.7 to +13.8 | 0.538 | 1.000 | 11/9 |
| Holm | all (n=41) | top5 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 46.3 | 25.2 | +21.1 | +7.3 to +35.0 | 0.0079 | 0.071 | 17/5 |
| Holm | all (n=41) | top5 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 46.3 | 41.5 | +4.9 | -9.8 to +20.3 | 0.608 | 1.000 | 10/9 |
| Holm | all (n=41) | top5 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 52.0 | 50.4 | +1.6 | -4.1 to +7.3 | 0.795 | 1.000 | 6/5 |
| Holm | all (n=41) | top5 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 52.0 | 24.4 | +27.6 | +14.6 to +41.5 | 0.0004 | 0.0044 | 20/4 |
| Holm | all (n=41) | top5 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 52.0 | 47.2 | +4.9 | -7.3 to +17.1 | 0.533 | 1.000 | 11/9 |
| Holm | all (n=41) | top5 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 49.6 | 50.4 | -0.8 | -8.9 to +8.1 | 1.000 | 1.000 | 8/9 |
| Holm | all (n=41) | top5 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 49.6 | 24.4 | +25.2 | +9.8 to +40.7 | 0.0043 | 0.043 | 14/3 |
| Holm | all (n=41) | top5 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 49.6 | 47.2 | +2.4 | -13.8 to +18.7 | 0.845 | 1.000 | 9/8 |
| extra | all (n=41) | top5 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 46.3 | 45.5 | +0.8 | -7.3 to +8.9 | 1.000 |  | 8/8 |
| extra | all (n=41) | top5 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 49.6 | 52.0 | -2.4 | -12.2 to +7.3 | 0.747 |  | 7/9 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 42.3 | 25.2 | +17.1 | +3.3 to +30.9 | 0.030 |  | 19/5 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 50.4 | 24.4 | +26.0 | +13.0 to +39.8 | 0.0010 |  | 20/5 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 42.3 | 41.5 | +0.8 | -13.0 to +15.4 | 1.000 |  | 10/11 |
| extra | all (n=41) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 50.4 | 47.2 | +3.3 | -8.1 to +15.4 | 0.694 |  | 10/9 |
| Holm | full (n=39) | top1 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 23.9 | 22.2 | +1.7 | -6.0 to +10.3 | 0.847 | 1.000 | 6/7 |
| Holm | full (n=39) | top1 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 23.9 | 12.8 | +11.1 | -1.7 to +23.9 | 0.132 | 1.000 | 13/5 |
| Holm | full (n=39) | top1 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 23.9 | 26.5 | -2.6 | -15.4 to +10.3 | 0.802 | 1.000 | 8/9 |
| Holm | full (n=39) | top1 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 22.2 | 22.2 | +0.0 | -8.5 to +8.5 | 1.000 | 1.000 | 5/7 |
| Holm | full (n=39) | top1 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 22.2 | 12.8 | +9.4 | -4.3 to +23.1 | 0.241 | 1.000 | 11/5 |
| Holm | full (n=39) | top1 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 22.2 | 26.5 | -4.3 | -18.8 to +10.3 | 0.646 | 1.000 | 7/11 |
| Holm | full (n=39) | top1 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 23.1 | 24.8 | -1.7 | -11.1 to +6.0 | 0.852 | 1.000 | 7/5 |
| Holm | full (n=39) | top1 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 23.1 | 12.8 | +10.3 | -2.6 to +23.1 | 0.159 | 1.000 | 10/3 |
| Holm | full (n=39) | top1 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 23.1 | 25.6 | -2.6 | -14.5 to +9.4 | 0.785 | 1.000 | 6/6 |
| Holm | full (n=39) | top1 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 26.5 | 24.8 | +1.7 | -7.7 to +12.0 | 0.872 | 1.000 | 6/7 |
| Holm | full (n=39) | top1 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 26.5 | 12.8 | +13.7 | -0.9 to +28.2 | 0.097 | 1.000 | 11/3 |
| Holm | full (n=39) | top1 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 26.5 | 25.6 | +0.9 | -14.5 to +16.2 | 1.000 | 1.000 | 8/8 |
| extra | full (n=39) | top1 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 22.2 | 23.9 | -1.7 | -7.7 to +4.3 | 0.781 |  | 4/5 |
| extra | full (n=39) | top1 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 26.5 | 23.1 | +3.4 | -5.1 to +12.8 | 0.597 |  | 7/6 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 22.2 | 12.8 | +9.4 | -3.4 to +22.2 | 0.207 |  | 9/3 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 24.8 | 12.8 | +12.0 | -0.9 to +24.8 | 0.109 |  | 10/2 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 22.2 | 26.5 | -4.3 | -15.4 to +6.8 | 0.557 |  | 3/7 |
| extra | full (n=39) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 24.8 | 25.6 | -0.9 | -13.7 to +12.0 | 1.000 |  | 5/6 |
| Holm | full (n=39) | top5 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 45.3 | 41.9 | +3.4 | -4.3 to +11.1 | 0.529 | 1.000 | 10/6 |
| Holm | full (n=39) | top5 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 45.3 | 24.8 | +20.5 | +8.5 to +33.3 | 0.0043 | 0.047 | 20/5 |
| Holm | full (n=39) | top5 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 45.3 | 43.6 | +1.7 | -10.3 to +13.7 | 0.891 | 1.000 | 10/9 |
| Holm | full (n=39) | top5 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 46.2 | 41.9 | +4.3 | -6.0 to +14.5 | 0.537 | 1.000 | 11/9 |
| Holm | full (n=39) | top5 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 46.2 | 24.8 | +21.4 | +6.8 to +35.9 | 0.011 | 0.099 | 16/5 |
| Holm | full (n=39) | top5 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 46.2 | 43.6 | +2.6 | -12.8 to +17.9 | 0.830 | 1.000 | 9/9 |
| Holm | full (n=39) | top5 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 52.1 | 50.4 | +1.7 | -4.3 to +8.5 | 0.795 | 1.000 | 6/5 |
| Holm | full (n=39) | top5 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 52.1 | 23.1 | +29.1 | +15.4 to +42.7 | 0.0004 | 0.0045 | 20/4 |
| Holm | full (n=39) | top5 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 52.1 | 47.0 | +5.1 | -7.7 to +17.9 | 0.532 | 1.000 | 11/9 |
| Holm | full (n=39) | top5 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 49.6 | 50.4 | -0.9 | -10.3 to +8.5 | 1.000 | 1.000 | 8/9 |
| Holm | full (n=39) | top5 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 49.6 | 23.1 | +26.5 | +11.1 to +42.7 | 0.0044 | 0.047 | 14/3 |
| Holm | full (n=39) | top5 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 49.6 | 47.0 | +2.6 | -14.5 to +19.7 | 0.846 | 1.000 | 9/8 |
| extra | full (n=39) | top5 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 46.2 | 45.3 | +0.9 | -7.7 to +9.4 | 1.000 |  | 8/8 |
| extra | full (n=39) | top5 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 49.6 | 52.1 | -2.6 | -12.8 to +7.7 | 0.747 |  | 7/9 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 41.9 | 24.8 | +17.1 | +2.6 to +31.6 | 0.039 |  | 18/5 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 50.4 | 23.1 | +27.4 | +13.7 to +41.9 | 0.0010 |  | 20/5 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 41.9 | 43.6 | -1.7 | -15.4 to +12.8 | 0.907 |  | 9/11 |
| extra | full (n=39) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 50.4 | 47.0 | +3.4 | -8.5 to +16.2 | 0.695 |  | 10/9 |
| Holm | clean (n=18) | top1 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 44.4 | 38.9 | +5.6 | -9.3 to +22.2 | 0.672 | 1.000 | 4/4 |
| Holm | clean (n=18) | top1 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 44.4 | 25.9 | +18.5 | -7.4 to +42.6 | 0.235 | 1.000 | 10/4 |
| Holm | clean (n=18) | top1 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 44.4 | 38.9 | +5.6 | -18.5 to +29.6 | 0.773 | 1.000 | 7/5 |
| Holm | clean (n=18) | top1 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 42.6 | 38.9 | +3.7 | -13.0 to +22.2 | 0.848 | 1.000 | 5/5 |
| Holm | clean (n=18) | top1 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 42.6 | 25.9 | +16.7 | -13.0 to +44.4 | 0.330 | 1.000 | 9/4 |
| Holm | clean (n=18) | top1 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 42.6 | 38.9 | +3.7 | -25.9 to +31.5 | 0.901 | 1.000 | 7/6 |
| Holm | clean (n=18) | top1 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 42.6 | 42.6 | -0.0 | -16.7 to +14.8 | 1.000 | 1.000 | 6/3 |
| Holm | clean (n=18) | top1 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 42.6 | 27.8 | +14.8 | -11.1 to +38.9 | 0.331 | 1.000 | 8/3 |
| Holm | clean (n=18) | top1 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 42.6 | 35.2 | +7.4 | -11.1 to +25.9 | 0.586 | 1.000 | 5/3 |
| Holm | clean (n=18) | top1 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 51.9 | 42.6 | +9.3 | -11.1 to +29.6 | 0.500 | 1.000 | 6/4 |
| Holm | clean (n=18) | top1 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 51.9 | 27.8 | +24.1 | -7.4 to +51.9 | 0.173 | 1.000 | 9/3 |
| Holm | clean (n=18) | top1 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 51.9 | 35.2 | +16.7 | -14.8 to +44.4 | 0.346 | 1.000 | 8/4 |
| extra | clean (n=18) | top1 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 42.6 | 44.4 | -1.9 | -13.0 to +7.4 | 1.000 |  | 3/3 |
| extra | clean (n=18) | top1 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 51.9 | 42.6 | +9.3 | -9.3 to +27.8 | 0.459 |  | 6/4 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 38.9 | 25.9 | +13.0 | -13.0 to +37.0 | 0.414 |  | 7/3 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 42.6 | 27.8 | +14.8 | -11.1 to +38.9 | 0.336 |  | 7/2 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 38.9 | 38.9 | +0.0 | -20.4 to +22.2 | 1.000 |  | 3/4 |
| extra | clean (n=18) | top1 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 42.6 | 35.2 | +7.4 | -14.8 to +31.5 | 0.656 |  | 4/3 |
| Holm | clean (n=18) | top5 | asl_stgcn_B 1-shot | asl_stgcn (M3 protocol) 1-shot | 72.2 | 61.1 | +11.1 | +1.9 to +22.2 | 0.109 | 0.656 | 6/1 |
| Holm | clean (n=18) | top5 | asl_stgcn_B 1-shot | include_dpc_C (M5) 1-shot | 72.2 | 42.6 | +29.6 | +5.6 to +51.9 | 0.034 | 0.309 | 12/3 |
| Holm | clean (n=18) | top5 | asl_stgcn_B 1-shot | include_slgcn_C (M5) 1-shot | 72.2 | 63.0 | +9.3 | -9.3 to +29.6 | 0.492 | 0.984 | 5/4 |
| Holm | clean (n=18) | top5 | asl_stgcn_C 1-shot | asl_stgcn (M3 protocol) 1-shot | 77.8 | 61.1 | +16.7 | +3.7 to +29.6 | 0.062 | 0.500 | 8/2 |
| Holm | clean (n=18) | top5 | asl_stgcn_C 1-shot | include_dpc_C (M5) 1-shot | 77.8 | 42.6 | +35.2 | +13.0 to +55.6 | 0.012 | 0.117 | 11/2 |
| Holm | clean (n=18) | top5 | asl_stgcn_C 1-shot | include_slgcn_C (M5) 1-shot | 77.8 | 63.0 | +14.8 | -5.6 to +37.0 | 0.254 | 0.781 | 6/3 |
| Holm | clean (n=18) | top5 | asl_stgcn_B 2-shot | asl_stgcn (M3 protocol) 2-shot | 79.6 | 77.8 | +1.9 | -7.4 to +11.1 | 1.000 | 1.000 | 2/2 |
| Holm | clean (n=18) | top5 | asl_stgcn_B 2-shot | include_dpc_C (M5) 2-shot | 79.6 | 37.0 | +42.6 | +20.4 to +64.8 | 0.0044 | 0.048 | 11/2 |
| Holm | clean (n=18) | top5 | asl_stgcn_B 2-shot | include_slgcn_C (M5) 2-shot | 79.6 | 63.0 | +16.7 | -1.9 to +37.0 | 0.156 | 0.781 | 6/3 |
| Holm | clean (n=18) | top5 | asl_stgcn_C 2-shot | asl_stgcn (M3 protocol) 2-shot | 87.0 | 77.8 | +9.3 | +0.0 to +20.4 | 0.188 | 0.781 | 5/1 |
| Holm | clean (n=18) | top5 | asl_stgcn_C 2-shot | include_dpc_C (M5) 2-shot | 87.0 | 37.0 | +50.0 | +25.9 to +72.2 | 0.0020 | 0.023 | 10/1 |
| Holm | clean (n=18) | top5 | asl_stgcn_C 2-shot | include_slgcn_C (M5) 2-shot | 87.0 | 63.0 | +24.1 | +3.7 to +46.3 | 0.062 | 0.500 | 6/2 |
| extra | clean (n=18) | top5 | asl_stgcn_C 1-shot | asl_stgcn_B 1-shot | 77.8 | 72.2 | +5.6 | -1.9 to +13.0 | 0.375 |  | 4/1 |
| extra | clean (n=18) | top5 | asl_stgcn_C 2-shot | asl_stgcn_B 2-shot | 87.0 | 79.6 | +7.4 | -1.9 to +16.7 | 0.312 |  | 4/1 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 1-shot | include_dpc_C (M5) 1-shot | 61.1 | 42.6 | +18.5 | -9.3 to +44.4 | 0.245 |  | 9/3 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 2-shot | include_dpc_C (M5) 2-shot | 77.8 | 37.0 | +40.7 | +16.7 to +64.8 | 0.0095 |  | 10/3 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 1-shot | include_slgcn_C (M5) 1-shot | 61.1 | 63.0 | -1.9 | -24.1 to +22.2 | 1.000 |  | 4/7 |
| extra | clean (n=18) | top5 | asl_stgcn (M3 protocol) 2-shot | include_slgcn_C (M5) 2-shot | 77.8 | 63.0 | +14.8 | -1.9 to +35.2 | 0.211 |  | 5/3 |

