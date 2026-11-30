# Condition (d): paired contrasts on the HFAD test words

Per-word difference of seed-averaged correctness (A - B), percentile bootstrap CI over words, two-sided sign-flip permutation p, Holm within each subset x metric family of 6.

| subset | metric | A | B | A % | B % | diff (pp) | 95% CI | p perm | p Holm | words A/B better |
|---|---|---|---|---|---|---|---|---|---|---|
| all (n=100) | top1 | asl_stgcn@m4 1-shot | stgcn_scratch@m4 1-shot | 35.3 | 4.3 | +31.0 | +22.7 to +39.7 | <0.0001 | <0.0001 | 44/4 |
| all (n=100) | top1 | asl_stgcn@m4 1-shot | include_stgcn@m3 1-shot | 35.3 | 9.0 | +26.3 | +17.7 to +35.3 | <0.0001 | <0.0001 | 43/7 |
| all (n=100) | top1 | asl_stgcn@m4 1-shot | include_dpc@m3 1-shot | 35.3 | 16.3 | +19.0 | +11.0 to +27.0 | <0.0001 | <0.0001 | 37/11 |
| all (n=100) | top1 | asl_stgcn@m4 2-shot | stgcn_scratch@m4 2-shot | 39.0 | 6.0 | +33.0 | +24.7 to +41.7 | <0.0001 | <0.0001 | 41/2 |
| all (n=100) | top1 | asl_stgcn@m4 2-shot | include_stgcn@m3 2-shot | 39.0 | 9.3 | +29.7 | +20.7 to +39.0 | <0.0001 | <0.0001 | 40/5 |
| all (n=100) | top1 | asl_stgcn@m4 2-shot | include_dpc@m3 2-shot | 39.0 | 17.7 | +21.3 | +12.7 to +30.0 | <0.0001 | <0.0001 | 35/6 |
| all (n=100) | top1 | stgcn_scratch@m4 1-shot | stgcn_scratch@m3 1-shot | 4.3 | 4.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| all (n=100) | top1 | stgcn_scratch@m4 2-shot | stgcn_scratch@m3 2-shot | 6.0 | 6.0 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| all (n=100) | top5 | asl_stgcn@m4 1-shot | stgcn_scratch@m4 1-shot | 53.3 | 16.3 | +37.0 | +26.7 to +47.0 | <0.0001 | <0.0001 | 59/10 |
| all (n=100) | top5 | asl_stgcn@m4 1-shot | include_stgcn@m3 1-shot | 53.3 | 21.3 | +32.0 | +23.0 to +40.7 | <0.0001 | <0.0001 | 57/12 |
| all (n=100) | top5 | asl_stgcn@m4 1-shot | include_dpc@m3 1-shot | 53.3 | 36.7 | +16.7 | +8.3 to +25.0 | 0.0002 | 0.0004 | 40/12 |
| all (n=100) | top5 | asl_stgcn@m4 2-shot | stgcn_scratch@m4 2-shot | 54.0 | 17.7 | +36.3 | +25.7 to +47.0 | <0.0001 | <0.0001 | 53/12 |
| all (n=100) | top5 | asl_stgcn@m4 2-shot | include_stgcn@m3 2-shot | 54.0 | 23.3 | +30.7 | +20.3 to +41.0 | <0.0001 | <0.0001 | 53/13 |
| all (n=100) | top5 | asl_stgcn@m4 2-shot | include_dpc@m3 2-shot | 54.0 | 39.3 | +14.7 | +6.3 to +23.3 | 0.0015 | 0.0015 | 36/15 |
| all (n=100) | top5 | stgcn_scratch@m4 1-shot | stgcn_scratch@m3 1-shot | 16.3 | 16.3 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| all (n=100) | top5 | stgcn_scratch@m4 2-shot | stgcn_scratch@m3 2-shot | 17.7 | 17.7 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| full (n=93) | top1 | asl_stgcn@m4 1-shot | stgcn_scratch@m4 1-shot | 36.6 | 4.7 | +31.9 | +23.3 to +40.9 | <0.0001 | <0.0001 | 42/4 |
| full (n=93) | top1 | asl_stgcn@m4 1-shot | include_stgcn@m3 1-shot | 36.6 | 9.7 | +26.9 | +17.9 to +36.2 | <0.0001 | <0.0001 | 41/7 |
| full (n=93) | top1 | asl_stgcn@m4 1-shot | include_dpc@m3 1-shot | 36.6 | 17.6 | +19.0 | +10.8 to +27.6 | <0.0001 | <0.0001 | 35/11 |
| full (n=93) | top1 | asl_stgcn@m4 2-shot | stgcn_scratch@m4 2-shot | 40.1 | 6.5 | +33.7 | +24.7 to +43.0 | <0.0001 | <0.0001 | 39/2 |
| full (n=93) | top1 | asl_stgcn@m4 2-shot | include_stgcn@m3 2-shot | 40.1 | 10.0 | +30.1 | +20.4 to +39.8 | <0.0001 | <0.0001 | 38/5 |
| full (n=93) | top1 | asl_stgcn@m4 2-shot | include_dpc@m3 2-shot | 40.1 | 19.0 | +21.1 | +12.2 to +30.1 | <0.0001 | <0.0001 | 33/6 |
| full (n=93) | top1 | stgcn_scratch@m4 1-shot | stgcn_scratch@m3 1-shot | 4.7 | 4.7 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| full (n=93) | top1 | stgcn_scratch@m4 2-shot | stgcn_scratch@m3 2-shot | 6.5 | 6.5 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| full (n=93) | top5 | asl_stgcn@m4 1-shot | stgcn_scratch@m4 1-shot | 55.2 | 17.2 | +38.0 | +27.2 to +48.4 | <0.0001 | <0.0001 | 56/10 |
| full (n=93) | top5 | asl_stgcn@m4 1-shot | include_stgcn@m3 1-shot | 55.2 | 22.9 | +32.3 | +22.9 to +41.6 | <0.0001 | <0.0001 | 54/12 |
| full (n=93) | top5 | asl_stgcn@m4 1-shot | include_dpc@m3 1-shot | 55.2 | 39.1 | +16.1 | +7.5 to +25.1 | 0.0007 | 0.0015 | 37/12 |
| full (n=93) | top5 | asl_stgcn@m4 2-shot | stgcn_scratch@m4 2-shot | 55.6 | 18.6 | +36.9 | +25.4 to +48.4 | <0.0001 | <0.0001 | 50/12 |
| full (n=93) | top5 | asl_stgcn@m4 2-shot | include_stgcn@m3 2-shot | 55.6 | 25.1 | +30.5 | +19.4 to +40.9 | <0.0001 | <0.0001 | 50/13 |
| full (n=93) | top5 | asl_stgcn@m4 2-shot | include_dpc@m3 2-shot | 55.6 | 42.3 | +13.3 | +4.7 to +21.9 | 0.0051 | 0.0051 | 33/15 |
| full (n=93) | top5 | stgcn_scratch@m4 1-shot | stgcn_scratch@m3 1-shot | 17.2 | 17.2 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| full (n=93) | top5 | stgcn_scratch@m4 2-shot | stgcn_scratch@m3 2-shot | 18.6 | 18.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| clean (n=48) | top1 | asl_stgcn@m4 1-shot | stgcn_scratch@m4 1-shot | 55.6 | 5.6 | +50.0 | +37.5 to +61.8 | <0.0001 | <0.0001 | 31/1 |
| clean (n=48) | top1 | asl_stgcn@m4 1-shot | include_stgcn@m3 1-shot | 55.6 | 11.8 | +43.8 | +29.9 to +56.9 | <0.0001 | <0.0001 | 30/3 |
| clean (n=48) | top1 | asl_stgcn@m4 1-shot | include_dpc@m3 1-shot | 55.6 | 24.3 | +31.2 | +18.8 to +43.8 | <0.0001 | <0.0001 | 24/5 |
| clean (n=48) | top1 | asl_stgcn@m4 2-shot | stgcn_scratch@m4 2-shot | 56.2 | 9.0 | +47.2 | +34.0 to +59.7 | <0.0001 | <0.0001 | 27/1 |
| clean (n=48) | top1 | asl_stgcn@m4 2-shot | include_stgcn@m3 2-shot | 56.2 | 13.2 | +43.1 | +28.5 to +56.9 | <0.0001 | <0.0001 | 27/2 |
| clean (n=48) | top1 | asl_stgcn@m4 2-shot | include_dpc@m3 2-shot | 56.2 | 28.5 | +27.8 | +14.6 to +41.0 | 0.0004 | 0.0004 | 22/3 |
| clean (n=48) | top1 | stgcn_scratch@m4 1-shot | stgcn_scratch@m3 1-shot | 5.6 | 5.6 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| clean (n=48) | top1 | stgcn_scratch@m4 2-shot | stgcn_scratch@m3 2-shot | 9.0 | 9.0 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| clean (n=48) | top5 | asl_stgcn@m4 1-shot | stgcn_scratch@m4 1-shot | 74.3 | 16.7 | +57.6 | +44.4 to +70.1 | <0.0001 | <0.0001 | 36/2 |
| clean (n=48) | top5 | asl_stgcn@m4 1-shot | include_stgcn@m3 1-shot | 74.3 | 28.5 | +45.8 | +33.3 to +58.3 | <0.0001 | <0.0001 | 35/4 |
| clean (n=48) | top5 | asl_stgcn@m4 1-shot | include_dpc@m3 1-shot | 74.3 | 52.8 | +21.5 | +9.0 to +34.0 | 0.0020 | 0.0040 | 22/4 |
| clean (n=48) | top5 | asl_stgcn@m4 2-shot | stgcn_scratch@m4 2-shot | 74.3 | 21.5 | +52.8 | +36.8 to +67.4 | <0.0001 | <0.0001 | 32/5 |
| clean (n=48) | top5 | asl_stgcn@m4 2-shot | include_stgcn@m3 2-shot | 74.3 | 28.5 | +45.8 | +30.6 to +59.7 | <0.0001 | <0.0001 | 34/5 |
| clean (n=48) | top5 | asl_stgcn@m4 2-shot | include_dpc@m3 2-shot | 74.3 | 58.3 | +16.0 | +3.5 to +28.5 | 0.020 | 0.020 | 18/7 |
| clean (n=48) | top5 | stgcn_scratch@m4 1-shot | stgcn_scratch@m3 1-shot | 16.7 | 16.7 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |
| clean (n=48) | top5 | stgcn_scratch@m4 2-shot | stgcn_scratch@m3 2-shot | 21.5 | 21.5 | +0.0 | +0.0 to +0.0 | 1.000 |  | 0/0 |

## PSL words whose concept is a GISLR sign (33 exact / synonym) vs the other 67

Seed-averaged accuracy per group (all test words). For asl_stgcn itself, p = permutation test of overlap vs rest accuracy; for a comparator, p tests whether asl_stgcn's per-word gain over it differs between the groups. Matches: results/analysis_m4/gislr_overlap_words.csv.

| shots | metric | condition | acc overlap % | acc rest % | asl gain overlap (pp) | asl gain rest (pp) | p |
|---|---|---|---|---|---|---|---|
| 1 | top1 | asl_stgcn@m4 | 27.3 | 39.3 | +0.0 | +0.0 | 0.203 |
| 1 | top1 | stgcn_scratch@m4 | 5.1 | 4.0 | +22.2 | +35.3 | 0.161 |
| 1 | top1 | include_stgcn@m3 | 5.1 | 10.9 | +22.2 | +28.4 | 0.533 |
| 1 | top1 | include_dpc@m3 | 24.2 | 12.4 | +3.0 | +26.9 | 0.0070 |
| 1 | top5 | asl_stgcn@m4 | 51.5 | 54.2 | +0.0 | +0.0 | 0.809 |
| 1 | top5 | stgcn_scratch@m4 | 19.2 | 14.9 | +32.3 | +39.3 | 0.543 |
| 1 | top5 | include_stgcn@m3 | 15.2 | 24.4 | +36.4 | +29.9 | 0.537 |
| 1 | top5 | include_dpc@m3 | 45.5 | 32.3 | +6.1 | +21.9 | 0.095 |
| 2 | top1 | asl_stgcn@m4 | 31.3 | 42.8 | +0.0 | +0.0 | 0.247 |
| 2 | top1 | stgcn_scratch@m4 | 7.1 | 5.5 | +24.2 | +37.3 | 0.173 |
| 2 | top1 | include_stgcn@m3 | 6.1 | 10.9 | +25.3 | +31.8 | 0.550 |
| 2 | top1 | include_dpc@m3 | 22.2 | 15.4 | +9.1 | +27.4 | 0.053 |
| 2 | top5 | asl_stgcn@m4 | 51.5 | 55.2 | +0.0 | +0.0 | 0.755 |
| 2 | top5 | stgcn_scratch@m4 | 21.2 | 15.9 | +30.3 | +39.3 | 0.478 |
| 2 | top5 | include_stgcn@m3 | 14.1 | 27.9 | +37.4 | +27.4 | 0.386 |
| 2 | top5 | include_dpc@m3 | 40.4 | 38.8 | +11.1 | +16.4 | 0.574 |
