# M3 summary

Generated 2026-10-26T02:44:49, commit 2c2697f, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1, 2] is within 1.0 percentage point of the condition's best mean.

| condition | e30 top-1 (%) | e100 top-1 (%) | e200 top-1 (%) | chosen |
|---|---|---|---|---|
| stgcn_scratch | 31.9 ± 2.7 | 51.4 ± 2.7 | 55.8 ± 2.7 | **200** |
| include_stgcn | 19.6 ± 2.9 | 67.4 ± 1.9 | 79.7 ± 2.3 | **200** |
| include_slgcn | 19.9 ± 3.3 | 62.0 ± 7.6 | 72.1 ± 0.6 | **200** |
| raw_dpc | 40.2 ± 7.5 | 76.1 ± 2.9 | 78.6 ± 4.1 | **200** |
| include_dpc | 57.6 ± 1.1 | 89.1 ± 0.0 | 90.2 ± 2.2 | **200** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| stgcn_scratch | 200 | 1 | 3 | 4.3 ± 0.6 | 16.3 ± 2.9 | 4.7 ± 0.6 | 17.2 ± 2.8 | 5.6 ± 3.2 | 16.7 ± 2.1 |
| stgcn_scratch | 200 | 2 | 3 | 6.0 ± 0.0 | 17.7 ± 2.5 | 6.5 ± 0.0 | 18.6 ± 2.2 | 9.0 ± 3.2 | 21.5 ± 2.4 |
| include_stgcn | 200 | 1 | 3 | 9.0 ± 2.6 | 21.3 ± 4.0 | 9.7 ± 2.8 | 22.9 ± 4.3 | 11.8 ± 5.2 | 28.5 ± 2.4 |
| include_stgcn | 200 | 2 | 3 | 9.3 ± 0.6 | 23.3 ± 4.0 | 10.0 ± 0.6 | 25.1 ± 4.3 | 13.2 ± 3.2 | 28.5 ± 4.3 |
| include_slgcn | 200 | 1 | 3 | 11.0 ± 5.3 | 25.3 ± 5.7 | 11.8 ± 5.7 | 26.9 ± 6.0 | 18.1 ± 6.7 | 33.3 ± 7.2 |
| include_slgcn | 200 | 2 | 3 | 13.3 ± 1.2 | 31.3 ± 3.1 | 14.3 ± 1.2 | 33.7 ± 3.3 | 22.9 ± 0.0 | 43.1 ± 4.3 |
| raw_dpc | 200 | 1 | 3 | 7.0 ± 1.0 | 23.7 ± 2.3 | 7.5 ± 1.1 | 24.7 ± 1.9 | 11.8 ± 1.2 | 28.5 ± 4.3 |
| raw_dpc | 200 | 2 | 3 | 9.3 ± 4.0 | 24.3 ± 1.2 | 10.0 ± 4.3 | 25.8 ± 1.1 | 13.2 ± 7.3 | 31.9 ± 1.2 |
| include_dpc | 200 | 1 | 3 | 16.3 ± 2.5 | 36.7 ± 1.5 | 17.6 ± 2.7 | 39.1 ± 2.2 | 24.3 ± 1.2 | 52.8 ± 3.2 |
| include_dpc | 200 | 2 | 3 | 17.7 ± 0.6 | 39.3 ± 2.5 | 19.0 ± 0.6 | 42.3 ± 2.7 | 28.5 ± 1.2 | 58.3 ± 4.2 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 45 (3 budgets x 5 conditions x 3 seeds)
- grid runs: 30
- total runs: 75
- sum of per-run times (train + eval, across sessions): 5:53:41
- wall time of this session: 3:57:22
