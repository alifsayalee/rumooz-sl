# M5 summary

Generated 2026-10-26T20:20:47, commit eb01e99, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| include_slgcn_A | 74.2 ± 2.3 | 80.2 ± 0.0 | 80.8 ± 3.9 | **400** |
| include_slgcn_B | 67.6 ± 3.9 | 79.1 ± 6.2 | 80.8 ± 3.9 | **600** |
| include_slgcn_C | 81.3 ± 0.0 | 85.7 ± 1.6 | 89.0 ± 1.6 | **600** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| include_slgcn_A | 400 | 1 | 3 | 11.0 ± 5.0 | 29.7 ± 6.1 | 11.8 ± 5.4 | 31.2 ± 6.7 | 18.1 ± 7.3 | 40.3 ± 8.7 |
| include_slgcn_A | 400 | 2 | 3 | 12.3 ± 0.6 | 29.7 ± 4.5 | 13.3 ± 0.6 | 31.9 ± 4.8 | 21.5 ± 3.2 | 41.0 ± 6.4 |
| include_slgcn_B | 600 | 1 | 3 | 15.3 ± 1.5 | 38.7 ± 2.1 | 16.5 ± 1.6 | 41.2 ± 2.5 | 23.6 ± 4.3 | 54.2 ± 3.6 |
| include_slgcn_B | 600 | 2 | 3 | 22.0 ± 3.5 | 43.0 ± 3.0 | 23.3 ± 4.1 | 45.9 ± 3.8 | 32.6 ± 2.4 | 55.6 ± 7.3 |
| include_slgcn_C | 600 | 1 | 3 | 21.3 ± 0.6 | 43.0 ± 3.5 | 22.9 ± 0.6 | 46.2 ± 3.7 | 34.0 ± 1.2 | 63.9 ± 5.2 |
| include_slgcn_C | 600 | 2 | 3 | 24.7 ± 1.2 | 45.0 ± 2.0 | 26.5 ± 1.2 | 48.4 ± 2.2 | 36.8 ± 1.2 | 65.3 ± 3.2 |
| include_slgcn_C | 600 | all | 3 | 26.7 ± 1.5 | 46.3 ± 2.5 | 28.7 ± 1.6 | 48.7 ± 2.7 | 39.6 ± 2.1 | 67.4 ± 5.2 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 18 (3 budgets x 3 conditions x 2 seeds)
- grid runs: 21
- total runs: 39
- sum of per-run times (train + eval, across sessions): 17:56:40 (pilot ran in an earlier session: its time is not included)
- wall time of this session: 4:36:04
