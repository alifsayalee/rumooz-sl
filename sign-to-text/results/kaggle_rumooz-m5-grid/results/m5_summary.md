# M5 summary

Generated 2026-10-26T15:47:23, commit 8527f92, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| include_dpc_A | 90.7 ± 2.3 | 92.3 ± 0.0 | 94.0 ± 2.3 | **600** |
| include_dpc_B | 87.9 ± 1.6 | 93.4 ± 1.6 | 92.9 ± 2.3 | **400** |
| include_dpc_C | 91.2 ± 0.0 | 92.9 ± 0.8 | 92.3 ± 1.6 | **400** |
| stgcn_scratch_B | 63.2 ± 8.5 | 73.1 ± 0.8 | 78.6 ± 0.8 | **600** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| include_dpc_A | 600 | 2 | 3 | 17.7 ± 1.2 | 38.0 ± 1.0 | 19.0 ± 1.2 | 40.5 ± 1.2 | 27.8 ± 2.4 | 54.2 ± 2.1 |
| include_dpc_B | 400 | 2 | 3 | 24.3 ± 2.5 | 49.0 ± 1.0 | 26.2 ± 2.7 | 52.0 ± 1.6 | 38.2 ± 3.2 | 66.0 ± 1.2 |
| include_dpc_C | 400 | 2 | 3 | 25.3 ± 0.6 | 47.0 ± 4.0 | 27.2 ± 0.6 | 50.2 ± 4.3 | 42.4 ± 1.2 | 69.4 ± 3.2 |
| stgcn_scratch_B | 600 | 2 | 3 | 12.3 ± 3.5 | 33.3 ± 1.5 | 13.3 ± 3.8 | 35.5 ± 1.1 | 20.1 ± 6.4 | 45.8 ± 2.1 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 48 (3 budgets x 4 conditions x 2 seeds)
- grid runs: 12
- total runs: 60
- sum of per-run times (train + eval, across sessions): 24:40:38
- wall time of this session: 2:11:49
