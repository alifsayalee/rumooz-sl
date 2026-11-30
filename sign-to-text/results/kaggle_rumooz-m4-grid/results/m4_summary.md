# M4 summary

Generated 2026-10-27T05:37:55, commit 7324f2a, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1, 2] is within 1.0 percentage point of the condition's best mean.

| condition | e30 top-1 (%) | e100 top-1 (%) | e200 top-1 (%) | chosen |
|---|---|---|---|---|
| stgcn_scratch | 31.9 ± 2.7 | 51.4 ± 2.7 | 55.8 ± 2.7 | **200** |
| asl_stgcn | 26.4 ± 6.6 | 95.7 ± 1.1 | 98.2 ± 0.6 | **200** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| stgcn_scratch | 200 | 1 | 3 | 4.3 ± 0.6 | 16.3 ± 2.9 | 4.7 ± 0.6 | 17.2 ± 2.8 | 5.6 ± 3.2 | 16.7 ± 2.1 |
| stgcn_scratch | 200 | 2 | 3 | 6.0 ± 0.0 | 17.7 ± 2.5 | 6.5 ± 0.0 | 18.6 ± 2.2 | 9.0 ± 3.2 | 21.5 ± 2.4 |
| asl_stgcn | 200 | 1 | 3 | 35.3 ± 1.5 | 53.3 ± 2.5 | 36.6 ± 1.1 | 55.2 ± 3.3 | 55.6 ± 2.4 | 74.3 ± 4.8 |
| asl_stgcn | 200 | 2 | 3 | 39.0 ± 1.7 | 54.0 ± 1.0 | 40.1 ± 2.5 | 55.6 ± 1.2 | 56.2 ± 4.2 | 74.3 ± 3.2 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 18 (3 budgets x 2 conditions x 3 seeds)
- grid runs: 12
- total runs: 30
- sum of per-run times (train + eval, across sessions): 1:59:07
- wall time of this session: 1:59:20
