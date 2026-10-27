# M6A summary

Generated 2026-10-27T08:40:17, commit eec3570, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| asl_stgcn_B | 99.5 ± 0.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | **200** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| asl_stgcn_B | 200 | 1 | 3 | 34.7 ± 1.5 | 55.7 ± 2.5 | 35.8 ± 1.6 | 58.1 ± 2.2 | 56.2 ± 5.5 | 79.2 ± 0.0 |
| asl_stgcn_B | 200 | 2 | 3 | 37.0 ± 1.0 | 56.0 ± 1.0 | 38.7 ± 1.1 | 58.1 ± 1.1 | 59.0 ± 4.3 | 77.8 ± 2.4 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 6 (3 budgets x 1 conditions x 2 seeds)
- grid runs: 6
- total runs: 12
- sum of per-run times (train + eval, across sessions): 2:05:06
- wall time of this session: 0:51:48
