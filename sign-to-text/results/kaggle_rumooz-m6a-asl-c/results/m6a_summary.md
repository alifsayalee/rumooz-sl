# M6A summary

Generated 2026-10-27T10:38:44, commit eec3570, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| asl_stgcn_C | 99.5 ± 0.8 | 99.5 ± 0.8 | 99.5 ± 0.8 | **200** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| asl_stgcn_C | 200 | 1 | 3 | 36.3 ± 1.5 | 55.7 ± 1.5 | 37.6 ± 1.9 | 57.7 ± 1.6 | 58.3 ± 2.1 | 78.5 ± 1.2 |
| asl_stgcn_C | 200 | 2 | 3 | 37.3 ± 1.2 | 57.7 ± 0.6 | 38.4 ± 1.6 | 59.9 ± 0.6 | 56.2 ± 2.1 | 82.6 ± 1.2 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 6 (3 budgets x 1 conditions x 2 seeds)
- grid runs: 6
- total runs: 12
- sum of per-run times (train + eval, across sessions): 2:04:01
- wall time of this session: 0:51:49
