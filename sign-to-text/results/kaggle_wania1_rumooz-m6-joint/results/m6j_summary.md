# M6J summary

Generated 2026-10-27T15:22:17, commit 21cb5b5, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| joint_stgcn_C | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | **200** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| joint_stgcn_C | 200 | 1 | 3 | 46.3 ± 2.1 | 62.3 ± 2.5 | 47.3 ± 2.2 | 63.8 ± 2.7 | 69.4 ± 3.2 | 81.9 ± 2.4 |
| joint_stgcn_C | 200 | 2 | 3 | 44.3 ± 0.6 | 61.3 ± 0.6 | 45.5 ± 0.6 | 63.1 ± 0.6 | 64.6 ± 2.1 | 81.9 ± 1.2 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 6 (3 budgets x 1 conditions x 2 seeds)
- grid runs: 6
- total runs: 12
- sum of per-run times (train + eval, across sessions): 2:01:15
- wall time of this session: 0:16:00
