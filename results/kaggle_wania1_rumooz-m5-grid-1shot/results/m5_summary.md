# M5 summary

Generated 2026-10-26T17:46:33, commit eb01e99, device cuda

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| stgcn_scratch_A | 54.4 ± 3.9 | 53.8 ± 7.8 | 53.3 ± 0.8 | **200** |

## Final result (HFAD test pairs, mean ± sd over seeds, top-1 / top-5 in %)

| condition | epochs | shots | seeds | top1 all (n=100) | top5 all (n=100) | top1 full (n=93) | top5 full (n=93) | top1 clean (n=48) | top5 clean (n=48) |
|---|---|---|---|---|---|---|---|---|---|
| stgcn_scratch_A | 200 | 1 | 3 | 4.3 ± 1.2 | 12.3 ± 1.5 | 4.7 ± 1.2 | 12.5 ± 2.2 | 6.3 ± 2.1 | 13.9 ± 4.3 |
| stgcn_scratch_A | 200 | 2 | 3 | 6.0 ± 1.0 | 16.7 ± 1.5 | 6.5 ± 1.1 | 17.2 ± 1.9 | 8.3 ± 2.1 | 17.4 ± 2.4 |

`all` = every HFAD test clip, `full` / `clean` = subsets of configs/test_subsets.json (same-sign review pass 1). Same-sign judgement still needs a PSL-fluent reviewer.

## Runs and time

- pilot runs: 6 (3 budgets x 1 conditions x 2 seeds)
- grid runs: 6
- total runs: 12
- sum of per-run times (train + eval, across sessions): 1:01:05 (pilot ran in an earlier session: its time is not included)
- wall time of this session: 0:18:16
