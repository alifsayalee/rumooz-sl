# M3 pilot summary

Generated 2026-10-25T22:35:47, commit 2c2697f

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1, 2] is within 1.0 percentage point of the condition's best mean.

| condition | e30 top-1 (%) | e100 top-1 (%) | e200 top-1 (%) | chosen |
|---|---|---|---|---|
| stgcn_scratch | 31.9 ± 2.7 | 51.4 ± 2.7 | 55.8 ± 2.7 | **200** |
| include_stgcn | 19.6 ± 2.9 | 67.4 ± 1.9 | 79.7 ± 2.3 | **200** |
| include_slgcn | 19.9 ± 3.3 | 62.0 ± 7.6 | 72.1 ± 0.6 | **200** |
| raw_dpc | 40.2 ± 7.5 | 76.1 ± 2.9 | 78.6 ± 4.1 | **200** |
| include_dpc | 57.6 ± 1.1 | 89.1 ± 0.0 | 90.2 ± 2.2 | **200** |

## Runs and time

- pilot runs: 45 (3 budgets x 5 conditions x 3 seeds)
- sum of per-run times: 1:56:43
- wall time of this session: 1:56:54

Next: attach this output as a dataset to a new session and run STAGE = "grid" (kaggle_pipeline.py --stage grid finds m3_selection.json under /kaggle/input).
