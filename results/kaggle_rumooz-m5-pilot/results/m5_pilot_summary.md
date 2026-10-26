# M5 pilot summary

Generated 2026-10-26T13:24:42, commit 7039154

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| include_dpc_A | 90.7 ± 2.3 | 92.3 ± 0.0 | 94.0 ± 2.3 | **600** |
| include_dpc_B | 87.9 ± 1.6 | 93.4 ± 1.6 | 92.9 ± 2.3 | **400** |
| include_dpc_C | 91.2 ± 0.0 | 92.9 ± 0.8 | 92.3 ± 1.6 | **400** |
| include_slgcn_A | 74.2 ± 2.3 | 80.2 ± 0.0 | 80.8 ± 3.9 | **400** |
| include_slgcn_B | 67.6 ± 3.9 | 79.1 ± 6.2 | 80.8 ± 3.9 | **600** |
| include_slgcn_C | 81.3 ± 0.0 | 85.7 ± 1.6 | 89.0 ± 1.6 | **600** |
| stgcn_scratch_A | 54.4 ± 3.9 | 53.8 ± 7.8 | 53.3 ± 0.8 | **200** |
| stgcn_scratch_B | 63.2 ± 8.5 | 73.1 ± 0.8 | 78.6 ± 0.8 | **600** |

## Runs and time

- pilot runs: 48 (3 budgets x 8 conditions x 2 seeds)
- sum of per-run times: 16:20:08
- wall time of this session: 4:12:24

Next: attach this output as a dataset to a new session and run STAGE = "grid" (kaggle_pipeline.py --stage grid finds m5_selection.json under /kaggle/input).
