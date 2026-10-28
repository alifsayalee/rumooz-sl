# M6J pilot summary

Generated 2026-10-27T18:09:29, commit 21cb5b5

## Chosen epoch budgets

Pilot: 1-shot, scored on the held-out dictionary take (never HFAD); smallest budget whose mean top-1 over seeds [0, 1] is within 1.0 percentage point of the condition's best mean.

| condition | e200 top-1 (%) | e400 top-1 (%) | e600 top-1 (%) | chosen |
|---|---|---|---|---|
| joint_noaug_stgcn_C | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | **200** |

## Runs and time

- pilot runs: 6 (3 budgets x 1 conditions x 2 seeds)
- sum of per-run times: 0:53:30
- wall time of this session: 0:27:21

Next: attach this output as a dataset to a new session and run STAGE = "grid" (kaggle_pipeline.py --stage grid finds m6j_selection.json under /kaggle/input).
