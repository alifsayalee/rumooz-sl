# GISLR speed probe

- files: 950, workers 4, read path columns
- read ms/file (single process): {'raw_bytes': 8.35, 'pyarrow_filter': 28.63, 'pyarrow_columns': 9.27, 'pyarrow_full_table': 6.55}
- preparation: **49.1 files/s** -> all 94,477 in **0.53 h**
- CPU training: 70.4 s/epoch for 801 sequences = 87.9 s per 1k -> a full epoch (~81k) on this CPU: 1.98 h (GPU: much less)
