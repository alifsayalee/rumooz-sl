# person205 grid: run-to-run comparison

A = `results\kaggle_alifsayali_rumooz-rep-ft_run1_lf\results\rep_grid`
B = `results\kaggle_alifsayali_rumooz-rep-ft\results\rep_grid`

- logits files in A: 294; missing in B: 0; only in B: 0
- bit-identical: 294; different: 0; shape or clip order differs: 0
- largest absolute logit difference: 0
- clips with the same top-1 class in A and B: 31710 of 31710 (100.00%)

| arm | files | largest difference |
|---|---|---|
| ctrl | 42 | 0 |
| dup | 42 | 0 |
| dup_t | 42 | 0 |
| pair | 42 | 0 |
| pair_t | 42 | 0 |
| rep | 42 | 0 |
| rep_t | 42 | 0 |

- data_hash:
  - A: "57a32170c679"
  - B: "8f9ea3ffc3cc"
- git_commit:
  - A: "d118869"
  - B: "ea01575"
- env:
  - A: {"cuda": "13.0", "gpu": "Tesla T4", "numpy": "2.1.3", "python": "3.13.16", "torch": "2.11.0+cu130"}
  - B: {"cuda": "13.0", "gpu": "Tesla T4", "numpy": "2.1.3", "python": "3.13.16", "torch": "2.11.0+cu130"}

