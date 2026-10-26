# Hassan Ahmad (second new signer) scored with the saved M5 weights

scripts/hassan_eval.py score + summarize on each M5 grid folder; 41 of the 100 words (clean 18, full 39); mean ± sd over seeds 0-2.

## results/kaggle_rumooz-m5-grid/results/m5_grid

| condition | shots | seeds | Hassan top1 all | top5 all | Hassan top1 clean | top5 clean | Hassan top1 full | top5 full |
|---|---|---|---|---|---|---|---|---|
| include_dpc_A | 2 | 3 | 12.2 ± 2.4 (n=41) | 34.1 ± 2.4 (n=41) | 22.2 ± 5.6 (n=18) | 46.3 ± 6.4 (n=18) | 12.0 ± 1.5 (n=39) | 33.3 ± 2.6 (n=39) |
| include_dpc_B | 2 | 3 | 15.4 ± 1.4 (n=41) | 33.3 ± 5.1 (n=41) | 27.8 ± 5.6 (n=18) | 48.1 ± 3.2 (n=18) | 13.7 ± 1.5 (n=39) | 32.5 ± 5.3 (n=39) |
| include_dpc_C | 2 | 3 | 12.2 ± 0.0 (n=41) | 24.4 ± 2.4 (n=41) | 27.8 ± 0.0 (n=18) | 37.0 ± 6.4 (n=18) | 12.8 ± 0.0 (n=39) | 23.1 ± 2.6 (n=39) |
| stgcn_scratch_B | 2 | 3 | 8.1 ± 3.7 (n=41) | 26.0 ± 9.9 (n=41) | 16.7 ± 5.6 (n=18) | 37.0 ± 6.4 (n=18) | 8.5 ± 3.9 (n=39) | 25.6 ± 9.2 (n=39) |

## results/kaggle_wania1_rumooz-m5-grid-1shot/results/m5_grid

| condition | shots | seeds | Hassan top1 all | top5 all | Hassan top1 clean | top5 clean | Hassan top1 full | top5 full |
|---|---|---|---|---|---|---|---|---|
| include_dpc_A | 1 | 3 | 13.0 ± 3.7 (n=41) | 32.5 ± 1.4 (n=41) | 27.8 ± 5.6 (n=18) | 48.1 ± 3.2 (n=18) | 13.7 ± 3.9 (n=39) | 32.5 ± 3.0 (n=39) |
| include_dpc_B | 1 | 3 | 15.4 ± 2.8 (n=41) | 35.0 ± 3.7 (n=41) | 31.5 ± 3.2 (n=18) | 50.0 ± 5.6 (n=18) | 16.2 ± 3.0 (n=39) | 34.2 ± 3.9 (n=39) |
| include_dpc_C | 1 | 3 | 12.2 ± 2.4 (n=41) | 25.2 ± 6.1 (n=41) | 25.9 ± 6.4 (n=18) | 42.6 ± 8.5 (n=18) | 12.8 ± 2.6 (n=39) | 24.8 ± 6.5 (n=39) |
| include_dpc_C | all | 3 | 13.0 ± 1.4 (n=41) | 27.6 ± 3.7 (n=41) | 29.6 ± 3.2 (n=18) | 42.6 ± 6.4 (n=18) | 13.7 ± 1.5 (n=39) | 26.5 ± 3.9 (n=39) |
| stgcn_scratch_A | 1 | 3 | 3.3 ± 3.7 (n=41) | 13.0 ± 3.7 (n=41) | 5.6 ± 5.6 (n=18) | 24.1 ± 3.2 (n=18) | 3.4 ± 3.9 (n=39) | 13.7 ± 3.9 (n=39) |
| stgcn_scratch_A | 2 | 3 | 3.3 ± 1.4 (n=41) | 19.5 ± 4.2 (n=41) | 7.4 ± 3.2 (n=18) | 38.9 ± 11.1 (n=18) | 3.4 ± 1.5 (n=39) | 19.7 ± 5.3 (n=39) |
| stgcn_scratch_B | 1 | 3 | 5.7 ± 3.7 (n=41) | 17.9 ± 3.7 (n=41) | 13.0 ± 8.5 (n=18) | 29.6 ± 8.5 (n=18) | 6.0 ± 3.9 (n=39) | 18.8 ± 3.9 (n=39) |

## results/kaggle_wania1_rumooz-m5-grid-slgcn/results/m5_grid

| condition | shots | seeds | Hassan top1 all | top5 all | Hassan top1 clean | top5 clean | Hassan top1 full | top5 full |
|---|---|---|---|---|---|---|---|---|
| include_slgcn_A | 1 | 3 | 13.0 ± 6.1 (n=41) | 30.9 ± 1.4 (n=41) | 16.7 ± 5.6 (n=18) | 42.6 ± 6.4 (n=18) | 13.7 ± 6.5 (n=39) | 31.6 ± 1.5 (n=39) |
| include_slgcn_A | 2 | 3 | 15.4 ± 5.6 (n=41) | 33.3 ± 1.4 (n=41) | 20.4 ± 16.0 (n=18) | 38.9 ± 0.0 (n=18) | 15.4 ± 6.8 (n=39) | 33.3 ± 2.6 (n=39) |
| include_slgcn_B | 1 | 3 | 21.1 ± 1.4 (n=41) | 36.6 ± 0.0 (n=41) | 29.6 ± 3.2 (n=18) | 55.6 ± 0.0 (n=18) | 22.2 ± 1.5 (n=39) | 38.5 ± 0.0 (n=39) |
| include_slgcn_B | 2 | 3 | 20.3 ± 3.7 (n=41) | 37.4 ± 5.1 (n=41) | 25.9 ± 3.2 (n=18) | 51.9 ± 11.6 (n=18) | 21.4 ± 3.9 (n=39) | 39.3 ± 5.3 (n=39) |
| include_slgcn_C | 1 | 3 | 25.2 ± 1.4 (n=41) | 41.5 ± 6.5 (n=41) | 38.9 ± 5.6 (n=18) | 63.0 ± 11.6 (n=18) | 26.5 ± 1.5 (n=39) | 43.6 ± 6.8 (n=39) |
| include_slgcn_C | 2 | 3 | 26.8 ± 2.4 (n=41) | 47.2 ± 1.4 (n=41) | 35.2 ± 3.2 (n=18) | 63.0 ± 3.2 (n=18) | 25.6 ± 2.6 (n=39) | 47.0 ± 1.5 (n=39) |
| include_slgcn_C | all | 3 | 26.0 ± 1.4 (n=41) | 48.0 ± 2.8 (n=41) | 37.0 ± 3.2 (n=18) | 64.8 ± 6.4 (n=18) | 24.8 ± 1.5 (n=39) | 47.9 ± 3.0 (n=39) |

## results/kaggle_rumooz-m5-grid/results/m5_ablation_crop

| condition | shots | seeds | Hassan top1 all | top5 all | Hassan top1 clean | top5 clean | Hassan top1 full | top5 full |
|---|---|---|---|---|---|---|---|---|
| include_dpc_Bgen | 2 | 3 | 15.4 ± 6.1 (n=41) | 30.9 ± 5.1 (n=41) | 29.6 ± 14.0 (n=18) | 48.1 ± 8.5 (n=18) | 13.7 ± 6.5 (n=39) | 29.9 ± 5.3 (n=39) |
