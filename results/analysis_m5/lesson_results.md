# Lesson-of-k accuracy

Accuracy (%) when the model only chooses among the k words of a random lesson drawn from the evaluated word set. Exact expectation over lessons, [95% bootstrap CI over test words]; MC = mean of 1000 random lessons (check); p5-p95 = spread of single lessons. M3 rows are bounds (only top-5 lists were saved). Chance: 1/k for top-1, 3/k for top-3.

## all

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 5 | 55.1 [48.4-61.8] | 86.6 [82.0-90.8] | 54.8 | 27-80 |
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 10 | 41.7 [34.9-48.8] | 68.9 [61.9-75.7] | 41.9 | 23-63 |
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 20 | 30.9 [24.4-37.8] | 53.5 [45.6-61.5] | 31.2 | 18-43 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 5 | 58.4 [51.4-65.3] | 89.2 [85.2-92.8] | 58.3 | 27-93 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 10 | 45.4 [38.0-52.9] | 71.6 [64.4-78.6] | 45.5 | 23-67 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 20 | 34.9 [27.7-42.3] | 57.0 [48.7-65.2] | 35.3 | 22-50 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 5 | 59.9 [52.6-67.0] | 88.4 [84.2-92.3] | 59.9 | 27-93 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 10 | 48.4 [40.7-56.1] | 71.3 [64.0-78.4] | 48.9 | 27-70 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 20 | 38.7 [31.2-46.4] | 58.9 [50.3-67.3] | 39.0 | 23-53 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 5 | 61.1 [53.6-68.4] | 87.9 [83.3-92.2] | 60.6 | 27-93 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 10 | 50.4 [42.4-58.3] | 71.9 [64.4-79.1] | 50.6 | 27-73 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 20 | 41.5 [33.7-49.5] | 59.6 [50.9-68.1] | 42.2 | 27-57 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 5 | 61.8 [54.4-69.1] | 88.2 [83.6-92.4] | 61.5 | 27-93 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 10 | 51.0 [43.2-58.9] | 72.6 [65.1-79.8] | 51.3 | 27-73 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 20 | 41.9 [34.2-49.8] | 60.7 [52.2-69.1] | 42.4 | 28-57 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 5 | 62.6 [55.4-69.6] | 88.5 [84.0-92.5] | 61.2 | 27-93 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 10 | 51.4 [43.9-59.0] | 73.8 [66.4-80.8] | 51.6 | 30-73 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 20 | 41.5 [34.0-49.2] | 62.1 [53.9-70.2] | 41.9 | 27-57 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 5 | 62.2 [54.8-69.6] | 87.4 [82.5-91.9] | 61.2 | 27-93 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 10 | 51.6 [43.8-59.4] | 72.9 [65.2-80.4] | 51.8 | 30-73 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 20 | 42.1 [34.2-50.1] | 62.1 [53.6-70.5] | 42.6 | 28-58 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 5 | 63.9 [56.4-71.1] | 87.2 [82.0-91.9] | 63.2 | 33-100 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 10 | 53.8 [45.9-61.6] | 73.9 [66.2-81.2] | 54.1 | 30-77 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 20 | 44.4 [36.5-52.4] | 64.1 [55.6-72.3] | 44.6 | 30-58 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 5 | 51.1 [44.7-57.3] | 83.7 [78.6-88.2] | 50.7 | 27-80 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 10 | 37.5 [31.4-43.8] | 65.2 [58.1-71.8] | 38.1 | 23-57 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 20 | 26.9 [21.1-32.9] | 49.2 [41.9-56.3] | 26.8 | 15-38 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 5 | 51.9 [45.2-58.4] | 84.6 [79.5-89.2] | 51.5 | 27-80 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 10 | 38.0 [31.3-44.7] | 66.4 [59.1-73.3] | 38.2 | 20-60 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 20 | 26.9 [20.6-33.5] | 50.1 [42.5-57.7] | 27.0 | 15-38 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 5 | 57.7 [50.7-64.5] | 86.5 [81.7-90.9] | 57.3 | 27-87 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 10 | 45.4 [38.3-52.5] | 70.1 [62.8-77.0] | 45.9 | 27-67 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 20 | 34.9 [28.2-41.9] | 57.0 [49.1-64.7] | 34.9 | 22-48 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 5 | 60.1 [52.7-67.1] | 86.8 [81.9-91.4] | 59.7 | 27-87 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 10 | 48.7 [41.0-56.3] | 71.6 [64.0-78.7] | 49.1 | 30-70 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 20 | 38.9 [31.3-46.5] | 59.5 [51.2-67.6] | 39.1 | 25-52 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 60.7 [53.4-67.7] | 88.5 [83.9-92.7] | 60.5 | 27-93 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 49.0 [41.2-56.7] | 72.6 [65.3-79.6] | 49.5 | 27-73 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 39.4 [31.8-47.2] | 59.2 [50.7-67.6] | 39.8 | 25-55 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 62.4 [55.1-69.7] | 88.4 [83.3-93.0] | 62.0 | 27-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 50.9 [42.9-58.9] | 74.3 [66.8-81.4] | 51.4 | 27-73 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 41.0 [33.1-49.3] | 61.6 [53.0-70.1] | 41.4 | 25-58 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 5 | 63.5 [56.2-70.7] | 89.4 [84.6-93.7] | 63.2 | 33-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 10 | 52.3 [44.3-60.3] | 75.0 [67.7-81.9] | 52.8 | 30-80 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 20 | 42.9 [34.8-51.1] | 62.6 [53.8-71.0] | 43.1 | 28-60 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 5 | 29.9 [24.1-35.8] | 69.4 [63.5-74.9] | 30.0 | 13-47 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 10 | 18.4 [13.5-23.7] | 41.4 [34.4-48.3] | 18.7 | 7-33 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 20 | 11.6 [7.5-16.1] | 25.7 [19.3-32.3] | 11.5 | 5-20 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 5 | 34.6 [28.4-40.9] | 73.0 [66.8-78.6] | 35.0 | 13-60 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 10 | 22.8 [17.2-28.8] | 46.6 [39.2-53.8] | 23.1 | 10-40 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 20 | 15.2 [10.3-20.6] | 30.9 [24.1-37.9] | 15.2 | 7-25 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 5 | 51.3 [45.1-57.3] | 83.9 [78.3-88.8] | 51.6 | 27-80 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 10 | 36.5 [30.4-42.7] | 66.9 [60.2-73.3] | 37.3 | 20-57 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 20 | 25.1 [19.5-31.0] | 48.9 [41.8-56.0] | 25.2 | 15-37 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 5 | 54.7 [48.1-61.3] | 86.6 [81.7-90.9] | 54.3 | 27-80 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 10 | 41.0 [34.1-48.0] | 68.9 [61.9-75.6] | 41.8 | 23-63 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 20 | 30.0 [23.4-36.9] | 52.9 [45.2-60.6] | 30.3 | 18-43 |
| include_dpc+include_slgcn_A | ensemble | 1 | 5 | 58.2 [51.0-65.3] | 88.0 [82.8-92.6] | 57.4 | 20-100 |
| include_dpc+include_slgcn_A | ensemble | 1 | 10 | 44.6 [37.1-52.4] | 72.3 [64.8-79.4] | 45.3 | 20-70 |
| include_dpc+include_slgcn_A | ensemble | 1 | 20 | 33.6 [26.0-41.3] | 57.0 [48.5-65.5] | 33.6 | 20-50 |
| include_dpc+include_slgcn_A | ensemble | 2 | 5 | 58.2 [51.1-65.2] | 89.1 [84.7-93.1] | 57.2 | 20-100 |
| include_dpc+include_slgcn_A | ensemble | 2 | 10 | 44.2 [36.9-51.7] | 72.4 [64.8-79.7] | 44.6 | 20-70 |
| include_dpc+include_slgcn_A | ensemble | 2 | 20 | 32.1 [24.9-39.6] | 58.0 [49.5-66.4] | 32.5 | 20-45 |
| include_dpc+include_slgcn_B | ensemble | 1 | 5 | 63.7 [56.3-70.8] | 90.7 [86.6-94.3] | 63.4 | 20-100 |
| include_dpc+include_slgcn_B | ensemble | 1 | 10 | 52.3 [44.4-60.3] | 74.9 [67.5-82.1] | 52.8 | 30-80 |
| include_dpc+include_slgcn_B | ensemble | 1 | 20 | 42.3 [34.3-50.5] | 63.4 [54.7-71.9] | 42.6 | 25-60 |
| include_dpc+include_slgcn_B | ensemble | 2 | 5 | 63.5 [55.6-71.1] | 88.4 [83.6-92.6] | 63.0 | 20-100 |
| include_dpc+include_slgcn_B | ensemble | 2 | 10 | 54.3 [46.0-62.5] | 72.3 [64.3-79.8] | 54.5 | 30-80 |
| include_dpc+include_slgcn_B | ensemble | 2 | 20 | 46.0 [37.9-54.3] | 63.2 [54.2-71.9] | 46.5 | 30-65 |
| include_dpc+include_slgcn_C | ensemble | 1 | 5 | 65.8 [58.4-73.0] | 90.1 [85.8-93.9] | 64.8 | 40-100 |
| include_dpc+include_slgcn_C | ensemble | 1 | 10 | 55.5 [47.7-63.3] | 75.9 [68.2-83.1] | 56.1 | 30-80 |
| include_dpc+include_slgcn_C | ensemble | 1 | 20 | 45.5 [37.5-53.4] | 66.7 [58.1-75.0] | 45.7 | 30-60 |
| include_dpc+include_slgcn_C | ensemble | 2 | 5 | 64.8 [57.3-72.1] | 88.2 [83.3-92.7] | 63.7 | 20-100 |
| include_dpc+include_slgcn_C | ensemble | 2 | 10 | 54.6 [46.8-62.5] | 74.7 [67.0-82.1] | 55.3 | 30-80 |
| include_dpc+include_slgcn_C | ensemble | 2 | 20 | 44.9 [36.8-53.1] | 65.6 [57.0-73.9] | 45.0 | 30-60 |
| include_dpc+include_slgcn_C | ensemble | all | 5 | 66.0 [58.4-73.3] | 87.8 [82.6-92.5] | 65.4 | 40-100 |
| include_dpc+include_slgcn_C | ensemble | all | 10 | 56.7 [48.6-64.6] | 75.2 [67.4-82.6] | 57.0 | 30-80 |
| include_dpc+include_slgcn_C | ensemble | all | 20 | 48.0 [39.7-56.3] | 66.1 [57.7-74.4] | 48.0 | 35-65 |
| include_dpc_A | ensemble | 1 | 5 | 57.4 [50.4-64.4] | 87.8 [82.6-92.5] | 57.5 | 20-100 |
| include_dpc_A | ensemble | 1 | 10 | 43.7 [36.2-51.4] | 71.8 [64.5-78.9] | 43.9 | 20-70 |
| include_dpc_A | ensemble | 1 | 20 | 33.0 [25.5-40.7] | 55.2 [46.7-63.6] | 33.4 | 20-50 |
| include_dpc_A | ensemble | 2 | 5 | 59.0 [51.6-66.3] | 89.2 [85.1-93.0] | 59.0 | 20-100 |
| include_dpc_A | ensemble | 2 | 10 | 46.5 [38.7-54.3] | 71.5 [63.7-79.0] | 46.7 | 20-70 |
| include_dpc_A | ensemble | 2 | 20 | 35.7 [28.2-43.6] | 58.2 [49.6-66.8] | 36.3 | 20-50 |
| include_dpc_B | ensemble | 1 | 5 | 60.5 [52.9-67.9] | 89.5 [85.2-93.3] | 60.3 | 20-100 |
| include_dpc_B | ensemble | 1 | 10 | 49.3 [41.2-57.3] | 71.7 [64.1-79.0] | 49.7 | 20-70 |
| include_dpc_B | ensemble | 1 | 20 | 40.1 [32.1-48.2] | 59.1 [50.1-67.8] | 40.3 | 25-55 |
| include_dpc_B | ensemble | 2 | 5 | 61.0 [53.3-68.5] | 88.2 [83.4-92.4] | 60.4 | 20-100 |
| include_dpc_B | ensemble | 2 | 10 | 50.7 [42.5-58.9] | 71.3 [63.6-78.7] | 51.3 | 30-70 |
| include_dpc_B | ensemble | 2 | 20 | 42.6 [34.4-50.8] | 59.1 [50.2-67.8] | 43.1 | 25-60 |
| include_dpc_Bgen | ensemble | 2 | 5 | 61.7 [54.1-69.1] | 88.3 [83.6-92.6] | 61.2 | 20-100 |
| include_dpc_Bgen | ensemble | 2 | 10 | 51.2 [43.2-59.2] | 72.1 [64.3-79.6] | 51.7 | 30-70 |
| include_dpc_Bgen | ensemble | 2 | 20 | 42.1 [34.1-50.1] | 61.0 [52.2-69.6] | 42.4 | 25-60 |
| include_dpc_C | ensemble | 1 | 5 | 64.5 [57.1-71.6] | 90.0 [85.7-93.8] | 62.9 | 20-100 |
| include_dpc_C | ensemble | 1 | 10 | 53.8 [46.0-61.6] | 75.1 [67.4-82.3] | 53.5 | 30-80 |
| include_dpc_C | ensemble | 1 | 20 | 44.0 [36.0-52.1] | 64.7 [56.2-72.8] | 44.5 | 30-60 |
| include_dpc_C | ensemble | 2 | 5 | 62.6 [55.1-70.0] | 87.5 [82.5-92.1] | 61.6 | 20-100 |
| include_dpc_C | ensemble | 2 | 10 | 52.3 [44.3-60.2] | 72.9 [65.0-80.5] | 52.5 | 30-80 |
| include_dpc_C | ensemble | 2 | 20 | 43.0 [34.9-51.1] | 62.5 [53.8-71.0] | 43.3 | 30-60 |
| include_dpc_C | ensemble | all | 5 | 64.1 [56.6-71.4] | 87.4 [82.1-92.2] | 63.6 | 40-100 |
| include_dpc_C | ensemble | all | 10 | 53.9 [45.9-61.7] | 74.6 [66.7-81.9] | 54.3 | 30-80 |
| include_dpc_C | ensemble | all | 20 | 44.5 [36.3-52.7] | 64.1 [55.5-72.3] | 44.9 | 30-60 |
| include_slgcn_A | ensemble | 1 | 5 | 54.4 [47.2-61.4] | 85.4 [79.7-90.5] | 54.0 | 20-80 |
| include_slgcn_A | ensemble | 1 | 10 | 40.2 [32.9-47.6] | 69.5 [61.5-77.0] | 41.0 | 20-60 |
| include_slgcn_A | ensemble | 1 | 20 | 28.6 [21.6-36.0] | 52.9 [44.5-61.4] | 28.6 | 15-45 |
| include_slgcn_A | ensemble | 2 | 5 | 52.8 [45.8-59.6] | 87.0 [81.8-91.7] | 52.1 | 20-80 |
| include_slgcn_A | ensemble | 2 | 10 | 37.4 [30.4-44.6] | 69.0 [61.2-76.3] | 38.0 | 20-60 |
| include_slgcn_A | ensemble | 2 | 20 | 25.5 [18.7-32.7] | 50.9 [42.5-59.0] | 25.5 | 15-40 |
| include_slgcn_B | ensemble | 1 | 5 | 62.3 [54.7-69.4] | 88.3 [83.3-92.7] | 61.9 | 20-100 |
| include_slgcn_B | ensemble | 1 | 10 | 50.6 [42.7-58.4] | 74.1 [66.2-81.4] | 51.2 | 30-70 |
| include_slgcn_B | ensemble | 1 | 20 | 39.6 [31.9-47.6] | 62.8 [54.0-71.1] | 39.6 | 25-55 |
| include_slgcn_B | ensemble | 2 | 5 | 61.9 [54.4-69.2] | 88.1 [82.8-92.7] | 61.8 | 20-100 |
| include_slgcn_B | ensemble | 2 | 10 | 50.4 [42.3-58.5] | 73.8 [66.0-81.0] | 50.7 | 30-70 |
| include_slgcn_B | ensemble | 2 | 20 | 41.0 [32.7-49.4] | 60.9 [52.2-69.3] | 41.0 | 25-60 |
| include_slgcn_C | ensemble | 1 | 5 | 60.3 [52.6-67.7] | 88.7 [84.0-92.9] | 59.7 | 20-100 |
| include_slgcn_C | ensemble | 1 | 10 | 49.0 [40.9-57.2] | 71.8 [64.1-79.0] | 49.3 | 30-70 |
| include_slgcn_C | ensemble | 1 | 20 | 40.1 [31.9-48.5] | 58.5 [49.5-67.2] | 40.4 | 25-55 |
| include_slgcn_C | ensemble | 2 | 5 | 62.8 [55.5-70.1] | 88.4 [83.3-93.0] | 62.2 | 20-100 |
| include_slgcn_C | ensemble | 2 | 10 | 51.4 [43.4-59.5] | 74.5 [67.0-81.7] | 52.0 | 30-80 |
| include_slgcn_C | ensemble | 2 | 20 | 41.7 [33.6-50.1] | 62.2 [53.5-70.7] | 42.0 | 25-60 |
| include_slgcn_C | ensemble | all | 5 | 64.0 [56.5-71.1] | 89.8 [84.9-94.1] | 64.0 | 40-100 |
| include_slgcn_C | ensemble | all | 10 | 52.9 [44.6-60.9] | 75.4 [68.1-82.3] | 53.4 | 30-80 |
| include_slgcn_C | ensemble | all | 20 | 43.8 [35.4-52.1] | 62.6 [53.7-71.1] | 43.9 | 30-60 |
| stgcn_scratch_A | ensemble | 1 | 5 | 30.2 [23.7-36.8] | 70.0 [63.0-76.3] | 30.3 | 0-60 |
| stgcn_scratch_A | ensemble | 1 | 10 | 18.9 [13.1-25.0] | 41.6 [33.6-49.4] | 19.1 | 0-40 |
| stgcn_scratch_A | ensemble | 1 | 20 | 12.2 [7.4-17.6] | 25.5 [18.3-33.3] | 12.1 | 5-25 |
| stgcn_scratch_A | ensemble | 2 | 5 | 37.2 [30.4-43.9] | 74.9 [68.0-81.2] | 37.7 | 20-60 |
| stgcn_scratch_A | ensemble | 2 | 10 | 23.8 [17.8-30.2] | 51.0 [42.7-59.1] | 24.2 | 10-40 |
| stgcn_scratch_A | ensemble | 2 | 20 | 15.0 [9.7-20.9] | 33.4 [25.6-41.3] | 14.9 | 5-25 |
| stgcn_scratch_B | ensemble | 1 | 5 | 55.1 [48.1-62.0] | 86.1 [80.0-91.3] | 54.9 | 20-80 |
| stgcn_scratch_B | ensemble | 1 | 10 | 40.2 [32.9-47.8] | 71.1 [63.7-78.1] | 41.5 | 20-70 |
| stgcn_scratch_B | ensemble | 1 | 20 | 29.0 [21.9-36.6] | 52.4 [43.9-60.9] | 29.2 | 15-45 |
| stgcn_scratch_B | ensemble | 2 | 5 | 57.6 [50.6-64.5] | 87.8 [82.7-92.4] | 57.1 | 20-80 |
| stgcn_scratch_B | ensemble | 2 | 10 | 43.3 [36.0-50.8] | 72.8 [65.2-79.9] | 44.4 | 20-70 |
| stgcn_scratch_B | ensemble | 2 | 20 | 31.4 [24.3-39.1] | 56.4 [48.2-64.6] | 31.6 | 15-45 |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 5 | 34.9-86.2 | 36.7-100.0 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 10 | 32.8-71.7 | 36.7-99.7 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 20 | 29.2-50.5 | 36.6-96.9 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 5 | 37.5-86.7 | 39.3-100.0 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 10 | 35.4-72.7 | 39.3-99.7 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 20 | 31.7-52.1 | 39.2-97.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 5 | 24.0-84.5 | 25.3-100.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 10 | 22.6-68.5 | 25.3-99.6 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 20 | 20.0-45.1 | 25.3-96.4 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 5 | 29.4-85.0 | 31.3-100.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 10 | 27.2-69.4 | 31.3-99.7 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 20 | 23.5-46.6 | 31.2-96.6 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 5 | 15.2-83.0 | 16.3-100.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 10 | 14.0-65.4 | 16.3-99.6 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 20 | 11.9-40.0 | 16.3-96.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 5 | 16.8-83.5 | 17.7-100.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 10 | 15.7-66.3 | 17.7-99.6 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 20 | 13.8-41.5 | 17.6-96.1 |  |  |

## full

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 5 | 57.0 [50.0-63.8] | 88.0 [83.6-91.9] | 57.1 | 27-87 |
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 10 | 43.7 [36.4-50.9] | 70.7 [63.5-77.6] | 43.1 | 23-63 |
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 20 | 32.6 [25.6-39.7] | 55.8 [47.4-63.8] | 32.7 | 20-45 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 5 | 61.0 [53.8-67.8] | 90.7 [86.9-94.0] | 61.8 | 27-93 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 10 | 47.7 [40.0-55.3] | 74.6 [67.3-81.4] | 47.3 | 23-70 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 20 | 36.6 [29.0-44.3] | 59.9 [51.4-68.1] | 36.8 | 22-52 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 5 | 62.0 [54.4-69.2] | 89.9 [86.0-93.5] | 62.5 | 27-100 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 10 | 50.5 [42.4-58.4] | 73.5 [66.0-80.6] | 50.1 | 27-73 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 20 | 40.5 [32.6-48.4] | 61.3 [52.3-69.8] | 40.8 | 27-57 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 5 | 63.6 [55.9-71.0] | 89.5 [85.1-93.4] | 64.2 | 33-100 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 10 | 52.9 [44.6-61.0] | 74.4 [66.7-81.6] | 52.4 | 30-77 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 20 | 43.7 [35.5-52.0] | 62.6 [53.7-71.1] | 43.7 | 28-58 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 5 | 64.2 [56.6-71.6] | 89.8 [85.6-93.6] | 64.8 | 33-100 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 10 | 53.7 [45.5-61.7] | 74.8 [67.1-82.0] | 53.2 | 30-77 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 20 | 44.3 [36.2-52.6] | 63.6 [54.8-72.1] | 44.4 | 30-60 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 5 | 64.3 [56.9-71.6] | 89.2 [84.9-93.1] | 64.9 | 33-100 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 10 | 53.6 [45.6-61.5] | 75.1 [67.6-82.3] | 53.6 | 30-77 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 20 | 43.8 [35.8-51.8] | 64.3 [55.6-72.6] | 43.6 | 28-58 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 5 | 64.5 [56.8-72.0] | 88.4 [83.6-92.8] | 64.7 | 27-100 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 10 | 54.3 [45.9-62.4] | 74.8 [66.9-82.3] | 54.3 | 30-80 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 20 | 44.8 [36.5-53.2] | 64.7 [55.8-73.3] | 44.6 | 28-62 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 5 | 65.8 [58.1-73.2] | 88.3 [83.1-92.9] | 66.0 | 33-100 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 10 | 55.7 [47.4-63.8] | 75.9 [68.1-83.2] | 55.7 | 33-80 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 20 | 46.1 [37.7-54.5] | 66.3 [57.5-74.7] | 46.0 | 30-62 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 5 | 53.2 [46.9-59.5] | 85.6 [80.7-89.9] | 53.0 | 27-80 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 10 | 39.4 [32.9-45.9] | 67.6 [60.7-74.3] | 38.5 | 20-57 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 20 | 28.4 [22.3-34.7] | 51.3 [44.0-58.6] | 28.5 | 17-40 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 5 | 54.4 [47.6-61.1] | 86.6 [81.8-91.0] | 54.2 | 27-80 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 10 | 40.2 [33.2-47.2] | 69.2 [61.9-76.1] | 39.6 | 20-60 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 20 | 28.7 [22.0-35.6] | 52.9 [45.0-60.7] | 28.7 | 17-40 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 5 | 60.4 [53.4-67.2] | 88.8 [84.4-92.7] | 60.2 | 27-87 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 10 | 48.1 [40.8-55.3] | 72.9 [65.7-79.6] | 46.9 | 27-67 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 20 | 37.4 [30.3-44.6] | 59.7 [51.6-67.5] | 37.2 | 23-52 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 5 | 62.8 [55.4-69.9] | 89.1 [84.5-93.1] | 62.6 | 33-93 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 10 | 51.6 [43.6-59.3] | 74.2 [66.8-81.1] | 50.8 | 30-70 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 20 | 41.8 [33.8-49.8] | 62.3 [53.9-70.4] | 41.6 | 27-57 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 63.5 [56.0-70.6] | 90.2 [85.8-94.0] | 63.0 | 33-93 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 52.1 [43.9-60.0] | 75.1 [67.6-82.1] | 51.7 | 30-73 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 42.4 [34.3-50.4] | 62.4 [53.6-70.8] | 42.2 | 27-57 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 65.6 [57.9-72.8] | 90.1 [85.2-94.4] | 64.8 | 33-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 54.4 [46.1-62.5] | 77.0 [69.5-83.9] | 54.2 | 30-80 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 44.8 [36.3-53.2] | 64.8 [55.9-73.3] | 44.3 | 28-60 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 5 | 66.5 [59.0-73.7] | 91.1 [86.6-95.1] | 66.3 | 40-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 10 | 55.4 [47.0-63.4] | 77.9 [70.7-84.6] | 55.0 | 33-80 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 20 | 45.9 [37.4-54.3] | 65.6 [56.6-74.1] | 45.5 | 30-60 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 5 | 30.3 [24.3-36.6] | 70.1 [64.3-75.7] | 30.5 | 13-53 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 10 | 19.0 [13.6-24.6] | 41.7 [34.6-49.1] | 18.8 | 7-30 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 20 | 12.2 [7.7-17.0] | 26.1 [19.3-33.1] | 12.2 | 5-20 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 5 | 35.7 [29.2-42.4] | 73.8 [67.6-79.6] | 35.6 | 13-60 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 10 | 23.8 [17.8-30.2] | 47.7 [40.1-55.4] | 23.4 | 10-40 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 20 | 16.0 [10.7-21.8] | 32.3 [25.2-39.7] | 15.8 | 8-25 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 5 | 53.9 [47.7-60.0] | 85.9 [80.6-90.6] | 54.4 | 27-80 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 10 | 39.0 [32.7-45.5] | 69.5 [62.9-75.9] | 38.4 | 20-57 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 20 | 27.4 [21.4-33.5] | 51.8 [44.6-59.0] | 27.4 | 17-38 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 5 | 56.8 [49.8-63.6] | 88.1 [83.6-92.1] | 57.0 | 27-87 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 10 | 43.3 [36.0-50.7] | 70.7 [63.5-77.6] | 42.5 | 23-63 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 20 | 32.4 [25.3-39.7] | 55.1 [47.0-63.1] | 32.1 | 20-45 |
| include_dpc+include_slgcn_A | ensemble | 1 | 5 | 60.9 [53.7-68.1] | 89.9 [85.0-94.2] | 60.8 | 20-100 |
| include_dpc+include_slgcn_A | ensemble | 1 | 10 | 47.1 [39.2-55.1] | 75.4 [67.9-82.4] | 46.4 | 20-70 |
| include_dpc+include_slgcn_A | ensemble | 1 | 20 | 35.4 [27.5-43.8] | 60.2 [51.4-68.7] | 35.7 | 20-55 |
| include_dpc+include_slgcn_A | ensemble | 2 | 5 | 61.2 [53.9-68.1] | 91.2 [87.1-94.9] | 61.0 | 20-100 |
| include_dpc+include_slgcn_A | ensemble | 2 | 10 | 46.7 [39.0-54.3] | 76.1 [68.5-83.1] | 46.2 | 20-70 |
| include_dpc+include_slgcn_A | ensemble | 2 | 20 | 34.0 [26.3-41.8] | 61.3 [52.5-69.7] | 34.2 | 20-50 |
| include_dpc+include_slgcn_B | ensemble | 1 | 5 | 66.5 [59.0-73.7] | 92.2 [88.4-95.5] | 67.0 | 40-100 |
| include_dpc+include_slgcn_B | ensemble | 1 | 10 | 55.3 [47.1-63.3] | 77.6 [70.2-84.6] | 54.6 | 30-80 |
| include_dpc+include_slgcn_B | ensemble | 1 | 20 | 44.8 [36.5-53.2] | 66.9 [58.0-75.4] | 45.0 | 30-60 |
| include_dpc+include_slgcn_B | ensemble | 2 | 5 | 66.1 [58.0-73.8] | 90.0 [85.6-93.8] | 66.3 | 40-100 |
| include_dpc+include_slgcn_B | ensemble | 2 | 10 | 57.2 [48.5-65.6] | 74.7 [66.7-82.3] | 56.5 | 30-80 |
| include_dpc+include_slgcn_B | ensemble | 2 | 20 | 49.0 [40.3-57.7] | 66.0 [56.6-74.8] | 49.1 | 30-65 |
| include_dpc+include_slgcn_C | ensemble | 1 | 5 | 68.0 [60.3-75.3] | 91.1 [87.1-94.7] | 67.8 | 40-100 |
| include_dpc+include_slgcn_C | ensemble | 1 | 10 | 58.1 [49.9-66.0] | 77.6 [69.9-84.8] | 58.2 | 30-80 |
| include_dpc+include_slgcn_C | ensemble | 1 | 20 | 48.2 [39.9-56.4] | 69.1 [60.2-77.4] | 48.1 | 30-65 |
| include_dpc+include_slgcn_C | ensemble | 2 | 5 | 67.6 [59.7-75.0] | 89.4 [84.6-93.8] | 67.4 | 40-100 |
| include_dpc+include_slgcn_C | ensemble | 2 | 10 | 57.9 [49.6-66.0] | 77.0 [69.1-84.5] | 57.9 | 30-80 |
| include_dpc+include_slgcn_C | ensemble | 2 | 20 | 48.1 [39.5-56.5] | 69.0 [60.0-77.4] | 47.8 | 30-65 |
| include_dpc+include_slgcn_C | ensemble | all | 5 | 68.5 [60.6-75.9] | 88.8 [83.5-93.4] | 68.6 | 40-100 |
| include_dpc+include_slgcn_C | ensemble | all | 10 | 59.5 [51.0-67.6] | 77.6 [69.6-84.9] | 58.9 | 30-80 |
| include_dpc+include_slgcn_C | ensemble | all | 20 | 50.8 [42.0-59.4] | 69.0 [60.2-77.4] | 50.7 | 35-65 |
| include_dpc_A | ensemble | 1 | 5 | 59.4 [52.0-66.6] | 89.2 [84.3-93.6] | 59.6 | 20-100 |
| include_dpc_A | ensemble | 1 | 10 | 45.7 [37.8-53.7] | 73.7 [66.2-80.9] | 45.3 | 20-70 |
| include_dpc_A | ensemble | 1 | 20 | 34.7 [26.8-42.9] | 57.6 [48.8-66.3] | 34.9 | 20-50 |
| include_dpc_A | ensemble | 2 | 5 | 61.6 [54.0-68.9] | 90.8 [86.9-94.4] | 62.4 | 20-100 |
| include_dpc_A | ensemble | 2 | 10 | 48.8 [40.7-56.8] | 74.5 [66.6-81.8] | 48.3 | 20-70 |
| include_dpc_A | ensemble | 2 | 20 | 37.5 [29.5-45.6] | 61.3 [52.2-69.9] | 37.6 | 20-55 |
| include_dpc_B | ensemble | 1 | 5 | 62.5 [54.7-70.0] | 90.7 [86.6-94.3] | 63.0 | 20-100 |
| include_dpc_B | ensemble | 1 | 10 | 51.4 [43.0-59.7] | 73.6 [65.8-80.9] | 50.7 | 30-80 |
| include_dpc_B | ensemble | 1 | 20 | 41.9 [33.5-50.3] | 61.5 [52.0-70.4] | 42.1 | 25-60 |
| include_dpc_B | ensemble | 2 | 5 | 63.6 [55.6-71.3] | 89.8 [85.4-93.7] | 63.7 | 20-100 |
| include_dpc_B | ensemble | 2 | 10 | 53.4 [44.9-61.9] | 73.8 [65.9-81.3] | 53.1 | 30-80 |
| include_dpc_B | ensemble | 2 | 20 | 45.0 [36.4-53.6] | 62.1 [52.9-71.0] | 45.3 | 30-60 |
| include_dpc_Bgen | ensemble | 2 | 5 | 64.4 [56.5-72.0] | 89.9 [85.6-93.8] | 64.9 | 39-100 |
| include_dpc_Bgen | ensemble | 2 | 10 | 54.0 [45.7-62.2] | 74.6 [66.5-82.1] | 53.6 | 30-80 |
| include_dpc_Bgen | ensemble | 2 | 20 | 44.5 [36.2-52.9] | 64.4 [55.4-73.1] | 44.5 | 30-60 |
| include_dpc_C | ensemble | 1 | 5 | 66.1 [58.4-73.6] | 90.8 [86.8-94.5] | 66.7 | 40-100 |
| include_dpc_C | ensemble | 1 | 10 | 55.9 [47.6-64.1] | 76.3 [68.5-83.6] | 56.0 | 30-80 |
| include_dpc_C | ensemble | 1 | 20 | 46.4 [38.0-54.9] | 66.2 [57.2-74.8] | 46.2 | 30-60 |
| include_dpc_C | ensemble | 2 | 5 | 64.9 [57.0-72.5] | 88.5 [83.6-93.0] | 65.1 | 20-100 |
| include_dpc_C | ensemble | 2 | 10 | 54.9 [46.5-63.2] | 74.8 [66.7-82.4] | 54.8 | 30-80 |
| include_dpc_C | ensemble | 2 | 20 | 45.5 [37.0-54.0] | 65.2 [56.1-73.8] | 45.3 | 30-65 |
| include_dpc_C | ensemble | all | 5 | 66.2 [58.5-73.7] | 88.2 [82.8-93.0] | 66.6 | 40-100 |
| include_dpc_C | ensemble | all | 10 | 56.0 [47.6-64.2] | 76.8 [68.9-84.1] | 55.7 | 30-80 |
| include_dpc_C | ensemble | all | 20 | 46.5 [37.8-55.1] | 66.4 [57.5-74.9] | 46.7 | 30-65 |
| include_slgcn_A | ensemble | 1 | 5 | 56.9 [49.6-64.0] | 87.3 [81.8-92.2] | 56.5 | 20-100 |
| include_slgcn_A | ensemble | 1 | 10 | 42.3 [34.8-50.0] | 72.2 [64.6-79.6] | 40.9 | 20-70 |
| include_slgcn_A | ensemble | 1 | 20 | 30.2 [22.8-37.9] | 55.8 [47.1-64.5] | 30.1 | 15-45 |
| include_slgcn_A | ensemble | 2 | 5 | 55.3 [48.3-62.2] | 89.2 [84.4-93.4] | 55.1 | 20-80 |
| include_slgcn_A | ensemble | 2 | 10 | 39.5 [32.2-46.9] | 71.8 [64.2-79.1] | 38.8 | 20-60 |
| include_slgcn_A | ensemble | 2 | 20 | 27.0 [19.8-34.5] | 53.9 [45.3-62.3] | 26.9 | 15-40 |
| include_slgcn_B | ensemble | 1 | 5 | 65.2 [57.6-72.4] | 90.4 [86.0-94.4] | 65.4 | 40-100 |
| include_slgcn_B | ensemble | 1 | 10 | 53.6 [45.4-61.6] | 76.7 [68.9-84.0] | 52.7 | 30-80 |
| include_slgcn_B | ensemble | 1 | 20 | 42.6 [34.4-50.8] | 65.9 [57.0-74.3] | 42.3 | 25-60 |
| include_slgcn_B | ensemble | 2 | 5 | 64.8 [57.2-72.1] | 90.2 [85.4-94.4] | 64.9 | 40-100 |
| include_slgcn_B | ensemble | 2 | 10 | 53.5 [45.1-61.7] | 76.4 [68.8-83.5] | 52.9 | 30-80 |
| include_slgcn_B | ensemble | 2 | 20 | 43.8 [35.0-52.5] | 64.3 [55.4-72.8] | 43.5 | 25-60 |
| include_slgcn_C | ensemble | 1 | 5 | 63.2 [55.4-70.7] | 90.3 [85.9-94.2] | 62.4 | 20-100 |
| include_slgcn_C | ensemble | 1 | 10 | 52.3 [43.8-60.7] | 74.1 [66.3-81.5] | 52.2 | 30-80 |
| include_slgcn_C | ensemble | 1 | 20 | 43.3 [34.7-52.0] | 62.0 [52.8-70.8] | 43.2 | 25-60 |
| include_slgcn_C | ensemble | 2 | 5 | 66.0 [58.3-73.3] | 90.1 [85.1-94.5] | 65.2 | 40-100 |
| include_slgcn_C | ensemble | 2 | 10 | 55.0 [46.5-63.2] | 77.3 [69.8-84.3] | 54.9 | 30-80 |
| include_slgcn_C | ensemble | 2 | 20 | 45.5 [36.8-54.0] | 65.3 [56.4-73.9] | 45.1 | 30-60 |
| include_slgcn_C | ensemble | all | 5 | 67.1 [59.5-74.2] | 91.5 [87.0-95.5] | 67.1 | 40-100 |
| include_slgcn_C | ensemble | all | 10 | 56.0 [47.5-64.2] | 78.5 [71.4-85.1] | 55.8 | 30-80 |
| include_slgcn_C | ensemble | all | 20 | 46.8 [38.2-55.5] | 65.7 [56.6-74.3] | 46.5 | 30-65 |
| stgcn_scratch_A | ensemble | 1 | 5 | 31.0 [24.1-38.1] | 70.8 [63.9-77.4] | 31.0 | 0-60 |
| stgcn_scratch_A | ensemble | 1 | 10 | 19.8 [13.6-26.3] | 42.3 [34.0-50.7] | 19.7 | 0-40 |
| stgcn_scratch_A | ensemble | 1 | 20 | 13.0 [7.8-18.7] | 26.6 [18.7-34.8] | 13.1 | 5-25 |
| stgcn_scratch_A | ensemble | 2 | 5 | 38.3 [31.2-45.5] | 76.0 [69.1-82.5] | 38.6 | 20-60 |
| stgcn_scratch_A | ensemble | 2 | 10 | 24.8 [18.3-31.7] | 52.3 [43.8-60.9] | 24.6 | 10-40 |
| stgcn_scratch_A | ensemble | 2 | 20 | 15.8 [10.1-22.1] | 34.7 [26.4-43.1] | 15.6 | 5-25 |
| stgcn_scratch_B | ensemble | 1 | 5 | 58.2 [51.1-65.2] | 88.1 [82.3-93.1] | 59.2 | 20-100 |
| stgcn_scratch_B | ensemble | 1 | 10 | 43.4 [35.8-51.3] | 74.0 [66.6-80.9] | 42.6 | 20-70 |
| stgcn_scratch_B | ensemble | 1 | 20 | 31.8 [24.1-39.7] | 56.2 [47.7-64.9] | 31.7 | 20-45 |
| stgcn_scratch_B | ensemble | 2 | 5 | 59.5 [52.2-66.7] | 89.2 [84.5-93.5] | 60.3 | 20-100 |
| stgcn_scratch_B | ensemble | 2 | 10 | 45.8 [37.9-53.7] | 73.9 [66.2-81.2] | 44.7 | 20-70 |
| stgcn_scratch_B | ensemble | 2 | 20 | 34.4 [26.5-42.5] | 58.5 [49.7-67.1] | 34.1 | 20-50 |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 5 | 37.2-86.7 | 39.1-100.0 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 10 | 35.0-72.7 | 39.1-99.7 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 20 | 31.2-52.0 | 39.0-97.1 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 5 | 40.3-87.2 | 42.3-100.0 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 10 | 38.0-73.8 | 42.3-99.7 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 20 | 34.0-53.8 | 42.2-97.3 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 5 | 25.5-84.6 | 26.9-100.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 10 | 24.0-68.6 | 26.9-99.6 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 20 | 21.2-45.5 | 26.8-96.4 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 5 | 31.6-85.2 | 33.7-100.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 10 | 29.1-69.8 | 33.7-99.7 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 20 | 25.1-47.3 | 33.5-96.6 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 5 | 16.1-83.0 | 17.2-100.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 10 | 14.8-65.3 | 17.2-99.6 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 20 | 12.6-40.0 | 17.1-95.9 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 5 | 17.7-83.8 | 18.6-100.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 10 | 16.7-66.9 | 18.6-99.6 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 20 | 14.8-42.4 | 18.6-96.3 |  |  |

## clean

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 5 | 68.7 [59.1-77.7] | 92.9 [88.2-96.7] | 68.2 | 40-100 |
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 10 | 57.2 [46.4-67.6] | 80.5 [71.4-88.8] | 57.5 | 37-77 |
| include_dpc_A | single runs (mean of 3 seeds) | 1 | 20 | 47.0 [36.0-58.1] | 68.4 [56.8-79.2] | 46.9 | 35-58 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 5 | 71.7 [62.0-80.8] | 94.2 [90.3-97.5] | 71.6 | 40-100 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 10 | 61.5 [50.3-72.1] | 82.0 [72.7-90.4] | 61.7 | 40-80 |
| include_dpc_A | single runs (mean of 3 seeds) | 2 | 20 | 52.4 [41.0-63.8] | 71.2 [59.7-82.1] | 52.5 | 40-65 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 5 | 71.4 [61.5-80.8] | 92.9 [87.7-97.0] | 71.1 | 40-100 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 10 | 61.5 [50.1-72.5] | 81.4 [72.3-89.8] | 61.8 | 40-83 |
| include_dpc_B | single runs (mean of 3 seeds) | 1 | 20 | 52.5 [40.5-64.2] | 71.1 [59.5-82.2] | 52.8 | 40-67 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 5 | 74.8 [65.1-83.8] | 93.6 [88.5-97.8] | 74.9 | 47-100 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 10 | 65.3 [54.7-75.8] | 84.1 [74.8-92.4] | 65.8 | 43-87 |
| include_dpc_B | single runs (mean of 3 seeds) | 2 | 20 | 55.7 [44.2-67.2] | 76.0 [65.0-86.4] | 55.9 | 42-70 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 5 | 75.6 [66.2-84.3] | 93.8 [88.8-98.0] | 75.7 | 47-100 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 10 | 66.1 [55.7-76.4] | 85.0 [76.1-92.9] | 66.5 | 47-87 |
| include_dpc_Bgen | single runs (mean of 3 seeds) | 2 | 20 | 56.2 [45.0-67.5] | 76.7 [65.9-86.7] | 56.3 | 43-70 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 5 | 77.0 [68.0-85.4] | 93.9 [88.7-98.2] | 77.4 | 47-100 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 10 | 67.5 [57.2-77.4] | 86.5 [77.8-94.1] | 67.6 | 47-87 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 20 | 57.2 [46.1-68.2] | 78.6 [68.4-88.1] | 57.2 | 43-70 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 5 | 80.0 [71.0-88.2] | 93.6 [87.8-98.4] | 80.5 | 53-100 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 10 | 72.0 [61.8-81.6] | 88.0 [79.2-95.6] | 72.3 | 50-90 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 20 | 62.7 [51.4-73.8] | 82.4 [72.5-91.4] | 62.8 | 50-77 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 5 | 79.5 [70.3-88.0] | 92.6 [85.9-98.0] | 79.5 | 53-100 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 10 | 71.6 [61.3-81.4] | 87.3 [78.3-95.1] | 72.0 | 50-90 |
| include_dpc_C | single runs (mean of 3 seeds) | all | 20 | 62.3 [50.7-73.6] | 82.0 [71.9-91.0] | 62.5 | 48-77 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 5 | 60.1 [51.3-68.7] | 89.1 [83.0-94.2] | 59.8 | 33-87 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 10 | 47.5 [38.1-57.0] | 73.2 [64.1-81.7] | 47.5 | 30-67 |
| include_slgcn_A | single runs (mean of 3 seeds) | 1 | 20 | 37.5 [28.1-47.4] | 58.2 [48.0-68.2] | 37.7 | 27-48 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 5 | 62.0 [52.7-70.8] | 90.6 [84.6-95.6] | 61.9 | 33-87 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 10 | 47.8 [37.7-57.9] | 76.8 [67.2-85.5] | 48.1 | 30-67 |
| include_slgcn_A | single runs (mean of 3 seeds) | 2 | 20 | 35.5 [25.0-46.7] | 61.8 [51.1-72.1] | 35.8 | 25-47 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 5 | 68.3 [59.2-76.8] | 92.6 [87.7-96.7] | 68.7 | 40-93 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 10 | 56.7 [46.7-66.4] | 80.0 [71.2-88.0] | 56.6 | 37-77 |
| include_slgcn_B | single runs (mean of 3 seeds) | 1 | 20 | 46.1 [35.8-56.4] | 68.2 [57.9-78.1] | 46.2 | 33-60 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 5 | 71.9 [62.8-80.3] | 93.7 [88.4-97.8] | 72.1 | 47-100 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 10 | 60.4 [49.9-70.6] | 83.7 [75.2-91.2] | 60.4 | 40-80 |
| include_slgcn_B | single runs (mean of 3 seeds) | 2 | 20 | 49.7 [38.4-61.1] | 72.2 [61.8-81.8] | 49.6 | 37-62 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 77.6 [68.1-86.2] | 94.6 [90.2-98.2] | 77.8 | 53-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 69.2 [58.5-79.1] | 85.7 [76.5-93.8] | 69.2 | 50-90 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 60.1 [48.7-71.1] | 79.0 [68.4-88.7] | 60.0 | 47-73 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 79.9 [71.3-87.7] | 95.7 [90.4-99.4] | 79.8 | 53-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 70.6 [60.4-80.2] | 89.3 [81.5-95.8] | 70.5 | 50-90 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 61.0 [49.4-72.2] | 81.0 [70.9-90.1] | 60.9 | 48-73 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 5 | 80.6 [71.6-88.6] | 95.0 [89.4-99.0] | 80.6 | 53-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 10 | 72.4 [62.0-82.1] | 88.7 [80.3-95.8] | 72.3 | 50-90 |
| include_slgcn_C | single runs (mean of 3 seeds) | all | 20 | 63.6 [51.9-74.9] | 82.3 [72.1-91.5] | 63.4 | 50-77 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 5 | 31.6 [22.6-41.4] | 69.4 [61.4-77.2] | 31.7 | 13-53 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 10 | 21.6 [13.1-31.0] | 41.4 [31.1-52.1] | 21.8 | 10-33 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 1 | 20 | 15.4 [8.0-24.0] | 28.3 [18.1-39.3] | 15.6 | 8-22 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 5 | 37.2 [28.0-46.8] | 76.3 [68.7-83.2] | 37.6 | 20-60 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 10 | 25.2 [16.6-34.6] | 49.3 [38.6-60.1] | 25.6 | 10-40 |
| stgcn_scratch_A | single runs (mean of 3 seeds) | 2 | 20 | 17.0 [9.2-25.8] | 34.3 [24.0-45.1] | 17.0 | 8-25 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 5 | 60.5 [51.9-68.9] | 89.7 [83.0-95.2] | 61.2 | 33-87 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 10 | 45.3 [36.0-54.9] | 76.9 [68.2-84.8] | 45.5 | 27-63 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 1 | 20 | 32.9 [23.5-43.1] | 59.3 [49.2-69.1] | 33.0 | 22-43 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 5 | 65.4 [55.9-74.4] | 92.3 [86.9-96.7] | 66.0 | 40-93 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 10 | 52.6 [41.8-63.2] | 78.9 [69.8-86.9] | 52.5 | 30-73 |
| stgcn_scratch_B | single runs (mean of 3 seeds) | 2 | 20 | 41.8 [30.8-53.1] | 64.2 [53.0-74.9] | 41.6 | 28-55 |
| include_dpc+include_slgcn_A | ensemble | 1 | 5 | 72.0 [62.4-81.1] | 93.8 [88.5-98.1] | 71.9 | 40-100 |
| include_dpc+include_slgcn_A | ensemble | 1 | 10 | 60.2 [49.4-71.0] | 83.8 [74.2-92.4] | 60.6 | 40-80 |
| include_dpc+include_slgcn_A | ensemble | 1 | 20 | 48.1 [36.3-60.3] | 74.2 [62.9-84.7] | 48.0 | 35-60 |
| include_dpc+include_slgcn_A | ensemble | 2 | 5 | 72.7 [63.5-81.4] | 96.2 [93.3-98.6] | 72.0 | 40-100 |
| include_dpc+include_slgcn_A | ensemble | 2 | 10 | 60.7 [49.8-71.4] | 84.7 [75.8-92.6] | 61.1 | 40-80 |
| include_dpc+include_slgcn_A | ensemble | 2 | 20 | 49.0 [37.0-61.1] | 74.3 [62.9-85.0] | 49.5 | 35-65 |
| include_dpc+include_slgcn_B | ensemble | 1 | 5 | 78.2 [69.0-86.6] | 95.4 [90.5-98.9] | 78.6 | 40-100 |
| include_dpc+include_slgcn_B | ensemble | 1 | 10 | 68.9 [58.2-79.1] | 87.4 [78.7-94.9] | 69.2 | 50-90 |
| include_dpc+include_slgcn_B | ensemble | 1 | 20 | 59.1 [47.0-71.0] | 80.0 [69.1-90.0] | 59.1 | 45-75 |
| include_dpc+include_slgcn_B | ensemble | 2 | 5 | 77.4 [67.4-86.7] | 93.8 [88.5-98.0] | 77.4 | 40-100 |
| include_dpc+include_slgcn_B | ensemble | 2 | 10 | 70.1 [58.9-80.9] | 84.4 [74.8-93.0] | 70.5 | 50-90 |
| include_dpc+include_slgcn_B | ensemble | 2 | 20 | 62.7 [50.5-74.7] | 78.1 [66.6-88.7] | 62.5 | 45-80 |
| include_dpc+include_slgcn_C | ensemble | 1 | 5 | 82.3 [73.5-90.2] | 95.8 [91.4-99.3] | 83.0 | 60-100 |
| include_dpc+include_slgcn_C | ensemble | 1 | 10 | 74.9 [64.9-84.4] | 89.3 [81.0-96.4] | 75.1 | 50-90 |
| include_dpc+include_slgcn_C | ensemble | 1 | 20 | 66.1 [54.6-77.3] | 84.8 [74.8-93.5] | 66.0 | 50-80 |
| include_dpc+include_slgcn_C | ensemble | 2 | 5 | 81.9 [73.1-89.8] | 94.4 [88.6-99.2] | 82.6 | 60-100 |
| include_dpc+include_slgcn_C | ensemble | 2 | 10 | 74.3 [64.1-83.9] | 89.4 [80.9-96.5] | 74.3 | 50-90 |
| include_dpc+include_slgcn_C | ensemble | 2 | 20 | 65.5 [53.6-76.9] | 84.4 [74.6-92.9] | 65.4 | 50-80 |
| include_dpc+include_slgcn_C | ensemble | all | 5 | 81.9 [72.8-90.2] | 93.2 [86.6-98.7] | 82.0 | 60-100 |
| include_dpc+include_slgcn_C | ensemble | all | 10 | 75.2 [64.8-85.0] | 88.6 [79.7-96.1] | 74.9 | 50-90 |
| include_dpc+include_slgcn_C | ensemble | all | 20 | 67.7 [56.0-78.9] | 83.3 [73.4-92.3] | 67.5 | 55-80 |
| include_dpc_A | ensemble | 1 | 5 | 70.0 [59.5-80.0] | 93.1 [87.8-97.4] | 69.7 | 40-100 |
| include_dpc_A | ensemble | 1 | 10 | 60.2 [48.3-72.0] | 79.9 [69.9-88.9] | 60.6 | 40-80 |
| include_dpc_A | ensemble | 1 | 20 | 51.9 [39.3-64.8] | 69.4 [56.8-81.2] | 51.8 | 35-65 |
| include_dpc_A | ensemble | 2 | 5 | 72.4 [62.1-82.0] | 94.2 [90.4-97.5] | 71.6 | 40-100 |
| include_dpc_A | ensemble | 2 | 10 | 63.0 [51.4-74.1] | 81.5 [71.2-90.6] | 63.2 | 40-90 |
| include_dpc_A | ensemble | 2 | 20 | 53.9 [41.4-66.3] | 73.2 [61.2-84.5] | 54.2 | 40-70 |
| include_dpc_B | ensemble | 1 | 5 | 71.3 [61.1-81.1] | 93.9 [88.8-97.8] | 71.0 | 40-100 |
| include_dpc_B | ensemble | 1 | 10 | 61.5 [49.8-72.9] | 81.2 [71.6-90.0] | 61.8 | 40-80 |
| include_dpc_B | ensemble | 1 | 20 | 52.8 [40.5-65.2] | 70.5 [58.1-82.3] | 53.1 | 40-70 |
| include_dpc_B | ensemble | 2 | 5 | 74.7 [64.6-84.3] | 93.1 [87.7-97.5] | 74.3 | 40-100 |
| include_dpc_B | ensemble | 2 | 10 | 66.1 [54.7-77.2] | 83.3 [73.4-92.1] | 66.3 | 40-90 |
| include_dpc_B | ensemble | 2 | 20 | 57.4 [45.1-69.6] | 75.3 [63.6-86.4] | 57.4 | 40-75 |
| include_dpc_Bgen | ensemble | 2 | 5 | 76.2 [66.5-85.2] | 94.0 [89.0-98.1] | 76.5 | 40-100 |
| include_dpc_Bgen | ensemble | 2 | 10 | 67.0 [56.1-77.5] | 85.1 [75.5-93.6] | 67.3 | 40-90 |
| include_dpc_Bgen | ensemble | 2 | 20 | 56.7 [44.8-68.6] | 78.1 [67.3-88.1] | 56.7 | 40-75 |
| include_dpc_C | ensemble | 1 | 5 | 80.6 [71.5-89.0] | 94.8 [90.1-98.6] | 81.1 | 60-100 |
| include_dpc_C | ensemble | 1 | 10 | 73.2 [62.8-82.9] | 87.7 [78.7-95.4] | 73.6 | 50-90 |
| include_dpc_C | ensemble | 1 | 20 | 63.9 [52.6-74.9] | 82.8 [72.3-92.2] | 64.1 | 50-80 |
| include_dpc_C | ensemble | 2 | 5 | 80.5 [71.3-88.9] | 93.1 [86.8-98.3] | 80.8 | 60-100 |
| include_dpc_C | ensemble | 2 | 10 | 73.0 [62.6-82.9] | 87.9 [78.9-95.6] | 73.2 | 50-90 |
| include_dpc_C | ensemble | 2 | 20 | 64.2 [52.4-75.7] | 82.9 [72.7-92.2] | 64.1 | 50-75 |
| include_dpc_C | ensemble | all | 5 | 79.9 [70.5-88.3] | 92.1 [85.1-98.1] | 80.0 | 60-100 |
| include_dpc_C | ensemble | all | 10 | 71.8 [61.2-81.7] | 88.0 [79.0-95.7] | 72.1 | 50-90 |
| include_dpc_C | ensemble | all | 20 | 62.8 [50.6-74.5] | 82.2 [72.1-91.3] | 63.0 | 50-75 |
| include_slgcn_A | ensemble | 1 | 5 | 67.3 [57.1-77.0] | 92.7 [86.6-97.4] | 67.2 | 40-100 |
| include_slgcn_A | ensemble | 1 | 10 | 54.9 [43.5-66.4] | 80.2 [70.4-89.0] | 55.2 | 30-80 |
| include_slgcn_A | ensemble | 1 | 20 | 44.2 [32.4-56.5] | 66.2 [54.0-78.0] | 44.4 | 30-60 |
| include_slgcn_A | ensemble | 2 | 5 | 64.1 [54.6-73.2] | 94.0 [88.8-97.8] | 63.8 | 40-100 |
| include_slgcn_A | ensemble | 2 | 10 | 48.9 [38.0-59.9] | 80.4 [70.8-88.9] | 49.2 | 30-70 |
| include_slgcn_A | ensemble | 2 | 20 | 36.9 [25.2-49.3] | 62.7 [51.1-73.8] | 37.1 | 25-50 |
| include_slgcn_B | ensemble | 1 | 5 | 74.8 [65.0-83.7] | 94.7 [90.4-98.3] | 75.1 | 40-100 |
| include_slgcn_B | ensemble | 1 | 10 | 64.7 [53.5-75.5] | 84.8 [75.2-93.1] | 64.5 | 40-90 |
| include_slgcn_B | ensemble | 1 | 20 | 54.8 [42.3-67.0] | 76.2 [64.9-86.4] | 54.8 | 40-70 |
| include_slgcn_B | ensemble | 2 | 5 | 74.8 [65.6-83.1] | 95.4 [90.2-99.1] | 74.6 | 40-100 |
| include_slgcn_B | ensemble | 2 | 10 | 63.2 [51.9-74.0] | 87.1 [78.8-94.1] | 63.4 | 40-90 |
| include_slgcn_B | ensemble | 2 | 20 | 53.2 [40.3-65.9] | 74.9 [64.0-84.9] | 53.2 | 40-65 |
| include_slgcn_C | ensemble | 1 | 5 | 77.7 [67.8-86.8] | 95.1 [90.8-98.4] | 77.9 | 40-100 |
| include_slgcn_C | ensemble | 1 | 10 | 69.9 [58.7-80.4] | 85.2 [75.8-93.6] | 70.1 | 50-90 |
| include_slgcn_C | ensemble | 1 | 20 | 61.7 [49.9-73.4] | 78.4 [67.2-88.8] | 61.8 | 50-75 |
| include_slgcn_C | ensemble | 2 | 5 | 80.8 [72.4-88.4] | 95.9 [90.5-99.5] | 80.8 | 60-100 |
| include_slgcn_C | ensemble | 2 | 10 | 71.2 [61.2-80.7] | 90.3 [82.7-96.6] | 71.1 | 50-90 |
| include_slgcn_C | ensemble | 2 | 20 | 60.5 [49.0-71.8] | 83.0 [72.9-92.0] | 60.4 | 45-75 |
| include_slgcn_C | ensemble | all | 5 | 81.2 [72.2-89.3] | 95.1 [89.4-99.2] | 81.1 | 60-100 |
| include_slgcn_C | ensemble | all | 10 | 73.6 [63.1-83.5] | 88.8 [80.4-96.0] | 73.4 | 50-90 |
| include_slgcn_C | ensemble | all | 20 | 65.7 [53.7-77.3] | 82.5 [72.3-91.6] | 65.3 | 50-80 |
| stgcn_scratch_A | ensemble | 1 | 5 | 33.3 [23.3-43.8] | 71.7 [61.9-80.8] | 33.8 | 20-60 |
| stgcn_scratch_A | ensemble | 1 | 10 | 22.2 [13.1-32.3] | 44.2 [32.6-56.3] | 22.6 | 10-40 |
| stgcn_scratch_A | ensemble | 1 | 20 | 15.2 [7.3-24.2] | 29.3 [17.9-41.7] | 15.3 | 5-25 |
| stgcn_scratch_A | ensemble | 2 | 5 | 40.0 [30.2-50.3] | 79.5 [70.9-87.3] | 40.4 | 20-80 |
| stgcn_scratch_A | ensemble | 2 | 10 | 26.3 [17.0-36.6] | 53.8 [42.2-65.6] | 26.8 | 10-50 |
| stgcn_scratch_A | ensemble | 2 | 20 | 17.2 [8.8-26.9] | 36.5 [24.9-48.6] | 17.1 | 10-25 |
| stgcn_scratch_B | ensemble | 1 | 5 | 63.5 [53.7-73.0] | 92.5 [85.9-97.6] | 64.5 | 20-100 |
| stgcn_scratch_B | ensemble | 1 | 10 | 49.0 [37.7-60.6] | 79.3 [69.9-87.8] | 49.5 | 30-70 |
| stgcn_scratch_B | ensemble | 1 | 20 | 38.6 [26.5-51.3] | 60.4 [48.4-72.2] | 38.6 | 25-50 |
| stgcn_scratch_B | ensemble | 2 | 5 | 68.6 [58.5-78.1] | 92.8 [86.7-97.6] | 69.0 | 40-100 |
| stgcn_scratch_B | ensemble | 2 | 10 | 56.4 [44.8-67.8] | 81.5 [71.8-90.1] | 56.6 | 30-80 |
| stgcn_scratch_B | ensemble | 2 | 20 | 46.2 [34.1-58.8] | 66.9 [54.8-78.5] | 46.1 | 30-60 |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 5 | 51.2-90.3 | 52.8-100.0 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 10 | 49.4-79.8 | 52.8-99.9 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 1 | 20 | 46.0-63.3 | 52.7-98.6 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 5 | 56.9-91.6 | 58.3-100.0 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 10 | 55.1-82.3 | 58.3-99.9 |  |  |
| M3 include_dpc | bounds from top-5 lists (3 seeds) | 2 | 20 | 51.8-67.8 | 58.3-99.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 5 | 32.1-85.2 | 33.3-100.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 10 | 30.7-70.1 | 33.3-99.6 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 1 | 20 | 28.3-48.7 | 33.3-96.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 5 | 41.0-86.4 | 43.1-100.0 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 10 | 38.7-72.3 | 43.0-99.7 |  |  |
| M3 include_slgcn | bounds from top-5 lists (3 seeds) | 2 | 20 | 34.7-51.8 | 43.0-97.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 5 | 16.1-86.5 | 16.7-100.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 10 | 15.4-72.0 | 16.7-99.7 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 1 | 20 | 14.2-49.9 | 16.7-97.5 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 5 | 20.8-84.7 | 21.5-100.0 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 10 | 20.0-68.7 | 21.5-99.7 |  |  |
| M3 stgcn_scratch | bounds from top-5 lists (3 seeds) | 2 | 20 | 18.7-45.2 | 21.5-97.0 |  |  |
