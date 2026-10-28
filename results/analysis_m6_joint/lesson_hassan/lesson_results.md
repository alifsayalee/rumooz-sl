# Lesson-of-k accuracy

Accuracy (%) when the model only chooses among the k words of a random lesson drawn from the evaluated word set. Exact expectation over lessons, [95% bootstrap CI over test words]; MC = mean of 1000 random lessons (check); p5-p95 = spread of single lessons. M3 rows are bounds (only top-5 lists were saved). Chance: 1/k for top-1, 3/k for top-3.

## all

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 60.4 [49.4-71.2] | 90.6 [83.3-96.4] | 60.3 | 33-87 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 47.2 [35.2-59.5] | 74.2 [63.3-84.2] | 47.0 | 27-70 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 37.2 [25.2-49.8] | 57.6 [44.3-70.6] | 37.6 | 27-50 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 62.6 [51.1-73.8] | 90.3 [82.9-96.2] | 61.8 | 33-93 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 50.9 [38.3-63.5] | 74.4 [63.0-85.1] | 51.0 | 30-73 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 41.0 [28.5-54.2] | 61.9 [48.0-75.3] | 41.3 | 28-55 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 5 | 52.3 [41.9-62.7] | 87.0 [79.4-93.7] | 52.7 | 27-80 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 10 | 37.1 [26.7-47.9] | 68.2 [56.7-79.2] | 37.0 | 20-53 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 20 | 25.3 [15.8-35.7] | 50.1 [37.6-62.8] | 25.4 | 17-33 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 5 | 49.1 [38.4-60.2] | 84.1 [75.4-91.7] | 49.5 | 20-80 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 10 | 34.5 [23.8-46.1] | 64.4 [52.5-76.0] | 34.6 | 20-53 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 20 | 23.2 [13.4-34.3] | 46.4 [33.5-59.9] | 23.2 | 15-32 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 55.6 [44.0-67.4] | 87.4 [80.3-93.5] | 55.6 | 27-87 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 44.1 [31.7-57.1] | 67.4 [55.2-79.1] | 44.4 | 23-63 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 36.3 [23.6-49.7] | 52.7 [39.3-66.2] | 36.4 | 25-48 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 57.9 [45.5-70.1] | 88.0 [81.4-93.8] | 58.2 | 20-93 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 48.0 [34.8-61.4] | 67.7 [55.0-79.7] | 48.2 | 27-70 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 40.7 [27.6-54.4] | 55.2 [41.0-69.5] | 41.0 | 28-53 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 60.4 [48.8-71.8] | 85.8 [77.9-92.8] | 60.1 | 27-93 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 48.9 [37.3-60.7] | 71.3 [58.8-83.4] | 48.6 | 23-73 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 36.8 [25.2-49.2] | 63.8 [50.3-76.8] | 37.2 | 23-53 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 61.6 [50.1-72.8] | 86.3 [77.2-94.1] | 61.1 | 33-93 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 49.5 [37.7-61.6] | 73.7 [61.3-85.2] | 49.3 | 27-73 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 37.4 [25.6-50.0] | 63.3 [49.8-76.4] | 37.7 | 25-50 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 68.2 [56.6-79.0] | 88.1 [80.2-94.9] | 67.4 | 40-93 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 59.2 [46.8-71.4] | 77.1 [65.8-87.4] | 59.3 | 37-80 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 51.0 [37.8-64.3] | 68.7 [55.9-80.7] | 51.3 | 38-63 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 70.8 [59.7-81.3] | 90.8 [83.5-96.9] | 69.6 | 40-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 60.8 [48.7-72.8] | 81.1 [70.1-90.7] | 61.0 | 37-83 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 51.4 [38.6-64.5] | 70.9 [58.0-83.0] | 51.8 | 38-65 |

## full

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 61.3 [50.4-71.7] | 91.3 [83.7-97.0] | 61.1 | 33-93 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 47.5 [35.3-59.7] | 76.2 [65.7-85.7] | 46.9 | 27-67 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 37.3 [24.9-49.9] | 58.3 [45.0-71.2] | 37.3 | 27-50 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 63.7 [52.1-74.6] | 90.9 [83.2-96.8] | 63.7 | 33-93 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 51.5 [38.7-64.1] | 76.2 [64.8-86.4] | 50.8 | 30-73 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 41.5 [28.3-54.9] | 62.7 [48.7-76.3] | 41.6 | 28-55 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 5 | 52.6 [41.9-63.4] | 86.8 [78.7-93.7] | 52.5 | 27-80 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 10 | 37.6 [26.9-48.7] | 68.4 [56.3-79.7] | 37.1 | 20-53 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 20 | 25.7 [16.0-36.4] | 50.7 [37.7-63.9] | 25.8 | 17-33 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 5 | 49.0 [37.9-60.1] | 84.0 [75.0-91.7] | 48.8 | 20-80 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 10 | 34.4 [23.3-46.2] | 64.2 [51.8-75.9] | 33.7 | 20-53 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 20 | 23.0 [12.8-34.6] | 46.5 [33.1-60.2] | 23.0 | 15-32 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 56.7 [44.4-68.8] | 87.3 [80.1-93.5] | 56.5 | 20-80 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 45.9 [32.8-59.2] | 67.5 [55.1-79.4] | 45.5 | 23-67 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 38.4 [25.2-52.0] | 54.3 [40.1-68.3] | 38.4 | 27-50 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 57.9 [45.3-70.5] | 88.3 [81.8-94.0] | 57.8 | 20-87 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 47.8 [34.3-61.5] | 67.9 [54.9-80.1] | 47.7 | 23-70 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 40.0 [26.6-53.9] | 55.7 [41.1-70.4] | 39.9 | 28-52 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 60.1 [48.2-71.5] | 85.5 [77.0-92.8] | 60.2 | 27-93 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 48.2 [36.4-60.0] | 71.5 [58.4-83.8] | 47.3 | 23-70 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 35.6 [23.7-48.1] | 63.9 [50.2-76.9] | 35.9 | 22-53 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 61.6 [49.7-73.0] | 85.9 [76.6-93.9] | 61.9 | 33-93 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 49.4 [37.3-61.5] | 73.8 [60.8-85.9] | 49.3 | 27-70 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 36.9 [25.0-49.5] | 63.8 [50.1-77.0] | 37.1 | 25-52 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 68.5 [56.9-79.4] | 88.7 [80.7-95.5] | 68.8 | 40-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 59.4 [46.8-71.8] | 77.6 [66.3-88.0] | 59.1 | 37-80 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 51.3 [37.7-65.0] | 68.9 [56.1-80.9] | 51.6 | 40-63 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 71.0 [59.8-81.4] | 90.7 [83.3-97.0] | 71.1 | 40-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 60.9 [48.4-72.8] | 81.4 [70.3-91.2] | 60.9 | 37-83 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 50.9 [37.7-63.9] | 71.7 [58.8-83.7] | 51.0 | 37-65 |

## clean

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 75.7 [61.9-88.4] | 98.3 [95.5-99.9] | 75.2 | 47-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 62.6 [44.0-80.4] | 90.2 [78.7-98.0] | 62.6 | 43-80 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 81.5 [67.9-93.5] | 98.7 [96.4-100.0] | 80.9 | 53-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 71.5 [53.0-88.4] | 92.4 [81.5-100.0] | 71.5 | 53-90 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 5 | 59.6 [44.8-73.7] | 91.6 [80.2-99.2] | 59.4 | 33-87 |
| include_dpc_C | single runs (mean of 3 seeds) | 1 | 10 | 42.1 [26.1-58.9] | 79.1 [62.8-92.6] | 42.0 | 27-57 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 5 | 51.5 [34.2-69.1] | 85.2 [71.7-96.1] | 51.6 | 20-80 |
| include_dpc_C | single runs (mean of 3 seeds) | 2 | 10 | 37.0 [18.5-57.0] | 67.1 [48.2-84.5] | 36.9 | 20-53 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 72.9 [57.8-86.6] | 97.4 [94.5-99.7] | 72.5 | 40-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 59.8 [40.9-78.1] | 87.3 [75.2-97.3] | 59.6 | 40-77 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 74.7 [60.3-87.7] | 98.1 [95.0-100.0] | 74.4 | 40-100 |
| include_slgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 60.0 [41.0-78.4] | 90.2 [77.9-99.1] | 60.1 | 40-80 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 82.7 [73.3-91.2] | 99.8 [99.6-100.0] | 82.3 | 53-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 68.9 [53.7-83.3] | 97.5 [94.3-99.8] | 68.8 | 50-90 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 84.7 [75.6-92.6] | 99.9 [99.8-100.0] | 84.2 | 53-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 70.8 [56.0-84.8] | 98.5 [95.8-100.0] | 70.7 | 50-90 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 92.1 [84.3-98.4] | 99.5 [98.6-100.0] | 91.9 | 73-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 86.7 [74.3-97.1] | 97.5 [93.5-100.0] | 86.7 | 77-97 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 93.5 [85.9-99.1] | 99.9 [99.9-100.0] | 93.3 | 80-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 88.2 [75.1-98.0] | 99.2 [97.7-100.0] | 88.3 | 77-97 |
