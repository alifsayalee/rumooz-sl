# Lesson-of-k accuracy

Accuracy (%) when the model only chooses among the k words of a random lesson drawn from the evaluated word set. Exact expectation over lessons, [95% bootstrap CI over test words]; MC = mean of 1000 random lessons (check); p5-p95 = spread of single lessons. M3 rows are bounds (only top-5 lists were saved). Chance: 1/k for top-1, 3/k for top-3.

## all

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 71.1 [64.3-77.6] | 91.8 [87.7-95.4] | 70.2 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 61.0 [53.3-68.6] | 81.5 [75.0-87.5] | 61.1 | 37-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 52.0 [43.7-60.3] | 71.1 [63.4-78.4] | 52.1 | 37-68 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 70.3 [63.1-77.1] | 91.8 [87.5-95.4] | 68.5 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 60.7 [52.5-68.6] | 80.2 [73.4-86.4] | 60.7 | 37-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 52.8 [44.2-61.3] | 69.2 [60.9-76.9] | 52.7 | 37-68 |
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
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 72.3 [65.2-79.1] | 92.2 [88.4-95.6] | 71.7 | 40-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 64.1 [56.0-71.9] | 80.7 [74.2-86.9] | 64.2 | 40-90 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 57.3 [48.8-65.7] | 71.2 [63.0-79.0] | 57.1 | 43-72 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 72.7 [65.8-79.2] | 93.0 [89.2-96.4] | 71.9 | 40-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 63.6 [55.5-71.4] | 82.1 [75.7-88.0] | 63.9 | 40-90 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 56.2 [47.5-64.7] | 71.5 [63.5-79.2] | 56.2 | 40-72 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 73.8 [66.9-80.4] | 91.6 [87.7-95.1] | 73.1 | 40-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 66.1 [58.3-73.6] | 81.6 [75.0-87.7] | 65.7 | 43-87 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 59.1 [50.9-67.4] | 73.7 [66.0-81.1] | 58.9 | 45-73 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 73.2 [66.3-79.9] | 93.8 [90.9-96.4] | 72.5 | 40-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 64.6 [56.5-72.4] | 82.1 [75.7-88.1] | 64.6 | 40-90 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 57.5 [48.8-66.0] | 72.2 [64.4-79.7] | 57.2 | 42-73 |

## full

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 73.5 [66.7-79.9] | 93.2 [89.3-96.5] | 74.0 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 63.5 [55.7-71.1] | 83.7 [77.2-89.5] | 62.4 | 40-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 54.3 [45.7-62.7] | 73.9 [66.2-81.2] | 54.1 | 40-70 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 72.9 [65.8-79.6] | 93.2 [89.2-96.6] | 73.4 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 63.3 [55.1-71.3] | 82.9 [76.2-88.9] | 62.3 | 40-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 55.0 [46.1-63.7] | 72.2 [64.0-79.9] | 54.6 | 38-72 |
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
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 74.2 [67.0-81.0] | 93.3 [89.6-96.4] | 74.6 | 40-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 66.0 [57.7-74.0] | 82.5 [76.1-88.4] | 65.1 | 40-90 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 59.3 [50.5-67.9] | 72.9 [64.5-80.8] | 59.1 | 43-73 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 74.4 [67.4-81.1] | 93.8 [89.9-97.1] | 74.7 | 40-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 65.4 [57.1-73.4] | 84.0 [77.7-89.7] | 64.3 | 40-90 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 58.1 [49.1-66.9] | 73.2 [65.0-80.9] | 57.8 | 42-73 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 75.5 [68.4-82.1] | 92.2 [88.1-95.8] | 76.0 | 47-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 67.8 [59.8-75.4] | 83.3 [76.7-89.2] | 66.7 | 43-90 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 60.7 [52.0-69.1] | 75.6 [67.8-83.0] | 60.5 | 45-75 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 74.8 [67.7-81.5] | 94.2 [91.2-96.8] | 75.0 | 40-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 66.4 [58.1-74.4] | 83.5 [76.9-89.5] | 65.3 | 40-90 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 59.4 [50.4-68.1] | 74.1 [66.1-81.6] | 59.2 | 43-75 |

## clean

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 88.4 [82.0-93.9] | 98.8 [96.8-99.9] | 88.1 | 60-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 81.6 [73.0-89.4] | 95.4 [90.5-98.9] | 81.7 | 63-97 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 74.6 [64.0-84.6] | 89.5 [82.4-95.4] | 74.4 | 62-87 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 88.2 [81.1-94.4] | 97.8 [94.1-99.9] | 87.4 | 60-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 82.2 [73.0-90.7] | 94.4 [88.7-98.7] | 81.9 | 63-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 76.6 [65.7-86.7] | 88.1 [79.7-95.4] | 76.4 | 65-88 |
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
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 89.7 [82.9-95.4] | 98.0 [95.1-99.9] | 89.6 | 60-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 84.5 [76.2-91.9] | 94.8 [88.8-99.3] | 84.9 | 70-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 78.5 [68.4-87.7] | 91.4 [83.8-97.6] | 78.5 | 67-90 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 89.2 [82.2-95.1] | 97.9 [94.6-99.9] | 88.7 | 60-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 83.7 [74.9-91.5] | 94.7 [88.5-99.3] | 84.1 | 67-100 |
| joint_noaug_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 77.6 [67.1-87.3] | 90.3 [82.6-96.8] | 77.6 | 65-90 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 88.9 [82.1-94.9] | 98.5 [96.8-99.8] | 89.0 | 67-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 83.8 [74.8-91.8] | 94.2 [89.4-98.2] | 83.7 | 67-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 79.0 [68.6-88.6] | 88.7 [80.8-95.6] | 78.8 | 67-90 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 89.0 [82.5-94.8] | 99.2 [98.0-99.9] | 89.0 | 60-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 83.0 [73.9-91.2] | 95.4 [90.9-98.7] | 83.4 | 63-100 |
| joint_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 77.4 [66.6-87.4] | 88.8 [80.9-95.7] | 77.0 | 63-90 |
