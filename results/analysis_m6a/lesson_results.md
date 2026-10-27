# Lesson-of-k accuracy

Accuracy (%) when the model only chooses among the k words of a random lesson drawn from the evaluated word set. Exact expectation over lessons, [95% bootstrap CI over test words]; MC = mean of 1000 random lessons (check); p5-p95 = spread of single lessons. M3 rows are bounds (only top-5 lists were saved). Chance: 1/k for top-1, 3/k for top-3.

## all

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 5 | 68.2 [61.6-74.6] | 90.9 [87.4-94.2] | 67.0 | 33-93 |
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 10 | 58.3 [50.8-65.6] | 78.5 [72.4-84.2] | 58.8 | 37-80 |
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 20 | 50.1 [42.2-58.1] | 67.0 [59.5-74.2] | 50.0 | 37-65 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 5 | 69.9 [63.2-76.4] | 90.9 [87.0-94.3] | 69.0 | 40-100 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 10 | 60.3 [52.8-67.8] | 79.7 [73.3-85.7] | 60.9 | 37-83 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 20 | 51.7 [43.5-59.8] | 70.3 [62.8-77.4] | 51.3 | 37-67 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 5 | 68.4 [61.5-75.0] | 90.9 [87.1-94.3] | 67.3 | 33-94 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 10 | 59.1 [51.5-66.7] | 77.7 [71.1-83.7] | 59.6 | 37-80 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 20 | 51.4 [43.5-59.4] | 67.3 [59.7-74.7] | 51.2 | 37-65 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 5 | 69.8 [62.8-76.4] | 90.5 [86.3-94.3] | 68.6 | 40-100 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 10 | 60.6 [52.7-68.2] | 79.3 [72.8-85.4] | 60.9 | 37-83 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 20 | 52.6 [44.4-60.8] | 69.1 [61.2-76.6] | 52.4 | 38-67 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 71.1 [64.3-77.6] | 91.8 [87.7-95.4] | 70.2 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 61.0 [53.3-68.6] | 81.5 [75.0-87.5] | 61.1 | 37-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 52.0 [43.7-60.3] | 71.1 [63.4-78.4] | 52.1 | 37-68 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 70.3 [63.1-77.1] | 91.8 [87.5-95.4] | 68.5 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 60.7 [52.5-68.6] | 80.2 [73.4-86.4] | 60.7 | 37-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 52.8 [44.2-61.3] | 69.2 [60.9-76.9] | 52.7 | 37-68 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 5 | 31.9 [26.0-38.0] | 71.6 [65.7-77.3] | 31.9 | 13-53 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 10 | 20.4 [15.1-26.1] | 43.4 [36.4-50.4] | 20.8 | 10-37 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 20 | 13.7 [9.2-18.7] | 27.2 [20.6-34.1] | 13.7 | 7-22 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 5 | 35.3 [29.1-41.8] | 74.5 [68.4-80.1] | 35.9 | 13-60 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 10 | 23.3 [17.4-29.5] | 47.6 [40.3-54.8] | 23.7 | 10-40 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 20 | 16.0 [10.8-21.8] | 30.7 [23.7-38.0] | 16.2 | 7-25 |

## full

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 5 | 70.8 [64.3-77.1] | 92.3 [88.8-95.3] | 71.4 | 40-100 |
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 10 | 60.7 [53.1-68.2] | 81.4 [75.7-86.8] | 59.8 | 40-80 |
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 20 | 52.3 [44.1-60.4] | 69.7 [62.3-76.9] | 52.2 | 37-67 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 5 | 72.7 [66.1-79.0] | 92.6 [89.1-95.8] | 73.1 | 46-100 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 10 | 62.8 [55.1-70.2] | 82.8 [76.8-88.5] | 61.7 | 40-83 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 20 | 53.6 [45.1-61.9] | 73.4 [66.1-80.4] | 53.6 | 38-68 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 5 | 71.1 [64.3-77.6] | 92.8 [89.3-95.8] | 71.2 | 40-100 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 10 | 61.7 [53.9-69.3] | 80.6 [74.4-86.3] | 60.6 | 40-80 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 20 | 53.9 [45.6-62.1] | 70.0 [62.3-77.3] | 53.8 | 40-68 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 5 | 72.5 [65.6-79.1] | 92.5 [88.7-95.9] | 72.7 | 40-100 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 10 | 63.1 [55.1-70.9] | 82.2 [75.9-88.1] | 61.9 | 40-83 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 20 | 54.9 [46.4-63.4] | 71.8 [63.8-79.3] | 54.5 | 38-68 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 73.5 [66.7-79.9] | 93.2 [89.3-96.5] | 74.0 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 63.5 [55.7-71.1] | 83.7 [77.2-89.5] | 62.4 | 40-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 54.3 [45.7-62.7] | 73.9 [66.2-81.2] | 54.1 | 40-70 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 72.9 [65.8-79.6] | 93.2 [89.2-96.6] | 73.4 | 40-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 63.3 [55.1-71.3] | 82.9 [76.2-88.9] | 62.3 | 40-83 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 55.0 [46.1-63.7] | 72.2 [64.0-79.9] | 54.6 | 38-72 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 5 | 32.5 [26.4-39.1] | 72.3 [66.3-78.1] | 32.7 | 13-53 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 10 | 21.1 [15.5-27.2] | 44.0 [36.7-51.4] | 21.0 | 10-33 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 20 | 14.3 [9.5-19.6] | 28.0 [21.2-35.3] | 14.1 | 7-22 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 5 | 36.4 [29.8-43.2] | 75.3 [69.1-81.1] | 36.4 | 13-60 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 10 | 24.3 [18.1-31.0] | 48.6 [41.2-56.2] | 24.3 | 10-40 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 20 | 17.0 [11.4-23.1] | 31.8 [24.4-39.5] | 16.8 | 8-25 |

## clean

| predictor | kind | shots | k | top-1 [CI] | top-3 [CI] | MC top-1 | lesson p5-p95 top-1 |
|---|---|---|---|---|---|---|---|
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 5 | 85.4 [78.5-91.6] | 97.3 [93.9-99.5] | 85.2 | 60-100 |
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 10 | 78.7 [70.0-86.8] | 92.2 [86.6-96.8] | 78.4 | 60-93 |
| asl_stgcn | single runs (mean of 3 seeds) | 1 | 20 | 72.0 [61.9-81.8] | 85.9 [78.1-92.9] | 72.0 | 60-83 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 5 | 85.8 [78.6-92.2] | 96.9 [92.8-99.7] | 85.4 | 60-100 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 10 | 78.8 [69.9-87.1] | 93.0 [86.6-98.1] | 78.7 | 60-97 |
| asl_stgcn | single runs (mean of 3 seeds) | 2 | 20 | 71.1 [60.7-81.4] | 87.6 [79.8-94.4] | 71.2 | 60-82 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 5 | 86.3 [79.3-92.7] | 97.5 [94.5-99.6] | 86.2 | 60-100 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 10 | 80.5 [71.6-88.9] | 92.4 [86.8-97.0] | 80.2 | 63-97 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 1 | 20 | 75.6 [65.3-85.3] | 85.7 [77.6-93.0] | 75.5 | 65-87 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 5 | 86.9 [79.7-93.3] | 97.6 [94.5-99.7] | 86.9 | 60-100 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 10 | 80.9 [71.8-89.4] | 93.1 [87.3-97.8] | 80.6 | 63-97 |
| asl_stgcn_B | single runs (mean of 3 seeds) | 2 | 20 | 75.2 [64.8-85.1] | 87.0 [78.8-94.4] | 75.2 | 63-87 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 5 | 88.4 [82.0-93.9] | 98.8 [96.8-99.9] | 88.1 | 60-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 10 | 81.6 [73.0-89.4] | 95.4 [90.5-98.9] | 81.7 | 63-97 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 1 | 20 | 74.6 [64.0-84.6] | 89.5 [82.4-95.4] | 74.4 | 62-87 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 5 | 88.2 [81.1-94.4] | 97.8 [94.1-99.9] | 87.4 | 60-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 10 | 82.2 [73.0-90.7] | 94.4 [88.7-98.7] | 81.9 | 63-100 |
| asl_stgcn_C | single runs (mean of 3 seeds) | 2 | 20 | 76.6 [65.7-86.7] | 88.1 [79.7-95.4] | 76.4 | 65-88 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 5 | 32.8 [23.5-42.6] | 73.3 [65.2-80.9] | 33.5 | 13-53 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 10 | 22.1 [13.3-31.7] | 43.4 [32.9-54.2] | 22.2 | 10-37 |
| stgcn_scratch | single runs (mean of 3 seeds) | 1 | 20 | 16.2 [8.4-25.1] | 28.2 [17.7-39.3] | 16.4 | 10-23 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 5 | 38.9 [29.1-49.0] | 77.2 [69.6-84.3] | 39.6 | 20-67 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 10 | 27.8 [18.2-38.1] | 50.0 [39.3-60.7] | 28.1 | 13-43 |
| stgcn_scratch | single runs (mean of 3 seeds) | 2 | 20 | 21.4 [12.4-31.4] | 34.4 [23.5-45.8] | 21.6 | 13-30 |
