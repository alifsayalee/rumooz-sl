# Greedy vs word-order model (alpha 0.2, beta 1.0, beam 8, top 20 per step)

Cells: WER % / exactly right %. 'beam a0' = the same beam search without the word-order model.

| model | test | n | greedy | beam a0 | fused | greedy = stored hyp | note |
|---|---|---|---|---|---|---|---|
| B1_R1_seed0 | stitched A | 300 | 9.3 / 58.0 | 8.6 / 60.0 | 5.3 / 73.7 | - | 0 longer than 600 frames left out |
| B1_R1_seed0 | stitched B | 300 | 59.3 / 7.0 | 58.7 / 7.3 | 75.7 / 1.7 | - | 0 longer than 600 frames left out |
| B1_R1_seed0 | test2 | 102 | 2.9 / 93.1 | 2.6 / 94.1 | 3.4 / 91.2 | 102/102 |  |
| B1_R1_seed0 | test1 | 143 | 57.0 / 0.0 | 56.4 / 0.0 | 54.1 / 0.0 | 143/143 |  |
| B1_R1_seed0 | test5 | 300 | 16.3 / 83.7 | 16.3 / 83.7 | 27.3 / 72.7 | 300/300 |  |
| B1_R1_seed0 | test6 | 300 | 87.4 / 0.0 | 86.6 / 0.3 | 87.3 / 0.0 | - | set R1 |
| B0_seed0 | stitched A | 300 | 10.6 / 52.7 | 9.6 / 56.0 | 5.9 / 71.0 | - | 0 longer than 600 frames left out |
| B0_seed0 | stitched B | 300 | 66.1 / 3.3 | 64.6 / 4.3 | 79.7 / 0.3 | - | 0 longer than 600 frames left out |
| B0_seed0 | test2 | 130 | 92.2 / 0.0 | 92.0 / 0.0 | 90.5 / 0.0 | 130/130 | arm B0: its 'cslr' rows of the test-2 clips of all 14 sentences |
| B0_seed0 | test5 | 300 | 34.7 / 65.3 | 34.3 / 65.7 | 44.3 / 55.7 | 299/300 |  |
| B0_seed0 | test6 | 300 | 96.4 / 0.0 | 96.4 / 0.0 | 96.5 / 0.0 | - | set ALL (arm B0) |

Time per clip (CPU, ms): beam_a0 mean 8, median 6, max 39; fused mean 13, median 11, max 65; forward mean 14, median 12, max 81
