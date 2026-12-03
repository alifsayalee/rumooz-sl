# PSL sentence model, stage C: results (numbers only)

Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addendum 12. Written by scripts/psl_sent/c_score_runs.py from the saved run outputs only.

## All tests

| run | arm | set | seed | steps | test 1 avg content WER | test 1 avg new-word recall | test 1 avg exact | test 1 avg memorised | test 2 exact | test 2 content WER | test 5 right: all / without twins | test 6 WER | test 6 exact | test 4 WER |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1_ALL_seed0 | C1 | ALL | 0 | 27658 | n/a | n/a | n/a | n/a | 80.8% | 10.6% | 88.3% (265/300) / 88.6% (264/298) | 18.3% | 50.7% (152/300) | 59.0% |
| C1_R1_seed0 | C1 | R1 | 0 | 13829 | 112.1% | 1.9% | 0.0% | 0.5% | 80.4% | 11.9% | 37.7% (113/300) / 37.9% (113/298) | 16.8% | 52.7% (158/300) | 70.5% |
| C1_R1_seed1 | C1 | R1 | 1 | 13829 | 95.7% | 3.8% | 0.0% | 0.0% | 82.4% | 10.1% | 40.3% (121/300) / 40.6% (121/298) | 16.5% | 55.0% (165/300) | 64.1% |
| C1_R2_seed0 | C1 | R2 | 0 | 13829 | 86.6% | 5.0% | 0.0% | 0.0% | 81.5% | 9.8% | 39.7% (119/300) / 39.9% (119/298) | 20.3% | 48.0% (144/300) | 59.0% |
| C1_R3_seed0 | C1 | R3 | 0 | 13829 | 91.9% | 0.0% | 0.0% | 0.0% | 73.4% | 12.1% | 42.7% (128/300) / 42.6% (127/298) | 15.9% | 55.3% (166/300) | 66.7% |

Test 1 averages are plain averages over the held-out sentences (R3: without the disputed sentence 14). Test 5 without twins leaves out: dict/60-pakistan-places/3806-gulshan-e-iqbal#r2, dict/60-pakistan-places/3839-phuleli#r2.

## Test 1, R1: held-out sentences [7, 8, 12]

Per sentence: content WER / new-word recall / exact / memorised; shared words: S7: want; S8: none; S12: none.

| run | S7 | S8 | S12 | S7 shared-word recall | S8 shared-word recall | S12 shared-word recall |
|---|---|---|---|---|---|---|
| C1_R1_seed0 | 80.1% / 5.6% / 0.0% / 1.6% | 101.1% / 0.0% / 0.0% / 0.0% | 155.0% / 0.0% / 0.0% / 0.0% | 67.7% | n/a | n/a |
| C1_R1_seed1 | 71.5% / 11.3% / 0.0% / 0.0% | 100.5% / 0.0% / 0.0% / 0.0% | 115.0% / 0.0% / 0.0% / 0.0% | 75.8% | n/a | n/a |
| stage B: B0_seed0 | 87.1% / 31.5% / 0.0% / 0.0% | 100.0% / 0.0% / 0.0% / 0.0% | 105.0% / 0.0% / 0.0% / 0.0% |  |  |  |
| stage B: B0_seed1 | 87.1% / 37.1% / 0.0% / 0.0% | 100.0% / 0.0% / 0.0% / 0.0% | 100.0% / 0.0% / 0.0% / 0.0% |  |  |  |
| stage B: B1_R1_seed0 | 89.2% / 16.9% / 0.0% / 1.6% | 100.0% / 0.0% / 0.0% / 3.3% | 105.0% / 0.0% / 0.0% / 0.0% |  |  |  |
| stage B: B1_R1_seed1 | 94.1% / 12.1% / 0.0% / 1.6% | 100.0% / 0.0% / 0.0% / 52.5% | 145.0% / 0.0% / 0.0% / 0.0% |  |  |  |

## Test 1, R2: held-out sentences [1, 10, 15]

Per sentence: content WER / new-word recall / exact / memorised; shared words: S1: none; S10: i (me); S15: none.

| run | S1 | S10 | S15 | S1 shared-word recall | S10 shared-word recall | S15 shared-word recall |
|---|---|---|---|---|---|---|
| C1_R2_seed0 | 101.9% / 0.0% / 0.0% / 0.0% | 80.0% / 15.0% / 0.0% / 0.0% | 77.8% / 0.0% / 0.0% / 0.0% | n/a | 30.0% | n/a |
| stage B: B0_seed0 | 99.1% / 0.9% / 0.0% / 0.0% | 91.7% / 10.0% / 0.0% / 0.0% | 100.0% / 0.0% / 0.0% / 0.0% |  |  |  |
| stage B: B0_seed1 | 97.2% / 2.8% / 0.0% / 0.0% | 88.3% / 15.0% / 0.0% / 0.0% | 95.8% / 8.3% / 0.0% / 0.0% |  |  |  |
| stage B: B1_R2_seed0 | 103.8% / 0.0% / 0.0% / 7.5% | 91.7% / 12.5% / 0.0% / 0.0% | 113.9% / 0.0% / 0.0% / 22.2% |  |  |  |

## Test 1, R3: held-out sentences [4, 13, 14]

Per sentence: content WER / new-word recall / exact / memorised; shared words: S4: none; S13: drink, i (me); S14: none.

| run | S4 | S13 | S14 | S4 shared-word recall | S13 shared-word recall | S14 shared-word recall |
|---|---|---|---|---|---|---|
| C1_R3_seed0 | 119.0% / 0.0% / 0.0% / 0.0% | 64.8% / 0.0% / 0.0% / 0.0% | 104.2% / 0.0% / 0.0% / 0.0% | n/a | 70.5% | n/a |
| stage B: B0_seed0 | 110.3% / 0.0% / 0.0% / 0.0% | 97.7% / 0.0% / 0.0% / 0.0% | 100.0% / 4.2% / 0.0% / 0.0% |  |  |  |
| stage B: B0_seed1 | 110.3% / 0.0% / 0.0% / 0.0% | 97.7% / 0.0% / 0.0% / 0.0% | 100.0% / 2.1% / 0.0% / 0.0% |  |  |  |
| stage B: B1_R3_seed0 | 200.0% / 0.0% / 0.0% / 93.1% | 84.1% / 0.0% / 0.0% / 0.0% | 100.0% / 0.0% / 0.0% / 8.3% |  |  |  |

## Stage B on the same sets (from the baseline file)

| stage B run | test 1 avg content WER | test 1 avg new-word recall | test 2 exact | test 2 content WER | test 5 right | test 4 WER |
|---|---|---|---|---|---|---|
| B0_seed0 on R1 | 97.4% | 10.5% | n/a | n/a | 65.0% | 76.9% |
| B0_seed0 on R2 | 96.9% | 3.6% | n/a | n/a | 65.0% | 76.9% |
| B0_seed0 on R3 | 104.0% | 0.0% | n/a | n/a | 65.0% | 76.9% |
| B0_seed1 on R1 | 95.7% | 12.4% | n/a | n/a | 70.7% | 73.1% |
| B0_seed1 on R2 | 93.8% | 8.7% | n/a | n/a | 70.7% | 73.1% |
| B0_seed1 on R3 | 104.0% | 0.0% | n/a | n/a | 70.7% | 73.1% |
| B1_R1_seed0 | 98.1% | 5.6% | 93.1% | 4.8% | 83.7% | 69.2% |
| B1_R1_seed1 | 113.0% | 4.0% | 95.1% | 4.0% | 81.0% | 66.7% |
| B1_R2_seed0 | 103.1% | 4.2% | 90.7% | 5.5% | 81.0% | 71.8% |
| B1_R3_seed0 | 142.0% | 0.0% | 90.8% | 4.5% | 83.0% | 73.1% |

Set ALL has no stage-B run. Test 6 for the stage-B models: scripts/psl_sent/c_eval_saved.py.

## Example kinds drawn in training

| run | kinds |
|---|---|
| C1_ALL_seed0 | {"piece_mix": 221459, "piece_seq": 221386, "written": 159073, "real_plus": 44255, "random": 52429, "real": 88752, "single": 53122, "real_pair": 44580} |
| C1_R1_seed0 | {"piece_mix": 110548, "piece_seq": 110785, "written": 79610, "real_plus": 21906, "random": 26178, "real": 44268, "single": 26626, "real_pair": 22607} |
| C1_R1_seed1 | {"piece_mix": 110518, "real": 44450, "piece_seq": 110804, "real_pair": 21736, "single": 26623, "random": 26331, "written": 79887, "real_plus": 22179} |
| C1_R2_seed0 | {"piece_mix": 110543, "piece_seq": 110786, "written": 79612, "real_plus": 21908, "random": 26177, "real": 44269, "single": 26626, "real_pair": 22607} |
| C1_R3_seed0 | {"piece_mix": 110549, "piece_seq": 110785, "written": 79609, "real_plus": 21906, "random": 26177, "real": 44269, "single": 26626, "real_pair": 22607} |
