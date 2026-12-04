# Stage P: P1_ALL_seed0_2N against D1_ALL_seed0_2N (Addendum 23, reading of P.3)

Written by scripts/psl_sent/p_score_runs.py from saved run outputs (counting = d_score_runs.py).

| run | steps | test 8: dictionary-only words (168) | test 7: all (853) | test 2 exact | test 5 right | test 6 WER | test 3 WER vs label | test 4 WER | test 9 WER |
|---|---|---|---|---|---|---|---|---|---|
| P1_ALL_seed0_2N | 27658 | 7.7% (13/168) | 51.7% (441/853) | 79.2% | 89.7% | 15.2% | 98.0% | 61.5% | 61.8% |
| D1_ALL_seed0_2N | 27658 | 3.0% (5/168) | 44.8% (382/853) | 80.8% | 85.3% | 17.9% | 98.3% | 64.1% | 66.2% |
| D1_ALL_seed0_8N (other reference, P.4) | 110632 | 6.5% (11/168) | 74.3% (634/853) | 82.3% | 96.3% | 15.2% | 98.0% | 52.6% | 45.6% |

## Reading (P.3, mechanical)

- test8_dictionary_only: P1 minus D1_ALL_seed0_2N = 4.76 points -> no difference (gap below 5 points)
- test7_all: P1 minus D1_ALL_seed0_2N = 6.92 points -> GAIN
- test2: 79.2% -> limit of D.7 kept
- test5: 89.7% -> limit of D.7 kept
- test6: 15.2% -> limit of D.7 kept
- tests 3, 4, 9: printed only

## P0_pre pre-check (NOT a result, P.3)

- asl: top-1 4094/10339 (39.6%), top-5 64.8%, chance 0.2%
- isl: top-1 794/816 (97.3%), top-5 99.4%, chance 0.2%
