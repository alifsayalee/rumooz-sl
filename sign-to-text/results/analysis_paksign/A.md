# PakSign Version A: saved models on 5 new PakSign signers

Plan: docs/ml/PAKSIGN_TEST_PLAN.md (frozen before scoring). 2 dictionary examples per word, seeds 0-2.
273 clips, 11 words, 5 signers. Cell-weighted means; 95% intervals: two-way bootstrap (signers x words), approximate. clear6 = book, brother, come, doctor, fail, see.

## J

| metric | mean % | 95% interval |
|---|---|---|
| top-1 among all classes | 20.4 | 4.6 to 42.1 |
| top-1 among all classes, clear6 | 36.0 | 10.9 to 67.8 |
| top-5 among all classes | 38.3 | 15.6 to 63.3 |
| top-5 among all classes, clear6 | 58.4 | 26.2 to 89.3 |
| 11-way top-1 (among the 11 words) | 39.2 | 18.2 to 62.7 |
| 11-way top-1 (among the 11 words), clear6 | 57.6 | 29.1 to 85.8 |

Per signer (top-1 all classes / 11-way top-1):

- P1: 20.0 / 37.0
- P2: 16.4 / 30.9
- P3: 32.7 / 53.3
- P4: 4.8 / 30.3
- P5: 27.9 / 44.2

Per word (top-1 all classes / 11-way top-1):

- night: 6.7 / 64.0
- book: 41.3 / 78.7
- fail: 0.0 / 13.3
- brother: 76.0 / 94.7
- doctor: 66.7 / 89.3
- you: 0.0 / 0.0
- come: 32.0 / 45.3
- difficult: 1.3 / 2.7
- good: 0.0 / 2.7
- tomorrow: 0.0 / 16.0
- see: 0.0 / 24.0

## asl

| metric | mean % | 95% interval |
|---|---|---|
| top-1 among all classes | 12.8 | 1.8 to 29.1 |
| top-1 among all classes, clear6 | 22.7 | 3.3 to 49.6 |
| top-5 among all classes | 23.2 | 7.4 to 42.7 |
| top-5 among all classes, clear6 | 38.9 | 13.8 to 65.6 |
| 11-way top-1 (among the 11 words) | 31.5 | 10.9 to 55.0 |
| 11-way top-1 (among the 11 words), clear6 | 45.6 | 15.1 to 76.4 |

Per signer (top-1 all classes / 11-way top-1):

- P1: 16.4 / 37.6
- P2: 6.7 / 24.2
- P3: 17.0 / 41.8
- P4: 9.7 / 20.0
- P5: 14.5 / 33.9

Per word (top-1 all classes / 11-way top-1):

- night: 1.3 / 65.3
- book: 16.0 / 68.0
- fail: 9.3 / 34.7
- brother: 32.0 / 72.0
- doctor: 73.3 / 92.0
- you: 0.0 / 0.0
- come: 1.3 / 2.7
- difficult: 4.0 / 8.0
- good: 0.0 / 0.0
- tomorrow: 0.0 / 0.0
- see: 4.0 / 4.0

## J minus asl (descriptive only)

| metric | difference (points) | 95% interval |
|---|---|---|
| top1 | 7.5 | -4.0 to 21.1 |
| top5 | 15.2 | 1.0 to 32.4 |
| t11 | 7.6 | -2.4 to 19.6 |
