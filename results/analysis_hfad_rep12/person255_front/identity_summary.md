# Identity check of person255_front (runbook step 7)

Points only, no model. Both sides on the MediaPipe Tasks extractor. Method and criterion: `scripts/analysis/rep12_identity_face.py` (= `hfad_rep_identity_tasks_face.py` part 1b, word for word).

- Role written in `configs/rep12_roles.csv`: **TRAIN**.
- Other replication signers used as candidates: person205_front.
- Verdicts: 19 different, 0 cannot tell, 0 same (of 19 candidates).

| Candidate | Kind | Clips | Verdict | full3d median / rank | S (full3d) |
|---|---|---|---|---|---|
| person205_front | replication | 788 | different person (strong evidence) | 7.843 / 1 | 2.463 |
| dict:woman_glasses | dictionary | 9 | different person (strong evidence) | 9.119 / 2 | 2.463 |
| dict:man_mustard | dictionary | 2 | different person (strong evidence) | 9.359 / 3 | 2.463 |
| dict:man_young | dictionary | 12 | different person (strong evidence) | 9.866 / 4 | 2.463 |
| dict:woman_purple | dictionary | 1 | different person (strong evidence) | 9.95 / 5 | 2.463 |
| dict:woman_A | dictionary | 25 | different person (strong evidence) | 9.955 / 6 | 2.463 |
| dict:boy_child | dictionary | 7 | different person (strong evidence) | 10.121 / 7 | 2.463 |
| hfad | hfad | 84 | different person (strong evidence) | 10.399 / 8 | 2.463 |
| dict:woman_teal_black | dictionary | 3 | different person (strong evidence) | 10.587 / 9 | 2.463 |
| dict:woman_cream | dictionary | 4 | different person (strong evidence) | 10.609 / 10 | 2.463 |
| dict:boy_teen | dictionary | 1 | different person (strong evidence) | 11.081 / 11 | 2.463 |
| dict:man_black_older | dictionary | 3 | different person (strong evidence) | 11.124 / 12 | 2.463 |
| hassan | hassan | 41 | different person (strong evidence) | 11.443 / 13 | 2.463 |
| dict:man_bald | dictionary | 8 | different person (strong evidence) | 11.739 / 14 | 2.463 |
| dict:man_red_shirt | dictionary | 9 | different person (strong evidence) | 11.981 / 15 | 2.463 |
| dict:man_white_uniform | dictionary | 1 | different person (strong evidence) | 12.087 / 16 | 2.463 |
| dict:woman_yellow | dictionary | 9 | different person (strong evidence) | 12.255 / 17 | 2.463 |
| dict:man_lilac | dictionary | 3 | different person (strong evidence) | 12.512 / 18 | 2.463 |
| dict:man_green_bg | dictionary | 3 | different person (strong evidence) | 13.022 / 19 | 2.463 |

## What plan §3 says for the verdicts that are not "different"

None: every candidate is "different person (strong evidence)".

## Thresholds S per variant

| Variant | S | within-person median | dropped | nearest | gap 1st-2nd |
|---|---|---|---|---|---|
| full2d | 3.606 | 2.853 | - | person205_front | 0.319 |
| full3d | 2.463 | 1.337 | - | person205_front | 1.276 |
| upper2d | 4.439 | 3.385 | - | person205_front | 0.041 |
| upper3d | 2.488 | 1.366 | - | person205_front | 1.809 |
| inner2d | 5.248 | 3.734 | - | dict:boy_child | 0.536 |
| inner3d | 3.039 | 1.782 | - | dict:boy_child | 0.462 |

Reading: "different" needs the median face distance above the same-person level S in all six variants; "cannot tell" means at least one variant did not separate them. Few clips (1-3) for a dictionary group make its median noisy.
