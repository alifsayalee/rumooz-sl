# Identity check of person205_front (runbook step 7)

Points only, no model. Both sides on the MediaPipe Tasks extractor. Method and criterion: `scripts/analysis/rep12_identity_face.py` (= `hfad_rep_identity_tasks_face.py` part 1b, word for word).

- Role written in `configs/rep12_roles.csv`: **TEST**.
- Other replication signers used as candidates: none.
- Verdicts: 15 different, 3 cannot tell, 0 same (of 18 candidates).

| Candidate | Kind | Clips | Verdict | full3d median / rank | S (full3d) |
|---|---|---|---|---|---|
| dict:woman_purple | dictionary | 1 | different person (strong evidence) | 3.52 / 1 | 2.268 |
| dict:boy_child | dictionary | 7 | different person (strong evidence) | 3.579 / 2 | 2.268 |
| dict:woman_glasses | dictionary | 9 | different person (strong evidence) | 3.846 / 3 | 2.268 |
| dict:woman_A | dictionary | 25 | different person (strong evidence) | 4.077 / 4 | 2.268 |
| dict:woman_teal_black | dictionary | 3 | different person (strong evidence) | 4.955 / 5 | 2.268 |
| dict:man_bald | dictionary | 8 | different person (strong evidence) | 5.187 / 6 | 2.268 |
| dict:woman_cream | dictionary | 4 | different person (strong evidence) | 5.226 / 7 | 2.268 |
| dict:man_young | dictionary | 12 | different person (strong evidence) | 5.618 / 8 | 2.268 |
| dict:man_black_older | dictionary | 3 | cannot tell | 5.713 / 9 | 2.268 |
| dict:man_lilac | dictionary | 3 | different person (strong evidence) | 5.756 / 10 | 2.268 |
| dict:man_mustard | dictionary | 2 | different person (strong evidence) | 5.805 / 11 | 2.268 |
| dict:woman_yellow | dictionary | 9 | cannot tell | 5.832 / 12 | 2.268 |
| dict:man_red_shirt | dictionary | 9 | different person (strong evidence) | 6.095 / 13 | 2.268 |
| dict:man_green_bg | dictionary | 3 | different person (strong evidence) | 6.371 / 14 | 2.268 |
| dict:boy_teen | dictionary | 1 | cannot tell | 6.568 / 15 | 2.268 |
| hfad | hfad | 84 | different person (strong evidence) | 7.689 / 16 | 2.268 |
| hassan | hassan | 41 | different person (strong evidence) | 8.756 / 17 | 2.268 |
| dict:man_white_uniform | dictionary | 1 | different person (strong evidence) | 12.67 / 18 | 2.268 |

## What plan §3 says for the verdicts that are not "different"

- dict:man_black_older (cannot tell): same as a dictionary signer: as TEST, descriptive only (not unseen); as TRAIN, allowed.
- dict:woman_yellow (cannot tell): same as a dictionary signer: as TEST, descriptive only (not unseen); as TRAIN, allowed.
- dict:boy_teen (cannot tell): same as a dictionary signer: as TEST, descriptive only (not unseen); as TRAIN, allowed.

## Thresholds S per variant

| Variant | S | within-person median | dropped | nearest | gap 1st-2nd |
|---|---|---|---|---|---|
| full2d | 3.606 | 2.704 | - | dict:woman_yellow | 1.062 |
| full3d | 2.268 | 1.327 | - | dict:woman_purple | 0.059 |
| upper2d | 4.436 | 3.217 | - | dict:woman_yellow | 0.913 |
| upper3d | 2.178 | 1.361 | - | dict:boy_child | 0.594 |
| inner2d | 5.249 | 3.727 | - | dict:man_black_older | 0.121 |
| inner3d | 3.039 | 1.704 | - | dict:woman_A | 0.056 |

## Self-test against person205's published verdicts

```
{
 "candidates_published": 18,
 "candidates_new": 18,
 "verdicts_different": 0,
 "ranks_different": 0,
 "largest_median_abs_diff": 0.0,
 "note": "published medians are rounded to 3 decimals, so differences up to 0.0005 are rounding"
}
```

Reading: "different" needs the median face distance above the same-person level S in all six variants; "cannot tell" means at least one variant did not separate them. Few clips (1-3) for a dictionary group make its median noisy.
