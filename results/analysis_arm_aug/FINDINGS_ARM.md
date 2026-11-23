# Does training with shifted elbows help on phones? Findings, 23 Nov 2026

Plan and rules: `docs/ml/ARM_AUG_PLAN.md` (blind-reviewed, frozen before the run; PakSign plan Addendum 8).
Scorer output: `ARM.md`, `arm_levels.csv`, `arm_results.json` in this folder. All numbers below are from `ARM.md`.
Run: Kaggle kernel `alifsayali/rumooz-arm-ft` version 1, 36 trainings (6 recipes x 6 seeds), 23 Nov 17:41 to 21:38 PKT.

## The question

The phone-gap diagnostic found one phone factor that costs accuracy: where the PakSign signers hold their elbows.
If the model sees copies of the dictionary clips with the elbows moved during training, does it stop caring about
elbow position, and does it then do better on the phone signers?

## The recipes

| Name | Extra training clips added to the control |
|---|---|
| `ctrl` | none (191 clips) |
| `dup` | one plain copy of take 1 of each word |
| `arm_sym` | the same copy, elbows moved by a random amount in any direction |
| `arm_pak` | the same copy, elbows moved toward where PakSign's signers hold theirs |
| `dup3` | three plain copies |
| `arm_sym3` | three copies, each with a different random elbow move |

Each elbow recipe is compared with the plain-copy recipe of the same size, so that only the elbow move differs.

## Verdicts by the frozen rules

| Question | Verdict | Number (RR) |
|---|---|---|
| Q0: does random-elbow training make the model care less about elbow position? | **REDUCED (partly)** | cost of the elbow move on clean clips: 0.045 with `dup3`, 0.022 with `arm_sym3`; difference 0.022 (needs 0.016) |
| Q1: does it help on the phone signers (PakSign)? | **UNCLEAR** | `arm_sym3` minus `dup3`: +0.006 (needs 0.030) |
| Q2: does the PakSign-directed move help on PakSign? (supporting only) | HELPED | `arm_pak` minus `dup`: +0.032 (needs 0.028); top-1 20.6% to 24.3% |
| Q3: does cutting PakSign clips to the sign help? (supporting only) | no clear effect | +0.031 (needs 0.046) under `ctrl` |
| Role rule: does random-elbow training join the recipe? | **NO** | needs Q1 = HELPED and `arm_sym3` above `ctrl` on PakSign; it is 0.021 below (SE 0.030) |

## What it means, in plain words

- **The mechanism works.** Training with randomly moved elbows removed about half of the elbow cost on the three
  clean test groups (HFAD, Hassan, person205). The smaller dose points the same way (difference 0.007, not clear).
- **It did not turn into a gain on phones.** On PakSign the random-elbow recipe is level with its plain-copy twin
  (+0.006). So the elbow cost is real but it is a small part of why phones are hard.
- **It may cost a little on clean video.** On Hassan and person205 together the random-elbow recipe is 0.017 below
  its twin, just past the harm line (0.0168). Most of it is Hassan (0.031 lower, SE 0.020).
- **Three plain copies made phones worse (descriptive, no rule attached).** `dup3` scores 0.263 on PakSign against
  0.290 for `ctrl` (top-1 17.9% against 20.4%). This matches the earlier pattern: more of the same studio data pulls
  the model away from phone signers.
- **The directed move helped on PakSign, but that test is not fair.** `arm_pak` used PakSign's own measured elbow
  position, so it was tuned to the test set. The plan said in advance that it cannot change the recipe. It is a lead:
  a move in the right direction helps where a random one does not. It needs a phone test set it was not tuned on.

## How far to trust it

- **Reproduction is exact.** All 12 `ctrl` and `dup` runs are bit-identical to the person205 run of 23 Nov morning.
- **Independent check.** The reviewer's own scorer (written from the plan text, no shared code) gives the same
  numbers on the real grid (90 numbers, largest difference 1e-16) and the same verdicts
  (`review_v2/real_crosscheck.py`, `review_v2/real_crosscheck.json`).
- **One stop before the score.** The scorer first refused because of one blank line in the plan file; no result had
  been read. The plan's Addendum 2 records it.
- **Weak test by design.** PakSign is 5 people and 11 words, and this was its seventh scored use. The plan said
  before the run that UNCLEAR was the likely answer for Q1 (a gain of about 0.043 RR was needed for a good chance of
  detecting it).
- HFAD and Hassan have been reused many times, so levels on them are optimistic.
