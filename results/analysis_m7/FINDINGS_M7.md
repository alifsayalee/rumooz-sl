# M7: a second PSL signer in training, and borrowing ISL clips for shared words

Date: 27 Oct 2026. One private Kaggle kernel, `wania1/rumooz-m7` (T4 x2, 1.9 h), code commit 9cbe61d. Tables, CSVs and the post-hoc check are in this folder (commits 694f2c7, a29cd96).

Setup for every arm:
- Model: `asl_stgcn` (ASL-pretrained ST-GCN) with the M5 rung C recipe (augmentation plus two-stage fine-tuning).
- 2 dictionary examples per word, 100-class head, seeds 0–2, epoch budget fixed in advance at 200.
- The control arm reproduces M6a rung C exactly: HFAD 37.3 all / 56.2 clean, Hassan 25.2 / 51.9.

## Orchestrator check

Claude recomputed these numbers from the raw per-run prediction files, and all of them match:
- HFAD on Hassan's 41 words: 54.5 → 69.9.
- HFAD on the other 59 words: 25.4 → 24.9.
- Hassan, all words: 25.2 → 30.1 (+HFAD), 9.8 (all INCLUDE clips), 13.8 (one clip per session).
- Hassan, clean words: 51.9 → 16.7 (all INCLUDE clips).
- Share of guesses that land on a borrowed word, control → all INCLUDE clips: HFAD 40% → 72%, Hassan 55% → 89%.

## Experiment 1: a second PSL signer in training (role-flip preview)

Top-1 %, mean of 3 seeds. Differences are in points, with 95% CIs over words; Holm correction within each test signer × metric family.

| Added to training | Tested on | Words | Control | With signer | Diff (95% CI) | Holm p |
|---|---|---|---|---|---|---|
| HFAD (100 clips) | Hassan | all 41 | 25.2 | 30.1 | +4.9 (−1.6 to +12.2) | 0.86 |
| HFAD | Hassan | clean 18 | 51.9 | 55.6 | +3.7 (−7.4 to +18.5) | 0.86 |
| Hassan (41 clips) | HFAD | Hassan's 41 words (primary) | 54.5 | 69.9 | +15.4 (+1.6 to +29.3) | 0.145 |
| Hassan | HFAD | all 100 | 37.3 | 43.3 | +6.0 (0.0 to +12.7) | 0.17 |
| Hassan | HFAD | clean 48 | 56.2 | 64.6 | +8.3 (0.0 to +17.4) | 0.17 |

**Top-5:**
- Adding Hassan, HFAD on his 41 words: 74.0 → 90.2, +16.3 (CI +4.9 to +29.3), Holm p = 0.047. **This is the only Experiment 1 result that survives Holm.**
- Adding HFAD, Hassan on all words: 49.6 → 58.5, +8.9 (CI +0.8 to +17.9), Holm p = 0.24.

**Reading:** a second signer helps the words that signer actually signs. Words he does not sign stay at about 25%. Every effect points the same way, but only one survives correction, because the test sets are small.

## Experiment 2: borrowing INCLUDE clips for the 45 shared words

The 45-word list was frozen before the run. 800 INCLUDE clips were converted with the M6 C-ISL pipeline and labelled as the PSL word.

| Test | Words | Control | + all INCLUDE clips | Diff (Holm p) | + one clip per session | Diff (Holm p) |
|---|---|---|---|---|---|---|
| HFAD | all | 37.3 | 43.0 | +5.7 (0.82) | 43.0 | +5.7 (0.82) |
| HFAD | clean | 56.2 | 66.0 | +9.7 (0.82) | 66.7 | +10.4 (0.82) |
| Hassan | all | 25.2 | 9.8 | **−15.4** (0.051) | 13.8 | −11.4 (0.093) |
| Hassan | full | 26.5 | 7.7 | **−18.8** (0.006) | 12.0 | −14.5 (0.051) |
| Hassan | clean | 51.9 | 16.7 | **−35.2** (0.020) | 20.4 | **−31.5** (0.031) |

- **The pre-registered difference-in-differences (borrowed vs other words) is not significant on any test.**
- **The borrowed words became magnets for guesses** (post-hoc check, not pre-registered):
  - With INCLUDE, each borrowed word had about 20 training clips against 2 for every other word.
  - The share of top-1 guesses landing on a borrowed word rose: HFAD 40% → 72%, Hassan 55% → 89%. "We" alone took 44 of Hassan's 123 guesses.
  - Scored among the 45 borrowed words only, which removes that pull: HFAD +5.9 (CI −10 to +22), Hassan −18.1 (CI −32 to −7).
- **Borrowed words that got worse, as hints for a PSL-fluent reviewer, not decisions:**
  - Top-1 fell: school, pink, mother, girl, husband, wife, Friday, minute, good.
  - Weaker hint (true-class probability fell on both test signers): pen, student, red, evening, night, beautiful.
- **Untested explanation for Hassan being hit hardest:** INCLUDE and Hassan both show both hands almost all the time, unlike the dictionary and HFAD. The model may have linked "both hands visible" to the borrowed words.

## Bottom line

1. **More PSL signers in training is the right direction.** Adding one signer raised the other signer's accuracy on the shared words by about 15 points top-1 and 16 top-5. This supports the role-flip plan: the team's recordings become the test set, and HFAD and Hassan go into training.
2. **Borrowing ISL clips as PSL examples does not work in this plain form.** It mostly makes the model over-guess the borrowed words, and it badly hurt Hassan. Do not ship it.
3. **If borrowing is retried:** decide the class balance in advance (for example at most 2 INCLUDE clips per word, or balanced sampling), and have a PSL-fluent reviewer keep only the signs that really match. Not run yet.

## Caveats

- **Small tests.** Hassan has 41 words (18 clean, so one word is about 6 points); HFAD has one clip per word. CIs are wide.
- **Unequal training.** INCLUDE arms take about 5× more training steps. The "+Hassan" arm gives his 41 words 3 clips instead of 2.
- **INCLUDE has no signer IDs.** The "one clip per session" arm treats each run of consecutive file numbers as one signer session.
- **Same-sign judgements** (clean subsets and the borrowed list) still need a PSL-fluent reviewer.
- **Shared code change:** `rumooz_ml/train.py` and `scripts/train_grid.py` gained an opt-in `extra_train` option. When it is absent nothing changes: tests pass and the control reproduces M6a.

## Corrections after the independent review (28 Oct 2026; `results/analysis_review_trackA/REVIEW_trackA.md`, commit cf05aac)

- **The role-flip gain is inflated.**
  - Adding Hassan gives his 41 words 3 training clips instead of 2. That alone raises the share of HFAD guesses landing on those words from 41% to 59%.
  - With that pull removed, the gain on Hassan's 41 words is about +5.7 points (CI −6.5 to +17.9), not +15.4.
  - The other direction (adding HFAD, tested on Hassan) gives +4.9.
  - So adding a second signer points the right way, but the size of the gain is unproven. Future arms must balance clips per class.
- **The Hassan "borrowed-only" figure was wrong.**
  - Only 24 of the 45 borrowed words are in Hassan's test.
  - Scored among those 24, the change is about −1.4 points (CI −13.9 to +11.1). Claude rechecked this: 30.6 → 29.2.
  - So the Hassan collapse comes from over-guessing the borrowed words, not from worse recognition of them.
- **Not affected:** the conclusion "do not ship plain INCLUDE borrowing" still holds.
