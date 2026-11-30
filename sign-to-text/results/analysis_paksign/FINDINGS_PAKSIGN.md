# PakSign new-signer test: findings (29 Oct 2026)

- **Plan:** `docs/ml/PAKSIGN_TEST_PLAN.md`. Written, blind-reviewed and frozen before any score (commit f7f5e99).
- **Tables:** `A.md`, `B.md`.
- **Version B run:** `wania1/rumooz-paksign` (T4, 2.9 h, 21 of 21 runs, code commit f7f5e99). Output in `results/kaggle_wania1_rumooz-paksign/`.

## Version A: our saved models on 5 new signers (11 words, 273 clips)

- **J (2-shot):**
  - Top-1 among all 100 words: **20.4%**, approximate 95% interval 4.6–42.1.
  - Top-5: 38.3%.
  - Choosing among the 11 words: 39.2%.
- **asl_stgcn_C:** 12.8% / 23.2% / 31.5% on the same three measures.
- **The score swings hugely by word:**
  - brother 76%, doctor 67%, book 41%, come 32%;
  - you, good, tomorrow, see, fail, difficult and night are at or near 0%.
- **Wrong guesses pile onto a few "magnet" words:** timetable, elephant, principal, Airplane. For example night → principal 72%, come → fail 46%.
- **By signer:** 4.8% (P4) to 32.7% (P3).
- **Reading:** this is the first unbiased new-signer number, and it is far below HFAD (44%) and Hassan (35%). The earlier test numbers were optimistic, as the Track A review warned.

## Version B: does adding 4 real PakSign signers help the 5th?

- **Primary result** (11-way top-1 on the held-out signer, `pak_loso` minus `pak_dup`):
  - Fold differences: P1 +63.0, P2 +59.4, P3 +46.7, P4 +62.8, P5 +53.9.
  - Mean **+57.2 points**; 5 of 5 folds above 0; approximate interval +34.3 to +78.1.
  - **Pre-registered decision: HELPED.**
- **Levels:** the held-out signer goes from 35% (pak_dup) / 39% (pak_ctrl) to **92%** on the 11-way choice. Top-1 among 100 goes from 20% to 92%.
- **Reproducibility:** `pak_ctrl` gives 20.4% top-1, exactly the saved J.

## What it does and does not show

- **It shows** that within PakSign, seeing 4 other people sign a word lifts a new person's recognition of that word from about 35% to about 92%. All 5 people improved by 47–63 points. This is by far the largest effect in the project (J pretraining gave +7–10 points).
- **The "same set-up" caveat.** The extra signers share the test signer's lab, phone, point extraction (no face points) and local sign variants. So the gain mixes "more people" with "same recording style".
  - 99% of top-1 guesses for a held-out PakSign signer fall on the 11 words, against 28–30% without PakSign training. The model learned that PakSign-looking clips belong to these 11 words.
  - That inflates the 100-way top-1 jump. The 11-way metric is immune to it and still shows +57.
- **Over-guessing cost elsewhere** (descriptive): extra clips for only 11 words lowered other signers' 100-word top-1.
  - HFAD: 44.3 → 39–41.
  - Hassan: 35.0 → 24–27. `pak_dup` also took Hassan to 26.8, so this is a class-weight effect.
  - Same lesson as M7: add data evenly across words, or use class-balanced sampling.
- **Carry-over to other recordings** (descriptive, tiny n): HFAD clips of the 11 words, 11-way: loso 78.8 vs dup 72.7 (11 clips). Hassan: 91.7 vs 91.7 (4 clips). Too small to read.

## Practical conclusion

- **Recording several real signers per word, with the phone set-up the app will use, is the most valuable thing the team can do.** It beats every modelling change tried so far.
- **Record all lesson words evenly** (or balance in training), so the model does not over-guess the recorded ones.
- **Reuse:** PakSign has now been used once for A and once for B, as the plan allows. It may go into training for the final model, after which it is no longer a test set.
