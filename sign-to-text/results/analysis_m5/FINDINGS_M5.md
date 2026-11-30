# M5 findings: better ISL → PSL fine-tuning without new data

Date: 27 Oct 2026. Kaggle runs on T4 x2, code commits 8527f92 and eb01e99 (identical training code).

The test is the same as in M3:
- Test signer: the HFAD Lahore signer, one clip per word.
- Word sets: all 100 words, 93 (full) and 48 (clean).
- Seeds 0, 1, 2.
- Statistics: paired tests over words, bootstrap CIs, sign-flip permutation p, Holm correction.

Numbers are top-1 unless they say top-5. Tables and statistics are in this folder (commit ec762d5).

## What we changed (all opt-in; M3 and M4 runs are unchanged)

The changes were added one step at a time (A, then B, then C):
- **A:** M3 settings plus data fixes:
  - 7 badly cut takes re-cut;
  - videos that show one take twice counted once;
  - the second dictionary videos of 6 words, used only in "all".

  Plus longer training where the pilot chose it.
- **B:** A plus augmentation: hands hidden at random, the frame bottom cropped, body proportions stretched, mirroring, jitter, frames dropped.
- **C:** B plus two-stage fine-tuning: first only the new answer layer trains, with the ISL knowledge frozen; then everything trains.

Epoch budgets were chosen on the other take of each dictionary video, never on HFAD. The pilot chose 400–600 epochs almost everywhere.

## Results (2 examples per word, mean of 3 runs)

| | M3 | A | B | C |
|---|---|---|---|---|
| include_dpc, all words | 17.7 | 17.7 | 24.3 | **25.3** |
| include_dpc, clean words | 28.5 | 27.8 | 38.2 | **42.4** |
| include_dpc, clean top-5 | 58.3 | 54.2 | 66.0 | **69.4** |
| include_slgcn, all words | 13.3 | 12.3 | 22.0 | **24.7** |
| include_slgcn, clean words | 22.9 | 21.5 | 32.6 | **36.8** |
| scratch, clean words | 9.0 | 8.3 | **20.1** | – |

Best ensemble: include_dpc C plus include_slgcn C, "all" examples: 45.8% on clean words, 30.0% on all words, 72.9% clean top-5.

## Supported

- **Augmentation is the change that matters.** A to B adds about 5–12 points on every model.
  - Holm-significant: include_slgcn, 2-shot, all words, +9.7 (CI +4.7 to +15.0).
  - Holm-significant: include_dpc, 1-shot, clean words, +11.8.
  - Scratch gains as much, so this is not about ISL knowledge.
- **M5 beats M3 on the same words.** After Holm correction:
  - include_slgcn C, 1-shot, all words: +10.3.
  - include_slgcn C, 2-shot, all words: +11.3.
  - include_slgcn B, 2-shot, all words: +8.7.
  - include_dpc B, 2-shot, top-5 on all words: +9.7.
  - Several top-5 gains of +20 to +30 points.
  - include_dpc C on clean words: +13.9 (CI +4.2 to +23.6, p = 0.008, Holm 0.11). Probable, not proven.
- **Two-stage fine-tuning helps SL-GCN** (1-shot: +6.0, p = 0.04, not significant after Holm) and DPC at most a little.
- **Ensembles add a little:** 0–4 points over single runs.
- **Lesson-of-k** (the app only chooses among the k words of the current lesson), best ensemble, 2-shot:

  | k (lesson size) | clean words top-1 | A rung ensemble, clean* | all 100 words top-1 |
  |---|---|---|---|
  | 5 | 81.9% (CI 73–90) | 72.7% | – |
  | 10 | 74.3% (CI 64–84) | 60.7% | 54.6% (CI 47–63) |
  | 20 | 65.5% | 49.0% | – |

  *Corrected after the independent review (commit 39aad43). The first version of this table showed include_dpc_A single runs (71.7 / 61.5 / 52.4) under this heading.

  In a 10-word lesson of clean words the right word is in the top 3 89% of the time. M3's own value is known only as a range (55–82%), because M3 saved only top-5 lists.

## Not supported

- **The data fixes alone:** A equals M3 within 1–3 points. They are still worth keeping, because they remove errors from the training data.
- **Longer training alone.**
- **The second dictionary videos:** +0.7 and +2.0 points, CIs include 0.
- **include_dpc vs include_slgcn:** not separable on HFAD.

## Second new signer (Hassan Ahmad, 41 words, scored with the saved weights)

- include_slgcn C is best: 26.8% top-1 (35.2% on his 18 clean words, 47.2% top-5).
- include_slgcn by rung: A 15.4%, B 20.3%.
- include_dpc: 12–15% on every rung.
- The two test signers prefer different models.
- Small test: treat it as a second opinion, not a measurement.

## Checks and limitations

- **Augmentation range informed by unlabelled test-camera framing.**
  - The bottom-crop range (0.8–2.2 shoulder widths) came from where the image edge lies in the HFAD videos. No labels or scores were used.
  - With a range taken only from the PSL training videos (1.4–2.6), include_dpc B scores 22.7 / 36.8 (all / clean) vs 24.3 / 38.2. The differences, −1.7 / −1.4, are not significant.
  - On Hassan it is as good as B.
  - Review note (39aad43):
    - Against A, the PSL-only-range model's top-1 gain is not significant (+5.0, CI −1.0 to +11.3); only its top-5 gain is.
    - The CI still allows about 4 points of B's gain to come from the HFAD-informed range.
    - The C headline (42.4%) was not re-run with the PSL-only range.
- **Holm correction scope:** each subset × metric group is corrected on its own, not across groups.
- **Augmentation strengths and the two-stage settings were fixed in advance, not tuned.**
- **The pilot used 2 seeds per setting.**
- **9 dictionary videos show one take twice** (all 119.88 fps recordings, including "start").
- **Unchanged from M3:** one clip per word per test signer; same-sign judgements made by a non-signer; CIs of about ±7–11 points.
- **Ensembles and lesson-of-k are post-hoc summaries** of the same runs; lessons are random word draws, not real lesson plans.

## Bottom line

Without new data, clean-word accuracy rises from 28.5% to about 42% (include_dpc) and from 22.9% to about 37% (include_slgcn); top-5 is about 70%.

Most of the gain comes from augmentation that stops the model relying on visible hands.

In a 10-word classroom lesson, the best ensemble is right about 3 times in 4 on clean words, and about half the time on all words.

The next step needs data: more training signers and a PSL-fluent check of which signs really match.
