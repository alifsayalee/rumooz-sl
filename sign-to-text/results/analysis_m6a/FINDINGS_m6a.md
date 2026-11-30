# M6a (Track A): the ASL-pretrained ST-GCN, second signer and M5 tricks

Date: 27 Oct 2026. Runs on Kaggle account wania1, code commit eec3570. Tables and statistics: commit d954b94, in this folder.

## 1. Hassan check

We re-ran `asl_stgcn` (ST-GCN pretrained on 94k ASL clips) with the M3 protocol and saved the weights.
- **HFAD:** it reproduces M4 exactly.
- **Hassan** (the second new signer, 41 words), 2 examples per word: 24% top-1 / 50% top-5 on all words, and 43% / 78% on the 18 clean words.
  - That is about double M5's `include_dpc` (12% / 24% for rung C).
  - But it is level with M5's best ISL model, `include_slgcn_C` (27% / 47%).
  - So the large lead it had on HFAD (+28 points on clean words over `include_dpc`) does not carry over to Hassan.
  - One reason may be that Hassan's clips are cut from YouTube videos, so they are framed and segmented differently. His hands are also always in view.

## 2. M5 tricks on the ASL model

| Rung | What it adds |
|---|---|
| B | augmentation |
| C | augmentation plus two-stage fine-tuning |

- **Top-1:** neither rung changed it on either signer. All differences are within ±3 points, p ≥ 0.5.
- **Top-5:** it rose by a few points (C, 2-shot: HFAD clean 83% vs 74%; Hassan clean 87% vs 78%), but no rise survives Holm correction.
- **Epoch budget:** the pilot on the held-out dictionary take was at its ceiling (≥ 99.5%), so it chose 200 epochs.

## 3. Against M5's best

- **HFAD:** the ASL rungs beat both M5 C rungs, by 13–15 points top-1 on all words with 1 example. That is significant after Holm.
- **Hassan:** they beat `include_dpc_C` on top-5 (significant) but are level with `include_slgcn_C`.

| model (2 examples) | HFAD all top-1 | HFAD clean top-1 | HFAD clean top-5 | Hassan all top-1 | Hassan clean top-1 | Hassan clean top-5 |
|---|---|---|---|---|---|---|
| asl_stgcn (M3 protocol) | 39.0 | 56.2 | 74.3 | 24.4 | 42.6 | 77.8 |
| asl_stgcn_B | 37.0 | 59.0 | 77.8 | 23.6 | 42.6 | 79.6 |
| asl_stgcn_C | 37.3 | 56.2 | 82.6 | 25.2 | 51.9 | 87.0 |
| include_dpc_C (M5) | 25.3 | 42.4 | 69.4 | 12.2 | 27.8 | 37.0 |
| include_slgcn_C (M5) | 24.7 | 36.8 | 65.3 | 26.8 | 35.2 | 63.0 |

## 4. Lesson-of-k (`asl_stgcn_C`, 2 examples, HFAD)

If the app only has to choose among the words of today's lesson:

| Lesson size | All words | Clean words | M5 `include_dpc_C`, all / clean |
|---|---|---|---|
| 5 words | 70% | 88% | 62% / 80% |
| 10 words | 61% | 82% | 52% / 72% |

## Cautions

- Hassan has only 41 test words (18 clean, so one word is about 6 points), and the confidence intervals are wide.
- The same-sign judgements still need a PSL-fluent reviewer.
- The ASL model was pretrained only once.
- It also differs from the INCLUDE models in data size and training pipeline, not only in language. That is the subject of the controls track (M6).

## Bottom line

- ASL pretraining gives the best model on HFAD and matches the best ISL model on Hassan.
- The M5 tricks add little on top of it.
- For the app, `asl_stgcn_C` or `asl_stgcn` are the strongest single models so far.
- An ensemble with `include_slgcn_C` is worth testing, because the two do best on different signers.
