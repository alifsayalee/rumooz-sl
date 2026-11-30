# M6 J: joint ASL + ISL pretraining

Date: 27 Oct 2026. Kaggle `wania1/rumooz-m6-joint` (T4 x2). Results commit 0cb32d6. Tables are in this folder (`tables.md`, `hassan_joint_table.md`, `lesson_hfad/`, `lesson_hassan/`).

## What was done

- **Pretraining:**
  - The same ST-GCN was pretrained on ASL (GISLR, 94k clips) and ISL (INCLUDE, 4k clips) together, with one output block per dataset.
  - It also used augmentation and weight decay (AdamW, 0.05), for the full 120 epochs.
  - Validation top-1: 51.6% on GISLR (the ASL-only model reached 47.4%) and 96.9% on INCLUDE.
- **Fine-tuning:** on PSL with the M5 rung C recipe, using 1 or 2 dictionary examples per word and seeds 0–2.
  - The pilot was at its ceiling at every budget, so it chose 200 epochs.

## Orchestrator check

Claude recomputed these from the raw per-run prediction files, and all of them match:

| Shots | HFAD all | HFAD clean | Hassan all | Hassan clean | Hassan all top-5 |
|---|---|---|---|---|---|
| 1 | 46.3 | 69.4 | 36.6 | 68.5 | 56.1 |
| 2 | 44.3 | 64.6 | 35.0 | 61.1 | 57.7 |

## Results against the ASL-only model with the same fine-tuning (`asl_stgcn_C`)

Top-1 %, mean of 3 seeds. Holm correction is within the "joint" family of 6 tests (2 shot levels × 3 comparators).

| Test, words | Shots | J | asl_stgcn_C | Diff | Holm p |
|---|---|---|---|---|---|
| HFAD all | 1 | 46.3 | 36.3 | +10.0 | **0.004** |
| HFAD all | 2 | 44.3 | 37.3 | +7.0 | 0.078 |
| HFAD clean | 1 / 2 | 69.4 / 64.6 | 58.3 / 56.2 | +11.1 / +8.3 | 0.068 / 0.23 |
| Hassan all | 1 | 36.6 | 21.1 | +15.4 | **0.044** |
| Hassan all | 2 | 35.0 | 25.2 | +9.8 | 0.36 |
| Hassan clean | 1 / 2 | 68.5 / 61.1 | 42.6 / 51.9 | +25.9 / +9.3 | 0.13 / 0.56 |

- **Top-5:** J is level or ahead; on clean words the differences are within ±2 points at 2 shots.
- **Against the best ISL model (`include_slgcn_C`):**
  - HFAD: J is ahead by +20 to +35 points top-1 (Holm p ≤ 0.002).
  - Hassan: J is ahead by +8 to +30 points, but no difference survives Holm correction (41 words).
  - Earlier, the ASL-only model's lead disappeared on Hassan. Joint pretraining keeps the lead on both signers.

## Lesson-of-10 (top-1, 2 shots)

The app only has to choose among the words of a 10-word lesson.

| Test | Words | J | asl_stgcn_C | include_slgcn_C |
|---|---|---|---|---|
| HFAD | all | 64.6% | 60.7% | – |
| HFAD | clean | 83.0% | 82.2% | – |
| Hassan | all | 60.8% | 50.9% | 48.0% |
| Hassan | clean | 88.2% | 71.5% | – |

## Cautions

- J was pretrained only once.
- J-noaug (the same run without pretraining augmentation) is still running. Until it finishes, we cannot say whether the augmentation or the extra ISL data causes the gain.
- Hassan's clean subset has 18 words, so one word is about 6 points.
- The same-sign judgements still need a PSL-fluent reviewer.

## Bottom line

Joint ASL + ISL pretraining gives the strongest and most consistent new-signer model so far. It is level with or ahead of `asl_stgcn_C` everywhere, and significantly ahead at 1 example per word on both signers.

J replaces `asl_stgcn_C` as the product candidate, pending the J-noaug comparison and the independent review.

## Update: J-noaug (same joint pretraining, without the "brakes")

Kaggle `alifsayali/rumooz-m6-joint-noaug`, results commit 488223f. It is the same as J, but without augmentation and weight decay during pretraining. Pretraining validation top-1: GISLR 47.5% (J 51.6%), INCLUDE 95.1% (J 96.9%).

Claude recomputed these from the raw prediction files, and they match:

| Shots | HFAD all | HFAD clean | Hassan all | Hassan clean |
|---|---|---|---|---|
| 1 | 43.3 | 64.6 | 22.0 | 44.4 |
| 2 | 42.7 | 63.2 | 22.8 | 42.6 |

The comparison uses Holm correction over the 6 pairwise contrasts per test × subset × metric (`scripts/asl_m6j_compare.py`, tables in `j_noaug_table.md`).

- **HFAD:** J-noaug keeps most of J's gain over `asl_stgcn_C`. J and J-noaug differ by only 1–5 points (not significant).
- **Hassan:** without the brakes, the joint model falls back to the ASL-only level (22–23% all words). J reaches 35–37%.
  - J's lead over J-noaug is 12–15 points (all words) and 19–24 points (clean words).
  - At 1 example, J is better on 12 words and worse on 3 (p = 0.028 before correction). It is not significant after Holm (p 0.14–0.88), so treat it as a consistent trend, not a proof.
- **Lesson-of-10, 2 shots, all words:**

  | Test | J | J-noaug | asl_stgcn_C |
  |---|---|---|---|
  | HFAD | 64.6% | 63.6% | 60.7% |
  | Hassan | 60.8% | 49.5% | 50.9% |

**Bottom line:** the extra ISL data drives the HFAD gain, and the brakes appear to be what carries the gain over to the second, differently filmed signer. **J (with brakes) stays the product candidate.**

**Note on significance (family size):**
- With the larger 6-test Holm family used here (which includes J-noaug), J vs `asl_stgcn_C` stays significant on HFAD all words at 1 example (p = 0.011).
- On Hassan all words at 1 example it becomes **p = 0.068 (not significant)**. Earlier in this file it was p = 0.044, from the smaller 3-comparator family.
- So the "significant on both signers" statement above holds only in that smaller family.

## Corrections after the independent review (28 Oct 2026; `results/analysis_review_trackA/REVIEW_trackA.md`)

- **Significance.**
  - "Significantly ahead at 1 example on both signers" does not hold.
  - Only HFAD all words at 1 example is significant in every Holm family.
  - Hassan gives p = 0.045, 0.068 or 0.080, depending on the family.
- **"The extra ISL data drives the HFAD gain" does not hold.**
  - J-noaug vs `asl_stgcn_C` is +5–7 points, which is not significant.
  - It is also confounded with the pretraining schedule:
    - The ASL checkpoint is from epoch 68 of an early-stopped run.
    - J and J-noaug ran all 120 epochs.
  - Each pretraining arm ran once, and not deterministically.
- **Test reuse.** About 25 configurations were scored on the same HFAD and Hassan clips, and J was picked as the winner. J's 44% / 35% are therefore optimistic. The first unbiased number will come from new signers.
- **Lesson-of-10 is optimistic.** Lessons built from real dictionary categories (similar words grouped together) score 6–8 points lower: J 61.4% on HFAD, 57.4% on Hassan.
- **Bottom-crop range.** The 0.8–2.2 range was informed by HFAD framing and is still used in J pretraining and fine-tuning. It has not been re-tested for J.
- **Still true:** J is the product candidate. It is ahead of `asl_stgcn_C` in all 8 top-1 cells (point estimates). It has 2.9 M parameters, is 5.6 MB at fp16, and takes about 37 ms per sign on a laptop CPU.
