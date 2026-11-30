# M3 findings: does Indian Sign Language pretraining help Pakistan Sign Language?

Date: 26 Oct 2026. Experiments run on Kaggle (T4 GPU) at commit 2c2697f.
- Statistics and integrity checks: `details.md` and `analysis_tables.md` in this folder (commit ac2bf5a).
- Raw results: `results/kaggle_rumooz-m3-grid/`.

## What we tested

We taught a sign recogniser **100 PSL words** from the psl.org.pk dictionary, using 1 or 2 examples per word (several signers: women, a boy, others). Then we tested it on **a new person** it never saw: one man from the HFAD Lahore dictionary, with one clip per word.

We compared five starting points:

| Name | Where it starts |
|---|---|
| scratch | no prior knowledge |
| include_stgcn, include_slgcn | trained on 263 Indian (ISL) words, INCLUDE |
| raw_dpc | watched 1,129 h of unlabelled ISL video |
| include_dpc | watched the same video, then learned the INCLUDE words |

All were fine-tuned for 200 epochs, chosen by a pilot that never looked at the test person. Each setting was run 3 times (seeds).

**Test subsets:**
- **all:** 100 words
- **full:** 93 words, excluding 6 clearly different regional signs and 1 bad clip
- **clean:** 48 words, judged the same sign in both dictionaries

## Results (2 examples per word, mean of 3 runs)

| Start | Top-1 all | Top-1 clean | Top-5 clean |
|---|---|---|---|
| scratch | 6.0% | 9.0% | 21.5% |
| include_stgcn | 9.3% | 13.2% | 28.5% |
| include_slgcn | 13.3% | 22.9% | 43.1% |
| raw_dpc | 9.3% | 13.2% | 31.9% |
| **include_dpc** | **17.7%** | **28.5%** | **58.3%** |

Chance is 1% for top-1 and 5% for top-5.

## What the evidence supports

- **ISL pretraining helps on a new signer: supported, for the best model.** include_dpc beats scratch:
  - All words: +11.7 points, 95% CI +5.3 to +18.3, p = 0.0006 (Holm-corrected 0.004).
  - Clean words: +19.4 points, CI +9.0 to +30.6.
  - Top-5: +21.7 points, CI +12.0 to +31.3.
  - The same holds with 1 example per word.
- **Pretraining in general helps: supported.** The average of the four pretrained models beats scratch by +6.4 points, CI +2.7 to +10.2, p = 0.001.
- **ISL word labels matter, not just watching ISL video: supported.** include_dpc beats raw_dpc on top-5 by +15.0 points, CI +7.0 to +23.3.
- **SL-GCN helps: suggestive.** +7.3 points, CI +2.0 to +13.0. It is significant on clean words and top-5, but not after correcting for all comparisons.

## What the evidence does NOT support (yet)

- raw_dpc or include_stgcn alone beating scratch: about +3 points, and the CIs include 0.
- include_dpc beating include_slgcn: +4.3 points, CI −2.3 to +11.0.
- 2 examples per word beating 1: about +1–2 points, not significant.
- That the gain comes from words shared with the Indian vocabulary. The opposite: the gain was smaller on the 46 shared-concept words.

## Why the scores are low, and what limits the study

- **The test is hard.** It uses a different person, a different city's dictionary, different camera framing and only 2 training examples per word. On the "other take of the same video" (pilot), the same model scores 90%. Most of the drop comes from new-signer and regional differences.
- **Whether the two dictionaries use the same sign matters most.** Words judged "same" score 28.5%, "unsure" 8.7% and "different" 0%. These judgements were made by a non-signer from still frames; a PSL-fluent reviewer must confirm them.
- **The test set is small: one person, one clip per word.** Confidence intervals are wide: about ±7 points on 100 words and ±11 on 48.
- **Possible shortcut.** Wrong answers often go to words whose training clips are missing hands, since the HFAD camera frames hands out of view more often. Next time, augment by randomly dropping hands.
- **Data issues:**
  - 8 dictionary videos repeat the same take, so "2 examples" is really 1.
  - 7 takes were cut by a fallback rule.
  - Training stopped at the 200-epoch cap, which was binding.

## Bottom line

Starting from a model that learned Indian Sign Language makes PSL recognition on a new signer **about 3× better** than starting from nothing. Top-1 rises from 6% to 18% on all words and from 9% to 28.5% on clean words, and the right word lands in the top 5 for 58% of clean words. The best starting point is the model that first watched lots of ISL video and then learned ISL word labels.

Absolute accuracy is still far from usable, so the next steps are:
1. More and better test data: several new signers, reviewed by deaf people.
2. A PSL-fluent check of which signs really match.
3. Training fixes: hand-drop augmentation and longer training.
4. Condition (d), ASL pretraining, to see whether a bigger unrelated language does better.
