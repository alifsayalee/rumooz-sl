# M3 first results: independent review (full analysis)

Reviewer: Claude (independent check, 26 Oct 2026). Plain-English summary: [FINDINGS.md](FINDINGS.md).
Everything below is computed from the files Kaggle produced. Nothing was re-trained.

Reproduce (read-only, about 2 minutes on CPU, numpy only):

```
.venv\Scripts\python scripts\analysis\m3_integrity.py        # -> integrity.md / .json
.venv\Scripts\python scripts\analysis\m3_landmark_features.py  # -> word_features.csv
.venv\Scripts\python scripts\analysis\m3_stats.py             # -> analysis_tables.md and the CSVs below
```

| file | what it holds |
|---|---|
| `integrity.md` | 45 automatic checks (all pass) |
| `analysis_tables.md` | every table (accuracies with CIs, all contrasts, groups, confusions, pilot vs HFAD) |
| `accuracy_ci.csv`, `contrasts.csv` | the numbers behind section 2 |
| `per_word.csv` | one row per test word: metadata, hits per condition (0-3 seeds), pilot hits |
| `group_effects.csv`, `include_stratified.csv` | section 3 |
| `confusions.csv`, `missing_hand_attractors.csv`, `seed_agreement.csv`, `rank_fusion.json` | sections 3-4 |
| `word_features.csv` | landmark statistics per word (PSL takes and HFAD clip) |
| `psl_signer_visual.csv` | who signs each PSL training video: **my visual labels from one still frame, not verified** |

Terms: *top-1* = the right word is the model's first guess; *top-5* = it is among the first five. Chance is
1% / 5% (100 classes). *pp* = percentage points. `all` = 100 HFAD words, `full` = 93, `clean` = 48.

---

## 1. Integrity

### 1.1 Automatic checks (45 / 45 pass, `integrity.md`)

- **All 30 runs exist** (5 conditions x shots {1, 2} x seeds {0, 1, 2}), each with a JSON and a `__pred.csv`.
- **Same settings everywhere.** All 30 runs share commit `2c2697f` (not dirty), GPU Tesla T4 / CUDA 12.8 /
  torch 2.11.0, data hash `afbaa05a4e01`, loader settings (25 fps, no gap filling, 16:9 canvas,
  missing points at (-3.78, -2.94)), training settings (200 epochs, batch 32, lr 1e-3, backbone x0.1,
  augmentation on, BN recalibration off, unpadded one-clip evaluation), 100 classes, n_train = 100 x shots.
  The model spec of each run (checkpoint path) equals `configs/experiments/m3_grid.yaml`.
- **Checkpoints loaded correctly.** For the four pretrained conditions only the classifier head was missing
  when loading (raw_dpc has no head at all, so its final BN/FC are new too); INCLUDE checkpoints report 263
  classes. No training step was skipped. Every run fits its training set (eval-mode training loss 0.001-0.33).
- **Per-run files match the aggregate.** Top-1 / top-5 recomputed from every `__pred.csv` (all / full /
  clean) equal the JSON values exactly, and mean / sd over seeds equal `m3_final_aggregate.csv` / `.md`.
  Every prediction file lists the same 100 HFAD clips, in the order of `configs/test_pairs_100.csv`, with
  the right HFAD file name.
- **Subsets reproduced.** `clean` = the 48 words with verdict `same` in `same_sign_review_pass1.csv`;
  `full` = 100 minus the 6 `different` words minus 8060 *house* (the HFAD clip shows a different man).
- **Epoch selection reproduced** from the 45 pilot JSONs (rule: smallest budget within 1 pp of the best mean).
  The grid session used the pilot session's `m3_selection.json` unchanged. The pilot scored 92 dictionary
  takes per run and **no HFAD file appears in any pilot prediction**.
- **Data reproduced.** The data hashes recorded on Kaggle (grid `afbaa05a4e01`, pilot `7017c8dffee9`) are
  reproduced from the packaged landmark files plus the repo's `test_pairs_100.csv` and `test_subsets.json`,
  so Kaggle used exactly these pair and subset files.
- **Code reproduced.** `kaggle_upload/rumooz-code` and the uploaded `rumooz-code.zip` are byte-identical
  to git `2c2697f` for every file that exists in that commit. The only extra file is
  `configs/experiments/m3_prelim_cpu.yaml` (untracked, not used on Kaggle).

### 1.2 Leakage audit (code read by hand)

No leakage found.

- **Training** sees only PSL dictionary takes: `select_shots` draws from `train_pool`; HFAD clips are a
  separate list used only by `predict` after training (`rumooz_ml/train.py: run_one`).
- **Model selection:** none on HFAD. The final-epoch model is evaluated; no early stopping or checkpoint
  picking. The epoch budget came from the pilot (held-out dictionary take, HFAD never scored).
- **Normalisation** is per clip (OpenHands `CenterAndScaleNormalize` on that clip's shoulders). The
  missing-point spot is a constant taken from INCLUDE. Batch norm uses training statistics only, and
  evaluation is one clip at a time in eval mode, so test clips cannot affect each other.
- **Test subsets** were written at 20:17 on 25 Oct (local time), from still frames, before any model had
  scored an HFAD clip. The first HFAD scores were a 3-word smoke test at 20:21.
- **Earlier HFAD looks did not feed back.** A preliminary CPU run on HFAD (`results/m3_prelim_cpu`) started at
  23:53, after the code was frozen (commit `2c2697f` at 23:42), and the uploaded code is identical to that
  commit. The loader comments quote label-free HFAD statistics (hand detection rates, where missing hands
  land after normalisation). The chosen values come from INCLUDE, not HFAD. Two 3-word HFAD smoke tests
  (20:21, 20:37) suggested BN recalibration, but that setting was turned **off** after the dictionary
  pilot, so their influence is nil.
- Minor label caveat, not leakage: for 8 words the HFAD match had several candidates and the first was
  used (`MULTI_CANDIDATE` in `test_pairs_100.csv`: you, mine, our, how, come, go, see, do).

**Integrity verdict: the reported table is correct and reproducible, and the protocol is clean.**

---

## 2. Statistics

### 2.1 Method

- The unit is the **test word**: there is one HFAD clip per word, so the 100 (or 93 / 48) words are the
  sample. For each condition and shot count, a word's score is its correctness averaged over the 3 seeds
  (0, 1/3, 2/3 or 1).
- **Accuracy CI:** percentile bootstrap over words (20,000 resamples) of that seed-averaged accuracy. A
  2-level bootstrap (words *and* seeds resampled) is also reported. It carries seed-to-seed variation and
  is only slightly wider.
- **Paired contrasts** (A vs B on the same words): the mean per-word difference, with a paired-bootstrap CI.
  The two-sided p-value comes from a **paired sign-flip permutation test** (200,000 flips), which is the
  primary test. Also reported: an **exact McNemar test** on the seed-majority vote (a word counts as right
  if at least 2 of 3 seeds get it). Holm correction is applied within each family:
  - F1: the 4 pretrained conditions vs scratch at 1 and 2 shots (8 tests);
  - F2: comparisons between pretrained models (8 tests);
  - F3: 2-shot vs 1-shot per condition (5 tests).

  Each family is corrected separately per subset and metric.
- **Seeds matter much less than test words.** For include_dpc 2-shot on `all`, the sd over seeds is 0.6 pp,
  while the bootstrap standard error over words is about 3.4 pp. The seeds do give different models: top-1
  predictions agree on only 14-48% of clips between seeds (`seed_agreement.csv`). But averaged over 100
  words their accuracies land close together.

### 2.2 Accuracy with 95% CIs (bootstrap over words)

| condition | shots | all top-1 | all top-5 | full top-1 | clean top-1 | clean top-5 |
|---|---|---|---|---|---|---|
| stgcn_scratch | 1 | 4.3 (1.7-7.7) | 16.3 (10.7-22.3) | 4.7 (1.8-8.2) | 5.6 (1.4-11.1) | 16.7 (8.3-26.4) |
| stgcn_scratch | 2 | 6.0 (2.3-10.3) | 17.7 (11.3-24.7) | 6.5 (2.5-11.1) | 9.0 (2.8-17.4) | 21.5 (11.8-32.6) |
| include_stgcn | 1 | 9.0 (4.7-14.0) | 21.3 (15.7-27.7) | 9.7 (5.0-14.7) | 11.8 (4.9-19.4) | 28.5 (19.4-38.2) |
| include_stgcn | 2 | 9.3 (4.7-14.7) | 23.3 (16.7-30.7) | 10.0 (5.0-15.4) | 13.2 (5.6-22.2) | 28.5 (18.1-39.6) |
| include_slgcn | 1 | 11.0 (6.3-16.0) | 25.3 (18.7-32.3) | 11.8 (6.8-17.2) | 18.1 (9.7-27.1) | 33.3 (22.9-43.8) |
| include_slgcn | 2 | 13.3 (8.0-19.3) | 31.3 (23.7-39.3) | 14.3 (8.2-20.8) | 22.9 (13.2-33.3) | 43.1 (31.9-54.9) |
| raw_dpc | 1 | 7.0 (3.3-11.3) | 23.7 (16.7-31.3) | 7.5 (3.6-12.2) | 11.8 (4.9-20.1) | 28.5 (17.4-40.3) |
| raw_dpc | 2 | 9.3 (5.0-14.0) | 24.3 (17.0-32.0) | 10.0 (5.4-15.1) | 13.2 (6.2-20.8) | 31.9 (20.1-44.4) |
| include_dpc | 1 | 16.3 (10.7-22.7) | 36.7 (28.7-45.0) | 17.6 (11.5-24.4) | 24.3 (14.6-34.7) | 52.8 (41.0-64.6) |
| include_dpc | 2 | **17.7 (11.3-24.7)** | **39.3 (30.7-48.0)** | 19.0 (12.2-26.2) | **28.5 (18.1-40.3)** | **58.3 (45.8-70.8)** |

- Every condition is above chance. Even the worst scratch seed (4 of 100 at top-1) beats 1% (binomial
  p = 0.018); all other seeds give p < 0.001.
- A CI that is ±7 pp wide on 100 words and ±11 pp wide on 48 words comes from having one clip per word. It
  is not noise from the training.

### 2.3 Is pretraining better than scratch? (F1, top-1, 2-shot; diff in pp, 95% CI, p perm, p Holm)

| contrast | all (n=100) | full (n=93) | clean (n=48) |
|---|---|---|---|
| include_dpc - scratch | **+11.7** (+5.3 to +18.3), p=0.0006, Holm 0.004 | **+12.5** (+5.7 to +19.7), p=0.0007, Holm 0.005 | **+19.4** (+9.0 to +30.6), p=0.001, Holm 0.007 |
| include_slgcn - scratch | +7.3 (+2.0 to +13.0), p=0.015, Holm 0.076 | +7.9 (+2.2 to +14.0), p=0.015, Holm 0.074 | **+13.9** (+4.9 to +23.6), p=0.007, Holm 0.033 |
| include_stgcn - scratch | +3.3 (-1.0 to +8.0), p=0.19 | +3.6 (-1.1 to +8.6), p=0.19 | +4.2 (-2.8 to +11.8), p=0.38 |
| raw_dpc - scratch | +3.3 (-1.3 to +8.0), p=0.21 | +3.6 (-1.4 to +8.6), p=0.21 | +4.2 (-3.5 to +11.8), p=0.41 |

- **Top-5** gives the same picture, more strongly. On `all` at 2 shots:
  - include_dpc +21.7 pp (+12.0 to +31.3), p < 0.0001, Holm 0.0003;
  - include_slgcn +13.7 pp (+4.7 to +22.7), p = 0.005, Holm 0.029;
  - raw_dpc +6.7 pp (-1.0 to +14.7), p = 0.12;
  - include_stgcn +5.7 pp (-1.7 to +13.3), p = 0.17.
- At **1 shot** the results are nearly identical: include_dpc vs scratch on `all` is +12.0 pp top-1
  (+6.3 to +18.0), p = 0.0001, Holm 0.001.
- The exact McNemar test on the majority vote agrees. For include_dpc vs scratch, 2-shot, `all`, 17 words are
  right only with include_dpc and 2 only with scratch (p = 0.0007).
- Pooled, the **average of the 4 pretrained models vs scratch** is +6.4 pp top-1 (+2.7 to +10.2,
  p = 0.001) and +11.9 pp top-5 (+5.2 to +18.7, p = 0.001) on `all` at 2 shots.

### 2.4 Between pretrained models (F2, 2-shot, `all`)

| contrast | top-1 | top-5 |
|---|---|---|
| include_dpc - raw_dpc | +8.3 (+1.7 to +15.0), p=0.018, Holm 0.13 | **+15.0** (+7.0 to +23.3), p=0.0006, Holm 0.004 |
| include_dpc - include_stgcn | +8.3 (+1.7 to +15.3), p=0.023, Holm 0.14 | **+16.0** (+7.3 to +24.7), p=0.0006, Holm 0.004 |
| include_dpc - include_slgcn | +4.3 (-2.3 to +11.0), p=0.25 | +8.0 (-1.0 to +16.7), p=0.089 |
| include_slgcn - include_stgcn | +4.0 (-1.0 to +9.3), p=0.17 | +8.0 (+0.3 to +15.7), p=0.055 |

- At 1 shot, include_dpc beats raw_dpc on top-1 after correction: +9.3 pp (+3.7 to +15.3), Holm 0.022.
  Supervised INCLUDE fine-tuning on top of self-supervised DPC clearly helps.
- **include_dpc vs include_slgcn is not separable on top-1.** On top-5, include_dpc leads at 1 shot
  (+11.3 pp, Holm 0.018) and on `clean` at 2 shots (+15.3 pp, Holm 0.039).

### 2.5 One shot vs two shots (F3)

- No single condition improves significantly on top-1. include_dpc on `all` gains +1.3 pp (-2.3 to +5.3),
  p = 0.62; on `clean` +4.2 pp (-0.7 to +10.4), p = 0.26.
- Averaged over the 5 conditions (paired per word): top-1 +1.6 pp (+0.1 to +3.3), p = 0.07; top-5 +2.5 pp
  (+0.6 to +4.5), p = 0.015; `clean` top-1 +3.1 pp (+0.4 to +6.0), p = 0.046.
- Only include_slgcn top-5 gains reliably: +6.0 pp (+2.0 to +10.3), Holm 0.046.
- **Reading:** the second take adds little. This is expected, because it is the same signer and the same
  video. 8 of the 100 "second takes" are exact copies of the first (section 4.3).

---

## 3. Per-word analysis

### 3.1 What the best model (include_dpc, 2-shot) gets right

20 words are right in at least 2 of 3 seeds, and 40 words are in the top-5 in at least 2 seeds.

- **Right in 3 of 3 seeds:** crow, elephant, desk, five, seven, black, mother, when?, Friday.
- **Right in 2 of 3 seeds:** we, school, classroom, examination, one, brother, husband, night, give, see, make.
- **What they have in common:** a distinctive handshape (the numbers one / five / seven), a clear place on
  the face (black: index finger at the temple; mother: hand on forehead; when: index finger at the cheek),
  or a large two-handed shape (desk, examination, make, husband, Friday, crow).
- **51 of 100 words were never right in any of the 30 runs.** 18 of them are `clean` words: cartoon, dog,
  sharpener, principal, four, 10, pink, white, our, here, minute, good, new, difficult, beautiful, busy, TRUE,
  name. "Good" is a thumbs-up, a sign that should be easy. Its PSL video is one of the duplicated-take,
  119.88 fps recordings (section 4.3).
- **Close misses:** 20 words are in the top-5 in at least 2 seeds but rarely first: english, student,
  teacher, eight, nine, 10, pink, sister, boy, girl, wife, our, week, month, evening, start, good, beautiful,
  welcome, people.

### 3.2 Does it matter whether the concept is in INCLUDE? (No support.)

- **Matching.** INCLUDE's 263 classes were compared with the 100 English labels by exact word, after
  removing numbering and brackets. Phrases like "How are you" were not split into words. One synonym was
  added (airplane = plane).
- **46 of 100 words** have a matching INCLUDE class: airplane, cow, dog, you, we, pen, pencil, school, book,
  science, library, university, student, teacher, 7 colours, 10 family words, week, month, year, today,
  tomorrow, morning, evening, night, Friday, minute, good, new, beautiful, house, doctor.
- 13 more are only loosely related (garden~park, desk~table, crow / peacock~bird, people~crowd, ...).

| words | n | include_dpc 2-shot top-1 | scratch 2-shot | difference |
|---|---|---|---|---|
| concept in INCLUDE | 46 | 13.8 | 8.0 | +5.8 |
| not in INCLUDE | 54 | 21.0 | 4.3 | +16.7 |
| `clean`, in INCLUDE | 21 | 20.6 | 12.7 | +7.9 |
| `clean`, not in INCLUDE | 27 | 34.6 | 6.2 | +28.4 |

- The pretraining gain is, if anything, **smaller** for INCLUDE concepts. Averaged over all pretrained
  runs: +2.4 vs +9.9 pp, permutation p = 0.047. That p-value is uncorrected, and it is one of about ten
  exploratory groupings.
- The pattern survives removing the child-signed colours (which are all INCLUDE words) and holds within
  woman-signed and man-signed words.
- **Conclusion:** the evidence does not support "pretraining helps because the ISL model already knows these
  concepts". The benefit looks generic: better features for hands and motion. A shared concept is also no
  guarantee of a shared sign between ISL and PSL.

### 3.3 Other word properties (include_dpc 2-shot top-1 unless stated; exploratory permutation tests)

| property | groups (n): accuracy | p |
|---|---|---|
| same-sign verdict | same (48): **28.5** - unsure (46): **8.7** - different (6): **0.0** | 0.006 |
| one/two-handed, PSL video (review) | one (65): 15.9 - two (30): 22.2 - unclear (5): 13.3 | 0.71 |
| one/two-handed, HFAD clip (review) | one (63): 16.4 - two (37): 19.8 | 0.69 |
| hand count PSL vs HFAD | agrees (82): 19.9 - differs (13): 5.1 | 0.33 |
| PSL signer (visual, see caveat) | woman (51): 17.6 - man (41): 21.1 - boy (8): **0.0** | 0.28 |
| PSL video shows one take twice | yes (8): 8.3 - no (92): 18.5 | 0.49 |

- **The same-sign verdict is the strongest predictor we have.** On the "unsure" pairs the best model is
  near the floor. Many of these pairs are probably different signs, or variants. This also shows that the
  pass-1 review carries real information.
- **Handedness.** Scratch is better on two-handed signs (11.1% vs 4.1%), so the gain from pretraining sits
  mostly in one-handed signs: +9.1 vs +0.6 pp (p = 0.12 on PSL handedness; p = 0.034 on HFAD handedness,
  uncorrected).
- **The child signer.** The 7 colours signed by a child (blue, brown, grey, pink, red, white, yellow) are
  right in **1 of 210 runs** (0.5%), even though 3 of them are `clean`. In the pilot (same child, other
  take) include_dpc gets 18 of 21 seed-runs right (86%; 6 of 7 colours by majority vote). So they are
  learnable within one signer but do not
  transfer to an adult man.
  - The face-location colours are mostly predicted as *science* (an adult man, hand at mouth/chin) or
    *black* (index finger at the temple).
  - The model finds roughly where the hand is near the face but not the fine position. A child's head and
    hands are large compared with his shoulders, and shoulder width is the normalisation unit.
- **Signer labels** (`psl_signer_visual.csv`) are my labels from one frame per video. There seem to be
  roughly 12-16 different people: one woman signs about 25 of the words in several outfits, and there
  are a child, a teen, and about 8 men. The group test above is weak (8 boy words). Per signer cluster, accuracy over
  all 30 runs ranges from 0% (child, teal-dress woman) to 31% (lilac-shirt man). Treat this as a hint only.

### 3.4 Confusions and prediction spread

- **No collapse onto one class for the pretrained models.**
  - include_dpc 2-shot predicts 66 different classes across 300 predictions; at most 9 of 100 clips go to
    one class in any seed (normalised entropy 0.86).
  - **Scratch partly collapses.** "people" takes 71 of its 300 predictions (2-shot), up to 30 of 100 clips
    in one seed (entropy 0.64). Part of the "pretraining helps" gap is therefore scratch being degenerate.
- **The most frequent confusions** over all 30 runs (out of 30 runs each):
  - Urdu -> month (19); minute -> all, TRUE -> sister, fail -> today, 10 -> eight (15 each);
    daughter -> people, wrong -> people, house -> classroom (14);
    grey -> black, student -> school, four -> five (13).
  - Number confusions (10 / eight, four / five) and grey -> black (both at the temple) are "near-miss"
    confusions a human could also make.
  - Most others go to the attractor classes in section 4.2.
- **Most predicted classes for include_dpc 2-shot:** how? (18 / 300, never correct), all (15), science
  (14), elephant (10, 3 correct), pen (10), student (9), month (9).

---

## 4. Sanity checks and red flags

### 4.1 Pilot 90% vs HFAD 17-28%: plausible

- **Same words, same model.** include_dpc 1-shot gets **90.2%** on the held-out dictionary take but
  **17.0%** on HFAD for the same 92 words. 71 words are right in the pilot (at least 2 of 3 seeds) but wrong
  on HFAD; no word is right on HFAD but wrong in the pilot. Scratch drops from 55.8% to 4.7%.
- **Why the pilot is easy.** The pilot's test take is the same person, in the same clothes, on the same
  camera, recorded seconds after the training take. It is close to a copy. It measures whether a model can
  memorise one performance, not whether it recognises a new signer. That is fine for choosing epochs
  (which is all it was used for).
- **Why HFAD is hard**, in plain terms (the numbers come from `word_features.csv`):

1. **New person.** The HFAD signer is an adult man. Most PSL training videos show women (51 words) or a
   child (7-8 words). Men sign 41 words, but these are about 8 different men. Body size, speed and style
   all change.
2. **Different dictionary and region (Lahore vs Karachi).** Only 48 of 100 pairs were judged the same sign;
   6 are clearly different and 46 unsure. On unsure pairs the best model scores 8.7%, on same-sign pairs
   28.5% (section 3.3).
3. **Different camera and framing.** HFAD is 640x480 (4:3), and the signer stands closer:

   | measure | PSL takes | HFAD |
   |---|---|---|
   | shoulder width, as a share of a 16:9 frame width | 0.20 | 0.24 |
   | frames with at least one wrist below the bottom edge | 31% | **75%** |
   | frames with no hand detected at all | 10% | **37%** |
   | frames with the right hand detected | 88% | 61% |
   | frames with the left hand detected | 27% | 18% |

   Signs made at the waist and the rest position fall out of the picture. HFAD clips are also cut tightly
   (about 1.9 s, already moving at the first frame), while PSL takes run from rest to rest.
4. **One clip per word.** Each word is right or wrong once, so one odd clip costs a whole word. Three HFAD
   clips are in profile view (doctor, wait, TRUE), and all three are wrong.
5. **Few examples.** The 1-2 training examples come from one signer and one video, so the model never sees
   how a sign varies between people.

### 4.2 Red flag: a "missing hand" shortcut

- Wrong predictions go disproportionately to classes **whose PSL training takes often have no hand
  detected**, which is exactly what HFAD clips look like (`missing_hand_attractors.csv`):

  | condition | rank correlation (class no-hand share vs times wrongly predicted) | share of wrong predictions going to a class with more missing hands than the true class |
  |---|---|---|
  | stgcn_scratch | 0.68 (p < 0.001) | 83% (p < 0.0001) |
  | include_stgcn | 0.54 | 67% |
  | raw_dpc | 0.51 | 76% |
  | include_slgcn | 0.41 | 62% |
  | include_dpc | 0.32 (p = 0.002) | 55% (p = 0.03) |

- In other words, part of what the models match is "how much of the time the hands are missing", which is
  an artefact of framing. Pretraining, especially include_dpc, reduces this but does not remove it.
- **Related:** the 7 words whose PSL takes were cut by the splitter's fallback (midpoint: all, how?, now,
  start, new, easy; dip: busy) have long takes. They run 89-480 native frames against a median of 58, with
  rest time and missing hands included. These 7 classes (7% of the classes) receive 9-19% of all wrong
  predictions, and 19% for include_dpc, two of whose three most frequent wrong answers are how? and all.
- Fixing those 7 cuts is cheap.

### 4.3 Other flags

- **8 PSL videos show the same take twice:** four, six, week, tomorrow, see, do, good, house. These are all
  1920x1080 at 119.88 fps, from one man in a red shirt. For these words "2-shot" is one take duplicated,
  and they score 8.3% vs 18.5% for the other words (n.s.). The PSL video formats are also mixed:
  1280x720 at about 24.8 fps, 720x480, and 1920x1080 at 119.88 fps.
- **The 200-epoch cap was binding.** All 5 conditions chose the largest budget tried. In the pilot,
  include_stgcn gained +12.3 pp and include_slgcn +10.1 pp from 100 to 200 epochs, against +1.1 pp for
  include_dpc. Every model already fits its training set (eval-mode training loss 0.001-0.33), so longer training may
  not help HFAD. But the ranking *between* pretrained models (include_dpc vs include_stgcn / include_slgcn)
  may partly reflect training budget. The OpenHands models also start with a large first-epoch loss (9-11,
  where chance is 4.6) because of the upstream head initialisation. `head_init: zero` was planned but
  never piloted.
- **Labels and subsets are provisional.** The same-sign verdicts come from still frames reviewed by a
  non-signer (Claude), and so do the signer labels here. Choosing `clean` by visual similarity may also
  pick the more recognisable pairs, which can make `clean` accuracy optimistic. Report it as "accuracy on
  pairs that look like the same sign", next to `all` / `full`.
- **Seeds give different models** (14-48% top-1 agreement). An approximate ensemble that fuses the 3
  include_dpc 2-shot seeds from their saved top-5 lists gets 22.0% top-1 on `all` and 35.4% on `clean`,
  against 17.7% and 28.5% for single runs. This is exploratory: logits were not saved, and the fusion rule
  is ad hoc, but it is a cheap thing to try properly.
- **No sign of other problems.** There is no single-class collapse in the pretrained models, no NaN steps,
  the hand detection rates are as logged, both datasets are right-hand dominant (the right hand is detected far more
  often than the left in both), and
  the 4:3 to 16:9 conversion gives plausible body sizes.

---

## 5. What the evidence supports

| claim | verdict |
|---|---|
| Starting from include_dpc beats training from scratch on a new signer | **Supported** (1- and 2-shot, every subset, top-1 and top-5, after Holm) |
| Pretraining on ISL helps in general | **Supported** (mean of 4 pretrained models: +6.4 pp top-1, CI +2.7 to +10.2) |
| include_slgcn beats scratch | **Suggestive** (p = 0.015, Holm 0.076 on `all` top-1; passes Holm on `clean` and top-5) |
| Self-supervised ISL alone (raw_dpc) helps | **Not supported** (+3.3 pp, CI -1.3 to +8.0) |
| include_stgcn helps | **Not supported** (+3.3 pp, CI -1.0 to +8.0) |
| include_dpc is the best pretrained model | **Partly**: beats raw_dpc and include_stgcn on top-5 (Holm < 0.01); not separable from include_slgcn on top-1 |
| 2 shots beat 1 shot | **Not shown** for any single model; at most about +2 pp pooled |
| The gain comes from shared ISL vocabulary | **Not supported** (direction is the opposite) |
| The system recognises PSL words from a new signer well | **No**: 17.7% top-1 (CI 11.3-24.7) on all words; 28.5% (18.1-40.3) on same-looking pairs |

## 6. Recommended next steps

1. **More test signers, more clips per word.** This is the only way to narrow the CIs. Record a small set:
   5-10 signers x 100 words, reviewed by deaf signers. Keep HFAD as a second, out-of-region test. With about
   10 signers the CI on a 100-word top-1 shrinks to roughly ±3-4 pp (clips of the same word or signer are
   not independent).
2. **A PSL-fluent (ideally deaf) reviewer** for the 46 unsure and 6 different pairs, plus confirmed signer
   IDs for the PSL videos. Re-define `clean` / `full` *before* the next HFAD run, and fix the primary test
   (subset, metric, contrast) in advance.
3. **Fix the input mismatch**, all on training data only:
   - augment with hands randomly dropped, and with the bottom of the frame cropped (to imitate HFAD
     framing);
   - consider a "hand missing" mask channel instead of a fixed spot;
   - re-cut the 7 fallback-split takes and drop or flag the 8 duplicate-take videos.
4. **Training recipe:**
   - pilot 300-400 epochs (the cap was binding) and `head_init: zero`;
   - save logits so seeds can be ensembled properly;
   - add more shots from other PSL sources, or synthetic signers (training only).
5. **ASL condition (d):** run it with exactly this protocol and these paired tests, with include_dpc as the
   comparison. Treat raw_dpc and include_stgcn as "no detectable effect" baselines.
