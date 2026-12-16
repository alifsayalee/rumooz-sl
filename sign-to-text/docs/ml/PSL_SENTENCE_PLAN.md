# PSL sentence model from stitched signs (v2, 1 Dec 2026; frozen by Addendum 1)

Written before any model of this kind has been trained and before any score. Ali reported Dr. Aimal's direction on
30 Nov 2026 (Ali's words, not checked with Dr. Aimal by Claude): we have fine-tuned Indian and American models in
many ways; now build our own Pakistan Sign Language model. Take the points of all the single signs we have, write a
very large number of understandable sentences, join the word points into sentence points, train on them, test.
Where a needed word has no sign, mask it. On 1 Dec Ali said: use all words at once, one extractor for all data, and
"start"; he is offline while this runs. So this plan is reviewed blind (Opus 5.5 high), frozen in an addendum, and
only then run. v1 was reviewed on 1 Dec: "run with fixes"; all must-fix points are taken into v2 (review log at the
end). Nothing below has been run except where it says VERIFIED.

Words used below. **WER** (word error rate): the share of signs that are wrong, missing or extra, counted against
the true sign sequence; it can be above 100%. **CTC**: a standard way to train a model that reads a sequence
without being told where each sign starts.

## 1. What exists (VERIFIED 30 Nov / 1 Dec unless marked)

- **One extractor for everything:** MediaPipe Tasks HolisticLandmarker 1.2.3 with the settings of the HFAD
  maintainer (`scripts/tasks_reextract.py`). His files are the only ones we cannot re-make, so his set-up is the
  common one. Google's documentation describes the same model for Android and the web (read, not run on a phone).
- **HFAD (Lahore dictionary), 788 entries, three people each:**
  - `hfad_m1`, the original signer. His 788 videos are BEING re-extracted with the common extractor on 1 Dec
    (`data/landmarks/tasks_full/hfad_full/`). **Freeze gate:** 788 valid files there, hashed in the addendum.
  - `person205` and `person255`, the maintainer's landmarks (`data/landmarks/hfad_rep_fixed/`). Earlier plans
    found person205 to be a different person from `hfad_m1` (`HFAD_REP_PLAN.md` §1) and person255 a different
    person from every signer we hold (`HFAD_REP12_PLAN.md`); read from those plans, not re-checked. Leaving one
    person out depends on this.
  - **The three are filmed differently (reviewer's measurement, 1 Dec):** `hfad_m1` is 640x480 at 25 fps, cut off
    at the waist: hips are below the picture, the resting left hand is found in a median of 7.6% of frames and the
    right hand drops out of the picture at rest. person205 and person255 are 1080x1920 upright at about 30 fps
    with hips and both hands visible nearly always. All three sign with the right hand.
  - 13 of the 788 entries are real signed SENTENCES. For 10 of them the open file `pk-sentence-mapping.json` gives
    the exact sign sequence: six sentences of 2 signs, three of 3, one of 5 = 26 signs, 22 different. Every one of
    those signs is also a single-sign entry. So we hold 10 real sentences x 3 people = 30 real sentence clips with
    a known answer. The other 3 sentences have no sign list and cannot be scored.
  - So 775 entries are single signs (this includes letters and numbers) with three people each.
  - Many HFAD signs are forms of one word (aaun / aao / aaein "come", jaun / jao / jaein "go", mera / meri /
    mery ...). 6 of the 26 test signs are forms of "come". The reviewer measured that these forms look almost
    alike in the points (rough measure, two people).
- **psl.org.pk dictionary, 6,516 entries, one person each.** 225 are whole sentences (English text only, no sign
  sequence). Points in the common extractor exist for 100 words today. The other videos are with Waleed; his own
  points come from a different MediaPipe set-up (separate pose and hand models) and are not yet compared to ours.
- **447 dictionary words are the same word as one of 422 HFAD signs** (`configs/match_table_psl_hfad_signspeak.csv`).
- **Earlier finding (from the log, not re-checked):** a helper judged by eye that person205 signs 77 of 100 words
  the same way as `hfad_m1`. A model can be wrong on a word because the person uses another sign for it.
- **Code that exists:** `rumooz_ml/stitch.py` (raw joins; frozen by an earlier plan, not edited here),
  `rumooz_ml/metrics.py` (`corpus_wer`), `rumooz_ml/augment.py`.

## 2. Questions

- **Q1 (main).** Trained only on stitched sentences of single signs, how well does a PSL model read REAL signed
  sentences from a person it has never seen? Measure: WER on the 30 real HFAD sentence clips.
- **Q2.** Does the professor's recipe help? Compare, on the same test:
  - **W** words only: every training example is one whole single-sign clip;
  - **R** random stitching: 1 to 6 whole clips in random order, raw cuts (the recipe in `stitch.py`);
  - **S** written sentences: understandable sentences in sign order, signs cut to the signing part, smooth joins;
  - **S+M** the same after fill-in-the-blank pre-training on the points (parts of the input are hidden and the
    model must rebuild them): our reading of "masking, like language models". **S+M gets twice the training time
    of S**, so "S+M beats S" means "masking plus more training", not masking alone.
  - S against R tests the whole recipe (cutting, joins, word order, length), not which part of it helps.
- **Q3 (stage B).** What changes when the whole dictionary is added (about 6,000 more words with one person each)?

## 3. Stages

**Stage A: runs with the points we hold today.** Vocabulary = the 775 single HFAD signs.
- Three folds, leave one person out: train on the single-sign clips of two people, test on the third.
- Training never sees: any clip of the test person; any of the 39 real sentence clips (also not those of the two
  training people); any written sentence whose sign sequence equals one of the 10 real test sentences.
- Tests per fold:
  1. **real sentences of the held-out person** (10 clips, 26 signs, whole clips, never cut): WER. This is the
     number for Q1 and Q2;
  2. **stitched sentences** from the held-out person's single signs: 1,000 written-order and 1,000 random-order,
     fixed lists, cut and joined as in arm S, no augmentation: WER, reported separately for the two kinds;
  3. **single signs** of the held-out person (775 whole clips): share with the right sign as the only output;
  4. **real sentences of the two training people** (20 clips, never trained on): WER. Separates "new person" from
     "real flowing signing".
- The 3 real sentences with no sign list: the model's output is listed, not scored.
- Four arms x three folds = 12 training runs with seed 0, plus one more run of arm S on fold 1 with seed 1.
- **person205 in training.** An earlier frozen plan says person205 "stays a TEST signer". Ali decided on 1 Dec
  2026 (asked in chat, his answer: "Yes, train on him"): the new sentence model may train on person205. The
  results of earlier plans that used person205 as an unseen signer stay valid for the models of those plans
  only. A model of this plan is never scored on the earlier person205 test as if he were unseen, and it is not
  scored on PakSign (that would need its own addendum).

**Stage B: when the dictionary points exist in the common extractor.** Add every dictionary word (not the 225
sentences, not single letters, brand names or famous people) to the vocabulary and to the sentences. Same three
folds for the HFAD people; the dictionary signer's clips are in training in every fold. Same tests, plus the
single-sign test split by "word has four people / three people".
- **For a word that only one person signs there is no test by a person the model has never seen.** (Some
  dictionary videos hold two repetitions by the same person; that is a same-person test at best.) Stage B can
  show that adding 6,000 words does not hurt the words we can test, not that the 6,000 words are recognised.
  The honest test for them is new recordings: the team's recording list (section 7) is both training data and
  the only test for those words. One whole teammate is held out as a test for all words, never trained on.
  Teammates learn the signs from the dictionary videos, so they copy the training form; that result will look
  better than a deaf signer's would.
- Stage B gets its own addendum before it runs (vocabulary size, step budget, which points). Stage A's rules stay.

## 4. Data handling

- **Points used:** 7 body points (nose, both shoulders, elbows, wrists) and 21 points per hand = 49 points, x and
  y only. No hips, no face points.
- **Missing:** a body point counts as missing when it is outside the picture (x or y below 0 or above 1) or its
  visibility is below 0.5. A missing point or hand is 0 with a "found / not found" flag (one per hand and one per
  body point, per frame).
- **Geometry:** x and y are first turned into picture-shaped units (x times width / height, so a centimetre is
  the same length sideways and up-down), then moved so that the middle of the shoulders is at zero and scaled so
  that the clip's median shoulder width is 1. Each hand is given a second time relative to its own wrist and
  scaled by its own size (hand shape without arm position). No other scaling: no mean or spread computed over
  the data set.
- **Time:** every clip is brought to 25 frames per second by its time stamps. Points are interpolated only
  between two frames where they are found; flags take the nearer frame and are never averaged.
- **Cutting (arms S, S+M, test 2):** each single-sign clip is cut to the part where the person signs (rule and
  check plots by the data helper, `data/manifests/psl_clip_index.csv`; the rule looks at one clip at a time).
  Clips the rule cannot decide are used whole. In a sentence the first clip keeps its start and the last clip
  keeps its end, so the hands rest at the edges as in real clips. Real sentence clips are never cut.
  Arms W and R and test 3 use whole clips.
- **Joining (arms S, S+M, test 2):** between two signs, 2 to 8 in-between frames (more when the hands are far
  apart) that move every found point in a straight line. A hand that is missing at either end stays missing in
  the in-between frames. Arm R uses raw cuts.
- **Who signs a sentence:** half of the training sentences use one person for all signs, half pick per sign.
- **Augmentation, new for every training example, the same for all arms:** speed 0.7 to 1.4 per sign; size 0.85
  to 1.15; rotation up to 10 degrees; shift; small jitter; a hand hidden for a stretch of frames; mirror for one
  example in ten; rarely, the tracker faults the maintainer described (shoulders collapsing to a line for 1 to 8
  frames, the two hands swapped for a few frames); and, for one example in two, a **virtual bottom crop**: a
  lower picture edge is placed 0.8 to 2.5 shoulder widths below the shoulder line and every point below it
  becomes missing. The crop makes the fully visible people look like the waist-cut one. Its range is fixed here
  and is not tuned on any fold.
- **Sentences (arms S, S+M):** from the sentence helper's generator (`scripts/psl_sent/`), HFAD-only file for
  stage A. The generator's templates come from general Urdu-like grammar (verb last), not from the real test
  sentences; it opens the test file only to build the ban list. Its sources are listed in the freeze addendum,
  and for each real test sentence we report how many training sentences contain it as a run of signs (reported,
  not acted on). A sentence is used many times; each use picks clips and augmentation anew. One in five training
  examples is a single sign and one in five a random-order sequence, so every sign is seen often even if few
  sentences contain it. Sentence length 1 to 8 signs.
- **A word with no sign:** the sentence is dropped, and the word is counted for the recording list. (A "blank
  marker" with an extra output "unknown sign" is a later option, not part of this plan.)

## 5. Model and training

- **Model:** a small Transformer encoder (the input layer halves the number of time steps, then 6 layers, width
  256, 4 heads, dropout 0.1), then one output per time step over the vocabulary plus "nothing" (CTC). Decoding:
  best output per step, repeats and "nothing" removed. No language model on top. About 5 to 6 million numbers.
  The reviewer checked clip lengths: the shortest real sentence still gives about 29 output steps for 2 signs.
- **Training (arms W, R, S):** CTC loss, AdamW, learning rate 3e-4 with a short ramp-up and then a smooth decay
  to zero, a FIXED number of steps N, no early stopping (there is no validation data that is not a test).
- **N is set by time, before any score:** N = the number of steps arm S completes in 20 GPU-minutes on fold 1 in a
  timing run. The timing-run code has no test loader, prints speed and training loss only, and its model is
  deleted. N, the batch size and the maximum length are written into the freeze addendum.
- **Arm S+M:** N steps of rebuilding hidden input (30% of the frames in stretches of 5 to 15, and whole hands for
  stretches) on arm S's training sequences, then N steps of arm S's training starting from that encoder.
- **Technical failure** = a crash, a not-a-number loss or an out-of-memory error; such a run is repeated with the
  same settings. A model that outputs nothing, or always the same thing, is a RESULT and is reported.
- **Where:** Kaggle GPU, private kernel and private dataset on `alifsayali`. Only the 49 points leave the laptop.
  All of them are already public under CC BY 4.0 in the maintainer's releases, or made from his public videos.

## 6. How the result is read (written before any run)

- Per arm: WER on real sentences of the held-out person, pooled over the three folds (78 signs) and per fold; the
  same for the other tests. The `hfad_m1` fold is named "different framing" wherever it is shown.
- **Two ways of counting.** Strict WER (main): a wrong form of the right word is a full error. Lenient WER: forms
  of one word count as the same sign, by the table `configs/psl_sent/sign_families.csv`, written on 1 Dec from
  the spellings only, before any model output existed. If strict and lenient lead to different conclusions, both
  are stated.
- **Reference lines, printed next to every result** (computed by the reviewer with `corpus_wer`): a model that
  always answers `that aaia(came)` scores 80.8%; always `that` 84.6%; a silent model 100%. Below 80.8% means the
  model reads signs and does not just guess.
- **The real test is tiny** (one wrong sign = 1.3 points pooled; the three folds share the same ten sentences and
  two thirds of their training data, so they are not independent repeats). So:
  - **"Arm X beats arm Y" is said only if** X's strict WER on real sentences is lower in all three folds (a tie
    is "not lower"), AND the pooled difference is at least 10 points, AND a paired bootstrap over the 30 clips
    (whole clips resampled, 10,000 times) gives a 95% range that excludes 0. Otherwise: "cannot tell with 30
    clips".
  - **Seed check:** if the two seeds of arm S on fold 1 differ by 10 points or more on that fold's real
    sentences, every comparison between arms is "cannot tell".
  - If S does not beat W by this rule, stitching has not been shown to matter here.
  - **Q1 is reported as a number with its range** over the folds, not as pass or fail.
- **Expectation, stated in advance:** with 775 signs and two training clips per sign, all arms may land near the
  80% to 100% reference lines, and the most likely answer to Q2 is "cannot tell". That would still tell us what
  is missing (more people per sign).
- Insertions, deletions and substitutions are reported separately, and the ten sentences are listed with what
  the model said, for every fold and arm.
- Nothing is tuned on these tests. A change of settings needs a dated addendum that says why, before the re-run.

## 7. Recording list

- From the sentence helper (`results/psl_sent/recording_list_v0`): (a) words with no sign that would unlock the
  most sentences; (b) the most frequent words that only one person signs.
- Final list of 50 to 100 words after stage B's sentence set is fixed. Each word is recorded by at least one
  teammate, by all three where possible, on a phone, extracted with the common extractor.

## 8. What this cannot tell

- Ten sentences from one school in Lahore, mostly two or three signs long, are not "PSL in a classroom".
- All three HFAD people perform the same dictionary. A phone in a classroom is a different picture.
- Whether the written sentences follow real PSL grammar: nobody on the team is fluent; the word order is a
  general Urdu-like order (verb last). A fluent signer should review a sample.
- Some vocabulary entries may hold more than one sign (for example `came-and-went`, `day-after-tomorrow`).
- Words with one signer (most of the dictionary): see stage B.
- PakSign is not used anywhere in this plan (no scored use, no addendum needed).

## 9. Guards and freeze

- The list of test clips per fold is written to a file first; the training code refuses to load any file on it.
- The 10 real sign sequences are written to a file; the sentence code refuses to emit them.
- Tests in `tests/` for: geometry, missing rule, cutting, joining, bottom crop, the leak guards, CTC decoding,
  strict and lenient WER on known examples, the reference lines (80.8%, 84.6%, 100%).
- The scorer is written and frozen before the run; it reads only the saved outputs of the runs.
- Freeze addendum: hashes of the plan, code, sentence file, clip index, family table and fold lists; the 788
  `hfad_m1` files; N, batch size, maximum length; the generator's sources.

## Review log (v1 -> v2, 1 Dec 2026)

Blind review by Opus 5.5 (high): "run with fixes". Taken into v2:
1. `hfad_m1` points were marked as existing; they were still being made -> reworded, freeze gate added.
2. `hfad_m1` is filmed differently (waist crop, hands out of picture) -> hips dropped (49 points), out-of-picture
   and low-visibility points count as missing, virtual bottom crop for all arms, fold named "different framing".
3. Test words are near-identical forms of one verb -> lenient WER with a family table written from spellings.
4. Decision rule -> sentence-length count corrected (six of two signs), reference lines, paired bootstrap, one
   extra seed, tie rule, expectation stated.
5. Conflict with person205's test role in `HFAD_REP12_PLAN.md` -> put to Ali, who decided on 1 Dec that the new
   model may train on person205 (section 3).
6. The generator could learn from the test sentences -> templates from general grammar only, sources logged,
   contained-run counts reported.
7. Step budget and "technical failure" were back doors -> N by GPU time on a loader-free timing run; failure defined.
8. S+M has twice the training -> stated in the arm's name and in Q2.
9. Missing rules -> cutting only on single-sign clips, sentence edges keep rest, no data-set scaling, in-between
   frames skip missing hands, flags never averaged, W and R use whole clips.
10. Stage B wording -> "no test by an unseen person"; whole-teammate hold-out and its limit.
Also taken: test 4 (training people's real sentences), unscored listing of the 3 sentences without sign lists,
mirror 1 in 10, speed 0.7 to 1.4, "S vs R tests the whole recipe", test 2 split by kind, 447 -> 422 signs,
multi-sign entries noted, terms explained. Reviewer's disclosed slip: an early folder listing may have shown
names under `data/landmarks/paksign`; no PakSign file was opened.

## Addendum 1: freeze (1 Dec 2026, about 03:45 PKT; before the timing run, before any training, before any score)

**Decisions by Ali on 1 Dec (asked in chat, his answers):** one extractor for all recogniser data = the HFAD
maintainer's; Urdu-like word order (verb last) for the written sentences, as an assumption for a fluent signer
to check; the new model may train on person205; "start".

**What was done before this freeze (all VERIFIED on 1 Dec unless marked):**
- **Freeze gate passed.** `data/landmarks/tasks_full/hfad_full/` holds 788 valid files (report: 788 "ok", frame
  count equal to the legacy file in all 788). For the 100 entries we already had, the new points are identical
  to the earlier files. A skeleton sheet of four clips was checked by eye.
- **Clip index** (`data/manifests/psl_clip_index.csv`, data helper, Fable 5.2 high): 2,505 point files; 39 real
  sentence clips marked test-only; cut points for every clip. The cut rule looks at one clip at a time. Claude
  looked at four of its check plots; the helper looked at 32.
- **Sentence file** (`psl_sentences_hfad_v0.jsonl`, sentence helper, Fable 5.2 high): 50,000 different sentences
  that use only HFAD signs; all 775 signs appear; lengths 2 to 8 (12.5% / 15.5% / 16% / 16% / 15% / 13.5% /
  11.5%); statements 32,964, questions 6,815, commands 5,324, negatives 4,897. None equals a real test sentence.
  Claude read 45 random lines of the first version and 14 short ones of this version: understandable. Two
  corrections were made before this version: letter signs were being used as the numbers two and three
  (removed), and almost no sentence had 2 or 3 signs (the share was raised; Claude knew at that time that the
  real test sentences are 2 to 5 signs long, so this choice is not blind to the test's lengths; it was made
  before any training and any score).
  - Training sentences that contain a real test sentence as a run of signs (reported, not acted on):
    `we aaein` 3, `that aaey` 3, `i(me) aaun` 1, `tm aao` 1, the other six 0.
  - **Not yet in hand:** the helper's list of the sources of its grammar rules and templates. It goes into
    Addendum 2, before the grid runs. The file itself is fixed by its hash below.
- **Code** (code helper, Opus 5.5 high) with a blind code review (Opus 5.5 high): "fix, then freeze". All 14
  findings fixed. Tests: `tests/test_psl_sent_core.py` 30 passed, `tests/test_psl_sent_torch.py` 9 passed
  (helper's run, laptop CPU). Claude ran the real script once on the real pack, sentence file and fold lists
  with the tiny test model (arm S+M, fold 1, 6 + 6 steps, CPU): it trained, decoded 2,808 test items and wrote
  its outputs; those outputs were deleted and nothing was scored (the scorer refuses test-model runs).
- **Fixed test lists** (`configs/psl_sent/folds/`): per fold 10 real sentences (test 1), 3 unscored, 2,000
  stitched sentences (test 2), 775 single signs (test 3), 20 real sentences of the training people (test 4);
  814 forbidden files per fold.
- **Pack** `psl_sent_points_v1.npz`: 2,364 clips, 170,349 frames, 20.7 MB; only the 49 points (all other
  positions are blanked).

**Choices the code makes where the plan was open (from `docs/ml/psl_sent_code_notes.md`):**
- Fold 1 holds out `hfad_m1` ("different framing"), fold 2 person205, fold 3 person255. The timing run and the
  seed check therefore use the `hfad_m1` fold.
- In-between frames: 2 + round(3 x the wrist's travel in shoulder widths), kept within 2 to 8.
- Hand size for the hand-relative copy = the largest wrist-to-point distance in that frame.
- Shift 0.2 shoulder widths; jitter 0.01; hidden hand: 3 examples in 10, for 5 to 25 frames; shoulder collapse
  and hand swap: 1 example in 20 each.
- Bottom crop: a whole hand is hidden when its wrist is below the edge (reading of "every point below it").
- Ramp-up over the first 5% of the steps; weight decay 0.01; gradient clipping 1.0.
- Test 3: a clip is right only when the output is exactly that one sign.
- No model file is saved. So a stage A model cannot be tested on anything later.

**Kept out of stage A:** the 226 real sentence videos of psl.org.pk (downloaded on 1 Dec, with permission;
being extracted). They have English, Urdu and Roman Urdu text but no sign sequence. They are reserved for
stage B, as a word-spotting test (does the output contain the words of the sentence), under stage B's addendum.

**Batch size 32, maximum length 600 frames, 2 loader workers per run, no half-precision.** N comes from the
timing run and is written into Addendum 2 before the grid starts.

**Frozen files (SHA-256).** The plan text is frozen by the git commit that contains this addendum.
- **Code:**
  - `rumooz_ml/psl_sent/__init__.py` `756e3857ba84306744238506fc21331457acb9cce3f6ad35f4fbb6f1b2a11479`
  - `rumooz_ml/psl_sent/compose.py` `40097bfeb0e2acc4de92296f25e2a959bc5bca290f6a6a077ecc7741e20fd137`
  - `rumooz_ml/psl_sent/ctc.py` `13f68cb18d8d11a120d2cdb473552ef19dba2c4a222bba886a1c1ae8d6c8bed3`
  - `rumooz_ml/psl_sent/features.py` `cd509c5387f655f4244d1c3835a3fcccf918986bf209b4c36d41bacdc120d57e`
  - `rumooz_ml/psl_sent/folds.py` `ba9deb0fcd70e97572ab10c55524b913bde983f73bfb0e09decf187381f7a30e`
  - `rumooz_ml/psl_sent/model.py` `28653a09ae7e81bd6adda18bf1d1dfac3478b6ffe07b7160609d65085383bfd7`
  - `rumooz_ml/psl_sent/pack.py` `de7d298d03131025e5570c20f27799789ff719c04904ec8c21c270de262b5bef`
  - `rumooz_ml/psl_sent/schema.py` `dce091646f9c1bd6dcdd3b09980fbb9c0698cdd3cac483261ba50787fc87a959`
  - `rumooz_ml/psl_sent/scoring.py` `4eed8ac96afa7155a7f848888ae95963ce13fb07e01460dddb87169c60014d59`
  - `rumooz_ml/metrics.py` `fc92dbbb06c3d74e47625f91b79fb95223a4a5cf7ff7c10a03b259dd7ed6505d`
  - `scripts/psl_sent/pack_points.py` `ea2e77fd0532426eb22b225519a45362d3c6ad49df1c197c46e485c5d236b7d5`
  - `scripts/psl_sent/make_test_lists.py` `edfc99eb5ef54a66d6ccd299956777ceec47c7b92739151aa9e91f1aa0d9f142`
  - `scripts/psl_sent/train_run.py` `4e46acd8674e61debe3281d73929ff26b327347432b9e4adb30a9579e357a804`
  - `scripts/psl_sent/run_grid.py` `60c9effd9c6fbb065d891f8fc22d745fab114debb1ee78cd2146e3748da402a1`
  - `scripts/psl_sent/score_runs.py` `733fffeb2d9ef41928c0f7c4af2be77a0366bc2c35b44708e3549d9482e91f4d`
- **Tests:**
  - `tests/test_psl_sent_core.py` `c9acf43fb2da876feebfdcca13a2acc36b975eda9ef2cd75d835944de9ba48d2`
  - `tests/test_psl_sent_torch.py` `1d8a1b4fada14d2a58a617a45575d6074b2fe9efdf8839b42068505e7d9e031b`
- **Lists and tables:**
  - `configs/psl_sent/sign_families.csv` `08a02fc1c8f006aa2a5e1988b72a687517e72a641112d8262647ee0e040002ae`
  - `configs/psl_sent/folds/banned_sequences.json` `6f5c6231cba1f297b1c105d72a5184b46ee73385c7036666435bc8fef4d06d1e`
  - `configs/psl_sent/folds/contained_runs.json` `3204082a6fe78145ed7231cd04fbe84d9e46134905080884f6e7880b1ade71b2`
  - `configs/psl_sent/folds/fold1_forbidden.txt` `11582625d779ebe85a5ad09f30ea634078e0beb4330f45e01751c3b1acb86afb`
  - `configs/psl_sent/folds/fold1_test2.jsonl` `fa8d1214bb45b7d3ccf76db4a838e4f2ce4925416687ac94c7eca779964f167f`
  - `configs/psl_sent/folds/fold1_tests.json` `da22fcfc389c4a4255c919f69d1ba7b9626928559946027154bee41d8a2f8e8c`
  - `configs/psl_sent/folds/fold2_forbidden.txt` `ad69d5aaf74f3c892fa58118514ff47a2eb84f77ee359e28a1d06eb4345a0f01`
  - `configs/psl_sent/folds/fold2_test2.jsonl` `615d8647bddd16f7661818c204a74ab18e2fd0b57529ef722395fe9da6aa4c2c`
  - `configs/psl_sent/folds/fold2_tests.json` `06b8073febac649565cb4691bcdd279ce5df8e1bb71cc756cdc006569e11c15b`
  - `configs/psl_sent/folds/fold3_forbidden.txt` `1ecc6da1a874150afb0ff593b58ad547e56a406d4dc21e7a2d65239d65332b07`
  - `configs/psl_sent/folds/fold3_test2.jsonl` `17dc106674be8cabec41dda7ef65a442320563da96b26716337423a3a77a7186`
  - `configs/psl_sent/folds/fold3_tests.json` `c8214242db4ffe3e3b83a32dff21e26240e2a81005a7dbfb2b02fa98424484ed`
  - `configs/psl_sent/folds/lists_manifest.json` `876026dce5a417aac4cf630f85c83aa935242badfd643c6b5a7361f8f11091de`
  - `configs/psl_sent/folds/real_sentences.json` `440624d73ce176bbde5444168139183ca88f9c56d54712130e6fc401271cf3b5`
  - `configs/psl_sent/folds/vocab.json` `83bcca479dac5d842cbea4bf31d6f1113efee12ee6909a66970a64258dea4fa6`
- **Data:**
  - `kaggle_upload/psl_sent/dataset/psl_sent_points_v1.npz` `c250ea0cf191dcac9f4eb020e8452c0b25e7f8c9ef438a5f751dc6196abb7654`
  - `kaggle_upload/psl_sent/dataset/psl_sent_points_v1_manifest.csv` `037bd004ca7370e14a94458c4e895533da49151a3e9240e4561aa56f112ab3ce`
  - `kaggle_upload/psl_sent/dataset/psl_sentences_hfad_v0.jsonl` `922909884f7f98640a035e46de0f83e6eb6e7f2f69eaeff443847217dfd32ba4`
  - `data/manifests/psl_clip_index.csv` `aa4ffee25864be77b03317912da2fd49158d7a2066868ff6b3464c761ee418bd`

## Addendum 2: N from the timing run; sources of the sentence generator (1 Dec 2026, about 04:05 PKT; before the grid, before any score)

**Timing run (VERIFIED, Kaggle kernel `alifsayali/rumooz-psl-sent` version 1, private; log in
`results/kaggle_alifsayali_rumooz-psl-sent_timing/`):** arm S, fold 1, seed 0, one Tesla T4 (the session had two
T4 and 4 CPUs), batch 32, maximum length 600, 2 loader workers, no half-precision, torch 2.11.0. In 20.0
GPU-minutes it completed **8,863 steps** (7.38 steps per second). It printed speed and training loss only (the
training loss fell from 125.6 at step 50 to 0.43 at the end, which only says that the model can learn its
training examples); it had no test loader and saved no model. 33 examples were drawn again because they were
longer than 600 frames.

**N = 8,863 steps** for every run of the grid (arm S+M: 8,863 + 8,863). Batch 32, maximum length 600, 2 loader
workers per run, no half-precision. The grid runs two trainings at a time, one per GPU; the number of steps
stays fixed, so a slower machine only makes the grid take longer.

**Sources of the sentence generator.** Addendum 1 promised the helper's own list here. The helper is still
working on the full-vocabulary file and has not sent its final report, so this is what Claude verified itself:
- The header of `scripts/psl_sent/sentences_hfad.py` states its sources: general Urdu grammar as the writer (a
  language model, not a native signer) knows it; the HFAD gloss list; the English and Urdu word lists of each
  gloss in `pk-dictionary-mapping.json`. It states that the real HFAD sentences are used only as a ban list,
  that Urdu noun genders were assigned by the writer and not checked by a native speaker, and that nothing in it
  is a claim about how Deaf people sign PSL.
- A search of all the helper's scripts shows that `pk-sentence-mapping.json` and
  `pk-synthetic-sentence-mapping.json` are opened in one place only, the ban-list loader
  (`scripts/psl_sent/sent_common.py`, class `BanList`).
- The helper's own report will be added to the project log when it arrives. If it says that any template was
  modelled on a real test sentence, the results of arms S and S+M will carry that note. The sentence file
  itself is fixed by its hash in Addendum 1, whatever the report says.

**Driver:** `scripts/psl_sent/kaggle_driver.py` is set to `STAGE = "grid"`, `N_STEPS = 8863`. It runs
`run_grid.py` (13 runs) and then the frozen `score_runs.py`. The dataset `alifsayali/rumooz-psl-sent-v1` is
unchanged since the timing run.

## Addendum 3: the sentence helper's report on its sources; a correction (1 Dec 2026, about 04:40 PKT; the grid is running, no score has been seen)

Nothing in the frozen files changes. This is the note that Addendum 2 said would be added.

**The helper's own statement (`results/psl_sent/sentences_report.md`, section 7), in short:**
- Its first brief told it to read the real HFAD sentences and take the word order from them, and it read all 14
  before the stricter rule ("templates must not come from those sentences") arrived. No template had been
  written at that time. What it had concluded from them (function words such as ka, is, gy, tha are signed;
  possessive and number stand before the noun; verb last) is the same as general Urdu grammar, and the
  templates were then written from Urdu grammar and the gloss list.
- Some templates still produce the same SHAPE as a real test sentence, because the shape is plain Urdu: subject +
  a come / go form (+ gy / tha); noun + do-command; recipient + thing + give; owner + noun + what + is.
- Steps it took: the exact real sequences are banned; bare two-sign "pronoun + come form" sentences are not
  written by the short templates; `name` is not used in the "what is your X" patterns; `apna + work` is not
  used; "me + number + thing + give" is not written.
- **So the results of arms S and S+M carry this note:** the writer of the training sentences had seen the test
  sentences once. The exact sequences are excluded, and the counts of training sentences that contain a test
  sentence as a run of signs are in Addendum 1 (8 sentences of 50,000). Arms W and R do not use the sentence
  file at all.

**Correction to Addendum 1.** It says letter signs "were being used as the numbers two and three" and treats
that as an invention. That was wrong: the maintainer's own file `pk-dictionary-mapping.json` lists "2, two"
under `v(single-handed-letter)` and "3, three" under `w(single-handed-letter)` (VERIFIED by Claude), and
Monday, Karachi and Pakistan under other letter signs. The helper had taken it from there. Removing those
sentences was more careful than needed; the frozen sentence file stays as it is (letters appear only as
letters). For stage B the mapping file's readings can be used.

**Seen in the frozen sentence file after the freeze (not changed):** 0 of the 50,000 sentences put a
religious word into a like / compare pattern (for example liking one thing "more than" a religious text). Such
sentences were removed from the full-vocabulary file (919 of 1,000,000) and will be kept out of every later file.

## Addendum 4: stage A results, and stage A2 (one change) written before it is built or run (1 Dec 2026, about 06:50 PKT)

**Stage A ran as frozen** (Kaggle kernel `alifsayali/rumooz-psl-sent` version 2, private; 13 of 13 runs, each
finished on its first attempt; N = 8,863, batch 32; the scorer confirms the same pack and the same code in every
run; outputs in `results/kaggle_alifsayali_rumooz-psl-sent_grid/psl_sent_runs/`, tables in `RESULTS.md` there).
Claude re-counted two cells by hand from the listed sentences (arm S fold 1: 22 errors of 26 = 84.6%; arm S+M
fold 1: 20 of 26 = 76.9%): they match the scorer.

| | W | R | S | S+M |
|---|---|---|---|---|
| Test 1, real sentences, unseen person: strict WER pooled | 100.0% | 97.4% | 93.6% | 88.5% |
| Test 4, real sentences, the two training people | 94.2% | 85.3% | 78.2% | 79.5% |
| Test 2, stitched sentences in written order, unseen person | 98.6% | 77.5% | 64.1% | 63.3% |
| Test 2, stitched sentences in random order, unseen person | 97.5% | 70.6% | 72.6% | 73.4% |
| Test 3, single signs, unseen person: right | 35.8% | 40.2% | 36.6% | 34.8% |

Reference lines for tests 1 and 4: always `that aaia(came)` 80.8%, silent 100%.

**Read by the rules of section 6:**
- **Q1.** No arm reads real sentences of an unseen person: every arm is above the 80.8% line (best: S+M 88.5%,
  folds 76.9% to 96.2%). Lenient counting gives the same picture (S+M 88.5%, S 91.0%).
- **Q2.** Seed check: the two seeds of arm S on fold 1 differ by 7.7 points, below 10, so comparisons may be
  made. The only comparison that passes the rule is **S+M beats W** (lower in all three folds, 11.5 points
  pooled, bootstrap range 5.1 to 18.8 points); S+M had twice the training time. Every other pair: cannot tell
  with 30 clips. S does not beat W by the rule.
- **What the other tests show.** Training on stitched sentences does teach the model to read stitched sentences
  of a person it never saw (test 2: 63% to 78% WER against 98% for the words-only arm). On single signs the
  arms recognise 35% to 40% of 775 signs from an unseen person after 20 minutes of training on two people
  (chance is 0.13%). And the real sentences of the TRAINING people are read almost as badly as those of the
  unseen person (test 4: 78% to 94%). So the main gap is not the new person; it is the difference between a
  stitched sentence and real signing.
- Fold 1 (hfad_m1 held out, "different framing") is the EASIEST fold in tests 2 and 3, not the hardest.
- The note of Addendum 3 applies to arms S and S+M.

**What the errors look like (from the listed sentences and the counts):** on real sentences the models mostly
say too little: 46 to 57 of the 78 signs are simply missing, and the output is often one sign, often the last
one of the sentence (`is` for `aap ka name what is`, `kro` for `apna(zati) work kro`).

**A likely cause, seen in one plot of a real sentence of a training person**
(`data/qc/psl_sent/segments/hard_person205_pk-hfad-1_aap-ka-nam-kya_what_-hy.png`): in the real five-sign
sentence the hand comes up once, stays up for all five signs and goes down once. In our stitched sentences
every sign brings its own "hand comes up" and "hand goes down", because the cut keeps them (the cut was made
generous on purpose). The model has learnt "one up-and-down = one sign", so a real sentence looks like one sign.

**From now on the 30 + 9 HFAD real sentence clips are a DEVELOPMENT set.** Their results and one of their plots
have been looked at, and stage A2 is designed from them. Numbers on them after this point are too optimistic as
a measure of a new sentence. The clean test that remains is the 226 psl.org.pk sentence videos (never scored,
never plotted for cut design), kept for stage B.

### Stage A2: tight joins (the only change)

- **Arms S2 and S2+M** = arms S and S+M, with one change in how signs are joined INSIDE a sentence: at an inner
  boundary a clip is cut where its signing hand is at least 60% of the way from its own rest level to its own
  highest level (measured on that clip alone, from the wrist height relative to the shoulders; the hand that
  rises more is the signing hand; if both rise, the earlier start and the later end are used). The first sign of
  a sentence keeps its start and the last keeps its end, as before. The in-between frames, the people, the
  augmentation (same ranges), the sentences, the example mix, the model, N = 8,863, batch 32 and all tests stay
  exactly as in stage A. The 60% is chosen here once and is not tuned.
- The single signs and the random-order sequences inside the arm S mix are unchanged (single signs stay whole
  cuts; random-order sequences get the same tight inner cuts as written sentences).
- **Runs:** S2 and S2+M on the three folds with seed 0, and S2 on fold 1 with seed 1: 7 runs. W, R, S and S+M
  are not run again; their stage A outputs are used for the comparisons.
- **Reading:** the same tests and the same rule. Asked in advance: (1) is S2 or S2+M below the 80.8% line on
  test 1 pooled, and on test 4; (2) does S2 beat S, and S2+M beat S+M, by the rule of section 6 (the seed check
  now uses the two S2 seeds). Test 2 keeps its stage A lists (joined the old way), so S2 may do worse there;
  that is reported, not judged.
- **Expectation:** if the cause above is right, the number of missing signs on real sentences should fall
  clearly. If it does not fall, the cause is something else (for example how short and reduced real signs are),
  and the next step is real continuous data, not more stitching tricks.
- The code change gets tests and a blind review of the difference before a second freeze (Addendum 5).

## Addendum 5: freeze of stage A2 (1 Dec 2026, about 07:25 PKT; before any A2 training and any A2 score)

- **Built as Addendum 4 says** (code helper, Opus 5.5 high), then a blind review of the difference (Opus 5.5
  high): "fix, then freeze". It found no fault in the training code and confirmed independently that arms W, R,
  S and S+M are unchanged (the frozen `compose.py` of commit a8b7b16 and the new code give the same recorded
  examples). All its findings are fixed: the scorer refuses S2 runs when the stage A outputs are not given; it
  checks that the two groups of runs differ only in `compose.py`, `train_run.py` and `tight.py`; comparisons
  between two stage A arms stay under stage A's own seed check, comparisons with S2 or S2+M use the S2 seeds;
  the Kaggle driver runs only the 7 new runs. Tests: 39 + 10 pass.
- **Details of the tight cut fixed here (not in Addendum 4's text):**
  - A hand's rest level = the median wrist height over the frames outside the clip's existing cut when there
    are at least 3 such frames, otherwise the lowest 10% of the clip. Top = the highest value inside the cut.
    The hand that rises more is the signing hand; the other hand counts when its rise is at least half of
    that. A clip falls back to its existing cut when nothing qualifies or fewer than 4 frames remain.
  - **Decision before any A2 result:** a wrist that is outside the picture or has visibility under 0.5 is placed
    at the bottom edge of the picture when the rest level and the height curve are computed. Without this,
    `hfad_m1` (resting hand below the picture) got much tighter cuts than the other two people (median 0.54 of
    the existing cut against 0.70; reviewer's measurement). With it: `hfad_m1` 0.67, person205 0.70, person255
    0.69; median tight length 1.20 s, 1.17 s, 1.40 s; shortest 6, 9, 8 frames; no clip falls back (helper's
    measurement on all 2,325 single-sign clips).
  - The first clip of a sentence runs from the clip's start to its tight end, middle clips from tight start to
    tight end, the last from its tight start to the clip's end.
- **Seed checks, as now coded:** S2-against-S and S2+M-against-S+M are judged with the S2 seed check only (the
  two S2 runs on fold 1), as Addendum 4 says.
- **Run:** new private dataset `alifsayali/rumooz-psl-sent-a2-data` (same pack and same sentence file as stage A,
  by hash; new code zip) and new private kernel `alifsayali/rumooz-psl-sent-a2`: `run_grid.py --stage A2`, 7
  runs, N = 8,863, batch 32, maximum length 600, 2 workers per run. Scoring on the laptop with
  `score_runs.py --runs <A2 runs> --also <stage A runs>`.
- **Frozen files that changed or are new (SHA-256):**
  - `rumooz_ml/psl_sent/tight.py` `afb85542df2d30041af98e597ac7c673d73b964c2631d7506fb3ee381339aa50`
  - `rumooz_ml/psl_sent/compose.py` `3ede1a93fdf51b5d7ca8c5f69309226aefd31dc1347badc3978b83ebc432a1b3`
  - `scripts/psl_sent/train_run.py` `11caa3fc065ff7e681606f3d8b94fdc91ef49221acb4b03a598848d794561e92`
  - `scripts/psl_sent/run_grid.py` `989f4dcb0ed8a095347db004225794febc22a9ba924cb53dbc1478c90545f7e2`
  - `scripts/psl_sent/score_runs.py` `e41ce9bb7809db645eaa169e11f70d3db21130691963898dbe8b9ea4cee40737`
  - `tests/test_psl_sent_core.py` `42d74fdf93a8c5fbbf9e393ff853127274f9f8d6c1c8e9809c775c14a4de3749`
  - `tests/test_psl_sent_torch.py` `11ef3768d3fe45ca9ff5ea79f7f4db7df9242248d42c0be11ea5f1bfc2cc544d`
  - `tests/psl_sent_stageA_digests.json` `a5b455b72976b0a7596511a9fa421e91ac5ddd132802a26867c4fd7206abb49b`
- **Unchanged since Addendum 1 (SHA-256, for the record):**
  - `rumooz_ml/psl_sent/pack.py` `de7d298d03131025e5570c20f27799789ff719c04904ec8c21c270de262b5bef`
  - `rumooz_ml/psl_sent/features.py` `cd509c5387f655f4244d1c3835a3fcccf918986bf209b4c36d41bacdc120d57e`
  - `rumooz_ml/psl_sent/folds.py` `ba9deb0fcd70e97572ab10c55524b913bde983f73bfb0e09decf187381f7a30e`
  - `rumooz_ml/psl_sent/schema.py` `dce091646f9c1bd6dcdd3b09980fbb9c0698cdd3cac483261ba50787fc87a959`
  - `rumooz_ml/psl_sent/scoring.py` `4eed8ac96afa7155a7f848888ae95963ce13fb07e01460dddb87169c60014d59`
  - `rumooz_ml/psl_sent/model.py` `28653a09ae7e81bd6adda18bf1d1dfac3478b6ffe07b7160609d65085383bfd7`
  - `rumooz_ml/psl_sent/ctc.py` `13f68cb18d8d11a120d2cdb473552ef19dba2c4a222bba886a1c1ae8d6c8bed3`

## Addendum 6: stage A2 results (1 Dec 2026, about 08:30 PKT)

**Ran as frozen** (kernel `alifsayali/rumooz-psl-sent-a2` version 1, private; 7 of 7 runs done; every clip got a
tight cut, no fallback). Scored on the laptop with the frozen scorer together with the stage A outputs:
`results/psl_sent/stage_a2/RESULTS.md`. The scorer confirms: same pack in all 20 runs; the code of the two
groups differs only in `compose.py`, `tight.py` and `train_run.py`. Claude re-counted one cell by hand (S2,
fold 1: 20 errors of 26 = 76.9%): it matches. **Clock correction:** Addendum 4 was written at about 06:40 and
Addendum 5 at about 06:55, not at the times printed in them.

| Strict, pooled over the 3 folds | S | S2 | S+M | S2+M |
|---|---|---|---|---|
| Test 1, real sentences, unseen person: WER | 93.6% | 91.0% | 88.5% | 87.2% |
| Test 1: missing signs, of 78 | 57 | 49 | 46 | 45 |
| Test 4, real sentences, the two training people: WER | 78.2% | 65.4% | 79.5% | 69.9% |
| Test 4: missing signs, of 156 | 85 | 71 | 89 | 66 |
| Test 2, stitched (old joins), written order: WER | 64.1% | 59.8% | 63.3% | 62.0% |
| Test 3, single signs, unseen person: right | 36.6% | 42.3% | 34.8% | 39.2% |

Seed check for S2 (fold 1, two seeds): 3.8 points apart, so comparisons may be made.

**The two questions asked in advance:**
1. Below the 80.8% line? On test 1 (unseen person): **no** (S2 91.0%, S2+M 87.2%). On test 4 (training people):
   **yes** (S2 65.4%, S2+M 69.9%; stage A's S and S+M were at 78.2% and 79.5%).
2. Does S2 beat S, and S2+M beat S+M, by the rule of section 6? **Cannot tell with 30 clips**, for both, strict
   and lenient.

**What this says, within the limits of a development set:**
- The expectation written in Addendum 4 was that missing signs on real sentences would "fall clearly" if the
  rise-and-fall explanation was right. For the unseen person they did not (57 -> 49, 46 -> 45). So that
  explanation is at most a part of the story for a new person.
- For the people the model trained on, tight joins did help on real sentences (about 10 to 13 points, fewer
  missing signs). No rule was written for test 4, so this is a description, not a verdict.
- Single signs of an unseen person did not suffer; S2 has the highest share (42.3%; 65.7% on fold 1).
- In every table the folds differ more than the arms do. Fold 1 (trained on the two full-length people, tested
  on `hfad_m1`) is the best fold: S2+M reaches 69.2% WER on its real sentences and writes outputs such as
  `aap ka is` for `aap ka name what is` and `we jaein gy walk` for `we jaein gy`.
- **Conclusion kept from Addendum 4:** the stitching recipe is not what holds the unseen-person result back.
  With two people per sign, the model does not carry over to a third person's real sentences. The next step is
  more people per sign and real continuous signing, not more changes to the joins. No further run on the HFAD
  real sentences is planned without Ali.

## Addendum 7: stage B, real sentences mixed with stitched ones (v2, 1 Dec 2026, about 14:00 PKT; NOT frozen)

Written before any stage B training and any stage B score. It replaces the short stage B paragraph of section 3.
v1 was reviewed blind (Opus 5.5 high): "run with fixes". All must-fix points are in v2 (review log at the end).

**Why.** Stages A and A2 showed: the model reads people it has seen far better than a new person, and stitching
alone does not teach it real flowing signing. Ali's instruction of 1 Dec: mix real and stitched sentences, make
variations of the real videos and train on them too, so that the model learns that the hand coming up and going
down in a stitched sentence is not a sign. He said he has the permission of the CSLRPSL2024 authors.

### B.1 Data (everything from the common extractor)

- **psl.org.pk dictionary, single signs:** all categories except "sentences", being downloaded and extracted on
  Kaggle in 21 chunks (videos deleted after extraction). Each video shows the sign twice; each repetition becomes
  one clip (a video that does not split cleanly stays one clip). One person per word.
- **HFAD single signs:** 775 entries x 3 people (as in stage A).
- **CSLRPSL2024 (real sentences, used with the authors' permission, Ali 1 Dec 2026):** 652 clips of 14 sentences
  (20 to 62 clips each), many people; 652 of 652 valid.
  - **Labels:** one label per sentence, from the read-me's English line "without grammar" (sign order), in
    `configs/psl_sent/cslr_glosses.csv`. It is one line per sentence, not a transcription of each clip, and the
    read-me's Urdu line disagrees with it in 6 of 14 rows (S1 word order, S3 no "drink", S5 no "or", S6 no
    "use", S13 a copy of S12, S14 "read write" instead of "school go"). Choices made here, before any training:
    S1 is labelled `door shut` (verb last, like every other row); "watch" is the lemma `see` (the word table's
    `watch` is a wristwatch); "close" is the HFAD sign `shut`; "home" is `house`; "me" and "I" are `i (me)`;
    "Do / Did / Are" at the start is one question sign, lemma `what` (not confirmed: in the one video Claude
    looked at, the signer starts with an open-hand question gesture). **S14 is treated as disputed.**
  - **People cannot be held out.** The clip numbers do not name people (Claude's check found no relation, but it
    has no positive control, so it proves little). No "new person" result is claimed on this set. Each sentence
    was also filmed mostly at one picture size, so a model could tell sentences apart by the camera set-up.
- **psl.org.pk sentences:** 226 videos of 224 sentences, each signed twice, by the dictionary's own signers.
  **Not used for training in stage B** (they have no sign sequence; the helper's keyword guesses are in English
  word order and leave out function signs). All of them are a test. Ali allowed splitting them; that is kept
  for a later stage with real labels. All 14 CSLRPSL2024 sentences have a twin among them.
- **HFAD real sentences:** 39 clips (30 with a sign list): development test only, never trained on.

### B.2 Labels and vocabulary

- One output per **lemma** of the word table that has at least one single-sign clip (words, numbers, letters; no
  brand names or famous people), plus the HFAD forms without a match, plus the label words of CSLRPSL2024 that
  have no sign in either dictionary (`cslr:` tokens; they exist only in real sentences).
- **Freeze gate:** every label lemma that is not a `cslr:` token has at least one valid single-sign clip.

### B.3 Held-out sets and tests, fixed before any training

- **Three held-out sets of three sentences** (a sentence held out = none of its clips in training):
  - **R1 (main): 7 `what you tv see want` (62 clips), 8 `what you english speak know` (61), 12 `what you hungry`
    (20).** New words, that is words in no real training sentence: tv, see, english, speak, know, hungry.
  - **R2: 1 `door shut`, 10 `i (me) house come`, 15 `you understand`** (109 clips). None starts with `what you`.
    New words: door, shut, house, come, understand.
  - **R3: 4 `what you ready`, 13 `what i (me) water drink go`, 14 `what you school go`** (104 clips). New words:
    ready, water, go, school. Sentence 14 is reported apart because its label is disputed.
- **The sentence writer never emits any of the 14 labels**, with or without the leading `what`, neither as a
  whole sentence nor as an unbroken run inside a longer one (the reviewer found `you hungry` inside 215 of the
  one million written sentences and `you school go` inside 27). Word pairs such as `tv see` stay allowed, or
  the sentence could not be put together at all; their counts are reported.
- **Test 1, new sentences:** the three held-out sentences of the set. Measures, per sentence and as the plain
  average of the three sentences (and pooled, for the record):
  - **content WER (main):** WER on the part after the opening `what you` or `what`, with the same opening
    removed from the output when it is there;
  - **new-word recall:** how many of the set's new words appear in the output of their sentence;
  - full WER, the share of clips read exactly right, and the **share of outputs that are exactly one of the
    training labels** (a memorised answer).
  - Reference lines printed next to it: a silent model (100%); the best answer built from the training labels;
    the best fixed answer of all.
- **Test 1b:** the psl.org.pk twins of the held-out sentences (other signers): what the model outputs, with word
  spotting. Listed, no rule.
- **Test 2, known sentences:** 20% of the clips of each training sentence, drawn once with a fixed seed, are
  kept out. Arm B0 has never seen these sentences and B1 has, so B1 doing better here is expected and is not a
  finding.
- **Test 3, psl.org.pk sentences (all 226 videos):** word spotting against the guessed content words (recall
  and precision). The 14 twins are reported apart. Rough: the guesses were never checked against the videos.
- **Test 4, HFAD real sentences:** as before, labels mapped to lemmas; development number.
- **Test 5, second repetition:** for 300 dictionary words drawn once (never a word of the CSLRPSL2024 labels),
  the second repetition is kept out: share right. Same person; it only shows that the signs are learnt.

### B.4 Arms and runs

- **B0, stitched only:** written sentences from the full-vocabulary generator with tight joins as in stage A2,
  single signs and random-order sequences in the mix (3 : 1 : 1). No real sentence. Because the writer never
  emits any of the 14 labels, one B0 model serves all three held-out sets.
- **B1, mixed (Ali's recipe):** 3 examples in 10 are real CSLRPSL2024 training clips of the set's 11 training
  sentences (a sentence is drawn first, then one of its clips); the other 7 as B0.
- Every example of both arms gets the stage A augmentation, with two changes: mirror for 1 example in 4 (83 of
  the 652 real clips find the left hand more often than the right), and a real clip gets one speed change of
  0.8 to 1.25 for the whole clip.
- Same model and loss as stage A; the output layer is as wide as the vocabulary; points packed as the 49 points
  at 25 frames per second. **Each run saves its model.**
- **Runs (6):** B0 with seeds 0 and 1; B1 on R1 with seeds 0 and 1; B1 on R2 and on R3 with seed 0.
  N = the steps arm B1 (R1) completes in 40 GPU-minutes in a timing run without any test loader.

### B.5 How it is read

- **"B1 beats B0 on new sentences" is said only if**, on R1, both B1 seeds are below both B0 seeds on content
  WER in each of the three sentences, and the average difference is at least 10 points. Three sentences cannot
  give a statistical range and none is claimed. R2 and R3 are reported the same way with one seed each, as a
  check that R1 is not a lucky choice; R2 is the hardest reading of the idea, because nothing can be gained
  from a memorised opening.
- **Is it reading or reciting?** B1 sees each real training clip several hundred times, so it will learn the 11
  training sentences by heart. Reading shows in the new-word recall and in a low share of memorised answers.
- **Expectation, written in advance:** if B1 finds the new words of the held-out sentences clearly more often
  than B0, the professor's idea works once real signing is in the mix. If B1 mostly answers with training
  sentences, 11 real sentences are too few, and the next step is more different real sentences (the team's
  own recordings).
- **Not measured by any test here:** a person the model has never seen, signing in front of a phone. For the
  defence one teammate, never used in training, should record the sentences on a phone; that recording is the
  real demo test.
- The code for stage B is a rewrite of the training and scoring scripts with its own tests and a blind review.

### Review log (v1 -> v2)

Taken from the blind review: (1) sentence 7 labelled with the wristwatch sign -> `see`; (2) the ban blocked
nothing -> runs of all 14 labels banned; (3) all 14 sentences have psl.org.pk twins -> psl.org.pk sentences are
test only, twins apart, test 1b; (4) sentence 14's label disputed -> moved out of the main set and reported
apart; (5) the rule rewarded a memorised opening and its bootstrap treated 106 clips of 3 sentences as
independent -> content WER, new-word recall, per-sentence rule, no bootstrap, three reference lines; (6)
memorisation check and two more held-out sets sharing B0; (7) label fixes (`shut`, `i (me)`, S1 order) and the
chosen line named, noisy rows listed; (8) arm B2 dropped (guessed labels are in English order); (9) splits by
sentence id, test 5 never on label words, clip `SS629` to be fixed in the clip list; (10) the person check has
no positive control -> claim weakened, camera set-up named as a limit; (11) models are saved. Also taken: the
pack at 25 fps with 49 points, the freeze gate on label lemmas, vocabulary rule stated, the "B1 better on test 2"
line marked as expected, the demo recording.

## Addendum 8: freeze of stage B (2 Dec 2026, about 21:40 PKT; before the timing run, before any stage B training and any stage B score)

Addendum 7 (v2) is the plan of stage B; from here on its text and the files below are frozen.

- **Built as Addendum 7 says** (code helper, Opus 5.5 high), then a blind code review (Opus 5.5 high; started
  1 Dec, cut off by the usage limit, done again from the start on 2 Dec): "fix, then freeze". All its findings
  are fixed: a run refuses to start when the lists, the vocabulary or the sentence pool were made for another
  pack, or when the freeze gate is not passed; the HFAD sign `me` is the lemma `i (me)` and the ban covers the
  synonyms (`me house come`, `i house come` ...); the model is saved before decoding; the missing-point rule is
  applied before the 25 fps resampling; a dictionary video that did not split into two repetitions is used only
  as a single sign; one command rebuilds every input (`scripts/psl_sent/b_rebuild_all.py`). Details:
  `docs/ml/psl_sent_code_notes.md`. Tests: 83 pass, 1 skipped (stage A and A2 tests included, unchanged).
- **Two changes by Claude after the review, before any run (not reviewed blind; each checked by its output):**
  - Six older dictionary point files (`first`, `student`, `teacher`, `do`, `wait`, `walk`) were bit for bit the
    same as the chunk's `_v1` file of the same word, under another file name, so those six videos were in the
    clip list twice; `teacher` was a test-5 word with its twin in training. `b_clip_index.py` now drops an older
    file when a chunk holds its word id in the same category (6 dropped; 6,230 -> 6,224 videos). Side result:
    the extraction on Kaggle and the earlier one on the laptop give identical points for these six.
  - `b_identical_videos.py` (a record, it changes nothing): **28 groups of dictionary videos have identical
    points although the site gives each its own video address** (`configs/psl_sent/b_identical_videos.csv`).
    7 are the two "variants" of one word (the same file twice); 21 carry two different words, mostly one place
    written two ways (`gulberg` / `gulberg (lahore)`), and a few that look like mistakes of the site (`beach` /
    `fishing`, `carve` / `catch`, `coriander` / `coriander powder`, `noon` / `noon ghunna`). **Decision, before any
    run:** nothing is removed. The model cannot tell the two words of such a pair apart; none of them is a
    label word of CSLRPSL2024, so tests 1, 1b and 2 are not touched. Two test-5 items have such a twin in
    training under the other word (`gulshan e iqbal`, `phuleli`): **test 5 is reported on all 300 items and on
    the 298 without these two.**
- **Data as rebuilt on 2 Dec, 21:18 to 21:28 PKT, after the last chunk (counts from the rebuild's own output):**
  - psl.org.pk dictionary: 6,397 videos of 77 categories extracted on Kaggle in 21 chunks, every chunk checked
    on the laptop (zip test, counts): no gaps. The site refused 17 videos (403) and 2 entries have no video.
    Left out: 173 videos of names or brands. **6,224 videos used; 6,118 split cleanly into two repetitions;
    12,342 clips.** The 106 that did not split are single-sign examples only. Cross-check with Waleed's own cut
    (his first zip only): of 3,050 videos that both cut into two, 3,043 agree on where the signs are.
  - HFAD single signs 2,301 clips; CSLRPSL2024 652 clips; psl.org.pk sentences 452 clips (226 videos, each
    cut into its two repetitions, 226 of 226 cleanly); HFAD real sentences 39 clips.
  - **Pack:** 15,786 clips, 1,906,730 frames at 25 frames per second, 162.4 MB.
  - **Vocabulary: 6,406 outputs** (5,679 only in the dictionary, 302 only in HFAD, 419 in both, 6 `cslr:`
    tokens that exist only in real sentences). **Freeze gate passed:** every label word that is not a `cslr:`
    token has a single-sign clip (the last two, `door` and `water`, came with chunks 20 and 21).
  - **Lists:** R1, R2, R3 and their new words exactly as in Addendum 7. Test 2: 130 clips (102 for a run on R1).
    Test 5: 300 words drawn from 5,997.
  - **Written sentences:** 100,000 per seed (seeds 0 and 1); the ban dropped 77 and 84. A check outside the
    code found no label, with or without its leading `what`, as a run inside any of the 200,000 sentences.
    Pairs of label words that stay allowed, counted in the 200,000: `what you` 990, `see want` 848, `house
    come` 703, `school go` 702, `i (me) house` 227, `water drink` 178, `you school` 176, `english speak` 142,
    `i (me) water` 132, `tv see` 111, `drink want` 83, `you english` 36, `you tv` 13; never: `you pass`,
    `speak know`, `what i (me)`, `drink go`.
- **Correction to Addendum 7:** it says all 14 CSLRPSL2024 sentences have a twin among the psl.org.pk
  sentences. By the rule now coded (a twin is used only when it is the single best match and at least half of
  the words agree) **11 have a usable twin**: sentence 2 has two equally good candidates, 9 and 13 only weak
  ones. Of the held-out sentences only 13 (set R3) has no twin for test 1b. The twins of 7 and 8 are looser
  ("Do you like to watch TV?", "Do you speak English?"). psl.org.pk sentences stay a test only, as written.
- **A trial with real data on the laptop** (2-layer test model, CPU, run from an unpacked copy of the Kaggle
  code zip outside the repository): timing mode, B1 on R1 and B0 all finish. B1 on R1 trains on 407 real clips
  (the 509 clips of its 11 sentences minus 102 of test 2) and draws a real clip 3 times in 10 (371 of 1,256
  examples in the timing trial); 1,036 clips are locked away from it (143 held out, 102 test 2, 452 psl.org.pk
  sentences, 39 HFAD sentences, 300 test 5); B0 has all 652 real clips locked away. No score was looked at.
- **Run:** private dataset `alifsayali/rumooz-psl-sent-b-data` (the pack and a zip of the code, lists, pools
  and this plan) and private kernel `alifsayali/rumooz-psl-sent-b` (`scripts/psl_sent/b_kaggle_driver.py`).
  First the timing run (arm B1, set R1, 40 GPU-minutes, batch 32, maximum length 600, 2 workers, no mixed
  precision, no test loader): N goes into the next addendum before the six runs start. Then `b_run_grid.py`
  with N. Scoring on the laptop with `b_score_runs.py`.
- **Not tested before the run:** the GPU path and the loader workers of the stage B scripts. The timing run is
  their first test; if it fails for a technical reason it is fixed and run again, and that is recorded.
- **Frozen files (SHA-256):**
- **Stage B code:**
  - `rumooz_ml/psl_sent/b_compose.py` `1cdcc6c8273f79fc002dd207269dfdde4c614dbcacb69b8bcd044d2e03825c53`
  - `rumooz_ml/psl_sent/b_data.py` `76a83b4fea4de49892c3ffa65245b9dbd786841d1285df5ca759667304c5c766`
  - `rumooz_ml/psl_sent/b_io.py` `b3f439d14aec5f416c30b0100cf4eec3f192a07c9c304108d451956df2f93553`
  - `rumooz_ml/psl_sent/b_labels.py` `7a867714359adbdd8829c5fe1842e0953668a9759c99cb834d62e1670a2ad0a7`
  - `rumooz_ml/psl_sent/b_packing.py` `6b1b6030be36abc19007bdc700047544f869b1caef834860e9cf5c1b34191965`
  - `rumooz_ml/psl_sent/b_reps.py` `d4cad6c328eb5a39362ee107e7989b8685c1097cfb6323923f8a6dd90aacba62`
  - `rumooz_ml/psl_sent/b_scoring.py` `d83ee00bec04c01baf178e09ca3f04f581bfdbebac67ae85706730b097d46155`
  - `rumooz_ml/psl_sent/b_vocabulary.py` `425251950cb79e81537c2bb3d1805208054e8715781572c71cd2466adbd5f7c7`
  - `scripts/psl_sent/b_clip_index.py` `6f22e2b33401a75a736b78f0d9c3c8603b3718fffc2db1d136ba8a012142ebfa`
  - `scripts/psl_sent/b_crosscheck_reps.py` `77cefe79a8430e2611eb85de34c02e30a44407ee6816a4cb0cc8934e52e39c0f`
  - `scripts/psl_sent/b_identical_videos.py` `86b00a904f070a98a23aed68a2c8556fd72deddda7ec05e555e58e938dee10f8`
  - `scripts/psl_sent/b_kaggle_driver.py` `43a0d59a147a0f0422d09539afbd41c840cebb7639a10277d28b2d7cd90ec76e`
  - `scripts/psl_sent/b_make_test_lists.py` `9edc2048f9f15611cd1e9d62ada01286927df81ac277a50e04bdcb0c219aacdc`
  - `scripts/psl_sent/b_pack.py` `f01d55b809ab6fc9f0525c3fc373541fa013205a37cbc57353245d9e553f7b5a`
  - `scripts/psl_sent/b_rebuild_all.py` `0ee15ad03ad330d6abd6950f428e669b82fd062434c2223bdbbc926d7176364b`
  - `scripts/psl_sent/b_run_grid.py` `8bc7085d8df0f049f4076eccef33b6c6b3e83c9e91b7dafad6d9a5672198b845`
  - `scripts/psl_sent/b_score_runs.py` `e4265d1f6504988ebd3793291d8c8e8bb1bd66b9e6a68bddbf51812b3ebd1675`
  - `scripts/psl_sent/b_sentence_pool.py` `2ea4491d56feead0a4435a680122cbe6bd4bb35718276f57723830d430bb8675`
  - `scripts/psl_sent/b_train_run.py` `b371cffe9982d5ca72e2db8b029c9a5fbc4cd79700535a8bc1415eb766495b8f`
  - `scripts/psl_sent/b_vocab.py` `fbc8a3264d7711b546c76c9098ce6054f5c50809a0786af04b4d2446c175b138`
- **Stage A / A2 code used unchanged:**
  - `rumooz_ml/psl_sent/features.py` `cd509c5387f655f4244d1c3835a3fcccf918986bf209b4c36d41bacdc120d57e`
  - `rumooz_ml/psl_sent/model.py` `28653a09ae7e81bd6adda18bf1d1dfac3478b6ffe07b7160609d65085383bfd7`
  - `rumooz_ml/psl_sent/pack.py` `de7d298d03131025e5570c20f27799789ff719c04904ec8c21c270de262b5bef`
  - `rumooz_ml/psl_sent/tight.py` `afb85542df2d30041af98e597ac7c673d73b964c2631d7506fb3ee381339aa50`
  - `rumooz_ml/psl_sent/schema.py` `dce091646f9c1bd6dcdd3b09980fbb9c0698cdd3cac483261ba50787fc87a959`
  - `rumooz_ml/psl_sent/ctc.py` `13f68cb18d8d11a120d2cdb473552ef19dba2c4a222bba886a1c1ae8d6c8bed3`
  - `rumooz_ml/psl_sent/compose.py` `3ede1a93fdf51b5d7ca8c5f69309226aefd31dc1347badc3978b83ebc432a1b3`
  - `rumooz_ml/psl_sent/scoring.py` `4eed8ac96afa7155a7f848888ae95963ce13fb07e01460dddb87169c60014d59`
  - `rumooz_ml/psl_sent/folds.py` `ba9deb0fcd70e97572ab10c55524b913bde983f73bfb0e09decf187381f7a30e`
  - `rumooz_ml/metrics.py` `fc92dbbb06c3d74e47625f91b79fb95223a4a5cf7ff7c10a03b259dd7ed6505d`
- **Sentence writer:**
  - `scripts/psl_sent/sentences.py` `c3ee6b4c731730557fc0af2536945ed0aead22a4b5702ff3946ed40f0ab8013e`
  - `scripts/psl_sent/sent_common.py` `61a09a07a803ceae62b1c67f378ebae39ed1afe5b3372ae14217ba8e8a0072b2`
  - `scripts/psl_sent/sent_lexicon.py` `71dd778511722f3c999c2d667a62d58a07daeb87d2f6d8adda5d6fbf8254887f`
  - `scripts/psl_sent/sent_vocab.py` `53e068cb32a2f6f05d7990d8569fa9c85d20fb8d92d235bfe945920a65487a05`
- **Tests:**
  - `tests/test_psl_sent_b_core.py` `1783a8d03b35f6a9debce2ac12b89d5f5d0f353233e1c9e1c32d99d4ff0f73ce`
  - `tests/test_psl_sent_b_torch.py` `f31daa93571de4ec7586d6bd1e317613091b4886aae83474d8af44310d217435`
  - `tests/psl_sent_b_probe.py` `1106e029dc873170acdca0c4e484d5e9e80e95079cdbaa7f475ba7f7f4d60408`
- **Labels, vocabulary, lists, pools:**
  - `configs/psl_sent/cslr_glosses.csv` `277000da3938bfd7b2e11396b829e3de8adb6307b44f173cc802240f35a79f5a`
  - `configs/psl_sent/b_vocab.json` `11842f803bc7030afd1afdcefecdec3ffddcdff274e230900f16ec2640143c0b`
  - `configs/psl_sent/fesf_cslr_twins.csv` `1250398126a482d186dd3a0557e499f0ef052ec9913db89fac25e11b68376bd9`
  - `configs/psl_sent/b_identical_videos.csv` `9c7ca08d83ba1b3c22a9afb898fdc1f59f6b7c17b3a5f59dfa705788a68b36a7`
  - `configs/psl_sent/b_folds/b_sets.json` `5fa34d48610bcc93e57ea8bba1075c3292916f4f8f5ad774d6e3abf4fafe8ed4`
  - `configs/psl_sent/b_folds/b_test2.json` `863f2a65ed1b4ee4e016af8e5f94eb476de55680d9232baf91a7041f0c27a93d`
  - `configs/psl_sent/b_folds/b_test5.json` `41cb71b661efd3623f49443a0fa75b9ebefcfdc4ef6570b936b673523ec1a6ef`
  - `configs/psl_sent/b_pools/b_pairs.json` `6ad73c5d51f2968009578e19082bbed117251d94f8171ff8552e095660434c88`
  - `configs/psl_sent/b_pools/b_pool_seed0.json.gz` `101dc67dd22065e58ad813c4be15744b12cbbae879f6b6ba42177e93f5231eb0`
  - `configs/psl_sent/b_pools/b_pool_seed1.json.gz` `98304a43e2bde1868352f29f5e966c6f1e364ab72825eff926ad415e5da884b3`
- **Data:**
  - `kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz` `3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5`
  - `kaggle_upload/psl_sent_b/psl_sent_b_points_v1_manifest.csv` `ae99fb76389ee790af17b1e106e71d97d1425537ce32606d80f198a7d111f060`
  - `data/manifests/psl_b_clip_index.csv` `75bf2c653a07df81fcc02e63d963e519cb54825beb5eb0fd33436ce12bab7494`
  - `data/manifests/psl_word_table.csv` `2f22f5b88a007ad0788b8fb18777e9d27a43d7423c25888dd745aaa5829d4b95`

## Addendum 9: the timing run and the six runs in one Kaggle session (2 Dec 2026, about 23:05 PKT; before any stage B training and any stage B score)

- **What happened.** The timing kernel (version 1, timing only) was pushed at 21:37 and was still waiting in
  Kaggle's queue at 23:01 (84 minutes); it has not started, so nothing of stage B has run. Checked: the weekly
  GPU allowance of the account is 4.28 h used of 30 h (`kaggle quota`); no other session of ours is running; a
  tiny test kernel without GPU started within seconds (22:59); a tiny GPU test kernel pushed at 22:49 is still
  queued as well. So Kaggle has no free GPU for the account at the moment. It is not our code or data.
- **Change (procedure only).** Addendum 8 says N goes into an addendum before the six runs start. With two
  sessions that means waiting in this queue twice, with the laptop awake in between. Instead the driver now
  does both in one session (`STAGE = "both"`): the timing run as written (arm B1, set R1, 40 GPU-minutes, batch
  32, maximum length 600, 2 workers, no test loader), then `b_run_grid.py` with **N = `steps_done` of
  `timing.json`, read by the driver itself**. If the timing run completes fewer than 2,000 steps the driver
  stops (a broken GPU session). Nobody sees a result or chooses anything between the two parts; N is recorded
  in the results addendum.
- **Not changed:** every frozen file of Addendum 8 except the driver. New SHA-256 of
  `scripts/psl_sent/b_kaggle_driver.py`: `bd8843d89db8fe7cbe7884100a2df2575ed66ee17e5a53e717de4dec828d46b7`. Same dataset `alifsayali/rumooz-psl-sent-b-data`; kernel
  `alifsayali/rumooz-psl-sent-b` version 2 (private).
- **Expected after the queue:** about 45 minutes for the timing part, then about 2.5 hours for the six runs
  (two GPUs, three rounds).

## Addendum 10: first GPU session stopped at once; real clips varied strongly (3 Dec 2026, about 00:35 PKT; before any stage B training step and any stage B score)

- **The first GPU session did nothing.** The combined kernel of Addendum 9 (pushed 2 Dec 23:03) got a GPU on
  3 Dec at 00:12 PKT, after 68 minutes in the queue, and stopped after 30 seconds: `REFUSED: sentence pool
  .../b_pool_seed0.json.gz missing`. Cause: Kaggle unpacks an uploaded `.zip` and also the `.gz` files inside
  it, so the two pools arrived as `b_pool_seed0.json` and `b_pool_seed1.json`. No training step ran and no
  result exists. The laptop trial could not see this: it ran from a copy of the zip that the laptop unpacked.
  - **Fix:** the code archive is uploaded as `psl_sent_b_code.bin` (the same zip under a name Kaggle leaves
    alone); the driver unpacks it itself and checks that the pools, lists, labels and scripts are there
    before it starts anything.
  - **Rehearsal:** the driver has a stage `cpu_rehearsal` (no GPU; sessions without GPU start within seconds):
    the same path on Kaggle with the 2-layer test model for 1 minute, then two runs of 20 steps with the real
    model. It only proves that the session, files and scripts work; its outputs are never scored.
- **Kaggle's queue.** Kaggle's Product Feedback forum has nine reports from the last six days of GPU T4 x2 batch
  sessions staying "Queued" for hours or days on some accounts, with unused allowance and working CPU sessions
  (for example discussion 762965); no answer from Kaggle staff was seen. With Ali's OK ("test wanias") a tiny
  GPU test kernel without data was pushed on the teammate account `wania1` at 00:02; it was still queued at
  00:12. So both accounts wait; the session of `alifsayali` did start after 68 minutes.
- **Change of the training recipe of arm B1, on Ali's instruction (3 Dec, about 00:00: "augment it alot
  too"), made before any stage B training:** a real training example is varied much more strongly, so that the
  about 400 real clips of a run do not come back in the same form a few hundred times.
  - **Time warp:** the clip is cut into 1 to 4 stretches (at most one per 8 frames), each played at its own
    speed 0.7 to 1.45 (before: one speed 0.8 to 1.25 for the whole clip).
  - **1 in 2** real examples is that clip alone.
  - **1 in 4** is **two real clips of two different training sentences**, joined like stitched signs; the label
    is the two labels one after the other.
  - **1 in 4** is the real clip with **1 or 2 stitched single signs before or after it**; the label is extended
    by those signs.
  - Then width and height are each stretched by up to 12 %, and the whole-example augmentation runs with wider
    settings: size 0.75 to 1.25 (was 0.85 to 1.15), rotation up to 15 degrees (10), shift up to 0.3 shoulder
    widths (0.2), jitter 0.015 (0.01), a hand hidden in 4 of 10 examples (3 of 10); mirror stays 1 in 4, the
    lower-edge crop 1 in 2.
  - **A joined example never contains the label of a held-out sentence** as a run, with or without its leading
    `what`, over the synonyms; such a draw falls back to the clip alone (code and test).
  - Stitched examples (written, single, random order) and arm B0 are unchanged. The share of real examples
    stays 3 in 10. Lists, pack, vocabulary, sentence pools, the rule for N and section B.5 are unchanged.
- **What this does to the reading.** The recipe of Addendum 7 (one speed change) never ran and is dropped, so
  no "light against strong" comparison exists; B1 against B0 is read as in B.5. Joined examples make the model
  see the training sentences inside longer sequences; if it still only recites, the share of memorised answers
  and the new-word recall show it as before.
- **Checks.** On the real data (set R1, seed 0, first 4,000 example numbers): 1,176 real examples = 542 alone,
  336 pairs, 298 with extra signs; lengths 27 to 349 frames, none over the 600-frame limit. Skeleton sheet of 8
  of them looked at by Claude (`data/qc/psl_dict/b_real_variations.png`, not in git): bodies and hands in
  plausible places, different sizes and tilts, pairs show both sentences. Tests: 83 pass, 1 skipped (the
  composer test was rewritten for the new recipe). Trial from the unpacked archive (test model, CPU): timing
  mode and B1 on R2 finish; example kinds in the timing trial: written 891, single 325, random 284, real 294,
  real pair 176, real with extra signs 158.
- **Not reviewed blind.** These changes were written and checked by Claude alone in the night, while the GPU
  queue was the bottleneck. A blind review of `b_compose.py` should follow before the result is used in a
  report.
- **Changed frozen files (SHA-256):**
  - `rumooz_ml/psl_sent/b_compose.py` `e7c8248ac4282aa791202016cabba2851d3e9f25879e177888313347d0e37887`
  - `tests/test_psl_sent_b_core.py` `d34bb0746739ebe708f93e3cc91738e0dbcdfeff5717ac6164b59213f16e7d32`
  - `scripts/psl_sent/b_kaggle_driver.py` `555d737c0a4bfbea778f9306a0019d227eb89c184ce8e36e364eb59a62cb3d41` (as pushed for the GPU
    run, `STAGE = "both"`; the rehearsal kernel differs only in `STAGE = "cpu_rehearsal"`)

## Addendum 11: stage B results (3 Dec 2026, about 03:45 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-b` version 2 (private), dataset version 2, pushed 3 Dec 00:19
PKT and started at once (the queue of Addenda 9 and 10 did not hold this push). One session: timing run, then
the six runs. **N = 13,829 steps** (40 GPU-minutes on a Tesla T4, 5.76 steps per second, batch 32), read by the
driver from `timing.json`. 6 of 6 runs done at the first attempt, 41 to 43 minutes each, two at a time; whole
session 2.78 hours. Every run used the pack, lists, pools and code of Addenda 8 and 10 (hashes in each run's
`inputs.json`; `b_compose.py` e7c8248a... in all six). A rehearsal kernel without GPU
(`alifsayali/rumooz-psl-sent-b-cpu`) had passed the same path before; its outputs were not scored. Scored on
the laptop with the frozen `b_score_runs.py`: `results/psl_sent/stage_b/RESULTS.md` and `results.json`. Claude
recomputed test 2, test 5 and the content WER of the R1 sentences from `decoded.jsonl` with a separate script:
same numbers.

**Blind review of the Addendum 10 recipe (Opus 5.5 high, during the run): "sound with minor points".** No
defect that changes results, no way for a held-out label or clip into training, B0 unchanged, examples do not
depend on loader workers. It confirmed by its own check (3,000 draws) that the frames of a joined example come
in the order of its label. Its one request, a test that ties frame order to label order, was added after the
run started (`test_real_examples_frames_follow_the_label`; it fails when the join order is reversed; 84 tests
pass). New SHA-256 of `tests/test_psl_sent_b_core.py`: `d932d09d3c37f933beb90f03b636d1a99afbacb79bc30e6bd4f5c7291db71f0b`.

### Test 1, new sentences (the question of stage B)

| set | run | average content WER | average new-word recall | exactly right | answer is a training label |
|---|---|---|---|---|---|
| R1 (7, 8, 12) | B0 seed 0 / seed 1 | 97.4% / 95.7% | 10.5% / 12.4% | 0% / 0% | 0% / 0% |
| R1 | B1 seed 0 / seed 1 | 98.1% / 113.0% | 5.6% / 4.0% | 0% / 0% | 1.6% / 18.0% |
| R2 (1, 10, 15) | B0 seed 0 / seed 1 | 96.9% / 93.8% | 3.6% / 8.7% | 0% / 0% | 0% / 0% |
| R2 | B1 seed 0 | 103.1% | 4.2% | 0% | 9.9% |
| R3 (4, 13; 14 apart) | B0 seed 0 / seed 1 | 104.0% / 104.0% | 0% / 0% | 0% / 0% | 0% / 0% |
| R3 | B1 seed 0 | 142.0% | 0% | 0% | 46.6% |

Reference lines on R1: silent 100.0%; best training label 100.0%; best fixed answer (`hungry`) 66.7%.

- **The rule of B.5 on R1: not met.** Per sentence, highest B1 against lowest B0 content WER: S7 94.1% / 87.1%,
  S8 100.0% / 100.0%, S12 145.0% / 100.0%; average difference -9.0 points (at least +10 was needed).
  **"B1 beats B0 on new sentences" is not said.** R2 and R3 point the same way (-7.8 and -38.0).
- **What the models answer on a new sentence** (most frequent outputs, R1): B1 says `what you` and stops (25 of
  62 clips of S7, 36 of 61 of S8, 13 of 20 of S12 for seed 0), or adds a sign of a training sentence. B0 mostly
  says nothing (S8: 16 and 33 of 61; S12: 13 and 11 of 20) and now and then finds `tv see` in S7 (new-word
  recall 31.5% and 37.1% there, against 16.9% and 12.1% for B1). B0 seed 0 is exactly right on 0 of the 652
  real clips.
- **Read against the expectation written in B.5:** B1 does not find the new words more often than B0; it
  mostly gives the opening it learnt and, on R3, a whole training sentence in almost half of the clips. So
  with 11 real sentences in the mix, also strongly varied, the model recites and does not read. The second
  half of the written expectation applies: the next step is more different real sentences.

### The other tests

- **Test 2, known sentences, clips kept out of training (expected to be good; not a finding about reading):**
  B1 exactly right on 93.1% and 95.1% (R1 seeds 0 and 1, 102 clips), 90.7% (R2, 108), 90.8% (R3, 109);
  content WER 4.0% to 5.5%. B0 on the same clips: 0% exact, content WER 95% to 99%.
- **Test 1b and test 3, psl.org.pk sentences (other signers):** nothing. Word spotting over all 452 clips:
  recall 0.4% to 1.9%, precision 1.4% to 4.3%; the twins of the held-out sentences get unrelated single words.
- **Test 4, HFAD real sentences (development; these three people are in training as single signs):** WER 66.7%
  to 76.9%, 0 or 1 of 30 exactly right.
- **Test 5, second repetition of 300 dictionary words (same signer; 6,406 possible answers):** B0 65.0% and
  70.7%; B1 83.7%, 81.0%, 81.0%, 83.0%. Without the two items of Addendum 8: B0 65.1% and 71.1%; B1 83.9%,
  81.2%, 81.2%, 83.2%. B0 gives no answer at all for 51 and 36 of the 300; B1 for none.

### A look after the results (not a planned test; marked as such)

Claude looked at what the B1 models answer on the psl.org.pk videos of the sentences **they were trained on**
(the twins of their training sentences; other signers, another camera): **0 of 16, 0 of 16, 0 of 16 and 0 of
18 equal the label**; the answers are unrelated single dictionary words (`pantry` for "Close the door" in five
of the six answers of the three models trained on that sentence). So the 91% to 95% of test 2 holds inside the CSLRPSL2024 recordings and does not
carry over to the psl.org.pk videos. Two readings that this look cannot separate: the model depends on the
people and the camera set-up of CSLRPSL2024, or the psl.org.pk signers sign these sentences with other signs.
It is a warning, not a measurement.

### What stage B says

1. **Stitching single dictionary signs into written sentences does not teach the model to read real
   signing**, also not with 6,406 signs, 100,000 written sentences per run and tight joins: the stitched-only
   model stays silent on real sentences.
2. **Mixing in real sentence videos, also strongly varied, does not change that for new sentences.** It makes
   the model learn those sentences as wholes.
3. **What the model does learn:** single signs of the signer it saw (81% to 84% of 300 words among 6,406), and
   whole sentences it saw real videos of, inside the same set of recordings (91% to 95% exactly right).
4. **Not measured anywhere in stage B:** a person the model has never seen, and a phone. The look above
   suggests that known sentences do not carry over to another recording set-up.
5. Limits as written before the run: three held-out sentences per set and one or two seeds, so no statistical
   range; the labels are one line per sentence, not a transcription of each clip; people cannot be held out in
   CSLRPSL2024; the lighter recipe of Addendum 7 never ran, so nothing is known about "light against strong"
   variation.

**No further run is started without Ali.** Proposals for him are in the project log (section 56).

## Addendum 12: stage C, real words cut out of the real sentences and mixed into new sentences (3 Dec 2026, about 16:34 PKT; before any stage C training; NOT frozen)

**Why.** Ali, 3 Dec, after Addendum 11: the words of the real sentence videos should be cut out and used to
build many new sentences, mixed with the stitched signs ("find a suitable way to get words outta the real
signed sentences ... mix it in a manner so my model starts working"); more written sentences; helpers allowed.

**A limit said before anything is run.** In the 14 labels almost every content word occurs in one sentence
only (`tv`, `see`, `english`, `speak`, `know`, `hungry`, `door`, `shut`, `house`, `come`, `understand`, `ready`,
`water`, `school`, `complete`, `pass`, `fail`, `use` and the six `cslr:` words). Shared between sentences are
only `what`, `you`, `want` (3, 7), `drink` (3, 13), `go` (13, 14) and `i (me)` (10, 13). So when a sentence is
held out, its own words never exist as real pieces in training. **Test 1 (new real sentences) is therefore not
expected to move much.** What stage C can show is narrower: whether the model learns to read real words it has
seen in NEW ORDERS and new sentences (test 6 below), and whether that costs anything on known sentences.

### C.1 Where the words are inside a real clip

CSLRPSL2024 has one label per sentence and no word times. Three ways were tried on 3 Dec:
- **Asking the stage-B model** (the best CTC path that spells the label): rejected. The model says the first
  two words at the first frame (`what` pieces of 2 frames in every clip, `door` of 2 frames): it learnt the
  sentences as wholes and does not know which part is which word.
- **Searching each word's dictionary / HFAD clip inside the real clip** (subsequence DTW): rejected. The
  matches collapse to one or two frames and land in different places in clips of the same sentence.
- **Used:** the boundaries were **marked once per sentence on one reference clip, by Claude looking at the
  video** (`configs/psl_sent/c_reference_cuts.csv`), and carried to every other clip of the same sentence by
  lining the two clips up frame by frame (DTW on the model's input features, also against the mirrored clip)
  (`scripts/psl_sent/c_transfer.py` -> `data/manifests/psl_c_pieces.csv`).
  - **Claude is not a signer.** Seven rows are marked UNSURE: `use` in sentence 6 (may be a sentence-final
    gesture), `english` / `speak` / `know` in 8, `water` / `drink` in 13 (one gesture seen, split in two);
    `cslr:or` in 5 is the turn between thumb up and thumb down, no sign of its own. A signer should check
    the file.
  - Seen in the reference videos: the opening `what` is an open hand shaken or turned; `you` is the index
    finger raised and then pointed forward; sentence 14's "school" is a hand at the mouth followed by writing
    on the palm, which fits the read-me's "read write" (the dispute of Addendum 7); several sentences end with
    an open palm that no label word covers (15, perhaps 6).
  - **Result: 554 of 652 clips** give a piece of at least 4 frames for every word (2,594 rows written, rows of
    the other 98 clips are marked not usable: 28 of sentence 4, 18 of 2, 14 each of 5, 7 and 8, 5 of 3, 3 of
    14, 2 of 9). 50 clips line up better mirrored.
  - Looked at by Claude (`data/qc/psl_dict/c_word_pieces.png`, 10 words x 3 clips, points only): the same
    word shows the same hand places across signers (`door`, `shut`, `ready`, `house`, `hungry`, `pass`); `tv`
    and one `go` have many frames without a detected hand.

### C.2 Arm C1 (real-word mixing)

An example is, with these chances:
- **0.20** a real example as in arm B1 of Addendum 10 (clip alone / two clips joined / clip plus stitched
  signs);
- **0.25** a **piece sentence**: 1 to 6 different words that have real pieces, in random order, one piece per
  word from any training clip, each at its own speed 0.7 to 1.4, joined like stitched signs;
- **0.25** a **mixed sentence**: a written sentence that contains at least one word with real pieces; each such
  word is a real piece 7 times in 10, every other word a dictionary / HFAD clip as in stitched sentences;
- **0.30** a stitched example as in arm B0.
Piece and mixed sentences get the strong settings of Addendum 10 (stretch, wider size / tilt / shift, hidden
hand). **Guards:** pieces come only from the clips the run trains on (its training sentences, not the test-2
clips); a piece sentence is never one of the training labels and never contains a held-out label as a run.

**Written sentences:** 500,000 per seed (was 100,000), from the same writer with the same ban
(`configs/psl_sent/c_pools`). A run of N steps draws about 190,000 written sentences, so most are used once.

### C.3 Runs

- **C1 on R1 (seeds 0 and 1), on R2 and on R3, N = 13,829 steps** as in stage B, so that B0 and B1 of
  Addendum 11 are the comparison (their sentence list was 100,000; that difference is stated with the result).
- **One model on ALL 14 sentences, 27,658 steps (2 N):** the model for the demonstration. It has no test 1.
- Same model, loss, batch, pack, vocabulary, test lists as stage B. Kaggle, one session, after a rehearsal
  without GPU.

### C.4 Tests and how they are read (written before the run)

- **Test 6 (new): new sentences from real word pieces of clips never trained on.** 300 sequences of 2 to 5
  different words in random order; every piece comes from the run's test-2 clips; no augmentation; a sequence
  that contains one of the 14 labels as a run is skipped. Also computed for the saved stage B models.
  **Expectation:** C1 clearly better than B1 here. If it is not, the pieces or the mixing are at fault.
  It is an artificial test (cut and joined pieces, random order, the same recordings).
- **Test 1** as in stage B, with the same numbers. **Expectation: little change**, for the reason above. Where
  a held-out sentence holds a shared word (`want` in 7, `drink` and `go` and `i (me)` in 13, `go` in 14, `i (me)`
  in 10), the recall of that word is reported apart: that is where a gain could come from.
- **Test 2** (known sentences, new clips): should stay within 5 points of B1's 91 to 95 % exact; a larger drop
  means the mixing harms what already works.
- Tests 3, 4, 5 as before. **Nothing here measures a new person or a phone.**

### C.5 Limits

Boundaries by a non-signer, one reference per sentence; a cut piece carries the movement from and to its
neighbours; 98 clips are not used for pieces; about 25 real words only. The code is written by a helper
(Opus 5.5 high) from a written brief and is reviewed before the freeze (next addendum, with the hashes).

## Addendum 13: freeze of stage C (3 Dec 2026, about 17:12 PKT; before any stage C training and any stage C score)

Addendum 12 is the plan of stage C; from here on its text and the files below are frozen.

- **Built** by a helper (Opus 5.5 high) from a written brief: `rumooz_ml/psl_sent/c_compose.py` (arm C1), a
  separate training script `scripts/psl_sent/c_train_run.py` (the stage B script is untouched; arms B0 and B1
  give exactly the examples they gave), set `ALL`, test 6, `c_run_grid.py`, `c_kaggle_driver.py`,
  `c_eval_saved.py`, `c_score_runs.py`, 9 new tests. **93 tests pass, 1 skipped.** Details and the helper's own
  choices: `docs/ml/psl_sent_code_notes.md`, section "Stage C".
- **Blind review (second helper, Opus 5.5 high): no leak found; "sound with minor points" once the second
  sentence list exists.** It checked on the real files that for R1, R2, R3 and ALL no piece of a held-out
  sentence or of a test-2 clip reaches training, that pieces never overlap and follow the label order, that
  test 6 uses test-2 clips only, and that the scorer's numbers are computed correctly. Its points, and what
  was done:
  - the sentence list of seed 1 was still being written during the review: it exists now, and the rehearsal
    was changed to use both seeds so that both lists are opened there;
  - a piece sentence could come out exactly as one of the HFAD real sentences of test 4 (`you come`,
    `i (me) come`; a label only, no frames): now excluded (Claude's change after the review, one condition in
    `c_compose.py`; tests pass);
  - **for sentences 1, 9, 10 and 14 the reference clip whose boundaries were marked by hand is a test-2 clip**
    (S143, S937, S1016, S1424). Its frames never reach training, but the boundaries of those sentences'
    training pieces were carried over from it, and test 6 uses its hand-marked pieces. Left as it is and said
    here;
  - **what test 6 measures, said more exactly:** the same 24 to 30 words are drawn over and over in training,
    so a two-word order of test 6 will almost surely have been a training label, built from other clips. Test
    6 therefore measures **reading known real words from clips never seen, in orders that are not fixed
    sentences**; it favours C1 over the stage B models by design.
- **Numbers before the run (from the helper's trials with the 2-layer test model; no score of a C1 model was
  looked at):**
  - Set R1: 407 real training clips, 353 of them with pieces; 24 words with pieces; 1,331 pieces; per word 16
    to 277, median 39. Set ALL: 522 clips, 449 with pieces; 30 words; 1,779 pieces.
  - Example kinds over 1,500 examples of C1 on R1: real 19.1 %, piece sentence 24.9 %, mixed sentence 26.4 %,
    stitched 29.7 %.
  - **Stage B models on test 6 of R1 (helper's run of `c_eval_saved.py`, not repeated by Claude):** B0 seed 0
    word error 97.6 %, B1 R1 seed 0 87.4 %, neither exactly right on any of the 300.
  - Written sentences: 500,000 per seed; the ban dropped 402 and 389.
  - A trial from an unpacked copy of the code archive (Claude): C1 on R1 seed 1 with the 500,000 list runs and
    decodes all tests (143 / 102 / 452 / 30 / 300 / 300 rows for tests 1 to 6).
  - Skeleton sheet of 8 piece and mixed examples looked at by Claude (`data/qc/psl_dict/c_examples.png`).
- **Run:** dataset `alifsayali/rumooz-psl-sent-b-data` version 3 (same pack; new code archive
  `psl_sent_b_code.bin` with the stage C files, the pieces and the two sentence lists); first the rehearsal
  kernel without GPU `alifsayali/rumooz-psl-sent-c-cpu` (2-layer test model, two runs of 20 steps), then
  `alifsayali/rumooz-psl-sent-c`, one session: `C1:ALL:0:27658 C1:R1:0:13829 C1:R1:1:13829 C1:R2:0:13829
  C1:R3:0:13829` (arm : set : seed : steps), batch 32, maximum length 600, 2 workers per run, two runs at a
  time. Scoring on the laptop with `c_score_runs.py --baseline results/psl_sent/stage_b/results.json`.
- **Not tested before the run:** loader workers with arm C1 and the GPU path of the new script (the rehearsal
  tests the workers; the GPU path is the stage B path with another composer).
- **Frozen files (SHA-256):**
  - `rumooz_ml/psl_sent/c_compose.py` `e687b142f1634dca62263aca47d722da85000d08383bf323be5ea5925b0604bd`
  - `scripts/psl_sent/c_train_run.py` `15f0e40eedd12095d69022b2ff8d9d3b625a39dd5caecf831ec8af995ea2c849`
  - `scripts/psl_sent/c_run_grid.py` `462ed152cf3a9fdbfd563a758ccc3d52a9e85fa4545c52fd659b24b26eedb689`
  - `scripts/psl_sent/c_kaggle_driver.py` `a2ea114c6f41c5f545970092eb9c0b94fd757b2acf90e3676d07f833b0d77ca8`
  - `scripts/psl_sent/c_eval_saved.py` `bf4e6cd3d8374d8b353c62f8327f00a47a6222bb038f94572acb9784190dcd5d`
  - `scripts/psl_sent/c_score_runs.py` `1ced6c8b486ecbe175a7bb06163f44f48b33c8db55e6e5e4de9fc88300432790`
  - `scripts/psl_sent/c_transfer.py` `d6776da62d02c0f38baf82577beb9abcf92f698f2a680a3ebf3c9bbfbc9ee291`
  - `tests/test_psl_sent_c_core.py` `5d6409cb2a51563564fa29f63d1f167b7232424bdea70eb4b9a2f1800785a487`
  - `configs/psl_sent/c_reference_cuts.csv` `b1b9b79e4168c631817b9461af9e36db9354e77864792a1d7da4d42925cda523`
  - `data/manifests/psl_c_pieces.csv` `c5699f534c3a019d4cbfeced145dc1a383009ed3cca75ef02c1a63db8647098b`
  - `configs/psl_sent/c_pools/b_pool_seed0.json.gz` `c0206c14db704f28680c67fe7b3d33557c9404449e8af59531eb6e0b80eb33eb`
  - `configs/psl_sent/c_pools/b_pool_seed1.json.gz` `060cc759cca171fe9b0439dd62445737668982d5faef2ead3112512cb88c3e01`
  - `configs/psl_sent/c_pools/b_pairs.json` `f3507fae0708420d37990b6e2184cb11e6dc6d85eb22e6b4e6afd0454be8a161`

## Addendum 14: stage C results (3 Dec 2026, about 19:18 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-c` version 1 (private), dataset version 3, pushed 17:16 PKT,
started at once, one session of 1.94 hours: 5 of 5 runs done at the first attempt on Tesla T4. The rehearsal
kernel without GPU had finished both its runs before. Scored on the laptop with the frozen `c_score_runs.py`
(`results/psl_sent/stage_c/RESULTS.md`, `results.json`); test 2, test 5 and test 6 recomputed by Claude with
a separate script (`scripts/analysis/psl_sent_c_hand_check.py`): same numbers. Test 6 of the stage B models
was run by Claude with `c_eval_saved.py`.

| set | model | test 6: word error / exactly right | test 2: exactly right | test 5: right | test 1: average content WER | test 4 WER |
|---|---|---|---|---|---|---|
| R1 | B1 (stage B), seeds 0 / 1 | 87.4 % / 0 % and 87.1 % / 0 % | 93.1 % and 95.1 % | 83.7 % and 81.0 % | 98.1 % and 113.0 % | 69.2 % and 66.7 % |
| R1 | **C1**, seeds 0 / 1 | **16.8 % / 52.7 % and 16.5 % / 55.0 %** | 80.4 % and 82.4 % | 37.7 % and 40.3 % | 112.1 % and 95.7 % | 70.5 % and 64.1 % |
| R2 | B1 | 101.0 % / 0 % | 90.7 % | 81.0 % | 103.1 % | 71.8 % |
| R2 | **C1** | **20.3 % / 48.0 %** | 81.5 % | 39.7 % | 86.6 % | 59.0 % |
| R3 | B1 | 84.9 % / 0 % | 90.8 % | 83.0 % | 142.0 % | 73.1 % |
| R3 | **C1** | **15.9 % / 55.3 %** | 73.4 % | 42.7 % | 91.9 % | 66.7 % |
| ALL | **C1, 27,658 steps** | 18.3 % / 50.7 % | 80.8 % (105 of 130) | 88.3 % (265 of 300) | no test 1 | 59.0 % |

Stitched-only B0 for reference (Addendum 11): test 5 65.0 % and 70.7 %; test 1 content WER 93.8 % to 104.0 %.

**Read against C.4 (written before the run):**
- **Test 6, expectation met.** The stage B models cannot read new orders of real word pieces at all (85 % to
  101 % of the words wrong, no sequence right). C1 gets 16 % to 20 % of the words wrong and about half of the
  300 sequences entirely right (two-word sequences 48 and 52 of about 70, five-word ones 27 and 30 of about
  85). So the pieces carry the words, and the model reads these 24 to 30 real words outside their sentences,
  from clips it never saw. Limits as written: cut and joined pieces, the same recordings, and short orders
  will have been training labels.
- **Test 1, as expected: little.** No held-out sentence is read exactly. New-word recall stays at 0 % to 5 %.
  **Where a held-out sentence holds a word that training has as real pieces, that word is now found:** `want`
  in sentence 7 in 67.7 % and 75.8 % of the clips, `drink` / `i (me)` in sentence 13 in 70.5 %, `i (me)` in
  sentence 10 in 30.0 %. That moves the content WER of those sentences (sentence 7: 80.1 % and 71.5 % against
  87 % to 94 % in stage B; sentence 13: 64.8 % against 84 % to 98 %; sentence 15: 77.8 % against 96 % to
  114 %), and C1 no longer answers with a memorised training sentence (0 % to 0.5 %; B1 up to 47 %). The
  average over a set moves both ways (R1 seed 0 is worse than B1, seed 1 better), so no claim is made on the
  averages.
- **Test 2: worse by more than the 5 points allowed in C.4.** Known sentences from new clips fall from 91 % to
  95 % exactly right to 73 % to 82 % (content WER 9.8 % to 12.1 % against 4.0 % to 5.5 %). The wrong answers mostly
  lose `what` or `you` or one neighbouring word; sentence 3 is the worst (4 and 5 of 11). **The mixing costs
  accuracy on whole known sentences.**
- **Test 5: at equal length the dictionary signs suffer.** With N steps C1 gets 38 % to 43 % of the 300
  second repetitions (B1 81 % to 84 %, B0 65 % to 71 %): only 3 examples in 10 are stitched dictionary signs
  now, and a mixed sentence has them only around the real words. **With twice the steps (the ALL model) it
  is 88.3 %**, the best so far. One model only; there is no ALL model at N to compare with.
- **Test 4** (HFAD real sentences): 59 % to 70.5 % of the words wrong (stage B 67 % to 77 %).

**What stage C says.**
1. Cutting the real words out and recombining them works for what it can do: the model reads the real words
   it has pieces of in new orders, which it could not do at all before.
2. It does not create words: a sentence whose own words exist only as dictionary signs is still not read.
3. It has a price at equal training length (whole known sentences, dictionary signs); twice the steps buys
   the dictionary signs back.
4. Everything is inside the CSLRPSL2024 recordings. **A new person and a phone are still not measured.**

**The model for a demonstration is `C1_ALL_seed0`** (all 14 sentences, 27,658 steps): known sentences 80.8 %
exactly right from new clips, new orders of its 30 real words 81.7 % of the words right, dictionary signs
88.3 % (same signer, second repetition). The stage B models read whole known sentences better (91 % to 95 %)
but nothing else.

**Limits.** Word boundaries by a non-signer from one clip per sentence; for sentences 1, 9, 10 and 14 that
clip is a test-2 clip (Addendum 13); one or two seeds; no statistical range; the 500,000-sentence list and the
recipe changed together against stage B, so their effects cannot be told apart.

## Addendum 15: stage D plan, new signers (4 Dec 2026, about 02:53 PKT; written before any stage D run)

**Why.** Two looks on 4 Dec at people the model has never seen (project log 60 and 63):
- Seven sentences of a lesson video by another signer, filmed on a phone: the demo model `C1_ALL_seed0` answers
  `what | you` to almost every one.
- The 34-signer word set: of 3,629 single-word clips of 72 words that are in our sign list, the same model reads
  **213 exactly right (5.9 %)**. On the dictionary signer's own second repetitions it reads 88.3 % (test 5).
So the model has learned one signer. Stage D asks: **does training on many signers make it read people it has
never seen, and does that carry over to words it knows only from the dictionary signer?**
Ali (4 Dec): train more now, 2 million written sentences, it has to work on the words we have; missing words
will be recorded later; work through the night.

### D.1 New data

1. **W34** (the 34-signer word set; GitHub `MuminahKhurram/Isolated_Pakistani_Sign_Language_Recognition_System_Springer_Nature`,
   used with the owner's permission, Ali, 4 Dec 2026). Only the `*_original.csv` files: 4,087 clips, 81 words,
   34 persons (1 to 17 persons per word, median 13). Converted by `scripts/analysis/words34_to_points.py`:
   columns read by position, hand blocks swapped (the source's column names are wrong, log 63).
   **Assumed, not stated by the source:** picture shape 9:16, 30 frames per second. The source normalises every
   frame on its own shoulders and drops frames where the body is not clearly seen.
2. **WLPSL** (Kaggle `jahanzebnaeem/wlpsl`, academic use, permission per Ali, 4 Dec 2026): 248 videos, 31
   words, 8 per word; its read-me says 12 people. Points taken again with the common extractor from the videos
   (`data/landmarks/tasks_full/wlpsl`). **Test only, never trained.** If any earlier stage is found to have
   trained on WLPSL clips, test 8 is dropped and that is reported.
3. **Lesson videos** (135 videos of one signer with the sentence written on screen): **not in stage D.** Their
   points are not extracted and their sign order is not written yet. Next stage.

### D.2 Words and signs
- A W34 or WLPSL word is given the dictionary sign when exactly one entry of our sign list has that base name
  (the name without a bracket; the aliases color = colour, grey = gray, eggs = egg, lentils = lentil,
  hard-of-hearing = hard of hearing). Then the W34 clips and the dictionary clips of that word train the same
  output. **That they show the same sign is assumed; no signer has checked it.**
- A W34 word with no entry or with more than one entry (i, old, right, grandfather, grandmother ...) gets an own
  output `w34:<word>`, trained from W34 clips only. Such outputs do not occur in written sentences; they occur
  as single signs, in random sequences and in tests.
- A WLPSL word with no single entry is left out of test 8; the count is reported.
- The sign list grows by the `w34:` outputs; everything else in it stays as in stage C.

### D.3 Test signers
`Person_009` (1,185 of the 4,087 files) is always a training signer. The other 33 persons, sorted by name, are
shuffled with numpy `default_rng(20261204)`; **the first 8 are the test signers.** No clip of a test signer is
used in training in any form. The list is written to `configs/psl_sent/d_signers.json` before any training.

### D.4 Training recipe
Base: arm C1 on set ALL exactly as frozen in Addendum 13 (0.20 real clips, 0.25 sequences of real word pieces,
0.25 written sentences with real pieces, 0.30 stitched as B0).
- **Arm D0 = C1 + many signers.** Wherever an example needs a dictionary clip of a word that has W34 clips of
  training signers (kinds written, single, random, and the dictionary words inside piece_mix), it takes a W34
  clip of a randomly drawn training signer with probability 0.5, otherwise the dictionary clip as before. A
  `w34:` output always takes a W34 clip. W34 clips are cut to the sign with the same rule as dictionary clips.
- **Arm D1 = D0 + strong variation.** With probability 0.5 the whole stitched example (kinds written, single,
  random, piece_mix, piece_seq; not the real clips, which already have it) also gets the variation of
  Addendum 10 with the same settings (time warp, size, rotation, shift, jitter, width / height stretch, hidden
  hand), one draw for the whole example.
- **Written sentences: 2,000,000** for seed 0, as four lists of 500,000 (the frozen stage C list of seed 0 and
  three new lists made the same way with other seeds), with the same bans as stage C.
- Model, loss, optimiser, batch, schedule: as stage C. N = 13,829 steps.

### D.5 Runs (one Kaggle session, two GPUs, alifsayali, private)
| run | arm | steps |
|---|---|---|
| `D1_ALL_seed0_8N` | D1 | 110,632 |
| `D0_ALL_seed0_2N` | D0 | 27,658 |
| `D1_ALL_seed0_2N` | D1 | 27,658 |
| `D0_ALL_seed0_4N` | D0 | 55,316 |
Stage C ran 27,658 steps in 76 minutes on one GPU, so the session should take a little over 5 hours. A rehearsal
kernel without GPU runs 20 steps of both arms and all tests first.

### D.6 Tests
- **Test 7, new signers, trained words:** every W34 clip of the 8 test signers, one clip = one file read whole.
  Right = the answer is exactly the one output of the word. Reported for all words and separately for the
  words that share the dictionary output. Base line: `C1_ALL_seed0` on the same clips, on the laptop.
- **Test 8, new signers, words known only from the dictionary signer:** the WLPSL clips (D.2). Base line: the
  same model.
- **Test 9, new signers, several signs in a row:** 300 sequences of 2 to 4 different words, each built from the
  W34 clips of ONE test signer, no variation, seed 20261204, joined the way test 6 joins pieces.
- **Tests 2, 4, 5 and 6** as in stage C, to see what is lost.

### D.7 What is expected and how it will be read (written before the run)
- **Test 7** should rise far above the base line, because the test signers' words are trained from other
  people. **"Works on new signers for trained words" = at least 50 % exactly right.** Below 20 % the idea has
  failed as built.
- **Test 8** says whether learning 72 words from many people helps words seen from one person only. A small
  rise is expected at best. D1 against D0 at equal steps says whether strong variation helps there. A gap
  below 5 points (12 of 248 clips) is not read as a difference.
- **Test 9** is stitched, so it flatters; it is read only against test 7.
- **Limits on what may be lost,** against `C1_ALL_seed0` (27,658 steps): test 2 not more than 5 points below
  80.8 %, test 5 not more than 5 points below 88.3 %, test 6 word error not more than 5 points above 18.3 %.
- **Model for the demonstration:** the run with the highest test 7 result among those that keep the three
  limits; if none keeps them, the highest test 7 result is named together with what it lost.
- One seed, no statistical range. The 8N and 4N runs differ from the 2N runs in length AND are of different
  arms, so "longer helps" can be read only within an arm (D0: 2N against 4N; D1: 2N against 8N).

### D.8 Limits known before the run
- The test signers come from the same collection as the training signers (same camera set-up and the same
  source normalisation). A person on another phone is a harder case; WLPSL is the nearer test of that.
- Picture shape and frame rate of W34 are assumed. Sign variants are not checked by a signer.
- W34 trains 72 dictionary words and a few own outputs out of about 6,400; the other signs still come from
  one signer.
- Nothing here measures real sentences by a new signer; the lesson videos are for that, next.

## Addendum 16: sign speed, a third arm (4 Dec 2026, about 03:04 PKT; written before any stage D run)

**Why.** Ali (4 Dec, about 02:50): the model has to read a dictionary word inside a real sentence; find out how
others do it. Two things came in after Addendum 15 was written.

1. **A measurement on our own data** (`scripts/analysis/psl_sent_d_sign_lengths.py`, VERIFIED): for the 24 words
   that we hold both as real word pieces (Addendum 12) and as dictionary clips, the sign inside a real sentence
   lasts **about half as long** as the sign segment of the dictionary clip: median ratio 0.51, from 0.16
   (`speak`) to 1.06 (`school`); `want` 0.29, `go` 0.34, `what` 0.42, `you` 0.55. Over everything: dictionary
   sign segments have a median of 74 frames, real pieces 21 frames (25 per second). So the stitched training
   sentences are signed much more slowly than real ones. Limits: the piece borders were marked by a non-signer
   and carried over by matching; the real clips are of fast signers; 24 words.
2. **A literature search by a helper (Opus 5.5 high; its reading, NOT checked by Claude):** no source shows that
   dictionary clips of one signer are enough for continuous recognition; gains come from real continuous
   examples of each word (cut out, mined from captioned video, or recorded), from more signers with
   normalisation and variation, and from adapting to the person who will sign. Named as helpful and cheap:
   speeding dictionary clips up and trimming their holds; a speed change of 0.5 to 1.5 times, mirroring, affine
   changes and masking as variation; a signer-removal head (small gain); limiting the outputs to the demo words
   and a blank penalty at decoding. Named as not working at our size: training CTC on unchecked pseudo-labels,
   large self-supervised models, learning from news captions by translation. Its first recommendation: record
   the team signing scripted sentences and fine-tune on the person who will present.

**What changes in stage D: one more arm and one more run. Nothing else of Addendum 15 changes.**
- **Arm D2 = D1 + sentence speed.** In the kinds written, random and piece_mix (not single, not the real word
  pieces, not the real clips), every dictionary or W34 clip, after it is cut to its sign, is shortened in time
  to r times its length, with r drawn for each clip log-uniformly between 0.25 and 1.0 (median 0.5, the measured
  median). It is resampled the way the time warp of Addendum 10 resamples (found flags from the nearer frame);
  no clip is made shorter than 6 frames. The D1 variation is then applied as in D1.
- **Run added:** `D2_ALL_seed0_2N` (27,658 steps), on the second GPU after `D1_ALL_seed0_2N` and before
  `D0_ALL_seed0_4N`. The session grows to about 6.5 hours.
- **Test 3 added to every run** (the psl.org.pk sentences, as in stage B): real sentences of the dictionary's
  own signers, so it shows the step from single signs to sentences without the step to a new person.
- **How D2 is read:** against `D1_ALL_seed0_2N` (same steps, same seed) on test 3 and test 4 (HFAD real
  sentences). A gap below 5 points of word error is not read as a difference. Test 5 (single dictionary signs)
  and test 7 must not fall by more than 5 points against D1 at 2N, otherwise the speed change costs too much.
- **Not in this stage** (kept for the next ones): mining word pieces from the lesson videos, the team's own
  recordings and fine-tuning on the presenter, limiting the outputs to the demo words, a signer-removal head.

**The demo model rule of D.7 now covers five runs.** If D2 wins at 2N, a long D2 run is a new decision with its
own dated note; it is not started tonight.

## Addendum 17: stage D built, reviewed and frozen (4 Dec 2026, about 09:05 PKT; before any stage D GPU run)

**What happened in the night.** The stage D code was built by a helper (Opus 5.5 high) from Addenda 15 and 16. The
internet failed some time after 04:20 and stopped the helper for about four hours; it was resumed at 08:45 and
finished. Claude ran the unit tests (20 pass), looked at the outputs and at skeleton pictures of converted W34
clips next to a dictionary clip (`data/qc/stage_d/water_w34_vs_dict.png`: same hand, same side, upright). A
second helper reviewed the code blind.

**Built (VERIFIED on the files unless marked):**
- **Words (D.2):** of the 81 W34 words, 67 share a dictionary output and **14 get an own output** (`w34:bad`,
  `believe`, `closed`, `grandfather`, `grandmother`, `he`, `i`, `old`, `open`, `orange`, `right`, `say`, `she`,
  `small`). The sign list has 6,406 + 14 = 6,420 outputs; the old ones keep their places. Of the 31 WLPSL words,
  26 are used and 5 left out (dumb, extreme, funny, important, yes).
- **Signers (D.3):** test signers `Person_021, 017, 020, 026, 013, 032, 001, 007` with **853 clips**; 26 training
  signers with 3,234 clips (1,185 of them `Person_009`). The words `j` and `z` have no test-signer clip, so test 7
  covers 79 words: 687 clips of shared outputs and 166 of own outputs.
- **Extra pack:** 4,335 clips (4,087 W34 + 248 WLPSL), 41.8 MB. For 88 W34 and 6 WLPSL clips the sign cut was
  unsure; those are used whole.
- **Sentences:** three new lists of 500,000 (writer seeds 2, 3, 4; bans dropped 383, 372, 424) plus the stage C
  seed-0 list = **2,000,000 written sentences, of which 1,299,673 are different** (helper's count).
- **Base line `C1_ALL_seed0` on the new tests (helper's run on the laptop; test 7 answers equal Claude's earlier
  `b_predict` output on all 853 clips):**

  | test | clips | result |
  |---|---|---|
  | 7, all words | 853 | 20 exactly right, 2.3 % |
  | 7, shared outputs | 687 | 20, 2.9 % |
  | 8, all 26 words | 208 | 16, 7.7 % |
  | 8, dictionary-only words | 168 | 6, 3.6 % |
  | 9 | 300 sequences | 96.1 % of words wrong, none exactly right |
  | 3 | 434 with a label | 99.3 % of words wrong against the label; spotting recall 0.9 % |

**Blind review: no leak found.** None of the 853 test-signer clips and no WLPSL clip can reach training; the split
file equals the rule; no clip is in both packs; tests 2 to 6 are untouched. Its findings and what was done:
1. *Test 8 mixes in five words that stage D trains from other people* (cheap, good, late, new are W34 words,
   ready is a real-sentence word; 40 of the 208 clips). **Test 8 is now read on the 168 clips of the 21
   dictionary-only words;** the 208-clip number is printed beside it. D.7's "12 of 248 clips" becomes: a gap below
   5 points (8 of 168 clips) is not read as a difference.
2. *A run that fails after its model was saved was retried from step 0, deleting the model.* Fixed in
   `d_run_grid.py`: such a run is not retried, the model is kept and can be decoded on the laptop.
3. *With one GPU the five runs would pass Kaggle's session limit.* The driver now stops if it does not get two.
4. *The D1 variation was stacked on the word-piece kinds, which already carry the same variation since stage C.*
   **Change to D.4: the D1 / D2 strong variation applies to the kinds written, single and random only,** not to
   piece_seq and piece_mix. (D.4 listed them because Claude had not seen that they already had it.)
5. *The 6-frame minimum of D2 holds for the shortening step only;* the per-sign speed change that stage A applies
   afterwards can leave 5 frames. Kept as it is.
6. *The 14 own outputs are trained little* (kinds single and random only) and the base line cannot answer them.
   **The 50 % and 20 % marks of D.7 are read on the shared-output number as well as on all words.**

**Other things that differ from what Addenda 15 and 16 say, kept as built:**
- The word rule of D.2, taken from `words34_score.py`, strips a `cslr:` prefix and round brackets only: the W34
  word `food` trains the output `cslr:food` (which has no dictionary clip), `free` maps to `free (at liberty)`,
  and `i` becomes `w34:i` because the list has both `i` and `i (me)`.
- The real-clip kinds get no W34 clips. `w34:` outputs and `cslr:food` occur in single and random.
- D0 and D1 do not draw the same examples (the variation uses the main random stream).
- Test 9 cuts its clips to the sign and joins them like stitched sentences; test 3 is scored as in stage B plus
  word error against each clip's label.
- W34 clips are only 8 % of all sign clips drawn (they exist for 81 of about 6,400 outputs).
- D.8 said "72 dictionary words": it is 67 shared outputs plus 14 own ones.

**Frozen for the GPU run (sha256):**
  - `rumooz_ml/psl_sent/d_data.py` `a9f90d0991b5c13abc3cd2b9b1a16b637b0648b86c82fd0b67c19650dcf1ce12`
  - `rumooz_ml/psl_sent/d_compose.py` `2993f12aaf724312da5115561b5ead99d5bc23d28099851913a7000787b8dcd6`
  - `scripts/psl_sent/d_prepare.py` `0b382bebd977ccc7d5820d3be8e032ee5206e4109ae47e4d5385f3cdf3722f50`
  - `scripts/psl_sent/d_pack.py` `a7cce162f2f944a06b1f6927c84342c1bb94c79f034113bfc1589eaeea038bb1`
  - `scripts/psl_sent/d_train_run.py` `ec1a4707263f9ab4b3f3e5fc36919d871f4ab49cbe141a73ee901e55e8d91003`
  - `scripts/psl_sent/d_run_grid.py` `81df1ea0ee4ed46ad265adb4767853508c61c6eb2308347bb5ffa38aed99e6eb`
  - `scripts/psl_sent/d_kaggle_driver.py` `8dbd326bb27d41507fabead98c9555eb7d077cf17665f23ff838bd98c403a22c`
  - `scripts/psl_sent/d_score_runs.py` `d5e212159692da46dd6365aa0d101b6b0298d02cd5f234a9948e744290d23075`
  - `scripts/psl_sent/d_eval_saved.py` `65c43f4a6d86279a2ece747fef556a93805adc4c0bdb2aa3901d9531f9c7addb`
  - `tests/test_psl_sent_d_core.py` `41e473b8f792a54e29c8bb2949f028d83f737101a270044a794575c665c35bbb`
  - `configs/psl_sent/d_words.csv` `b1079e109b465f1d73c4b07fb96ab339696c5a14ba9cef885f973fdfccd0acb9`
  - `configs/psl_sent/d_vocab.json` `af1e8cd6d10ac6a6c3f31fde52dc795f5b95565d6f11edd88002e7e579fedf0c`
  - `configs/psl_sent/d_signers.json` `c265af44994bc133e58a2a77fd70f4d1ecf98204c5c857bcdbbac56ac5611e18`
  - `configs/psl_sent/d_pools/b_pool_seed2.json.gz` `f037906275b7276c1854fcad02bdce6339130aaff7d4700d0a3b8e2430319de6`
  - `configs/psl_sent/d_pools/b_pool_seed3.json.gz` `49f9f2185e6199a74a5d21d5547bfa8af25dedea3f7c65cb2672ca9b3659b589`
  - `configs/psl_sent/d_pools/b_pool_seed4.json.gz` `23ab3ec85cb327b0f64317680235a13627f9767c0e7423b6798c00fee3061d29`
  - `configs/psl_sent/c_pools/b_pool_seed0.json.gz` `c0206c14db704f28680c67fe7b3d33557c9404449e8af59531eb6e0b80eb33eb`
  - `kaggle_upload/psl_sent_b/psl_sent_d_extra_v1.npz` `c7c0f34ba63d37eada18e7d08e3af10608d70571b55cbc7660526e135c5023ba`
  - `kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz` `3f8f5db0c21f35c4e98c5f506aa24e19db0bd5cbeedeea78407c36b1e3955ed5`

The code archive on Kaggle is built from these files after this note; a rehearsal kernel without GPU runs the
final code before the GPU session starts.

## Addendum 18: stage D results (4 Dec 2026, about 15:41 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-d` version 1 (private), started 09:15:36 PKT, one session of
6.33 hours on two Tesla T4: 5 of 5 runs done at the first attempt, exit code 0 (the long run at 5.62 steps a
second). Scored on the laptop with the frozen `d_score_runs.py` (`results/psl_sent/stage_d/RESULTS.md`,
`results.json`). Tests 4 to 9 of all five runs were counted again by Claude with a separate script
(`scripts/analysis/psl_sent_d_hand_check.py`): same numbers. GPU quota after the run: 15.34 of 30 hours used.

| run | steps | test 7: new signers, trained words (853 clips) | of them shared outputs (687) | test 8: dictionary-only words (168) | test 9: word error / exactly right (300) | test 3: word error vs label (434) |
|---|---|---|---|---|---|---|
| base line `C1_ALL_seed0` | 27,658 | 2.3 % (20) | 2.9 % (20) | 3.6 % (6) | 96.1 % / 0 | 99.3 % |
| `D0_ALL_seed0_2N` | 27,658 | 47.6 % (406) | 52.5 % (361) | 3.6 % (6) | 63.2 % / 23 | 98.8 % |
| `D1_ALL_seed0_2N` | 27,658 | 44.8 % (382) | 48.9 % (336) | 3.0 % (5) | 66.2 % / 21 | 98.3 % |
| `D2_ALL_seed0_2N` | 27,658 | 50.4 % (430) | 53.7 % (369) | 4.8 % (8) | 69.4 % / 15 | 98.6 % |
| `D0_ALL_seed0_4N` | 55,316 | 62.6 % (534) | 64.0 % (440) | 7.7 % (13) | 52.7 % / 40 | 98.0 % |
| **`D1_ALL_seed0_8N`** | 110,632 | **74.3 % (634)** | **72.9 % (501)** | 6.5 % (11) | 45.6 % / 59 | 98.0 % |

| run | test 2: exactly right (130) | test 5: right (300) | test 6: word error / exactly right | test 4: word error (78 words) |
|---|---|---|---|---|
| base line `C1_ALL_seed0` | 80.8 % | 88.3 % (265) | 18.3 % / 50.7 % | 59.0 % |
| `D0_ALL_seed0_2N` | 81.5 % | 87.0 % (261) | 16.4 % / 52.7 % | 62.8 % |
| `D1_ALL_seed0_2N` | 80.8 % | 85.3 % (256) | 17.9 % / 52.7 % | 64.1 % |
| `D2_ALL_seed0_2N` | 83.1 % | 89.3 % (268) | 16.5 % / 52.7 % | 60.3 % |
| `D0_ALL_seed0_4N` | 82.3 % | 91.7 % (275) | 16.1 % / 54.3 % | 65.4 % |
| **`D1_ALL_seed0_8N`** | 82.3 % | **96.3 % (289)** | **15.2 % / 58.3 %** | **52.6 %** |

**Read against D.7 and Addenda 16 and 17 (all written before the run):**
- **Test 7, the mark is met.** "Works on new signers for trained words" was set at 50 % exactly right. The long
  run reads **634 of the 853 clips of 8 people it never saw (74.3 %)**; the same model family read 20 (2.3 %)
  before. On the shared-output words alone it is 501 of 687 (72.9 %), on the 14 own outputs 133 of 166. Every
  one of the 8 test signers is above 65 % (65.3 % to 87.5 %). Above the mark on all words: `D1_8N`, `D0_4N`,
  `D2_2N`; `D0_2N` is above it on the shared words only; `D1_2N` is below on both (44.8 % / 48.9 %). No run is
  near the 20 % failure mark.
- **Longer training helps, and has not flattened** (read within an arm only): D0 47.6 % at 2N, 62.6 % at 4N;
  D1 44.8 % at 2N, 74.3 % at 8N.
- **The strong variation (D1) shows no gain at equal length:** against D0 at 2N it is 2.8 points lower on
  test 7 and equal on test 8.
- **Test 8: no difference.** Words that training has from the dictionary signer only are still not read from
  new people: 5 to 13 of 168 clips against 6 for the base line; the largest gap is 7 clips, below the 8 that
  Addendum 17 set. Learning 67 words from many people does not carry over to the other words. (The five WLPSL
  words that stage D also trains from other people: 16 of 40 for the long run, 10 of 40 for the base line.)
- **Test 9, read only against test 7:** single words of a test signer are right in 74 % of the clips, but only
  59 of 300 joined sequences are right as a whole (2 words 33 of 95, 3 words 21 of 114, 4 words 5 of 91). That
  is less than the single-word rate alone would give, so joining still costs.
- **The three limits are kept by all five runs:** test 2 80.8 % to 83.1 % (limit 75.8 %), test 5 85.3 % to
  96.3 % (limit 83.3 %), test 6 word error 15.2 % to 17.9 % (limit 23.3 %). Nothing was lost; the long run is
  the best on tests 5 and 6 so far.
- **D2 (sign speed) against D1 at 2N, as Addendum 16 said to read it:** test 3 98.6 % against 98.3 %, test 4
  60.3 % against 64.1 % (3.8 points): **both gaps are below 5 points, so no difference is read.** Tests 5 and 7
  did not fall (they rose: 89.3 % against 85.3 %, 50.4 % against 44.8 %), so the speed change costs nothing. It
  did not do what it was built for. No long D2 run follows from the rule.
- **Test 3: real sentences are still not read.** 98.0 % to 98.8 % of the words wrong on the psl.org.pk sentences
  (0 to 4 of 434 exactly right). The long run answers one word on average (1.03) where the labels hold 2.6; it
  takes a whole fast sentence for one sign.
- **Test 4** (30 HFAD clips, 78 words): 52.6 % for the long run, the lowest so far (5 words fewer wrong than
  the base line; a small set).

**Also looked at (report only, not a planned test): the 1,405 lesson-video sentence clips**
(`lesson_sentences_spot.py`, stage D sign list): the long run finds 280 of 2,168 expected words (12.9 %), the
base line 304 (14.0 %). **No gain on real sentences of a new person on video.** Still mostly `i` and `you`.

**Where the long run still fails in test 7:** `free` 0 of 16 (answers: fun, understand, know), `go` 1 of 14,
`see` 3 of 14 (8 times `pink`), `roti` 5 of 14, `happy` 7 of 14 (4 times `sad`). 23 of the 79 words are right
in every clip. Of 219 wrong answers 104 are another W34 word.

**What stage D says.**
1. **The new-signer problem is a data problem and many signers solve it, for the words that have them:** 2.3 %
   to 74.3 % on unseen people, with nothing lost elsewhere.
2. **It does not spread to other words.** A word seen from one person only is still not read from a new person.
   Every word of the demonstration needs clips of several people.
3. **Real sentences are a separate problem and are not solved.** Neither more signers nor shorter signs made
   the model read a real sentence whose words it knows as single signs only.
4. More steps still help on new signers.

**The model for a demonstration is `D1_ALL_seed0_8N`** (highest test 7 among the runs that keep the limits, as
D.7 says): new signers on trained words 74.3 %, dictionary signs 96.3 %, known real sentences from new clips
82.3 % exactly right, new orders of the real word pieces 84.8 % of the words right. The file stays in
`results/kaggle_alifsayali_rumooz-psl-sent-d/psl_sent_d_runs/D1_ALL_seed0_8N` (not in git).

**Limits.** One seed, no statistical range. The test signers are of the same collection as the training
signers (same set-up, same source normalisation); a person on another phone is harder, and test 8, the nearer
test of that, shows nothing for untrained words. Frame rate and picture shape of W34 are assumed. No signer has
checked the word mapping or the sign variants. Test 9 is stitched. The lesson-clip number is rough (no sign
order, uncorrected on-screen text).

**Not decided here (new dated plan needed):** real sentence examples for the demonstration words (the team's
own recordings, the lesson videos, UET's annotated sentences if they answer); more people for the words of the
demonstration; fine-tuning on the presenter; limiting the outputs to the demonstration words.

## Addendum 19: stage E plan, DRAFT (4 Dec 2026, about 16:24 PKT; NOT frozen, not reviewed, nothing built or run)

**Why.** Ali, 4 Dec afternoon, after Addendum 18: plan the next stage (demo sentences from the words that work,
recorded by the team) and "add asl isl side test". He also asked how sign language work separates training and
test data; the answer (E.1) is written here because it fixes how stage E is tested.

### E.1 How training and test are kept apart (checked on the sources by Claude, 4 Dec)
Sign language recognition follows the usual rule (nothing of the test is used in training) and adds two
stricter kinds of test, because a model can learn a person or a sentence by heart:
- **Unseen signers.** RWTH-PHOENIX-Weather 2014 SI5: "8 signers in train and 1 signer (unseen signer, which is
  signer 5) in test" (the data set's README-si5). ASL Citizen: "Splits are user-independent" (Microsoft's data
  set page).
- **Unseen sentences.** Alyami and Luqman, "A Comparative Study of Continuous Sign Language Recognition
  Techniques" (arXiv 2406.12369): the models are "further tested with unseen signers and sentences" (abstract).
- A split that mixes the clips of all signers at random puts the test people into training. PakSign (Naz et
  al., CVIU 260, 2025) reports 90.49 % for 52 signs on a split "into an 80:20 ratio"; the paper does not say
  that the test signers are kept out of training.

**Rule for stage E:** every number names its kind: (a) known sentence, new clip; (b) unseen sentence;
(c) unseen person. A person or a sentence of a test never enters training, and the split is written down
before the recordings are looked at.

### E.2 The team's recordings (main path)
- **Sheet:** `results/psl_sent/recording_list_v1.md` (draft): the 14 known sentences, 24 new sentences built
  only from words that stage D reads (real word pieces, and W34 words that the long run reads from new people
  in at least half of the clips), and their single words. The sign order on the sheet is Claude's (Urdu order,
  as Ali decided on 1 Dec); **the signers sign naturally and the order they really use is written down.** No
  signer has checked the sheet.
- **Recording:** at least 3 people, each sentence 3 times, each single word 2 times, phone on a stand, upper
  body and both hands in the picture, hands down before and after.
- **Split, fixed now:** one person is the unseen person (all of that person's clips are test only; chosen by
  the team before recording, not the presenter). Of the other people, repetitions 1 and 2 train, repetition 3
  tests. Six of the 24 new sentences (numbers 15, 19, 23, 27, 31, 35 of the sheet) are unseen sentences: none
  of their clips train, from anybody.
- **First, before any training:** the demo model `D1_ALL_seed0_8N` reads every recording as it is. That is the
  first number for a new person on a phone signing real sentences.
- **Then one arm, F1:** the demo model trained further on the training part of the recordings mixed into the
  stage D recipe (share to be fixed at the freeze). Read against the unchanged demo model on the three test
  kinds; the stage D limits on tests 2, 5, 6 and test 7 hold.
- **Reading time:** every result is given twice, with all 6,420 outputs and with the outputs limited to the
  words of the sheet.

### E.3 Side test: start from American and Indian single signs (Ali, 4 Dec)
- **Question:** does a model that first learned single signs of many people in ASL and ISL read new PSL
  signers better, above all for words that PSL training has from one person only (test 8, where stage D showed
  nothing)?
- **Arms, same model, same steps, seed 0:** `D1_ALL_seed0_2N` (exists) against `P1`: the same model first
  trained on the ASL set (GISLR, 94,477 clips) and the ISL set (INCLUDE) as one-sign examples with outputs of
  their own, then the D1 recipe for 27,658 steps with the PSL outputs.
- **Read on** test 8 (168 clips) and test 7 against `D1_ALL_seed0_2N`: a gap below 5 points is not a
  difference; tests 2, 5, 6 keep the stage D limits. Reported apart from the main path: Dr. Aimal's direction
  of 30 Nov is a PSL-only model.
- **Open before it can be frozen (not checked yet):** the ASL and ISL points were prepared for the earlier
  single-sign models; they must be brought into the 49-point layout of this model and checked by skeleton
  pictures. Earlier findings that speak against a large gain: adding the Indian FDMSE set made PakSign worse
  (31 Oct), and neither set contains sentences.

### E.4 Candidate, not planned: the psl.org.pk sentences in training
Ali allowed on 1 Dec that the 226 psl.org.pk sentence videos may be split into training and test; so far all
are test 3. They are 224 sentences, each signed twice (452 clips), by the dictionary's signers. Their labels
are not fit for training yet: they hold only the words that matched a dictionary entry, in English order (104
of the 434 labelled clips have one word; "are you deaf" is labelled `you`), and 166 of the 239 label words
occur in one sentence only. They need full labels in sign order first. If that is done, an unseen-sentence
part stays test.

### E.5 Not claimed
A comparison with PakSign's 90.49 % is not made: other words, single signs only, another split. A fair one
needs the same clips and the same split, and PakSign is test-only here (a dated note and Ali's word first).

## Addendum 20: draft glosses of the psl.org.pk sentences; the PakSign baseline (4 Dec 2026, about 16:42 PKT; written before any PakSign training or score)

### 20.1 Draft glosses of the 224 psl.org.pk sentences (report; Ali: "can u gloss the sentences?")
- **What was made:** `data/manifests/fesf_sentence_gloss_draft_v1.tsv`: for each of the 224 sentences the signs
  Claude expects, in Urdu word order, written from the English and Roman Urdu text only. `?` marks a sign that
  may or may not be there (the question sign of a yes/no question), `~` a sign that our sign list has no entry
  for. **It is a guess, not a transcription: nobody has compared it with the videos.**
- **Counts (VERIFIED, `scripts/analysis/fesf_gloss_draft_check.py`):** 688 signs in all drafts; 118 of the 224
  sentences use only signs of our list; 83 different signs are missing (among them where, which, why, hello,
  goodbye, deaf, thank you, or, how many: several exist in the dictionary only as these sentence videos).
- **Order test with the demo model `D1_ALL_seed0_8N` (report only):** for clips whose draft has 2 to 5 different
  known signs, every order of those signs was scored. The draft's order is the model's best order in 136 of 334
  clips (40.7 %; guessing gives 24.7 %): 79 of 122 with two signs, 43 of 108 with three, 10 of 76 with four,
  4 of 28 with five. The two repetitions of a sentence choose the same order in 109 of 167 sentences (guessing:
  41), and in 57 of them it is the draft's order. In free reading the model still finds only 28 of 1,122 draft
  signs (2.5 %). So the model carries some information about the order although it cannot read the sentences;
  the test cannot confirm a gloss. The optional question sign is never preferred, which says nothing: a longer
  label always scores lower.
- **Check sheet for a person who knows PSL:** `results/psl_sent/fesf_gloss/gloss_check_sheet_v1.csv` (one row
  per sentence, link to the video, the draft, what the order test says, an empty column for the right signs).
- **Use:** the draft may be used for a training experiment only under a dated plan that keeps unseen sentences
  as the test and says that both the training labels and the test labels are unchecked.

### 20.2 The PakSign baseline (Ali, 4 Dec about 16:35: "train a baseline model so we can achieve ma'ams numbers, that'll be our baseline, we can then upscale it")
- **The number to reach:** PakSign (Naz et al., CVIU 260, 2025), 52 signs, 5 signers, 1,279 clips, single signs:
  Efficient-Sign_B4 **90.49 % +- 0.72** top-1, on a split "into an 80:20 ratio" with 4-fold cross-validation on
  the training part (Table 5; ST-GCN 52.56 %, MSE-GCN 87.01 %). The paper's own split is not published and it
  does not say that test signers are kept out of training.
- **Rule change, for this baseline only:** until now PakSign was a test set that this work never trained on.
  By Ali's instruction it is trained on here, in models of their own. No PakSign clip enters the sentence model.
  The data stays private (academic use, Dr. Neelma Naz).
- **Data:** the 1,279 point files as converted on 29 Oct (`data/landmarks/paksign`, the authors' MediaPipe
  Holistic points, frame taken as 480 x 480), whole clip, through this model's own steps (25 frames a second,
  the 49 points, x and y).
- **Model:** the encoder of the sentence model (as stage D), 52 outputs and the blank, one sign as the label.
  - **K0, from scratch.**
  - **K1, from the demo model:** the encoder starts from `D1_ALL_seed0_8N` (6,420 PSL signs; it never saw a
    PakSign clip), with a new output layer.
  Variation in training: the per-clip variation that arm D1 gives to the kind `single`, nothing new.
- **Protocol R, as the paper (random split):** 5 splits (seeds 0 to 4), each 80 % training and 20 % test, drawn
  within every sign so that all 52 signs are in both parts. Result = mean and standard deviation of the 5 test
  accuracies.
- **Protocol S, unseen signer (the rule of E.1):** 5 runs, each trained on 4 signers and tested on the fifth.
  Reported apart; this is the number that says what a new person gets.
- **Choosing the training length without the test:** for split seed 0 only, a quarter of the training part is
  set aside (validation); K0 and K1 are trained for 1,500, 3,000 and 6,000 steps on the rest; per arm the
  length with the best validation accuracy is used for all runs of that arm (a tie: the shorter). The schedule
  is stage D's, scaled to the length; K1 uses the same schedule. Nothing else is tuned, no test clip is looked
  at before the settings are fixed.
- **Answer and score:** the model is asked which of the 52 signs fits the clip best as a one-sign answer
  (highest CTC score); top-1 accuracy. Also given: the plain best-path reading being exactly the label.
- **How it is read (fixed now):** on protocol R, "at Ma'am's level" = mean at or above 89.77 % (her mean minus
  her standard deviation); "above" = our mean minus our standard deviation above 91.21 %; below 89.77 % = not
  reached, and the number is reported as it is. K1 against K0: a gap below 2 points on R (5 of 256 test clips)
  is not read as a difference. Protocol S is reported, not judged against the paper.
- **Runs:** 6 for choosing the length, then 2 arms x (5 + 5) = 20; one Kaggle session with GPU (alifsayali,
  private), after a rehearsal without GPU.
- **Limits known before the run:** not the paper's split and not its model selection; one architecture, no
  search; P4's points are the weakest (99 clips with the body found in under 80 % of the frames); 256 test
  clips per split, so one clip is 0.4 points.

## Addendum 21: stage S plan, psl.org.pk sentences in training (4 Dec 2026, about 16:44 PKT; written before it is built; NOT frozen)

**Why.** Stage D left one thing unsolved: a real sentence whose words the model knows as single signs only
(test 3: 98 % of the words wrong). Ali allowed on 1 Dec that the psl.org.pk sentence videos may be split into
training and test, and asked on 4 Dec for their glosses. Addendum 20.1 made draft glosses. This stage asks one
question: **does training on real sentences of the dictionary's signers make the model read real sentences it
has NOT seen?**

### S.1 Data and split (fixed by rule before any training; file `configs/psl_sent/s_split.json`)
- Only sentences whose draft (Addendum 20.1) has two or more signs, all of them in the sign list: 107 of the
  224. The label of a clip is the draft's signs without the optional ones.
- **X, twins:** the sentences that `configs/psl_sent/fesf_cslr_twins.csv` lists as twins of the 14 CSLRPSL2024
  sentences. Test only, reported on a line of their own (the model knows these sentences from other people).
- **U, unseen sentences:** 30 % of the remaining sentences, drawn within each draft length with seed 20261204;
  sentences with the same draft stay together. Test only: neither repetition of a U sentence is ever trained.
- **T, training sentences:** the rest (about 70 sentences, both repetitions, about 140 clips).
- The other 117 sentences (one sign, or a sign missing from the list) are not trained and not part of the new
  test; test 3 as before is still printed for them.

### S.2 Runs (one Kaggle session, two GPUs, alifsayali, private)
Both runs start from the demo model `D1_ALL_seed0_8N` and train 27,658 more steps (2N), seed 0, with stage D's
schedule shape and the peak learning rate at one third of stage D's (the model is already trained).
| run | recipe |
|---|---|
| `S0_ALL_seed0_2N` (control) | arm D1 unchanged |
| `S1_ALL_seed0_2N` | arm D1 with one more kind, `sent_real`, share 0.10 taken from the kind `written`: one T clip, whole, with its draft label, varied like the other real clips (Addendum 10, probability 0.5) |
The control exists so that "more training" is not mistaken for "real sentences".

### S.3 Tests
- **Test 10, unseen sentences (U):** word error against the draft label; sentences exactly right; share of the
  label's signs that appear in the answer in any place; average answer length against label length.
- **Test 11, twins (X):** the same numbers.
- **Tests 2, 5, 6 and 7** with the stage D limits, read against `D1_ALL_seed0_8N`.

### S.4 How it is read (fixed now)
- **S1 against S0 on test 10:** word error lower by 10 points or more = training on real sentences helps
  unseen sentences; a gap below 5 points = no difference; between = unclear. The share of signs found is read
  beside it with the same marks.
- The limits of D.7 on tests 2, 5 and 6 hold for S1; test 7 must not fall more than 5 points below 74.3 %.
- Whatever comes out, the demo model changes only by a new dated decision.

### S.5 Limits known before the run
- **The labels are Claude's guesses from the text, in training and in the test.** A wrong label in training
  teaches a wrong thing; a wrong label in the test counts a right answer as wrong. The numbers compare S1 with
  S0 under the same labels; they are not accuracy.
- Little data: about 140 training clips of about 70 sentences; U has about 30 sentences, 60 clips, about 100
  signs, so one sign is about one point. 117 of the 163 different signs occur in one sentence only, so most
  signs of a U sentence have no real-sentence example in T.
- Same signers and studio as the dictionary. Nothing here says anything about a new person or a phone.
- One seed.

## Addendum 22: the PakSign baseline (stage K) built, reviewed and frozen (4 Dec 2026, about 17:09 PKT; before any stage K GPU run and any PakSign score)

**Built** by a helper (Opus 5.5 high) from Addendum 20.2; checked by Claude (the splits with separate code: no
clip in both parts of any split, every sign in both parts of the random splits, each signer split = one whole
signer); reviewed blind by a second helper. A rehearsal kernel without GPU (`rumooz-psl-sent-k-cpu` version 1,
private) ran both phases, the choice of length and the scorer with the final code: all 10 short runs exit
code 0.

**Counts (VERIFIED on the files):** 1,279 clips, 109,828 frames at 25 a second (39 to 168 per clip, median 83).
Random splits: 1,023 training and 256 test clips each. The pilot: 767 training and 256 validation clips, wholly
inside the training part of split 0. Signer splits, test clips: P1 260, P2 259, P3 260, P4 243, P5 257.

**The blind review found nothing that must be fixed and no leak.** Its checks: the splits file rebuilt byte
for byte from the manifest; training reads only the training list through a guard that refuses test clips;
nothing is computed over the data set; no early stopping; the length is chosen from the pilot runs only; the
one-sign score equals a brute-force sum and torch's own CTC loss; the stage D model never saw PakSign (no
PakSign file hash among the 9,442 + 4,335 rows of its packs).

**To be stated with the results (review, section B):**
1. **Under the random split nearly every test clip has a twin in training:** 1,277 of the 1,280 test clips of
   the five splits have a clip of the same signer and the same sign in training (3.2 on average). That is the
   paper's protocol, and it is why the signer split is reported beside it.
2. The training length is chosen on clips that are test clips of other runs (the validation quarter overlaps
   the test parts of splits 1 to 4 and of every signer split). One choice among three lengths; as planned.
3. K1 starts from a model that already has 44 of the 52 words as outputs, learned from other people. The output
   layer is new. Whether a PakSign signer is also in the stage D data cannot be checked.
4. The five random-split accuracies share test clips (40 to 64 between two splits), so their standard deviation
   is optimistic. Ours is the sample standard deviation; the paper does not say which kind its 0.72 is.
5. The length is chosen with 767 training clips and used with about 1,020.
6. P4 has the weakest points (a hand found in 70 % of its frames; the others 83 % to 91 %).

**Built as the plan says, with these choices where it was open:** test part = 256 clips shared out within each
sign; training seed = the split's seed (signer Pk: k - 1); variation exactly what arm D1 gives the kind
`single`; both GPUs share one queue; the scorer withholds the reading if a run is missing.

**Frozen (sha256):**
  - `rumooz_ml/psl_sent/k_data.py` `f54ff517454e2e54797c17a46482ab2ecb0813c34b0b5cd59a15f2adbc89b037`
  - `scripts/psl_sent/k_pack.py` `674e436146ad04f04ff9dbd1bac295dfbe9e3924734bfefac92b33b09b316864`
  - `scripts/psl_sent/k_train_run.py` `9ac3684e212da825d552863897d2653531b0bc9389ebb015177b42b5755cfc6e`
  - `scripts/psl_sent/k_run_grid.py` `6bf72dcdd28c25d9cc73a4c020381262b14a381c62711eecefb72a857fe6d3fb`
  - `scripts/psl_sent/k_kaggle_driver.py` `8f9ea7c1350900f5b6ef750967d263b3a4a6964195eacd401e46eed631323d06`
  - `scripts/psl_sent/k_score_runs.py` `e22d3fbf5c2911178005b36933a5a5ac36cc4af720973c3183f267c38a52c934`
  - `tests/test_psl_sent_k_core.py` `a84c20d43019debf7e07582a49debe60bb5555f4d781cf9a4ae59a3762d161d6`
  - `configs/psl_sent/k_splits.json` `5a9781ecf157ed60b38318fc583ad59850be46416a0e3246d826bc68b6452cef`
  - `kaggle_upload/psl_sent_k/psl_sent_k_points_v1.npz` `758616f8fd2c14e9d1f839439e1e7fb0e5688ebc37c2b48f941bf010fbbcc9b4`
  - `kaggle_upload/psl_sent_k/psl_sent_k_code.bin` `b3177e3489e31bc6726003d8d44ef9fffe7867bb55852c397aeee5028981b946`
  - `results/kaggle_alifsayali_rumooz-psl-sent-d/psl_sent_d_runs/D1_ALL_seed0_8N/model.pt` `69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59`

Kaggle: private dataset `alifsayali/rumooz-psl-sent-k-data` (pack, code archive, the stage D model file); GPU
kernel `alifsayali/rumooz-psl-sent-k`. The PakSign pack and the code archive are not in git.

## Addendum 23: stage P plan, starting from American and Indian single signs (4 Dec 2026, about 17:12 PKT; written before it is built; NOT frozen)

**Why.** Ali, 4 Dec: "add asl isl side test" (E.3 of Addendum 19). Stage D showed that many signers help only
the words they sign (test 8: nothing for words trained from one person). **Question: does a model that first
learned single signs from many people in two other sign languages read new PSL signers better?** It is a side
test: Dr. Aimal's direction of 30 Nov is a PSL-only model, so the result is reported apart.

### P.1 Data (prepared again; the October files hold 10 points per hand and cannot be used)
- **ASL:** GISLR (Kaggle competition `asl-signs`, CC BY 4.0): about 94,477 clips of 250 signs by 21 signers,
  full MediaPipe points, read on Kaggle and brought to this model's input (25 frames a second, the 49 points,
  x and y, the frame taken as in the October preparation).
- **ISL:** INCLUDE (CC BY 4.0), OpenHands' pose files on the laptop: 4,284 clips of 263 signs, 75 points,
  frame 1920 x 1080.
- Every clip whole, one sign as its label, outputs of their own (`asl:<sign>`, `isl:<sign>`). No PSL clip.
- Checked before any training: counts, the share of frames with each hand, and skeleton pictures of some
  clips of each set beside a PSL dictionary clip (same side, upright, same scale).

### P.2 Runs (one Kaggle session, alifsayali, private; one GPU is enough)
| run | what |
|---|---|
| `P0_pre` | the stage D model from scratch on the ASL + ISL single signs: 27,658 steps, batch and schedule as stage D; each example: a sign drawn evenly over the 513 signs, then one of its clips; variation as arm D1 gives the kind `single` |
| `P1_ALL_seed0_2N` | arm D1 exactly as `D1_ALL_seed0_2N` (27,658 steps, seed 0, stage D's schedule), except that the encoder starts from `P0_pre`; the output layer for the 6,420 PSL outputs is new |
The comparison run exists: `D1_ALL_seed0_2N` (Addendum 18: test 7 44.8 %, test 8 5 of 168, test 5 85.3 %,
test 2 80.8 %, test 6 17.9 %, test 3 98.3 %, test 9 66.2 %).

### P.3 How it is read (fixed now)
- **Test 8** (168 clips, words trained from the dictionary signer only) and **test 7** (853 clips), `P1`
  against `D1_ALL_seed0_2N`: a gap below 5 points is not a difference (test 8: 8 clips); 5 points or more
  either way is reported as a gain or a loss.
- Tests 2, 5 and 6 with the limits of D.7; tests 3, 4 and 9 are printed.
- `P0_pre`'s own accuracy on held-out ASL / ISL signers is printed only to show that the first step learned
  something (3 GISLR signers and INCLUDE's own test list are kept out of it); it is not a result.

### P.4 Limits known before the run
- `P1` has seen twice as many training steps as `D1_ALL_seed0_2N` (the first half on other languages). A gain
  cannot be told apart from "more steps" by this pair alone; `D1_ALL_seed0_8N` (four times the steps, PSL
  only: test 7 74.3 %, test 8 11 of 168) is the other reference.
- One seed. Other languages, other cameras; GISLR clips are short and often show one hand only.
- Earlier single-sign work (October): the joint ASL + ISL model helped new signers with 1 or 2 examples per
  word; adding the Indian FDMSE set made PakSign worse.
- Neither set contains sentences; nothing is expected on test 3.

## Addendum 24: stage S built, reviewed and frozen (4 Dec 2026, about 17:15 PKT; before any stage S GPU run)

**Built** by a helper (Opus 5.5 high) from Addendum 21; reviewed blind by a second helper. Unit tests: 21 pass
(10 of stage S, 11 of stage D). No existing file was changed.

**The split (VERIFIED by the builder and, with separate code, by the reviewer):**
| group | sentences | clips | label signs (different) |
|---|---|---|---|
| T, training | 66 | 132 | 211 (112) |
| U, unseen sentences, test 10 | 29 | 58 | 94 (58) |
| X, twins, test 11 | 12 | 24 | 34 (24) |
| other (test 3 only) | 117 | 238 | |
107 sentences are usable (a sentence with an optional sign that is missing from the list is not). T clips are
104 to 345 frames long.

**Base line, the unchanged demo model `D1_ALL_seed0_8N` (builder's run on the laptop; its 82 answers equal the
stored answers of the GPU run):** test 10: 97.9 % of the words wrong, 0 of 58 clips right, 4 of 188 label signs
found, answer 1.03 signs long against 3.24; test 11: 95.6 %, 0 of 24, 3 of 68.

**Blind review: no leak, no code fault.** Its checks: the split re-derived with its own code (identical);
training can read only the 132 T clips of psl.org.pk (the other 320 stay forbidden); no video file in two
groups; the dictionary outputs that carry "[sentences]" are trained from HFAD clips, not from these videos;
every sentence with the same English text as a CSLRPSL2024 sentence is in X or "other"; the two repetitions are
cut in the rest between them; over 400,000 simulated draws the new kind has a share of 0.0999 and every example
that is not `written` is the same in S0 and S1.

**Three decisions the review asked for, fixed now, before the run:**
1. **Three unseen sentences lie inside training sentences** (their labels appear, in order, inside a T label):
   4271 "can I help you" and 4310 "how are you" inside T's "how can I help you", 4384 "what is your name"
   inside T's "what is your husband's name" (6 of 58 clips, 16 of 188 label signs). **The rule of S.4 is read on
   test 10 WITHOUT these three sentences** (26 sentences, 52 clips); the number with them is printed beside it.
2. **The optional question sign.** The draft labels leave out `what` at the start of yes/no questions, while
   the CSLRPSL2024 training labels have it. **For tests 10 and 11 a `what` at the start of an answer is
   ignored** in the line the rule is read on (the plain line is printed beside it). If test 2 falls in S1
   because `what` is left out there, that is reported as a cost of the unchecked labels.
3. **Variation of the new kind:** as built: the usual variation always and the strong variation of Addendum 10
   with probability 0.5 (stage D's own real-clip kinds always get the strong one). Each T clip is seen about
   670 times in the run.
The four lines are computed by `scripts/analysis/psl_sent_s_strict.py`, written before the run. S1 worse than
S0 by 5 points or more is called "worse" (the builder's scorer says "unclear" there).

**To be stated with the results:** 53 of the 94 label signs of U occur in some T label (20 of 58 different
signs); S0 sees again the first quarter of the examples the demo model was trained on, S1 the same except where
the new kind replaces them, both with a fresh optimiser; the 2,000,000 written sentences may contain a U
label as a stitched sentence (the same in both runs; not measured); "within each draft length" means the
label length without the optional signs.

**Frozen (sha256):**
  - `rumooz_ml/psl_sent/s_data.py` `05489b1dc5fc8eb7ca4f4ca48a44f217fe7ba600dd2a1a8d928370f0b89971ec`
  - `rumooz_ml/psl_sent/s_compose.py` `2dd3a59160e14f2a25f4d7476bd3d41a507f72bbe1b9b6bac7fe17389170e0d6`
  - `scripts/psl_sent/s_prepare.py` `7cdbc4d3ba42c13bf7067c3cd5a60921d4e6adc4b1fa8869d5e9873a3180588d`
  - `scripts/psl_sent/s_train_run.py` `7dfcb3fa379b6ae66c23befc3598c387164acbeebeb9d5919c641c1dee544e51`
  - `scripts/psl_sent/s_run_grid.py` `d368f29b05343264b631439003b645a6c8fc0e69475af7c34380ac9a9820a5d4`
  - `scripts/psl_sent/s_kaggle_driver.py` `d4cab5c4f9af91199dc632a236fd86fd9713a7f204774692bf2c6874e103099e`
  - `scripts/psl_sent/s_eval_saved.py` `3bf71a40ff8b16354931b7c2c319321277bba115d69c4a0367a71759aeab3c98`
  - `scripts/psl_sent/s_score_runs.py` `14c0befea051ac52358b251361b508e42e30ed8292cd489457027d17484a854b`
  - `scripts/analysis/psl_sent_s_strict.py` `2a22262c4cb0b4803f2976a4601656df1fbebbdd24f14115dea7ac3758b73c45`
  - `tests/test_psl_sent_s_core.py` `dd856c66f69c9a2c6b105be6ebc03a64c619f967d400629a451707a343af444b`
  - `configs/psl_sent/s_split.json` `3f2468ebc872720c635fcb8dafcd7e34c696bc2f6496cf7257551dc35e0a0ca7`
  - `data/manifests/fesf_sentence_gloss_draft_v1.tsv` `bbca68ced736cfa925c30cae6cc9cd6c15291f061377d999bd4d7cef332e18e0`
  - `configs/psl_sent/fesf_cslr_twins.csv` `1250398126a482d186dd3a0557e499f0ef052ec9913db89fac25e11b68376bd9`
  - `results/psl_sent/stage_s/baseline_D1_ALL_seed0_8N.json` `6ff08a6f07b900370ccabb701805259a8c6b5b64fbb6c5b1f4e8a68a4b634b1e`
  - `results/kaggle_alifsayali_rumooz-psl-sent-d/psl_sent_d_runs/D1_ALL_seed0_8N/model.pt` `69dda0de2e4f1feec2c60f22aa50d581bbf67acf5f671b202d2cb7a468924e59`

## Addendum 25: stage P built, reviewed and frozen (4 Dec 2026, about 17:48 PKT; before any stage P GPU run)

**Built** by a helper (Opus 5.5 high) from Addendum 23; reviewed blind by a second helper; Claude looked at the
skeleton sheets (`data/qc/stage_p/include_vs_paksign.png`, `gislr_sample_vs_paksign.png`: upright, the same
way round as the PakSign clips beside them; the ASL clips are close-ups with one hand, elbows often outside
the picture). Unit tests: 6 pass. No existing file was changed.

**Data (VERIFIED by builder and reviewer with separate code):**
- **ISL:** 4,284 clips of **262** signs (the 263rd sign of the lists, "Second (Number)", has no pose file), 275,335
  frames, 33 to 154 per clip; left hand found in 84.1 % of the frames, right hand in 78.3 %; 816 clips on
  INCLUDE's own test list are kept out of the first step. Pack 34.7 MB.
- **ASL:** a probe on Kaggle converted every 100th clip (945 clips, 0 errors, 35 clips a second; hands found
  in about 30 % of the frames each; 2 to 257 frames per clip, median 19). The full conversion of 94,477 clips
  runs as kernel `rumooz-psl-sent-p-gislr-prep` (no GPU). Three signers are kept out of the first step (30680,
  4718, 18796: 10,339 clips).
- **Outputs of the first step: 512** (250 `asl:` and 262 `isl:`), not the 513 of Addendum 23.

**Blind review: the comparison is honest and the conversions are right.** `P1` calls stage D's own training
with arm D1, set ALL, seed 0, 27,658 steps; only the encoder's start weights differ, and its new output layer
is the very one D1 drew; the first step can read only ASL and ISL clips; body proportions and hand sides of
both sets were checked with the reviewer's own conversion; scoring a copy of D1's stored answers as if it
were P1 gives a gap of 0.0.

**Fixed now, before the run:**
1. The GPU run is started only if the conversion's own record shows **94,477 clips and 0 errors** (a failed
   clip is otherwise dropped silently).
2. **The ASL clips are used as recorded** (9 of the 21 signers sign mainly with the left hand, October's
   count); the variation mirrors one example in four anyway. This can lower the gain, not create one; a result
   of "no difference" does not rule out a start with all signers turned to one hand.
3. **Signs are drawn evenly, so about half of the first step's examples are ISL** (3,468 training clips, each
   seen about 131 times; an ASL clip about 5 times). As built.
4. **The first step's own check:** top-1 on the three held-out ASL signers. Chance is 0.4 % (1 of 250 ASL
   signs). Below 4 % the first step is called "did not learn" and `P1` is reported under that heading. The ISL
   number is printed only (INCLUDE's test list shares signers with its training list).
5. **After the run, before reading:** `P1`'s recorded inputs (packs, lists, sign list, sentence lists) and its
   example kinds must equal those of `D1_ALL_seed0_2N`; if not, no reading.
6. On test 8 a difference needs 9 of 168 clips (8 clips = 4.8 points = no difference).
7. The pictures compare with PakSign clips, not with a dictionary clip as P.1 said. The ASL data comes through
   the public Kaggle mirror `carolineyyy/merged-islr-data` (the competition data is CC BY 4.0).

**Frozen (sha256):**
  - `rumooz_ml/psl_sent/p_data.py` `a6e0405e9c404d319b9cb931946f93e36b2c280c5bee131eeed6f2137dfc9838`
  - `scripts/psl_sent/p_pack_include.py` `33ee2dff155d5310750c70ab7d51ef4d09e75c3d7aa163f9e6fd36caba6da240`
  - `scripts/psl_sent/p_pack_gislr.py` `4497dd48627b4c0bbed042eeb1ea257511c5c1831ca4e0afc14d343a10033cd9`
  - `scripts/psl_sent/p_kaggle_prep_driver.py` `86ce0e6ee216d17e03f05e7ce74f0049fa49841e84f51563f82bc9ea56634082`
  - `scripts/psl_sent/p_train_run.py` `9a0e99e49784b220674fdfa0dcbd705527c97e244ad3633d73696aaec13073dd`
  - `scripts/psl_sent/p_kaggle_driver.py` `68c2549a169963d7f2f6c923315b449e492b4881da1f380aeb98bb8cfe437a01`
  - `scripts/psl_sent/p_score_runs.py` `64da0498d841a9aafa3afd026eff902a70ea7ece949bde8c4e9f8e63a21b213c`
  - `scripts/analysis/p_skeleton_sheet.py` `abd8903a7b3c971b9cebc883f3c5af94fb10c8f599fc51a4fd06eb8f491af2c3`
  - `tests/test_psl_sent_p_core.py` `11625a434326bb55d50ae14d66d16193631f37e6e339db4430a60e7d69baaa55`
  - `configs/psl_sent/p_outputs.json` `fb9bba1c18417cbacea4073f623fc946feecd55d3cdb2e4ba868f58d649b9a30`
  - `kaggle_upload/psl_sent_p/psl_sent_p_include_v1.npz` `cb2ca9a6aed1c41bf50028c7e77edbb917f910dcd023c6974d2b3bbd00cbfe04`
  - `kaggle_upload/psl_sent_p/psl_sent_p_code.bin` `ca0818dd6da1c3b55a0851a4797f49707331b9145646ac44df3d8310a8187a17`

## Addendum 26: the PakSign baseline, results (4 Dec 2026, about 19:28 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-k` version 1 (private) waited 72 minutes for a GPU, then ran
0.89 hours on two Tesla T4: 26 of 26 runs at the first attempt, exit code 0. Scored with the frozen
`k_score_runs.py` (`results/psl_sent/stage_k/RESULTS.md`, `results.json`); every accuracy counted again by
Claude with a separate script (`scripts/analysis/psl_sent_k_hand_check.py`): same numbers.

**Choosing the length (validation quarter of split 0's training part, 256 clips):** K0 81.25 % / 86.33 % /
84.77 % at 1,500 / 3,000 / 6,000 steps; K1 96.09 % / 96.88 % / 96.09 %. Both arms: 3,000 steps.

**Protocol R, as the paper (five random 80:20 splits, 256 test clips each), top-1:**
| model | split 0 | 1 | 2 | 3 | 4 | mean +- SD |
|---|---|---|---|---|---|---|
| PakSign paper, Efficient-Sign_B4 (its own split) | | | | | | **90.49 +- 0.72** |
| K0, our model from scratch | 225 | 235 | 229 | 227 | 230 | **89.53 +- 1.47** |
| K1, our model started from `D1_ALL_seed0_8N` | 249 | 251 | 249 | 249 | 254 | **97.81 +- 0.86** |

**Protocol S, a signer the model never saw (five runs, each tested on one whole signer), top-1:**
| model | P1 (260) | P2 (259) | P3 (260) | P4 (243) | P5 (257) | mean |
|---|---|---|---|---|---|---|
| K0 | 166 | 181 | 182 | 141 | 156 | **64.49 %** |
| K1 | 219 | 197 | 219 | 175 | 192 | **78.25 %** |
Top-5: K0 99.2 % (R) and 92.2 % (S); K1 99.8 % (R) and 95.2 % (S).

**Read by the rule of 20.2 (written before the run):**
- **K1 is "above":** its mean minus its standard deviation is 96.96 %, over the mark of 91.21 %. 7.3 points
  above the paper's number.
- **K0 is "not reached":** 89.53 % against the mark of 89.77 % (the paper's mean minus its standard deviation):
  0.24 points short, less than one test clip (0.39 points). From scratch our model is at the paper's level
  within the spread of the splits, but by the rule it is not counted as reached.
- **K1 against K0: 8.28 points, a difference** (mark: 2). Starting from the PSL model is worth 8 points on the
  random split and 13.8 points on an unseen signer.

**What must be said with these numbers (Addendum 22):**
- Under the random split 1,277 of the 1,280 test clips have a clip of the same person and the same sign in
  training. **The same models read a person they never saw far worse: 64.5 % and 78.3 %.** The paper gives no
  such number; its split is not published.
- K1's start model already had 44 of the 52 words as outputs, from other people. It never saw a PakSign clip.
- Not the paper's split, not its model selection; the five accuracies share test clips, so the standard
  deviations are optimistic; one architecture, no search.
- For an unseen signer the weakest signs of K1 are `turn on` (5 of 25; 11 times read as `turn off`), `you` (6 of
  25), `difficult` (7), `early` and `future` (10 each); 11 of the 52 signs are right in every clip. P4, whose
  points are the weakest, is the weakest test signer in both arms.

**What it says.**
1. On PakSign's own kind of test our sentence model, used as a single-sign reader, matches the published model
   from scratch and passes it clearly once it starts from our PSL training.
2. The honest number for a new person on these 52 signs is 78 %, not 98 %. The step from "a person in the
   training data" to "a new person" costs about 20 points here, as in stage D.
3. This is single signs. Nothing here reads a sentence.

**Kept:** all 26 models in `results/kaggle_alifsayali_rumooz-psl-sent-k/psl_sent_k_runs` (509 MB, local, not
in git). PakSign stays private and is trained on in these models only. GPU quota after the run: 17.18 of 30
hours used.

### 26.1 Finding dictionary signs in the sentence videos by direct comparison (report; Ali, 4 Dec about 18:15)
Ali asked whether the sentences can be labelled by comparing them with the dictionary signs. Tried without any
trained model (`scripts/analysis/fesf_dict_spotting.py`): each draft sign's dictionary clip, cut to the sign and
tried at four speeds, is slid over the sentence clip with time warping on hand place and hand shape, and ranked
against 120 random other dictionary signs on the same clip. **All 224 sentences: 198 of 1,122 draft signs rank
in the best 5 % (17.6 %); the same signs on a wrong sentence clip 8.6 %; chance 5 %.** The median rank of a
draft sign is 15.0 % (wrong clip 18.3 %; no information would be 50 % for both, so draft signs are simply
"easier" signs than random ones). Found reliably: `eye` 18 of 18, `use` 9 of 16; nearly never: `you` 9 of 182,
`i (me)` 0 of 74 (short pointing signs). Where two or more signs are found in a clip (32 clips), their places
follow the draft's order in 19. **It is not a labeller:** about four signs in five are not found, and a label
error of 15 % to 20 % is out of reach this way. The signs inside a sentence are too far from their dictionary
form (shorter, joined), which is the same thing test 3 measures.

## Addendum 27: stage S results, psl.org.pk sentences in training (4 Dec 2026, about 20:05 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-s` version 1 (private) waited about 75 minutes for GPUs,
then ran 1.34 hours on two Tesla T4: S0 and S1 at the first attempt, exit code 0. Scored with the frozen
`s_score_runs.py` (`results/psl_sent/stage_s/RESULTS.md`, `results.json`) and with
`scripts/analysis/psl_sent_s_strict.py` (written before the run; its "all" lines equal the scorer's numbers).
S1 drew 88,350 examples of the new kind (10.0 %); every other kind is the same as in S0 within a few examples.

**Unseen real sentences (test 10) and twins (test 11), against the draft labels:**
| model | test 10, the line the rule is read on (26 sentences, 52 clips, 172 signs; leading `what` ignored) | test 10, all 58 clips | test 11, twins (24 clips, 68 signs) |
|---|---|---|---|
| base line `D1_ALL_seed0_8N` | 97.7 % of the signs wrong; 4 found | 97.9 %; 4 of 188 found | 95.6 %; 3 found |
| `S0_ALL_seed0_2N` (control: more training, no real sentences) | 98.8 %; 2 found | 98.9 %; 2 found | 95.6 %; 3 found |
| **`S1_ALL_seed0_2N` (132 real sentence clips in training)** | **83.7 %; 28 found (16.3 %)** | 81.9 %; 35 found (18.6 %); 1 clip exactly right | 72.1 %; 19 found (27.9 %); 2 exactly right |
Ignoring a leading `what` changes no number on test 10.

**Read by S.4 and Addendum 24 (written before the run):**
- **S1 against S0 on the strict line: 15.1 points less word error, 15.1 points more signs found: "helps"** (mark:
  10 points). More training alone does nothing (S0 is no better than the base line).
- **All limits kept by S1:** test 2 80.8 % (limit 75.8 %), test 5 94.7 % (83.3 %), test 6 word error 16.7 %
  (23.3 %), test 7 75.5 % (69.3 %). S0: 83.1 %, 94.3 %, 14.7 %, 76.2 %. Test 2 is 2.3 points lower in S1 than in
  S0 (the cost named in Addendum 24, within the limit).
- **Test 3 on the 117 other sentences** (old keyword labels, 222 clips): S0 98.6 %, S1 87.8 % of the words
  wrong.

**What the gain consists of (looked at after the run):** nearly all of it is the two signs that occur in many
training sentences: `you` is found in 19 of 32 unseen-sentence clips (S0: 1 of 32), `i (me)` in 8 of 10 (0 of
10); `help` 2 of 2, `good` 2 of 6, `this` 2 of 8. Signs that training has in one sentence or none are still
not found. The answers are still short: 1.28 signs on average against 3.24 in the label (S0 1.07). Some
"wrong" answers are near-synonyms of the label (`yours | mobile number` for `you | telephone number | what`),
which the unchecked labels count as errors.

**What stage S says.**
1. **Real sentences in training are what moves real sentences.** This is the first time anything lowered the
   error on real sentences the model had not seen (98.8 % to 83.7 %), with 132 clips and unchecked labels.
2. **It teaches a sign in its sentence form only for signs it has several real examples of.** 117 of the 163
   signs occur in one sentence only; for those nothing was learned. The gain will follow the number of
   labelled real sentences per sign.
3. Nothing was lost on the other tests.
4. Same signers and studio as the dictionary; one seed; labels are guesses in training and in the test. The
   numbers compare S1 with S0; they are not an accuracy.

**Not decided here.** `S1_ALL_seed0_2N` is not made the demo model (S.4: only by a new dated decision). What
follows from it: more labelled real sentences per sign (the check sheet filled in by a person who knows PSL
would make the 106 sentences with missing or doubtful signs usable and the labels real; the lesson videos and
UET's 648 annotated sentences are the next sources).

**Kept:** `results/kaggle_alifsayali_rumooz-psl-sent-s/psl_sent_s_runs` (both models, local, not in git).

## Addendum 28: stage P results, starting from ASL and ISL single signs (4 Dec 2026, about 20:58 PKT)

**How it ran.** The ASL conversion (kernel `rumooz-psl-sent-p-gislr-prep`, no GPU) gave 94,477 clips of 250
signs with 0 errors, the condition of Addendum 25. Kernel `alifsayali/rumooz-psl-sent-p` version 1 (private)
ran 1.66 hours on one Tesla T4: `P0_pre` 22.6 minutes, then `P1_ALL_seed0_2N` 77 minutes, both exit code 0.
Scored with the frozen `d_score_runs.py` counting through `p_score_runs.py`
(`results/psl_sent/stage_p/P_RESULTS.md`, `p_results.json`); tests 4 to 9 counted again by Claude with the
stage D hand-check script: same numbers.

**Checks fixed in Addendum 25, before reading:**
- `P1`'s recorded data inputs (both packs, the lists, the sign list) have the same hashes as those of
  `D1_ALL_seed0_2N`; its settings differ only in the name and the start weights; **it drew exactly the same
  training examples** (the same count of every kind, 1,765 examples drawn again for length in both runs).
- **The first step learned:** on the three ASL signers it never saw, 4,094 of 10,339 clips right (39.6 %; chance
  0.4 %; mark 4 %). ISL test list 794 of 816 (printed only; same signers as its training).

| run | steps | test 7: new signers, trained words (853) | test 8: new signers, dictionary-only words (168) | test 5 (300) | test 2 | test 6 word error | test 9 word error | test 3 | test 4 |
|---|---|---|---|---|---|---|---|---|---|
| `D1_ALL_seed0_2N` (from scratch) | 27,658 | 382 (44.8 %) | 5 (3.0 %) | 85.3 % | 80.8 % | 17.9 % | 66.2 % | 98.3 % | 64.1 % |
| **`P1_ALL_seed0_2N` (from ASL + ISL)** | 27,658 | **441 (51.7 %)** | 13 (7.7 %) | 89.7 % | 79.2 % | 15.2 % | 61.8 % | 98.0 % | 61.5 % |
| `D1_ALL_seed0_8N` (PSL only, four times the steps) | 110,632 | 634 (74.3 %) | 11 (6.5 %) | 96.3 % | 82.3 % | 15.2 % | 45.6 % | 98.0 % | 52.6 % |

**Read by P.3 (written before the run):**
- **Test 7: +6.9 points (59 clips more): a gain** (mark: 5 points).
- **Test 8: +8 clips (4.76 points): no difference** (9 clips were needed, Addendum 25). It is one clip under the
  mark, in the direction of a gain.
- Limits kept: test 2 79.2 % (75.8 %), test 5 89.7 % (83.3 %), test 6 15.2 % (23.3 %).
- Nothing on real sentences, as expected (test 3 98.0 %).

**What it says, and what it does not.**
1. Starting from many signers of two other sign languages makes the same PSL training read new PSL signers
   somewhat better for words that also have many PSL signers (44.8 % to 51.7 %).
2. For words that PSL training has from one person only, the question this stage was built for, the result is
   **"no difference" by the rule**: 13 of 168 against 5. The foreign signers do not replace PSL signers.
3. `P1` has had twice the training steps of the run it is compared with (the first half on other languages),
   so "more steps" and "other languages" cannot be told apart by this pair; the PSL-only run with four times
   the steps is far ahead on test 7 (74.3 %). D0 and D1 at the same length already differ by 2.8 points on
   test 7. One seed.
4. The ASL clips were used as recorded (left-handed signers not turned), half of the first step's examples were
   ISL clips seen about 131 times each: a start prepared differently could do better or worse.
5. Side test only: the main line stays PSL-only (Dr. Aimal, 30 Nov). The demo model is unchanged.

**Kept:** `results/kaggle_alifsayali_rumooz-psl-sent-p/psl_sent_p_runs` (both models, local, not in git).
GPU quota after the three sessions of the evening: 19.24 of 30 hours used (refresh 5 Dec 05:00 PKT).

## Addendum 29: Ali's checked glosses; 14 papers read; stage L plan, ideas from the papers tested on PakSign (5 Dec 2026, about 03:59 PKT; written before stage L is built or run)

### 29.1 Glosses checked by Ali (report)
Ali (a child of deaf adults) checked 29 of the 30 sentences of the short sheet against the videos and wrote the
signs he saw (`data/manifests/fesf_sentence_gloss_checked_ali_v1.tsv`; his own words are kept beside the
mapping to our sign list; two mappings are marked unsure). Against them (VERIFIED,
`scripts/analysis/fesf_gloss_draft_vs_checked.py`):
- **Claude's draft was exactly right for 16 of 29 sentences (55 %) and had a sign error of 31.5 %** (28 of 89
  signs), leaving the question sign aside; 7 drafts had the right signs in the wrong order, 6 had other signs.
- **Ali added a question sign at the end of 10 of the 11 questions** (`question mark`, an entry of our sign
  list). The draft never had it; 98 of the 224 sentences are questions. With it the draft is exactly right in
  10 of 29 (sign error 36.4 %).
- The order follows no single rule: some sentences are in Urdu order (`I | SHOPPING | GO`), some in English
  order (`I | NEED | APPLY | LEAVE`).
- Stage S scored again on the 15 checked test sentences (30 clips): against the checked labels S0 has 95.1 % of
  the signs wrong and S1 75.6 % (against the draft labels 96.4 % and 76.2 %). The reading of Addendum 27 holds
  on real labels.

### 29.2 The 14 papers Ali added (folder `december downloaded papers`; read in full by a helper, key numbers checked by Claude in the text of four of them)
**None of the 14 tests on a person kept out of training, and none reads real continuous sentences.**
| paper | what it reads | input | classes | its number | for us |
|---|---|---|---|---|---|
| Mujeeb 2023 | alphabet handshapes (+3 moving letters) | images, black background | 36 + 3 | 96.12 % / 98.59 % | no: still pictures of letters |
| Leiva 2025; Rahman 2023; Karim 2023 | 10 / 10 / 9 gestures | sensor gloves | 10 | 0.96 to 0.98; 71.4 % | no: gloves; we use a phone camera |
| Farooq 2023 | English text to PSL gloss (for an avatar) | text, about 50,000 sentence pairs | - | BLEU-1 0.83, BLEU-4 0.51, WER 0.17 | for the text side (29.3) |
| Hamza and Wali 2025 | 80 one-hand dictionary words | MediaPipe hand paths drawn as pictures | 80 | 92.50 % | ideas L4; the method itself: see below |
| Hamza and Wali 2023 | 80 dictionary words | raw video (C3D, I3D, TSM) | 80 | 93.33 % | ideas L1, L5; the method itself: see below |
| Revathi 2025 | ASL alphabet | images | 29 | "96 %" | no: ASL letters, mostly a plan |
| Nawaz 2025 | 5 whole sentences as 5 classes | MediaPipe hands | 6 | 100 % on 30 clips | no as a model; ideas L2, L5 |
| Kadu 2024 | ISL handshapes | hand points | 27 | 96.9 % | no: still handshapes |
| Imran 2021; Kausar 2016; Raees 2016; Shah 2021 | PSL alphabet / digits | images | 21 to 37 | 80 % to 92 % | no: still pictures of letters |
**Why the two dictionary-word methods are not rebuilt:** both train on the first repetition of a dictionary
video and test on the second (same person, same video). That is our test 5, where the demo model has 96.3 % of
300 words right among 6,420 outputs; they report 92.5 % and 93.3 % among 80. The raw-video models also need the
videos (PakSign has points only) and far more compute than the app allows.
**Already known from our own stages:** cutting the dictionary clips to the sign and joining them into
sentences (the natural reading of Hamza and Wali 2023, section 6) is what stages A to D do; it does not read
real sentences (test 3, 98 %).

### 29.3 Farooq 2023 against Ali's checked glosses (report)
Its examples put the verb last and drop small words ("Mother car drive now"). That is the rule Claude's draft
followed, and Ali's check shows the draft's order right in about half of the psl.org.pk sentences. So a rule
for English to PSL order cannot label these videos; the paper's 50,000 sentence pairs (not public: "Code
availability Not applicable") would matter for the text side (signs to a sentence, and Waleed's avatar).

### 29.4 Stage L: five ideas from the papers, tested on PakSign with a signer never seen
All on the stage K data and code (Addenda 20.2, 22, 26), 3,000 steps, **protocol S (five runs, each tested on
one whole signer)**. Base lines (Addendum 26): K0 (from scratch) 64.49 %, K1 (from the PSL model) 78.25 %.
| test | idea, and where it comes from | runs |
|---|---|---|
| **L1 no variation** | Hamza and Wali 2023: variation of the training clips is what makes little data work (66.67 % to 93.33 %). Ours is on by default; here it is switched off | K0 and K1 without any training variation |
| **L2 smoothing and speed** | Nawaz 2025: a 3-frame moving average of the points and frame-to-frame differences as extra inputs | K0 with both (the input doubles, so K1 cannot be used) |
| **L3 gap filling** | Leiva 2025 and Hamza and Wali 2025: fill points the tracker lost. A point missing for at most 5 frames is filled on a straight line between its neighbours and counts as found | K0 and K1 |
| **L4 voting over groups of points** | Hamza and Wali 2025: one model per point, majority vote (77 % to 92.5 %). Here: models on (right hand + body), (left hand + body), (both hands, no body) and the K0 base line on all points; their scores are added | 3 new K0 models per signer; **against** 3 more K0 models on all points with other seeds, voted the same way with the base line, so that "voting" and "groups" can be told apart |
| **L5 unknown signs** | Hamza and Wali 2023 (a confidence threshold) and Nawaz 2025 (an "Other" class) | on random split 0, from the PSL model: (a) trained on 42 signs, 10 signs never trained; how well the top score separates known test clips from clips of the 10 unknown signs (area under the curve; share of unknown clips rejected when 95 % of the known clips are kept); (b) 32 signs, 10 other signs trained as one class "other", the same 10 unknown signs: share of unknown clips answered "other" |
**How it is read (fixed now):** on protocol S, mean of the five signers against the base line of the same arm:
3 points or more up = helps, 3 or more down = hurts, between = no difference. L4: groups against seeds, 2 points.
L5 is reported. Nothing is chosen on test clips; no setting is tuned.
**Limits:** 52 single signs, 5 signers, one seed per run (except the seeds of L4); the ideas are tested in our
model, not in the papers' own models; nothing here is about sentences.

## Addendum 30: stage L built and frozen (5 Dec 2026, about 04:17 PKT; before any stage L GPU run)

**Built** by a helper (Opus 5.5 high) from 29.4 on top of the frozen stage K code (no existing file changed;
unit tests of stages L and K: 26 pass). **Checked by Claude by reading the core code** (gap filling, smoothing
and differences, group masking, the run without variation, the guarded pack); **no second helper reviewed it**
(stage K's data path, splits and guard, which the blind review of Addendum 22 covered, are reused unchanged).
The helper decoded the five stage K base-line models on the laptop for the votes of L4: the top answer from
the 52 scores equals the stored stage K answer on all 1,279 clips (mean 64.49 %).

**Choices where 29.4 was open (as built):**
- L2: all 182 coordinate inputs get a difference channel (input 191 to 373 numbers); smoothing after the
  training variation, right before the features.
- L3: filling on the clip before the variation; body points one by one, each hand as a whole.
- L4: points hidden after the variation; the three group models use the fold's stage K seed (the same examples
  as the base-line model); the seed models use that seed + 100, + 200, + 300.
- L5: the signs drawn with seed 20261205: unknown = afraid, autumn, brother, calm, cold, complete, early, future,
  happy, night; "other" = appreciate, ask, baby, come, fail, knock, pass, say, scissors, see. On random split 0:
  828 training clips; test 206 known and 50 unknown clips (L5b: 157 known, 49 "other", 50 unknown). Training can
  read no clip of the unknown signs. In L5b "other" is drawn as often as one sign. The 95 % threshold is set on
  the known TEST clips themselves (a description of how well the score separates, not a tuned setting).
- No model files are saved (57 runs); every run stores its 52 scores per test clip.

**Frozen (sha256):**
  - `rumooz_ml/psl_sent/l_data.py` `83cc1f7e852398206b2982f0308785d5c47524fe1cf48a9c1792414d20e53cb6`
  - `scripts/psl_sent/l_train_run.py` `abd08aa8b44bbbd10617281a51d8eee4cc0775aa4dd38aa1912be763b923c8cb`
  - `scripts/psl_sent/l_run_grid.py` `3cb4b566063622fceb418712a7195f4d98108bca8ee79c55c04c7ea9df0ee5d3`
  - `scripts/psl_sent/l_kaggle_driver.py` `5a5f2c719dc594063367c6a3e56680eca2e075839faeec5cd585de25e1660846`
  - `scripts/psl_sent/l_score_runs.py` `6015f8d6b3a4a6728ac16a02cec1739f437f52209c9bdad688bbe0377d99feee`
  - `scripts/psl_sent/l_pack.py` `f1acfb6dc24bd1d3e2852ba111315b280c63f523d4454832d668ffa31ab240d0`
  - `tests/test_psl_sent_l_core.py` `112398c0d6d5aeff76982e45bbeb0df345ce7000d526656a6919931b1b4ab59c`
  - `kaggle_upload/psl_sent_l/psl_sent_l_code.bin` `4b5a6b6ae433b59a276a9c86c5a914f81f204cd5442fd337698e5d7d949fa9da`

## Addendum 31: stage W plan, a word model beyond the PakSign paper (5 Dec 2026, about 04:21 PKT; written before it is built; NOT frozen)

**Why.** Ali, 5 Dec about 04:15: train a model on words like PakSign; we have far more word data than the paper,
so a better word result could be reported now, with real sentences named as the goal for the final defence.
What already stands (Addendum 26): on PakSign's own kind of split 97.81 % against the paper's 90.49 %, and
78.25 % for a signer never seen, a number the paper does not have. Stage W adds what only our data can show.

### W.1 How many people does a word need? (the signer curve)
- **Data:** the 34-signer word set (W34): 81 words, 4,087 clips; the 8 test signers of stage D (853 clips, 79
  words) are the test, as in test 7; the 26 others are the training signers. Signers did not all sign the same
  words (most gave 72 clips, one gave 1,185).
- **Model:** as stage K: the sentence model's encoder as a single-sign reader with an output per W34 word;
  3,000 steps (stage K's chosen length, not tuned again); variation as arm D1 gives the kind `single`.
  - **from scratch**, and
  - **from `C1_ALL_seed0`** (the PSL model of 3 Dec: the dictionary and the 14 real sentences; it never saw a
    W34 clip; on these test clips it has 2.3 %).
- **Runs:** training on n = 1, 2, 4, 8, 16 and 26 training signers. The signers are put in a random order with
  a fixed seed and the first n are taken; for n = 1, 2, 4, 8 three different orders (seeds 0, 1, 2), for 16 and
  26 one. 14 runs per arm, 28 in all.
- **Reported:** top-1 on the 853 test clips against n; and, pooled over the runs, top-1 against the number of
  training signers who signed THAT word (0, 1, 2, 3 to 4, 5 to 8, 9 or more), because that is what a word needs.
- **Read as:** a description, no pass mark. It answers how many people must record each word of the
  demonstration, and it is the figure a word paper needs.

### W.2 PakSign, unseen signer, with the rest of our PSL word data
- Arm K1 of stage K (start from `D1_ALL_seed0_8N`, 3,000 steps, protocol S), with the clips of the same 52 words
  from our other sources added to training: the dictionary and HFAD clips (44 of the 52 words; 17 of them with
  three HFAD signers) and the W34 training-signer clips (11 shared words: brother, cold, come, difficult,
  father, happy, open, sad, say, see, you). Half of the examples are PakSign clips, half from the other
  sources. Test as stage K: one whole PakSign signer per run. 5 runs.
- **Read against K1's 78.25 %:** 3 points or more up = more PSL word data from other people helps a new signer.

### W.3 Limits and what a paper would still need
- One seed per run except the orders of W.1; W34's frame rate and picture shape are assumed; no signer has
  checked that the sources sign a word the same way.
- The comparison with the paper is on our own random split; the paper's split and code are not published. An
  exact comparison needs them from Dr. Neelma Naz.
- Publishing results on other people's data needs each owner's word for that use (PakSign: Dr. Neelma Naz; W34
  and WLPSL: their owners; psl.org.pk; HFAD). That is Ali's and the supervisor's call, not decided here.

## Addendum 32: stage W built and frozen (5 Dec 2026, about 04:38 PKT; before any stage W GPU run)

**Built** by a helper (Opus 5.5 high) from Addendum 31 on top of the frozen stage K and L code (no existing
file changed; unit tests of stages W, K and L: 40 pass). **Checked by Claude:** the training-signer sets of
the curve with separate code (no test signer in any set; the sets of one order are nested). No second helper
reviewed it. The guards refuse every clip that is not on a run's allowed list, in all three packs.

**W.1, the signer orders (first signers of each order) and what each run trains on (VERIFIED on
`configs/psl_sent/w_curve.json`):**
| n | order 0: clips, words | order 1 | order 2 |
|---|---|---|---|
| 1 | 61, 30 | 36, 18 | 72, 36 |
| 2 | 133, 66 | 96, 30 | 125, 63 |
| 4 | 246, 77 | 1,329, 79 | 419, 79 |
| 8 | 436, 77 | 1,621, 79 | 600, 79 |
| 16 | 2,349, 81 | | |
| 26 | 3,234, 81 | | |
Order 1 holds `Person_009` (1,185 clips) from n = 4 on, so its runs have far more clips than the others of the
same n. With all 26 signers every tested word has 8 to 12 training signers (median 11); the lower bins of the
"signers per word" table are filled by the small-n runs only. Test: 853 clips of 79 words.

**W.2, the added clips (VERIFIED on `configs/psl_sent/w_paksign_plus.json`):** 46 of the 52 PakSign words have
clips from our other sources: 89 dictionary + 72 HFAD + 434 W34 = 595 clips (42 words from the dictionary, 17
with three HFAD signers, 11 from W34). None for afraid, home, nice, scissors, turn off, turn on. About 44 % of
the training examples come from the other sources.

**Choices where Addendum 31 was open (as built):** W.1 has one output per W34 word (81); a word is drawn evenly,
then one of its clips; the training seed is the order seed. W.2 uses stage K's seed of the fold; clips are
used whole; a word is matched to the sign list by its exact name; the scorer also reports a fall of 3 points
or more.

**To be stated with the results:** one seed per run; most of W.2's added clips are of 11 words; no signer has
checked that the sources sign a word the same way; W34's frame rate and picture shape are assumed.

**Frozen (sha256):**
  - `rumooz_ml/psl_sent/w_data.py` `1c7ec1ec2d729c9ee4f2ac93d95663d286c71d778083f37fbfbab8b7dd4a6b3a`
  - `scripts/psl_sent/w_train_run.py` `fc95b058e6b4b038f9cc8f65073943f0b65ad2fd5fd6e3c01fca6ac787f75b97`
  - `scripts/psl_sent/w_run_grid.py` `0952632bd8961859ef091d7094594aa96c401c2ea7e883569c8624ddd0816e09`
  - `scripts/psl_sent/w_kaggle_driver.py` `3627de0bcfa02ba3c6cf54837b9c6b8dadb25b2565e61341b396ff1c7ce3674f`
  - `scripts/psl_sent/w_score_runs.py` `0ca54d279f8ac873d5477b59444fb34faefc0e901d909c4d85005a144f409676`
  - `scripts/psl_sent/w_pack.py` `3c5078371bae0b0987bc31036b8e7e9d8068f92128ae830fc893ccd3657ae36e`
  - `tests/test_psl_sent_w_core.py` `0347f959ba717944aed6f6de32f1f752b8367ef040b07107f5d1c40890fae6a4`
  - `configs/psl_sent/w_curve.json` `f637bf63fccd43e9b72ade6a48bde24338558f986cb74426780a3bb04827a2f0`
  - `configs/psl_sent/w_paksign_plus.json` `e3c592904a897140080054dfc04803c9adb8065e6acfd69daf2049995be50b48`
  - `kaggle_upload/psl_sent_w/psl_sent_w_code.bin` `8521d7e0e5aec542a4250576a3d7d7ecc0c8b325a577683bb02b4ba160ad8548`
  - `results/kaggle_alifsayali_rumooz-psl-sent-c/psl_sent_c_runs/C1_ALL_seed0/model.pt` `121521d18f7dd1257ae983a8c18dfe491b4f7f940348f583d26b9fa72a35c855`

Kaggle: private dataset `alifsayali/rumooz-psl-sent-w-data` (code archive, the C1 start model); GPU kernel
`alifsayali/rumooz-psl-sent-w`; inputs also `rumooz-psl-sent-b-data`, `rumooz-psl-sent-k-data`,
`rumooz-psl-sent-l-code`.

## Addendum 33: stage W results, the word model (5 Dec 2026, about 05:49 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-w` version 1 (private), 1.00 hour on two Tesla T4: 33 of 33
runs at the first attempt, exit code 0. Scored with the frozen `w_score_runs.py`
(`results/psl_sent/stage_w/RESULTS.md`, `results.json`, `curve.csv`); every number counted again by Claude with a
separate script (`scripts/analysis/psl_sent_w_hand_check.py`): same numbers.

### W.1 How many people does a word need? (853 clips of 8 people never seen, 79 words)
**Top-1 against the number of training signers (three random orders for n up to 8):**
| training signers | from scratch | started from the PSL model `C1_ALL_seed0` |
|---|---|---|
| 1 | 25.9 / 26.0 / 44.3 (mean 32.1 %) | 29.4 / 27.1 / 48.9 (mean 35.1 %) |
| 2 | 53.2 / 28.5 / 54.2 (45.3 %) | 66.0 / 32.8 / 63.0 (53.9 %) |
| 4 | 58.7 / 65.2 / 68.8 (64.2 %) | 68.7 / 80.7 / 80.0 (76.4 %) |
| 8 | 70.2 / 70.8 / 75.0 (72.0 %) | 82.4 / 88.5 / 86.8 (85.9 %) |
| 16 | 74.6 % | 89.9 % |
| 26 | 82.7 % (705 of 853) | **93.1 % (794 of 853)** |
With few signers many test words have no training clip at all, which is why the first rows are low.

**The same runs, counted by how many of the run's training signers signed THAT word (pooled over the 14
runs of an arm):**
| people who signed the word in training | clips | from scratch | from the PSL model |
|---|---|---|---|
| 0 | 2,188 | 0 % | 0 % |
| 1 | 3,882 | 63.5 % | 74.0 % |
| 2 | 1,244 | 69.6 % | 83.4 % |
| 3 to 4 | 2,790 | 72.7 % | 86.1 % |
| 5 to 8 | 987 | 76.0 % | 90.1 % |
| 9 or more | 851 | 82.1 % | 93.2 % |

**What it shows.**
1. **A word model for these 81 words reads people it never saw at 93.1 %** (26 training signers, start from the
   PSL model). Every one of the 8 test signers is at 88 % or above; 45 of the 79 words are right in every clip.
   The sentence model `D1_ALL_seed0_8N` has 74.3 % on the same clips (it must choose among 6,420 outputs and
   also read sentences; the word model chooses among 81).
2. **Each further person helps, with shrinking steps:** one person who signed the word gives 74 %, two give
   83 %, three to four 86 %, five to eight 90 %, nine or more 93 %.
3. **Starting from the PSL model is worth about 10 points at every size** (93.1 % against 82.7 % with 26
   signers; 74 % against 64 % with one signer of the word), although that model never saw these signers.
4. The three orders differ by up to 20 points at one and two signers (which person it is, and how many words
   that person signed, matters); from four signers on the spread is at most 12 points.

**Use for the demonstration:** a word that three or more teammates record should be read from a fourth person
in roughly 85 of 100 tries by a word model of this kind; one recording person gives about 74.

### W.2 PakSign, unseen signer, with the rest of our PSL word data
| run | P1 | P2 | P3 | P4 | P5 | mean |
|---|---|---|---|---|---|---|
| K1 (stage K) | 84.2 | 76.1 | 84.2 | 72.0 | 74.7 | 78.25 % |
| K1 + clips of the same words from our other sources | 83.5 | 76.4 | 83.1 | 74.9 | 80.5 | **79.69 %** |
**+1.44 points: not shown to help** (mark: 3). 595 added clips for 46 of the 52 words, 434 of them for only 11
words; 44 % of the training examples came from them.

### Where the word results stand against the PakSign paper
| | paper (Efficient-Sign_B4) | ours |
|---|---|---|
| PakSign, 52 signs, random 80:20 split | 90.49 % | 97.81 % (our own split) |
| PakSign, a signer never seen | not reported | 78.25 %; 79.69 % with our other data |
| 34-signer set, 79 words, 8 people never seen | - | 93.08 % |
| signers per word against accuracy | - | the table above |

**Limits.** One seed per run (three orders up to n = 8); the test signers are of the same collection as the
training signers (same set-up); frame rate and picture shape of the 34-signer set are assumed; no signer has
checked the words; 81 single words; the random-split comparison with the paper is on our own split. Nothing
here reads a sentence.

**Kept:** `results/kaggle_alifsayali_rumooz-psl-sent-w/psl_sent_w_runs` (answers and scores of all runs, 32 MB,
local; no model files were saved).

## Addendum 34: stage L results, five ideas from the papers on PakSign (5 Dec 2026, about 06:06 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-l` version 1 (private), 1.60 hours on two Tesla T4. **52 of
the 57 runs finished (exit code 0); the five L2 runs failed** three times each with a GPU error ("CUDA error:
an illegal memory access was encountered") after some hundred steps; the same code ran on CPU in the
rehearsal. No cause is known. The five L2 runs were started again on a Kaggle session WITHOUT GPU (kernel
`rumooz-psl-sent-l2-cpu`: the frozen code, the driver's rehearsal mode set to 3,000 steps, batch 32 and the
five L2 runs); their result is added below when it exists. Scored with the frozen `l_score_runs.py`
(`results/psl_sent/stage_l/RESULTS.md`, `results.json`); L1, L3 and both votes of L4 counted again by Claude
with a separate script (`scripts/analysis/psl_sent_l_hand_check.py`): same numbers.

**Protocol S: a signer never seen, mean of the five signers (base lines of stage K: K0 64.49 %, K1 78.25 %):**
| idea | from scratch (K0) | from the PSL model (K1) | read by the rule of 29.4 (3 points) |
|---|---|---|---|
| base line | 64.49 % | 78.25 % | |
| **L1** no variation of the training clips | 63.15 % (-1.34) | 74.82 % (-3.43) | K0: no difference; K1: hurts, so our variation is worth 3.4 points there |
| **L2** smoothing and frame differences | not run (GPU error) | not possible | withheld |
| **L3** gap filling (up to 5 frames) | **69.08 % (+4.59)** | 80.83 % (+2.58) | K0: helps; K1: no difference (2.6 points, in the same direction) |

**L4, voting (from scratch):**
| | P1 | P2 | P3 | P4 | P5 | mean |
|---|---|---|---|---|---|---|
| one model, all points (base line) | 63.85 | 69.88 | 70.00 | 58.02 | 60.70 | 64.49 % |
| one model, right hand + body | 71.92 | 71.43 | 75.00 | 67.90 | 66.15 | 70.48 % |
| one model, left hand + body | 39.62 | 55.21 | 61.54 | 40.33 | 46.69 | 48.68 % |
| one model, both hands, no body | 62.69 | 69.11 | 68.46 | 57.20 | 60.70 | 63.63 % |
| vote of four models on all points (other seeds) | 69.23 | 71.81 | 74.23 | 65.84 | 64.59 | 69.14 % |
| **vote over the groups of points** | 71.54 | 78.76 | 78.46 | 66.67 | 71.98 | **73.48 %** |
Groups against seeds: **+4.34 points, a difference** (mark: 2). Voting itself gives +4.7 over one model; voting
over different groups of points gives 9.0. Not planned and so only noted: the model that never sees the left
hand is 6 points better than the model on all points.

**L5, signs the model was never taught (from the PSL model, random split 0):**
- **A threshold on the model's top score:** trained on 42 signs, 97.6 % right on their 206 test clips. Its top
  score separates them from the 50 clips of 10 unknown signs with an area under the curve of 0.945; **keeping
  95 % of the known clips rejects 74 % of the unknown ones.**
- **An "other" class** (32 signs, plus 10 other signs trained as one class): 96 % of the test clips of those 10
  trained "other" signs are answered "other", but only **32 % of the clips of signs it never saw**; 96.2 % on
  the 32 known signs.

**What it says, idea by idea.**
1. **Clip variation (Hamza and Wali 2023):** on a signer never seen it is worth 1 to 3 points, not the 27 the
   paper reports on a signer it trained on. Ours stays on.
2. **Filling lost points (Leiva 2025; Hamza and Wali 2025 found it hurt in their picture method):** helps here,
   +4.6 from scratch and +2.6 from the PSL model. Worth carrying into the main model as a dated change.
3. **Voting over groups of points (Hamza and Wali 2025):** real, +9 points from scratch and clearly more than
   voting over seeds. It costs four models; whether it still adds on top of the PSL start is not tested.
4. **Unknown signs:** a threshold on the score works usefully (3 of 4 unknown signs rejected at a cost of 1 in
   20 known ones); an "other" class does not generalise to signs it never saw.
5. Smoothing and frame differences (Nawaz 2025): not answered yet.

**Limits.** 52 single signs, 5 signers, one seed per run; the ideas were tested inside our model, not in the
papers' own models; L5's threshold is described on the test clips, not tuned on separate ones; all single
signs.

**Kept:** `results/kaggle_alifsayali_rumooz-psl-sent-l/psl_sent_l_runs` (answers and scores, local).

**Note of 5 Dec 2026, about 11:22 PKT: the L2 result (added after the table above; the table is left as written).**
The five L2 runs finished on a Kaggle session without GPU: kernel `alifsayali/rumooz-psl-sent-l2-cpu` version 1
(private), 5.23 hours, all five exit code 0 at the first attempt. Same frozen code and settings as the other
stage L runs (3,000 steps, batch 32, seed 0, the same training variation); only the device differs (CPU, torch
2.11.0+cpu). The five run folders were copied beside the others (each old `failed.json` kept as
`failed_on_gpu.json`) and the frozen `l_score_runs.py` was run again: **57 of 57 runs done, nothing missing.**
Counted again by Claude with `scripts/analysis/psl_sent_l_hand_check.py`: same numbers.

| idea | P1 | P2 | P3 | P4 | P5 | mean | base line K0 | read by the rule of 29.4 |
|---|---|---|---|---|---|---|---|---|
| **L2** smoothing and frame differences, from scratch | 67.31 (175/260) | 66.80 (173/259) | 72.69 (189/260) | 54.73 (133/243) | 61.09 (157/257) | **64.52 %** | 64.49 % | **no difference (+0.03)** |

**What it says.** Smoothing the points over three frames and adding the frame-to-frame differences (Nawaz 2025)
changes nothing on a signer never seen: three signers a little up, two down, mean the same. It doubles the input
(373 numbers against 191) for no gain, so it is not carried over. The cause of the GPU error is still unknown;
it happened only with this wider input.

**Stage L, closed:** of the five ideas, gap filling and voting over groups of points help; a score threshold
rejects unknown signs usefully; no clip variation and smoothing with differences do not help.

## Addendum 35: stage V plan, gap filling and voting on the word models (5 Dec 2026, about 20:56 PKT; written before it is built; NOT frozen)

**Why.** Ali, 5 Dec about 20:50: yes to both ideas that helped in stage L (Addendum 34); "test voting and lmk
results". He is also thinking of showing the WORD model at the mid-defence and real sentences at the final
defence (not decided). Stage L tested voting only from scratch; whether it still adds on top of the PSL start
was open. Stage V tests gap filling and voting where they would be used: on the word model of stage W (93.08 %
on 8 signers never seen, Addendum 33) and on PakSign from the PSL start (78.25 %, Addendum 26).

**What a variant changes (the code of stage L, `l_data.py`, unchanged):**
- **F** gap filling: a point missing for at most 5 frames is filled on a straight line (on the clip before the
  training variation; the same for test clips).
- **G1, G2, G3** a model that sees only one group of points: right hand + body, left hand + body, both hands
  without the body (hidden after the training variation; the same for test clips). Same seed as the base line.
- **S100, S200, S300** all points, the base line's training seed + 100, + 200, + 300.
- **FG1, FG2, FG3** gap filling and a group together.

### V.1 The word model (W34, as W.1 of Addendum 31: start from `C1_ALL_seed0`, 3,000 steps, 81 outputs, test = the 853 clips of the 8 test signers)
- **26 training signers (order 0):** F, G1 to G3, S100 to S300, FG1 to FG3, and **B**, a repeat of the stage W
  run with the same seed. 11 runs, **each saves its model file** (the candidates for a word demonstration; a
  model trained on W34 clips stays private: Kaggle private output and local, never in git).
- **8 training signers (orders 0, 1, 2):** F, G1 to G3, S100 to S300. 21 runs, no model files. Base lines: the
  three stage W runs (82.42, 88.51, 86.75 %; mean 85.89 %).

### V.2 PakSign from the PSL model (arm K1 of stage K, protocol S: five runs, each tested on one whole signer)
- G1 to G3, S100 to S300, FG1 to FG3: 45 runs. Base lines: the five saved K1 models of stage K (their 52 scores
  per test clip are written out on the laptop, as stage L did for K0; top answer checked against the stored
  one) and, for filling, the five `L3_K1` runs of stage L (80.83 %).

### V.3 The votes and how they are read (fixed now)
A vote adds the one-sign log-scores of its four models per test clip; the highest sum is the answer (as L4).
- **seeds vote** = base line + S100 + S200 + S300.
- **groups vote** = base line + G1 + G2 + G3.
- **filled groups vote** = F + FG1 + FG2 + FG3 (V.1 with 26 signers and V.2 only).
Read in three settings: W34 with 26 signers (one run; base line = the stage W run, 93.08 %, 794 of 853), W34
with 8 signers (mean of the three orders), PakSign K1 (mean of the five signers).
- **Filling:** F against the base line: 3 points or more up = helps, 3 or more down = hurts, between = no
  difference (the rule of 29.4). PakSign K1 is already known: +2.58, no difference.
- **Voting:** each vote against the single base line by the same 3-point rule; **groups vote against seeds
  vote: 2 points or more = the groups add something beyond voting** (the mark of 29.4).
- **Both together:** filled groups vote against the groups vote and against F alone, 3-point rule.
- B (the repeat) is reported next to 93.08 % as it comes; the vote with B in place of the stage W run is
  reported too, because B is the run with a model file.
- Also reported, no mark: every single model's top-1, and for every vote how many clips it turned right and
  how many it turned wrong against the base line.
**Nothing is adopted by this stage and nothing is tuned.** The results go to Ali with the cost: a vote of four
models needs four times the computing on the phone.

### V.4 Limits (to be stated with the results)
- With 26 signers the base line has only 59 wrong clips of 853: 3 points are 26 clips, so only a large gain
  can show there. That is why the 8-signer runs and PakSign are in the stage.
- One seed per run. The 8 test signers have been the test since stage D; they are used again here.
- Single signs only, from the W34 and PakSign clips, not from a phone held by one of us. Nothing here is about
  sentences. Gap filling in the SENTENCE model is not tested here; it goes with the next sentence stage.

**Cost:** 77 runs of 3,000 steps, about 3.5 minutes each on a T4: about 2.3 hours on two.

## Addendum 36: stage V built and frozen (5 Dec 2026, about 21:11 PKT; before any stage V GPU run)

**Built** by a helper (Opus 5.5 high) from Addendum 35 on top of the frozen stage K, L and W code (no existing
file changed; unit tests of stages V, W, L and K: 63 pass). **Checked by Claude:** the run table and the
single-run script read in full (the guards and the start-model checks of stages K and W are called unchanged;
variant B builds the same examples as the stage W run, which a unit test confirms on the real W34 pack); the
run list counted with separate code: 77 runs with different names, 11 + 21 + 45, seeds as planned, 11 saved
models. No second helper reviewed it (the data paths, splits and guards are those of stages K and W).

**The K1 base lines for the PakSign votes** (the five saved stage K models decoded on the laptop, 52 scores per
test clip): the top answer equals the stored stage K answer on all 1,279 clips; 219/260, 197/259, 219/260,
175/243, 192/257, mean 78.25 %.

**Local trial runs** (4 steps): a W34 run with 8 signers and a group (853 test clips decoded, 81 scores each)
and a PakSign run with filling and a group (260 test clips, 52 scores). **No run with 26 signers was tried on
the laptop** (memory); the rehearsal on Kaggle without GPU is its first run.

**Choices where Addendum 35 was open (as built):**
- Grid order: W34 with 26 signers, then with 8 (order by order), then PakSign (signer by signer).
- The votes with B in place of the stage W run are counted against B; B and its votes get no mark.
- Means are plain means of the runs' percentages; clips turned right / wrong are summed over the runs.
- A vote is refused when its members differ in sign list, test clips or references.
- The code archive holds all reused stage K, L and W files; the packer refuses if one differs from its frozen
  copy. A saved model file also stores its pipeline (filling, group), so a demonstration applies the same.
- As in stage W, a run that has written its model file is not started again if it fails after that.

**Frozen (sha256):**
  - `rumooz_ml/psl_sent/v_data.py` `df40b585cdbdd8c7c44222dd3e3f2686dcc643a6684951ef7e99914581d23799`
  - `scripts/psl_sent/v_train_run.py` `e4f7b5ae6ce66800ceb676b1ff21e9d18bb5609542a425b79e92e58c1553d0cb`
  - `scripts/psl_sent/v_run_grid.py` `bb29a01419f3ae342414e8e1b76445e178881b849a15e9a6b8853a69332e5e33`
  - `scripts/psl_sent/v_kaggle_driver.py` `b079040e1802a7b03fe58b126d1e2105922033c4c949af963e9dfd9ac91ebead`
  - `scripts/psl_sent/v_score_runs.py` `a8edf8b974d4f37914c4d28a2d0ec9d1b854bec9910c22d7d60b0fec66f6e78a`
  - `scripts/psl_sent/v_pack.py` `75ebedb7c4b6ce1a031017a0d7051c2b704d771c9dead091f5bfa2474139249e`
  - `tests/test_psl_sent_v_core.py` `530abedee9a7e104035b1f5097168eee58128688c450b2fd3d2357d2ac4b1ba8`
  - `kaggle_upload/psl_sent_v/psl_sent_v_code.bin` `cb05c9b375a3a32931451b557b349ddd8c6ffcad9bf8aed37ebfdbc11b812ea0`
  - `results/psl_sent/stage_v/k1_base_scores/P1.jsonl` `a1fb64f68f564522f7b32d7b30fe2f4c296dfd512fc378e67575032bbca0c74d`
  - `results/psl_sent/stage_v/k1_base_scores/P2.jsonl` `0f553a3b60242587b13ae37e452bf85f2baa5f893519d15a3ad243adc00ddeef`
  - `results/psl_sent/stage_v/k1_base_scores/P3.jsonl` `d254e0282eb7e65f6150d470c2ad785e64ef34704dd38dfa7fef7976b0537eb8`
  - `results/psl_sent/stage_v/k1_base_scores/P4.jsonl` `c824bc40dbc66bc1ea4bb3c0516ff55079bfb84040926edb10169325bdaaef82`
  - `results/psl_sent/stage_v/k1_base_scores/P5.jsonl` `fa52b3ecca05788dbe598ba1310a6e413dfb9a279386ed8faad9d9bd0a80fc20`

Kaggle: private dataset `alifsayali/rumooz-psl-sent-v-code` (the code archive); rehearsal kernel
`alifsayali/rumooz-psl-sent-v-cpu` (no GPU, 4 runs of 20 steps); GPU kernel `alifsayali/rumooz-psl-sent-v`;
inputs also `rumooz-psl-sent-b-data`, `rumooz-psl-sent-k-data`, `rumooz-psl-sent-w-data`.

## Addendum 37: stage X plan, how many words can a new person get right? (6 Dec 2026, about 01:36 PKT; written before it is built; NOT frozen)

**Why.** Ali, 6 Dec about 01:10: the word model must go far beyond 81 words ("can we do 7000 words? if so ok, if
no, why?"); the product is a phone in front of the signer. Asked whether to build this test, he answered "Yes,
build it" (about 01:30).

**What is known (6 Dec, VERIFIED; log §81).** The sign list has 6,420 words and 20,019 word clips, but 5,619
words have one signer (the dictionary), 779 have three or more, 79 have ten or more. The 6,420-word model
`D1_ALL_seed0_8N` reads single signs at 96.3 % for the dictionary signer (test 5), 74.3 % for new W34 people
(79 words), 11 of 168 on WLPSL and **37 of 1,081 (3.4 %) on PakSign's five signers** without PakSign training;
after training on four PakSign signers the fifth is read at 78.25 % (52 outputs, Addendum 26).
**Two things are not known** and decide how a large vocabulary can be reached:
1. how well a new person is read on the many words that only two or three people signed;
2. whether getting used to new people and their camera on SOME words carries over to words they never recorded.

### X.1 The big word model, tested on a person it never saw (721 words)
- **Model:** a single-sign reader over ALL 6,420 outputs of the sign list (the stage K / W kind: one sign per
  example, stage K's training variation, CTC with the one sign as label, batch 32, stage D's schedule).
  **27,658 steps** (the length of `D1_ALL_seed0_2N` and `P0_pre`; not tuned).
- **Training clips:** every single-sign clip that `D1_ALL` may read (dictionary, HFAD, the 26 W34 training
  signers; the stage D guard for its test clips stays: the kept-out second repetitions of test 5, the 8 W34 test
  signers, WLPSL), **minus every clip of the held-out HFAD signer**. No PakSign clip. No sentence clip. A word
  is drawn evenly over the words that have a clip, then one of its clips.
- **Arms:** `p0` = the encoder starts from `P0_pre` (the ASL + ISL model of Addendum 28, which never saw a PSL
  clip; new output layer); `scratch`.
- **Runs:** each of the three HFAD signers held out (`hfad_m1`, who is filmed differently, `person205`,
  `person255`) x 2 arms = 6 runs; and `ALL` with arm `p0` (no HFAD signer held out, model file saved: the big
  word model itself). 7 runs.
- **Tests of every run** (the answer = the sign with the highest one-sign score; top-1 and top-5 among all
  6,420, and top-1 when it may choose only among the words of that test set):
  - **the held-out HFAD signer: 767 clips, 721 words** (the question of X.1), also by how many training people
    signed the word in this run;
  - the 8 W34 test signers (853 clips, 79 words); PakSign as it is (1,081 clips, 44 words, 5 signers); WLPSL
    (the clips matched to the sign list); test 5 (the dictionary signer's kept-out second repetition).
- **Read as:** a description, no pass mark: mean of the three held-out signers, each shown. `p0` against
  `scratch`: 3 points or more = the ASL + ISL start helps a new person here.

### X.2 Does getting used to new people carry over to words they did not record? (PakSign as the new recording)
- The 44 PakSign words that are in the sign list are cut once into two halves of 22 (seed 20261206).
- **Runs:** PakSign signer Pk held out (k = 1..5) x the half that is trained (A or B) = 10 runs of 3,000 steps.
- **Model:** `D1_ALL_seed0_8N` whole (encoder AND its 6,420 outputs; nothing new). Trained on: half of the
  examples = PakSign clips of the TRAINED half from the four training signers; the other half = our own word
  clips as in X.1 (all of `D1_ALL`'s single-sign clips, a word drawn evenly), so that the other words are not
  forgotten. Stage K's variation, learning rate and schedule.
- **Never trained on:** any clip of the held-out signer; any PakSign clip of the other half (from anybody).
- **Tests, each BEFORE (the start model) and AFTER training, on the same clips:**
  - T1 new person, recorded words: signer Pk, the trained half;
  - **T2 new person, unrecorded words: signer Pk, the other half;**
  - **T3 same people, unrecorded words: the four training signers, the other half** (clips never trained);
  - the 8 W34 test signers (853 clips), to see what the training costs elsewhere (before: 74.3 %).
  Top-1 and top-5 among all 6,420; top-1 among the 44 PakSign words.
- **Read as (fixed now):** mean over the 10 runs, AFTER minus BEFORE, top-1 among 6,420: 3 points or more up =
  it carries over (T2: to a new person; T3: for the same people). Next to it, as a description: the gain on T2
  and T3 as a share of the gain on T1, and the top-5 numbers. W34: a fall of 3 points or more is named.

### X.3 Limits (to be stated with the results)
- X.1: three HFAD people, one clip per word and person; the three are filmed differently; an earlier look found
  that the people do not always use the same sign for a word (about 77 of 100, not re-checked).
- X.2: 44 words, 5 signers, one seed per run; PakSign stands in for "our phone", it is not our phone. Nobody
  has checked that PakSign and the dictionary use the same sign for a word, so T2 and T3 can stay low for that
  reason alone. PakSign is used here as agreed on 4 Dec: only in models of its own, never public.
- Nothing is tuned on a test clip. No model of this stage is the demo model unless Ali says so.

**Cost:** X.1 7 runs of about 35 minutes, X.2 10 runs of about 12 minutes on a T4: about 6 GPU hours, 3 hours
on two. The Kaggle GPU queue has not started a session since 5 Dec 21:15 (stage V is still queued).

## Addendum 38: stage X built, one run added, and frozen (6 Dec 2026, 02:07 PKT)

**Built** by a helper (Opus 5.5 high) from Addendum 37, then checked by Claude: the guard code was read
(`x_data.points_forbidden`, `x1_plan`, `x2_plan`, `check_tests_apart`, `XMixComposer`; `x_train_run.load_whole`
loads `D1_ALL_seed0_8N` whole and strict, SHA-256 checked), and a second count written apart from `x_data.py`
(`scripts/analysis/psl_sent_x_plan_check.py`) agrees on every training and test set (104 checks). Unit tests: 64
pass (X 19, V 23, W 14, K 8). Local smokes by the helper on the full data (short runs). No Kaggle run yet.

### One run added before freezing: `X1_p0_HFAD3_27658` (18 runs, not 17)
- **Why.** The second count showed that in the three one-signer-held-out runs EVERY test word still has two or
  more training people (the other two HFAD signers, often the dictionary signer too): 299 words with two, 422
  with three or more, none with one. But 5,619 of our 6,420 words have ONE signer (the dictionary). X.1 as
  written in Addendum 37 does not test that case, which is the main one for "can we do 7,000 words".
- **What.** Arm `p0`, all three HFAD signers held out at once (their word clips and their sentence clips are
  refused by the pack guard). Training: 15,276 clips (dictionary 12,042 + W34 3,234), 6,116 words with a clip,
  27 people. Test `heldout`: the 2,301 word clips of the three signers (721 words), scored per signer and by
  the training people of the word: **1 person (the dictionary signer only): 375 words, 1,218 clips** (the
  question); 0 people (the word has no training clip at all, cannot be right): 299 words, 906 clips; 2: 2 words,
  12 clips; 3 or more (W34 words): 45 words, 165 clips. Other tests as every X.1 run. Seed 0, 27,658 steps, no
  model saved.
- **Read as:** a description, no pass mark: top-1 and top-5 among 6,420 on the 1-person words, per signer and
  together, next to the 2-person and 3-or-more-person words of the one-signer-held-out runs (same arm).
  The means and the `p0` against `scratch` reading of Addendum 37 are unchanged (the three one-signer runs).

### Data, as counted twice
| run(s) | training clips | words with a clip | test of the question |
|---|---|---|---|
| X.1 `ALL` (p0, model saved) | 17,577 (dict 12,042, HFAD 2,301, W34 3,234) | 6,415 | no held-out signer |
| X.1 one HFAD signer held out (p0, scratch; 6 runs) | 16,810 | 6,415 | 767 clips, 721 words (299 words with 2 training people, 422 with 3+) |
| X.1 `HFAD3` (p0) | 15,276 | 6,116 | 2,301 clips, 721 words (see above) |
| X.2 fold Pk, half A or B (10 runs) | 17,577 own + 425 to 439 PakSign clips (22 words, 4 signers) | | T1 98 to 110 clips, T2 98 to 110, T3 425 to 439 |

Other tests of every X.1 run: W34 test 853, PakSign 1,081, WLPSL 208, test 5 300. X.2 also decodes the W34 test.
Halves (seed 20261206): A = daily, allow, cold, book, eat, difficult, read, climb, sad, children, brother, you,
pass, knock, drink, angry, calm, broken, early, fail, smile, happy; B = bank, ask, door, father, night, fan,
sleep, future, complete, baby, comb, autumn, tomorrow, doctor, cloud, computer, fight, see, come, child, order,
appreciate.

### Choices as built (where Addendum 37 left room)
- Seeds: X.1 all seed 0; X.2 fold Pk seed k - 1 (stage K's).
- X.2: one coin (0.5) per example, PakSign or own; closed answer among the 44 PakSign words (also among the
  22 of the clip's own half, `half_top1`).
- Test 5 = the 300 items of `b_test5.json`. WLPSL = all 208 clips matched to the sign list (the earlier
  "11 of 168" used a 168-clip subset; the two numbers are not the same test).
- The code archive is self-contained with a manifest; the driver checks it and the packs' SHA-256.
- Kaggle rehearsal (no GPU): 20 steps of `x1:p0:person255`, `x1:p0:HFAD3`, `x1:p0:ALL`, `x2:P1:A`, first 40
  clips per test, with all the training data loaded. Never scored.

### Notes for reading the results
- The "before" number of X.2 on the W34 test is the one-sign score, 645 of 853 = 75.62 % in the helper's local
  check; stage D's 74.3 % used another decoding. Compare after with before, not with 74.3 %.
- The halves start uneven for the start model: half A's words are read better before training (helper's local
  "before" counts). The reading is after minus before per run, mean of the 10 runs, so both halves count
  equally.
- Limits as Addendum 37, X.3. Added: `HFAD3` holds out three people filmed in three ways; a dictionary sign and
  an HFAD sign for the same word can be different signs (not checked), which lowers the 1-person number.

### Frozen (SHA-256)
| file | sha256 |
|---|---|
| `rumooz_ml/psl_sent/x_data.py` | `afa7c2137f0e3f93e067b3578aabcbeeb2e9f067c9e2c83c66305378b6a276bb` |
| `scripts/psl_sent/x_train_run.py` | `0619f2e21167f89b5a6c21b3f6a64aecfb07edea55c62ed18eaf99a1794c8990` |
| `scripts/psl_sent/x_run_grid.py` | `af2157ab6246f763e3b0e79c098fee87844f68776da9df802ecf0fbcccd5cd40` |
| `scripts/psl_sent/x_score_runs.py` | `6319342427ff0b82e3fd7aa150fd0f916e8cd85f19ddeaafdfa9b0e5d4b8814c` |
| `scripts/psl_sent/x_kaggle_driver.py` | `b85abd183f63a8108a4e2967ebfeba9e0c33b0f52c1b2fc026707132ebdb00ae` |
| `scripts/psl_sent/x_pack.py` | `b924bac441d39661b567d3af55748a7f1838f7193171136526a3ecaa7a879b8a` |
| `configs/psl_sent/x_halves.json` | `60d649f2785f0bfdc3eeb3d5a2412c8874fc06c49ac582de36d4907d7a7d1a4f` |
| `tests/test_psl_sent_x_core.py` | `974ac1bcedf4fcc4cf902195c0c71108a2b893de6470aee5e45fff00cb924ff7` |
| `scripts/analysis/psl_sent_x_plan_check.py` | `96f56dba0baf038701a91864efd4c7951651e6938425c69491677baf1c3b54be` |
| `kaggle_upload/psl_sent_x/psl_sent_x_code.bin` | `639ca2cbd6b25bb7311fd6b6e8978716fce6bc99f794f19b8250642f80d2ba8c` |

Inputs (unchanged, checked by the driver): `psl_sent_b_points_v1.npz` `3f8f5db0...55ed5`,
`psl_sent_d_extra_v1.npz` `c7c0f34b...023ba`, `D1_ALL_seed0_8N/model.pt` `69dda0de...24e59`,
`P0_pre/model.pt` `66b83df6...ab9f2`. Kaggle: private dataset `alifsayali/rumooz-psl-sent-x-data` (code archive
+ `P0_pre_model.bin`), kernels `rumooz-psl-sent-x-cpu` (rehearsal) and `rumooz-psl-sent-x` (GPU), all private.
The model file of `X1_p0_ALL_27658` is trained on W34 clips: private Kaggle output and local only, never in git.
**Cost:** 8 X.1 runs of about 35 minutes and 10 X.2 runs of about 12 minutes on a T4: about 6.7 GPU hours.

## Addendum 39: stage Y plan, can made-up signers stand in for real ones? (6 Dec 2026, about 02:10 PKT; a plan only; NOT built, NOT frozen; waits for Ali's go)

**Why.** Ali, 6 Dec about 01:50: measure how much signers differ per landmark, "so we know if we can create
synthetic data for signs we have less signers on". The measurement (log §82) says: for the signing hand only 5
to 12 % of the difference between two people is a constant offset per person (what a shift or a scale can
imitate); 61 to 68 % is in the shape and timing of the path. That is a description. This stage is the direct
test: train with made-up signers and count what a new person gets.

**What is known (stage W, Addendum 33, 81 words, 8 unseen people).** A word that ONE training person signed
is read at 74.0 %, two people 83.4 %, three to four 86.1 %, nine or more 93.2 % (start from `C1_ALL_seed0`).
So one more real person is worth about 9 points. The question: how much of those 9 points do made-up signers
give?

### Y.1 The set-up (W34 only: 26 training signers, 8 test signers, as stage W)
- 79 of the 81 words have 8 to 12 training signers (`w_curve.json`; "j" and "z" have one and stay as they are,
  outside the count). The 79 are cut once into two halves by a seed: **poor** words and **rich** words.
- **Rich words** keep all their training signers. **Poor words** keep the clips of ONE real signer each (drawn
  by the run's seed among the training signers who signed the word). This is our real situation in small:
  some words with many people, most words with one.
- Model and training as stage W arm `c1`: 81 outputs, start from `C1_ALL_seed0`, 3,000 steps, stage K's
  variation (which already shifts, scales and changes speed a little) in EVERY arm.

### Y.2 Arms
| arm | poor words are trained on |
|---|---|
| `base` | the one real signer |
| `offset` | + made-up signers: the real signer's constant offset per landmark point is taken out and another training signer's is put in. Offsets are measured on RICH words only (a signer's mean distance from the other signers' mean path, per point; body and hand position in shoulder widths, hand shape in hand sizes) |
| `path` | as `offset`, + a borrowed path difference: (another signer's path of a rich word) minus (the mean path of that word), stretched to the clip's sign and faded in and out, added to the clip. Real differences between people, but from another word |
| `real2` | a SECOND real signer for every poor word (the ceiling: what one more real person gives) |
Half of a poor word's examples are the real clips as they are, half are made-up (arms `offset`, `path`).

### Y.3 Runs and tests
- 2 cuts (the halves swapped) x 3 seeds for the choice of the one signer = 6 runs per arm, 24 runs of 3,000
  steps (stage W's 33 runs took 1.0 hour on two T4).
- **Test: the 8 test signers' clips of the POOR words** (top-1 among 81 outputs). Beside it: their clips of
  the rich words (must not fall).
- Nothing about a test signer is used anywhere: offsets and path differences come from the 26 training
  signers on rich words only.

### Y.4 Read as (fixed now)
Mean over the 6 runs, top-1 on poor words, arm minus `base`: **3 points or more up = made-up signers help**;
within 3 = no difference; 3 down = hurts. Next to it: the gain as a share of `real2` minus `base`. If `real2`
minus `base` is itself below 3 points, the set-up cannot tell and that is said.

### Y.5 Limits
- 79 words, one data set, one camera style; the result says whether the idea works here, not on 6,420 words.
- `path` adds another word's differences, so it is closer to realistic noise than to a real second signer.
- Hand slots are as MediaPipe gives them; no left-handed training signer exists (log §82).
- If neither arm helps, the honest answer to "can augmentation replace signers" stays no, and the ways to a
  large vocabulary are real recordings and what stage X.2 measures (getting used to people on some words).

## Addendum 40: stage X rehearsal passed; 11 of the 18 runs go on sessions without GPU (6 Dec 2026, 02:14 PKT; before any stage X run)

**Rehearsal (VERIFIED from the log).** Kernel `alifsayali/rumooz-psl-sent-x-cpu` version 1 (private, no GPU),
pushed 02:08: `X1_p0_person255_20`, `X1_p0_HFAD3_20`, `X1_p0_ALL_20`, `X2_D1_P1_A_20` all exit code 0 at the
first attempt (37 to 43 s each), the scorer ran (rc 0), the manifest and the packs' SHA-256 were checked by the
driver, the two start models were found by SHA-256, the rehearsal's one model file was listed and deleted.

**Why not the GPU now.** The push of the GPU kernel was refused at 02:11: "Maximum batch GPU session count of 2
reached". Both places are held by the stage V kernel, versions 1 (pushed 5 Dec 21:15) and 2 (6 Dec 01:12); both
are still QUEUED, and no GPU session of this account has started since 21:15. The Kaggle tool cannot cancel a
session (no session id is given out), so a place opens only when Kaggle starts one or Ali cancels one in the
browser. Sessions without GPU start at once.

**Decision (as the L2 rerun of Addendum 34): the frozen code, the driver's rehearsal mode with its constants set
to the full run.** Only the kernel's copy of the driver differs from the frozen `x_kaggle_driver.py`, in four
lines: `REHEARSAL = True`; steps, batch 32 and test clips 0 (= every test clip); the run list; log every 100.
| kernel (private, no GPU) | runs | steps | driver sha256 |
|---|---|---|---|
| `rumooz-psl-sent-x2-cpu-a` | X.2: P1 A, P1 B, P2 A, P2 B, P3 A | 3,000 | `f649999dbe9d80ea26e76801d41879906dd9c324f7791814420ccd82d33eeb85` |
| `rumooz-psl-sent-x2-cpu-b` | X.2: P3 B, P4 A, P4 B, P5 A, P5 B | 3,000 | `ee7741e97cfeeb9b6a8e70cd3be808b2b86937f84de4ae3724ca1d4b78ee710e` |
| `rumooz-psl-sent-x1-cpu-hfad3` | X.1: `X1_p0_HFAD3_27658` | 27,658 | `8f4af4f6b217a07ca9b7e57b5d2c11e42cb4036ef2c17d0a9324c5af69da0eac` |
- Expected time: a 3,000-step run took about 63 minutes without GPU in the L2 rerun, so about 5.3 hours for
  each X.2 kernel and about 9.8 hours for the HFAD3 run (Kaggle's limit is 12 hours; if it is cut off, the run
  goes to the GPU instead and that is said).
- The output folder is named `psl_sent_x_rehearsal` (the driver's name for this mode); the runs in it are full
  runs and count. Their seeds, data, guards and scoring are the frozen ones.
- **The other 7 runs** (`X1_p0_ALL` with its model file, and the six one-signer-held-out runs of arms `p0` and
  `scratch`) wait for a GPU place and run together on the GPU, so that the `p0` against `scratch` reading
  compares runs made on the same kind of machine. A run is never made twice: the GPU kernel's `RUNS` list will
  name only those 7.
- CPU and GPU give slightly different numbers for the same seed (different arithmetic order); far below the
  3 points of the readings. Stated with the results.

## Addendum 41: stage Y goes ahead with more variations (6 Dec 2026, 02:59 PKT; replaces Y.2 and Y.3 of Addendum 39; written before it is built; NOT frozen)

**Ali, 6 Dec about 02:50:** "this is good, try out multiple variations, if one suceeds, try out more". He also
cancelled the older of the two queued stage V sessions; the stage X GPU kernel (`alifsayali/rumooz-psl-sent-x`
version 1, the 7 runs of Addendum 40, driver sha256 `9faa2c3b...afbf5`) was pushed at 02:57 and started at once.

Y.1 (the set-up), Y.4 (the reading: 3 points on the poor words, mean of the runs, arm minus `base`; share of
`real2` minus `base`) and Y.5 (limits) of Addendum 39 stand. Fixed here:

### The cut and the one signer
- The 79 words with 8 to 12 training signers, sorted, permuted once with `default_rng(20261207)`: the first 40
  = half A, the other 39 = half B. Cut A: half A is poor, half B rich; cut B the other way round.
- Seed s = 0, 1, 2: for every poor word (sorted) the ONE real signer is drawn evenly among the training signers
  who have a clip of it, with `default_rng([20261207, cut, s])`; the second real signer of arm `real2` is drawn
  next from the others. "j" and "z" keep their clips in every arm and are in neither half.
- Every arm of a (cut, s) pair has the same real clips, the same training seed (s) and 3,000 steps, start
  `C1_ALL_seed0`, 81 outputs, stage K's variation on every example (as stage W arm `c1`).

### How a made-up signer is made (only from RICH words, only from the 26 training signers)
A clip is prepared as for the model; its sign part is brought to 32 time steps (straight-line in between).
It is described by three parts: the 7 body points (unit shoulder width), where each hand is (its wrist point),
and each hand's shape (hand minus wrist, divided by hand size). For every rich word: the mean path of each
signer and the mean over its signers. A signer's **difference** on a word = his path minus the word's mean.
- **offset** of a signer = the mean of his differences over all his rich words and all time steps (a constant).
- **shift** of a signer in a word = the time-mean of his difference in that word, minus his offset.
- **shape** of a signer in a word = what is left (changes over time; mean zero).
To make a signer for a poor-word clip of real signer s0: draw a donor d (another training signer, evenly), and
for the arms that need it one of d's rich words w. Body points move point by point, a hand moves as a whole by
its wrist's value, the hand shape changes point by point and the hand is built again. Points the tracker did
not give stay missing; a part the donor never showed gets no change.

### Arms (8)
| arm | a poor word's made-up half |
|---|---|
| `base` | none (the one real signer only) |
| `offset` | minus s0's offset, plus d's offset |
| `shift` | `offset`, plus d's shift in w |
| `path` | `shift`, plus d's shape in w, stretched over the clip's sign part and faded in and out (15 % each end) |
| `warp` | timing only: the sign part is replayed along a bent time line, u + (a / 2 pi) sin(2 pi u), a drawn evenly in -0.6 .. 0.6 |
| `all` | `path` and `warp` |
| `noise` | the control: like `path`, but the offset, shift and shape are random numbers of the same size per point (the shape from the three slowest cosine waves), not taken from a real person |
| `real2` | no made-up signer; a SECOND real signer for every poor word (the ceiling) |
In the six made-up arms half of a poor word's examples are the real clip as it is and half are made-up (one
coin per example); rich words are never changed.

### Runs, tests, reading
- 8 arms x 2 cuts x 3 seeds = **48 runs of 3,000 steps** (stage W: 33 such runs in 1.0 hour on two T4).
- Test: the clips of the 8 test signers; top-1 among 81 outputs **on the poor words of the run** (the number
  that is read), and on the rich words beside it.
- Reading as Y.4. `noise` is read against `path`: if random differences of the same size do as well as real
  ones, the gain is from "any variation", not from real signers, and that is said.
- **If an arm passes (3 points or more above `base`), a second round is planned in a new addendum before it
  runs:** its strength (half, double), the share of made-up examples, and then the real target: the 6,420-word
  model with made-up signers for the dictionary-only words, tested like `X1_p0_HFAD3` (new people on words that
  one person signed). If none passes, that is the result.
- Nothing of a test signer is used: no offset, no path, no choice.

## Addendum 42: stage Y built and frozen (6 Dec 2026, 03:24 PKT; before any stage Y run)

**Built** by a helper (Opus 5.5 high) from Addendum 41; no existing file was changed. **Checked by Claude:**
the plan, statistics, transform and composer code of `y_data.py` was read; a second count written apart from it
(`scripts/analysis/psl_sent_y_plan_check.py`) agrees on the run table, the cut, every drawn signer and every
training and test set (66 checks); unit tests 69 pass (Y 36, W 14, X 19). The helper ran one short local run
of every arm (5 steps) and the code archive from an unpacked copy. No Kaggle run yet.

### Data, as counted twice (W34; test = the 853 clips of the 8 test signers in every run)
| cut, seed | training clips `base` / `real2` | of them poor-word clips | poor / rich words | test clips on poor / rich words |
|---|---|---|---|---|
| A s0 | 1,763 / 1,946 | 91 / 274 | 40 / 39 | 437 / 416 |
| A s1 | 1,802 / 1,925 | 130 / 253 | 40 / 39 | 437 / 416 |
| A s2 | 1,850 / 1,988 | 178 / 316 | 40 / 39 | 437 / 416 |
| B s0 | 1,843 / 1,993 | 177 / 327 | 39 / 40 | 416 / 437 |
| B s1 | 1,810 / 1,943 | 144 / 277 | 39 / 40 | 416 / 437 |
| B s2 | 1,817 / 2,038 | 151 / 372 | 39 / 40 | 416 / 437 |
The six made-up arms have the real clips of `base`. A poor word has on average only 2 to 5 real clips; signers gave
different numbers of clips, so `base` differs between seeds (the reading is arm minus `base` on the same seed).

### One thing that differs from Addendum 41 (accepted, with the reason)
**A signer enters the statistics only with 3 or more rich words** (`MIN_RICH_WORDS = 3`). It leaves out
`Person_014` (2 rich words in cut A, 1 in cut B), whose points are on another scale (helper's finding: a
portrait video whose arm and hand offsets come out near 190 % of shoulder width); with him the made-up changes
were about 1.7 times the real difference between people, and one or two words cannot tell a constant offset
from a word shift. His clips stay training clips. 24 signers give made-up signers in every run; no poor
word's one signer is without statistics. (Not checked by Claude beyond the counts: the 190 % figure.)

### Size of the made-up changes (helper's eyeball on 3 poor-word clips, 30 made-up versions each; mean absolute change in % of shoulder width or hand size)
| arm | body | hand place | hand shape |
|---|---|---|---|
| `offset` | 7.8 | 13.4 | 6.3 |
| `shift` | 8.4 | 15.6 | 9.3 |
| `path` | 9.3 | 17.5 | 11.2 |
| `noise` | 10.8 | 20.0 | 16.9 |
| `warp` | 2.1 | 4.7 | 6.2 |
| real difference between two people (log §82) | 14.4 | 24.8 / 29.9 | 14.7 / 22.4 |
`path` is 0.6 to 0.75 of the real difference: the same order, not larger. `noise` is somewhat larger than
`path` (it always gives a value, also where a real donor's is unknown); stated with the result.

### Choices as built (where Addendum 41 left room)
- Signer draw: `default_rng([20261207, 0 for A / 1 for B, s])`, per poor word (sorted) the one signer, then the
  second from the same generator.
- Sign part = the clip's cut when it exists and has 8 frames or more, else the whole clip; 32 steps.
- A word's mean path needs 3 signers at a time step; an offset or shift needs 8 values; unknown = no change.
- The offset and shift move every frame of the clip; the shape part only the sign part, faded over 15 % at
  each end. The hand is rebuilt around its own wrist, then moved as a whole.
- `all` = `path`, then `warp`. `noise`: constant part with the spread of offset differences and shifts
  together, shape part from the three slowest cosine waves with the real shapes' size per point.
- One coin per poor-word example; all made-up arms of a seed draw the same donor and word for the same example.
- Grid order: seed by seed, cut A then B, all 8 arms, so a session that is cut off leaves whole groups.
- The scorer: `noise` against `path`: if `path` helps and `noise` is not 3 points below it, it says "the gain
  is from any variation, not from real signers".
- Kaggle rehearsal (no GPU): 20 steps, batch 8, of one run per arm over both cuts and all seeds, 10 test clips
  per kind. Never scored.

### Frozen (SHA-256)
| file | sha256 |
|---|---|
| `rumooz_ml/psl_sent/y_data.py` | `9b729b6cc43b0c2e37c43df1603518c3079b6844ca29a8011e9be8104a705694` |
| `scripts/psl_sent/y_train_run.py` | `4b29eb2d01a963464169fdadc5c4c8377954686530064cd7d927868e2eafddad` |
| `scripts/psl_sent/y_run_grid.py` | `a5ae68887989c6c57d793baa9510ff1d1d9be2a4a523b7aa15cc8f07295e46a3` |
| `scripts/psl_sent/y_score_runs.py` | `adf1298b253e1d88c7fdef695de8374b45767816cd50d447d6fe3e11d156617d` |
| `scripts/psl_sent/y_kaggle_driver.py` | `61bbba0fec636f11b3086b0436c101e63f5fa66434add87781a561a1014da999` |
| `scripts/psl_sent/y_pack.py` | `0be68599360d538e619dffd19539ac2eb16716ab78654dd0442fd8a18b6d51f6` |
| `configs/psl_sent/y_cut.json` | `b828469f693f4f1e07b78cf7c6b3c347c5d61856ec64f360ef4eb3b6d56180ef` |
| `tests/test_psl_sent_y_core.py` | `ce269b7964f15504126fccb5dc4a575727283bf2624c735dfb42c54556819d7c` |
| `scripts/analysis/psl_sent_y_plan_check.py` | `73f8b1ef15aa73729fbccadb521986110b14af588dd1e4437244e1c9b2d95e5d` |
| `kaggle_upload/psl_sent_y/psl_sent_y_code.bin` | `2771208f124a3ab81caebecae9fd601e16fb2466242fb92d68e8fe6ec9243c6d` |
| `kaggle_upload/psl_sent_y/kernel_y_cpu/driver.py` | `045cb7b8e479cfc0f8392d1f9d7c412b18bdbcef1abf843f320b33d03059eb6e` |

The GPU kernel's `driver.py` is `y_kaggle_driver.py` byte for byte. Inputs checked by the driver: the extra
pack `c7c0f34b...023ba`, `C1_ALL_seed0/model.pt` `121521d1...a855` (found in `rumooz-psl-sent-w-data`).
Kaggle: private dataset `alifsayali/rumooz-psl-sent-y-data` (the code archive), kernels
`rumooz-psl-sent-y-cpu` (rehearsal) and `rumooz-psl-sent-y` (GPU), all private. No model file is saved.

## Addendum 43: stage X, first results: the 7 GPU runs of X.1 (6 Dec 2026, 06:03 PKT; 11 of the 18 runs are still running)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-x` version 1 (private), 2.99 hours on two Tesla T4: 7 of 7
runs at the first attempt, exit code 0 (41 to 48 minutes each). Scored with the frozen `x_score_runs.py`
(`results/psl_sent/stage_x/partial_gpu/RESULTS.md`; X.2 and `HFAD3` are named missing there) and counted again
by Claude from the decoded rows with a separate script (`scripts/analysis/psl_sent_x_hand_check.py`: a clip is
right when the first stored answer is its word): **the same numbers.** Still running on sessions without GPU:
the 10 X.2 runs and `X1_p0_HFAD3`. The model file of `X1_p0_ALL_27658` (sha256 `54228827...73a9`, trained on
W34 clips) is kept local and in Kaggle's private output only.

### The big word model: one sign per clip, 6,420 possible answers (top-1; top-5 in brackets)
| test (who signs) | `X1_p0_ALL` (start: ASL + ISL model) | sentence model `D1_ALL_seed0_8N` (known) |
|---|---|---|
| test 5: the dictionary signer, kept-out repetition (300 clips) | 291 = 97.0 % (99.0) | 96.3 % |
| W34: 8 people never seen, 79 words that 8 to 12 people signed in training (853 clips) | **779 = 91.3 %** (97.1) | 74.3 % (one-sign score 75.6 %) |
| WLPSL: other people, another recording (208 clips) | 56 = 26.9 % (48.6) | 11 of 168 (another subset) |
| PakSign: 5 people, another recording, no PakSign training (1,081 clips, 44 words) | 84 = 7.8 % (17.9); among the 44 words 35.5 % | 37 = 3.4 %; among the 44 words 17.7 % |

### A person never seen, on 721 words among 6,420 (each HFAD signer held out; 767 clips each)
| held out | start: ASL + ISL model (`p0`) | from scratch |
|---|---|---|
| `hfad_m1` | 559 = 72.9 % (89.2) | 395 = 51.5 % (71.6) |
| `person205` | 279 = 36.4 % (65.7) | 98 = 12.8 % (32.6) |
| `person255` | 295 = 38.5 % (64.8) | 117 = 15.3 % (33.5) |
| **mean** | **49.2 % (73.2)** | 26.5 % (45.9) |
- **`p0` minus `scratch`: +22.7 points (rule: 3) = the ASL + ISL start helps a new person.** It also helps on
  every other test (mean of the three runs): W34 90.3 against 74.9 %, WLPSL 27.4 against 5.3 %, PakSign 8.2
  against 1.4 %, test 5 97.8 against 89.7 %.
- By the training people of the word (arm `p0`): words with 2 people 79.5 / 41.1 / 42.7 % (302 clips each),
  words with 3 or more 68.6 / 33.3 / 35.7 % (465 clips each). More people did NOT read better here. A possible
  reason (not checked): the 3-or-more words are the ones the dictionary also has, and the dictionary's sign for
  a word can be another sign than HFAD's.

### What it shows (Claude's reading)
1. **A word model with 6,420 answers reads new people at 91 % on words that many people signed**, almost what
   the 81-word model has (93.1 %, Addendum 33): about 2 points less with 6,420 answers instead of 81
   (the two models start from different models, so this is not a pure comparison). The sentence model had 74 %
   on the same clips.
2. **For words that only 2 to 3 people signed, a new person is read at about 49 % (first answer) and 73 %
   (among five)**, with a wide spread between people (36 to 73 %).
3. **The start from American and Indian signs is worth about 15 to 23 points for new people**; from scratch
   the word model is at the sentence model's level on W34 (74.9 %).
4. Other recordings stay hard (WLPSL 27 %, PakSign 8 %), though both are better than before. What getting used
   to a recording gives is X.2's question (running).
5. Not yet known: words that ONE person signed (`X1_p0_HFAD3`, running).

**Limits.** One seed per run; three held-out people, one clip per word and person; nobody has checked that the
sources use the same sign for a word; `hfad_m1` is read far better than the other two and the reason is not
known. Nothing was tuned on a test clip. No model here is the demo model unless Ali says so.

## Addendum 44: `X1_p0_HFAD3` goes to the GPU; which result counts (6 Dec 2026, 06:06 PKT; before any HFAD3 result exists)

**Why.** The runs without GPU are about twice as slow as Addendum 40 expected: the first X.2 run of each
session took 7,455 s and 7,772 s (expected about 3,800 s; the examples with our own word clips are longer than
PakSign's). The two X.2 sessions should still end inside Kaggle's 12 hours (5 runs, about 10.6 hours, near
12:50). **The HFAD3 run (27,658 steps) will very likely not**: by the same slow-down it needs 12 to 20 hours.

**Decision (fixed before any HFAD3 number is seen):** `X1_p0_HFAD3_27658` is run on the GPU as soon as a place
is free, in its own private kernel `alifsayali/rumooz-psl-sent-x-hfad3` (the frozen code; only `RUNS` set in
the kernel's driver copy, sha256 `0d70fd93a80db422afe06ddb406273d86e2c15c211fe62826ecfc9672e68a8a4`). **The GPU run is the one that counts**, like every other X.1 run. If
the session without GPU finishes after all, its numbers are shown beside it as a check and are not scored.

## Addendum 45: backup copies of the open runs on a second Kaggle account; which result counts (6 Dec 2026, 06:45 PKT; before any X.2, HFAD3 or stage Y number exists)

**Why.** Ali (6 Dec, about 06:40): "why not start them in parallel on wania's?" and "do keep watchers on and
checkpoints so nothing is lost". The account `wania1` (Wania, teammate; used before with Ali's OK) has 30 of 30
GPU hours and two free GPU places. On `alifsayali` stage Y has waited in the GPU queue since 05:58 and the
sessions without GPU are close to Kaggle's 12-hour limit (Addendum 44).

**What is protected and what is not (said plainly).** A run writes its files (decoded rows, scores, model) only
when it ends; the code has no checkpoint inside a run, and adding one would change frozen code. Kaggle hands
over a session's files only when the session ends by itself; **a session that Kaggle cuts off at 12 hours
is taken as losing its files (not verified by Claude; treated as true).** So the protection is a second copy
of every open run on a GPU, where the whole job takes about an hour.

**Data on `wania1` (private; the same file bytes as on `alifsayali`, each checked by SHA-256 in the driver at
the start):** `rumooz-psl-sent-b-data`, `-k-data`, `-x-data`, `-l-code`, `-w-data`, `-y-data`. The same terms
hold as on `alifsayali`: private, never public, PakSign for academic use only.

**Kernels on `wania1` (private; a no-GPU rehearsal of each first):**
- `wania1/rumooz-psl-sent-x-rest` (GPU): `X1_p0_HFAD3_27658` first, then the 10 X.2 runs. The frozen stage X
  code; only `RUNS` set in the driver copy, sha256 `933e38a5e5587c485fd5155ecda682e4e529ba427e00240ca0914cc30881d0a9`. It replaces the kernel named in Addendum 44
  (`alifsayali/rumooz-psl-sent-x-hfad3`, never pushed).
- `wania1/rumooz-psl-sent-y` (GPU): the same 48 runs as `alifsayali/rumooz-psl-sent-y`, the same driver
  byte for byte (sha256 `61bbba0fec636f11b3086b0436c101e63f5fa66434add87781a561a1014da999`).

**Which result counts (fixed now):**
- `X1_p0_HFAD3`: the GPU run (Addendum 44).
- X.2 (10 runs): the run without GPU counts if its session ends by itself (Addendum 40 stands). The GPU copy
  counts only for a run whose session was cut off. Where both exist, the GPU copy is shown beside it as a
  check; it may be reported earlier, named as the copy.
- Stage Y: the two sessions are the same code, seeds and kind of GPU. **The session that ends first counts**;
  if the other one ends too, it is shown beside it as a check.

## Addendum 46: stage V results, gap filling and voting on the word models (6 Dec 2026, 07:36 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-v` version 2 (private), 2.49 hours on two Tesla T4: 77 of 77
runs at the first attempt, exit code 0. Scored with the frozen `v_score_runs.py`
(`results/psl_sent/stage_v/RESULTS.md`, 0 missing, 0 problems) and counted again by Claude from the saved
answers with `scripts/analysis/psl_sent_v_hand_check.py` (own vote code): **the same numbers in all three
settings, clip for clip in the counts.** The 11 model files of the 26-signer runs are local and in Kaggle's
private output only (trained on W34 clips).

**Every model here answers with one of 81 words (W34) or one of 52 signs (PakSign); single signs only.**

### Top-1, base line against the votes (a vote = four models, their scores added)
| setting (who is tested) | base line, one model | seeds vote | groups vote | filled groups vote |
|---|---|---|---|---|
| W34, 26 training signers; 8 people never seen, 79 words, 853 clips | 93.08 % (794) | 93.90 % (801) | **95.90 % (818)** | 95.43 % (814) |
| W34, 8 training signers (mean of 3 draws); the same 853 clips | 85.89 % | 87.14 % | **89.64 %** | not run |
| PakSign from the PSL start; each of 5 signers never seen, 52 signs, 1,279 clips | 78.25 % | 80.06 % | 83.03 % | **84.58 %** |

### The readings fixed in V.3 (3 points; groups against seeds 2 points)
| comparison | W34, 26 signers | W34, 8 signers | PakSign |
|---|---|---|---|
| gap filling alone minus base | -0.23, no difference | -1.52, no difference | +2.58, no difference (known) |
| seeds vote minus base | +0.82, no difference | +1.25, no difference | +1.81, no difference |
| groups vote minus base | +2.81, no difference | **+3.75, helps** | **+4.78, helps** |
| groups vote minus seeds vote | +1.99, no difference | **+2.50, groups add beyond voting** | **+2.97, groups add beyond voting** |
| filled groups vote minus base | +2.34, no difference | not run | **+6.34, helps** |
| filled groups vote minus groups vote | -0.47, no difference | not run | +1.56, no difference |
| filled groups vote minus gap filling alone | +2.58, no difference | not run | **+3.75, helps** |

Clips turned right / wrong by the groups vote against the base line: 28 / 4 (26 signers), 127 / 31 (8 signers,
three draws), 77 / 16 (PakSign). `B`, the repeat of the stage W run with a model file: 93.32 % (796); the
votes with `B` in place of the stage W run give the same 93.90 % and 95.90 %.

### What it shows (Claude's reading)
1. **Voting among models that each see another part of the body helps**: +3.8 and +4.8 points in two settings,
   and +2.8 (just under the mark) with 26 signers, where the base line leaves only 59 wrong clips. The best word
   number so far is **95.9 % (818 of 853) for 8 people never seen, on 79 words**.
2. **Voting among four copies that differ only in the seed does not help by the rule** (+0.8 to +1.8).
   So the gain comes from the different views, not from the number of models.
3. **Gap filling alone makes no difference** in any setting; with the groups vote on PakSign it adds +1.6 (no
   difference by the rule).
4. Seen in the single models, not a planned reading: the model that sees only the **right hand and body (G1)**
   is as good as the all-points model (94.37 against 93.08 %; 85.89 against 85.89 %; 80.17 against 78.25 %),
   and the left-hand model (G2) is far below (72 %, 61 %, 57 %). One seed moved a single model by up to 5.5
   points (`S100` 87.57 % against 93.08 % with 26 signers).

**Cost.** A vote of four models needs four trainings and four times the computing on the phone.

**Limits (V.4 stands).** One seed per run, and point 4 shows a single run can move by more than the 3-point
mark, so single-model differences here are weak; the votes are steadier. The 8 test signers have been the test
since stage D. Single signs from the W34 and PakSign clips, not from a phone held by one of us. Voting was not
tested on the 6,420-word model (stage X) or on sentences. **Nothing is adopted by this stage**; whether a
groups vote goes into a demo model is Ali's call.

## Addendum 47: stage X, the one-signer run (X.1 complete) and the GPU copies of X.2 (6 Dec 2026, 07:52 PKT)

**How it ran.** Kernel `wania1/rumooz-psl-sent-x-rest` version 1 (private, the second account of Addendum 45),
0.98 hours on two Tesla T4: 11 of 11 runs at the first attempt, exit code 0 (`X1_p0_HFAD3_27658` 2,841 s; the X.2
runs 345 to 406 s each). All 18 GPU runs scored together with the frozen `x_score_runs.py`
(`results/psl_sent/stage_x/gpu_all/RESULTS.md`, 18 of 18 found) and counted again by Claude with
`scripts/analysis/psl_sent_x_hand_check.py`: **the same numbers.**
**What counts (Addendum 45):** X.1 is now complete and final (8 runs, all GPU). The 10 X.2 runs here are **the
GPU copies**; the runs without GPU on `alifsayali` are still running and count if their sessions end by
themselves. They are scored when they end and set beside these.

### X.1 `X1_p0_HFAD3`: all three HFAD signers held out (6,420 possible answers, start: ASL + ISL model)
| the 3 HFAD people, never seen, by who signed the word in training | clips | top-1 | top-5 |
|---|---|---|---|
| **only the dictionary signer (1 person); 375 words** | 1,218 (406 per signer) | **56 = 4.6 %** | 118 = 9.7 % |
| 8 or more other people (every one of these clips; the well-covered words) | 165 | 53 = 32.1 % | 82 = 49.7 % |
| 2 other people | 12 | 5 | 5 |
| nobody (the word has no training clip left; 299 words) | 906 | 0 | 0 |
- By signer on the one-signer words: `hfad_m1` 37 of 406 (9.1 %), `person205` 7 (1.7 %), `person255` 12 (3.0 %).
- The same model on its other tests: W34's 8 unseen people 92.2 % (786 of 853), dictionary signer 97.3 %,
  WLPSL 16.3 % (26.9 % when the HFAD clips are in training), PakSign 7.6 %.

### X.2, the GPU copies: getting used to PakSign people on half of the 44 words (mean of the 10 runs, top-1 among 6,420)
| test | before | after | difference | reading (3 points) |
|---|---|---|---|---|
| T1 new person, the 22 trained words | 3.4 % | 87.4 % | +84.0 | (the gain to carry over) |
| **T2 new person, the 22 words not trained** | 3.4 % | 4.6 % | +1.2 | **no carry-over shown** |
| **T3 the same four people, the 22 words not trained** | 3.4 % | 4.4 % | +1.0 | **no carry-over shown** |
| W34's 8 unseen people | 75.6 % | 73.9 % | -1.7 | no fall of 3 points |
Top-5 on T2 / T3: 9.3 -> 14.0 and 9.3 -> 15.0 %. Share of the T1 gain that reaches T2 / T3: 1.5 % and 1.2 %.

### What it shows (Claude's reading)
1. **A word that only the dictionary signer signed is read for a new person about 5 times in 100** (4.6 %; 10 in
   100 among five answers), also with the 6,420-word model and the ASL + ISL start. The sentence model had 11
   of 168. 5,619 of the 6,420 words are such words. **So today a 6,420-word model does not work for new people
   on most of its words; it works on the few hundred words that several people signed.**
2. **The barrier is the recording source, not only the head count.** The HFAD people are read at 32 % on words
   that 8 or more OTHER people signed, while W34's own unseen people are read at 92 % by the same model, and
   in stage W a word with ONE W34 training signer was read at 74 % for other W34 people (81 answers). A new
   person from a source in training is read well; a person from another source is not, even for a
   well-covered word.
3. **Getting used to a new recording on some words does not carry over to other words** (X.2 copies: +1.2 and
   +1.0 points on the 22 untrained words, against +84 on the trained ones). Each word has to be seen from the
   new kind of recording itself.
4. Two causes fit points 1 to 3 and this stage cannot tell them apart: the sources may use **another sign for
   the same word** (nobody has checked the dictionary against HFAD or PakSign), or the same sign looks too
   different across cameras and people. A check of sign agreement between the sources would separate them.
5. What this means for stage Y (made-up signers): it fakes the one-signer case INSIDE W34, where one signer
   already gives 74 %. It can show whether made-up signers add inside one source; it cannot show that they
   close the gap to another source.

**Limits (X.3 stands).** One seed per run; three HFAD people, one clip per word and person; 44 PakSign words;
nobody has checked that the sources use the same sign for a word. The X.2 numbers above are the GPU copies.
Nothing was tuned on a test clip. No model here is the demo model unless Ali says so.

## Addendum 48: stage Y results, made-up signers (6 Dec 2026, 09:49 PKT)

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-y` version 1 (private): queued 05:58, started 08:09, 1.53
hours on two Tesla T4, 48 of 48 runs at the first attempt, exit code 0. **It ended first, so it is the session
that counts (Addendum 45)**; the copy on `wania1` is still running and is set beside it when it ends. Scored
with the frozen `y_score_runs.py` (`results/psl_sent/stage_y/RESULTS.md`) and counted again by Claude with a
separate script (`scripts/analysis/psl_sent_y_hand_check.py`: right = the first stored answer is the word; poor
or rich taken from `y_cut.json`, not from the row): **the same numbers.**

**The set-up in one line.** 81 possible answers; half of the 79 words are made "poor" (ONE real training
signer each), the other half keep their 8 to 12 signers; test = the 8 W34 people never seen, on the poor words
(437 or 416 clips per run); 2 cuts x 3 seeds = 6 runs per arm.

| arm (what a poor word gets on top of its one real signer) | poor words, top-1 | minus `base` | reading (3 points) | share of a second real signer's gain | all 6 pairs up? |
|---|---|---|---|---|---|
| `base` (nothing) | 61.2 % | | | | |
| `offset` (another signer's constant offset) | 62.6 % | +1.4 | no difference | 8 % | no |
| `warp` (timing only) | 62.0 % | +0.7 | no difference | 5 % | no |
| `noise` (random changes of the same size; the control) | 65.2 % | +4.0 | helps | 24 % | yes (+0.7 to +10.8) |
| `shift` (offset + where another signer holds the hands in a word) | 66.9 % | +5.7 | **helps** | 34 % | yes (+3.0 to +9.8) |
| `path` (shift + how another signer's path differs over time) | 68.8 % | +7.6 | **helps** | 46 % | yes (+3.0 to +11.1) |
| `all` (path + timing) | 69.3 % | +8.1 | **helps** | 49 % | yes (+4.8 to +9.9) |
| `real2` (a SECOND real signer; the ceiling) | 77.9 % | +16.6 | helps | 100 % | yes (+12.7 to +21.9) |

- **`noise` minus `path`: -3.6 points** = differences taken from real people beat random ones of the same size.
- The rich words did not fall in any arm (94.4 % in `base`; the lowest is `path`, 93.1 %, -1.3).
- Top-5 on the poor words: `base` 89.0 %, `all` 91.3 %, `real2` 94.3 %.

### What it shows (Claude's reading)
1. **Made-up signers help.** Copying how other signers differ (where they hold their hands in a word and how
   their path bends) onto a one-signer word gives about **+8 points for a new person, half of what a second
   real signer gives** (+16.6).
2. A constant offset per person or a change of timing alone gives nothing; this agrees with the measurement of
   log §82 (only 5 to 12 % of the difference between two people is a constant offset).
3. A quarter of the gain is "any variation" (`noise` +4.0); the rest needs real people's differences.
4. **A real signer is still worth twice a made-up one.** Made-up signers do not replace recordings.

**Limits (Y.5 stands).** 79 words, one data set, one camera style: the made-up signers come from the same
source as the test people. Addendum 47 found that another source is the larger barrier, and this stage does
not test that. One model seed per pair; the 8 test signers have been the test since stage D.
**By Addendum 41 the second round is now planned (Addendum 49).**

## Addendum 49: stage Y2 plan, the second round of made-up signers (6 Dec 2026, 09:49 PKT; written before it is built; NOT frozen)

**Why.** Ali, 6 Dec about 02:50: "try out multiple variations, if one suceeds, try out more". Four arms passed
(Addendum 48). Addendum 41 fixed what the second round holds: the strength, the share of made-up examples, and
then the real target, the 6,420-word model, tested like `X1_p0_HFAD3`. The two parts run at the same time (two
Kaggle accounts), so Y2.2 uses round 1's passing arm as it is.

### Y2.1 More variations on W34 (the set-up, cut, seeds and code path of stage Y; 3,000 steps; 81 answers)
All new arms build on `path` (`all` was not better than `path`: +0.5). Not run again, taken from round 1:
`base`, `path`, `real2` (same clips, same seeds).
| arm | what changes against `path` |
|---|---|
| `path_s05` | every borrowed difference (offset swap, shift, shape) times 0.5 |
| `path_s20` | times 2.0 |
| `path_q25` | 25 % of a poor word's examples are made-up (round 1: 50 %) |
| `path_q75` | 75 % |
| `mix` | the offset, the shift and the shape each come from their own draw of a donor (and word): more different made-up people |
| `path_noise` | `path`, and the random changes of `noise` at half size added on top |
6 arms x 2 cuts x 3 seeds = **36 runs** (about 1.2 hours on two T4).
**Read as:** each arm minus `base` on the poor words (3 points, as Y.4) and **minus `path` (68.80 %): 3 points
or more up = better than round 1**; the rich words beside it. Choosing the best of six arms on the same 8 test
people flatters the winner; that is said with the result, and the choice is not carried into a claim before it
is seen again on other people (Y2.2 or later).

### Y2.2 The real target: the 6,420-word model with made-up signers for its one-signer words
- **Runs as `X1_p0_HFAD3_27658`** (Addenda 37, 38): all 6,420 outputs, start `P0_pre`, 27,658 steps, the three
  HFAD signers held out, the same training clips, the same seed. That finished run is the base line: **56 of
  1,218 = 4.60 %** (top-5 9.69 %) on the words that only the dictionary signer signed.
- **Poor words** = the words with exactly ONE training person in this run. An example of a poor word is made-up
  with a coin of 0.5, as in stage Y.
- **Rich words** = the words with 8 or more training people in this run. The signers' offsets, shifts and
  shapes are measured on them only, from training clips only, with stage Y's code and rules (a signer enters
  with at least 3 rich words). A poor-word clip of a signer without statistics (it may be the dictionary
  signer) is changed without the "minus his own offset" step; how many such clips there are is written out.
- **Arms:** `path` (round 1's arm as it is) and `noise` (the control). 2 runs, about 50 minutes on two T4.
- **Tests as `X1_p0_HFAD3`.** **Read as (fixed now): arm minus base, top-1 on the one-signer words of the three
  HFAD people: 3 points or more up = made-up signers help new people on dictionary-only words**; within 3 = no
  difference; `noise` against `path` as in stage Y. Beside it: top-5, the three signers each, and the other
  tests (W34 92.2 %, test 5 97.3 %: a fall of 3 points or more is named).

### Limits (to be stated with the results)
- Y2.2 lends the differences between W34 people to the dictionary signer's clips; the test people are from a
  third source (HFAD). Addendum 47 says the source is the larger barrier, so a small or zero gain is possible
  and would be a real answer. Nobody has checked that the dictionary and HFAD use the same sign for a word.
- One seed per run in Y2.2; three test people, one clip per word and person.
- Nothing of a test signer is used: no offset, no path, no choice. Nothing is tuned on a test clip.

**Cost:** about 1.2 + 0.9 GPU hours. Built on top of the frozen stage X and Y code, no existing file changed;
checked, frozen with SHA-256 and rehearsed without GPU before any run.

## Addendum 50: stage Y2 built, checked and frozen; one upside-down signer kept out of the statistics (6 Dec 2026, 10:22 PKT; before any Y2 run)

**Built** by a helper (Opus 5.5 high) as new files only, on top of the frozen stage X and Y code (55 frozen
files, each byte for byte its archive's copy). **Checked by Claude:** the code read; a second count of his own
from the plan rows; the made-up clips looked at on real data; 89 tests pass (Y2 34, Y and X 55).

### One change to Addendum 49, made before any run (a data fault, not a result)
**`Person_014` is kept out of the Y2.2 statistics by name** (`Y22_NO_STATS`, function `y22_stats`).
- **Finding (VERIFIED by Claude from the pack `psl_sent_d_extra_v1.npz`):** his 10 W34 clips (words `closed`,
  `hungry`, `late`) are **upside down**. Nose below the shoulders (y 0.59; every other signer 0.40 to 0.42),
  left shoulder on the picture's left (x 0.38; the others 0.62), hands between y 0.17 and 0.60 (the others 0.40
  to 0.85): the video is turned by 180 degrees. Addendum 42 said "another scale, about 190 %" (helper's
  reading); the real fault is the turn.
- **What it would have done:** in Y2.2 he has 3 rich words, so stage Y's rule (3 or more) lets him in. His body
  offset is 1.48 shoulder widths (the next largest signer: 0.085); with him the offset difference between two
  signers is 27 % of shoulder width on the body and 33 % on the hand place, without him 5.3 % and 9.6 %. He
  would have been 1 donor of 25, and `noise` takes its size from the same numbers.
- **What stays:** his 10 clips stay training clips, as in the base run `X1_p0_HFAD3_27658`, so the real examples
  are still that run's examples. Y2.1 is not touched: stage Y's cut gives him 2 or 1 rich words, so he never
  had statistics there (Addendum 42), and no poor word's one signer is him.
- **Elsewhere (stated, not changed):** these 10 upside-down clips were training clips in stages D, W, V and X
  (10 of 3,234 W34 training clips in X.1). The pack lists all 10 as training-signer clips, so he is not one of the 8 test people. No result is
  taken back; a later W34 training should turn or drop them.

### Y2.2 counts (Claude's second count from the plan rows = the code's own counts = the base run's settings)
| | |
|---|---|
| training clips | 15,276 (dictionary 12,042 + W34 3,234), 27 people; the base run has the same 15,276 |
| words with a training clip | 6,116 |
| poor words (one training person) | **6,035**, 11,915 clips, all of the dictionary signer |
| rich words (8 to 13 people) | 79, 3,251 clips |
| other words (2 people) | 2, 110 clips |
| signers with statistics | **25**: the dictionary signer (61 rich words) and 24 W34 signers; `Person_014` out by name |
| donors of a made-up dictionary clip | the 24 W34 signers |
| poor clips of a signer without statistics | 0 (that rule of Addendum 49 is never used) |
| expected share of made-up examples | 49.3 % of all examples (0.5 x 6,035 / 6,116) |
| test: held-out HFAD clips | 2,301 on 721 words; **one-signer words 1,218 clips on 375 words**; 8 or more people 165 clips on 45 words; no training clip 906 |

**Made-up clips looked at (5 dictionary clips of tested poor words, 30 versions each):** mean absolute change in
% of shoulder width: `path` body 7.1, hand place 14.0, hand shape 5.3; `noise` 7.1 / 15.3 / 5.8; 24 donors
seen, never `Person_014`. Same order as stage Y (Addendum 42).

**The 38 runs (second count):** Y2.1 = 6 arms x cuts A, B x seeds 0, 1, 2 = 36 runs of 3,000 steps
(`Y2_path_s05_cA_s0_3000` ...); Y2.2 = `Y2_big_path_HFAD3_27658`, `Y2_big_noise_HFAD3_27658`; 38 names, all
different.

### Frozen (SHA-256)
- `rumooz_ml/psl_sent/y2_data.py` `32036d2415efc92938409a4f7fcc47ec5dea8ada1d22131da76f2453b87723b6`
- `scripts/psl_sent/y2_train_run.py` `e3f28d67bad8664b6ccd5a637cdff86d84d152409cc8d6b4b55cf5b3e12def0a`
- `scripts/psl_sent/y2_run_grid.py` `22a41414fb912dfc9e91905859753d4c0e24ac6fc6209fb7671ce2f0d87a9620`
- `scripts/psl_sent/y2_kaggle_driver.py` `cc56c29a289797c08df21cadc23562ad116b73cb4745a23c43b72eecc77e9b3a`
- `scripts/psl_sent/y2_pack.py` `705cc675f7db80c3c15304e1dca73f0bfe8ad546302c6a3be6681c2ff7b05efa`
- `scripts/psl_sent/y2_score_runs.py` `bd437c98938251d888c2944a6f1f9ecba71bbc64f1958ec25dca35230dec6760`
- `tests/test_psl_sent_y2_core.py` `4e71d438fcb7333a1a4bac1811092d38158347ffdc0c801fc54cb53ee5edfffe`
- code archive `kaggle_upload/psl_sent_y2/psl_sent_y2_code.bin` (61 files + manifest, not in git)
  `fb8b9377c3da03416656fd745c41de98beb8c11871a00c9f9b6fbeeac435e2a7`
- Kaggle drivers (not in git): no-GPU rehearsal `8c38ee831ba1d557010924862f56d842ab82b8ae5f4fdf82f5af1cd6b6d5c3a1`,
  Y2.1 `a64c29bf40695b5cdd5973d4da35d3da41e8c286098c20e66e92005caf4c0466`,
  Y2.2 `8cfc4455c605ae070bc3140d2a130fc3109a1f66b6d12cf0e22efdf2fa72e471`

### How it runs, and which session counts (fixed now, before any number)
- Private data set `rumooz-psl-sent-y2-data` (the code archive only) and private kernels `rumooz-psl-sent-y2-cpu`
  (rehearsal), `rumooz-psl-sent-y2a` (Y2.1), `rumooz-psl-sent-y2b` (Y2.2), on `alifsayali` and, as byte copies
  of the drivers, on `wania1` (Addendum 45: nothing lost).
- **First the no-GPU rehearsal** (20 steps: one run of every Y2.1 arm, both Y2.2 runs with all their training
  data and statistics). Never scored. A GPU session starts only after it passes.
- **Both parts run on both accounts. For each part the session that ends first by itself counts; the other is
  set beside it as a check** (as stage Y in Addendum 45). A run saves only at its end; no session is near the
  12-hour limit (about 1.2 and 0.9 hours).
- Scored on the laptop with `y2_score_runs.py` against round 1's runs (`base`, `path`, `real2`) and the base
  run `X1_p0_HFAD3_27658`, and counted again by Claude from the decoded rows.

### Not checked
- The Kaggle driver has not run yet (the rehearsal is its first run). No full Y2.2 run was made on the laptop.
- The "signer without statistics" rule is in the code and its tests but no real clip uses it.
- Whether the dictionary and HFAD use the same sign for a word (Addendum 49's limit) is still unknown.

## Addendum 51: the stage Y copy as a check; stage Y2 rehearsed and started (6 Dec 2026, 10:31 PKT; no Y2 number exists)

### Stage Y: the copy on `wania1` set beside the counted session (Addendum 45)
The copy ended by itself at 10:22 (48 of 48 runs, exit 0, 1.39 hours on two T4). Same code, data and seeds as the
counted session on `alifsayali`. **A GPU run does not repeat exactly:** the number of right clips differs in all
48 runs, on the poor words by 5 clips on average and by 16 of 416 at most (`shift` cut B seed 2: 252 and 236).
Counted by Claude with `psl_sent_y_hand_check.py` on both folders (VERIFIED).

| arm | counted: poor words, minus `base` | copy: poor words, minus `base` | same reading? |
|---|---|---|---|
| `base` | 61.22 % | 61.61 % | |
| `offset` | +1.38 | +1.84 | yes, no difference |
| `warp` | +0.74 | +0.61 | yes, no difference |
| `noise` | **+4.01 helps** | **+2.62 no difference** | **no** |
| `shift` | +5.66 | +4.56 | yes, helps |
| `path` | +7.57 | +7.07 | yes, helps |
| `all` | +8.08 | +6.79 | yes, helps |
| `real2` | +16.64 | +15.59 | |
| `noise` minus `path` | -3.57 | -4.45 | yes, real differences beat random ones |
| `path` as a share of `real2`'s gain | 46 % | 45 % | yes, about half |
| rich words, lowest arm | 93.11 % | 93.49 % | yes, no fall of 3 |

**Read as.** The counted numbers stay (Addendum 45). The copy confirms `shift`, `path` and `all`, the two arms
that do nothing, and "about half of a second real signer". **`noise` is not confirmed:** random changes gave
+4.0 in one session and +2.6 in the other, so point 3 of Addendum 48 ("a quarter of the gain is any
variation") is weaker than written: a sixth to a quarter, and it may be nothing. **The same six runs of an arm
move by up to 1.4 points between two sessions** ("minus `base`": `noise` 1.39, `all` 1.29). A reading close to
the 3-point line can therefore flip; in stage Y2 both sessions are shown for every reading.

### Stage Y2: the rehearsal passed, the GPU sessions are started
- Code and plan committed and pushed (`6114f54`, repo checked private). Data set `rumooz-psl-sent-y2-data`
  created on both accounts (code archive `fb8b9377...e2a7`, both checked private).
- **No-GPU rehearsal 10:24 to 10:28 on both accounts: 8 of 8 runs exit 0 on each**, archive manifest checked,
  scorer ran. Read by Claude from the downloaded `alifsayali` run folders: Y2.2 loaded all 15,276 clips
  (12,042 + 3,234), 6,116 words, 6,035 poor and 79 rich words, 25 signers with statistics without `Person_014`,
  0 clips of a signer without statistics, sizes of the statistics as on the laptop (offset between two signers
  5.3 % body, 9.6 % hand place), start model `66b83df6d73d...` (`P0_pre`), code hashes as frozen; 66 of 160
  examples made-up, exactly the number of coins below 0.5 in the first 160 draws. Y2.1: 24 signers with
  statistics, each arm's strength, share, `mix` and noise as in the plan.
- **GPU sessions pushed 10:29** (version 1 each): `rumooz-psl-sent-y2a` (Y2.1, 36 runs) and
  `rumooz-psl-sent-y2b` (Y2.2, 2 runs) on `alifsayali` and on `wania1`, a watcher on each. GPU hours left
  before: `alifsayali` 22.99, `wania1` 27.63. For each part the session that ends first by itself counts
  (Addendum 50).

## Addendum 52: stage Y2.2 result, made-up signers on the 6,420-word model (6 Dec 2026, 11:24 PKT)

**Which session counts.** `rumooz-psl-sent-y2b` on `alifsayali` started 10:29 and ended by itself at 11:22 (2 of
2 runs exit 0, 0.87 hours on two T4). The copy on `wania1` was still queued at 11:24, so the `alifsayali`
session counts (Addendum 50); the copy is set beside it when it ends. Output in
`results/kaggle_alifsayali_rumooz-psl-sent-y2b` (not in git).
**VERIFIED:** the frozen scorer (`y2_score_runs.py`, `results/psl_sent/stage_y2/`) and Claude's own count from
the decoded rows (`scripts/analysis/psl_sent_y2_hand_check.py`, new: right = first stored answer; one-signer
words counted from the plan's training rows) give the same numbers.

**Set-up as run (read from the runs' settings):** 6,420 possible answers; 15,276 training clips (the base run's);
6,035 one-signer words, 79 rich words; 25 signers with statistics, `Person_014` not among them; 436,947 of
885,056 examples made-up (49.4 %); start `P0_pre`; 27,658 steps; code hashes as frozen. Tested on the three
HFAD people, never seen, on the words that only the dictionary signer signed: **1,218 clips, 375 words**.

| run | one-signer words, top-1 | top-5 | `hfad_m1` | `person205` | `person255` |
|---|---|---|---|---|---|
| base `X1_p0_HFAD3` (no made-up signers) | **56 / 1,218 = 4.60 %** | 118 = 9.69 % | 37 / 406 | 7 / 406 | 12 / 406 |
| `path` (other signers' paths) | **39 / 1,218 = 3.20 %** | 99 = 8.13 % | 29 / 406 | 4 / 406 | 6 / 406 |
| `noise` (random changes, the control) | **36 / 1,218 = 2.96 %** | 90 = 7.39 % | 27 / 406 | 5 / 406 | 4 / 406 |

| other tests, top-1 among 6,420 | base | `path` | `noise` |
|---|---|---|---|
| W34, 8 unseen people (853 clips) | 92.15 % | 91.91 % | 91.44 % |
| test 5 (300 clips) | 97.33 % | 96.67 % | 95.67 % |
| WLPSL (208 clips) | 16.35 % | 19.71 % | 14.42 % |
| PakSign (1,081 clips) | 7.59 % | 8.42 % | 8.05 % |
| HFAD people, words with 8 or more training people (165 clips; not a planned reading) | 32.12 % | 29.09 % | 25.45 % |

### Read as (the rule of Addendum 49)
1. **`path` minus base: -1.40 points; `noise` minus base: -1.64. Within 3 points: no difference. Made-up signers
   do not help new people on dictionary-only words.** The answer to the real target of the second round is no.
2. Clip by clip the two runs lean down, not up: with `path` 24 clips that the base had right are lost and 7 are
   won (32 right in both); with `noise` 25 lost, 5 won. Each of the three people is a little lower. Addendum 51
   showed that a GPU run does not repeat exactly, so how much of this is the run itself is seen when the copy
   ends; it is not called "hurts" (under 3 points).
3. `noise` against `path`: -0.25, no difference. Since `path` does not help, this says nothing about real
   signers' differences here.
4. No other test falls by 3 points. WLPSL is 3.4 points up with `path` (7 clips of 208) and 1.9 down with
   `noise`: not a planned reading and a small set. The HFAD words with many training people are 3.0 (`path`) and
   6.7 (`noise`) points lower on 165 clips: also not a planned reading; named.

### What this means
- In stage Y the made-up signers came from the same source as the test people and gave +7.6 points (Addendum
  48). Here the differences between W34 people were lent to the dictionary signer and the test people are from
  a third source (HFAD): nothing. This agrees with Addendum 47: **the recording source is the barrier, and
  variation borrowed from another source does not cross it.**
- **So the way to more words for new people is still more real signers per word** (and more sources); made-up
  signers are not a short cut for the 5,619 dictionary-only words of the full sign list.
- Limits: one seed per run; three test people, one clip per word and person; nobody has checked that the
  dictionary and HFAD use the same sign for a word (if many differ, no training trick can lift this number).

**Still running:** Y2.1 (36 runs) was queued on both accounts at 11:24; the copy of Y2.2 on `wania1` too.

## Addendum 53: stage X complete, the counted X.2 runs (6 Dec 2026, 13:11 PKT)

**Which runs count (Addendum 45).** Both no-GPU sessions on `alifsayali` ended by themselves: `rumooz-psl-sent-x2-cpu-a`
at 12:22 (5 runs, 10.11 hours) and `rumooz-psl-sent-x2-cpu-b` at 13:09 (5 runs, 10.90 hours); every run exit 0,
3,000 steps, batch 32, all test clips, the frozen code (same code hashes as the GPU copies). **So the ten no-GPU
runs are the counted X.2 runs;** the GPU copies of Addendum 47 stand beside them as the check. The counted stage
X is: the 8 X.1 runs on GPU (Addenda 43, 44, 47) and these 10 runs, together in `results/psl_sent_x_official`
(not in git), scored in `results/psl_sent/stage_x/official/`.
**VERIFIED:** the frozen scorer and Claude's own count (`psl_sent_x_hand_check.py`) give the same numbers.

**X.2: the model gets used to PakSign people on half of the 44 words (mean of 10 runs, top-1 among 6,420):**
| test | before | after | after minus before | GPU copies (Addendum 47) |
|---|---|---|---|---|
| T1 the same people, the trained words | 3.40 % | 87.02 % | +83.62 | +83.99 |
| T2 a new person, the other words | 3.40 % | 4.22 % | **+0.82** | +1.22 |
| T3 the same people, the other words | 3.40 % | 3.96 % | **+0.56** | +0.97 |
| W34, 8 unseen people (853 clips) | 75.62 % | 74.65 % | -0.96 | -1.74 |
Top-5: T2 9.26 -> 14.41 %, T3 9.31 -> 15.56 %.

**Read as (the rule of Addendum 37): T2 and T3 are below 3 points: no carry-over shown, to a new person or for
the same people. W34 does not fall by 3 points.** The counted runs and the GPU copies give the same reading on
every line. Getting used to people on some words does not teach the model their other words.

**Stage X is complete** (X.1 in Addenda 43 and 47, X.2 here). The no-GPU run of `X1_p0_HFAD3` is still running
and will be cut at about 14:15; it does not count (Addendum 44).

## Addendum 54: stage Y2.1 also on sessions without GPU; which set counts (6 Dec 2026, 17:23 PKT; before any Y2.1 number exists)

**Why.** The three GPU sessions pushed at 10:29 (Y2.1 on `alifsayali` and `wania1`, the Y2.2 copy on `wania1`)
were still queued at 17:21, almost 7 hours; no Y2.1 run has started anywhere. They stay queued (not pushed
again, not cancelled). Ali, 6 Dec about 17:20: "continue max throttle".

**What.** The same 36 runs on **ten sessions without GPU**, as stage X in Addendum 40: the rehearsed driver
(`8c38ee83...c3a1`) with only its rehearsal constants changed to the full run (3,000 steps, batch 32, every
test clip), a log line every 100 steps, and an empty part skipped. Same code archive (`fb8b9377...e2a7`), same
run names, same seeds. One run after another in a session, 3 or 4 runs each; expected 1 to 2 hours a run, so no
session is near the 12-hour limit.

| kernel | runs (arm:cut:seed) | driver SHA-256 |
|---|---|---|
| `alifsayali/rumooz-psl-sent-y2a-c1` | path_s05:A:0 path_s20:A:0 path_q25:A:0 path_q75:A:0 | `a19b80374e54f2a71b1c446a2b9bcf9b62c62a0bfe73ef97316dbd6564a8053f` |
| `alifsayali/rumooz-psl-sent-y2a-c2` | mix:A:0 path_noise:A:0 path_s05:B:0 path_s20:B:0 | `12685a98eaacb9b91fe1cfe3131388525142114bdb23f9c6df68925aa4302e12` |
| `alifsayali/rumooz-psl-sent-y2a-c3` | path_q25:B:0 path_q75:B:0 mix:B:0 path_noise:B:0 | `61e738105db9961e1bedae2bb183be54fd027e34263e850f3c46a4abb269abb1` |
| `alifsayali/rumooz-psl-sent-y2a-c4` | path_s05:A:1 path_s20:A:1 path_q25:A:1 path_q75:A:1 | `2a3b6d11460844679f917fc8d20f17210e8fed1e0936cfd3adaca640f9afed4b` |
| `alifsayali/rumooz-psl-sent-y2a-c5` | mix:A:1 path_noise:A:1 path_s05:B:1 path_s20:B:1 | `51194d76465428003a0b254f571d593e292c8f582f814dff76062924bca05400` |
| `wania1/rumooz-psl-sent-y2a-c6` | path_q25:B:1 path_q75:B:1 mix:B:1 path_noise:B:1 | `7fe23f1d588b877da9cf11b090c2bed763effa0d29464bc424c8d3f233d6a569` |
| `wania1/rumooz-psl-sent-y2a-c7` | path_s05:A:2 path_s20:A:2 path_q25:A:2 | `ca635768356abbd84423a7b7252c4e2b2fbed0262271e9be7b2bca52b8cda0fa` |
| `wania1/rumooz-psl-sent-y2a-c8` | path_q75:A:2 mix:A:2 path_noise:A:2 | `c5887aa5680e9dcbe32b5607d6eb710e1b96d283c108f15a156a456dfb9fa3da` |
| `wania1/rumooz-psl-sent-y2a-c9` | path_s05:B:2 path_s20:B:2 path_q25:B:2 | `4eb74519cf534edfe73ece2d08bf1819c6ef2c4c18830c7a5bd24e4b9dd0d79e` |
| `wania1/rumooz-psl-sent-y2a-c10` | path_q75:B:2 mix:B:2 path_noise:B:2 | `9d11095aa7954d90867dfefdf1a083f1f2c9fee35276e694491b8f69bc511681` |

**Which set counts (this replaces the Y2.1 line of Addendum 50; Y2.2 is not touched).** A set is all 36 runs
from one kind of machine: (a) one GPU session that ends by itself, or (b) the ten no-GPU sessions, complete when
the last of them has ended by itself. **The set that is complete first counts; a later complete set is the
check.** Runs of two sets are never mixed in one mean. If a no-GPU session fails, its runs are run again without
GPU and set (b) is complete when they end.

**Stated with the result.** Round 1's `base`, `path` and `real2` (the comparison lines) are GPU runs; a no-GPU
run is the same code and seeds on other hardware. Addendum 51 measured that even two GPU sessions differ by up
to 1.4 points on an arm's mean, and Addendum 53 found the no-GPU and GPU runs of X.2 within 0.8 points on every
line. So a reading within about 1.5 points of a 3-point line is called "on the line", not decided.

## Addendum 55: an unplanned check, "same word, same sign?" (6 Dec 2026, 18:14 PKT; written after the numbers)

**What this is.** Not a planned test and not a stage: a look at the open limit of Addenda 49 and 52 (made-up
signers do not help the 375 words that only the dictionary signer signed). No training. Scripts:
`scripts/analysis/psl_same_sign_check.py` and `scripts/analysis/psl_same_sign_vs_model.py`; numbers in
`results/analysis_same_sign/same_sign.json`.

**Method.** For the 375 one-signer held-out words: one clip per HFAD signer per word (1,125 questions) against
the dictionary's 786 clips of those words (1 to 4 a word) and against the other two HFAD signers' clips. The
sign range is cut to 24 frames; likeness is arm places plus hand shapes, time-warped, plain or mirrored
(whichever is closer). "Place" is where the right word comes among the 375.

**Numbers (VERIFIED from the script's output).**

| question -> answers | right word first | in the first five | median place |
|---|---|---|---|
| `hfad_m1` -> dictionary | 4.5 % | 11.5 % | 115 of 375 |
| `person205` -> dictionary | 6.4 % | 16.8 % | 67 |
| `person255` -> dictionary | 8.3 % | 20.8 % | 41 |
| **all HFAD -> dictionary** | **6.4 %** | **16.4 %** | |
| **all HFAD -> another HFAD signer** (6 pairs, 23.2 % to 56.0 %) | **38.4 %** | **61.2 %** | 1 to 24 |

Words by group ("HFAD agree" = at least 4 of the 6 signer pairs find each other in the first five; "dictionary
found" = at least 2 of the 3 HFAD signers have the dictionary's clip in the first five), with the 6,420-word
model's own answers on the same clips (base run `X1_p0_HFAD3_27658`, 56 of 1,218 = 4.60 %):

| group | words | clips | model right | in first five |
|---|---|---|---|---|
| HFAD agree, dictionary found | 31 | 93 | 23 = 24.73 % | 39.78 % |
| HFAD agree, dictionary NOT found | 174 | 540 | 7 = 1.30 % | 4.81 % |
| HFAD disagree, dictionary found | 18 | 60 | 6 = 10.00 % | 18.33 % |
| HFAD disagree, dictionary not found | 152 | 525 | 20 = 3.81 % | 8.38 % |
| dictionary found (49 words) / not found (326 words) | | 153 / 1,065 | 18.95 % / 2.54 % | |

**My own look at 24 skeleton sheets** (random words; dictionary row above the three HFAD rows, 8 frames each;
`data/qc/same_sign/`, local only). A non-signer's eye on stick figures, so NOT VERIFIED: 9 look like the same
sign (car, drama, egg, english, g, medicine, rickshaw, servant, y); 5 look like the same core with an added
part or one hand against two (cartoon, continent, frock, june, rain); 8 look like a different sign (book,
decent, doctor, pigeon, radish, shadow, sin, sports); 2 unclear (anxious, search).

**Reading.** The three HFAD signers sign these words much more like each other than like the dictionary, and
the trained model fails on the same words where the plain comparison fails. So a good part of "5 in 100 on
dictionary-only words" may be that the dictionary shows a different sign (or a different form) for the word
than these signers use, which no made-up signer can repair. **Not shown:** how many of the 375. The comparison
is crude; the three HFAD signers may share a teacher and a recording set-up, which alone makes them more alike
(but `hfad_m1`, framed close like the dictionary, still matches the dictionary least); the word groups are
chosen by the same kind of likeness the model uses, so the table shows agreement of the two, not a cause. A
signer has to judge; asked of Ali once.

## Addendum 56: stage Y2.1 result, six more versions of made-up signers on the 81-word set (6 Dec 2026, 21:22 PKT)

**Which set counts (Addendum 54).** The ten no-GPU sessions: all ten ended by themselves (`COMPLETE`), the
first at 19:44, the last at 21:18. The two GPU sessions of Y2.1 were still queued at 21:22 (pushed 10:29), so
the no-GPU set is complete first and counts. If a GPU session ever ends, it is the check.

**Checks on the 36 runs (VERIFIED, own script).** 36 of 36 run folders, each once; every run: 3,000 steps,
batch 32, `device cpu` (torch 2.11.0+cpu), every test clip decoded (poor 437 / rich 416 on cut A, 416 / 437 on
cut B), 81 possible answers, the same start model (`121521d1...`), and the same code, cut and data hashes as
the rehearsal. 0.78 to 0.98 hours a run, 31.8 hours in all. Combined folder `results/psl_sent_y2a_cpu`
(untracked). Scored by the frozen `y2_score_runs.py`; recounted by `scripts/analysis/psl_sent_y2_hand_check.py
y21`: all six means agree to 0.01.

**Result.** Top-1 on the poor words (words cut to ONE training signer), 8 test people never seen, 81 possible
answers, plain mean of 6 runs (2 cuts x 3 seeds). Base lines are round 1's GPU runs (Addendum 48): `base`
61.22, `path` 68.80, `real2` (a second real signer) 77.86.

| arm | what changes against round 1's `path` | poor words | minus base | minus `path` | share of real2's gain | rich words minus base |
|---|---|---|---|---|---|---|
| `path_s05` | borrowed differences at half size | 66.17 | +4.95 | -2.62 | 0.30 | -0.70 |
| `path_s20` | at double size | 68.06 | +6.84 | -0.73 | 0.41 | -0.79 |
| `path_q25` | 25 % of a poor word's examples made-up (round 1: 50 %) | 67.77 | +6.54 | -1.03 | 0.39 | -1.02 |
| `path_q75` | 75 % | **70.41** | **+9.19** | +1.61 | 0.55 | -0.86 |
| `mix` | offset, shift and shape each from its own donor | 69.08 | +7.86 | +0.29 | 0.47 | -0.72 |
| `path_noise` | `path` plus random changes at half size | 68.17 | +6.95 | -0.62 | 0.42 | -1.13 |

`path_q75` minus `path` per (cut, seed): +4.3, +1.6, +2.5, +0.5, 0.0, +0.7 (5 up, 1 equal).

**Readings (3 points; within about 1.5 points of a 3-point line = "on the line", Addendum 54).**

- **All six arms help against one real signer only** (+4.95 to +9.19; the smallest, `path_s05`, is 1.95 above
  the line).
- **None is better than round 1's `path` by 3 points.** `path_q75` (+1.61) and `path_s05` (-2.62) are on the
  line, not decided; the other four are no difference.
- No arm costs 3 points on the rich words (-0.70 to -1.13).
- Description, not a claim: more made-up share goes with a little more (25 % 67.77, 50 % 68.80, 75 % 70.41);
  half-size differences give less than full size, double size gives no more.

**Limits.** The base lines are GPU runs and these are no-GPU runs of the same code and seeds; two GPU sessions
already differ by up to 1.4 points on an arm's mean (Addendum 51). Choosing the best of six arms on the same 8
test people flatters the winner (Addendum 49): `path_q75` is not carried into a claim. All of this is inside
one data set (the 34-signer set).

**With Y2.2 and Addendum 55, description only** (`scripts/analysis/psl_same_sign_vs_y22.py`): on the 6,420-word
model made-up signers did not help even on the 49 words where the plain comparison finds the dictionary's clip
(153 clips: base 29 right = 18.95 %, `path` 17 = 11.11 %, `noise` 17 = 11.11 %); on the other 326 words
(1,065 clips) 27 / 22 / 19 right.

**Where stage Y2 stands.** Complete. Made-up signers work where the donors and the test people come from the
same data set (81 words: 61 -> 66 to 70, about half of a second real signer's gain) and not on the 6,420-word
model with test people from another data set (4.60 -> 3.20). By Ali's rule ("if one succeeds, try out more")
no version has clearly beaten round 1, so no third round is started; a larger made-up share (90 %, 100 %) is
the one open variation, to run only if Ali wants it.

## Addendum 57: landmark distances, same word against different word, and Ali's judgement of five words (6 Dec 2026, 21:57 PKT; unplanned, written after the numbers)

**Why.** Ali, 6 Dec: "a word that is signed the same by two different signers -- how much does it normally
differ in landmarks vs one signed by HFAD -- by that we can get confirmation". Script
`scripts/analysis/psl_same_sign_distances.py` (no training; the distance of Addendum 55), numbers in
`results/analysis_same_sign/distances.json`.

**Method.** For every question clip: the distance to the same word signed by the other side, and to 8 other
words drawn at random. Reported: the median distances, and **how often the same word is closer than a different
word** (50 % = no better than chance). Part 1: the 375 dictionary-only words. Part 2, the control: the 45 words
that 8 or more people of the 34-signer set signed and HFAD also has (42 of them have a dictionary clip); 6
people of the 34-signer set per word (14 people in all, `Person_014` left out).

**Numbers (VERIFIED from the script's output).**

| pair | words | same word (median) | different word (median) | same closer than a different word |
|---|---|---|---|---|
| inside the 34-signer set (one person against the others) | 45 | 0.202 | 0.380 | **97.2 %** |
| inside HFAD: `person205`-`person255` / `hfad_m1`-`person255` / `hfad_m1`-`person205` | 375 | 0.240 / 0.322 / 0.358 | 0.416 / 0.469 / 0.476 | **97.5 / 95.4 / 87.1 %** |
| HFAD to dictionary (`hfad_m1` / `person205` / `person255`) | 375 | 0.319 | 0.386 | **71.0 %** (65.5 / 72.3 / 75.9) |
| HFAD to dictionary | 42 | 0.309 | 0.370 | 70.6 % |
| 34-signer set to dictionary | 42 | 0.345 | 0.399 | 65.6 % |
| 34-signer set to HFAD (`hfad_m1` / `person205` / `person255`) | 45 | 0.421 / 0.258 / 0.347 | 0.476 / 0.350 / 0.421 | 71.0 / 75.2 / 72.7 % |
| HFAD to one person of the 34-signer set | 45 | 0.336 | 0.411 | 70.5 % |

Arms only, in shoulder widths (mean distance of wrists and elbows after time-warping): inside HFAD
(`person205`-`person255`) same word 0.223 against different word 0.380; HFAD to dictionary 0.359 against 0.423.
The script's "line" (one cut-off value for all pairs) is not used: the level of the different-word distance
changes from pair to pair.

**Reading.**

- **Inside a data set** two people's clips of the same word are closer than a different word in 87 to 98 of 100
  cases. **Across any two data sets** it is 66 to 75 of 100, whichever two: dictionary, HFAD or the 34-signer
  set. The dictionary is not special, and the rare words (71.0 %) behave like the common ones (70.6 %).
- So each data set has its own way for many words. This measure cannot tell a different sign from a different
  recording style.
- **Ali (a signer; 6 Dec) on the five words I asked about:** sports different; shadow different; rain two
  hands in the dictionary, one hand in HFAD; decent different, both correct; sin different, though close.
  "They are different variations of same signs." These five were picked because they looked different to me,
  so they are not a random sample: VERIFIED for these five, not a rate.
- Together with X.2 (Addendum 53: a new PakSign person is read 87.02 % among 6,420 answers on words that four
  other PakSign people taught, and 4.22 % on PakSign words nobody of that set taught): the model reads a
  community's sign once a few people of that community have shown it, and does not guess a variant it has
  never seen.

**What follows (a proposal, nothing run).** Treat a word as having several signs: the variant of each
community is taught by a few of its signers and all variants map to the same word. For the classroom app that
means recordings from the target school; the dictionary alone gives the dictionary's variant.

## Addendum 58: stage Y2.2 repeated on a second machine, same result (7 Dec 2026, 00:14 PKT)

**What.** The copy of Y2.2 (2 runs on the 6,420-word model, three HFAD signers held out) queued on `wania1`
on 6 Dec ran at last: started 23:23, `COMPLETE` 00:13 on 7 Dec, 0.82 h, torch 2.11.0+cu130, 2 GPUs (the first
set on `alifsayali`: the same settings, 0.87 h). Same code, same pack, same seeds. Output in
`results/kaggle_wania1_rumooz-psl-sent-y2b` (local, not in git). Compared with
`scripts/analysis/psl_sent_y2_hand_check.py big <alifsayali runs> <wania1 runs>`. VERIFIED from both run folders.

| one-signer words, 1,218 clips, 375 words, 3 held-out HFAD signers | first machine | second machine |
|---|---|---|
| base `X1_p0_HFAD3_27658` (no made-up signers) | 56 = 4.60 % | the same model |
| `path` | 39 = 3.20 % | 37 = 3.04 % |
| `noise` | 36 = 2.96 % | 38 = 3.12 % |

| other tests, second machine (first machine in brackets) | `path` | `noise` |
|---|---|---|
| 34-signer test, 8 unseen people, 853 clips (base 92.15 %) | 91.91 % (91.91) | 91.32 % (91.44) |
| test 5, 300 dictionary words (base 97.33 %) | 97.33 % (96.67) | 95.33 % (95.67) |
| WLPSL, 208 clips (base 16.35 %) | 19.23 % (19.71) | 14.42 % (14.42) |
| PakSign, 1,081 clips (base 7.59 %) | 9.25 % (8.42) | 8.70 % (8.05) |

**Reading.** The two machines agree within 2 clips of 1,218. The result of Addendum 52 stands: made-up signers do
not help a new person on dictionary-only words in the big model (about 3 in 100 against 4.6 in 100 without them).
Nothing in Addendum 52 changes.

**Still running:** the 36-run GPU copy of Y2.1 on `wania1` (`rumooz-psl-sent-y2a`) left the queue and is
`RUNNING` at 00:14; by Addendum 53 the no-GPU set is the one that counts, so its result is a check only.

## Addendum 59: stage Y2.1 repeated on a GPU machine, a check of the no-GPU set (7 Dec 2026, 00:33 PKT)

**What.** The 36-run GPU copy of Y2.1 queued on `wania1` on 6 Dec at 10:29 ran at last: started 23:23,
`COMPLETE` 00:29 on 7 Dec, 1.09 h, torch 2.11.0+cu130, 2 GPUs, 36 runs finished. Output in
`results/kaggle_wania1_rumooz-psl-sent-y2a` (14 MB, local, not in git). By Addendum 53 the no-GPU set
(`results/psl_sent_y2a_cpu`, Addendum 56) is the set that counts; this one is a check only. Compared with
`scripts/analysis/psl_sent_y2_hand_check.py y21 <no-GPU set> <wania1 GPU runs>`. VERIFIED from both folders.

Poor words (one training signer), 8 unseen people, 81 answers, mean of 6 runs; round 1: base 61.22, `path` 68.80,
`real2` 77.86.

| version | no-GPU set (counts) | GPU copy (check) | GPU copy minus round 1's `path` |
|---|---|---|---|
| `path_s05` | 66.17 | 64.65 | -4.14 |
| `path_s20` | 68.06 | 67.10 | -1.70 |
| `path_q25` | 67.77 | 67.54 | -1.26 |
| `path_q75` | 70.41 | 69.70 | +0.90 |
| `mix` | 69.08 | 68.94 | +0.15 |
| `path_noise` | 68.17 | 69.54 | +0.74 |

**Reading.** The two sets differ by 0.1 to 1.5 points per version. The same on both: all six versions help
(GPU copy +3.4 to +8.5 over the base), none beats round 1's `path` by 3, `path_q75` is the highest. One
difference: `path_s05` (the smallest made-up share) is 2.6 below `path` in the set that counts and 4.1 below in
the check, so on the check it is worse than `path` by more than 3. Rich words: +0.06 to -1.07 against the base
(no fall of 3). Nothing in Addendum 56 changes. No job of stage Y2 is left in any queue.

## Addendum 60: "one word, several labels" checked; no retraining, the labels are joined when the answer is shown (7 Dec 2026, 01:50 PKT)

**Why.** After Ali's laptop trial (log sections 103, 104) Claude proposed to retrain the 6,420-word model with
the labels of one word joined (`papa` / `father`, and the 15 source-marked words of the 34-signer test), and Ali
said "Yes, start". Before any run the labels were counted. **No run was made**: the count shows a retraining
would change one pair of labels.

**Counted (VERIFIED from `configs/psl_sent/d_vocab.json`, `d_words.csv` and the decoded rows of
`X1_p0_ALL_27658`):**
- 6,420 labels. 20 carry a source mark: 14 `w34:` and 6 `cslr:`. 75 carry a `[category]` mark, in 36 groups of
  one spelling. Those are the dictionary's own different meanings (cricket the insect / the game, turkey the
  bird / the country, noon the letter / the time) and are not one word.
- The 14 `w34:` labels: 9 have no dictionary entry at all (bad, believe, closed, he, open, orange, say, she,
  small), so there is nothing to join them with; 5 have two or more dictionary entries with different meanings
  (grandfather, grandmother, i, old, right), so a signer must say which entry is the same word. (Claude's "15
  other words are split the same way" to Ali was wrong.)
- Confirmed by a signer as one sign: `papa` = `father` (Ali, 6 Dec). Nothing else.
- Cost of the split labels in the tests of `X1_p0_ALL_27658`: 34-signer test 74 wrong of 853, none of them an
  answer with another label of the same spelling, none a `father` / `papa` mix-up; test 5: 9 wrong of 300, none
  either (two are near names: `gulshan e iqbal` read as `gulishan e iqbal`, `phuleli` as `phuleli canal`).

**What was done instead (laptop test only; no model, pack or frozen file changed).**
- `configs/demo/same_sign.json`: groups of labels a signer confirmed as one sign (now: father + papa).
  `scripts/demo/word_predictor.py --groups` adds their shares and shows one name; the raw answers stay in
  `top_raw`.
- `scripts/demo/webcam_word_test.py`: a first answer under 40 % of the share is shown as "NOT SURE (best
  guesses: ...)" and counted as not right when a target word is set.
- `scripts/demo/rescore_live_log.py` answers the saved points of a live session again. On Ali's session of
  6 Dec (100 tries; the re-made answers equal the log's): his 48 right tries stay right, share of the first
  answer median 87 %; at 40 % an answer is shown in 45 of 48 (at 50 %: 42); of his 23 boundary tries 11 become
  "not sure" (at 50 %: 17); of the 29 tries that were not signs 18 (at 50 %: 19). The 40 % was chosen on this
  one session of one person; it is a display setting, not a test result.
- Checked on video files: HFAD `brother` reads brother 96 %; HFAD `apple` (read wrong before) now shows NOT SURE.

**Open for a signer (not blocking):** which dictionary entry the 34-signer set's grandfather, grandmother, i,
old and right are.

## Addendum 61: plan of a matching test, "find the nearest dictionary video" with models we already have (7 Dec 2026, 07:24 PKT; written before the script exists and before any number)

**Why.** Ali, 7 Dec: "is there any way better than using mediapipe and points ... some documented better way that we
could give a shot on?" What the papers say is in log section 109. One documented idea fits our open limit (words
that only the dictionary signer shows: 56 of 1,218 = 4.60 % for three new people, Addendum 47): Vandendriessche
et al. 2025 (arXiv 2502.20171) train a points model on many signers of another sign language, freeze it, and
find the **nearest dictionary video** of a new clip instead of asking a trained output layer (10,235 Flemish
signs, one video each: 37.4 % right first; their questions were signed to copy the dictionary's sign). Ali said
"go ahead" to a first try with the models we have. No training, no download, no GPU.

**What is compared.** A clip is turned into one vector by a frozen encoder; the answer is the word of the most
alike dictionary clip (cosine; a word with several dictionary clips counts with its best one).
- **Encoders (frozen, files as they are):** E1 = `P0_pre` (trained on 250 ASL and 262 ISL single signs only;
  it never saw a PSL clip). E2 = `X1_p0_ALL_27658` (the demo model). E2 trained on the HFAD clips, so **E2 is
  not used for HFAD questions**; it is used on PakSign and WLPSL only, which it never trained on.
- **The dictionary side:** the dictionary clips that `X1_p0_HFAD3` trained on (stage D's guard unchanged; the
  kept-out second repetitions of test 5 are not in it).
- **Questions:** Q1 = the 1,218 HFAD clips of the 375 dictionary-only words (the clips of Addendum 47's
  number). Side sets: PakSign (1,081 clips) and WLPSL (208 clips), the lists of stage X.1.
- **Vector of a clip:** the encoder's outputs of the whole clip, averaged over the steps inside the sign range
  (`y_data.sign_range`) = **the main version**. Also reported, not read by the rule: averaged over the whole
  clip; and each of the two with the mirrored question tried too (the better of the two counts).

**Read (fixed now).**
- **Main number:** E1, main version, Q1, right word first among all words that have a dictionary clip, against
  the trained model's 56 of 1,218 on the same clips: 3 points or more up = matching helps; 3 or more down =
  worse; between = no difference.
- **Control, to tell "the method" from "another variant of the sign":** E1 on the items of Addendum 55 (one
  clip per HFAD signer per word, 375 answers): HFAD to dictionary and HFAD to another HFAD signer, beside the
  plain landmark distance there (6.4 % and 38.4 % right first; 16.4 % and 61.2 % in the first five).
- **Side sets:** E1 and E2 against the trained model `X1_p0_ALL_27658` on the same clips (PakSign 84 of 1,081,
  WLPSL 56 of 208), also split into words whose only teacher was the dictionary signer and the other words
  (for the other words the trained model had more teachers than the dictionary; matching sees the dictionary
  only). Reported, not read by the rule.

**Limits, known before the run.** E1 knows 512 signs; the paper's point is that the number of different signs
in the starting set matters most (2,731 gave 37.4 %, 292 gave 8.9 %), so a weak E1 says little about a model
trained on ASL Citizen. The HFAD signers often sign another variant than the dictionary (Addenda 55, 57), which
no matching repairs. One clip set, three HFAD people. The four versions are all shown; a version picked after
seeing the numbers is not a result. Another scored look at PakSign and WLPSL test clips (private, nothing
trained on them).

**Files.** `scripts/analysis/psl_match_test.py`; numbers to `results/analysis_match/match.json`; rows per clip
local only.

---

## Addendum 62: the matching test's result; an enrolment test and the ASL Citizen points planned (7 Dec 2026, 13:51 PKT; the two plans are written before their scripts run)

**Ali, 7 Dec:** "ALL GO'S OK, GO AHEAD, U HAVE FULL AUTONOMY" (the matching test of Addendum 61 and ASL Citizen;
he read the licence terms I listed and prefers Kaggle to a laptop download).

### 1. Result of Addendum 61 (`scripts/analysis/psl_match_test.py`, `results/analysis_match/match.json`)

No training, CPU, 291 s. Dictionary side: 12,042 dictionary clips of 6,098 words (what `X1_p0_HFAD3` trained
on). An answer is one of the 6,098 words.

| Questions | Trained output layer | Matching, E1 (`P0_pre`, never saw PSL), main version |
|---|---|---|
| **Q1: 1,218 HFAD clips, 375 dictionary-only words, 3 held-out people** | 56 right first (4.60 %), 118 in the first five (9.69 %) | **42 right first (3.45 %)**, 105 in the first five (8.62 %) |
| PakSign, 1,081 clips, 44 words, 5 people | 84 (7.77 %) | 29 (2.68 %) |
| the same, words with one training person (589 clips) | 18 | 27 |
| the same, words with more training people (492 clips) | 66 | 2 |
| WLPSL, 208 clips, 26 words | 56 (26.92 %) | 37 (17.79 %) |
| the same, words with one training person (136 clips) | 26 | 29 |
| the same, words with more training people (72 clips) | 30 | 8 |

(Trained model: `X1_p0_HFAD3_27658` for Q1, `X1_p0_ALL_27658` for the side sets. 48 PakSign clips and 24 WLPSL
clips are of words without a dictionary clip: matching cannot answer them and they count as wrong.)

**Reading by the rule fixed in Addendum 61:** 3.45 % against 4.60 % = -1.15 points: **no difference.** Matching
with models we have does not read dictionary-only words better than the trained model.

**The other versions (shown, not read):** whole clip 34; with the mirrored question 42; whole + mirror 35.
Added in the script before the first run, not in Addendum 61: the mean dictionary vector taken away before the
cosine ("centred"): 45; with mirror 42. No version is better than the trained model's 56.

**E2 (`X1_p0_ALL`, the demo model's encoder) is the worse matcher:** PakSign 12 of 1,081, WLPSL 33 of 208
(main version). The encoder that was trained on to classify 6,420 PSL words gives vectors that match worse
than the encoder that only ever saw ASL and ISL.

**Control, the items of Addendum 55 (one clip per HFAD signer per word, 375 answers), E1, main version:**

| | plain landmark distance (Addendum 55) | E1 vectors | E1, centred |
|---|---|---|---|
| HFAD clip to the dictionary's clip | 6.4 % (first five 16.4 %) | 12.44 % (26.76 %) | 11.82 % (26.84 %) |
| HFAD clip to another HFAD signer's clip | 38.4 % (61.2 %) | 43.87 % (69.69 %) | 48.04 % (76.31 %) |

**What this says.**
1. A frozen encoder that never saw a PSL clip, with no training at all on our data, reads the dictionary-only
   words about as well as the model trained for 27,658 steps on the dictionary clips (42 against 56 of 1,218),
   and better than it on the one-person words of PakSign and WLPSL (27 against 18; 29 against 26). The trained
   output layer adds little for words that one person showed.
2. The encoder's vectors are a better measure than the plain landmark distance: about twice as often right
   against the dictionary (12.4 % against 6.4 %).
3. **The example matters more than the method.** The same clip finds the same word 44 to 48 times in 100 when
   the one example is from another HFAD signer, and 12 times in 100 when the one example is the dictionary's
   (the same finding as Addenda 55 and 57: the dictionary often shows another variant). A matcher is only as
   good as the example it is given.

**Limits.** One clip set, three HFAD people. E1 knows 512 signs; the paper behind the idea got 8.9 % with 292
starting signs and 37.4 % with 2,731 (Addendum 61), so this says little about a bigger starting set. Side
sets: a scored look at PakSign and WLPSL test clips (private; nothing trained on them; rows per clip are
local only).

### 2. Plan: an enrolment test (the same script, option `--enrol`; fixed before it runs)

**Question.** If one person adds ONE example clip of a word (a teacher at the kiosk), how well is ANOTHER
person read on that word, with no training? (Bilge et al. 2024: 1 to 5 examples gave 10 to 16 points, among 20
answers; survey section 9.1.)

- Encoder E1, frozen. Questions: the Q1 clips of HFAD signer A (1,218 clips over the three signers).
- Examples: the 12,042 dictionary clips of all 6,098 words, **plus** the Q1 clips of one other HFAD signer B
  ("one teacher"; 6 ordered pairs A, B; every question is scored twice, 2,436 answers), or of both other
  signers ("two teachers", 1,218 answers). The answer is one of the 6,098 words.
- Versions: the main version of Addendum 61 ("sign"); "sign, centred" is shown beside it.
- **Read (fixed now):** one teacher, main version, against matching with the dictionary alone (42 of 1,218 =
  3.45 %): 3 points or more up = an added example helps.
- Known before the run: the control above (44 % among 375 answers) makes a clear gain likely; the new number is
  the one among all 6,098 words with the dictionary clips left in. The three HFAD people may have learnt the
  signs from the same source, so "another person" here is not "any person". Nothing is trained.

### 3. ASL Citizen points (data step only; no training is planned here)

- **What.** ASL Citizen (Microsoft; 83,399 videos of 2,731 ASL signs by 52 signers (the paper's counts; the signers are counted again from the split files), with train / validation / test
  lists by signer). Licence: Microsoft Research licence terms, research use only, no sharing of the data or of
  changed copies, personal data deleted when the research ends; accepted by use. Ali's OK: 7 Dec 2026.
- **Why.** The matching paper's result depends on the number of different signs the encoder was trained on.
  Ours saw 512 (250 ASL + 262 ISL). ASL Citizen has 2,731 signs with many signers each.
- **How.** One zip of 45,924,134,223 bytes on Microsoft's server; the server offers range requests, so the zip
  is never stored: its directory is read (10.7 MB; checked on the laptop: 83,399 mp4, three split files,
  `use.txt`), then five private Kaggle CPU kernels (`rumooz-aslc-extract-s0` to `s4`, account `alifsayali`
  only) each fetch their fifth of the videos a batch at a time, run the team's common extractor (the same
  model file, mediapipe 1.2.3, opencv 4.11.0.86), keep 75 body and hand points (x, y, float16), pose
  visibility and time stamps, and delete the videos. Driver: `scripts/psl_sent/aslc_extract_driver.py`; a
  trial of 40 videos runs first. Nothing of ASL Citizen goes into git, to teammates or to the second account.
- **After it.** The points become a pack like the INCLUDE pack of stage P. What is trained on it (a bigger
  starting model; the matching test again with it) gets its own addendum before any run.

---

## Addendum 63: the enrolment test's result; stage Z planned, a starting model from ASL Citizen (7 Dec 2026, 13:58 PKT; stage Z is written before its data exists; NOT frozen)

### 1. Result of the enrolment test (Addendum 62, part 2; `psl_match_test.py --enrol`, `results/analysis_match/match_enrol.json`)

Encoder E1 (`P0_pre`, frozen, never saw PSL). Questions: the 1,218 HFAD clips of the 375 dictionary-only words.
An answer is one of 6,098 words. `match.json` of the first run came out identical in this second run.

| Examples the matcher has | right first | in the first five |
|---|---|---|
| the dictionary's clips alone | 42 of 1,218 = 3.45 % | 8.62 % |
| + ONE clip per word from one other HFAD person ("one teacher") | 322 of 2,436 = **13.22 %** | 25.57 % |
| + one clip per word from both other HFAD people ("two teachers") | 244 of 1,218 = **20.03 %** | 36.54 % |

**Reading by the rule fixed in Addendum 62:** 13.22 % against 3.45 % = +9.77 points: **an added example helps.**
Shown beside it (not read): "centred" gives 16.87 % with one teacher and 24.88 % with two (first five 35.06 %
and 48.69 %). The six question / teacher pairs range from 24 to 85 of 406 (main version).

**The same clips with the same two people TRAINED into the model** (counted now from the saved answers of
`X1_p0_hfad_m1`, `X1_p0_person205`, `X1_p0_person255`, stage X.1: each holds one HFAD person out and trains on
the dictionary and the two others): 296 + 131 + 132 = **559 of 1,218 = 45.9 %** right first, 854 = 70.1 % in the
first five.

**What this says.**
1. One example clip from one other person lifts a dictionary-only word from 3 to 13 in 100, two people to 20,
   with no training at all. So "a teacher adds a clip and the word works at once" is real, but weak with the
   encoder we have.
2. **Training on the same clips is far better than matching with this encoder: 46 against 20 in 100.** A
   46-minute GPU run beats instant matching by 26 points. Matching does not replace training here.
3. Both numbers say the same thing as Addenda 55, 57 and 62: the gain comes from examples by people recorded
   like the new person, not from the method.

**Limits.** Three HFAD people who may have learnt from the same source; one clip per word and person; the
"teacher" clips are HFAD clips, not kiosk recordings; E1 knows 512 signs. The trained 45.9 % is one seed per
held-out person.

### 2. Stage Z: a starting model from ASL Citizen (plan; data step of Addendum 62 is running)

**Question.** Does a starting model that saw 2,731 ASL signs by many signers (instead of 250 ASL + 262 ISL)
(a) make a better matcher and (b) make a better start for our PSL word model?

**Z.0 Data.** The points of Addendum 62, part 3, packed in the format of every pack of this model
(`b_packing.resample_raw_25`, whole clips, 25 a second, 49 points): `psl_sent_z_aslc_v1.npz`, key
`aslc/<participant>/<video>`, signer = participant, sign = `aslc:<Gloss>`, flags with the official list.
Counted from the split files (7 Dec): train 40,154 clips / 35 signers, validation 10,304 / 6, test 32,941 / 11;
83,399 clips, 2,731 glosses, 52 signers, no signer in two lists. Clips the extractor fails on are listed and
left out. The pack is built on Kaggle from the ten kernels' outputs (never in git; `rumooz_ml/psl_sent/z_data.py`).

**Z.1 Two starting models** (the stage-D model, 6 layers, width 256, as `P0_pre`; training exactly as
`P0_pre`: 27,658 steps, batch 32, seed 0, whole clips, the same variation):
- `Z0a`: outputs = the 2,731 ASL Citizen signs; trained on the official train + validation clips (41 signers).
- `Z0b`: the same plus stage P's GISLR and INCLUDE training clips; outputs 2,731 + 512.
- Held out and read after training only: ASL Citizen's official test list (11 unseen signers; `Z0b` also
  stage P's held-out clips). **This check is not a PSL result.** It shows whether the points and the training
  work: the ASL Citizen paper's video baseline (I3D) has 63.1 % right first on that list.

**Z.2 Reads (fixed now; every number is top-1; "3 points" as in every stage).**
1. **Matcher** (`psl_match_test.py --enrol` with the new encoder, nothing trained): `Z0a`, main version, one
   teacher, against E1's 13.22 %: 3 points or more up = the bigger starting set makes a better matcher.
   Reported beside it: the dictionary alone (E1 3.45 %; trained model 4.60 %), two teachers (E1 20.03 %), the
   control among 375 answers (E1 12.44 % and 43.87 %), `Z0b`, PakSign and WLPSL.
2. **Start for the PSL word model** (`x_train_run.py --part x1 --arm p0 --held-out HFAD3 --p0-model <Z0a>
   --any-init-model`, the frozen stage-X code and data unchanged; only the starting encoder differs; run
   `X1_z0a_HFAD3_27658`) against `X1_p0_HFAD3_27658` on its own tests: HFAD people on words that 8 or more
   other people signed (53 of 165 = 32.1 %), on dictionary-only words (56 of 1,218 = 4.6 %), W34's 8 unseen
   people (786 of 853 = 92.2 %), PakSign (82 of 1,081), WLPSL (34 of 208). 3 points or more up on a line =
   helps there; W34 must not fall by 3.
3. Only if read 2 shows a gain: `X1_z0a_ALL_27658` (all signers in training, model saved) as a candidate for
   the demo model, against `X1_p0_ALL_27658` (W34 779 of 853, PakSign 84 of 1,081, WLPSL 56 of 208).

**Known before any number.** ASL is another language: stage P's start (512 signs) gave +22.7 points on words
with 2 to 3 training people and nothing on dictionary-only words. A start model changes how well signs are
told apart; it cannot change which variant the dictionary shows. One seed per run. `--any-init-model` is the
frozen code's own switch for another starting file; its SHA-256 goes into the run's inputs. Models trained on
ASL Citizen are research-only (its licence) and stay private.

**Cost.** Kaggle CPU for the points (ten sessions of about 9 hours); GPU: two starting models of about half
an hour and one or two stage-X runs of about 46 minutes (22 GPU hours are left this week).

---

## Addendum 64: stage Z built and rehearsed; the points are being made; one GPU session for all runs (7 Dec 2026, 14:15 PKT; no stage-Z number exists)

**The points (Addendum 62, part 3), measured.**
- Trial kernel `rumooz-aslc-extract-smoke`: 40 of 40 videos, pictures of five clips looked at (points only):
  shoulders and head always there, hands appear while the sign is made, arms often outside the picture at rest.
  Videos are 640x480 or 960x540, about 30 a second.
- The split files, counted: train 40,154 clips / 35 signers, validation 10,304 / 6, test 32,941 / 11; 83,399
  clips, 2,731 glosses, 52 signers; no signer in two lists.
- Ten parts of 8,339 or 8,340 videos (21 batches of 400). Parts 0 to 4 were pushed at 13:54. First full batch of
  part 0: 400 of 400 videos, 32,987 frames, 19.2 minutes = **2.88 s per video**, so about 6.7 hours per part and
  about 13.5 hours for both rounds (the trial's 4.07 s was with batches of 20).
- `D:\tools\rumooz_night\aslc_queue.sh` keeps five kernels busy and fetches every finished part to
  `data/raw/asl_citizen/points/` (git-ignored). `aslc_after.sh` then checks that every part has its 21 batch
  files and builds the pack with the private CPU kernel `rumooz-psl-sent-z-pack`. **The GPU session is not
  started by a script:** the pack's manifest is read first.

**Code (all rehearsed on the laptop with the 40 trial clips, from the unpacked archive):**
`rumooz_ml/psl_sent/z_data.py`, `scripts/psl_sent/z_pack_aslc.py` (pack + `z_outputs.json`),
`z_train_run.py` (arms a and b), `z_code_archive.py` (private data set `alifsayali/rumooz-psl-sent-z-data`),
`z_kaggle_driver.py` (stages pack / rehearsal / train). A stage-X run started from a stage-Z model with the
frozen `x_train_run.py` and `--any-init-model`: runs, and writes the starting file's SHA-256 into `inputs.json`.
`psl_match_test.py` takes further encoders with `--enc NAME=model.pt`; the default run still gives
`match.json` and `match_enrol.json` byte for byte.

**One change to Addendum 63, made before any number: the GPU session runs all four stage-X runs.** A GPU
session can wait an hour or more in Kaggle's queue, so `rumooz-psl-sent-z` trains `Z0a` and `Z0b` side by side
and then `X1_z0a_HFAD3`, `X1_z0b_HFAD3`, `X1_z0a_ALL`, `X1_z0b_ALL` (27,658 steps each, two at a time; about
2.3 hours in all). **What counts is unchanged:** read 2 is `X1_z0a_HFAD3` against `X1_p0_HFAD3`; the `ALL` runs
are a candidate for the demo model only if read 2 shows a gain; the `Z0b` runs are shown beside them.

**Not in git:** the split files, `z_outputs.json` (the 2,731 gloss names), the points, the pack, every model
trained on ASL Citizen. In git: code and counts only.

---

## Addendum 65: stage Z result: a bigger ASL starting model does not help the PSL word model (8 Dec 2026, 09:45 PKT)

Every number below is VERIFIED from the files named; top-1 unless said; one seed per run.

**The points and the pack.** Ten kernels `rumooz-aslc-extract-s0` to `s9`, 7 Dec 13:54 to 8 Dec 06:19 (4.6 to
8.3 hours a part): **83,399 of 83,399 videos, none failed**, 6,901,733 frames. Pack `psl_sent_z_aslc_v1.npz`
(kernel `rumooz-psl-sent-z-pack`, 5 minutes; SHA-256 `5f745b206a40…`): 83,399 clips, 2,731 signs, train 40,154 /
35 signers, validation 10,304 / 6, test 32,941 / 11; no video without points; 5,822,863 frames at 25 a second
(median 64 a clip); 13 to 28 training clips a sign (median 18); a left hand in 28.9 % of frames, a right hand in
35.6 %; 120 clips without any hand frame; 11 clips under 6 frames. Looked at (eight clips drawn as stick figures,
points only): head, shoulders and hands right. **The videos are cropped tight:** in one batch of 400 videos the
elbow is inside the picture in 57 % of the frames that have a hand (wrist 98 %), so by the plan's missing rule
the elbows are often missing while the sign is made.

**The GPU session** `rumooz-psl-sent-z` (after a no-GPU rehearsal `rumooz-psl-sent-z-rehearsal`, 8 minutes, all
steps passed): queued 06:45, ran 07:17 to 09:35, 2.27 hours, six runs, every exit code 0.

**Z.1 check of the starting models (ASL Citizen's own test list, 11 unseen signers, 2,731 signs; NOT a PSL
result).** `Z0a` 20,522 of 32,941 = **62.3 %** (first five 86.6 %); the paper's video baseline has 63.1 %. `Z0b`
19,246 = 58.4 % (first five 84.4 %); on stage P's held-out clips GISLR 2,733 of 10,339 = 26.4 %, INCLUDE 720 of
816 = 88.2 %. So the points and the training work.

**Read 2 (the one that decides): `X1_z0a_HFAD3_27658` against `X1_p0_HFAD3_27658`, same clips, among 6,420
outputs** (`scripts/analysis/psl_z_score.py` -> `results/psl_sent/stage_z/z_scores.json`; the base run's numbers
are reproduced exactly):

| test | clips | start `P0_pre` (512 signs) | start `Z0a` (2,731) | points | start `Z0b` |
|---|---|---|---|---|---|
| HFAD people, words 8 or more other people signed | 165 | 53 = 32.1 % | 52 = 31.5 % | -0.6 | 50 = 30.3 % |
| HFAD people, dictionary-only words | 1,218 | 56 = 4.6 % | 37 = 3.0 % | -1.6 | 33 = 2.7 % |
| W34, 8 unseen people | 853 | 786 = 92.2 % | 763 = 89.5 % | -2.7 | 761 = 89.2 % |
| PakSign | 1,081 | 82 = 7.6 % | 51 = 4.7 % | -2.9 | 62 = 5.7 % |
| WLPSL | 208 | 34 = 16.3 % | 28 = 13.5 % | -2.9 | 21 = 10.1 % |

**Reading by the rule of Addendum 63: no line is 3 points up; "no difference" on every line, W34 did not fall by
3.** Named beside it: every line is lower, not one is higher, with both new starts.

**Read 3 is not opened** (it needed a gain in read 2). The `ALL` runs were trained in the same session and are
shown only as a description: `X1_z0a_ALL` W34 759 of 853 (base 779), PakSign 45 of 1,081 (84), WLPSL 50 of 208
(56); `X1_z0b_ALL` 752, 55, 30. **The demo model stays `X1_p0_ALL_27658`.**

**Read 1 (matcher, nothing trained; `psl_match_test.py --enrol --enc …` -> `results/analysis_match/match_z.json`,
`match_z_enrol_E3_Z0a.json`, `match_z_enrol_E4_Z0b.json`; E1's files unchanged). 1,218 clips, 375 dictionary-only
words, 3 HFAD people, answers among 6,098 words:**

| what the matcher has | E1 `P0_pre` | `Z0a` | `Z0b` |
|---|---|---|---|
| dictionary alone | 42 = 3.45 % | 16 = 1.31 % | 33 = 2.71 % |
| + one teacher (2,436 questions) | 322 = 13.22 % | 239 = 9.81 % | 464 = 19.05 % |
| + two teachers | 244 = 20.03 % | 220 = 18.06 % | 353 = 28.98 % |
| two teachers, centred | 303 = 24.88 % | 240 = 19.70 % | 413 = 33.91 % (first five 56.2 %) |
| PakSign, dictionary alone (1,081) | 29 | 0 | 19 |
| WLPSL, dictionary alone (208) | 37 | 0 | 23 |

**Reading by the rule: `Z0a` with one teacher is 9.81 % against 13.22 % = -3.4 points: the bigger ASL set alone
makes a worse matcher.** Beside it: `Z0b` (ASL Citizen + GISLR + INCLUDE) is +5.8 with one teacher and +9.0 with
two. That gain is not even: it is between person205 and person255 (136 and 163 of 406 against E1's 24 and 70);
with hfad_m1 as question or teacher `Z0b` is at or below E1 (30, 32, 52, 51 against 85, 38, 60, 45). Training
on the two teachers stays far ahead (559 of 1,218 = 45.9 %, Addendum 63).

**What this says.**
1. More ASL signs in the starting model (2,731 against 512) do not carry over to PSL words, on any test.
2. `Z0a` alone is a poor encoder for clips recorded another way (PakSign 0, WLPSL 0, hfad_m1 as teacher 2 or 3 of
   406). A possible reason is the tight crop of ASL Citizen (elbows mostly outside the picture); **not tested.**
3. The limit stays where Addenda 47 and 63 put it: for a word only the dictionary signer shows, a new person is
   right about 3 to 5 times in 100 whatever the start, and examples from people recorded like the new person
   are what move the number (20 to 34 in 100 by matching, 46 by training).

**Not in git:** the points, the pack, `z_outputs.json`, the six run folders with the four models
(`data/raw/asl_citizen/z_runs/`, and Kaggle's private output). In git: `psl_z_score.py` and the three count files.

---

## Addendum 66: stage H plan, HFAD words from seven people and four cameras (11 Dec 2026, 01:32 PKT; written before the data is fetched and before any number)

**Why.** The maintainer of the HFAD replications wrote on 9 Dec (mail to Wania, shown by Ali on 11 Dec) that the
replications of **7 people on 4 cameras each** are public in release `v0.0.4` of
`sign-language-translator/sign-language-datasets`. Looked at on 11 Dec 01:20 (`gh release view`): 28 archives
`pk-hfad-1_<person>_<camera>.landmarks-mediapipe-v1m2p3-holistic-json.zip`, persons 101, 151, 203, 205, 206, 253,
255; cameras front, front-low, and a left and a right one (one of them "-high"). We hold two of them (person205
front, person255 front). **The other 26 are new: 11.37 GB** (uploaded 9 Dec). His notes: person206 has about 350
of the 788 entries; some files show a very high frame rate (repeated frames in the source video; every frame has
a time stamp); frames with motion blur on the hands have no hand points (his confidence cut-off 0.5).
Points only, no video. Made with the extractor every clip of ours uses (Section 1).
Ali, 11 Dec about 01:25: "ok go for itt!!!" to the plan below (fetch on Kaggle, three runs, compare, report).

**What stands (Addenda 33, 47, 65 and a count of 9 Dec from the stage W answers, not yet in an addendum).** A
word that only the dictionary signer shows is read for a new person 56 times in 1,218 (4.6 %,
`X1_p0_HFAD3_27658`). In the 34-signer set a word is read for a new person at 74 % with one training person, 83 %
with two, 86 % with three or four, 90 % with five to eight; more clips of the SAME person add little (one person
with about 2 clips 73.5 %, with about 15 clips 76.2 %). So the question of stage H: **do five more HFAD people
lift the HFAD words for the three HFAD people the model never saw?**

### H.1 The points
- **Fetched on Kaggle** (private kernel of `alifsayali`, internet on, no GPU), archive by archive from the
  release; an archive is deleted when its points are made. Nothing is unpacked to disk.
- **The same steps as person205 and person255 went through,** in memory, per entry:
  1. the entry's frames -> 75 body and hand points (x, y, z), pose visibility, time stamps
     (`scripts/hfad_rep_to_npz.py`'s reading; stored precision float16 as there);
  2. **new, for his note on frame rates:** a frame whose time stamp is not later than the frame before is
     dropped; and in a clip faster than 35 frames a second a frame whose 75 points are exactly those of the
     frame before is dropped. Counted per clip. (The two archives we hold are run through the same steps as a
     check, see below.)
  3. the pose-glitch repair of `scripts/rep12_fix_glitches.py` (its rule and its 15-frame limit, unchanged);
  4. the cut rule `psl_data_common.segment_sign` (start and end of the signing part);
  5. `b_packing.resample_raw_25` (missing rule, 25 a second by the time stamps, the 49 points) and the pack
     writer of every other pack.
- **Pack** `psl_sent_h_points_v1.npz`: key `h/<person>_<camera>/pk-hfad-1_<gloss>`, signer = the person, source
  `hfad_rep`, group `hfad:<gloss>`. Every entry of the 26 new archives is packed (the 13 sentence entries too;
  they are never trained here).
- **Check of the chain:** person205 front and person255 front are fetched too and run through the same steps;
  the result is compared, clip by clip, with their clips in the frozen stage-B pack (frames, cut points, every
  number). They are NOT written to the new pack. The count of clips that are identical is reported; a clip that
  differs is listed with the reason found.
- **Looked at before training:** counts per person, camera and word; frame rates and dropped frames; hands found;
  repaired and unrepaired glitch runs; some clips of every camera drawn as stick figures (points only).
- **A person or camera is left out before training only for a reason seen in the points** (for example the
  points are not on the body, or the hands are almost never found), written down with the numbers before any
  training result exists.

### H.2 The runs (the frozen stage-X word model; only the training clips grow)
The model, its 6,420 outputs, the start (`P0_pre`), 27,658 steps, batch 32, the examples (`KComposer`: a word
drawn evenly over the words with a clip, then one of its clips), the seed and every test set are those of
`X1_p0_HFAD3_27658` / `X1_p0_ALL_27658`. `scripts/psl_sent/h_train_run.py` calls `x_train_run.run` unchanged and
only adds clips of the new pack to the training clips of the run:
- **A clip of the new pack is a training clip** when its entry is a single sign that the stage-X run already
  trains or tests as an HFAD word (the gloss's token is taken from the HFAD clips of the stage-B pack), and its
  person is not held out.
- **Held out (`HFAD3`):** `hfad_m1`, person205 and person255, as before: every clip of person205 and person255
  from ANY camera is refused by the new pack's guard. Training people from the new pack: persons 101, 151, 203,
  206, 253. Test `heldout`: the same 2,301 front clips as in `X1_p0_HFAD3_27658`.
- **Arms:** `front` = only the front camera of the new people; `all4` = their four cameras.
- **Four runs in one GPU session** (two at a time): `H1_front_HFAD3`, `H1_all4_HFAD3`, then `H1_front_ALL` and
  `H1_all4_ALL` (nobody held out: all seven people of the new pack with the arm's cameras, model saved). Ali was
  told three runs; both `ALL` runs cost the same session time as one, so the arm need not be chosen mid-session.
- PakSign is not trained on (Ali's rule of 4 Dec). No sentence clip is trained on.

### H.3 How it is read (fixed now; top-1 among 6,420; same clips as the base run)
1. **Does it help?** `H1_front_HFAD3` against `X1_p0_HFAD3_27658` on the 1,218 clips of the 375 words that had
   only the dictionary signer: **3 points or more up = more HFAD people help.** Shown beside it, as a
   description: each of the three held-out people (`hfad_m1` is filmed differently and is not one of the new
   camera set-ups); the 906 clips whose word had no training clip at all (0 of 906 before); the 165 clips of the
   well-covered words; the whole 2,301; top-5.
2. **Do the other cameras add?** `H1_all4_HFAD3` against `H1_front_HFAD3` on the same 1,218 + 906 clips (the
   words that gain people): 3 points or more up = `all4` is the arm; 3 or more down = `front`; between = `front`
   (the simpler one).
3. **Nothing lost elsewhere:** the 34-signer test (853 clips, 786 right before), the dictionary signer's kept-out
   clips (300), WLPSL (208) and PakSign (1,081, not trained): a fall of 3 points or more is named.
4. **The model to show:** the `ALL` run of the arm of read 2 is the candidate; whether it replaces
   `X1_p0_ALL_27658` as the demo model is Ali's decision. No number of an `ALL` run is a result for a new person
   on the HFAD words (all seven are in its training).

### H.4 Limits (to be stated with the results)
- One seed per run. Three held-out people; two of them (person205, person255) were recorded in the same
  replication project as the five new training people, so their numbers say "a new person of this recording",
  not "any person on any camera". `hfad_m1` and the other sources (PakSign, WLPSL) are the outside view.
- Nobody has checked that the new people sign each word the same way as the held-out people (an earlier look
  found about 77 of 100 for person205 against `hfad_m1`).
- That `hfad_m1` is none of the seven replication people is taken from the earlier plans and the file names, not
  re-checked with the new people (no video of them is held).
- The frame-dropping rule of H.1 step 2 is new and was not used for the clips already in the stage-B pack; the
  check of the chain shows what it changes on the two archives we hold.

**Later, only if read 1 shows a gain:** the signer curve on these words (1, 2, 4 and all new people) and the
sentence model with words from many signers. Not part of this session.

**Not in git:** the archives (never stored), the pack and its manifest, the model files. In git: the code, this
addendum, and count files.

---

## Addendum 67: stage H, the pack is built and checked; nothing left out; code reviewed (11 Dec 2026, 01:57 PKT; before any training run of stage H)

Every number is VERIFIED from the kernel's log and `h_pack_summary.json` (kept beside the pack, not in git).

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-h-pack` version 1 (private, internet on, no GPU), 01:41 to 01:51,
9.6 minutes: all 28 archives fetched (12,537,451,278 bytes, the sizes of the release list), 1,752,625 frames read,
no entry unreadable, no entry twice, every entry's model string `MediapipeHolisticLandmarker:1.2.3`. The archives
were deleted in the session; only points left it.

**The check of the chain (H.1).** person205 front and person255 front, run through the new code: **780 of 780
clips each are identical to the frozen stage-B pack** (frames, cut points, every stored number); the other 8
entries of each are not in the stage-B pack (kinds the word table leaves out). The same result on the laptop
before the session. So the new people's clips are made exactly as the old ones were.

**The pack** `psl_sent_h_points_v1.npz` (SHA-256 `4741564b8ecf…f248`, 169,012,287 bytes): **18,820 clips, 1,359,897
frames at 25 a second.** 18,322 clips are single signs with a word: 767 entries, 721 words. Per person: 101, 151,
203 and 253 3,152 each (788 entries x 4 cameras); **person206 1,484 (371 entries x 4)**; 205 and 255 2,364 each
(their three other cameras). Per camera: front 3,523, front-low 5,099, left 2,364, left-high 2,735, right 2,735,
right-high 2,364.

**Frame rates.** 25.0 to 30.3 frames a second; **no file above 35, so the frame-dropping rule of H.1 step 2 never
fired: 0 frames dropped.** (The very fast files of the maintainer's note are not in these 28 archives as fetched.)
The front-low camera of persons 101, 151, 203, 206 and 253 is 360x640; everything else 1080x1920.

**What the points show (all 26 packed archives; share of frames with the hand found, left / right):**
- **Front camera of the five new people:** hands 0.84 to 0.98 / 0.78 to 0.96; the cut rule decided in 786 to 788
  of 788 clips (206: 371 of 371); 0 or 1 flagged frame. Clean.
- **Cut rule could not decide (the clip is then used whole, as everywhere):** person101 front-low 785 of 788,
  person255 front-low 712, person253 front-low 232, person151 left 88, person151 front-low 13; at most 4 elsewhere.
  Reason in nearly all: the resting hand is not seen low enough from the low camera.
- **Flagged frames (shoulders too narrow or on the other side), repaired where the run is at most 15 frames:**
  person205 front-low 11,024 repaired, 2,144 left in 107 clips; person151 left 3,373 repaired, 2,117 left in 114
  clips, and 31 clips with no hand in any frame; person206 right 1,102 repaired, 1,811 left in 78 clips; person255
  front-low 3,306 repaired, 415 left in 32 clips; person151 front-low 1,887 repaired, 168 left in 8 clips.
  Elsewhere at most 150 repaired and 52 left.
- **Weakest hands:** person253 front-low left hand 0.32; person205 right 0.45; person206 right 0.47; person151
  front-low right hand 0.49.
- **Looked at** (two signs, `aao` and `school`, every person and camera, three frames each, as stick figures):
  front, front-low and the "-high" cameras show the upper body and hands from the front or at an angle; the plain
  `left` / `right` cameras of some people are side views, where the shoulders fall together; person151 left shows
  almost nothing in one of the two clips.

**Decision before training (H.1): nothing is left out.** No camera has its points off the body, and no camera has
hands "almost never" found. The repair rule and the cut rule were written for a front view; on side views they
flag more than there is to flag. **So arm `front` is the clean arm; arm `all4` carries the side views and the
clips above as they are.** That is what read 2 asks.

**Review.** One helper (Opus) read the four new files and ran the plan code on the real inputs with stand-in
keys: no way found for a clip of a held-out person or a test clip to reach training; the wrapper changes nothing
but the added clips. Four weaknesses of the fetch code were fixed after the session started (a frame without
any point is no longer a "repeat"; an unreadable entry is listed instead of ending the session; an entry twice
in an archive is refused; a trial pack is refused by the training script). **None of them changed this pack:**
no frame was dropped, no entry failed, none came twice. Tests: `tests/test_psl_sent_h.py`, 6 of 6.
My own slip, 01:50: a patch script emptied `h_data.py`; restored byte for byte from the code archive (SHA-256
equal to its manifest) and edited again.

**Next:** rehearsal without GPU (`rumooz-psl-sent-h-rehearsal`, started 01:56), then the four runs of H.2.

---

## Addendum 68: stage H result: with five more HFAD people a new person is read right on 83 of 100 dictionary words, not 5 (11 Dec 2026, 03:44 PKT)

Every number is VERIFIED from the session's log, each run's `decoded.jsonl` and `h_run.json`, and
`results/psl_sent/stage_h/h_scores.json` (made by `scripts/analysis/psl_h_score.py`). Top-1 among 6,420 words,
on the same clips as the base runs `X1_p0_HFAD3_27658` / `X1_p0_ALL_27658`.

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-h` version 1 (private, two GPUs), 02:02 to 03:35 PKT, 1.55
hours; all four runs exit 0 at step 27,658 of 27,658; inputs checked by SHA-256 in the session (the new pack
`4741564b8ecf…f248`). GPU hours after it: 11.70 used, 18.30 left of 30 until 12 Dec 05:00 PKT.
Training clips: `H1_front_HFAD3` 18,706 (3,430 new: persons 101, 151, 203, 253 767 each, person206 362);
`H1_all4_HFAD3` 28,996 (13,720 new); `H1_front_ALL` 21,007; `H1_all4_ALL` 35,899 (18,322 new). In the `HFAD3`
runs each of the 721 HFAD words has 4 to 6 training people (before: 375 words one, 299 nobody).

### The four reads of Addendum 66, H.3

**Read 1: does it help? Yes.** `H1_front_HFAD3` against the base, held-out people `hfad_m1`, person205, person255:

| Clips (held-out people) | Before | Now, front camera | Now, all four cameras |
|---|---|---|---|
| 1,218: words that had only the dictionary signer | 56 = 4.6 % | **1,007 = 82.7 %** | 1,047 = 86.0 % |
| 906: words that had no training clip | 0 | **806 = 89.0 %** | 796 = 87.9 % |
| 165: words the 34-signer set covers (8+ people before) | 53 = 32.1 % | 91 = 55.2 % | 112 = 67.9 % |
| 12: words with 2 to 7 people before | 5 | 3 | 4 |
| All 2,301 | 114 = 5.0 % | **1,907 = 82.9 %** | 1,959 = 85.1 % |
| All 2,301, right word in the first five | 8.9 % | 95.6 % | 97.4 % |

+78.1 points on the 1,218 clips; the rule was 3 or more. Per held-out person on the 1,218 (406 clips each, front
arm): `hfad_m1` 37 -> 351 (86.5 %), person205 7 -> 319 (78.6 %), person255 12 -> 337 (83.0 %). `hfad_m1` is the
person filmed elsewhere (other camera, other picture size) and is read as well as the two of the same recording.
Per word (721 words, three held-out clips each, front arm): all three right in 478 words, two in 137, one in 61,
none in 11.

**Read 2: do the other cameras add? Not enough: the arm is `front`.** `H1_all4_HFAD3` against `H1_front_HFAD3` on
the 2,124 clips of the words that gain people: 1,813 -> 1,843 = +1.4 points (the rule asked 3). Four times the
clips for 30 more clips right. The other cameras help most on the 165 clips of the 34-signer words (91 -> 112).

**Read 3: lost elsewhere (against the base; a fall of 3 points or more is named).**

| Test | Base `HFAD3` | `front_HFAD3` | `all4_HFAD3` | Base `ALL` | `front_ALL` | `all4_ALL` |
|---|---|---|---|---|---|---|
| 34-signer set, 8 unseen people, 853 clips | 786 | 765 (-2.5) | **753 (-3.9)** | 779 | **745 (-4.0)** | **724 (-6.4)** |
| Dictionary signer's kept-out clips, 300 | 292 | 293 | 287 | 291 | 291 | 284 |
| WLPSL, 208 | 34 | 46 (+5.8) | 37 | 56 | **44 (-5.8)** | **43 (-6.3)** |
| PakSign, 1,081 (not trained) | 82 | 76 | 70 | 84 | 84 | 80 |

Named falls: the 34-signer test in `all4_HFAD3`, `front_ALL` and `all4_ALL`; WLPSL in both `ALL` runs (in the
`HFAD3` pair WLPSL goes up, so on 208 clips and one seed this one is not a steady effect).

**Read 4: the model to show.** The candidate is **`H1_front_ALL_27658`** (model file 27,084,615 bytes, private
Kaggle output and `data/raw/hfad_rep7/runs/`, not in git). Against `X1_p0_ALL_27658` it has every HFAD word from
up to eight people instead of up to three, and reads the 34-signer test at 745 of 853 (87.3 %) instead of 779
(91.3 %). **Whether it replaces `X1_p0_ALL_27658` as the demo model is Ali's decision; nothing is replaced.**

### Looked at after the result (descriptions, not fixed reads)

- **No copied clips.** Every held-out clip against every new front training clip of the same entry (10,449
  pairs): none equal number for number; the smallest distance between two people's clips of one entry is 0.026
  shoulder widths, the medians 0.11 to 0.27 (the five new people among themselves: 0.13 to 0.20). So the gain is
  not the same recording under two names. Whether two person numbers are one human cannot be seen from points.
- **Why the 34-signer test falls.** `front_HFAD3`: 36 clips right before are wrong now, 15 the other way. In 28 of
  the 36 the new answer is an HFAD word (now a strong answer, before a one-clip word), and in 30 of the 36 the
  right word is still in the first five. `all4_HFAD3`: 48 lost, 42 of them to an HFAD word. 45 of the 79 words of
  the 34-signer test are HFAD words too.
- **Words the 34-signer set covers are the hardest for an HFAD person** (91 of 165, against 83 to 89 of 100 for
  the others): the two sources often sign a word differently (the known variant point), and the word's training
  clips are mostly the 34-signer set's.
- **Four training people already give this level.** Words with nobody before and four people now: 453 of 510
  (88.8 %); nobody before, five now: 353 of 396 (89.1 %); dictionary signer plus four: 540 of 639 (84.5 %);
  dictionary signer plus five: 467 of 579 (80.7 %).
- **Words with a measured new-person result now:** the 721 HFAD words and the 79 words of the 34-signer test are
  755 different words.

### Limits (H.4, with what the result adds)

- One seed per run. The three held-out people are HFAD people: person205 and person255 are of the same recording
  as the five new training people; `hfad_m1` is filmed elsewhere. Nobody outside these data sets was tested on
  the 721 words; a person at a webcam is not measured.
- The test is top-1 among 6,420 words on single cut signs, one clip at a time. It is not a result on flowing
  sentences.
- Nobody has checked that the people sign each word the same way; a clip scored wrong may be another sign for
  the word.
- No `ALL` run has a new-person number on the HFAD words (all its people are in training); the `HFAD3` twin
  stands in for it.
- From the review (Addendum 67), unchanged: in the `ALL` runs `settings.json` counts persons 205 and 255 twice in
  `own_training_people` (sources `hfad` and `hfad_rep`); the saved `model.pt` says stage "X", only `h_run.json`
  says stage H.

**Next (Addendum 66: "only if read 1 shows a gain"):** the signer curve on these words. Planned in the next
addendum before any run.

**Not in git:** the pack, the runs' folders (decoded rows, models). In git: this addendum, the scoring script and
`results/psl_sent/stage_h/h_scores.json` (counts only).

---

## Addendum 69: stage H, part 2 plan: the signer curve, how many people a word needs (11 Dec 2026, 03:46 PKT; written before any run of it)

Addendum 66 said: "only if read 1 shows a gain: the signer curve on these words". Read 1 gained (Addendum 68).
The question is Ali's of 9 Dec: how many signers does a word need (a team of three would record).

### The runs (one GPU session, two at a time, about 3.2 hours)
Everything is `H1_front_HFAD3_27658` (frozen stage-X word model, 6,420 outputs, start `P0_pre`, 27,658 steps,
batch 32, same examples, seed and tests; held out `hfad_m1`, person205, person255); only the persons of the new
pack that are trained on change (`h_train_run.py --h-people`, new in this addendum). person206 is left out of the
curve: he has 362 of the 767 entries.

| Run | New training people | Camera |
|---|---|---|
| `H2_front_p101-151-203-253_HFAD3` | 4 | front |
| `H2_front_p101_HFAD3` | 1 | front |
| `H2_front_p101-151_HFAD3` | 2 | front |
| `H2_front_p101-151-203_HFAD3` | 3 | front |
| `H2_front_p203_HFAD3` | 1 (another person) | front |
| `H2_front_p203-253_HFAD3` | 2 (the other two) | front |
| `H2_front_p151-203-253_HFAD3` | 3 (another three) | front |
| `H2_all4_p101_HFAD3` | 1, with his four cameras | all four |

The persons are taken by their numbers, fixed here before any number: the first set grows 101, 151, 203, 253; the
second run of a size takes the remaining people (for three: the three without 101). No person is chosen by a
result. 0 people is the base `X1_p0_HFAD3_27658`; 4 people plus person206's 362 entries is `H1_front_HFAD3_27658`.

### How it is read (fixed now; top-1 among 6,420; the same held-out clips)
1. **The curve.** For 0, 1, 2, 3, 4 new people: clips right on (a) the 906 clips of the words with no other
   training person (so the word has exactly that many training people) and (b) the 1,218 clips of the words that
   have the dictionary signer too. For 1, 2 and 3 people both runs are shown and their mean. Top-5 beside it.
2. **Enough people:** the smallest number of people whose mean on the 906 clips is within 3 points of the
   four-people run. Named as "from this number on, one more person adds less than 3 points here".
3. **Cameras or people:** `H2_all4_p101` (one person, four cameras, four clips a word) against `H2_front_p101`
   (the same person, one camera) and against the four-people run (four clips a word as well, from four people),
   on the 2,124 clips: 3 points or more is a difference.
4. **The 34-signer test** (853 clips, 786 in the base) for every run: a fall of 3 points or more is named.

### Limits
- One seed per run; two choices of people per size at most. The held-out people are HFAD people (Addendum 68).
- Every person has one clip per word and camera here, so the curve says nothing about more repetitions by one
  person (the 34-signer count of 9 Dec in Addendum 66 is the evidence on that).
- The people of this data set sign in one recording project; how far the curve holds for people recorded at
  home with other cameras is not measured.

**Not in git:** the runs' folders. In git: the code change (`h_data.py`, `h_train_run.py`, the driver), the test,
this addendum, and later the count file.

---

## Addendum 70: stage H, part 3 plan: real HFAD sentences from a person never trained, with the new people's words (11 Dec 2026, 04:01 PKT; written before it is built; NOT frozen)

Addendum 66 named it as the step after a gain: "the sentence model with words from many signers". Ali's aim
(9 Dec): a word bank from several signers so that the sentence model works by connecting words.

**What exists (read from the code and the result files on 11 Dec; one helper mapped the code, checked here).**
- Test 4 of every stage-D run: the 10 HFAD sentences that have a sign list (2 to 5 signs: `you ka name what is`,
  `apna work do`, `we come`, `we go gy`, `i (me) come`, `you come`, `that aaei`, `that aaey`, `that aaia`,
  `that gia tha`), signed by `hfad_m1`, person205 and person255: 30 clips, 78 signs. The sentence clips are never
  trained. **But the three people's single-word clips are in every stage-D and stage-S run**, so test 4 was
  never a new-person test. Signs wrong there: `D1_ALL` 2N 64.1 %, `D0_ALL` 4N 65.4 %, `D1_ALL` 8N (the demo
  sentence model) 52.6 % (`results/psl_sent/stage_d/results.json`).
- The new pack has the same 13 sentences from persons 101, 151, 203, 253 on four cameras (person206: one
  sentence), besides their single words.
- 302 of the sentence model's words have single-sign clips from HFAD people only (`and`, `are`, `at`, `apna`, ...).
  A run without any HFAD person cannot be built (its written sentences need those words), so there is no
  "nobody added" arm; one new person against five is the comparison.

### The runs (stage D's recipe, arm D1, from the start, 4N = 55,316 steps, batch 32, seed 0; one GPU session, two at a time, about 5.5 hours)
Held out by person in all four: `hfad_m1`, person205, person255. Their single-word clips of the stage-B pack are
added to the run's forbidden list (so they leave the word pools), and no clip of theirs is read from the new pack.
The new people's FRONT clips are added (arm `front` of Addendum 68):

| Run | Single-word clips added to the word pools | HFAD sentence clips added as real training sentences |
|---|---|---|
| `H3_w1` | person101 (767) | none |
| `H3_w5` | persons 101, 151, 203, 206, 253 (3,430) | none |
| `H3_w5s5` | the same five | their clips of 5 of the 10 sentences (20 clips) |
| `H3_w5s10` | the same five | their clips of all 10 sentences (41 clips) |

- The added word clips go into the pool the dictionary clips are in (one of the word's clips is drawn evenly);
  the 34-signer clips are used as before. Everything else is `d_train_run.py` unchanged
  (`scripts/psl_sent/h3_train_run.py` wraps two of its names at run time, as `h_train_run.py` does).
- The sentence clips are added as real sentences beside the 14 CSLR sentences (the real kinds draw a sentence
  evenly, then one of its clips). The 5 sentences of `H3_w5s5` are fixed by rule: the 10 entries sorted by name,
  the 1st, 3rd, 5th, 7th and 9th are trained (`aap-ka-nam-kya-hy`, `hm-aaein`, `main-aaun`, `wo-aaei`,
  `wo-aaia`); the other five are never trained in that run (`apna-kam-kro`, `hm-jaein-gy`, `tm-aao`, `wo-aaey`,
  `wo-gia-tha`). The labels are those of the stage-B pack.

### How it is read (fixed now; test 4 = the 30 clips of the three held-out people; share of signs wrong, with the signs found and the clips exactly right beside it)
Marks as in stage S: 10 points or more = a difference, below 5 = none, between = unclear.
1. **The level:** `H3_w5` on test 4: a person never trained, sentences never trained, built from words that
   five other people signed. Set beside the three numbers above as a description (those runs had the test
   people's own words in training and other lengths of training).
2. **Signers:** `H3_w5` against `H3_w1`.
3. **The same sentences from other people:** `H3_w5s10` against `H3_w5`.
4. **Do trained sentences carry to other sentences?** `H3_w5s5` against `H3_w5` on the 15 clips of the five
   sentences NOT trained in `H3_w5s5`; the 15 clips of the trained five beside it.
5. Tests 2, 5 and 7 of each run are printed beside `D0_ALL` 4N (test 7: 62.6 %); a description.

### Limits known before the run
- 10 short sentences, 78 signs: one sign is 1.3 points. Three of them differ in the last sign only, three hold
  `come`. Sentence 5's two signs also occur in a CSLR training sentence.
- The labels are the word lists of the maintainer's mapping; nobody who signs PSL checked them.
- One seed; 4N from the start, not the demo model's 8N. The held-out people are HFAD people (two of the same
  recording as the new ones); that `hfad_m1` is none of the seven is taken from the earlier plans.
- Nothing here is a result on long or free sentences.

**Before any GPU run:** the code is reviewed for leaks by a helper, rehearsed on a session without GPU, and a
"built and frozen" addendum is written.

---

## Addendum 71: stage H, part 3 built, reviewed and frozen (11 Dec 2026, 04:14 PKT; before the rehearsal and before any GPU run of it)

**Built.** `rumooz_ml/psl_sent/h3_data.py` (which clips a run may add), `scripts/psl_sent/h3_train_run.py` (wraps
`forbidden_for_run` and `DComposer` of the frozen `d_train_run.py` at run time; no frozen file is edited),
`scripts/psl_sent/h3_kaggle_driver.py`, `scripts/analysis/psl_h3_score.py`, `tests/test_psl_sent_h3.py` (3 tests;
with the stage-H tests 10 of 10 pass). The driver unpacks the frozen stage-B/D code archive (the whole file by
SHA-256 `9eb12215…9a63`, equal to the laptop's files) and copies only the three stage-H files into it; the new pack
is checked by SHA-256 `4741564b…f248`.

**Tried on the laptop (tiny model, 3 steps; proves the path, never scored).** Arm `w5s5`: 2,301 word clips of the
three held-out people taken out (12,042 dictionary clips of 6,098 words stay), 3,430 added (15,472 clips, 6,400
words; 302 words had no other clip), 20 sentence clips of the 5 sentences named in Addendum 70, 19 real sentences
in training; test 4 decoded on 30 clips of `hfad_m1`, person205, person255. Arm `w5s10`: 41 sentence clips, 24
real sentences. The scoring script gives the known numbers for `D1_ALL` 8N when that run stands in (52.56 % of
the signs wrong, 2 clips exactly right, test 7 74.33 %).

**Review by one helper (Opus, read-only): no leak, no wrong test.** Cleared, each with the lines: the word pools
(forbidden list, guard, and the wrapper's own signer check), the real sentence clips, the word pieces (CSLR only),
the 34-signer pools (the extra pack holds no HFAD person), the extra signs of joined real examples, tests 2 and
5, and the new pack (front clips of the arm's people only; every other clip, the other cameras of person205 and
person255 included, is refused by its guard). `forbidden_for_run` and `DComposer` are each called once; worker
processes lose nothing. Fixed after the review: the new pack's SHA-256 is pinned in the driver; the composer's
own check also gets the new pack's refused clips; `h3_run.json` is written for a failed run too; the session
ends with exit 0 and writes `h3_status.json` (so its output is kept if a run fails); the rehearsal also runs
`w5s10`.

**What differs from stage D's arm D1 besides the plan's table (found by the review; stated, not changed).**
1. **The real kinds are shared with the HFAD sentences.** A real example draws one of the real sentences evenly:
   14 CSLR sentences in `w1` / `w5`, 19 in `w5s5`, 24 in `w5s10`. So a CSLR sentence is drawn 0.74 times
   (`w5s5`) and 0.58 times (`w5s10`) as often as in stage D; the HFAD sentences are about 6 % and 10 % of all
   examples. Tests 2, 5 and 7 of the sentence arms against `w5` carry this.
2. **Held-out labels.** The labels of the HFAD sentences an arm does not train (all 10 in `w1` / `w5`, 5 in
   `w5s5`) are held-out labels: joined real examples and piece sequences never contain them as a run (in stage
   D this list was empty). The written sentences hold none of the 10 labels as a run (0 of 2,000,000, counted by
   the reviewer). A random-order example is checked against whole sequences only; less than one such example
   per run is expected (the reviewer's estimate).
3. **Records.** `settings.json` of a run counts the clips before the wrapper adds any and `inputs.json` does not
   list the stage-H files: `h3_run.json` is the record of what was added and taken out.
4. In `w5` a word's clip is drawn evenly over the dictionary signer's clips and the five new people's clips (one
   each); in `w1` over the dictionary signer's and person101's.

**Frozen:** the reads and marks of Addendum 70, the four arms, 55,316 steps, and the code at the commit of this
addendum. **Still to come before the GPU session:** the rehearsal on a session without GPU (three arms, the real
model, all the training data, 20 steps).


---

## Addendum 72: stage H, part 2 result: the signer curve. One new person 55 %, two 74 %, three 84 %, four 89 %; people count far more than cameras (11 Dec 2026, 07:07 PKT)

Every number is VERIFIED from the session's log, each run's `decoded.jsonl` and `h_run.json`, and
`results/psl_sent/stage_h/h2_scores.json` (made by `scripts/analysis/psl_h2_score.py`); the counts on the 906
clips were counted a second time straight from the decoded rows and agree. Top-1 among 6,420 words; the same
held-out clips of `hfad_m1`, person205, person255 in every run; reads as fixed in Addendum 69.

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-h2` version 1 (private, two GPUs), 03:52 to 07:00 PKT, 3.1
hours; all eight runs exit 0 at step 27,658 of 27,658; new pack checked by SHA-256 in the session. Added clips
per run: 767 per person (front), so 767 / 1,534 / 2,301 / 3,068; `H2_all4_p101` 3,068 (one person, four
cameras). GPU hours at 07:06: 17.50 used, 12.50 left of 30 (the sentence-test session still running).

### Read 1: the curve

Vocabulary 6,420 words; tested on three people the model never trained on; 721 HFAD words.

| New training people | 906 clips: words with no other training person | 1,218 clips: words with the dictionary signer too | 34-signer test (853) |
|---|---|---|---|
| 0 (base `X1_p0_HFAD3`) | 0 | 56 = 4.6 % | 786 = 92.1 % |
| 1: person101 | 525 = 57.9 % | 591 = 48.5 % | 779 |
| 1: person203 | 471 = 52.0 % | 567 = 46.6 % | 777 |
| **1, mean** | **55.0 %** | 47.5 % | |
| 2: 101, 151 | 666 = 73.5 % | 824 = 67.7 % | 772 |
| 2: 203, 253 | 674 = 74.4 % | 830 = 68.1 % | 764 |
| **2, mean** | **74.0 %** | 67.9 % | |
| 3: 101, 151, 203 | 777 = 85.8 % | 960 = 78.8 % | 768 |
| 3: 151, 203, 253 | 738 = 81.5 % | 936 = 76.9 % | 766 |
| **3, mean** | **83.6 %** | 77.8 % | |
| **4**: 101, 151, 203, 253 | **808 = 89.2 %** | 996 = 81.8 % | 767 |
| 4 + person206's 362 entries (`H1_front_HFAD3`) | 806 = 89.0 % | 1,007 = 82.7 % | 765 |
| 1 person, four cameras (`H2_all4_p101`) | 561 = 61.9 % | 687 = 56.4 % | 781 |

Right word in the first five, 906 clips: 0 / 76.0 (mean of 76.05, 75.94) / 91.4 / 95.3 / 96.9 %.
Each person adds less than the one before: +55.0, +19.0, +9.7, +5.6 points.
The 1,218 clips have one more training clip per word (the psl.org.pk dictionary signer) and still score lower at
every size than the 906. They are other words, and the dictionary may show another variant of the sign (Ali,
6 Dec), so the two columns are not a like-for-like count; why they differ was not looked into.

### Read 2: enough people: not reached at four
The rule (smallest number whose mean on the 906 clips is within 3 points of four people) gives **4** itself:
three people are 5.6 points below four. So in this range every further person still added 3 points or more.

### Read 3: cameras or people: people
Same person, 2,124 clips: one camera 1,116 = 52.5 %; his four cameras 1,248 = 58.8 % (+6.2, a difference by the
rule). Four people with one camera each, the same number of added clips (3,068): 1,804 = 84.9 %, +26.2 points
over one person's four cameras. **Four clips from four people are worth far more than four clips of one person.**

### Read 4: the 34-signer test: no fall of 3 points or more
Against 786 of 853: −0.8, −1.1 (one person), −1.7, −2.6 (two), −2.1, −2.4 (three), −2.2 (four), −0.6 (one person,
four cameras). All below the mark; the fall grows with the number of HFAD clips added (Addendum 68: −2.5).

### Looked at after the result (not fixed beforehand; described only)
- **A fifth person on the words he has.** person206 signs 362 entries; they cover 396 of the 906 clips. On those
  396: four people 352, four + person206 353. On the other 510: 456 and 453. So the fifth person, where he is
  present, added one clip of 396. One person, one seed: a sign that the curve is flat after four, not a proof.
- **Which person is added matters a lot at one, little at three.** On the 906 clips by held-out person (302
  each): with person101 alone `hfad_m1` 231, person205 64, person255 230; with person203 alone 177, 185, 109.
  With four people: 276, 255, 277. One training person is read as "the people who sign like him".
- Per word at four people (the 906 clips are 299 different words): 3 words are never right, 19 once.
- Eyeballed 13 wrong answers: letters and number signs (`rat` -> `n`, `place` -> `nine`), and near words with
  the right one second (`coconut`, `staffroom`, `gi`, `england`).

### What it means for the recording plan (Ali's question of 9 Dec)
- Measured here: for a word nobody else signed, **three people give about 84 %, four about 89 %** on a new
  person, with one clip each, among 6,420 words. A team of three sits at the three-person point.
- More cameras of the same person help a little (+6 points); a further person helps much more.
- Not measured: more repetitions by one person (every person has one clip per word and camera here); people
  recorded at home with other cameras; people outside this recording project as test people, except `hfad_m1`
  (filmed elsewhere, read as well as the other two at four people: 276 of 302).

### Limits
One seed per run; two choices of people per size, one at four. The held-out people are HFAD people. The mark
"within 3 points" was fixed before the runs; the fifth-person look was not.

**In git:** `results/psl_sent/stage_h/h2_scores.json` (counts only) and this addendum. **Not in git:** the runs'
folders under `data/raw/hfad_rep7/runs_h2/`.


---

## Addendum 73: stage H, part 3 result: a new person's short sentence is not read from other people's WORDS (28 % of signs found), and is read when four other people signed the SAME sentences (92 %, 25 of 30 fully right) (11 Dec 2026, 09:53 PKT)

Every number is VERIFIED from the session's log, `h3_status.json`, each run's `h3_run.json` and `decoded.jsonl`,
and `results/psl_sent/stage_h/h3_scores.json` (made by `scripts/analysis/psl_h3_score.py`). The errors and the
two halves of read 4 were counted a second time with a separate script and agree; all 120 answers were read.

**How it ran.** Kernel `alifsayali/rumooz-psl-sent-h3` version 1 (private, two GPUs), 04:26 to 09:45 PKT, 5.32
hours; all four runs exit 0 at step 55,316 of 55,316; new pack checked by SHA-256 in the session. Each run: the
2,301 single-word clips of `hfad_m1`, person205, person255 taken out; added word clips 767 (`w1`) or 3,430 (the
five people); added sentence clips 0 / 0 / 20 / 41; real sentences in training 14 / 14 / 19 / 24. GPU hours after
it: 20.13 used, 9.87 left of 30 until 12 Dec 05:00 PKT.

**The test (test 4).** 10 short labelled HFAD sentences (2 to 5 signs) signed by three people the run never
trained on, in words or sentences: 30 clips, 78 signs. The model answers with any of its words (about 6,400).

| Run | In training from the new HFAD people | Signs wrong | Signs found | Clips fully right | Signs per answer (label: 2.6) |
|---|---|---|---|---|---|
| `H3_w1` | words of 1 person | 65 = 83.3 % | 15 of 78 | 0 of 30 | 1.57 |
| `H3_w5` | words of 5 people | 57 = 73.1 % | 22 of 78 = 28.2 % | 0 of 30 | 1.47 |
| `H3_w5s5` | + 5 of the 10 sentences (20 clips) | 24 = 30.8 % | 54 of 78 | 13 of 30 | 2.13 |
| `H3_w5s10` | + all 10 sentences (41 clips) | **6 = 7.7 %** | **72 of 78 = 92.3 %** | **25 of 30** | 2.47 |

Per held-out person, `H3_w5s10` (10 clips, 26 signs each): `hfad_m1` 25 signs found, 9 clips fully right;
person205 23 and 7; person255 24 and 9. `H3_w5`: 8, 4, 10 signs found.

### The reads of Addendum 70 (marks: 10 points or more = a difference, below 5 = none)
1. **The level with words only (`H3_w5`): poor.** 73.1 % of the signs wrong, no clip fully right, and the
   answers are too short (1.5 signs for 2.6). Beside it, as a description: the stage-D runs that HAD these
   people's own words in training were 64.1 % (`D1` 2N), 65.4 % (`D0` 4N), 52.6 % (`D1` 8N). The words-only model
   reads the same three people's single words 83 to 89 % right (Addenda 68, 72). So the single signs are known;
   the sentence model does not find them inside a real sentence.
2. **Five people's words against one: a difference, at the mark.** 83.3 % -> 73.1 % = −10.3 points (8 signs).
3. **The same sentences from other people in training: a large difference.** 73.1 % -> 7.7 % = −65.4 points;
   0 -> 25 of 30 clips fully right. Four clips per sentence (one each from persons 101, 151, 203, 253; person206
   one sentence) were enough for people never seen.
4. **Do trained sentences carry to other sentences? A little, by the mark; in fact only the shared first sign.**
   On the 15 clips of the five sentences not trained in `H3_w5s5`: 26 -> 22 of 39 signs wrong = −10.3 points
   (4 signs), no clip fully right in either run. The answers show what was gained: `we` and `that` at the start
   (they start trained sentences too), and one new error of the same kind (`we go gy` answered `we come`, a
   trained sentence). The five trained sentences beside it: 31 -> 2 of 39 signs wrong, 13 of 15 fully right.
5. **Other tests (description).** 34-signer set, 8 new people (test 7, 853 clips): 557, 554, 550, 575 right
   (65.3, 64.9, 64.5, 67.4 %; `D0_ALL` 4N 62.6 %). 300 dictionary words, second repetition (test 5): 274, 274,
   271, 272. Known CSLRPSL2024 sentences, new clips (test 2, 130): 105, 110, 109, **97** fully right: with all
   ten HFAD sentences in training the CSLR sentences fall 10 points. Addendum 71 said beforehand that the CSLR
   sentences are drawn 0.58 times as often in that run; that is the likely reason, not tested.

### What it means
- **Words from more signers did not make sentences readable.** The aim of 9 Dec ("a word bank from several
  signers so that the sentence model works by connecting words") is not reached by this recipe: with five
  people's words, 28 of 100 signs of a new person's short sentence are found.
- **What worked is the sentence itself signed by several people.** A sentence that four other people signed is
  read from a new person almost always (25 of 30). This is the "practised sentence" result of stage B/D, now
  shown ACROSS people, with only four clips per sentence.
- For recordings: a fixed list of classroom sentences, each signed by several people, is the measured way to
  sentences that work for a new person. Single words from several people serve the word mode (Addendum 72).
- A sentence nobody signed in training stays unread (0 of 15 fully right).

### Limits
- 10 short sentences, 78 signs, one seed; one sign is 1.3 points; reads 2 and 4 sit right at the mark (8 and 4
  signs). Three sentences differ in the last sign only, three hold `come`.
- The labels are the maintainer's word lists; nobody who signs PSL checked them.
- The held-out people are HFAD people (two from the same recording as the training people). `hfad_m1`, filmed
  elsewhere, is read as well as the other two here.
- 4N from the start, not the demo model's 8N. Stated deviations of Addendum 71 apply (CSLR sentences drawn less
  often in the two sentence arms).
- Nothing here changes the demo sentence model; no run was trained with everybody.

**In git:** `results/psl_sent/stage_h/h3_scores.json` (counts only) and this addendum. **Not in git:** the runs'
folders under `data/raw/hfad_rep7/runs_h3/`.


---

## Addendum 74: stage H, part 4 plan: two variations of the word model with the new people: a vote of body-part models, and drawing examples by clip (11 Dec 2026, 10:56 PKT; written and built before any run of it)

**Why.** Ali, 11 Dec, asked for more model variations to try; two were proposed and he answered "go ahead":
(1) the vote of four models that each see another part of the body (stage V: +2.8 points on the 81-word model,
+4.7 on PakSign; never tried on the 6,420-word model); (2) "balance the two data sets in training", because the
34-signer words fell when the HFAD people were added (Addendum 68: 786 -> 765 of 853; 28 of the 36 lost clips now
answer an HFAD word).

**A correction to (2), found on reading the code.** The word model already draws every WORD equally often
(`KComposer`: a word evenly, then one of its clips), so there is nothing to balance between the data sets at
the word level. What is uneven is the clips: a 34-signer word has about 40 training clips and each is seen about
3 times in a run, a dictionary-only word has one clip seen about 138 times. The variation tested is therefore
**MIX**: half of the examples draw a clip evenly among ALL training clips, half as before.

### The runs (one GPU session, two at a time, eight runs of about 47 minutes: about 3.2 hours)
Every run is `H1_front_HFAD3_27658` (6,420 outputs, start `P0_pre`, 27,658 steps, batch 32, the five new HFAD
people's front clips added, `hfad_m1` / person205 / person255 held out, same tests) with ONE change:

| Run `H4_<v>_front_HFAD3_27658` | The change |
|---|---|
| `B` | none: a repeat with the same seed (the votes need its full score lists, which `H1` did not keep) |
| `G1`, `G2`, `G3` | the model sees only right hand + body / left hand + body / both hands without the body (stage L's `mask_group`, in training after the variation and on every test clip) |
| `S100`, `S200`, `S300` | all points; training seed + 100 / 200 / 300 |
| `MIX` | the clip of an example: with probability 0.5 evenly among all training clips, else a word evenly and then one of its clips |

Each run also writes the full score list (6,420 log-scores) of every clip of the held-out people (2,301), the
34-signer test (853) and test 5 (300). Votes add the four members' score lists per clip (stage V's rule):
**groups vote** = B + G1 + G2 + G3; **seeds vote** = B + S100 + S200 + S300.

### How it is read (fixed now; top-1 among 6,420; marks of stage V)
Two sets: **(a)** the 2,124 held-out clips of the words that gained people (Addendum 68, read 2); **(b)** the
34-signer test, 853 clips.
1. **The repeat:** `B` beside `H1_front_HFAD3` (1,813 of 2,124; 765 of 853), as it comes. It shows how much one
   run moves by itself.
2. **Voting:** the groups vote against `B`, on (a) and on (b): 3 points or more up = helps.
3. **Body parts or just voting:** the groups vote against the seeds vote: 2 points or more = the body parts add
   something beyond voting.
4. **MIX:** against `B` on (a) and on (b): 3 points or more up = helps, 3 or more down = hurts. Test 5 (300
   dictionary words, the dictionary signer's second repetition; its words lose examples under MIX): a fall of 3
   points or more is named.
5. Beside them, no mark: every single model, the right word in the first five, the 1,218 and 906 clips, and for
   each vote how many clips it turned right and wrong against `B`.

**Nothing is adopted by this stage.** A vote costs four times the computing. If something helps, the models
trained with everybody (for the demo) are a further session and Ali's decision.

### Limits
- One run per variant; the repeat `B` is the only measure of run-to-run noise. Held-out people are HFAD people.
- (b) has 88 wrong clips of 853 in `H1`: 3 points are 26 clips.
- The group models start from `P0_pre`, which was trained on all points.

### Built and checked (before any run)
- New files, no stage-X or earlier stage-H file's logic changed: `rumooz_ml/psl_sent/h4_data.py`
  (`5777587a…8f22`; the variants, `H4Composer` on stage L's `LComposer`, the vote, the rank rule),
  `scripts/psl_sent/h4_train_run.py` (`69eaaafa…2f49`; wraps `h_train_run.py`, which wraps `x_train_run.py`, and
  replaces four of its names at run time: the composer, the test features, and two wrappers that keep the score
  lists), `tests/test_psl_sent_h4.py`. `h_kaggle_driver.py`: run set `h4` added (`e85e1ae8…03fe`); it copies
  stage L's frozen `l_data.py` (`83cc1f7e…3cb6`) into the stage-X code beside the stage-H files.
- Unit tests (15 pass with the earlier stage-H tests): `B` and the `S` variants give exactly `KComposer`'s
  examples; a group hides its points in training and test; the MIX draw gives a 9-clip word 0.7 of the examples
  beside a 1-clip word; the vote and the rank rule equal `x_data.rank_of`.
- Two tiny runs on the laptop (`G1`, `MIX`; 3 steps): exit 0; `scores.npz` written; every score list's best sign
  equals the decoded row's first answer (the run fails otherwise) and the ranks recomputed from the score lists
  equal the rows' ranks (18 of 18).
- The data path, the guard and the held-out rule are those of `h_train_run.py`, unchanged; no helper reviewed it.
- Code archive `psl_sent_h_code.bin`: 45 files, sha256 `59266ab0…ec86`.

**Not in git:** the runs' folders (score lists included). **In git:** the code, the test, this addendum, later the
count file.

---

## Addendum 75: stage H, part 4 result: a vote of four copies adds about 3 points for new people; the body parts add nothing beyond that; drawing by clip (MIX) lifts the 34-signer words 90.3 -> 94.0 % (11 Dec 2026, 14:25 PKT)

**Status: VERIFIED** (session log read; scorer's counts equal an independent recount from the score lists; sample
answers read). GPU session `alifsayali/rumooz-psl-sent-h4` (private), 11:02 to 14:14 PKT: eight runs, each exit 0
at step 27,658; every run 18,706 training clips, 3,430 added clips (767 x 4 people + 362), score lists 2,301 /
853 / 300; variant, seed and clip share as planned (`h4_run.json`). Counts: `results/psl_sent/stage_h/h4_scores.json`.

**Who was tested, among how many words.** Every number is the right word first among 6,420. (a) 2,124 clips of
721 HFAD words by three people never trained (`hfad_m1`, person205, person255); parts: 1,218 (dictionary + new
people) and 906 (new people only). (b) `w34_test`: 853 clips of 79 everyday words by 8 people never trained.
Test 5: 300 clips, signers seen in training.

| Model | (a) 2,124 | 1,218 | 906 | (b) 853 | test 5 (300) |
|---|---|---|---|---|---|
| `H1_front_HFAD3` (Addendum 68) | 1,813 = 85.36 % | 1,007 | 806 | 765 = 89.68 % | 293 |
| `B` (repeat, same seed) | 1,805 = 84.98 % | 1,004 | 801 | 770 = 90.27 % | 293 |
| `S100` / `S200` / `S300` (other seeds) | 1,811 / 1,803 / 1,794 | 1,014 / 1,014 / 1,006 | 797 / 789 / 788 | 769 / 773 / 765 | 289 / 292 / 292 |
| `G1` right hand + body | 1,820 = 85.69 % | 1,017 | 803 | 778 = 91.21 % | 288 |
| `G2` left hand + body | 1,258 = 59.23 % | 725 | 533 | 555 = 65.06 % | 266 |
| `G3` both hands, no body | 1,754 = 82.58 % | 976 | 778 | 738 = 86.52 % | 290 |
| `MIX` (half the examples drawn by clip) | 1,815 = 85.45 % | 1,020 | 795 | **802 = 94.02 %** | 292 |
| **Vote, groups** `B+G1+G2+G3` | **1,879 = 88.47 %** | 1,058 | 821 | 794 = 93.08 % | 296 |
| **Vote, seeds** `B+S100+S200+S300` | 1,868 = 87.95 % | 1,044 | 824 | 785 = 92.03 % | 295 |

Right word in the first five: groups vote 97.79 % on (a), 98.24 % on (b); `B` 96.56 %, 96.01 %.

### The fixed reads (Addendum 74)
1. **Repeat.** `B` beside `H1`: 1,805 against 1,813 (-0.38), 770 against 765 (+0.59). Same seed, yet 84 of the
   2,124 clips and 17 of the 853 are answered differently: a GPU run does not repeat exactly. The five runs of
   the same recipe (`H1`, `B`, three seeds) span 1,794 to 1,813 on (a) and 765 to 773 on (b): about 0.9 points.
2. **Voting (groups vote against `B`).** (a) +3.49 points (102 clips turned right, 28 turned wrong): **helps**.
   (b) +2.81 (26 right, 2 wrong): under the 3-point mark, so by the rule **no difference**.
3. **Body parts or just voting (groups vote against seeds vote).** (a) +0.52, (b) +1.05; the mark was 2:
   **the body parts add nothing beyond plain voting.** Four copies with other seeds give +2.97 on (a), +1.76 on (b).
4. **MIX against `B`.** (a) +0.47 (91 right, 81 wrong): **no difference**. (b) **+3.75** (37 right, 5 wrong):
   **helps**. Test 5: 293 -> 292, no fall named. The 853 were 786 before the new pack and 765 with it
   (Addendum 68); MIX gives 802. One run, not repeated; the gain is about four times the 0.9-point spread.
5. **Described.** `G1` alone (right hand + body) is as good as the whole model on (a) and (b); the left hand
   alone is not enough (59 %). MIX's gains on (b) are spread over 20 words (difficult 4; go, good, milk, see 3
   each). The vote's wrong turns on (a) are near-twins: n / m, r / u, q / nine, kameez / shirt.

### Looked at after the result (not planned; described only, no reading by a mark)
Votes from the same score lists: two seeds 1,846 on (a), three 1,850, four 1,868. `B+G1` 1,873 / 788.
`B+G1+G3` 1,885 / 785. All eight 1,888 / 794. `MIX+G1` 1,875 / **809 = 94.84 %**. Four seeds + `MIX` 1,857 / 789.

### What it means
- A vote of four copies is worth about 3 points for a new person on the HFAD words (85 -> 88 %) and costs four
  times the computing at use. Which four copies hardly matters.
- MIX is free at use and lifts the everyday 34-signer words to 94 % without lowering the HFAD words. Reason, as
  read from the counts: these words have many clips, and under MIX the words with 8 or more clips get 12.1 % of
  the examples instead of 1.98 % (rehearsal counts).
- Nothing is adopted. A model with everybody trained with MIX (the demo candidate), and MIX copies for a vote,
  are not run: Ali's decision (Addendum 74).

### Correction to Addendum 74
"a dictionary-only word has one clip seen about 138 times" is wrong. Only 5.5 % of the examples go to one-clip
words; most dictionary words have two clips (two repetitions by the same signer), each seen about 69 times.

### Limits
One run per variant (the seeds show the spread). Three held-out HFAD people and eight 34-signer people. MIX is
not tested on words that have only the dictionary signer by a new person (no such clips with a known answer
beyond the earlier 5 %). The (b) gain of MIX may be particular to words with many clips. Votes need the four
models at use. Score lists and runs are not in git.

---

## Addendum 76: stage H, part 5 plan: the word model with everybody, trained with the clip draw (MIX), model saved (11 Dec 2026, 17:23 PKT; written and built before any run of it)

**Why.** Addendum 75: with three HFAD people held out, MIX lifted the 34-signer test from 770 to 802 of 853
(90.3 -> 94.0 %) and left the HFAD words as they were. The saved model with everybody (`H1_front_ALL_27658`,
Addendum 68) was trained without it and has 745 of 853 (87.3 %); the model before the new pack (`X1_p0_ALL_27658`)
has 779 (91.3 %). Addendum 74 left "a model with everybody trained with MIX" as Ali's decision. Ali, 11 Dec, asked
whether to train it: "Yes, train it".

**Runs (one GPU session, two runs side by side, about 50 minutes; kernel `rumooz-psl-sent-h5`, private):**

| Run | What |
|---|---|
| `H5_MIX_front_ALL_27658` | `H1_front_ALL_27658`'s recipe (6,420 outputs, start `P0_pre`, 27,658 steps, batch 32, the new pack's front clips of ALL seven HFAD people added, seed 0) with ONE change: MIX's clip draw (half of the examples draw a clip evenly among all training clips). `model.pt` saved. |
| `H5_MIX100_front_ALL_27658` | the same with seed 100: a repeat, to see how far two runs of this recipe differ. `model.pt` saved. |

**Code.** `scripts/psl_sent/h5_train_run.py` (new): calls part 4's own wrapper (`h4_train_run.patch("MIX")`), then
`h_train_run` with `--held-out ALL` and `--save-model`. No file of stage X, H or part 4 is edited. Driver: RUNSET
"h5" in `h_kaggle_driver.py`. Tests: `tests/test_psl_sent_h5.py` (names, seeds, refused calls). Scorer:
`scripts/analysis/psl_h5_score.py` -> `results/psl_sent/stage_h/h5_scores.json` (counts only). Before the GPU session:
a rehearsal of both runs on a no-GPU kernel (20 steps, all training data loaded, never scored).

**What can be measured.** Every HFAD person is in the training, so the HFAD words cannot be tested with a new
person in these models (that is what the HFAD3 runs of Addendum 75 are for: 85.0 -> 85.5 %, no difference). Tests
here: the 34-signer test (853 clips, 79 everyday words, 8 people never trained), test 5 (300 dictionary words,
seen signer), WLPSL (208) and PakSign (1,081), the last two decoded only. Top-1 among 6,420 outputs, the same clips
in every model.

**Reads, fixed now (mark: 3 points, as in Addendum 74):**
1. **MIX against `H1_front_ALL`, 34-signer test:** `H5_MIX_front_ALL` minus 745 of 853. +3 points or more (771 or
   more) = the clip draw helps the model with everybody; -3 or less = it hurts; else no difference.
2. **MIX against `X1_p0_ALL`, 34-signer test:** minus 779 of 853, the same mark: is the model with the new people
   now at least as good on the everyday words as the model before them (no difference or helps), or still worse.
3. **Test 5:** `H5_MIX_front_ALL` against `H1_front_ALL` (291 of 300); a fall of 3 points or more is named.
4. **Recommendation rule:** if read 1 says "helps" and read 3 names no fall, `H5_MIX_front_ALL_27658` (seed 0) is
   the model recommended to Ali as the demo word model; else nothing changes. Which model the demo uses stays Ali's
   choice.
Described only: the seed-100 repeat beside seed 0 (counts, clips answered differently), the vote of the two runs
(sum of their score lists), WLPSL and PakSign counts, the first five answers.

**Limits known now.** One run and one repeat; the 34-signer test is 79 words by 8 people; nothing here measures the
5,660 dictionary-only words with a new person.

**Private.** The runs train on the new HFAD pack and on 34-signer clips: models, score lists and decoded rows stay
on the private Kaggle output and under `data/raw/hfad_rep7/runs_h5/` (not in git). Only the counts file is committed.

---

## Addendum 77: stage H, part 5 result: the model with everybody, trained with the clip draw: everyday words 745 -> 795 of 853 (87.3 -> 93.2 %); recommended as the demo word model (11 Dec 2026, 18:16 PKT)

**Session.** Kernel `alifsayali/rumooz-psl-sent-h5` (private, two GPUs), 17:28 to 18:13 PKT, after a no-GPU
rehearsal of both runs (exit 0). Both runs exit 0 at step 27,658 of 27,658 (43.8 and 44.3 minutes). Each: 21,007
training clips of 6,415 words (3,430 added from the new pack: persons 101, 151, 203, 253 with 767 each, person 206
with 362), clip share 0.5, seeds 0 and 100, `model.pt` saved, code hashes equal to the repo's. Output fetched to
`data/raw/hfad_rep7/runs_h5/` (not in git). Counts: `results/psl_sent/stage_h/h5_scores.json`. VERIFIED: the
scorer's counts equal an independent recount from the decoded rows and from the score lists.

**Result (right word first among 6,420; every model trained with all HFAD people and none of the 8 people of the
34-signer test; in brackets the right word in the first five):**

| Model | 34-signer test, 853 clips, 79 everyday words, 8 new people | test 5, 300 clips, seen signer | WLPSL 208 | PakSign 1,081 |
|---|---|---|---|---|
| `X1_p0_ALL` (before the new pack) | 779 = 91.32 % (97.07) | 291 | 56 | 84 |
| `H1_front_ALL` (new pack, word drawn evenly) | 745 = 87.34 % (96.37) | 291 | 44 | 84 |
| `H5_MIX_front_ALL` (clip draw, seed 0) | **795 = 93.20 %** (97.66) | 288 | 47 | 90 |
| `H5_MIX100_front_ALL` (repeat, seed 100) | 795 = 93.20 % (97.19) | 289 | 49 | 98 |
| Vote of the two H5 runs | 796 = 93.32 % (97.77) | 292 | - | - |

**The fixed reads (Addendum 76):**
1. MIX against `H1_front_ALL`, 34-signer test: 745 -> 795 = **+5.86 points** (59 clips turned right, 9 wrong) =
   **the clip draw helps the model with everybody.** The repeat gives the same count (62 right, 12 wrong).
2. MIX against `X1_p0_ALL`: 779 -> 795 = +1.88 points (27 right, 11 wrong) = no difference by the mark: the model
   with the new people is now at least as good on the everyday words as the model before them (it was 4 points
   worse).
3. Test 5: 291 -> 288 = -1.0 point; no fall named.
4. Recommendation rule: read 1 helps and no fall named, so **`H5_MIX_front_ALL_27658` (seed 0) is the model
   recommended to Ali as the demo word model.** Which model the demo uses stays Ali's choice.

**Described only.** The two seeds have the same count on the 34-signer test but answer 28 of the 853 clips
differently (14 each way); their vote adds one clip. All eight test people are at or above `H1_front_ALL` (e.g.
Person_017 62 -> 72 of 74, Person_026 176 -> 188 of 216). Most gained words: new and sad (6 clips each), see (5),
happy, rice (4). Still wrong most often: expensive, go (4 clips each). Wrong turns include cold -> red / pink and
bread -> roti. WLPSL stays below the model before the new pack (56 -> 47 / 49 of 208). Under the clip draw the 590
words with 8 or more clips get 25.4 % of the examples in this model (12.1 % in part 4's run with three people held
out, because here those people's clips are in the training too).

**Limits.** One run and one repeat. The test is 79 everyday words by 8 people. These models cannot be tested on
HFAD words with a new person (all seven HFAD people are trained); for that the measure stays part 4's run with
three people held out: 85.5 % of 2,124 clips of 721 words with the clip draw, 85.0 % without. The 5,660
dictionary-only words are not tested with a new person anywhere.

**Private.** Both models (`model.pt`, SHA-256 `690b2208...675e` seed 0, `30b7ecaa...2b16` seed 100), their score
lists and decoded rows stay on the private Kaggle output and under `data/raw/hfad_rep7/runs_h5/`.

---

## Addendum 78: the demo word model is now `H5_MIX_front_ALL_27658` (Ali's decision, 11 Dec 2026, 18:31 PKT)

**Decision.** Asked "Use the new model as the demo word model?", Ali answered "Yes, use it" (11 Dec). The demo
word model changes from `X1_p0_ALL_27658` (Addendum 60) to `H5_MIX_front_ALL_27658` (Addendum 77; `model.pt`
SHA-256 `690b2208...675e`). Same 6,420 outputs, same model size, same way of answering.

**Changed.** `scripts/demo/webcam_word_test.py` and `scripts/demo/rescore_live_log.py`: `MODEL` points to
`data/raw/hfad_rep7/runs_h5/psl_sent_h5_runs/H5_MIX_front_ALL_27658/model.pt` (not in git; a second copy is the
private Kaggle output of `rumooz-psl-sent-h5`); the old path is kept as `OLD_MODEL`. `rescore_live_log.py` got
`--model`. Nothing else: `word_predictor.py`, the same-sign groups and the "not sure" cut-off (40 %) are unchanged.

**Check (no camera): Ali's webcam session of 6 Dec, answered again from the saved points** (100 tries; the 48
tries he judged right with the old model, 10 everyday words, one person never trained):

| | old model | new model |
|---|---|---|
| first answer is the judged word, of 48 | 48 | 47 |
| shown at the 40 % cut-off (the rest: "not sure") | 45 | 48 (47 right, 1 wrong) |
| share of the first answer, median | 87 % | 98 % |
| the 29 tries where he was not signing: an answer shown at 40 % | 11 | 15 |

The old model's answers equal the session's log. The one lost try: a "papa" the old model gave with 18 % (shown as
"not sure") is now "iran" with 42 %. Read with care: the 48 tries were picked BECAUSE the old model was right on
them, so this set cannot show a gain of the new model, only a loss; it shows one. With a 50 % cut-off the new model
would show 47 of the 48 (all right) and an answer in 5 of the 29 non-sign tries; the cut-off is left at 40 % (one
session is too little to tune on).

**What the demo model is measured at (Addendum 77):** 795 of 853 = 93.2 % on 79 everyday words by 8 people never
trained (old model 779 = 91.3 %); test 5: 288 of 300 (old 291). On the 721 HFAD words by a new person it cannot
be tested (all HFAD people trained); the model with three people held out has 85.5 % (the old model: 4.6 % on the
375 words that only the dictionary signer had).

**Not done.** No new live session with a camera (Ali's to start). Documents for the defence are not edited
(Ali, 9 Dec: "don't change anything yet").

---

## Addendum 79: stage H, part 6 plan: part 4's MIX run with three HFAD people held out, run again with the model saved (16 Dec 2026, 10:01 PKT; written and built before any run of it)

**Why.** Wania (learning module) needs the model file of `H4_MIX_front_HFAD3_27658` (Addendum 75): the model that
never saw hfad_m1, person205 and person255. Part 4 did not save it (its wrapper refuses `--save-model`); only the two
part 5 models with everybody were saved. Ali, 16 Dec: "pls retrain model.pt, wania needs it". This is not a new
experiment: no model choice depends on it and the demo model stays `H5_MIX_front_ALL_27658` (Addendum 78).

**Run (one GPU session, one run, about 45 minutes; kernel `rumooz-psl-sent-h6`, private):**

| Run | What |
|---|---|
| `H6_MIX_front_HFAD3_27658` | exactly the recipe of `H4_MIX_front_HFAD3_27658` (6,420 outputs, start `P0_pre`, 27,658 steps, batch 32, the new pack's front clips of the HFAD people not held out added, MIX's clip draw with clip share 0.5, seed 0). ONE change: `model.pt` is saved. |

**Code.** `scripts/psl_sent/h6_train_run.py` (new, a copy of `h5_train_run.py` with `--held-out HFAD3` and the one
variant MIX): calls part 4's own wrapper (`h4_train_run.patch("MIX")`), then `h_train_run` with `--save-model`. No
file of stage X, H, part 4 or part 5 is edited. Driver: RUNSET "h6" in `h_kaggle_driver.py`. Tests:
`tests/test_psl_sent_h6.py`. Before the GPU session: a rehearsal on a no-GPU kernel (20 steps, never scored).

**Checks, fixed now.**
1. The run record must say: seed 0, clip share 0.5, held `HFAD3`, 18,706 training clips of 6,415 words (the numbers
   of the part 4 run), model saved; code hashes equal to the local files.
2. Beside the part 4 run, described only: right answers on the 2,301 held-out clips (part 4: 1,967) and on the
   34-signer test (part 4: 802 of 853), test 5, and how many clips get a different first answer. Two GPU runs of one
   recipe and seed need not agree clip by clip (Addendum 77: two seeds differed on 28 of 853 clips). A difference of
   3 points or more on either test is named plainly; nothing else follows from it.

**Limits known now.** The saved model is a second run of the recipe, not the very model that produced the files of
Addendum 75; its own answer files are the ones that belong to it.

**Private.** The run trains on the new HFAD pack and on 34-signer clips: the model, score lists and decoded rows stay
on the private Kaggle output and under `data/raw/hfad_rep7/runs_h6/` (not in git). Sharing the model with the
teammate is Ali's instruction; no PakSign or 34-signer per-clip rows are shared.

### Addendum 79.1: the rehearsal's finding and the change (16 Dec 2026, 10:03 PKT; before any GPU run)

The first rehearsal (kernel `rumooz-psl-sent-h6-rehearsal`, version 1) ended with exit 2 after 0.3 minutes:
`REFUSED: --save-model: only X.1's ALL run saves its model`. The frozen `x_train_run.py` saves a model only when
nobody is held out. The frozen file is not edited. Change in `h6_train_run.py` only: `--save-model` is no longer
passed on; the wrapper writes `model.pt` itself, right after the training and before the tests are decoded (the
place where `x_train_run.py` saves), with the same keys (`state_dict`, `tokens`, `settings`, `model_kwargs`). Its
`settings` holds the run's name, seed, steps and held-out set; the full settings stay in `settings.json`, whose own
flag `model_saved` stays false. `h6_run.json` records `model_saved` and the model's SHA-256. Training, data, seed and
tests are untouched. One more check is added to check 1: the saved file loads and gives the run's own first answer
on sample held-out clips.

---

## Addendum 80: stage H, part 6 result: the held-out MIX model is saved; it answers like the part 4 run (16 Dec 2026, 11:01 PKT)

**Run.** Kernel `alifsayali/rumooz-psl-sent-h6` (private, GPU), 10:06 to 10:49 PKT, after the second rehearsal
passed (Addendum 79.1). `H6_MIX_front_HFAD3_27658`: exit 0 at step 27,658 of 27,658 in 41.5 minutes (0.70 h of GPU).
Output under `data/raw/hfad_rep7/runs_h6/` (not in git) and on the private Kaggle output.

**Check 1 (run record): PASS.** Seed 0, clip share 0.5, held `HFAD3` (hfad_m1, person205, person255), 18,706
training clips of 6,415 words (dictionary 12,042, 34-signer 3,234, new HFAD pack 3,430: the numbers of the part 4
run), same start model, 27,658 steps, batch 32. The code hashes equal part 4's for the shared files; the hash of
`h6_train_run.py` equals the committed file and the archive (the working copy on the laptop got Windows line ends
from git after the run; with them removed the hash is the same). Score lists agree with the decoded rows (3,454 clips).

**The model file.** `model.pt`, 27,074,887 bytes, SHA-256
`58a8e0b12ad87f349ee39da6cac9fac75cb7af7083312fb7780fbded9174cb2e` (equal in `h6_run.json`). Keys `state_dict`,
`tokens` (6,420), `settings`, `model_kwargs`. Loaded on the laptop CPU the way `scripts/demo/word_predictor.py` loads
a model, it gives the run's own first answer on 60 of 60 sample held-out clips (20 per person; largest score
difference 0.0016).

**Check 2 (beside part 4's `H4_MIX_front_HFAD3_27658`), described:**

| Test | Part 6 (saved model) | Part 4 | Clips with a different first answer |
|---|---|---|---|
| Held-out HFAD people, 2,301 clips (721 words, 3 people never trained) | 1,958 = 85.09 % | 1,967 = 85.48 % | 140 (43 now right, 52 now wrong) |
| 34-signer test, 853 clips (79 everyday words, 8 people never trained) | 802 = 94.02 % | 802 = 94.02 % | 25 (8 and 8) |
| Test 5, 300 clips (seen signer) | 292 | 292 | 4 (1 and 1) |
| WLPSL 208, PakSign 1,081 (decoded only) | 47, 99 | 49, 87 | not read |

Held-out by person: hfad_m1 677 of 767, person205 617, person255 664. No difference of 3 points or more. Two GPU
runs of one recipe and seed are not the same model clip by clip (6 % of the held-out clips change their first
answer), as expected from Addendum 77.

**What it means.** The saved file is a faithful second copy of the recipe, not the very model of Addendum 75. Numbers
quoted for "the held-out model" with this file must come from this run (1,958 of 2,301), not from part 4's files.
Nothing changes for the demo: `H5_MIX_front_ALL_27658` stays the demo word model (Addendum 78).

**Shared with the team (Ali's instruction, 16 Dec), on Ali's NUST Drive:**
- folder `rumooz_wordmodel_h4mix_heldout` (anyone with the link, viewer): part 4's answers on the 2,301 held-out
  clips only (top-5 table, decoded rows, score lists in 6 parts). No 34-signer or PakSign rows, no model.
- folder `rumooz_wordmodel_h6mix_heldout_model` (SEECS accounts with the link, viewer): this run's `model.pt` in
  3 parts with a join script that checks the SHA-256, and this run's answers on the 2,301 held-out clips.
The browser upload takes at most 10 MB per file, hence the parts; each set joins back exactly (checked).

**Limits.** One run. The held-out people are HFAD people only; the 5,660 dictionary-only words are not tested with a
new person here either.
