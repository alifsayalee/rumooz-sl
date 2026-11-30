# PakSign new-signer test: pre-registered plan (29 Oct 2026, revised after blind review)

Written before any model has been scored on PakSign. Nothing in this plan may change after the first score is computed;
any later change is added as a dated addendum that says whether it was written before or after seeing a score.
- **Draft:** reviewed blind by an Opus 5.5 (high) agent on 29 Oct 2026. That agent ran no model on PakSign.
- **Fixes from that review:** C1, M1–M4 and minor 1–8, applied below.

## 1. Data

- **Source:** PakSign / WLPSL (Naz et al., CVIU 2025), shared privately by the authors on 29 Oct 2026.
  - 5 non-expert signers (P1–P5), 52 psl.org.pk words, about 5 repetitions each.
  - Filmed on an iPhone at 1080p and 30 fps. MediaPipe Holistic body points only (no video, no face points).
- **Conversion:** `scripts/paksign_to_npz.py` (commit 1a2ca0b) writes `data/landmarks/paksign/*.npz` and `manifest.csv`.
  - Geometry: square 480×480, decided from body proportions only. Shoulder width / neck height is 1.70, vs 1.72 for HFAD and 1.82 for Hassan; read as 16:9 it would be 3.03.
  - The file's own width and height are used, and the loader pillarboxes them to the 16:9 canvas, as for HFAD.
- **Words used:** `configs/paksign_words.csv`, the 10 words that are also in `configs/selected_100.csv`: book, brother, come, difficult, doctor, fail, night, see, tomorrow, you.
  - Frozen on 29 Oct 2026 from a visual skeleton comparison with our dictionary, before any scoring. It judged sign form only (location, movement, hands used), not handshape.
  - "nice" (maybe our "good") is excluded.
  - **Sensitivity subset "clear6":** book, brother, come, doctor, fail, see (rated "same").
- **Test clips:** every clip of the 10 words from all 5 signers, 248 clips.
  - Every (signer, word) cell has 5 clips, except P4's "come", which has 3. (P4's other shortfalls are in words we do not use.)
  - Whole clips; the label file confirms start = 1 and end = n − 1 for every clip.
  - No clip is dropped for detection quality.
- **Not used:** the other 42 PakSign words.

## 2. Files, frozen before any score (in this order)

1. `configs/paksign_test.csv`: the 248 test clips (pairs CSV format: word_id, english_label, npz_path, start_frame, end_frame, plus signer).
2. `configs/paksign_train_minus_P1.csv` … `_minus_P5.csv`: the training clips for each fold (the other 4 signers, the 10 words).
3. `configs/paksign_dup_takes.csv`: the dictionary takes of the 10 words, each listed 10 times (20 clips per word).
4. `configs/experiments/paksign_grid.yaml` (Version B).
5. `scripts/paksign_eval.py` (scores saved models: Version A) and `scripts/paksign_stats.py` (both analyses).
6. `tests/test_paksign.py` (the guards in §5).
7. A dry check, with no model involved: prepare all 248 clips with the frozen loader settings and report clip count, frame counts and hand presence.

The SHA-256 of every file above is written into an addendum and committed **before** Version A is scored. That way Version A's per-word results cannot influence Version B.

## 3. Version A: honest new-signer score of the models we already have

- **Models:** the saved fine-tuned checkpoints, no retraining.
  - J = `joint_stgcn_C`, 2 dictionary examples per word, seeds 0–2 (`results/kaggle_wania1_rumooz-m6-joint/results/m6j_grid/`).
  - Reference: `asl_stgcn_C`, same settings (`results/kaggle_rumooz-m6a-asl-c/results/m6a_grid/`).
  - Each model file stores its loader settings and 100-class order. All 10 word ids are among its classes (checked).
- **Metrics**, per clip, then averaged:
  1. **Top-1 among all 100 words** (headline).
  2. Top-5 among all 100 words.
  3. **10-way top-1:** the best of the 10 PakSign words, with logits restricted to those 10 classes.
- **Averaging:** seeds → clip → (signer, word) cell mean → equal weight per cell. So every signer and word counts equally, and P4's 3 "come" clips are not under-weighted.
- **Reporting:** overall, per signer, and on clear6. The 95% interval comes from a two-way bootstrap (signers × words). It is approximate, because 5 signers is very few.
- **J vs `asl_stgcn_C`:** descriptive only.

## 4. Version B: do real extra PSL signers help a new one? (leave one signer out, within PakSign)

- **One private Kaggle GPU grid** (`paksign_grid.yaml`): J checkpoint, M5 rung C, 2 dictionary examples per word, 200 epochs, seeds 0–2. Everything else is copied from `m6_joint_grid.yaml`; a test checks this.
- **Conditions:**
  - `pak_ctrl`: no extra clips.
  - `pak_dup`: plus the 10 words' own dictionary takes repeated (about 20 clips per word, about 200 in total).
    - This matches the extra training steps and class weight of the LOSO arms. The only difference left is "the same 2 examples again" vs "real new signers".
  - `pak_loso_P1` … `pak_loso_P5`: plus all clips of the 10 words from the 4 other signers (198–200 clips). Each has its own `extra_train` name.
- **Total runs:** 7 conditions × 3 seeds = 21.
- **Scoring:**
  - Every run scores the 248 PakSign clips (`eval.extra_test_sets`, with `test_on: hfad`, as in the J grid). The signer is read from the npz name in `__paksign__pred.csv`.
  - A `pak_loso_Pk` run is used **only on signer Pk**. The analysis script asserts that no clip of Pk is in that run's recorded `train_clips`.
- **Primary contrast:** `pak_loso` minus `pak_dup`, 10-way top-1, on the held-out signer.
  - Per fold k: the difference on signer Pk's clips, cell-weighted and seed-averaged. This gives 5 fold differences.
  - **Decision rule (the only one):**
    - "Helped": the mean of the 5 fold differences is > 0 **and** at least 4 of the 5 folds are > 0.
    - "Hurt": the mirror image.
    - Otherwise: "not shown".
    - (With 5 signers, a permutation test cannot go below p = 0.0625, so no p-value decides anything.)
- **Reported but not deciding:**
  - The approximate two-way bootstrap interval of the mean.
  - `pak_loso − pak_ctrl`.
  - 100-way top-1 and top-5.
  - The share of top-1 guesses on the 10 words (over-guessing check).
  - The same contrast on clear6.
  - The B runs' scores on the HFAD and Hassan clips of these 10 words (does a gain carry over to other recordings?).
  - `pak_ctrl` vs the saved J checkpoints, only as a reproducibility check. Those were trained at commit 21cb5b5 and stored in fp16, so B numbers are never compared with Version A numbers.
- **Wording of any result:** "within PakSign (same lab and phone, same point extraction, same sign variants), adding 4 other signers' clips of a word changed a new PakSign signer's 10-way accuracy by X". It is not a general claim about classroom signers.

## 5. Guards

- **`tests/test_paksign.py` checks:**
  - only `pak_loso_*` use PakSign clips for training;
  - each `_minus_Pk` list holds no clip of Pk;
  - the test list holds only the 10 frozen words, 248 clips;
  - `pak_dup` holds only dictionary takes;
  - `paksign_grid.yaml` matches `m6_joint_grid.yaml` apart from the listed keys.
- **The analysis refuses to score a run on a signer in its `train_clips`.**
- **Use limit:** PakSign is scored once for Version A and once for Version B. Any further scoring (for example a future FDMSE-pretrained model) needs a dated addendum here first. Nothing is tuned or selected on PakSign scores.
- **Afterwards:** once this test is reported, PakSign may be added to training for the final model, and it is no longer a test set.

## 6. Known limits (stated now)

- Only 10 words and 5 signers, so all intervals are wide and only large effects can show.
- **Version A is optimistic for classrooms.** The PakSign signers are non-experts whose clips were checked against the same psl.org.pk dictionary we train on (paper, section 3.3), so their signing is close to our training source.
- **"come" and "difficult" look almost the same in 2D skeletons,** so expect confusion between them.
- **Some words are weaker matches:** "tomorrow", "you" and "night". The clear6 subset shows how much they matter.
- **PakSign points come from the authors' MediaPipe set-up** (version and complexity unknown) and have no face points. A low score may partly reflect that, not only new signers.
- **The same-sign check was visual, on skeletons.** A PSL-fluent check is still owed.
- **The square-frame geometry is inferred,** not stated by the authors.

## Addendum 1 (29 Oct 2026, written BEFORE any model was scored on PakSign)

- **"nice" is added as our "good" (8037).** Ali (team) says nice and good share one PSL sign; the skeleton check agrees (hand at the chest in both).
  - `configs/paksign_words.csv` now has 11 words with decision "use".
- **Everything that said "10 words" now means these 11 words:**
  - test clips: 273 (248 + 25 "nice");
  - the "10-way" metric is now **11-way** (logits restricted to the 11 classes);
  - LOSO training lists: 218–220 clips;
  - `pak_dup`: about 20 dictionary-take copies per word.
- **clear6 is unchanged.**
- The decision rule, the guards and the use limit are unchanged.

## Addendum 2: freeze (29 Oct 2026, BEFORE any model was scored on PakSign)

Code commit 58ba9f1. SHA-256 of each frozen file (line endings normalised to LF). `scripts/paksign_eval.py score`
refuses to run if any of these change. The dry check (plan section 2, step 7) passed: 273 clips, 11 words, all in
the model's classes, no model run. The grid dry run loads every list (21 runs).

- `configs/paksign_words.csv` sha256 `996a31bcb63be228c18064c45c0c1ae44224cbbeb391b37b88f44634f0bd50fc`
- `configs/paksign_test.csv` sha256 `bbf42cee4ccf83aa4165808cb03eb8a6637cb511bbe54758cd2c045b8edc7a57`
- `configs/paksign_train_minus_P1.csv` sha256 `1f3881b2f8dc93f267749568a880cde43fd07d2e97a62c738e23e654051639e4`
- `configs/paksign_train_minus_P2.csv` sha256 `9f18d4bc134cc02ccdda571e2c5bb62e0d600f59cbf16998cdaa86290fc716f5`
- `configs/paksign_train_minus_P3.csv` sha256 `b224b362b930f7cec61375c62f6d7c3c01fe55e154355109f793b84cad3a3fbf`
- `configs/paksign_train_minus_P4.csv` sha256 `79f4609a8067bd9cf4ff216a6887e74040e7e731a9e1bb1af9144dc2765285f0`
- `configs/paksign_train_minus_P5.csv` sha256 `154934c790a2cfe69e491e67b252226d05b6ff3d4a5c97135621569865bb4cd0`
- `configs/paksign_dup_takes.csv` sha256 `469cbe529b2a4ffd1c4db7e69b9409606c9277e404830af8664d9318f7d1bf0b`
- `configs/experiments/paksign_grid.yaml` sha256 `c1cf91720ff4e6196fa87c3cb373c244783ea42f4cc3222473d1d5fbff24e037`
- `scripts/paksign_to_npz.py` sha256 `e01461c42f8da7acce59b488384589079562fca293ab6dd0d5a9e63acccaa6a3`
- `scripts/paksign_make_sets.py` sha256 `034c32cf11ee6092fedfabe79fd42d67eabce7419fbcb8425c260349d9c8b715`
- `scripts/paksign_eval.py` sha256 `005cf5daa595edceddde85cf4e1fa569f33aa0de5637281858cfd65b6dcc0e72`
- `scripts/paksign_stats.py` sha256 `417336bf91fb25cf618ec2dc5918bebe04d9700d480ab541bcb28799d29121e8`
- `scripts/paksign_kaggle_run.py` sha256 `f38680053ebcff81a64cd7d7a55dd7bdd038faf9f2a5772a267743449c3d5f7d`
- `scripts/paksign_kaggle_kernels.py` sha256 `8a35c37635fee92c0b0723cb96e960a6ac37f87d411db222c7a97de75465c9d1`
- `tests/test_paksign.py` sha256 `30bd3869138e70c1ece5a75f4f6c4b4d2c12596a1d722dd24d619af7780ab194`

## Addendum 3: third use as a test set (30 Oct 2026, before the score)

- PakSign (273 clips, `configs/paksign_test.csv`, unchanged) is used once more, as a **test set only**, by the FDMSE
  pretraining experiment: `docs/ml/FDMSE_PRETRAIN_PLAN.md` (frozen there in its own Addenda 1-2, its own scorer
  `scripts/fdmse_stats.py`). No PakSign clip is trained on (grid `configs/experiments/fdmse/fdmse_grid.yaml`, guard
  `tests/test_fdmse.py::test_no_config_anywhere_trains_on_paksign`).
- Nothing in Addendum 2's frozen files changes; Version A and B results stand as reported.
- After this use PakSign may still go into final training, after which it is no longer a test set.

## Addendum 4: look-back at the FDMSE result (31 Oct 2026, after the FDMSE score)

- **Why:** the FDMSE plan's frozen rule found J2 (FDMSE added to pretraining) HURT on PakSign: top-1 about half of J's.
  This look-back tries to explain why. It is descriptive only.
- **What it uses:**
  - the saved PakSign predictions and logits of the 21 FDMSE fine-tuning runs (no new model is scored);
  - point statistics (framing, body size, hand use, mirroring, clip length) of PakSign clips, compared with FDMSE,
    HFAD, Hassan and the dictionary.
- **What it does not do:**
  - no model is trained, tuned or selected on it;
  - no PakSign clip is trained on;
  - the J-vs-J2 decision was already made by the frozen rule and does not change.
- **If it finds a processing bug in the FDMSE data:** any fix and rerun get their own plan and a new dated addendum.
- Nothing in Addendum 2's frozen files changes.

## Addendum 5: fourth scored use as a test set (1 Nov 2026, before the score)

- PakSign (273 clips, `configs/paksign_test.csv`, unchanged) is used once more, as a **test set only**, by the
  Spreadthesign fine-tuning experiment: `docs/ml/SPREADTHESIGN_FT_PLAN.md` (frozen in its own Addendum 1, with its own
  scorer `scripts/st_stats.py`). It is one of 3 test sets there (with HFAD and Hassan), each weighing a third of the
  primary summary.
- No PakSign clip is trained on: grid `configs/experiments/st/st_grid.yaml`, guards
  `tests/test_st.py::test_grid_passes_the_paksign_guards` and the recursive
  `tests/test_fdmse.py::test_no_config_anywhere_trains_on_paksign`.
- The Spreadthesign plan was written expecting this to be "Addendum 4". That number went to the FDMSE look-back on
  31 Oct, so this is Addendum 5 (the plan and its scorer were updated before the freeze).
- Earlier scored uses: Version A, Version B, FDMSE. Addendum 4 scored no model (saved predictions only).
- Nothing in Addendum 2's frozen files changes. Version A, Version B and the FDMSE results stand as reported.
- After this use PakSign may still go into final training, after which it is no longer a test set.

## Addendum 6: fifth scored use as a test set (23 Nov 2026, before the score)

- PakSign (273 clips, `configs/paksign_test.csv`, unchanged) is used once more, as a **test set only**, by the
  person205 experiment: `docs/ml/HFAD_REP_PLAN.md` (frozen in its own Addendum 1, with its own scorer
  `scripts/rep_stats.py`). It is one of the two counted test sets there for the training questions Q3 and Q5 (with
  Hassan), each weighing half of the primary summary, and one of the test sets reported for Q4.
- No PakSign clip is trained on: grid `configs/experiments/rep/rep_grid.yaml`, guards in `tests/test_rep.py` and the
  recursive `tests/test_fdmse.py::test_no_config_anywhere_trains_on_paksign`.
- Earlier scored uses: Version A, Version B, FDMSE, Spreadthesign. Addendum 4 scored no model (saved predictions
  only).
- Nothing in Addendum 2's frozen files changes. The earlier results stand as reported.
- After this use PakSign may still go into final training, after which it is no longer a test set.

## Addendum 7: sixth scored use as a test set (23 Nov 2026, about 15:35 PKT, before the score)

- PakSign (273 clips, `configs/paksign_test.csv`, unchanged) is used once more, as a **test set only**, by the
  phone-gap diagnostic: `docs/ml/PHONE_GAP_PLAN.md` (frozen in its own Addendum 1, with its own scorer
  `scripts/gap_stats.py`).
- **What is scored:** the six saved `ctrl` models of the person205 run (no training), locally, on the 273 clips in
  exactly 5 versions: unchanged, cut to the sign, short hand gaps filled, smoothed, and smoothed + cut. No parameter
  value is set from a PakSign score (every parameter comes from non-PakSign evidence or from PakSign's points only),
  but the choice of which factors to look at was made knowing the correlations of Addendum 4's look-back (model J's
  per-clip correctness against clip length, wrist position and hand loss). Scored once; nothing is tuned or selected
  afterwards.
- **Point statistics** of PakSign (no model) set the strength of the transforms applied to the clean test sets
  (HFAD, Hassan, person205). Per-clip PakSign numbers stay local; only aggregate numbers are frozen.
- No PakSign clip is trained on. No model is trained.
- Earlier scored uses: Version A, Version B, FDMSE, Spreadthesign, person205. Addendum 4 scored no model.
- Nothing in Addendum 2's frozen files changes. The earlier results stand as reported.
- After this use PakSign may still go into final training, after which it is no longer a test set.

## Addendum 8: seventh scored use as a test set (23 Nov 2026, about 17:20 PKT, before the score)

- PakSign (273 clips, `configs/paksign_test.csv`, unchanged) is used once more, as a **test set only**, by the
  arm-position augmentation experiment: `docs/ml/ARM_AUG_PLAN.md` (frozen in its own Addendum 1, with its own
  scorer `scripts/arm_stats.py`).
- **What is scored:** 36 new fine-tuning runs (6 arms × seeds 0-5, checkpoint J) on Kaggle, each scored once on the
  273 clips in exactly **two versions**: unchanged, and cut to the sign with rule R1 (start / end frames frozen in
  `configs/arm_test_paksign_cut.csv`, computed from PakSign's points only, as the phone-gap diagnostic's "trim"
  variant). Scored once; nothing is tuned or selected afterwards.
- **PakSign points shape one training arm:** `arm_pak` moves the elbows of dictionary training copies toward
  PakSign's median rest elbow position (aggregate medians already frozen in
  `results/analysis_phone_gap/calibration/params.json`). This arm is labelled "tuned to the test set's points" and
  cannot change the recipe on its own. `arm_sym`'s range was chosen from the size of that offset only.
- No PakSign clip is trained on. Per-clip PakSign numbers stay local; only aggregate numbers are reported.
- Before the freeze, two 1-epoch local smoke runs (CPU, checks of clip counts) loaded and scored PakSign as part of
  the trainer's normal end-of-run evaluation. The builder saw the first run's chance-level table by accident and
  used nothing from it; the second run's output was not read (only its clip-count lines). Both outputs were deleted.
- Earlier scored uses: Version A, Version B, FDMSE, Spreadthesign, person205, phone-gap diagnostic.
- Nothing in Addendum 2's frozen files changes. The earlier results stand as reported.
- After this use PakSign may still go into final training, after which it is no longer a test set.
