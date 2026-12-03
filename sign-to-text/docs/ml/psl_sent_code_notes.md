# PSL sentence model, stage A: code notes (1 Dec 2026)

Code for `docs/ml/PSL_SENTENCE_PLAN.md` v2, stage A only. Package `rumooz_ml/psl_sent/`, scripts in
`scripts/psl_sent/`, fold files in `configs/psl_sent/folds/`. Every external file, column and field name is in
`rumooz_ml/psl_sent/schema.py` (change names there only).

## How to run (Windows paths shown; on Kaggle use `python -I` and the attached paths)

| Step | Command | Writes |
|---|---|---|
| (a) pack the points | `.venv\Scripts\python -I scripts\psl_sent\pack_points.py` (refuses until all 3 x 788 files exist and the clip index has a row with the same `n_frames` for each; `--sample 30 --out <tmp>.npz` for a check) | `kaggle_upload/psl_sent/psl_sent_points_v1.npz` + `..._manifest.csv` (SHA-256 per source file) |
| (b) make the test lists | `.venv\Scripts\python -I scripts\psl_sent\make_test_lists.py` (exit code 2 = sentence file missing, test 2 not written) | `configs/psl_sent/folds/*` |
| (c) timing run (sets N) | `python -I scripts/psl_sent/train_run.py --timing --minutes 20 --batch 32 --max-len 600 --workers 2 --points <pack> --sentences <jsonl> --folds-dir <code>/configs/psl_sent/folds` | prints `TIMING {...steps_done...}`; model deleted |
| (d) the grid | `python -I scripts/psl_sent/run_grid.py --steps N --batch 32 --max-len 600 --points <pack> --sentences <jsonl> --folds-dir <code>/configs/psl_sent/folds --out /kaggle/working/psl_sent_runs` | one folder per run + `logs/`, `grid_status.json` |
| (e) score | `python -I scripts/psl_sent/score_runs.py --runs <runs folder>` | `results.json`, `RESULTS.md` |

One run by hand: `train_run.py --arm S --fold 1 --seed 0 --steps N --batch 32 --max-len 600 --points ... --sentences ... --out <runs>/S_fold1_seed0`.
Exit codes of `train_run.py`: 0 done, 2 refused (a test list is missing, checked before training; or timing
without a GPU), 3 technical failure (repeated by the grid, at most `--retries` = 2 times), 4 a leak guard fired
(never repeated). Use the same `--batch`, `--max-len`, `--workers` (default 2) and `--amp` setting in (c) and
(d). `run_grid.py --gpus auto` refuses when it finds no GPU. `score_runs.py` refuses (exit 2) a smoke-model run,
runs whose steps / batch / max length / amp / vocabulary size differ, and runs whose input hashes differ (point
pack, code, fold files, and the sentence file for S and SM). Each run records how many examples were drawn again
for being longer than `--max-len` (`redraw_counts` in `settings.json`) and, for S and SM, the contained-run counts
(`sentence_counts.contained_runs`), which `RESULTS.md` lists. The pack holds only the 49 points: every other x, y
and every visibility outside the 7 body points is NaN. The sentence file's sign list is read from the field
`lemmas` (first of `schema.SENT_GLOSS_FIELDS`).

## Choices I made where the plan is open

- **Folds:** fold 1 = test person `hfad_m1` ("different framing"), fold 2 = person205, fold 3 = person255 (the
  order the plan lists them). So the timing run and the seed check use the `hfad_m1` fold.
- **Vocabulary:** the 788 `hfad_index.csv` glosses minus the 13 sentence entries = 775, in that file's order;
  output 0 = CTC blank.
- **Missing rule:** visibility test skipped for files without `vis`; a hand is found only as a whole (all 21 points).
- **Geometry:** centre = clip MEDIAN of the shoulder midpoint (frames with both shoulders found), scale = clip
  median shoulder width, both on the whole clip (also when only a cut part is used). If no frame has both
  shoulders found: shoulders failing the missing rule are used anyway; if there are none at all, or the median
  width is below 0.02 picture heights (real minimum 0.117), centre = mean of the found points and width = 0.3
  picture heights (recorded as `width_case`). A coordinate that is NaN or infinite counts as not found.
- **Hand size** for the hand-relative copy: largest wrist-to-point distance in that frame (values in -1..1). The
  wrist-to-middle-finger-base distance was tried first and gave values above 80 for edge-on hands in real clips.
- **Time:** time stamps used when finite and strictly increasing, else frame / fps; 25 fps grid from the first
  to the last time stamp; tie in "nearer frame" goes to the earlier frame. Cut points (original frames) are mapped
  to 25 fps frames by their time stamps after resampling the whole clip.
- **Cutting:** `segment_ok = 0` -> whole clip (the "uneven_runs" range of the clip index is not used). A one-sign
  example in arm S is first and last at once, so it is whole.
- **Joining:** n = 2 + round(3 x d), clipped to 2..8, d = largest distance (shoulder widths) that a hand's wrist
  travels from the last frame of one sign to the first frame of the next (hand wrist; body wrist if the hand is
  missing; hands missing at either end ignored). A point missing at either end stays missing; a hand is
  treated whole.
- **Who signs:** applied to every training example of every arm (W, R, S, SM): with probability 1/2 one training
  person for all signs, else a person per sign.
- **Random-order sequences** (R: 1..6 signs; S mix: 1..8 signs): signs drawn uniformly WITHOUT replacement; a draw
  that equals a banned sequence is drawn again. Sentence file lines that are banned, have a word with no sign, or
  are not 1..8 signs long are dropped at load (counts in `settings.json`); `BanList.check` then raises on any
  emitted sequence that is banned (defence in depth).
- **Augmentation values the plan leaves open** (`compose.AugConfig`): shift +-0.2 shoulder widths; jitter sd 0.01
  shoulder widths; hidden hand with probability 0.3 for 5..25 frames; shoulder collapse ("rarely") probability
  0.05, 1..8 frames, both shoulders moved to their midpoint and still flagged found; hand swap probability 0.05,
  2..6 frames; speed, size, rotation, shift and jitter on every example; bottom crop: a body point below the edge
  becomes missing, and a WHOLE hand becomes missing when its wrist is below the edge (the plan says "every point
  below it"; since a hand is found or missing as a whole, the whole-hand-by-wrist rule is the reading). Order: speed per sign, join, crop,
  mirror, collapse, swap, hidden hand, size + rotation + shift, jitter.
- **Maximum length:** an example longer than `--max-len` frames (25 fps) is drawn again (up to 200 tries).
- **Model:** Conv1d kernel 5 stride 2, sinusoidal positions, 6 pre-norm layers, width 256, 4 heads, feed-forward
  1024, GELU, dropout 0.1, final LayerNorm; 5.3 M numbers with 775 signs (checked by a test when torch runs).
- **Training:** AdamW weight decay 0.01; ramp-up over 5% of the steps, then cosine to zero; gradient clipping 1.0;
  CTC with `zero_infinity`; float32 unless `--amp`. Arm SM: masked rebuilding on arm S's example stream (phase 1),
  at least 30% of the frames hidden in stretches of 5..15 plus 1..2 stretches of 5..15 frames with one whole hand
  hidden; loss = mean squared error on the hidden entries; then a fresh optimiser and N CTC steps on exactly the
  examples arm S sees with the same seed.
- **Example seeding:** example i of a run uses `default_rng([seed, phase, i])`, so data does not depend on the
  number of loader workers.
- **Test 2:** the same 1,000 written and 1,000 random lists for all folds (seed 20261201); written sentences drawn
  from the unique usable sentences (with replacement only if fewer than 1,000 exist); each random-order sentence
  has the length of its written partner, signs without replacement.
- **Test 3 "right sign as the only output":** the decoded sequence equals exactly `[sign]`.
- **Unscored sentences:** only the held-out person's 3 are decoded and listed.
- **Scoring:** "X beats Y" requires the bootstrap 95% range of WER(X) - WER(Y) to lie entirely below 0. Bootstrap
  seed 0. If the seed-1 run is missing, the seed check counts as failed and every comparison is "cannot tell".
  Reference lines are computed on every WER test's own references (strict and lenient). Lenient: glosses in the
  family table are replaced by their family, other glosses stay themselves.
- **No model file is saved** (research-only models; nothing to reuse by mistake).

## Not tested / limits

- The torch tests (`tests/test_psl_sent_torch.py`, 9 tests) ran on the laptop's CPU on 1 Dec 2026 with the
  smoke model and `--workers 0`: all passed. Data loader worker processes (`--workers 2`, the default) were
  never run.
- `run_grid.py` is only tested for its run list; its process queue and retry loop were not run locally (one python
  process at a time on the laptop). GPU and `--amp` paths were never run.
- The sentence file and the final clip index for `hfad_m1` did not exist when this was written; `make_test_lists.py`
  and the loaders are written against `schema.py` (`SENT_GLOSS_FIELDS`: a list or space-separated string of
  HFAD glosses).
- The pack is about 30 MB (estimate from a 30-file sample: 0.4 MB); the browser upload limit in the Kaggle runbook
  is 10 MB per file, so upload it with the Kaggle CLI or split it.

## Stage A2 (Addendum 4 of the plan): arms S2 and S2M

- **What changes:** only the inner boundaries of multi-sign examples of arms S2 / S2M. Each clip gets a TIGHT cut
  (`rumooz_ml/psl_sent/tight.py`), computed from that clip alone on the raw packed points before augmentation:
  pose-wrist height above the shoulder line in shoulder widths; a wrist that is detected but missing by the
  missing rule of `features.found_mask` (outside the picture, or visibility < 0.5) is placed AT THE BOTTOM EDGE
  of the picture (y = 1) for that frame (decision of 1 Dec, before any A2 result); a wrist not detected at all
  has no height; rest = median of the frames with a height outside [sign_start, sign_end] when there are at
  least 3, else the 10th percentile of the hand's heights; top = highest height inside the cut; the hand with the larger rise signs, the other counts when its rise is at least half of it; "up" =
  height >= rest + 0.60 x rise; tight = first..last up frame, clamped inside [sign_start, sign_end]; fallback to
  the existing cut (counted, with a reason) when the rise is not above 0, no frame is up, or fewer than 4 frames
  remain (own frame rate). Tight cuts are mapped to 25 fps frames by the time stamps and cached in memory; the
  pack file is unchanged.
- **Where it applies** (`compose.cut_tight_for_position`, mode `tight_smooth`): examples with 2 or more signs
  (written sentences and the random-order sequences of the mix): first clip [clip start, tight end], middle
  [tight start, tight end], last [tight start, clip end]. One-sign examples and clips with segment_ok = 0 are as
  in stage A. Everything else (choices, random numbers, in-between frames, augmentation, mix, model, schedule,
  tests and lists) is shared with S / SM; S2M pre-trains on S2's sequences.
- **Choice:** "the first sign keeps its start, the last keeps its end, as before" (Addendum 4) is read as in stage
  A: the clip's first / last frame, not sign_start / sign_end.
- **W, R, S, SM unchanged:** `tests/psl_sent_stageA_digests.json` holds digests of 20 examples per arm and seed
  (synthetic pack, two seeds; real pack, fold 1) and of test-2 sentences, recorded with the frozen compose.py
  (40097bfe...) before the edit; two tests assert that the current code reproduces them exactly.
- **Outputs:** `settings.json` of S2 / S2M runs has `tight_cut` (clips, tight, fallback, segment_not_ok, reasons,
  median tight length in own-rate and 25 fps frames).
- **Grid:** `run_grid.py --stage A2` = S2M, S2 x folds 1-3 seed 0 + S2 fold 1 seed 1 (7 runs); default stays A.
- **Scoring:** `score_runs.py --runs <A2 runs> --also <stage-A runs>`: W, R, S, SM read from the frozen stage-A
  outputs next to S2 / S2M in every table and comparison. Refuses when the A2 folder holds other arms; when the
  code differs within either group; when, across the two groups, any code file other than `compose.py`,
  `train_run.py` and `tight.py` differs, or pack, vocab, banned list, fold files, sentence file, steps, batch,
  max length, amp or vocabulary size differ. Without `--also` it refuses any S2 / S2M run. Two seed gates: a
  comparison between two stage-A arms is gated by the S seeds (stage-A runs), one that involves S2 or S2M by
  the S2 seeds; both are shown, and the "S does not beat W" sentence follows the stage-A gate. RESULTS.md adds
  per group "same code in every run of this group", the files the code differs in, each A2 run's tight-cut
  counts, the two questions of Addendum 4 and the pooled missing signs on test 1 for every arm.
- **Real pack (no model), 3 x 775 single-sign clips, with the bottom-edge decision:** tight cut for all 2,325,
  no fallback. Per signer, median existing / tight cut, median and 5th percentile of tight / existing, shortest
  tight cut: hfad_m1 1.88 s / 1.20 s, 0.67, 0.32, 6 frames (0.24 s); person205 1.77 s / 1.17 s, 0.70, 0.35,
  9 frames (0.30 s); person255 2.14 s / 1.40 s, 0.69, 0.32, 8 frames (0.27 s). (Before the decision hfad_m1 was
  at 0.92 s with 2 fallbacks, because his resting wrist is below the picture in almost every clip.)

## Stage B (Addendum 7 v2): files named b_*; stage A / A2 files untouched

**Order of the scripts** (all re-runnable; run the chain again after every new dictionary chunk):
1. `scripts/psl_sent/b_clip_index.py` -> `data/manifests/psl_b_clip_index.csv` (+ `_summary.json`): one row per
   usable clip. Dictionary videos are read straight from the chunk zips
   (`data/raw/kaggle_extract/chunks/*/out/psl_dict_points__*.zip`, `zip:<zip>!<member>`); a chunk copy wins over the
   100 older files. Each video is split into its two repetitions (`b_reps.split_dictionary`, using the data
   helper's `psl_data_common.segment_sign`, not edited); not exactly two clear raised stretches -> one row
   `reps_unclear`. psl.org.pk sentence videos: two groups at the longest rest (`split_sentence`). Single signs only
   of word-table kind word / number / letter.
2. `b_vocab.py` -> `configs/psl_sent/b_vocab.json` (tokens sorted; output index = position + 1; per token the clips
   per source; label tokens without a single-sign clip; the FREEZE GATE on the CSLR label lemmas).
3. `b_pack.py` -> `kaggle_upload/psl_sent_b/psl_sent_b_points_v1.npz` + `_manifest.csv` (SHA-256 per source):
   frame range applied, resampled to 25 fps at pack time (flags / visibility by the nearer frame), 49 points only,
   float16, streamed (append to raw files, then .npy entries in a deterministic zip). Readable with `pack.PointsPack`.
4. `b_crosscheck_reps.py` -> `data/manifests/psl_b_reps_crosscheck.json` (teammate's pslv4 split).
5. `b_make_test_lists.py [--pair-sample 200000]` -> `configs/psl_sent/b_folds/` (`b_sets.json`, `b_test2.json`,
   `b_test5.json`, `b_pairs.json`). Stops if the new words computed from the label file differ from the plan's.
6. Kaggle: `b_train_run.py --timing --minutes 40` (arm B1, R1, no test loader) -> N; `b_run_grid.py --steps N`
   (6 runs); then `b_score_runs.py --runs <dir>` (also writes `configs/psl_sent/fesf_cslr_twins.csv`).

**Choices made where the plan was open:**
- Repetitions: "clean" = exactly two raised stretches of similar length (shorter >= 0.5 x longer); the video is
  cut in the middle of the rest between them and each half is cut again by the same rule. A clip's extent
  includes its rest (from the video edge / the middle of the rest); `sign_start/sign_end` mark the signing part.
  For a `reps_unclear` row the signing part runs from the first to the last raised stretch.
- psl.org.pk sentences: two groups at the longest gap between raised stretches, clean when the groups last
  similarly long; inside a group the signing part is first to last stretch (hands may drop between signs).
- CSLR clips: whole file; the signing part from the rule (repeats = False); 160 clips have `no_rest_seen` and keep
  the whole file. Folder -> sentence number from `cslr_glosses.csv` for every clip (handles `SS629`).
- HFAD single signs: the stage-A clip index cut points; HFAD real sentences: label = the lemmas of their sign list.
- Vocabulary: name-or-brand rows (brands, famous people, the Islamic name signs, 8 HFAD) are left out of the
  index altogether; tokens sorted, so a new chunk can only add tokens.
- Test 2: 20 % of each of the 14 sentences' clips, drawn once (seed 20261202, round, at least 1); a B1 run uses
  the lists of its 11 training sentences. Test 5: one video per lemma (first by name) among cleanly split
  dictionary videos whose lemma is in no CSLR label; 300 drawn (seed 20261203); its second repetition is held
  out of EVERY run. Both lists change while chunks arrive: freeze them after the last chunk.
- Written sentences: a pool file per seed (100,000 sentences) made on the laptop from
  `sentences.iter_sentences("b-<seed>", vocabulary = the writer's vocabulary restricted to lemmas with a clip
  usable inside a sentence)` (see below); an example draws one by its own random number (deterministic with loader
  workers). Dropped and counted: a banned run, an exact HFAD sentence, a lemma without such a clip. B0 and B1 with
  the same seed share the pool.
- Random-order sequences: 1 to 8 different lemmas, drawn again if they contain a banned run; single signs: a lemma
  uniformly, the whole clip. Clip per sign: uniform among that lemma's training clips (any person, any
  repetition). Stitched examples keep the stage-A per-sign speed 0.7 to 1.4; real clips get one 0.8 to 1.25.
- Mix: B1 draws "real" with probability 0.3, otherwise the B0 mix 0.6 / 0.2 / 0.2 (so 0.42 / 0.14 / 0.14).
- Scoring: content WER removes the label's own opening (`what you` or `what`) from the label and, when it starts
  the output, from the output. New-word recall counts a new word as found anywhere in the output. "Best fixed
  answer of all" is searched over the empty answer and every unbroken run inside the 14 labels. B.5 average
  difference = mean over the B0 runs of their three-sentence average minus the same for the B1 runs. R3's
  average leaves sentence 14 out (it is listed apart). Twins: English-word overlap (Jaccard, crude stemming);
  used only when the score is at least 0.5 and the match is the only best one.
- Test 3 word spotting: recall over guessed words that are output tokens; precision over all output words.
- The model file `model.pt` holds the state dict, the token list, the settings and the model arguments, and loads
  with `torch.load(weights_only=True)`.

**After the blind code review ("fix, then freeze", 2 Dec 2026):**
- ONE command rebuilds every input: `scripts/psl_sent/b_rebuild_all.py` (clip index, vocabulary, pack, cross-check,
  lists and twins, sentence pools; stops at the first failure; prints counts, the freeze gate and SHA-256 of every
  output; exit 3 when the gate is not passed).
- Run start (`b_train_run.py build()`, exit 2, nothing written): refuses when `b_sets.json` was made from another
  pack, a test-2 / test-5 id is not in the pack, `b_vocab.json["index_sha256"]` differs from the pack's
  `info["index_sha256"]`, the freeze gate is not passed (every arm), the sentence pool file was made for another
  vocabulary or pack, a list is missing, a label token is outside the vocabulary, the output folder holds other
  files, or `--amp` is given without `--force-amp` (also in the grid).
- Lemmas: the HFAD sign `me` is `i (me)` (`b_data.LEMMA_ALIASES`, applied in the clip index and to the writer's
  lemmas). The ban is expanded over `b_data.SYNONYMS` (`i (me)` = `me` = the letter `i`), so `me house come`,
  `i house come`, `what me water drink go` ... are banned; the 10 HFAD real sentences (lemma sequences) are banned
  as whole sequences only (as in stage A), in the writer pool and in random-order sequences.
- Sentence pools: built ONCE per seed on the laptop (`b_sentence_pool.py`, seeds 0 and 1, 100,000 each; refuses
  unless the writer's vocabulary mode is `word_table`) into `configs/psl_sent/b_pools/b_pool_seed<k>.json.gz` with
  the SHA-256 of the vocabulary, pack and clip index; runs read the file (its SHA-256 is in `inputs.json`).
  `b_pairs.json` holds the allowed-pair counts over the 200,000 sentences of both seeds.
- Pack: the missing rule (`features.found_mask`) is applied on the source frames before the 25 fps resampling;
  a test checks that features from the pack equal features from the source file (same flags, points within
  0.05) for clips of all five sources. `segment_ok = 0` for rows flagged `segment_not_ok`, `rep_cut_unsure` or
  `reps_unclear` (such clips are used whole at inner joins).
- A dictionary video that did not split (one row holding both repetitions, `reps_unclear`) is used only as a
  single-sign example, never inside a written or random-order sequence; the pool's lemmas are the lemmas with at
  least one clip usable inside a sentence.
- `model.pt` is saved straight after training, before decoding.
- Twins: written by `b_make_test_lists.py` before training; a match is used only when its score is at least 0.5
  and it is the only best match (so sentence 2 with two tied twins, 9 at 0.33 and 13 have no twin used).
- The scorer prints the B.5 numbers also for R2 and R3 (one B1 seed, marked as a check) and the exact and
  memorised shares as the plain per-sentence average next to the pooled share.

**After the last chunk (2 Dec 2026, before the freeze; Claude, not the code helper):**
- `b_clip_index.py dict_sources()`: an older file is dropped when a chunk holds its word id in the same category.
  Six older files (`first`, `student`, `teacher`, `do`, `wait`, `walk`) were bit for bit the chunk's `_v1` file
  under another name, so the same video was in the index twice; `teacher` was in test 5 with its twin in training.
- `b_identical_videos.py` (record only) -> `configs/psl_sent/b_identical_videos.csv`: 28 groups of dictionary
  videos with identical points although the site gives them different video addresses (7 with the same lemma, 21
  with two lemmas, mostly one place name written two ways). Nothing is removed; see Addendum 8 of the plan.
- The Kaggle bundle (code zip) also needs `data/manifests/psl_word_table.csv`, `psl_clip_index.csv`,
  `hfad_index.csv` and `data/raw/slt_parallel_texts/pk-sentence-mapping.json` (found by running the trial from an
  unpacked copy of the zip, outside the repository).
- Real-data trials from the unpacked bundle (2-layer test model, CPU): timing mode, B1 on R1 and B0 all finish;
  B1 R1 has 407 real training clips (509 clips of the 11 training sentences minus 102 of test 2) and draws real
  examples 3 times in 10.

**3 Dec 2026 (Claude; plan Addenda 10 and 11):**
- `b_compose.py`: real examples are varied strongly (time warp, pairs of real clips, a real clip plus stitched
  signs, wider whole-example settings); `held_ban` keeps held-out labels out of joined examples. Reviewed blind
  after the fact: sound. `test_real_examples_frames_follow_the_label` ties frame order to label order.
- Kaggle: an uploaded `.zip` is unpacked, and so are the `.gz` files inside it. The code archive is therefore
  uploaded as `psl_sent_b_code.bin` and unpacked by the driver, which checks its inputs first. The driver's
  stage `cpu_rehearsal` runs the whole path without GPU in a few minutes; `both` runs the timing run and the six
  runs in one session. The GPU path and the loader workers (2 per run, two runs at a time) worked.
- **`b_predict.py`: point files -> what a trained model says** (same steps as a test clip). Checked: for 7
  held-out CSLRPSL2024 clips it prints exactly the outputs the Kaggle run saved; and from 3 of those videos,
  extracted again with `extract_tasks_plain.py` (about 3 s per video), it prints the same sentences. So a new
  recording can be tried with two commands (extract, then predict).

**Not tested / limits:** `b_run_grid.py` beyond the six runs; the real sentence writer only through
`b_make_test_lists.py` and the trials (the torch tests use a fixed pool); `b_predict.py` only on CSLRPSL2024
clips (not on a phone recording).

## Stage C (real-word mixing): plan Addendum 12; files named c_*; stage A, A2 and B files untouched

**Files.**
- `rumooz_ml/psl_sent/c_compose.py`: `CComposer` (arm C1, a subclass of `b_compose.BComposer`, which is NOT
  changed: arms B0 and B1 make bit for bit the examples they made for the stage-B results; a test checks the
  SHA-256 of `b_compose.py` against Addendum 10 and that B0 / B1 built by the stage-C script equal those built by
  `b_train_run.py`); reading and checking the pieces file (`read_piece_rows`, `ok_pieces`, `check_piece_rows`,
  `prepared_lengths`); set ALL (`sets_with_all`); test 6 (`build_test6`, `run_test2_keys`).
- `scripts/psl_sent/c_train_run.py`: one run, arms B0 / B1 / C1, sets R1 / R2 / R3 / ALL, `--pieces`. It imports
  the training loop, the model, the data class and the checks from `b_train_run.py` (not changed); own `build`
  and `decode` (test 6 added for every arm). No timing mode.
- `scripts/psl_sent/c_run_grid.py`: runs given as `ARM:SET:SEED:STEPS`, queued in that order, one process per GPU,
  resumable, logs and `grid_status.json` as `b_run_grid.py`; `--gpus 0` runs on the CPU; `--smoke-model` for the
  rehearsal.
- `scripts/psl_sent/c_kaggle_driver.py`: `STAGE` ("grid" or "cpu_rehearsal"), `RUNS`, `POOL_DIR =
  configs/psl_sent/c_pools`, `N_SENTENCES = 500000` at the top. Unpacks `psl_sent_b_code*.bin`, checks its
  inputs (the pools of the seeds used, the pieces file, the c_* and b_* scripts), then runs the grid.
- `scripts/psl_sent/c_eval_saved.py`: test 6 for saved models (also the stage-B models), CPU, one at a time.
- `scripts/psl_sent/c_score_runs.py`: numbers of every run found, with the stage-B numbers of the same set.
- `tests/test_psl_sent_c_core.py`: 9 tests (composer, leak rules, frame order, determinism, B unchanged, set ALL,
  test 6, the pieces checks, tiny C1 runs on R1 and ALL with the scorer and `c_eval_saved.py`, the grid queue).

**Commands** (Windows paths; on Kaggle the driver builds them):

    .venv\Scripts\python -I scripts\psl_sent\c_train_run.py --arm C1 --set R1 --seed 0 --steps 13829 --batch 32 ^
        --max-len 600 --pool-dir configs\psl_sent\c_pools --n-sentences 500000 --out <runs>\C1_R1_seed0
    .venv\Scripts\python -I scripts\psl_sent\c_run_grid.py C1:ALL:0:27658 C1:R1:0:13829 C1:R1:1:13829 ^
        C1:R2:0:13829 C1:R3:0:13829 --points <psl_sent_b_points_v1.npz> --pool-dir configs\psl_sent\c_pools ^
        --n-sentences 500000 --out <runs>
    .venv\Scripts\python -I scripts\psl_sent\c_eval_saved.py --runs <stage B runs> --models B0_seed0,B1_R1_seed0 [--set R1]
    .venv\Scripts\python -I scripts\psl_sent\c_score_runs.py --runs <runs> --baseline results\psl_sent\stage_b\results.json --out <dir>

The code archive for Kaggle (`psl_sent_b_code.bin`) must now also hold `configs/psl_sent/c_pools/` (seeds 0 and
1), `data/manifests/psl_c_pieces.csv` and the c_* files.

**Choices made where the brief was open:**
- A separate script `c_train_run.py` (not new options in `b_train_run.py`), so the file that made the stage-B
  results stays as it was; it also runs B1 on ALL and B0 (with test 6).
- C1's forbidden list is B1's (`forbidden_for_run(..., "B1", set)`), so C1 never loads more than B1 does. Set ALL
  is added in code to a copy of `b_sets.json`'s content (held out: none; training: the 14 sentence numbers of
  `cslr_glosses.csv`); the test-2 clips stay out through `b_test2.json` as for B1.
- Leak guard: `CComposer` raises `ForbiddenClipError` when a piece's clip is not one of the real training clips
  it was given, is on the run's forbidden list, or belongs to another sentence than the row says; and when a real
  training clip itself is on the forbidden list.
- Piece sentence: the redraw (held-out run, or exactly a training label) gives up after 200 draws with an error
  (never happened). "Exactly a training label" is compared without synonyms (piece words are label tokens).
- Mixed sentence: the 0.7 coin is drawn only for words that have training pieces; every part, real pieces
  included, gets its own speed from `cfg.speed` (0.7 to 1.4), as in the piece sentence. The pool sentences with a
  piece word are indexed once (a numpy array, small to send to loader workers).
- Pieces file checks at run start (exit 2, nothing written): every row's clip must be in the pack, a CSLR clip of
  the row's sentence, with `n_frames` equal to the prepared clip's length (computed from the pack's time stamps
  only, no points read, so held-out clips are not loaded at training time); ok rows must lie inside the clip and
  name the label's word at that position. Rows with ok = 0 (they hold start > end) are checked for their clip only.
- Test 6 is built for every arm. The run's test-2 clips: those of its training sentences (set R*: as test 2 of
  B1); all 14 sentences for set ALL and for arm B0. A draw is skipped (not redrawn in place) when it holds a
  banned run (the 14 labels with / without `what`, over the synonyms; not the HFAD exact sentences). Its id is
  `test6/<k>:<clip>@<start>-<end>+...`. `c_eval_saved.py` reads a model on its own set's test 6 (B0: ALL) or
  on `--set` for every model; any set is clean for any model (test-2 clips were never trained on).
- Scorer: smoke-model runs refused unless `--allow-smoke`; different inputs are printed as notes, not refused
  (the steps differ on purpose between ALL and R*). Test 5 "without twins" leaves out the items whose dictionary
  video is in a group of `b_identical_videos.csv` with `same_lemma` 0. Extra column (plan C.4): recall of the
  shared words of each held-out sentence (its content words that also occur in a training label; `what` and
  `you` left out). Arm B0 runs are scored on the held-out sentences of every set.
- Rehearsal: two runs (C1 on R1 and on ALL), 20 steps, with the 2-layer test model (the stage-B rehearsal used
  the real model for its runs).

**Real-data trials (3 Dec 2026, laptop, CPU, 2-layer test model, 20 steps, batch 8, no loader workers, pools of
`configs/psl_sent/b_pools` with 100,000 sentences; outputs not kept):**
- C1 on R1: 407 real training clips (as B1), 353 of them with usable pieces; **24 words with training pieces,
  1,331 pieces, per word min 16 / median 39 / max 277** (`what` 266, `you` 277; least: `come`, `house`,
  `school` 16); 51,683 of the 100,000 pool sentences contain a piece word. Decoded: test1 143, test2 102, test3
  452, test4 30, test5 300, test6 300 (test 6 uses 86 of the 102 test-2 clips, 24 words, 22 to 200 frames).
- C1 on ALL: 522 real training clips (652 minus the 130 test-2 clips), 449 with pieces; **30 words, 1,779
  pieces, min 16 / median 39 / max 373**; 53,650 pool sentences with a piece word. Decoded: test2 130, test3
  452, test4 30, test5 300, test6 300 (no test1); test 6 uses 105 of the 130 test-2 clips, 30 words.
- Example kinds in the 160 training examples (the same in both: the kind is the first draw of an example):
  piece_mix 46, piece_seq 33, written 27, real 17, single 13, random 10, real_pair 7, real_plus 7. Over the first
  1,500 example numbers of C1 on R1 (separate check): real kinds 19.1 %, piece_seq 24.9 %, piece_mix 26.4 %,
  stitched 29.7 %; no held-out run, no piece sentence equal to a training label, no piece of a test-2 or
  held-out clip; pieces are 4 to 76 frames (median 20).
- `c_eval_saved.py` on the saved stage-B models, test 6 of R1: B0_seed0 WER 97.6 %, 0 of 300 exact, 83 without
  an answer; B1_R1_seed0 WER 87.4 %, 0 of 300 exact, 15 without an answer.
- `c_score_runs.py` on the two trial runs with the stage-B baseline: tables written; the baseline numbers it
  prints agree with Addendum 11; test 5 "without twins" leaves out exactly `gulshan e iqbal` and `phuleli`.

**Not tested:** loader workers > 0 with arm C1 (the stage-B workers test is skipped by default here too); the
GPU path; the Kaggle driver itself (no rehearsal kernel was pushed); `configs/psl_sent/c_pools` (empty when
this was written: the trials used `b_pools`); the full-size model with C1 examples; `c_run_grid.py` as a real
subprocess (the test calls the training script in the same process).

## Word-order model (shallow fusion), 3 Dec 2026; new files only, nothing existing changed

**Files:** `rumooz_ml/psl_sent/lm.py` (trigram model over the CTC model's own 6,406 tokens, `<s>` / `</s>`),
`rumooz_ml/psl_sent/lm_decode.py` (CTC prefix beam search with shallow fusion, numpy / plain Python),
`scripts/psl_sent/lm_build.py`, `scripts/psl_sent/lm_eval.py`, `tests/test_psl_sent_lm.py` (45 tests, toy data),
`data/sentences/psl_lm_v0.npz` (3.3 MB), `results/psl_sent_lm_v0/` (`dev_grid.*`, `lm_eval.*`,
`lm_eval_rows.jsonl` with every output).

**Commands** (`<runs>` = `results/kaggle_alifsayali_rumooz-psl-sent-b_v2/psl_sent_b_runs`):

    .venv\Scripts\python -I scripts\psl_sent\lm_build.py
    .venv\Scripts\python -I scripts\psl_sent\lm_eval.py --runs <runs> --lm data\sentences\psl_lm_v0.npz --dev
    .venv\Scripts\python -I scripts\psl_sent\lm_eval.py --runs <runs> --models B1_R1_seed0,B0_seed0 ^
        --lm data\sentences\psl_lm_v0.npz --alpha 0.2 --beta 1.0 --beam 8

**Text:** only `data/sentences/psl_sentences_v0.jsonl` (field `lemmas`), not the `b_pools` / `c_pools` lists
(the 14 real sentences were removed from those on purpose) and no test label file. 999,081 sentences; 56,861
(5.7 %) left out because a lemma is not a model token (65 words; mostly `why`, `me`, `where`, `please`); every
100th line (line % 100 == 99) held back: 932,813 counted, 9,407 for perplexity. 5.85 M words incl. `</s>`;
5,339 of 6,406 tokens ever seen; 227,651 bigram and 887,514 trigram types.

**Smoothing:** interpolated absolute discounting with fixed values: trigram -> bigram -> unigram, discounts by
Ney's rule n1 / (n1 + 2 n2) of each order (D2 0.542, D3 0.648), the unigram mixed with a uniform floor of 1 %
over the tokens plus `</s>`. Every level sums to 1 (tested). **Held-back perplexity 22.3** (unigram alone 175.7).
The file holds the token list and its SHA-256; `lm_eval.py` refuses a model with another token list.

**Decoder:** score = log P_ctc + alpha log P_lm + beta x (number of words); `</s>` is added at the end. Only the
20 best tokens of each step (plus blank) are possible at that step. Paths to the same prefix are added ("sum").
Mode "max" keeps only each prefix's best path; with beam 1 and alpha 0 it equals greedy exactly (tested, and on
every real clip below: 2,775 of 2,775). The usual "sum" search with beam 1 is not always greedy (merged paths can
outweigh the best path): it differed on 3 of 2,775 clips, all stitched A.

**Tuning (once, not on a reported test):** development set = 300 new stitched sentences made like stitched test
A (pool seed 1 minus pool seed 0, training clips, no augmentation) with seed **20261217** instead of 20261203 and
no sentence in common with tests A or B; model B1_R1_seed0; beam 8. Greedy 9.25 % WER / 58.0 % exact; beam 8
alone 8.31 %; best **alpha 0.2, beta 1.0**: 4.59 % / 77.3 %. The best point is on the edge of the given grid
(smallest alpha, largest beta); the grid was not widened, so better values may exist outside it.

**Results with the frozen values** (WER % / exactly right %; "beam" = the same search without the word-order model):

| model | test | n | greedy | beam | fused |
|---|---|---|---|---|---|
| B1_R1_seed0 | stitched A | 300 | 9.3 / 58.0 | 8.6 / 60.0 | 5.3 / 73.7 |
| B1_R1_seed0 | stitched B | 300 | 59.3 / 7.0 | 58.7 / 7.3 | 75.7 / 1.7 |
| B1_R1_seed0 | test 2 | 102 | 2.9 / 93.1 | 2.6 / 94.1 | 3.4 / 91.2 |
| B1_R1_seed0 | test 1 | 143 | 57.0 / 0.0 | 56.4 / 0.0 | 54.1 / 0.0 |
| B1_R1_seed0 | test 5 | 300 | 16.3 / 83.7 | 16.3 / 83.7 | 27.3 / 72.7 |
| B1_R1_seed0 | test 6 (R1) | 300 | 87.4 / 0.0 | 86.6 / 0.3 | 87.3 / 0.0 |
| B0_seed0 | stitched A | 300 | 10.6 / 52.7 | 9.6 / 56.0 | 5.9 / 71.0 |
| B0_seed0 | stitched B | 300 | 66.1 / 3.3 | 64.6 / 4.3 | 79.7 / 0.3 |
| B0_seed0 | test 2 (its `cslr` rows of the 130 test-2 clips) | 130 | 92.2 / 0.0 | 92.0 / 0.0 | 90.5 / 0.0 |
| B0_seed0 | test 5 | 300 | 34.7 / 65.3 | 34.3 / 65.7 | 44.3 / 55.7 |
| B0_seed0 | test 6 (ALL) | 300 | 96.4 / 0.0 | 96.4 / 0.0 | 96.5 / 0.0 |

- Greedy reproduces the stored `hyp` of `decoded.jsonl` for 102/102 (test 2), 143/143 (test 1), 300/300
  (test 5) of B1_R1_seed0 and 130/130 (test 2), 299/300 (test 5) of B0_seed0. The one difference:
  `dict/26-clothes-accessories/1429-waistcoat#r2`, stored (Kaggle GPU) nothing, here (laptop CPU) `waistcoat`;
  most likely a near tie between blank and the sign that the GPU and CPU arithmetic break differently (not
  checked further). Test 6 greedy for B1_R1_seed0 (87.4 %) equals the earlier `c_eval_saved.py` number.
- The word-order model helps only where the sentence comes from the same writer (stitched A: deletions 90 -> 47,
  insertions 33 -> 4). It makes random-order sequences (stitched B) and single signs (test 5) clearly WORSE, and
  real sentences (test 2) a little worse for B1: single signs become other words that the text likes alone
  (`ammunition` -> `crockery`); the CSLR-only tokens (`cslr:deaf`, `cslr:mute`, `cslr:hearing-aid`, `cslr:food`,
  `cslr:or`, `cslr:soft-drink`) never occur in the text, get only the floor, and are dropped (`what you
  cslr:hearing-aid use` -> `what you use`). 18.5 % of the test-2 words of R1 and 10.7 % of the test-5 words never
  occur in the text. Test 1 improves a little (57.0 -> 54.1, substitutions 58 -> 26) but no sentence becomes
  exactly right. Beam search alone gives a small, consistent gain everywhere.
- Time per clip (laptop CPU, 2 threads): model 14 ms mean (max 81); beam 8 alone 8 ms; fused 13 ms mean, 11
  median, 65 max. The 15-point grid took about 19 ms per clip per point.

**Warning:** the text comes from our own sentence writer, the same writer whose sentences are stitched for test
A, for the development set and for training. A gain on stitched sentences is therefore partly built in: the
word-order model has seen the writer's grammar and many of the very word sequences (it is not a sign that
recognition improved). Real signers do not follow the writer's grammar or word choice, and the real-sentence and
single-sign tests above already show the cost. Do not use fused numbers as the headline for real signing.

**Not tested:** other alpha / beta outside the grid, other beam widths or top-k values; a word-order model that
also contains the `cslr:*` tokens or one built from other text; the 4-gram or other smoothing; seed-1 models and
B1 on R2 / R3; tests 3 and 4 (the brief did not ask); stitched tests for non-seed-0 models (not possible: they
trained on another pool); GPU decoding; whether the single stored-output difference is a GPU / CPU tie.
