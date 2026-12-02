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
