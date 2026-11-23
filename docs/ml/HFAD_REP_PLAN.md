# HFAD replication signer person205: test first, then training (v3, 23 Nov 2026)

Written before any model has seen a person205 clip and before any score. Ali asked for it on 23 Nov 2026: "explore
and make choices between whether to use this as training or test, maybe first one and then the other, so js make
sure u identify thoroughly first and then choose", and "you have the helm". He is offline while it runs, so this
plan is reviewed blind by Opus 5.5 (high), frozen (Addendum 1), and only then run. Ali reads the results after.

v1 had a blind review on 23 Nov: "run with fixes". All fixes are taken into v2 (review log at the end). v3 fills in
the Stage 0 results and the facts found while the code was built (change log at the end); no arm, list, test set or
rule changed from v2.

## 1. Background

- **The data.** The maintainer of sign-language-datasets published landmarks for one "dictionary replication":
  `person205`, front camera, all 788 HFAD dictionary signs (release v0.0.4, 19 Nov 2026). He extracted them with the
  MediaPipe **Tasks HolisticLandmarker** (model 1.2.3), not with our legacy Holistic (complexity 2, mediapipe
  0.10.21). The videos are not published. His library's to-do list speaks of a "12 person dictionary replication",
  so more people of the same kind are expected.
- **Converted** with `scripts/hfad_rep_to_npz.py` to `data/landmarks/hfad_rep/person205_front/` (788 files, all
  valid). All 100 of our words are present. Clips are 1080×1920 (upright) at 30 fps; pose is found in every frame;
  the signing (right) hand in a median of 80% of frames; the resting left hand in a median of 100%.
- **Our existing HFAD test set** ("HFAD-old") is another recording of the same dictionary: one man, 640×480, 25 fps,
  our legacy extractor. person205 re-performs the same dictionary, with the same file names.
- **Two things differ between person205 and everything we trained and tested on:** the extractor, and the recording
  (person, camera, framing). This plan separates the extractor by re-extracting OUR videos with his extractor and
  settings (`data/landmarks/tasks/...`, same frames, same file names). Done 23 Nov by a helper (Opus 5.5 high) with
  `scripts/tasks_reextract.py`, no recognition model involved:
  - **Set-up:** new venv `.venv-tasks` (Python 3.12, mediapipe 1.2.3, OpenCV 4.11.0.86 as in our legacy venv); model
    `models/mediapipe/holistic_landmarker.task` from the URL in his snippet (13,683,609 bytes, SHA-256
    `e2dab611…50c3f8`); his options word for word (VIDEO mode, face and pose detection confidence 0.5, blendshapes
    and masks on), his timestamp formula for the model call. That his "1.2.3" is this package version, and that he
    used this same model file, are not verified.
  - **Files:** HFAD 100, dictionary 100, Hassan 41: 241 of 241 written and valid, each with the same number of
    frames as its legacy twin; decoded frames are byte-identical between the two venvs (25 sampled videos). The time
    base of each Tasks file is copied from its legacy twin, so twins differ only in the points.
  - **Same videos, legacy vs Tasks** (`data/qc/tasks_reextract/stats.json`): hands are found about equally often
    (HFAD right hand 62.0% vs 61.5% of frames; dictionary 41.7% vs 41.0%; Hassan 98.5% vs 99.0%); hand points agree
    closely (median 0.5–1.6 px); upper-body pose points differ more (median 5–8.5 px, 0.02 shoulder widths); the
    Tasks model puts a hand on the wrong side more often when the hands overlap (HFAD left hand on its own wrist:
    98.7% legacy vs 94.3% Tasks).
  - So person205's always-visible resting hand comes from his recording (high-resolution upright video), not from
    the extractor: on our videos both extractors find the resting hand equally rarely.
  - Speed: about 45 ms per frame on this laptop's CPU.
- **Stage 0, who is person205?** Studied from points only, by a helper (Opus 5.5 high), with no recognition model:
  face-mesh shape distance (position, size and head turn removed; 6 ways of measuring), calibrated on people whose
  identity is known, with a criterion fixed before the verdicts. Final version: both sides extracted with the same
  Tasks model (`results/analysis_hfad_rep/identity/tasks_identity_verdicts.csv`).
  - **HFAD-old's signer: different person (strong evidence).** person205 vs HFAD-old is 5.9–14.3 (% of face size)
    across the 6 ways; the same-person limit is 2.2–5.2; HFAD-old ranks 16th–18th of 18 candidates by closeness.
  - **Hassan: different person (strong evidence).**
  - **Dictionary signers:** 13 of 16 signer groups "different person (strong evidence)"; 3 "cannot tell"
    (woman_yellow, man_black_older, boy_teen: near in some ways, far in others; 1–3 clips each). None "same person".
  - For scale: the same video through the two extractors differs by 1.8–3.2; two different dictionary people by
    3.7–4.9.
  - So `p205` is reported as an **unseen signer**, with the three "cannot tell" groups named as a limit.
- **Stage 0, does person205 sign our 100 words the way our training videos do?** All 100 words were compared by eye
  on skeleton sheets (dictionary take 1 / person205 / HFAD-old), by the same helper, who is not PSL-fluent
  (`results/analysis_hfad_rep/identity/p205_same_sign.csv`; Claude spot-checked the sheets).
  - Against the dictionary: **46 same, 49 variant, 5 different** (mine, how?, year, walk, wrong).
  - Against HFAD-old: 77 same, 21 variant, 2 different. person205 mostly follows HFAD-old's forms, including where
    HFAD-old departs from the dictionary.
  - **person205's clean subset = the 46 words flagged `same` against the dictionary** (33 of them are also in
    HFAD-old's clean 48). Fixed here, before any score.
  - In several person205 clips the signing hand is lost for many frames in the middle of the sign (for example
    "Cartoon", "busy", "today").

## 2. Questions

**Stage 1: person205 as a TEST signer.** Read from the grid's `ctrl` runs: the product model (J, fine-tuned on the
2-shot dictionary takes, seeds 0–5), which never trains on person205.

- **Q1 (primary of Stage 1). The extractor alone.** On the SAME test videos, does the model lose accuracy when the
  points come from the Tasks HolisticLandmarker instead of our legacy Holistic? (HFAD-old 100 clips; Hassan 41.)
  This matters for every replication signer still to come, because they will all arrive as Tasks points.
- **Q2 (descriptive). The new recording.** How well does the model read person205, next to HFAD-old in both
  extractor versions?

**Stage 2: person205 as a TRAINING signer.** The other arms of the same grid.

- **Q3 (primary of Stage 2, and the role decision).** Does adding **one person205 clip per word** to training help
  recognise **other people**, beyond what **repeating a dictionary clip** gives?
- **Q4 (secondary). The training extractor.** If the dictionary training clips are re-extracted with the Tasks
  extractor, what changes on each test set?
- **Q5 (secondary).** Q3 again with Tasks dictionary clips, tested on Tasks-extracted Hassan and on PakSign.

"Test first, then training" holds by construction: Stage 1 uses only runs that never saw person205. Both stages come
from one Kaggle run, so no Stage 1 result can change an arm, a list or a rule of Stage 2.

## 3. Test sets and metric

| Name | Clips | Extractor | Notes |
|---|---|---|---|
| `hfad` (HFAD-L) | 100 | legacy (ours) | the usual HFAD test, whole clips |
| `hassan` (Hassan-L) | 41 | legacy (ours) | the usual Hassan test, cut to the sign |
| `paksign` | 273 (11 words, 5 people) | PakSign authors' Holistic | test only, never trained on here |
| `hfad_t` (HFAD-T) | 100 | Tasks, our run | the same videos and frames as `hfad` |
| `hassan_t` (Hassan-T) | 41 | Tasks, our run | the same videos and frames as `hassan` |
| `p205` | 100 | Tasks, maintainer's run | whole clips, like `hfad` |
| `p205_cut` | 100 | Tasks, maintainer's run | the same clips cut to the signing part (§5); descriptive only |

- **Metric:** reciprocal rank (RR) of the true word among all 100, per clip, averaged over the 6 seeds. Per test set:
  the mean over clips; PakSign: the mean over its 5 people of their cell-weighted means over words (Spreadthesign
  plan §5).
- **Also reported:** top-1, top-5, all / clean top-1 where a clean subset exists, 11-way top-1 on PakSign.
- `hfad_t`, `hassan_t` and `p205_cut` are the same clips as `hfad`, `hassan` and `p205`. They are never averaged
  with their twins as if they were separate people.
- **Reuse:** HFAD and Hassan have been scored about 26 times, PakSign 4 times. The PakSign plan gets a dated
  **Addendum 6** pointing here before the first score. Levels are optimistic; fixed contrasts suffer less.
- **person205 is fresh as a test set.** Its score as an unseen signer is only valid for runs that never trained on
  it (`ctrl`, `dup`, `pair`, `pair_t`). `rep` and `rep_t` are never scored on `p205` or `p205_cut`.
- If Stage 0 finds person205 is the same person as HFAD-old or as a dictionary signer, `p205` is reported as "new
  recording", not "unseen signer".

## 4. Stage 1 analysis

All numbers come from the grid's six `ctrl` runs, scored in the run itself on every test set (the same weights and
precision for every set; nothing is re-scored locally, because saved model files are half precision and would not
reproduce the run's own logits).

- **Q1.** δ_H = RR(`hfad_t`) − RR(`hfad`), paired by clip; δ_S the same for Hassan; δ = (δ_H + δ_S) / 2.
  - SE: SD over a bootstrap of the paired per-clip differences (10,000 replicates, seed 0; the 100 word ids drawn
    once per replicate and applied to both sets), plus seed noise var(δ_0..δ_5) / 6 (no floor: the same model reads
    both versions of the same clip, so there is no earlier contrast of this kind to borrow from).
  - Two-sided, 5% each side: **"the Tasks extractor costs accuracy"** if δ < −1.645 SE; **"it gains"** if
    δ > 1.645 SE; otherwise **"no clear extractor effect"**, reported with the smallest effect the test would
    reliably detect (2.49 SE).
  - δ_H and δ_S are reported with their own SE.
- **Q2 (descriptive).** Levels on `p205` and `p205_cut` with a word-bootstrap interval (percentiles 2.5–97.5), next
  to `hfad` and `hfad_t`. `p205` − `hfad_t` (both Tasks points) is "recording and person"; `hfad_t` − `hfad` is
  "extractor"; `p205_cut` − `p205` is "rest frames". The gaps get the word bootstrap plus seed noise. No rule.
  `p205` and `p205_cut` top-1 are given on all 100 words and on person205's clean 46.
- Per-word table for `p205`: rank, and the Stage 0 same-sign flag.
- **Hand presence per test set** (share of frames with each hand found, at rest and while raised) is reported next
  to the levels, because person205's recording shows the resting hand and our own videos mostly do not (left hand
  found in rest frames: person205 about 90%; dictionary training takes 21%; HFAD-old about 3% with either
  extractor). This is a property of his recording, not of the extractor.

## 5. Arms (one Kaggle grid; everything else as the Spreadthesign grid)

Common to all arms: checkpoint J (`joint_stgcn/joint_stgcn.ckpt`), M5 rung C, 200 epochs, **seeds 0–5**, the
Spreadthesign grid's loader and training settings unchanged. Every run scores all seven test sets of §3 (the scorer
drops `p205` / `p205_cut` for `rep` and `rep_t`).

| Arm | Training clips per word | Extra list (`extra_train` name) | Use |
|---|---|---|---|
| `ctrl` | 2-shot dictionary takes (legacy) | none | Stage 1; reproduction gate |
| `dup` | 2-shot takes + take 1 again | `configs/st_dup_takes.csv` (`st_dup`, unchanged) | reproduction gate; Q3 control |
| `rep` | 2-shot takes + the cut person205 clip | `configs/rep_train.csv` (`rep_train`) | Q3 |
| `pair` | shots 0 + take 1 + take 2 (legacy) | `configs/st_pair.csv` (`st_pair`, unchanged) | reproduction gate; Q4 control |
| `pair_t` | shots 0 + Tasks take 1 + Tasks take 2 | `configs/rep_pair_t.csv` (`rep_pair_t`) | Q4 |
| `dup_t` | shots 0 + Tasks take 1 + Tasks take 2 + Tasks take 1 again | `configs/rep_dup_t.csv` (`rep_dup_t`) | Q5 control |
| `rep_t` | shots 0 + Tasks take 1 + Tasks take 2 + the cut person205 clip | `configs/rep_rep_t.csv` (`rep_rep_t`) | Q5 |

- **Counts match inside each contrast:** `rep` / `dup` add exactly one clip per word; `rep_t` / `dup_t` have exactly
  three clips per word; `pair_t` / `pair` have exactly two. Words whose 2-shot draw is deduplicated to one take get
  take 1 again, exactly as in the Spreadthesign lists. `dup` and `pair` keep the Spreadthesign list names, because
  the list hash includes the name.
- **Tasks dictionary takes** use the same `start_frame` / `end_frame` as the legacy lists. A test checks, file by
  file, that each Tasks file has the same number of frames, width, height, fps and timestamps (or none) as its
  legacy twin; the test-set specs use `source: hfad` / `hassan`, so the loader's geometry cannot fall back silently.
- **The person205 training clip is cut to its signing part** with the label-free rule of the Spreadthesign plan
  (`rumooz_ml.hassan.active_range`, rest pose pooled over the signer, "span", no padding, whole-clip fallback when
  the cut keeps under 40%), in a new script `scripts/rep_trim.py`. Because that rule measures wrist travel in
  image-normalised units and person205's video is upright (9:16), the coordinates are first put on the pixel grid,
  so vertical and horizontal travel weigh the same. The rest pose is pooled over the 100 clips of our words.
  - Result (`configs/rep_select.csv`; plots `data/qc/hfad_rep/trim/trim_01..04.png`, every cut checked by eye on
    the activity curve): **0 whole-clip fallbacks**; a median of 59% of the frames kept (minimum 47%), about 1.25 s
    per clip.
  - Rest-frame share (both wrists below the elbows): **whole clips 53.0% → cut 21.1%; our dictionary take 1 11.5%**
    (medians 12.8% vs 9.5%). The remaining gap comes from low signs (desk, nine, minute have both wrists below the
    elbows in every frame even uncut) and from the hand's way up and down, which the cut keeps.
  - "how?" loses a low opening phase (frames 10–16). Left as it is.
  Reason for cutting: person205 clips start and end with the hands down and our dictionary takes do not
  (Spreadthesign review H1).
- **All 100 words have a person205 clip,** so `rep` has no fallback words.
- **Runs:** 7 arms × 6 seeds = 42. The Spreadthesign run took 2.0 h for 30 runs, 4 side by side on a T4; this one
  has more test sets and more clips, so about 3 h. Hard stop 7 h. Account alifsayali, everything private.

## 6. Stage 2 decision rules (written before any run)

The machinery is the Spreadthesign plan's §6: crossed bootstrap of paired per-clip differences (10,000 replicates,
seed 0, the 100 word ids drawn once per replicate and applied in every test set, PakSign's 5 people drawn with
replacement), plus seed noise. SE = sqrt(SE_boot² + seed term).

**Counted test sets for Q3 and Q5: Hassan and PakSign. HFAD never counts.**
- person205 re-performs the HFAD dictionary. Even if he is a different person, training on him teaches HFAD's own
  sign forms. HFAD and `hfad_t` are always reported separately, labelled "same dictionary as the added signer", and
  take no part in any rule.
- `p205` never counts (it is in training in `rep` / `rep_t`).
- The primary summary is the mean of the two counted sets, each weighing the same.

**Seed-noise floors, fixed now from the Spreadthesign grid on this same two-set summary** (single-seed variance of
the contrast over seeds 0–5, computed 23 Nov from `results/analysis_st/st_results.json`; no person205 data):
- shots-2 arms (Q3): `dup` − `ctrl`: **0.000420**. (For comparison: `st` − `dup` 0.000326; `st` − `ctrl` 0.000086.)
- shots-0 arms (Q5): `mix` − `pair`: **0.000522**.
- Seed term on the summary = max(var of the 6 seed-wise contrasts, floor) / 6. Per test set: var / 6, no floor.

**What the test can see.** With SE_boot about 0.022 on the two-set summary (from the Spreadthesign per-set values)
and the floor, SE is about 0.024, the threshold 1.645 SE about 0.039 RR, and a true effect of about **0.058 RR** is
needed for 80% power. That is a large effect for one clip per word from one person. **UNCLEAR is therefore the
likely outcome, and by the role rule below UNCLEAR keeps person205 a test signer.** This is stated now so that it is
not read afterwards as a surprise or as a failure.

**Q3.** d = `rep` − `dup` on the primary summary (`hassan`, `paksign`).
- **HELPED** if d > 1.645 SE, d_t > 0 in **both** counted sets, and neither has d_t < −1.645 SE_t.
- **HURT** if d < −1.645 SE, d_t < 0 in **both** counted sets, and neither has d_t > 1.645 SE_t.
- Otherwise **UNCLEAR** (not "no effect").

**Q5.** The same rule for `rep_t` − `dup_t` on `hassan_t` and `paksign`. Note that PakSign's own points come from
the PakSign authors' legacy-style Holistic, so Q5 is "Tasks training", not "Tasks everywhere".

**Q4 (a table with two readings fixed in advance; no HELPED / HURT verdict).** f_t = `pair_t` − `pair` for every
test set, with SE_t (bootstrap plus var / 6).
- Tasks group: the mean of f over `hfad_t`, `hassan_t`, `p205`. Old group: the mean over `hfad`, `hassan`,
  `paksign`. Each group mean gets a crossed-bootstrap SE plus the variance of its 6 seed-wise values / 6 (no floor).
- "Training on Tasks points helps reading Tasks points" if the Tasks group mean exceeds 1.645 SE.
- "Training on Tasks points costs on the old points" if the old group mean is below −1.645 SE.
- Both can hold at once. If Stage 0 finds person205 is HFAD-old's signer, the Tasks group holds that person twice;
  the table shows each set, so this can be seen. The extractor used in the product is a team decision; Q1 and Q4
  only inform it.

**Role decision for person205 (the choice Ali asked for).**
- **person205 joins the training recipe** only if Q3 = HELPED and, in neither counted test set, `rep`'s all-words
  top-1 is below `ctrl`'s by more than 1.645 SE (crossed bootstrap plus seed noise on top-1).
- **Otherwise person205 stays a TEST signer**, kept out of the product's training.
- Q5 does not admit him on its own: a Q5 HELPED with Q3 UNCLEAR is recorded as a lead for the next design.
- **Cost of admitting him, stated now:** every later replication signer shares studio, framing and extractor with
  him. Once he is in training, their scores are "same-lab" scores, like PakSign Version B's.
- **When more replication signers arrive** (3 or more), the training question is asked again with whole signers
  held out; that design, not this one, decides the recipe for the full set.
- Either way Stage 1 stands as the current model's score on person205.

**Also reported:** `rep` − `ctrl` (the practical total effect); Q3 per PakSign person; per arm and test set, the
share of top-1 guesses that fall on PakSign's 11 words, next to the true share; d split by the Stage 0 same-sign
flag; **d split by one-handed and two-handed words**
(a word is two-handed if, in its legacy dictionary take 1, the less-moving pose wrist travels at least half as far
as the more-moving one, on the pixel grid, in shoulder widths; fixed before the freeze in `configs/rep_select.csv`:
35 two-handed, 65 one-handed).

## 7. Guards and freeze

- **Reproduction gates:** `ctrl`, `dup` and `pair`, seeds 0–5, are compared with the Spreadthesign run's saved
  logits on `hfad`, `hassan` and `paksign`.
  - Exact equality is expected (the same code path reproduced exactly on 1 Nov).
  - **Fallback, fixed now because nobody is there to ask:** if they are not exactly equal but every run's training
    list hash, settings, data hash and code commit are as frozen, the analysis proceeds on this grid's own contrasts
    (none of them depends on the older run), the report says "reproduction approximate" and gives the largest logit
    difference and the share of clips with an identical top-5. If a list hash or a setting differs, stop.
- **Leak guard, by (test set, full relative path):** person205 files, HFAD-old files and their Tasks twins share file
  names, so names alone prove nothing. No test clip's path may be in the training list of a run scored on that test
  set. Tests check that `hfad_rep/` paths appear only in the `rep` lists and the `p205` test lists, and `tasks/`
  paths only in the `_t` lists and `_t` test sets. Each run's `extra_train_hash` ties it to its frozen list.
- **No silently smaller test set:** the Kaggle run refuses to start unless it finds exactly 100 / 41 / 273 / 100 /
  41 / 100 / 100 test clips and every file's SHA-256 matches the frozen list. The scorer requires the exact clip
  set per test set.
- **The scorer refuses to run** unless Addendum 1 exists and every frozen hash matches, and it refuses non-finite
  logits and reports ties.
- **Addendum 1 (before the Kaggle run, so before any score)** records: the commit of this text; the Stage 0
  conclusions; hashes of the lists, the select CSV, the new scripts (including `hfad_rep_to_npz.py` and the Tasks
  extraction script), the grid, the scorer, the tests, the 100 person205 files, every Tasks-extracted file used, the
  MediaPipe `.task` model file, the downloaded release archive, the Stage 0 outputs, the trim plot, and the
  Spreadthesign reference files; the Tasks extraction settings and package version; and the PakSign plan's
  Addendum 6.
- **Smoke test before the freeze:** one local CPU run of `pair_t` and `rep_t`, shots 0, 1 epoch, to check the lists
  load and train on exactly 200 and 300 clips. Its scores are at chance and are not used or reported.
- No frozen file of an earlier plan is edited. New files only.

## 8. What this cannot tell

- **One person, one clip per word.** A gain or loss cannot be split into "this person", "this camera and framing"
  and "this extractor". Q5 removes part of the extractor share; nothing here removes the rest.
- **A resting hand that is visible.** person205's clips are the only training clips in which the non-signing hand
  is found while it rests (his recording, not his extractor: see §4). Hassan (98% of rest frames) and PakSign (73%) show it too; our dictionary takes mostly do
  not (21%). So `rep` could gain on Hassan and PakSign by teaching the model what a resting hand looks like, not by
  adding a person. The one-handed / two-handed split and the hand-presence table are there to show this.
- **Whether person205 is a new person** rests on points only (Stage 0). There are no videos or pictures of him.
- **`hfad_t` / `hassan_t` are our run of the Tasks model.** The maintainer's run on person205 used the same code as
  far as his posted snippet shows; small differences (package version, video decoding) cannot be excluded.
- **Same-sign flags are not a PSL-fluent check.**
- **Phone recordings by many signers** still decide the product. PakSign remains the only phone test.
- With several questions asked at once, only Q1 and Q3 are primary. Q2, Q4 and Q5 are supporting evidence.

## 9. If something does not work

- **Tasks re-extraction impossible on this machine:** Q1, Q4 and Q5 are dropped and said so. The grid becomes
  `ctrl` / `dup` / `rep` with test sets `hfad`, `hassan`, `paksign`, `p205`, `p205_cut`.
- **A reproduction gate fails on a list hash or a setting:** stop, find out why, do not score.
- **The Kaggle session is cut off:** the grid resumes; finished runs are kept. If the resumed session runs on a
  different Kaggle image (the scorer refuses runs that do not share one environment), all 42 runs are run again in
  one session rather than mixing two environments. The GPU budget allows it.

## Review log (v1 → v2)

Blind review by Opus 5.5 (high), 23 Nov 2026: "run with fixes". Claude re-checked the points it could (the floor
arithmetic, the saved-model precision, the shared file names).

- **H1, local scoring of saved models cannot reproduce the run's logits** (saved weights are half precision; the
  run scored at full precision on a GPU): Stage 1 is now read from the grid's own `ctrl` runs. No local scoring.
- **H2, HFAD could have been counted for Q3 on a judgement made after knowing which way it leans:** HFAD never
  counts for Q3 / Q5. The reason (same dictionary) holds whoever person205 is.
- **H3, with two counted sets the power and the sign rule were mis-stated:** floors recomputed on the two-set
  summary (0.000420 and 0.000522), the rule now says "both", the detectable effect (about 0.058 RR) and the likely
  UNCLEAR outcome are stated.
- **M4, the lasting question is the extractor:** Q1 is now motivated by the signers still to come; Q5 is kept as
  secondary but cannot admit person205 alone; the cost of admitting him and the later held-out-signer design are
  written down.
- **M5, a visible resting hand could mimic "a new person helps":** added to §8, with the one-handed / two-handed
  split and the hand-presence table.
- **M6, shared file names defeat name-based leak checks:** leak guard by (test set, full path); path-prefix tests.
- **M7, missing test files would shrink a test set silently:** the run and the scorer both require exact sets.
- **M8, a Tasks file without geometry would be read with the wrong aspect:** twin-file test; fixed `source`.
- **M9, the cut rule under-weighs vertical motion on upright video:** pixel coordinates first; fallbacks reported.
- **M10, identity was checked only against HFAD-old:** Stage 0 now also compares with Hassan and the dictionary
  signers, with a calibrated criterion.
- **M11, no fallback for an inexact reproduction with nobody to ask:** fixed in §7.
- **L12–L15:** wording (Tasks take 1 + Tasks take 2; Q1 two-sided; Q4's SE; Q5's PakSign caveat); Kaggle copy by
  relative path and no folder where equal names could overwrite; freeze list extended; `p205_cut` added as a
  descriptive test set.

## Change log v2 → v3 (23 Nov 2026, before the freeze, before any score)

- **Stage 0 written in (§1):** Tasks re-extraction of our 241 clips; person205 is a different person from HFAD-old's
  signer and from Hassan (strong evidence), 3 dictionary signer groups "cannot tell"; same-sign flags for all 100
  words (46 / 49 / 5) and person205's clean 46.
- **Code built and tested by a helper (Opus 5.5 high), no tracked file changed:** `scripts/rep_common.py`,
  `rep_trim.py`, `rep_make_sets.py`, `rep_stage1.py` (dry check only), `rep_stats.py`, `rep_kaggle_kernels.py`,
  `rep_kaggle_run.py`, `configs/experiments/rep/rep_grid.yaml`, 8 lists, `tests/test_rep.py` (29 tests). Full suite:
  308 passed, 1 skipped.
- **Smoke test (§7) passed:** `pair_t` trained on exactly 200 clips and `rep_t` on 300 (shots 0, seed 0, 1 epoch,
  CPU). Its outputs were deleted and no number from it is used.
- **Dry check:** the seven test sets load with exactly 100 / 41 / 273 / 100 / 41 / 100 / 100 clips.
- **A local re-scoring of the six saved `ctrl` models on the OLD test sets** was run once while v1 was current
  (`results/analysis_hfad_rep/stage1_gate/GATE.md`): logits differ from the run's by up to 0.40, top-1 agrees on
  97.6–100% of clips. It confirmed review point H1. Its logits were deleted; nothing in this plan uses it. No saved
  model was run on person205, `hfad_t` or `hassan_t`.
- **Wording corrected:** the visible resting hand is a property of person205's recording, not of the Tasks extractor
  (§4, §8; on HFAD the left hand is found in 2.5% of rest frames with Tasks and 2.9% with legacy). Q2's interval,
  the two-handed definition, the trim facts and the "top-1 guesses" item are now exact.
- **Implementation notes that the scorer follows:** one scorer run reports both stages; the leak check works on
  (test set, full path) of the frozen lists and each run is tied to its list by its clip names and
  `extra_train_hash`; a reproduction counts as exact, approximate or stop as in §7.
- **Independent check of the scorer** (Opus 5.5 xhigh, 23 Nov), verdict "fix first"; all fixes taken before the freeze.
  - Its own implementation, written from this plan, matched `rep_stats.py` on 27 fake grids (2 built from the real
    Spreadthesign outputs, 25 synthetic, 13 of them tuned to each rule's boundary): every verdict the same, largest
    difference 2.2e-16 over 401 numbers per grid. It recomputed both floors (0.00041973 and 0.00052191).
  - **Fixes:** each run's test-set hash and each prediction row's word and cut are checked against the frozen test
    lists (twin test sets share file names); two runs with byte-identical logits are refused; the 11-way PakSign
    top-1 counts ties like the other metrics; a missing file is a clean refusal and unexpected files are listed; the
    freeze check uses the files Addendum 1 lists plus a fixed core list.
  - **Noted:** "SD" is computed with divisor n, as in the Spreadthesign scorer (n − 1 moves numbers by at most 3e-6).
    The power figures in §6 are slightly conservative (the check computes SE 0.0228, threshold 0.037, 80% power at
    0.057).
