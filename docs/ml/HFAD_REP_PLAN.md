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

## Addendum 1: freeze (23 Nov 2026, about 05:00 PKT; before the Kaggle run and before any score)

- plan text frozen at commit `1e97a0a`
- **Nobody has scored person205.** The only model run on person205, `hfad_t` or `hassan_t` so far is the 1-epoch
  smoke test, whose outputs were deleted. Ali is offline; he delegated the run on 23 Nov ("you have the helm").
- **Stage 0 conclusions, fixed here:** person205 is a different person from HFAD-old's signer and from Hassan (strong
  evidence), with 3 dictionary signer groups "cannot tell" (§1), so `p205` is reported as an unseen signer with that
  limit. person205's clean subset is the 46 words flagged `same` against the dictionary
  (`results/analysis_hfad_rep/identity/p205_same_sign.csv`). HFAD never counts for Q3 / Q5 (§6).
- **Checkpoint: J** (`joint_stgcn/joint_stgcn.ckpt`), with the hash frozen in the FDMSE plan's Addendum 2 and the
  Spreadthesign plan's Addendum 1. The scorer checks it in the kernel's console log (`--console`).
- **Reproduction reference:** the Spreadthesign run's `ctrl`, `dup` and `pair` runs, seeds 0-5
  (`results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/`, frozen below).
- **Tasks extraction settings:** mediapipe 1.2.3 (Python 3.12, OpenCV 4.11.0.86), `HolisticLandmarker` in VIDEO mode,
  `min_face_detection_confidence` 0.5, `min_pose_detection_confidence` 0.5, blendshapes and segmentation masks on,
  everything else at the library defaults; timestamps for the model call `round(i * 1000 / fps)`; the stored time base
  copied from the legacy twin; model file frozen below.
- **PakSign plan:** its Addendum 6 points here (written with this freeze, in the same commit).
- **Kaggle** (all private, account alifsayali): kernel `rumooz-rep-ft` (T4, 4 runs side by side, hard stop 7 h);
  datasets `rumooz-code-rep` (code from the commit that adds this addendum), `rumooz-psl-landmarks`,
  `rumooz-paksign-data`, `rumooz-fdmse-ckpts` (J) and `rumooz-rep-data` (the 100 person205 files and the 241
  Tasks-extracted files, points only, plus the manifest; uploaded 23 Nov and checked file by file: 342 files, names
  and sizes equal to the local staging).
- "sha256" below is the SHA-256 of the file after CRLF → LF (`rep_common.text_sha256`, as in every earlier freeze).
  For binary files it can differ from `sha256sum`.
- **Frozen:** 525 files and the checkpoint.

- ckpt `joint_stgcn` sha256 `29404c4248babb48b713e9e9f61929839c038cebc37116b6eb47ac3829e2c382`
- `configs/rep_select.csv` sha256 `0da0edfe570c865a0311e66842d0bebb5c7e7d8dcc303ee2575e00582b1b5333`
- `configs/hassan_test_pairs.csv` sha256 `23799217e8c1028dfe2aa8ec6c74c56c86a6dfbb59031d57f832578d98889fd3`
- `configs/paksign_test.csv` sha256 `bbf42cee4ccf83aa4165808cb03eb8a6637cb511bbe54758cd2c045b8edc7a57`
- `configs/rep_dup_t.csv` sha256 `426a7c219a6afe124639dccffa027aaa8a4f43396003a5cc1ae9f80b4abc4495`
- `configs/rep_pair_t.csv` sha256 `3457f352fff9840746566721242760b75a0e6c367faf758af25511b817ce5de5`
- `configs/rep_rep_t.csv` sha256 `a5ce5547881e55075305565809c9d9fc4a3a3a9c022f04c220ebb4ffb1daa25c`
- `configs/rep_test_hassan_t.csv` sha256 `427012d6904d3ca3ac61d22727cb3ca621a6ea9bffbf7b364553169ad3a6b05e`
- `configs/rep_test_hfad_t.csv` sha256 `0c8a51914c42abdc3c6400dd57687619331cfdf20214eebc3729b92c529432ef`
- `configs/rep_test_p205.csv` sha256 `51b37e5d7aa518479ef36cfb198dc111532af2aa74a7d9aaf315cd69076f6f71`
- `configs/rep_test_p205_cut.csv` sha256 `4fc077c3dfdce45abbadeb00afd38b22d58bf46fd0bd5af66801915c0e0aa2f4`
- `configs/rep_train.csv` sha256 `8e0a96101970aadc8c222eb3425055c15b437626424a8ab3d5b151dd9766074a`
- `configs/st_dup_takes.csv` sha256 `168b7108a390321e9b99657e5d7c8e5115ed79cf983bee81c6b3c5451839e810`
- `configs/st_pair.csv` sha256 `5c14b83056a7d7180ba0bbd589c3ce43c04e8e15bd167048374c25ace092226b`
- `configs/test_pairs_100.csv` sha256 `d5d88afcdc8c6c432cbef66a55ba4db13f96bfaa5d9fa17cce9d6087d2906ce2`
- `scripts/rep_common.py` sha256 `3f181cc674447ee65c4bf918ed710aab0d02051c430b42e52d62180dbd0afb78`
- `scripts/rep_trim.py` sha256 `2819de9f4e6598563a6bcbfa3eee69d41edcc29e483301515d609ce5be263ed0`
- `scripts/rep_make_sets.py` sha256 `ca3822250ecfc3313863ab226ecaf03814cdb1eb494a9b6c98b9a2aed7953fed`
- `scripts/rep_stage1.py` sha256 `30ba9d15af6e00cec6fd686fbec151163186ce85db925221536a53e41a1fedd6`
- `scripts/rep_stats.py` sha256 `f573a77403c2429c0d8bfc4dec4e0679b451080883cda91af24d437008c167bb`
- `scripts/rep_kaggle_kernels.py` sha256 `67116ce3b66b41572de4dfd31a28b11fac3a538a024c7dff6edbdbf45d8a9296`
- `scripts/rep_kaggle_run.py` sha256 `629e39f4bb296107970231ebe601f328adc9a5cb22f4ab636da076380a8debec`
- `scripts/hfad_rep_to_npz.py` sha256 `96a598dd4b4ee4ea75301937afb3c6749731cb801677d5b55d6785f6b5139024`
- `scripts/analysis/hfad_rep_identity_tasks_face.py` sha256 `46c24e3f52337b7339b9f5fff31533887c2ba7d17960714d283a3f16054e9a32`
- `scripts/analysis/tasks_vs_legacy.py` sha256 `763d0364d6b473e951f52a265e1e8838bfaa5c573d6b8e39462a8277e4a60833`
- `scripts/tasks_reextract.py` sha256 `ef0e40febd7b06f28dc3c97eddf3b979f5a3899ed925839b0e05659193788667`
- `configs/experiments/rep/rep_grid.yaml` sha256 `4f8b2b35cf0db4ca2d3e4174e79ea49a7947155a7822ee93d5d495b082ff1b91`
- `tests/test_rep.py` sha256 `1efd822f3eb8e5ac8bf4f30ae2a14eda537097cf8db8d886f9254f3f14545206`
- `configs/test_subsets.json` sha256 `375cb5affe6f9ba3525e8ae0545791078c830c3afe204b13ecc7b4f3e7263a00`
- `configs/hassan_test_subsets.json` sha256 `3fee62d61da1f5dfc17cf2ea684c096fed1c397a5ed7febcd6a9e92e3dbd5b7b`
- `configs/split_overrides.csv` sha256 `05245da990339cf59d78385897a651ff5e569645bb8746fb416e94c62ba07b4d`
- `configs/extra_variants.csv` sha256 `f64109afe8cf1b04600150a4d761efde7b495f7dd052cbf940a39636c4ca0627`
- `kaggle_upload/rumooz-psl-landmarks/parts_manifest.json` sha256 `0c5cb0e24e8e7c7d5030f5b926942bf4605b1c7e6e64a6d162c29166cf1e8290`
- `data/landmarks/hfad_rep/person205_front/manifest.csv` sha256 `d4ed319163f022ae382372622fec8c0761e9497b678fcc98ec51db76b37eabff`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_1.npz` sha256 `bf50b0c98ce4ec63e202cd64f775fc96c514c73d47c3c2203c59638fd0f73998`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_10.npz` sha256 `df27c9ee3160044ed9cdb275931f8097b9e2f88080242eefbbd223380ff179c7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_4.npz` sha256 `564b211845afb2b55f196a24f18dde9532fe3ed34e49890c84aa997df3ce27a4`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_5.npz` sha256 `95c179e8d2aeac6186bdab13dafeee60e5860ebf29ad572dde0825f25c8a871e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_6.npz` sha256 `6041701ec9f5fd829b7bd99e8d2b4c4dffdd4d1ad4107c7966b00d8f830fc9ee`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_7.npz` sha256 `9ab5b5ecd07f8acb63fcfb2ce705a8ea726ad58337d1b00339e57cad1f705ba1`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_8.npz` sha256 `43ad0cd2aec7202c67f9e9c531d72ecfafa4bacbbf7e01b36ce39bacbe8fbe7d`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_9.npz` sha256 `248d69e135326869a133f1851ab3e673ac01d24c574038f8122257d32d198f4a`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_aaein.npz` sha256 `36def094eed6c29d21ffcf6366214c9b016b711e9abc5b9355f78acdf2a0ceb8`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_aap.npz` sha256 `7511b81892aabd9fdca9a982a8da7e570aa26e8ed58be90bae4cbc8cb00d3d9b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_ab.npz` sha256 `9277b347f0690f1a512bc0d476b622e5d2ec6079416c825f432b6d73d630c2c3`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_airplane.npz` sha256 `40be402898b210378142978f636e7f54962004bb6a4f3e633e7ad266ae1ee8c2`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_all.npz` sha256 `a69b3cb5b92a6dfc3e6e3055614cc5adfd8508b46bc273d6f053d1d38fc00249`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_beautiful.npz` sha256 `0e4a5ab7666f0e59662d427c8d6a0fe5565114720e877b800f0cc0a343c01b44`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_black.npz` sha256 `96b0f6bfb5db1edec4332d864710257f27993fdb7afe5c592f30fb8a4fb68627`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_blue.npz` sha256 `138d9e47e7d8e5b68e8cd37ca0f9a0b03a77a30a5e0b994447a23df97289bf84`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_book.npz` sha256 `1096eced0109c1d7d3fc045437929f0c4893aac2ab8242f0f3decd35348ce946`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_boy.npz` sha256 `1831d8b3898b4fe61f1d2e442a40f83e67e2165a18c98d5e803a546d402fc4ae`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_brother.npz` sha256 `fede5e142d742104f144719b00e022c95c2beb4ccb2c6366e4cf18fcd49ba962`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_brown.npz` sha256 `20f7762de966ab3b8bec20fadf31972d245879e4c497ebca1894e4f0a896243f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_busy.npz` sha256 `bfe547dd5723572259915276e907a71be077491fcce52a7751ff70fca67e5c79`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_calculator.npz` sha256 `75d1873670f83f0736ff5f1bf69daf7ce1b24b683581ec9ff22b876afd111c2c`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_cartoon.npz` sha256 `c085343a18864e9a12fa0c0c614ea0956b38625cace1b2e7fd936db1bd89ded7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_classroom.npz` sha256 `9c68b450eedb56790b9b7d7a930b965f1c3ac10e56a561d89b02ede8c75853ed`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_cow.npz` sha256 `a9ce3b7786d5130eaf3be519954d3b96430f35fae6a07d1b62ac2fc5b495ed0a`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_crow.npz` sha256 `e287633578d9922adcf8564cb859aa036fc9e76af20051dedef4a7d2c916e440`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_daughter.npz` sha256 `05e9b9886ce7a3b4b28d8671741c3cc96e687a8fd4496be04717a9cb43affc45`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_day.npz` sha256 `bb07c02b5606e96269d45274c8553114dddde6363796b4948dfeb74fad4d6413`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_dekhein.npz` sha256 `ab02649dd4ec42aefde987005248a7aea165692018d3472d982aaefdb4658544`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_desk.npz` sha256 `687bf719c64080a605fa8682cae3d0f0152c330b3d935d8337e8b7bfa1dc3a5a`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_difficult.npz` sha256 `7a081ea16bddbf883b7961cb6a747165c9e264e6f17d5317c30a5642adb11890`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_doctor(physician).npz` sha256 `609b3255892ce97911f87d682e310338c996603496ed1ed9494982fd36641400`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_dog.npz` sha256 `2d153aa2ce0d9c5afb67d4dfb182e964f04440aefa95c02c33ba9166512e983e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_easy.npz` sha256 `b2bf90a898ca63e120078d6000af606374dabc73baa10f408df4d5afea55d0ef`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_elephant.npz` sha256 `73c497cda1b6fa6efaca0c77485a91489fe67c09694ae824a654c253fd099533`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_english(language).npz` sha256 `0270eb82a1fea7765325b44f84f745d89a8ce41f8e6333815068c9179ed5a19b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_evening.npz` sha256 `ed3bfc96ac163049d30e847c3ef6950ed29a4fca7f3ca45e5c90ef0ad93a969e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_examination.npz` sha256 `2c96be22a881cc8e2c7d5f8a48007c9671fc4e6caabb851c1c623454c9796d67`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_fail.npz` sha256 `d0f2ab8690cda6785e9936a8eaa76888df206328412b53d86a02a299cda5a693`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_first.npz` sha256 `fb58bc52a86c6e1ff9371c291a913634b4ab746645e300d6e8e455b407fefa51`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_friday.npz` sha256 `9b21e4877cf22a88ce3886185e34dccaa8d04b6db8eda8637d62277503e69851`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_garden.npz` sha256 `6ce12221df98c17939867f6596f527461e114b9b92078cdcde349eacfe044786`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_girl.npz` sha256 `141e4b6d63ffdd6c04146f0e7bd8470b53d32a9ff7b479b848b684ee1912c09b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_give.npz` sha256 `54741605de38b4e6d5d580140be5e64bb62abb95ea9aeae034fd3ee892a4c258`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_good.npz` sha256 `ff369dd127e76cc85014f2e47e83adb0b9aeadd5a4c3bc1b0b4746899f08d9d7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_grey.npz` sha256 `d165801950a7d19b40d0f134c0322b78e75359685939b405a09974596983f0d0`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_help.npz` sha256 `387b021634eaec16489860e12c99fb8613aa28de72e17050d16d483fa0b52c12`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_here.npz` sha256 `d89d7f6968943ad7625c8c2f4e75f7f05757cc4189757b6f9a31190b522bb315`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_hmara.npz` sha256 `4c614b475be294e725a01575c40abed26bd74e4e444421f7a475c094a7521190`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_house.npz` sha256 `ada00efe44908b5fb3fd977fdc6aae7674bed6aef3dd5d9e8cf6e3358c3dc842`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_husband.npz` sha256 `baa0de16d595341bc5c9f7597454c55fd6054900834a3c98f086459b67c3577d`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_jaein.npz` sha256 `d2ef94246048bbd399565a2ff04f26614323531057395d33420446245974661e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_kesa.npz` sha256 `71dd1012b3283141abdac5ce2512846ff49e2bdc95ed9c36f8e8cad8d02c9671`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_krein.npz` sha256 `629f94527b08a70d2be4d6e7ec683d697e96b0bae4c69a3c0500184ec9f87e3e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_library.npz` sha256 `9abcf1db50840e29c7854c5d49542ae9fcf467c1b6da684b1240f825590826a6`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_make.npz` sha256 `65b96047a25d4d7d5f9b39bbf3ef895d2b58edfa263025604a5819e356628a54`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_mera.npz` sha256 `fec78682b52b0991fb46efd882da146f5daff7607c4681cd74f3215911abfac3`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_minute(unit-of-time).npz` sha256 `cd130b41cc385f806d85aa92fa5609a3d0b9898e26e05e5e895bd855043674ac`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_month.npz` sha256 `c42cfe6c251fddcc00d7cd79ef42836a91fde8b3a585d2352e89e0287a28c0bb`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_morning.npz` sha256 `6503f7f3233385818297977928d00fd073961c9414812a7a5bdc2b19c1c2c8f6`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_mother.npz` sha256 `81fd5d350eb0a05dae9963f410800b463e1410532a2995e022eb254164cff905`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_name.npz` sha256 `7becc6dc7b812b013604e1e117aed56ba3954621a88ccf8a80bedb6875e09899`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_new.npz` sha256 `a397e6935d3dd0ae45f81170788d682555c81eebee694e0130a3932e7aa3eddc`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_night.npz` sha256 `4528b89ddbed84e0ece32a622d3ac4813a09b8e6e7210d739793cb5675e2056e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_notebook.npz` sha256 `94d661c72489ae6e52b7d703474fd4f9010788261d246904e518dd301633e3ec`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_peacock.npz` sha256 `1f5267c63eebbc489660b1b6aa5c5330d82b9b0f987540087fdb07b55b8f4919`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_pen.npz` sha256 `50affde2cd56b998f8217c84eb32e1b15cf081ae7152bc2cf2b56b7aadd9e7e8`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_pencil.npz` sha256 `f3617f834c9bbd18f8b333b7c69918469d636f54b5429d0f5d454840d8174ffb`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_people.npz` sha256 `d98f637bd34caa57d329d9cffaa954fdc45b674a4e584007f07376529faabbd0`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_pink.npz` sha256 `cd6ad114bd77489924bea8211311ec5a35cb4e9c47b5ba3a4df2804df624fa84`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_principal.npz` sha256 `411dc7185f7d84280c1e8bbfbb340e5060c8462624f0c889135b5e995191dd1d`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_red.npz` sha256 `2a76177bd362bccdd8500543fa70aa03c4edbbabbda57727358cb1ff25939e42`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_school.npz` sha256 `4392743fb75920363386ca0d235c5aa64bc7d11f70b7f03f15763660972eaa8b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_science.npz` sha256 `bd26ba68dd5ad2e688c30169e26a956ba06cfab0f34b2007c16ead937985c7c1`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_sharpener.npz` sha256 `150629a7cbb98449ddb36579a7bd02f4d5008bf3aa69e6a2f70ae5c13639febd`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_sister.npz` sha256 `0e2069f636a0ee9360ccf352f7ef8566b0033948d2ba5e2811536dd766ae081f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_son.npz` sha256 `68e2c739945d61a873e3b556a1f047004d6939082e368a31e3a8e27d7dfd098a`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_start.npz` sha256 `a2a9f9fae9429d67686f696a09e5565f63f3b31103553b0ce1a98420ec916706`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_student.npz` sha256 `9413df093e3a7cedbbec28f6686fd0f3ad59b6d421c202d3e2192cc32fd918f2`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_teacher.npz` sha256 `c0324de98780f4d37b1153d3a74582d1f0b8607c6fcde99f4448b730af1045ac`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_timetable.npz` sha256 `ba0ed6b025cc166f73210fc42be72d6dc66456239cee347858f715ceb4d6cbb7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_today.npz` sha256 `e852faa8174775478c41ebd6897151aa91cf45a1ff515758cf1d33470f571b58`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_tomorrow.npz` sha256 `5fb3f27e777515f4e4c0206a48fa267a88b95e878870fd26691417f206fa4d89`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_true.npz` sha256 `7099d671d6318415631d1fbfed0265bf5cb90f4ab902d75077506bfb67dc2ef7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_university.npz` sha256 `4c1f3c7cbdab7e69a2a59b0f7b5b3e4c2684adcf97cef73a1674357d6af1886c`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_urdu.npz` sha256 `e37f5136ce1e1e7b9513db3c8a5ca8b6ad52f8d30f433e12002619d36ee00e2f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_wait.npz` sha256 `907de45f9b43895c0ae360e319fa944d4ab63fa16da7b17243ac9b17fb496218`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_walk.npz` sha256 `e06a78d93f94b089b9b4f0908e7ddfe54a3935e907baae98633c9e5ed1555308`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_we.npz` sha256 `38286b503d5809349ef09fd7d00f5d9b52acc7bff7f11fd9670ae8d8ff4af7aa`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_week.npz` sha256 `af0456963a57615dcc36b5c87c3eee0e3d6a60a804c6486576e6a58d732adfe0`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_welcome(reception).npz` sha256 `3908e3ffdd376d2f7621779d2b955ddeb87257bc0300ff31dbe739d78c95fec0`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_what.npz` sha256 `f5006be07abd60ccc596cfeff82063b5c9aac9991a9927daf22a9c47f9beb942`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_when.npz` sha256 `163831bfc785bdf7e8bddb59de6118707dd6a4f507476e087ee5ab2f79b80347`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_white.npz` sha256 `cd21cc1baaea379463ccd222311a9a02455d6c729b532850dab26411c333ab31`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_who.npz` sha256 `11427a7c8f39552fa608c972a92c538213a46866fbef7444c09536e617f2d456`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_wife.npz` sha256 `fde8b5020daabd703be62a8d23ff8a2b7ee9cd9cc91fb488f3b894cbc6902256`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_work.npz` sha256 `0061796220ed2e9738deb37368ace45e874aef3ad4184a8390f2edf39dccef7f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_wrong.npz` sha256 `8cbb46126647e26fab65ece2d71a2260cad1306c19f17333be8a6fed835080a7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_year.npz` sha256 `06fb3c883b7dea4edff0b0b41cd5d33b8450eac76982a8591337fbfb9158b39a`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_yellow.npz` sha256 `67f059c2fea9969e8f7f48a0f16d6e1728554c3797d1f5ac47d3475b54ee2fb5`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_02.npz` sha256 `d215f3e555107a6c834ac56106664fd79bd8f59975aa149ec402d515822363b8`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_05.npz` sha256 `2130cf0dc9d0a4b291b8bc2f55d7144007f5c14e061b039f8bd67272a144cd00`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_06.npz` sha256 `414eeb4230b2b0bd36f41416205d28fe1326592b64d9a20c2fa72ea682085829`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_07.npz` sha256 `c4e3f56b2bc69575f5bed69113ee9794a13ac2495e8a0cfb52b30858c6213aeb`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_08.npz` sha256 `1b2fdf905abee81f653ee431728f926c7018c9bf9f0384f20d520e80e8b6c826`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_09.npz` sha256 `530860ce9b6bdeb8c51b327a264146ed228344f9bd758100d9da8386043bd6bd`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_10.npz` sha256 `419c99c713624e5c1f47ef1a531f774cbfa3e4b351661fbaae40746c4ae6c65c`
- `data/landmarks/tasks/hassan/9cS3RpxvRRY_11.npz` sha256 `c880326e049dce43fc2a3da9a3cbb12f9e9cad3cbd824f6751ed99fc88797998`
- `data/landmarks/tasks/hassan/F-VUhO8c7Qo_05.npz` sha256 `046767cf1141f1973749dd2f221e9eb9d53b76e3f450f8867242fb37174091d2`
- `data/landmarks/tasks/hassan/HSkpYka6Jfo_01.npz` sha256 `70aad00fc784684143be169a5992b33e70540dceb73b32896135a92c01fa6f7f`
- `data/landmarks/tasks/hassan/NkrBTZl0vG8_01.npz` sha256 `518b8b8254f62d4c628bd074e004ad315da7ffe30b148adffa6aaad5084c98c9`
- `data/landmarks/tasks/hassan/NkrBTZl0vG8_03.npz` sha256 `91227a66a63f05614fea4467880f3be827e4392de66c49c397f6200c79cdfdef`
- `data/landmarks/tasks/hassan/NkrBTZl0vG8_04.npz` sha256 `cfe68445db0bc9aea86d0fc48246430542b396850a24f7419148084c1043c199`
- `data/landmarks/tasks/hassan/NkrBTZl0vG8_14.npz` sha256 `f8ceeeebe30e070d81cdc83f9d181a51cad9a79ed39f969c73bc55a2cc78c469`
- `data/landmarks/tasks/hassan/NkrBTZl0vG8_15.npz` sha256 `af8af829987c9a941c51bc10148fdc7495959adcbc72aa4b3a573fae821ad922`
- `data/landmarks/tasks/hassan/NkrBTZl0vG8_16.npz` sha256 `0a4c0395dba57e58bacc76e40f1edae092c0ea4ab054b963f0fa49a56e8f070e`
- `data/landmarks/tasks/hassan/NkrBTZl0vG8_17.npz` sha256 `c2564fb047eca7cf4f87a69a5a62ea16be5ea608d20ce96883c430c5f456c86d`
- `data/landmarks/tasks/hassan/YyUS7Aw9aiA_04.npz` sha256 `1a9b8ba7c30cfb30215de88dace231271ff5b4c5d375ea449828547098a206d5`
- `data/landmarks/tasks/hassan/YyUS7Aw9aiA_07.npz` sha256 `77e5733a8fa24078066aaef75c62a86409eb5bba0aa0d330b26911cbc9849a1a`
- `data/landmarks/tasks/hassan/YyUS7Aw9aiA_09.npz` sha256 `dc5c1d67e5fd2d2cf3fa01164dcf446c46d3cab07b738d155c106be73a2ce3ec`
- `data/landmarks/tasks/hassan/YyUS7Aw9aiA_10.npz` sha256 `ee07269f6825bc8e63f263072fa7ea6d83b62d0b4689e738f1c747bbfc2df053`
- `data/landmarks/tasks/hassan/YyUS7Aw9aiA_20.npz` sha256 `4fcdec10be833dcf6fe85d32db4a9014e35cdad3e9269486abd4694f920ff53e`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_01.npz` sha256 `3dbd12c1ddd2350fe1cac24f6efea9edfc209ae352179e55d348f2eb489f9757`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_02.npz` sha256 `7124cef8bd5bec4dfdb600fbe4426d17c12cde7b8d8688c5f3f3032f49bb5450`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_04.npz` sha256 `19378f8782c253b420c02dcb8c8f5c30d14eda2f8944fe8d5527c937a48cb091`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_06.npz` sha256 `56153ff97b5eee55577dc74ea5a3758c444bb0bca6191081a5abd4e7651f0f7c`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_08.npz` sha256 `ec3b5788e2508ed8a1912e121020c1e68c306b55cc6be7ffc6a708cc41325557`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_09.npz` sha256 `9f19c02aeb328c810aebf4ff3aef3c033075fb0f4264a48a59101a945dd5f26a`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_10.npz` sha256 `bb0b4b42ccf3b38ccd6d8e6cada776d5459953064541f0b3288300d19766647e`
- `data/landmarks/tasks/hassan/ZSrNnUIB6jQ_11.npz` sha256 `565656b59ab25af5240f7994050999ed63e0ee4f1a87197b06e54a253f92cb89`
- `data/landmarks/tasks/hassan/ahwB77lchB0_04.npz` sha256 `f1049a9e2e538bbfe972c518aa88e5eb15b2d53eb717276f27b1e2e6a473cf83`
- `data/landmarks/tasks/hassan/ahwB77lchB0_06.npz` sha256 `b1e5ccb2fd0b0cd08555c1b0cae6833b376ee5f90fb479e917dfb60d21e38311`
- `data/landmarks/tasks/hassan/ahwB77lchB0_15.npz` sha256 `7c37cd72536b4d785b0500dfca8fa89f221d805cdef8b7a5361337965117745d`
- `data/landmarks/tasks/hassan/ahwB77lchB0_16.npz` sha256 `10dda73d342dd70b3eb33e97b5dcbb6e63156de12b427ac89560db176afd0051`
- `data/landmarks/tasks/hassan/ahwB77lchB0_17.npz` sha256 `a4c4688cc3482b072ec1ea4f1add9ffa19bb1d3b12063f96bafbab9c4046a73e`
- `data/landmarks/tasks/hassan/ahwB77lchB0_18.npz` sha256 `614fdde081782ec8f2a0734ce47b0f87373554225fdeafe04b1238f7640ab2c9`
- `data/landmarks/tasks/hassan/ft7M3_zfuDk_02.npz` sha256 `8c7818341b7d18ab49b6d321eb5cca586a2f018d25869e0ebbda8574ffee0f65`
- `data/landmarks/tasks/hassan/p7tkjqLvSds_01.npz` sha256 `4363b66955050fb29eddc00bc886c977e6423a616cd7fd9ab65fc7ac00e8e950`
- `data/landmarks/tasks/hassan/p7tkjqLvSds_06.npz` sha256 `c006c4f2f4dd0e2666fa4bba4b772c649362f975ebba2705f010e9152fbf87e5`
- `data/landmarks/tasks/hassan/p7tkjqLvSds_09.npz` sha256 `391d29c6d40566535e1d53dc3b7b421f1400335307d6b41da69faa452277c115`
- `data/landmarks/tasks/hassan/u5rmVpqgzDs_11.npz` sha256 `a7ded55f96ac8a6a786e88d6aa2a50ad6eca64ee22ff5aba6d0e26573b21a464`
- `data/landmarks/tasks/hfad/pk-hfad-1_1.npz` sha256 `303f046d50c4a6db3be7397f9384ccf495c89c88655400e9866b4ca4b7fb2637`
- `data/landmarks/tasks/hfad/pk-hfad-1_10.npz` sha256 `363e173b19bf2a4fe7cb8fbc91aa6ba09753fbafb1cc91c45916095cd067b40a`
- `data/landmarks/tasks/hfad/pk-hfad-1_4.npz` sha256 `7c57331a386d23ec762c2f5092ecab6c3ce8131e8e059d00ee624b89f06157dc`
- `data/landmarks/tasks/hfad/pk-hfad-1_5.npz` sha256 `df5cc2cc4634da32459db2d0475376279dfd4ca882e7042b0b19f860dda5b6fd`
- `data/landmarks/tasks/hfad/pk-hfad-1_6.npz` sha256 `8acdd7069774a79286908811e103f7db06cb8562b0433ceb56dc30914bcb34c2`
- `data/landmarks/tasks/hfad/pk-hfad-1_7.npz` sha256 `2a81a3c0f010d6ef47e91f2c0c6c83b8991278b724cd887a3734bdbb0472bf68`
- `data/landmarks/tasks/hfad/pk-hfad-1_8.npz` sha256 `5c6e3f851a767cd7eca70c28d8c21fa1abafc979c5cf349dc210798ea429c81e`
- `data/landmarks/tasks/hfad/pk-hfad-1_9.npz` sha256 `9481b86297f25baeaded714f49d41c6a7c276ae6ca2fda1c39f68c343796c13f`
- `data/landmarks/tasks/hfad/pk-hfad-1_aaein.npz` sha256 `e9aedfdab7c667a6af1e1f60fa256942c2ff3d16533f6ce2a50438148de2e161`
- `data/landmarks/tasks/hfad/pk-hfad-1_aap.npz` sha256 `12ee46dcde580cd6bff47ca4d0314bdeaf31742e823fb9c1ee4b90b77f2b2194`
- `data/landmarks/tasks/hfad/pk-hfad-1_ab.npz` sha256 `2474b20104c00fdbb0f3dfdce604e2ea6bef1e0977126bde701922ba11acc7ea`
- `data/landmarks/tasks/hfad/pk-hfad-1_airplane.npz` sha256 `cf6f7a7648b0467852e3cc4786d4b8093fa7eea1ecba96144db8ed9fcae31690`
- `data/landmarks/tasks/hfad/pk-hfad-1_all.npz` sha256 `68bbb69a59fe1c872480e7bb4b0d1aed88e3c8e043868ee46cf922a1ba01032d`
- `data/landmarks/tasks/hfad/pk-hfad-1_beautiful.npz` sha256 `316330a2b5f7f59e4262e486db597758fbb19e7cfc20f63870aa6f85a672c0e6`
- `data/landmarks/tasks/hfad/pk-hfad-1_black.npz` sha256 `fefbe60fc9aa71adfd1a99594d87aa106b0256c279589135bfd36d48331a0c21`
- `data/landmarks/tasks/hfad/pk-hfad-1_blue.npz` sha256 `31e2063e5bdb00c2e12ce8fb95a0446a70699d697c404ae3dfc322bd8c4a0a4f`
- `data/landmarks/tasks/hfad/pk-hfad-1_book.npz` sha256 `984d05a24b9f54cae89c1de2aa73523e8d27524d8c541fb6ce7399aa2768fbf3`
- `data/landmarks/tasks/hfad/pk-hfad-1_boy.npz` sha256 `7c37b1a17ee05bc3697b21feeae94495039620648008841bffa994e2475e681b`
- `data/landmarks/tasks/hfad/pk-hfad-1_brother.npz` sha256 `5ed501be3d22b227cb8b719cfbbe01135d730ded2d08f84f68ff0283acff66c9`
- `data/landmarks/tasks/hfad/pk-hfad-1_brown.npz` sha256 `7a9c307cd2de3fc98a4d5753f64d2a70934ff5e0433348dbae2169b2ee3f4614`
- `data/landmarks/tasks/hfad/pk-hfad-1_busy.npz` sha256 `6371d46f03c8446b30a97f432a8c02f9b1f294df5889676e3c54453578aec078`
- `data/landmarks/tasks/hfad/pk-hfad-1_calculator.npz` sha256 `24ad901fb8b19d76aee8eb9cfad8601ddf674cfbf32e80cf05e64e676875cf2a`
- `data/landmarks/tasks/hfad/pk-hfad-1_cartoon.npz` sha256 `ed442af45a2d333ebd2daf740b9d6e0c74961c9ada137aad6b7b6b663a0069c3`
- `data/landmarks/tasks/hfad/pk-hfad-1_classroom.npz` sha256 `75cc629aee022a546c0a3a6b0da7ba86f9744679581b108cd9d0c2afde41c516`
- `data/landmarks/tasks/hfad/pk-hfad-1_cow.npz` sha256 `2c5afc6ef57e3d131d92ad00cce1ac14bbf8d3b65e177985b27d3bf69c0d9980`
- `data/landmarks/tasks/hfad/pk-hfad-1_crow.npz` sha256 `dad3e6a2c6b72b4c262769364c283178f63de47c46cb6e882064016b01ecfc4a`
- `data/landmarks/tasks/hfad/pk-hfad-1_daughter.npz` sha256 `3f4410dae4cf9f9c7c235650ebb9c585bc7a73168b6d2d3da2194e6041799323`
- `data/landmarks/tasks/hfad/pk-hfad-1_day.npz` sha256 `d3f0e9d7febee3360ca37cb12676748f8a2368471ae1e220f9be11f8a2069dc7`
- `data/landmarks/tasks/hfad/pk-hfad-1_dekhein.npz` sha256 `403e2c1257dd5e8d36b97045b1a9ff65eebe2dfdee3a61b0e01a1e1462f26721`
- `data/landmarks/tasks/hfad/pk-hfad-1_desk.npz` sha256 `86a73abb1a69c2b869a17a6bcb3c3d1fcdc9e427fbe2c557044b1f77de96ffda`
- `data/landmarks/tasks/hfad/pk-hfad-1_difficult.npz` sha256 `1dbe7119f232a44ac7de792d76f8d45f0a780c22a237acad9ac1f88ff8bf40ef`
- `data/landmarks/tasks/hfad/pk-hfad-1_doctor(physician).npz` sha256 `af5d7ce7838613f36139a398ea7d097ddef615978863115dc3139ec561b4747b`
- `data/landmarks/tasks/hfad/pk-hfad-1_dog.npz` sha256 `c7af62c9c3f64067588de2f0e34a476ae94fbef08b055709d65a69106619844e`
- `data/landmarks/tasks/hfad/pk-hfad-1_easy.npz` sha256 `652f13dee1d5bb461377c470d9e272b5276cd63cd339d0406d707ba2607c7618`
- `data/landmarks/tasks/hfad/pk-hfad-1_elephant.npz` sha256 `10db49715049da68dd202fe2f6474760a056844ad2ebaf3817fb38078a7ae802`
- `data/landmarks/tasks/hfad/pk-hfad-1_english(language).npz` sha256 `5a07822ffd6d60d9fc7e9df406cb33851626bc5fd94f49c3a68c0eecfd3b5984`
- `data/landmarks/tasks/hfad/pk-hfad-1_evening.npz` sha256 `58f2b89ec2492b5bd85277a450b513a167c61dcfa332bfb87c24286fa0ec17a2`
- `data/landmarks/tasks/hfad/pk-hfad-1_examination.npz` sha256 `46222cd5ce1530eed92bb9d2ed751942b897c5d35b3ffd05e13a6d2d6e81909e`
- `data/landmarks/tasks/hfad/pk-hfad-1_fail.npz` sha256 `b0875ce2f603ea685d2c5b3eb8b1f4242f25e9b1eb4510206bb7ae8e7e3e896e`
- `data/landmarks/tasks/hfad/pk-hfad-1_first.npz` sha256 `3e95bc111efeefa46c3a68bc87a7f930de52f828d3564022858d1be2bf76b6c9`
- `data/landmarks/tasks/hfad/pk-hfad-1_friday.npz` sha256 `20fead917ef92776f7353823f9ff2c8e70cf8e97e6a3261c7d9d294cb5102adb`
- `data/landmarks/tasks/hfad/pk-hfad-1_garden.npz` sha256 `c99a1bf639b607cec0a076628fec86317e909037934e2d77b147bdb6bbf7150e`
- `data/landmarks/tasks/hfad/pk-hfad-1_girl.npz` sha256 `9ff600c87141d5adcf1214b2c923f2bf7f51fc380fc2da81e407c8b54a08b345`
- `data/landmarks/tasks/hfad/pk-hfad-1_give.npz` sha256 `8e40ae698d8ca735cf26c549b734987e1d9cda2cb875c67874b33fdde131e05f`
- `data/landmarks/tasks/hfad/pk-hfad-1_good.npz` sha256 `e901de764e0c4b9b8caba57e7b4ab501b09dc301ac6229582e0daeeba10c8add`
- `data/landmarks/tasks/hfad/pk-hfad-1_grey.npz` sha256 `ba4e8f496b1cde036fcb2910739129838f8f48aa3d534dabdc54fc5aeefa3373`
- `data/landmarks/tasks/hfad/pk-hfad-1_help.npz` sha256 `26298c6d9cd6bff65a4749072c40fd4d57812ef5c6c1527b0f5c340fedcf8030`
- `data/landmarks/tasks/hfad/pk-hfad-1_here.npz` sha256 `aa1d8778ef740266fce0ac049a7d230afbaa07ff55bfd1e5c901754abbccbe3a`
- `data/landmarks/tasks/hfad/pk-hfad-1_hmara.npz` sha256 `bfab88a9962f0e9f68c2ef03745576888185fb9b188f5a1b3001ff755cde39fb`
- `data/landmarks/tasks/hfad/pk-hfad-1_house.npz` sha256 `c8c3109e68f655db584bee2d82a61bf4d4581fdb9bcc3eaac3071657e90ebfff`
- `data/landmarks/tasks/hfad/pk-hfad-1_husband.npz` sha256 `c61f731737896eeaf2cc97fc1e7a4ed5b498f1a3214ea6753642397636fb9a7a`
- `data/landmarks/tasks/hfad/pk-hfad-1_jaein.npz` sha256 `675f57411d298c9a4ddbeb545142ee2d52e68d1f9067e9de3c623fdb09e65bc6`
- `data/landmarks/tasks/hfad/pk-hfad-1_kesa.npz` sha256 `0e6bc7befc1ea29ee5fd93aead21e766ec0c9a9d5b8f29c4ac1d448936958405`
- `data/landmarks/tasks/hfad/pk-hfad-1_krein.npz` sha256 `3ddd1ace5cb84bddeaa1130f184443faac2e251ef77864aef01ca8e98c2e59f3`
- `data/landmarks/tasks/hfad/pk-hfad-1_library.npz` sha256 `9ff9050e23ea69181e4266afc1407c621ed3287d4351f9bccdc9bc49a70b53e9`
- `data/landmarks/tasks/hfad/pk-hfad-1_make.npz` sha256 `ecabf2707e140458ad5f9ccdca5ce2292583e032bc4d24790bca08e4b3d8bcc8`
- `data/landmarks/tasks/hfad/pk-hfad-1_mera.npz` sha256 `7a426c7204c5c7745baf2ec6d06db097b9bcb61b591e575e28ae23135be5ecac`
- `data/landmarks/tasks/hfad/pk-hfad-1_minute(unit-of-time).npz` sha256 `96c77c53060cf8ae8607daabbde10b12816e3efa2525db875c70feeccd9fcb82`
- `data/landmarks/tasks/hfad/pk-hfad-1_month.npz` sha256 `dd3e24ba0e0e94478e1930ab8a5887f7f8c3f0f38bef9d85fef907b97d7b860e`
- `data/landmarks/tasks/hfad/pk-hfad-1_morning.npz` sha256 `f92ae4586cf431cbb491ab44a69629973ec6e83789a36762fb1dc5e74981db57`
- `data/landmarks/tasks/hfad/pk-hfad-1_mother.npz` sha256 `aa61780e87fc328fd03f853a25153df000d18d33c1ac236862fd720d417eff09`
- `data/landmarks/tasks/hfad/pk-hfad-1_name.npz` sha256 `18cdc7bc081f1c781feea198a24a89ce7d60d86769e559acdbfb50cbfba98828`
- `data/landmarks/tasks/hfad/pk-hfad-1_new.npz` sha256 `69f360bb728d0d15d0927a1e5eada2e616a608239beb397f520263d5e0b8941f`
- `data/landmarks/tasks/hfad/pk-hfad-1_night.npz` sha256 `8ca8f2c8225a53a7f21b0f91298d5cff2e1d0011c718f786a53e3cc1e2293965`
- `data/landmarks/tasks/hfad/pk-hfad-1_notebook.npz` sha256 `2e478e6e06fa9c81d10002f58091bbc4ee41372f31aa7445d56e3e19ece63972`
- `data/landmarks/tasks/hfad/pk-hfad-1_peacock.npz` sha256 `0f6d6fb4a402c39f8a82723591e075ed3a17ccfe5c7785645a9b7db770055626`
- `data/landmarks/tasks/hfad/pk-hfad-1_pen.npz` sha256 `3ab06207ee5b7ab62f42540709874ad867463716aed11ab382b20e97947ccc22`
- `data/landmarks/tasks/hfad/pk-hfad-1_pencil.npz` sha256 `8cbc500d5de5a9013436b185dfafacd2e75c0bd406d18d9502b0c7ea42f5b588`
- `data/landmarks/tasks/hfad/pk-hfad-1_people.npz` sha256 `3374605860ff15ea23972f5b7a6a8a5f52e90fe3bdde76be55910088a231f8db`
- `data/landmarks/tasks/hfad/pk-hfad-1_pink.npz` sha256 `4854ac15b3a9fa4296cd4dbbca4b63231f7d14039a9dc219a0f3737a1130fb1b`
- `data/landmarks/tasks/hfad/pk-hfad-1_principal.npz` sha256 `84787e621a249b228e6048c33b29bc09ecf3d3ea1766d2ae93eca5485bfb0943`
- `data/landmarks/tasks/hfad/pk-hfad-1_red.npz` sha256 `5ed64f58b423485542750730f8dc9d4967a058f9a5ac1d67fa940d31f92d9694`
- `data/landmarks/tasks/hfad/pk-hfad-1_school.npz` sha256 `ec8382acfe011a515305ceb2184a3920863bff2662953f939644992f1d7dad70`
- `data/landmarks/tasks/hfad/pk-hfad-1_science.npz` sha256 `b3008f5ebd8b14d20e8638baecf67286cca38dc907199c206aea4d59c1dd341a`
- `data/landmarks/tasks/hfad/pk-hfad-1_sharpener.npz` sha256 `84d72587630b73e0ce76e9dbb4a4eab98b1ad996fe441a393d0c0157935d822b`
- `data/landmarks/tasks/hfad/pk-hfad-1_sister.npz` sha256 `85bbaaa44b5e77ca79f7286df4b80ce6b355d95521276f36cad6f71ffba05dd7`
- `data/landmarks/tasks/hfad/pk-hfad-1_son.npz` sha256 `f8b491eff5beba2d4bb9ac7300082652024ded4ff88a72053b9474135fc0b593`
- `data/landmarks/tasks/hfad/pk-hfad-1_start.npz` sha256 `4801ad9006b5285aa677d1092fcb4ed3b7573a6a0ff1f224326ef2c5c74bed5a`
- `data/landmarks/tasks/hfad/pk-hfad-1_student.npz` sha256 `18fe0a7de089f89801d5c2d01b914d0227b18703b6d8fda51f69dab044933cd9`
- `data/landmarks/tasks/hfad/pk-hfad-1_teacher.npz` sha256 `af172b0fb0c6d73ca34b45149e60d02dccf4ce2ae285dabd0309eb9f260e75d4`
- `data/landmarks/tasks/hfad/pk-hfad-1_timetable.npz` sha256 `52f56c5e31c47aab6ac2aed4f400fbb99d6223a71f01e5214e73d3f980314a9d`
- `data/landmarks/tasks/hfad/pk-hfad-1_today.npz` sha256 `8ec62b22ac4de8ad1a21134078ee96087b7bdca01371a33b6b17141209c95d78`
- `data/landmarks/tasks/hfad/pk-hfad-1_tomorrow.npz` sha256 `88ad88dfb2f9b55bc4e0b1a6a5374a7518469dc77ed7e59376515bc58ae4b85e`
- `data/landmarks/tasks/hfad/pk-hfad-1_true.npz` sha256 `28a6b39b6ec5814b5257830929fc3a550ec90e68c3d8fdf038178c75881e9358`
- `data/landmarks/tasks/hfad/pk-hfad-1_university.npz` sha256 `d73159ccb198457007122c8cbd9bcef5f816b5da4b28295ed2f1c63000b358d2`
- `data/landmarks/tasks/hfad/pk-hfad-1_urdu.npz` sha256 `c071b3006b5bf0a8a5f3e5b3630805a342707879dad0ae3cd9107311dd28b185`
- `data/landmarks/tasks/hfad/pk-hfad-1_wait.npz` sha256 `f96738a4ec9736d8963a7db3de2720d0a95336c0055ee248c0e130be2414c907`
- `data/landmarks/tasks/hfad/pk-hfad-1_walk.npz` sha256 `9ac7a94f8c3058bc9adef6bb8e580ade72ca5699459869908fea67d645b8c32b`
- `data/landmarks/tasks/hfad/pk-hfad-1_we.npz` sha256 `ab04873ab00529db8d654d86fd4f38ec3b70ee32186681b880ff7234ff5db63b`
- `data/landmarks/tasks/hfad/pk-hfad-1_week.npz` sha256 `8c9d7f3b23cfd6e1151785258e3447ea960ad694c6932bba328e08e278dc191e`
- `data/landmarks/tasks/hfad/pk-hfad-1_welcome(reception).npz` sha256 `aaa8f63d6bd021779dd4813f9dcdacbb2bdcfd774f9fc5351f501ff3fc3bdb93`
- `data/landmarks/tasks/hfad/pk-hfad-1_what.npz` sha256 `3ca10a0b2b220c4d5ae0d835b1f28cea738612588b4602726de4a1ef26a8f416`
- `data/landmarks/tasks/hfad/pk-hfad-1_when.npz` sha256 `52e7f74b08a055c91bfb0544cefc4641302af7e2e6c3a277bb8940ff1e4e7034`
- `data/landmarks/tasks/hfad/pk-hfad-1_white.npz` sha256 `6a4bc686a98c6dc8e92f4d3a0935d71dae822f6b52fd52a1cca0b8f53753e2ac`
- `data/landmarks/tasks/hfad/pk-hfad-1_who.npz` sha256 `f15f618a0612e39d40c7cbe3ac8fcc4d732b64dc7191897e23c0aa7006d1274f`
- `data/landmarks/tasks/hfad/pk-hfad-1_wife.npz` sha256 `8afa40c18aaedf81cbf362ef755623a7143d9bf1e0b150e922a33529a5962eb3`
- `data/landmarks/tasks/hfad/pk-hfad-1_work.npz` sha256 `8f3a1d16e63412f7ec423bc2f811b007e7437dd61c856489a70f833ef57fb0d4`
- `data/landmarks/tasks/hfad/pk-hfad-1_wrong.npz` sha256 `e1e2e53bf2d53fce0a4a2ce74f44230b6439fadc9369c4ee0a88099bdf31b817`
- `data/landmarks/tasks/hfad/pk-hfad-1_year.npz` sha256 `126dfb0b77e0573023b12a7842032e83f47a2a5e53e48d1fbca2df0e9812686e`
- `data/landmarks/tasks/hfad/pk-hfad-1_yellow.npz` sha256 `00c71c0c560f4e9f40825ed5a6a279eccf59ce7e88cf4733b14fbda10d9cd1ef`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/5456-beautiful.npz` sha256 `3968496ad2d42420fd4afa98764ce184a0156bd2aa24090956ff7c9522e21f13`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/5478-busy.npz` sha256 `4dcf2a30208f9ddfef7edbd8ce3b3123425c2cff0e7f7c4df883391e2427ec60`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/5539-difficult.npz` sha256 `536f67ead3c7e7662a6c1094f8bceadc0cb9e2e3817b240a21ec8eee1bce946d`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/5558-easy.npz` sha256 `017ddfc8ee69b8f70a407b24b87b3de06e9abe468b0257057949e73d07f4764e`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/5751-new.npz` sha256 `9965db85c3684eb0c874300575a75e644be4a72a810a6e342bb5d3fbfa51c9f4`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/5937-TRUE.npz` sha256 `0f0d2127c87683c6f194947f36270576f323e41166df078b74605da1772c49e3`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/5990-wrong.npz` sha256 `3183d5dfa77fc4c19b11f69f158964592d22666b99b76f61fee1b1a0d85dfa13`
- `data/landmarks/tasks/psl_dictionary/1-adjectives/8037-good.npz` sha256 `f774e35b95a54f01f87bc80a63584f2257a5db97581785fe3b462642a1bf5d88`
- `data/landmarks/tasks/psl_dictionary/10-around-the-house/421-garden.npz` sha256 `1c269838b5411ed1a5bb929c01ab3e7c4a4b3f62db4c53cc316999a6b666c703`
- `data/landmarks/tasks/psl_dictionary/10-around-the-house/8060-house.npz` sha256 `e934ae27e3f051c851a0be686529fcd564db4f5d8e07ba4fc2e3960d9e9ac382`
- `data/landmarks/tasks/psl_dictionary/11-arts/435-cartoon.npz` sha256 `37b7c4e0cde772ee568d2b4056ba3313258a32ce035efe641fd5be60f0f12f12`
- `data/landmarks/tasks/psl_dictionary/12-banking/600-name.npz` sha256 `9df120d284aa9873648b4fb7f48c188e3f63c89af3e4828ddd83e8ae601e91f9`
- `data/landmarks/tasks/psl_dictionary/17-birds/742-crow.npz` sha256 `21f948687a68f889c4186acb641cfbdda94e3115265ac483ca7ad9025f8d2b52`
- `data/landmarks/tasks/psl_dictionary/17-birds/761-peacock.npz` sha256 `49441e6478aa37f56d2a716ebd10d1c0a173cd81b73b9b2250a6188f562c8be8`
- `data/landmarks/tasks/psl_dictionary/2-adverbs/248-now.npz` sha256 `5e439ac2fbcf5694ec852069b0bb07a5de8c5ddd50181a6b0e6977257c949262`
- `data/landmarks/tasks/psl_dictionary/20-buildings-places/1015-library.npz` sha256 `fd1982be4a78b2f344eaface8283bd4d44075e3bd7657fc2a8d43e7037d88e89`
- `data/landmarks/tasks/psl_dictionary/20-buildings-places/1052-university.npz` sha256 `3096e3e40caa29d524f85c3a534fdf55ecbf32be8e9d843b44fc248adccdd131`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1157-day.npz` sha256 `7da26533b311e0119b4874312140c5a0854f37297281d9732ae46561eb8d5565`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1160-evening.npz` sha256 `5dc2d7fb7337f0277bd6ce60e051f5caa81c021351ab25098c0ee6198ec517c5`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1162-friday.npz` sha256 `1cda15a7a66e5a97a1e3aa7b120316b6f47a9f8f7a761a4a31f37d24047c648b`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1173-minute.npz` sha256 `3c06a96edbe1f6e53fd16edaae9f0b12380efdffb3979607717408d880f7c67a`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1175-month.npz` sha256 `4aee172a4997dda6aa9a856b54d35e5f72a65848efce4a224ca2c8a4e539621a`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1176-morning.npz` sha256 `9d25be03bc5b35844ef057cda323b6ec107f21cc15e4a0fa380cbbb9ec0df8d8`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1178-night.npz` sha256 `03952f0bb713694bc144e4ac873d0ca657fc7b95f5624100fc3e8f75284fead8`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1193-today.npz` sha256 `7255abef42a3aa0b3f99d116fa18cfd23808880be750997dfaa9918ff647e93e`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/1199-year.npz` sha256 `27f9476c1b90cac37535beced900f38cfe743f209f8ae5d61f8078a985f1dfb5`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/8041-week.npz` sha256 `d7d9a731b35c622d7ca929b63236f0feef3c0e41509b882b9cd78fffe961337a`
- `data/landmarks/tasks/psl_dictionary/22-calendar-time/8043-tomorrow.npz` sha256 `22cd353304180ab651df00013fb7919771b51be910cc94128479dc315a697e7d`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1273-book.npz` sha256 `e2585e7dce09944bc58d4d46b7d71d09f6fedd8b1ba90fff82991abd11ce440e`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1278-classroom.npz` sha256 `131a1208fe25039a6e7c8a39e0b237612aedff228e905b0a8fc722f912a42224`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1281-desk.npz` sha256 `c18b3d21ef922b9bfd887cfbdbf554fa2f2194e0bd323a312f5cb71c9d0e298f`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1288-examination.npz` sha256 `8b63be5ed7e89fe1988be5243603a80226730de139694f884b7aa43337e80e6e`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1289-fail.npz` sha256 `5f80d7ac7a9914be5213336baf309e1933a35f178feead2a4d21992d57bb7bc0`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1303-notebook.npz` sha256 `fb6edd642b61c14beb598a247bab3963f445bd912d1dd48ea7b530ca026d2bf2`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1306-pen.npz` sha256 `09f270b3f5fe02e122badef3d4f1699dbf92499a41305a4810019e66da43bf81`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1307-pencil.npz` sha256 `38b8d8aadcee4a8ebf549a9eb13a0cf94ed2c2e1e36c52a193461acf719e6c0b`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1313-school.npz` sha256 `8e6c74477e9b61df404a6e710cb707d5412775e3a3b694d69915c2d8fcd890ff`
- `data/landmarks/tasks/psl_dictionary/24-classroom/1317-sharpener.npz` sha256 `efb5da06e8fe5c3e0e23c567e409a6524b1f8615059d29e8d3ff04c6e0b9b8d0`
- `data/landmarks/tasks/psl_dictionary/24-classroom/7387-english.npz` sha256 `27ea03fe0d950c83d576bb86332fb9d2b501af916695db2e49d0384536328b6b`
- `data/landmarks/tasks/psl_dictionary/24-classroom/7764-timetable.npz` sha256 `79d8b5251e23e74ea02db9ed355f587819c0b2fbb2cd53e464077e758734ebcd`
- `data/landmarks/tasks/psl_dictionary/27-colors/1435-black.npz` sha256 `e431a182587dcfacda0ff87e49269d0d562ff44328a490446e9536e0f233cbbf`
- `data/landmarks/tasks/psl_dictionary/27-colors/1436-blue.npz` sha256 `d6f6b02616bce2d1621b2ba073778619ed40d58d8b263910db63123ad657b1e1`
- `data/landmarks/tasks/psl_dictionary/27-colors/1437-brown.npz` sha256 `55f8b5bcc0dc22a91d3858e86a7167340ab308d849f7a0eaca917b7cf3e21edc`
- `data/landmarks/tasks/psl_dictionary/27-colors/1442-grey.npz` sha256 `01922006668d0c9562bc51319835e6af7677ea686cea7492547761db300490af`
- `data/landmarks/tasks/psl_dictionary/27-colors/1446-pink.npz` sha256 `6d9aefa44064f1eb26f4d60b7347e63418d495abacb6f3690f55d8b735bea704`
- `data/landmarks/tasks/psl_dictionary/27-colors/1448-red.npz` sha256 `516fc4e751b5bb76869eee7ca22ef7d02c4c163e82e1af102f8dcb1eb010113c`
- `data/landmarks/tasks/psl_dictionary/27-colors/1450-white.npz` sha256 `ff5e4e460ad654f881e9b34afd6e155a08bd5aa603cc86d923757cc6829d4cba`
- `data/landmarks/tasks/psl_dictionary/27-colors/1451-yellow.npz` sha256 `80c8444638cad67401e8d33fd8b78b804434a3606570700487e97d63e9f46b24`
- `data/landmarks/tasks/psl_dictionary/3-airport/162-airplane.npz` sha256 `0063a98bc643e40a486643ad1c05b75d53d4da06296168477553e67664133d64`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1606-boy.npz` sha256 `17d3e56f7ca5f9acc93defa2ff2a7d1d56d9c0e7b77e20901593beb168ab8096`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1608-brother.npz` sha256 `4428921c11a1f18da196b3ba1795febc02b6fdd146ea4b90e52ac389307a6525`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1622-daughter.npz` sha256 `dc764a1ec3778f1a5c7c4e920d7c52640af48b84b36fdf0406842677789ba445`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1650-girl.npz` sha256 `a0c5d83708db141f8579bdb3b019220c8574eff27ef36dc3bc5a56b6c6d89e85`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1670-husband.npz` sha256 `23a8ad8807b395a9649960dd7a46c8486263d71cb9c74f2f40250b2fb6d00b04`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1696-mother.npz` sha256 `8262cc4ddec2630fbc0dc0a91f034bdefab839d6becc286e738ac1ea3ac998d1`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1715-people.npz` sha256 `68e4cc1e0e2fe675ce140108d8d90b8df4bc0afdbacddc68cf5829af2c2acdba`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1728-sister.npz` sha256 `b0b3c84b03b1a8cf1d4c089537a15d5e6d133905612933cf80346950512ad129`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1732-son.npz` sha256 `ab30232d6db0ab946b666ca97ad926804279cc77267fd576909c96a4d7df18d3`
- `data/landmarks/tasks/psl_dictionary/32-family-marriage/1745-wife.npz` sha256 `33be0b62f60d5beea9a0036f2fee909a0e33251ee294ac103c9970bcdf612c67`
- `data/landmarks/tasks/psl_dictionary/41-grammar/7483-here.npz` sha256 `aa1c9ba4855a0c2b2943f273afaca7b55857ad4cd94238d95a0bd8a26bfcf733`
- `data/landmarks/tasks/psl_dictionary/51-mammals/2857-cow.npz` sha256 `960d6f2b6c57f4996dfc2e5b4f80403d2cfa3b14cd695a85fbb1cbd5665e7150`
- `data/landmarks/tasks/psl_dictionary/51-mammals/2861-dog.npz` sha256 `7cdab4d393907d6d22d2ba7627457688fe9dadc8e5b0e43e3a119090e43cd8a4`
- `data/landmarks/tasks/psl_dictionary/51-mammals/2863-elephant.npz` sha256 `fa853c9eab57828297ddca0ad012d6b2fac65695043b41daf2228ff6c5cc6bd9`
- `data/landmarks/tasks/psl_dictionary/53-mathematics/2943-calculator.npz` sha256 `16e56f733404b876153343891db8dda72b7b6c3e90b03f9bb2424ce2721ba391`
- `data/landmarks/tasks/psl_dictionary/57-nouns-general/3622-science.npz` sha256 `cb0eff690cadc616ee40be1548882e9227a57d07c278ed39c271e237c347e1b2`
- `data/landmarks/tasks/psl_dictionary/58-numbers/3702-10.npz` sha256 `9bf522f22ded7516127616f76e8a90267ed2deddb5a0b78f3ccc3f6705629032`
- `data/landmarks/tasks/psl_dictionary/58-numbers/3719-first.npz` sha256 `867a965300ca218dffe32560f6befaaffd4459c6d8b7764750ad9879dc1793c1`
- `data/landmarks/tasks/psl_dictionary/58-numbers/6006-one.npz` sha256 `694f79f82d6f396ee0b3533074ccf205f464a15da8814ecc853d5575d502d177`
- `data/landmarks/tasks/psl_dictionary/58-numbers/7378-eight.npz` sha256 `25e0cf2e9d2c5a87bf81e3fa438a324bde9d9a2645800b7b049be0482007d0d6`
- `data/landmarks/tasks/psl_dictionary/58-numbers/7426-five.npz` sha256 `1dabbe3506081125b9d7328cc09838e0ce73d3e5418e740660bb9cecaca6a9f3`
- `data/landmarks/tasks/psl_dictionary/58-numbers/7598-nine.npz` sha256 `6e762842bf358df85c6d0f7befce0d3b5f05fd487673b9dfaee75770569bf511`
- `data/landmarks/tasks/psl_dictionary/58-numbers/7708-seven.npz` sha256 `1595d12b778c5750b246a1b8fbbf2f39dfce7cb8a4d6b68d4664c4e14fa61aca`
- `data/landmarks/tasks/psl_dictionary/58-numbers/8032-four_number.npz` sha256 `86df76ff5f9ad4844487a05c140dec03eeb1ddbceba023b171cff6c90269eedf`
- `data/landmarks/tasks/psl_dictionary/58-numbers/8033-six_number.npz` sha256 `5346d58c7e456fa66d09fa1be99d2c7b8a9fe7da9b9ec1280d95c9d1d38fa461`
- `data/landmarks/tasks/psl_dictionary/60-pakistan-places/3862-urdu.npz` sha256 `5ddf665b403b6a5ccbddd71430c6a6b8fad4ed4845c3dd2fe69c1f873549394c`
- `data/landmarks/tasks/psl_dictionary/62-professions/3957-doctor.npz` sha256 `7ca42024ab253a251e639e6eda4af4c43ddc0ca86ee5c6a1d8614b7cd4f5c0a6`
- `data/landmarks/tasks/psl_dictionary/62-professions/4043-principal.npz` sha256 `df2b0997cec030fb8b32e7b1592acf8d754fbc9c4ee9aaf96a82f957b69b5faa`
- `data/landmarks/tasks/psl_dictionary/62-professions/4072-student.npz` sha256 `a6e7860cc6388486bac7e07ce64a19b1140ab77f55177fa67304b68c1ac19358`
- `data/landmarks/tasks/psl_dictionary/62-professions/4079-teacher.npz` sha256 `4f9cd0fb0332a919d494f374a9108dfd6da6ddaf76c9b71bb630a55d88de6eb0`
- `data/landmarks/tasks/psl_dictionary/63-pronouns/4092-all.npz` sha256 `12b53755e7df47948208aafae8ea5fe4443bf5a158f625bbb63c734921b31254`
- `data/landmarks/tasks/psl_dictionary/63-pronouns/4106-mine.npz` sha256 `f8e884a998c12c479840f5853ec2312e74a88cbd0addbfa04110fe3e6dbdc697`
- `data/landmarks/tasks/psl_dictionary/63-pronouns/4113-our.npz` sha256 `5af1a8ab21851bb13bc70cb4b78fd9bffcf5f1042c59a9637b470d77daabde2e`
- `data/landmarks/tasks/psl_dictionary/63-pronouns/4123-we.npz` sha256 `f595d6268331ef3b5fd0434b4d88875deca1ef42a101b75bf13f60f4ca3f97cc`
- `data/landmarks/tasks/psl_dictionary/63-pronouns/4124-you.npz` sha256 `57376af3545e050b51e1b1d5a6df710e606db01f89dc856d686b76ce08d77eb1`
- `data/landmarks/tasks/psl_dictionary/65-sentences/4324-how-question.npz` sha256 `23c4dae335ea9777ae3a3d385aba206a25d13326dc9b54a0ad0b3c4e147adcef`
- `data/landmarks/tasks/psl_dictionary/65-sentences/4380-welcome.npz` sha256 `11c361743deee6c3696b6f97fec07bfe9f205d5a3231cd466de8a3ac142e9f75`
- `data/landmarks/tasks/psl_dictionary/65-sentences/4386-what.npz` sha256 `15e5a613d33d09642ce97534540228bb42a1e14f45ddb0e447b2acc918be223e`
- `data/landmarks/tasks/psl_dictionary/65-sentences/4387-when.npz` sha256 `65f2a767f1215c5d568c347966d250ed8734a4df54687db10c7e3918c4177326`
- `data/landmarks/tasks/psl_dictionary/65-sentences/4391-who.npz` sha256 `d8b6e77576aefa1a1784a5859bd0341536515cd64f377296dc1bb9348ae85da0`
- `data/landmarks/tasks/psl_dictionary/72-verbs/4909-come.npz` sha256 `f79b24bd347b2e57249ded56b35813e2a113e7a57c7ab87df802f93029fe0d4f`
- `data/landmarks/tasks/psl_dictionary/72-verbs/4981-do.npz` sha256 `7fa39da697395bf098f40e2bcee2ffae866403f8557135c3c6dd4aac6a7d1c34`
- `data/landmarks/tasks/psl_dictionary/72-verbs/5058-give.npz` sha256 `e8b063c473cccf597fad58ae34593cd739823c2bd142d8862a8764b97624e79a`
- `data/landmarks/tasks/psl_dictionary/72-verbs/5059-go.npz` sha256 `54aab551b7401cc4a9a6eea8360e50ae59f72ac193e3d7042c0ca52908a3e4b6`
- `data/landmarks/tasks/psl_dictionary/72-verbs/5071-help.npz` sha256 `4b0b20b9532e0cca4d0bb7afceb21083a0be2057eabfc96bba6cd8ec78048bb5`
- `data/landmarks/tasks/psl_dictionary/72-verbs/5124-make.npz` sha256 `d68c7d104f91d5fbdc4d36f4bad43bca80067581829c56cfa18faf4375f32163`
- `data/landmarks/tasks/psl_dictionary/72-verbs/5312-wait.npz` sha256 `7f6e6c08663bca064aa2b81f77a6a3c127f13e6a9548cdea8b9857a3c36dba5c`
- `data/landmarks/tasks/psl_dictionary/72-verbs/5314-walk.npz` sha256 `af5899e9770b5c98e49e37e9acf926e6939620ca1181f4800d4c6942d6e70747`
- `data/landmarks/tasks/psl_dictionary/72-verbs/5322-work.npz` sha256 `8627c3a8e518db29dea7570af593d95f1fea5e0453a9c288b344ec45d017d9f0`
- `data/landmarks/tasks/psl_dictionary/72-verbs/8046-start.npz` sha256 `b41384c71236e8e7f44eee5cf165562c16dcbd2a2a3f91daa019a576225de34f`
- `data/landmarks/tasks/psl_dictionary/72-verbs/8102-see.npz` sha256 `f255aa01fad945621e5bd6b8899360b788a946bbadbae9a08a88838634bfd191`
- `models/mediapipe/holistic_landmarker.task` sha256 `c20eff27c9108c741e63559f8bf8b096265bc6e7cd40b639f6c667c9c86ef130`
- `data/external/hfad_replications/person205_front_raw/pk-hfad-1_person205_front.landmarks-mediapipe-v1m2p3-holistic-json.zip` sha256 `eb1631c688a28919a885f2775e370c8bd5d2d865f61a7d43aa7b90357ba4a9de`
- `results/analysis_hfad_rep/identity/p205_same_sign.csv` sha256 `e3de486e5893a75acf867919bc71c5170eb90f25df2a9f0e6d9c9cb200ea8262`
- `results/analysis_hfad_rep/identity/tasks_identity_verdicts.csv` sha256 `1e755cc91e15b7f0840965f6af4d7924af650d5df21486bdeb15ec9f3d8aff51`
- `results/analysis_hfad_rep/identity/body_identity.json` sha256 `c7d6d1d31d526d237dc8d81128676d287c3f3f73c8558a1c78ff65f4ef549ce6`
- `results/analysis_hfad_rep/identity/body_summary.csv` sha256 `ea052012c2f5be2f618c1b65a334d9855fe475bca9d065f03e0a2fa0ba59e055`
- `results/analysis_hfad_rep/identity/face_body_run.log` sha256 `f30088b6dfb00db35060e2bdbf221ddbcf5ab0eeb31c533505a781c3d24bd1e5`
- `results/analysis_hfad_rep/identity/face_identity.json` sha256 `a73eca5c0431438d85fdd675c2e7fe7be1fdb1f097162a6ce227165481deff26`
- `results/analysis_hfad_rep/identity/face_pairs_summary.csv` sha256 `a4b8a497e9d300ee16d7b1f8c4f393cb4d0f549c81c7e2aeedd59eb8edf9d8e7`
- `results/analysis_hfad_rep/identity/face_person_level.csv` sha256 `d6737a05419ed941f7c850471d4475f73f92b540119dc11a5f1de9a0b2128f21`
- `results/analysis_hfad_rep/identity/identity_verdicts.csv` sha256 `a927ce8fbb72b8e4fe5533274ce42bc11b3f151be2b7fb3f9045075144c36dc0`
- `results/analysis_hfad_rep/identity/identity_verdicts.json` sha256 `e669647f95016e30b4d645b3110e60f93fbb5a306931f3e73a5eeea65325ef60`
- `results/analysis_hfad_rep/identity/p205_same_sign_summary.json` sha256 `174a54ef7a22d4a9e975ef56a4ae54162fb152f4ceb854c8b03243bf36a9233f`
- `results/analysis_hfad_rep/identity/review_distances.csv` sha256 `f32b2f1811a9d1f09249ada40528f7fe37d2107651818af1ccbbc040c8993505`
- `results/analysis_hfad_rep/identity/review_run.log` sha256 `d9a93df3f89adb69d5dbc699b25f5aa6fe1b6bdc798db6d407e23d16bcc9194f`
- `results/analysis_hfad_rep/identity/signs_per_word.csv` sha256 `c6958eedd45bb26557197aa2cc7c2177a24d7494cee6005d5ceafffb948f4185`
- `results/analysis_hfad_rep/identity/signs_run.log` sha256 `036329168c6da82dd01c0f252d56f9ef2f30e9678e756bc4b3c3e6d32c0f7ef8`
- `results/analysis_hfad_rep/identity/signs_summary.json` sha256 `c351a06943e71b9231a0155aa5e5a612e5df12af9a5e7f66ec7e2224a87ea8f6`
- `results/analysis_hfad_rep/identity/tasks_face_calibration.json` sha256 `24de7e199905e5dc7934e61c91410d54f7c80018dc55f02881ef82f84520630a`
- `results/analysis_hfad_rep/identity/tasks_face_run.log` sha256 `80de5d914ab7a03547f2c561ce3805e9416adaf8609d0df4e0f5babee21c652a`
- `results/analysis_hfad_rep/identity/tasks_identity_verdicts.json` sha256 `990bb2732620fe7d1ca67056c7f23fa68c9fec24810fa5098797520f9812558c`
- `data/qc/hfad_rep/trim/trim_01.png` sha256 `4de3831ad8bf6781dd8b216445ab2c1d756dfb01202f7121e8081c4b786fd8fa`
- `data/qc/hfad_rep/trim/trim_02.png` sha256 `6c5f4e9b9bd9a5f43c24344432b421e8b85fd496aa7506fa516e7e195819d3c5`
- `data/qc/hfad_rep/trim/trim_03.png` sha256 `b0edfd2be20832a53c4455ea15b626544105af5fe61ad0b7e8446aa378076079`
- `data/qc/hfad_rep/trim/trim_04.png` sha256 `6bc92f3c1d3ba4d9668648358a6a551611ea209ddff216c718f00375613dec5e`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-0.json` sha256 `17d3a9b1c1e3b44f6838a043c5a0b445cb3e84b1fc429d5c6c0a933e3ebbd06a`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-0__pred.csv` sha256 `0b8bd1ff106dafd3e5118662e036170556812ffab92d1cb6968a33251f8356b8`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-0__logits.npy` sha256 `523b8f415dc862dc3d81b5c4b21a9449b5d5d70674140b5f30dafe6f66804a95`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-0__hassan__pred.csv` sha256 `4644bc52c2fd0760b4bde7bf85f160fac9ca2a7a51262d7da97ba4cd6bbd8747`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-0__hassan__logits.npy` sha256 `d3af4d24b312cf3df16aec01706fee1d7abc676da3ee9368d0dc723ad2e2e2dc`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-0__paksign__pred.csv` sha256 `150f185ea1206971f1d776f48011a2c48bda0d3e301d4bd6620f04c8361c18b4`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-0__paksign__logits.npy` sha256 `3f71f79680a3eacc8878c4bf07d59829401062181e19c82de276dc68e0c80c3a`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-1.json` sha256 `6768abc989c24b44cf5fa9b70ef01b8c027d052ad4143aff6bbede5523428435`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-1__pred.csv` sha256 `001d024deaf44dbf908278739d931a1f6434dca1b5bb26f837a7640ac449044c`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-1__logits.npy` sha256 `9f5214d8d1b44454468f7af63b4add8697d3bdd4b83a575d5a0c42e251f773e2`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-1__hassan__pred.csv` sha256 `910b8d8912131d0f7580fc0fde44b8d41b61e28b0371e46af7e9200a22e4a482`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-1__hassan__logits.npy` sha256 `0ef272dd8038a2f242e374d28db1ca6ec4a091539ebf1d4f7adcccd0b54bd5a3`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-1__paksign__pred.csv` sha256 `9e45621016cea19a127e9963d9f99914f68374ec92120cd4898bac359e26fbc3`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-1__paksign__logits.npy` sha256 `125839a69988c1b218b71cdc80ff1c69003a52383c25a37ba620acac584e6304`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-2.json` sha256 `1fa7bdebe8a2b4fc3400a6add88c1e18b8e1039bdd5234071266f9884ba6ceee`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-2__pred.csv` sha256 `866f1bdbc72cd6aa80562efba0466124539f664b0fa955a3dd8c41ca09b5c998`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-2__logits.npy` sha256 `f94646e8d117afb4922a4f37516ef6c5e77fe1b71a3485529d9d6f1066b8e221`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-2__hassan__pred.csv` sha256 `6142901b021c0d2c002529217a2f7598c58eefe9b9f01aa988d7f4acba5660f5`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-2__hassan__logits.npy` sha256 `9e2be7f0a0fee22db0791054c9d17a33ff5c8e375bddc28cffa8f2a03bb6a795`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-2__paksign__pred.csv` sha256 `c8d8c4b2f3b96b4f48114a92f501869aa5e14eb758f829fb2f08526399d8d0ae`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-2__paksign__logits.npy` sha256 `a19dc443aa3cbac7be63413ea5130b8886c15254ffd5b4badce65bead220b8cf`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-3.json` sha256 `b5d2d1dec2a51fc31351d8152da16a1bb4bf9a137b60b320f4b4985a589380b1`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-3__pred.csv` sha256 `61ce414a63e3ca2ffdb4a9e1a246f465ca1f1a1906ae5791f6860c433912d3a6`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-3__logits.npy` sha256 `111ae8fcebb6646205c816a90bf3d7ad223b2da7768dd8783e893d81f7125b2f`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-3__hassan__pred.csv` sha256 `12176904f178aaf7290f6ccd5351d8e2c448c4e1630195249c0e7395585b4394`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-3__hassan__logits.npy` sha256 `264feaa7f0cfefdcfa557b8007e0d41fc4c6beecd398cda557cefd3395412c9d`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-3__paksign__pred.csv` sha256 `918c1401e4cf02d1ecc4feffe23fcb6d2986451f7f09b23e55db44692cb3e6fd`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-3__paksign__logits.npy` sha256 `66be0e90b1d5e400bd909690e5d3f3eb170b503a8b92c94dde341ddf851507c1`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-4.json` sha256 `69956cf9e881a649a58cd89628c283073dce99af42f6a44b0b33e32edfd81318`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-4__pred.csv` sha256 `b9581963b02e19130c62a1ca852230ded65021f179fed60538644507e7405f1e`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-4__logits.npy` sha256 `0bcdc62b7e4984bd0f4419ac9e58e280cf1d6c78f5d9311e84d93c3a3744f428`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-4__hassan__pred.csv` sha256 `94c3fe32178b36f55456dd84b6b3c205de885b5989fa3aea5c5289ddd7536838`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-4__hassan__logits.npy` sha256 `4a410d799f953a422d39e27d7951c2a3325c95fb0fbd797778e8a5cec17a976a`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-4__paksign__pred.csv` sha256 `dafd9f0047e453bb823c13543bce55e55fd02b0546d6fca338bd680b8efc5801`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-4__paksign__logits.npy` sha256 `851fda167f7a77380cf7c4e52011f06ad2169d395df974352da767f2313b80f5`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-5.json` sha256 `f21e1d447c93c555fb77e4b4ebbf81b2a5f9b4a11a62328ef5c8b49acb33d304`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-5__pred.csv` sha256 `d2db661048ffc759a709495884e9580261b451552c2d196ca5f0db633f184524`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-5__logits.npy` sha256 `d821a1b0d1f6cff5d0dfd3d846980cd5c778bd53f87226038b3597073fa758a6`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-5__hassan__pred.csv` sha256 `1c44e184f5c4e41444f84b2bcb81e4ae5f6703d855e2d03817179217a1b2701b`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-5__hassan__logits.npy` sha256 `b85d99bcc22223b0148643f8c69e0cfc2e05edc2229e81c3444b1af535cd1475`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-5__paksign__pred.csv` sha256 `624214107fa4c7ca16c298ae552a4fab2d5ae9c8d42c33411fa85f2c43be939e`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/ctrl__shots-2__seed-5__paksign__logits.npy` sha256 `e9323fe9000b3d8ae8dd981c4a1a399015f7d5b40e0b4e0339c259b171c8c4bf`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-0.json` sha256 `29db71f57459af12afd496274dd7587ff6eba3e1e7e071d520a0e44aeb6aee82`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-0__pred.csv` sha256 `a2ca7f7a76ffdf96ac0c1fc099f5356495403cd4fcd130a352e49dddf3c2adfd`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-0__logits.npy` sha256 `1bb18a429176123912746c06961b3a4171e2e2efdc7e1ddc72d005541063fa9f`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-0__hassan__pred.csv` sha256 `249616c17be9fa835e8632e854e47d9b54f1125dbab9b382937bda1e06890c3e`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-0__hassan__logits.npy` sha256 `2a8281c7c1185dd0cfcb15837607ccb67049afb2cb7654f3ddb7c0c2b7663a07`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-0__paksign__pred.csv` sha256 `760a6193737609e45c3a7b9c9643090c497de5abbbd843f8397fe589f863bd27`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-0__paksign__logits.npy` sha256 `74f3aa433f4d847577c82d3c4ff3f9478dbf835b07dca5478e9effb5b89b9d40`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-1.json` sha256 `0f4b87ba26d43068777d4701d546f485cc24c62c516ccc89b1f1bd6473189cef`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-1__pred.csv` sha256 `a7d971d0accce6a586ed9dd3ff787507f3eef6d05f6d0bbd92795b54aef7d6aa`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-1__logits.npy` sha256 `e2f62a19fef4279ac5e91cd6fab6afe32a2ae209f60214ff9a11f0a987112cf4`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-1__hassan__pred.csv` sha256 `edd7efdc31e5d6997f67bc4864f4d6fc490c8e943a2c8f4626a62c5b954d4290`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-1__hassan__logits.npy` sha256 `9016b39fc8aca67969e5adb16bdc9240be645b153f59d646788a8b3ebceb3a52`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-1__paksign__pred.csv` sha256 `d1b8f36ea95d6afc8eed979a1dd0ff2ed8410114eb420e5edc063af5e5cd4205`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-1__paksign__logits.npy` sha256 `25fd498b20406e5109787516e658dfebfefd2bcedc5c923e2510f00eb3ae0920`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-2.json` sha256 `871d8a398071efa407b7926db2622fa4b98a91ae1f96dc653864121eb160e0d8`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-2__pred.csv` sha256 `d6df2edf5bbe6a31f098bcac40506b08cc2f068b2cbe2154ef4bfa35dfc3d1b3`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-2__logits.npy` sha256 `2b9040788b06c19bdac28fee7ecb8ca8992dc30f5d91c8425cd084028bb97066`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-2__hassan__pred.csv` sha256 `bc95c564c8a6be6af5a446ac7b69a58e297cc408e78b36eb8dbdca2ce08539fc`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-2__hassan__logits.npy` sha256 `fa5311dfd06a8c0605ce43bb849124106909382c7edb928446078f8e38e9666a`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-2__paksign__pred.csv` sha256 `aebb2a741819e58b54a3962db4016cd3e654d6aa6a62a203c37dd12ce35812cf`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-2__paksign__logits.npy` sha256 `0971dafc11c816fbd1ca6a761fa595fa73a6044af87ade590715a3f698be7cd9`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-3.json` sha256 `36d7aaf486eb43f1460aa5f7a37ba198f802242fcf8da4846d97928552e67c68`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-3__pred.csv` sha256 `dce055747c09855750f091b51f80682721dc8129ae607072d95afe097edd7d84`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-3__logits.npy` sha256 `ae722159ec6560abe1c86d68bda731d42bc95e0d7a0fee3c2bf2da0d22ee69c1`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-3__hassan__pred.csv` sha256 `da2d9353c0c6f31953a07dc7d63ab2b9160e7724edc5f4d99ed384ddbda5c569`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-3__hassan__logits.npy` sha256 `f1f1805e1e25de71899131cd5b92a7ad064409a4b43fbf2c3f2b268fbc0536cb`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-3__paksign__pred.csv` sha256 `a135d7df0a6460c7cb6892e6a23b487fd9aadcddb58e459554deb4510876e075`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-3__paksign__logits.npy` sha256 `c2b6ebb66f7738f048a2747d56b5bc59b83b1bd2ea2cf21137af69f0c1e0966b`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-4.json` sha256 `d6c561fa31109584c3a7e812a9018ee5efeb6671b3a62152a75498c644349944`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-4__pred.csv` sha256 `94670202bcc880d6913cfe82f1bf24db1cdbc4007a8c9816c3c0eff38891f27d`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-4__logits.npy` sha256 `67aad81aa6621382981b4e9ebef1e8aaf2748d59354e1de50749434e41649f5b`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-4__hassan__pred.csv` sha256 `c24bd13d9e7181ce95116fe1aa147dff684cd4fade60c6b807a62e350ca9b0f3`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-4__hassan__logits.npy` sha256 `99750b56b57476090661f88bf8c5f6832ddd1f9d5e5098a6759ae389f229865f`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-4__paksign__pred.csv` sha256 `a3cf684f0c16331c9841a403316e1a6cb9962caa7bf7fe8c3d8112c44219f12d`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-4__paksign__logits.npy` sha256 `78a9184c96cc0e087488c74f8fb1417028f5a293ddfd44756890d17211ce6efc`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-5.json` sha256 `e3661022880a4808f20c77f9ef4665f4724f18292076bf13cd679e1f6be8f1d9`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-5__pred.csv` sha256 `0ee572b8855f3089d0f82a2ab9189d5c6f322aa3d40aa9022c9d9b77775b45d6`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-5__logits.npy` sha256 `d8af52620b12151199b001035e07b2da37390f0da40cb4fb793a3c90d09ceb3d`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-5__hassan__pred.csv` sha256 `377b6b8486de013acb42903ca593a934e69a276f522723a6072376501c6917d3`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-5__hassan__logits.npy` sha256 `5d9a8017ce0748125ed1c88c8fbca0446fb6c35e8ff7c42bc9db0797a28f3df3`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-5__paksign__pred.csv` sha256 `a9de8bc1e9d5f2b808239f360796ee8bc01aa8cfe55cf746a31d48f090942407`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/dup__shots-2__seed-5__paksign__logits.npy` sha256 `9df7a430112620b1d4351d5bd191d72eb751883862b6947f9a06c22b5d25e379`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-0.json` sha256 `d660e54adc6c7b8ee798dda377b17fe265dd69b2287394fd8231d4e332a17d45`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-0__pred.csv` sha256 `5759f720fb1af2f6b43fb3d7c168c9cf376c2940e4413fe0d4280afa6bfba446`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-0__logits.npy` sha256 `d2ef4978fd881e3f76a16de4a8206deaae126e7d2ca78dcde4dcfa4f637d86ea`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-0__hassan__pred.csv` sha256 `9dd18984b69d6afc7902eb738ea4b7e2f64e860e93ae269aef1dd2c8aaba1556`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-0__hassan__logits.npy` sha256 `9b58feb9bb7b9fd47605e399ead090d33745dc1d3c1d0eb6f2be2dc466a075ef`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-0__paksign__pred.csv` sha256 `acc04c12f052f1fbb84ba257e319d89d37d719e2a0732f32d21a3ebb8968f70e`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-0__paksign__logits.npy` sha256 `9766f707aeb36cbfbc7476d02fdeb4a77eaadad24fd7dcfdc49b66e3e867cce1`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-1.json` sha256 `93b75f18c18e1185f945c59e3c5f4d6b058812e63ce7c845b0eefe0a5ed23bf6`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-1__pred.csv` sha256 `3dcd5f8bece3740597b23fcd150138702f95d2e2e6073bab41a5133820d80cb5`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-1__logits.npy` sha256 `de95d54b6c13bcf8bbf676612578ac3c286af48ff64b3d0b24e70afe0b26ea22`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-1__hassan__pred.csv` sha256 `f59f72d6610522be2ffa8fe4bac53fe6ec9da30a6c612362afd8e5cd1144ce64`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-1__hassan__logits.npy` sha256 `358b88aca0b3ae66dceebde766e46215f48c46d500d1c6ab5fdc1b06746d5607`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-1__paksign__pred.csv` sha256 `21f13f660ec97278133b679eb9f6f61f62d955c97b7c44c99018955458bbf16a`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-1__paksign__logits.npy` sha256 `dc6c151ca2637914deadb5f0dc6abf072a0410b9bbd1e6065eaae740f419b07a`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-2.json` sha256 `da73f1e0aae919403902f347625fdcb4b31ed40ed773bd10a23129fa034ca163`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-2__pred.csv` sha256 `4b95a2fa9bd76efc4003b0dcd948fb3dbbe4f2540138b7c79ade5b777e713456`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-2__logits.npy` sha256 `a47fb9810c0299d63d11aed7f55fc5d2389080ac017ed847387a8c9d92b92d13`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-2__hassan__pred.csv` sha256 `62688f83f6a79a841a9f101294fe1683bcd2d5dc2c45c1067e87911d9e5dbade`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-2__hassan__logits.npy` sha256 `b5676b7e14abd5812fe8e28b91b2d406b75d1d40ecdfd9f5b2f1fedf83f669a9`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-2__paksign__pred.csv` sha256 `d2854786652214a8550b5f8b97690a13719e491bed4b1167920c859ce35aa3da`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-2__paksign__logits.npy` sha256 `471c5513a10db24c99302516289d2bd1100dc166224348d33d845649cab51c47`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-3.json` sha256 `608c89adf8753125a5495399f87da0ac43b7749d7123dd943b96fb4b5fb0d3fa`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-3__pred.csv` sha256 `f6103fdd514c8efde8e2f392d3d47d1311c85409a6554866a0f26ca69a7e6b80`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-3__logits.npy` sha256 `a31a08c00f1f549cc2cbcfe7b07204cc24027cf4ee04c7b677c1fca659640e39`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-3__hassan__pred.csv` sha256 `6762ce2ed6e3da0c0b6ffba02122ef856be8cb268b550f708e3a11c489dc4054`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-3__hassan__logits.npy` sha256 `6fb6ff3189eeebf9ae720ef907ee22d91b13427e49ebf473e65d0268306724f7`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-3__paksign__pred.csv` sha256 `19a2c9892c4ae5f1869c6ef21bf3f75e67be3614e2cb48ef10351556c20bd447`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-3__paksign__logits.npy` sha256 `c6fb13cf2a9f94a054c28140bfc9adac63abd9e49b0d91469f9e853f039bf67f`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-4.json` sha256 `04397faa587e612beeafe34743ba1f27e1938a5e7cb89fdf8046308aaccb4a47`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-4__pred.csv` sha256 `ee3024f8bc0ee9d258f5745293c27ae18374d1d12edf48ac3804e1ac4bb20f58`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-4__logits.npy` sha256 `7cae102875f579635e191de709a6606a9a8bb2f788eaa5e95071937539a6ecee`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-4__hassan__pred.csv` sha256 `5b4c6ca7c8d92cc2a89d35d14c73a7022aef1d49202b8ec1933478764be2106b`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-4__hassan__logits.npy` sha256 `73f8ef43062ccfb55aed558735dfa4716ec1d6daa00167422c64a0fa908657f6`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-4__paksign__pred.csv` sha256 `6b7779a7129323d46a79bd22525dec2db125f2cddbe5c3e735df3544e0ba250c`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-4__paksign__logits.npy` sha256 `6616ab665a458fcca1f4489138a37d4cd824fa339bb2ff3bee1905dff1535b77`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-5.json` sha256 `98d01a5c0d889b2b8df1639c687188d6800aeaccdfde02a120f187b222798b98`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-5__pred.csv` sha256 `db9be69aca5620a9eec7d61b1e81ec77f4d1f6bd2ade0305ab0a56db04d7a004`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-5__logits.npy` sha256 `b26ae0b9ff23f719af25927ee2a0919809af53d886ff44aa3c8c198982ec79e1`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-5__hassan__pred.csv` sha256 `ffb62e1322b554fd65f9d8839aec7d451d6b83551024c9c8130eda102b16005a`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-5__hassan__logits.npy` sha256 `e210448e5d8724bf83df11cf71953a8a9d7f294200177aaa8366310135b6e583`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-5__paksign__pred.csv` sha256 `d51eee93c6bbf537ee7e9238d3a78f4c147286f367a7c0b5d6f989af7200f485`
- `results/kaggle_alifsayali_rumooz-st-ft/results/st_grid/pair__shots-0__seed-5__paksign__logits.npy` sha256 `d8514cbb8ea17d9be10f906e9acd87d430efbda89a29acb6202d7b3fa3fb477e`

## Addendum 2: first run stopped at the reproduction gate; same grid run again (23 Nov 2026, about 09:15 PKT; before any score by the scorer)

- **What happened.** Kernel `alifsayali/rumooz-rep-ft` version 1 finished (42 runs, 3.63 h, exit code 0; set-up
  checks passed: 855 files verified by SHA-256, test clips 100 / 41 / 273 / 100 / 41 / 100 / 100). The frozen scorer
  was run once and **stopped** at the reproduction gate (§7, §9): logits differ from the Spreadthesign run's and every
  run's `data_hash` is `57a32170c679`, not the reference's `8f9ea3ffc3cc`. No contrast, interval or verdict was
  computed. The stopped report is kept as `results/analysis_hfad_rep/REP_run1_STOPPED.md`.
- **Why the data hash differs (found, checked byte by byte).** The hash covers the bytes of three config files. In
  this run's code bundle `configs/split_overrides.csv` had LF line endings (1,975 bytes); in the Spreadthesign run's
  bundle it had CRLF (2,002 bytes = 1,975 + 27 lines). With the CR bytes removed both copies have the SHA-256 frozen
  in Addendum 1 (`05245da9…`). Of the 16 line-ending / file-size variants the scorer accepts for the frozen data, the
  variant "CRLF, CRLF, LF, Kaggle sizes" gives `57a32170c679` and "CRLF, CRLF, CRLF, Kaggle sizes" gives
  `8f9ea3ffc3cc`. So the data are the same; one file's line endings are not. The training clips, class order,
  training settings, loader settings and selection switches equal the reference run's (the gate lists no such
  difference).
- **Why the logits differ.** Not settled by this. The Kaggle image changed between the two runs (reference: Python
  3.13.15, torch 2.11.0+cu128, CUDA 12.8; this run: Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0; both Tesla T4).
  That this is the cause is likely but NOT verified.
- **What Claude has seen of run 1 (said openly).** The kernel's own console log, which prints each run's top-1 /
  top-5 lines and, at the end, the grid's aggregate table (top-1 / top-5 mean ± SD per arm and test set). Nothing
  from the scorer: no RR, no contrast, no interval, no verdict.
- **Remedy, following §9 ("stop, find out why, do not score").** The frozen scorer is not changed and run 1 is not
  scored. The working copy of `configs/split_overrides.csv` is checked out again with CRLF line endings (git sees no
  change; its frozen hash is computed after CRLF → LF), the code bundle is rebuilt from the commit of this addendum,
  and **all 42 runs are run again in one session** (same lists, same seeds, same grid file, same data datasets).
  Run 1's download is kept as `results/kaggle_alifsayali_rumooz-rep-ft_run1_lf/`.
- **Rules fixed now, before run 2 exists.**
  - Run 2 is scored once with the frozen scorer, as planned. If its gate says "approximate" (logits differ, data hash
    and code as frozen), the §7 fallback applies as written.
  - Run 1 is never scored with the scorer. Before scoring run 2, its logits are compared file by file with run 1's
    (equal or not, largest difference). If they are bit-identical, the two runs are the same result and the second
    run changed nothing but a recorded hash. If they are not, the report says so and shows the kernel's own top-1
    aggregate table of both runs side by side; verdicts come from run 2 only.
  - If run 2 stops at a gate again, nothing is scored and the cause is reported to Ali.
- **PakSign.** This is still the fifth scored use (the PakSign plan's Addendum 6): the same 42 runs repeated, no new
  list, no new question.
