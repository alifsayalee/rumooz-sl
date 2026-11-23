# Phone gap: set-up or people? A diagnostic without training (v2, 23 Nov 2026; frozen by Addendum 1 at the end)

**Status: v2. This text is frozen by Addendum 1 at the end of this file; until that addendum and the PakSign plan's Addendum 7 are committed, nothing may be scored.** v1 had a blind review on 23 Nov 2026: "run with fixes". All fixes are taken into v2
(review log at the end). Written before any model has seen a transformed clip and before any score of this
diagnostic. Nothing here may be scored until the plan is committed and Addendum 1 (freeze) and the PakSign plan's
Addendum 7 exist and are committed. The scripts refuse to score a test set before that.

Built by a helper (Opus 5.5) for the architect (the main session). The helper ran only: the point statistics
(`scripts/gap_calibrate.py`, no model), the unit tests (`tests/test_gap.py`, synthetic data) and one plumbing check of
`scripts/gap_score.py` on 3 dictionary TRAINING videos with one model (outputs deleted). No model has been run on an
HFAD, Hassan, person205 or PakSign clip for this plan.

## 1. Background

- **The gap.** Model J's first guess is right on about 45% of HFAD clips (a studio signer), 34% of Hassan's (indoor),
  37% of person205's (a new studio signer), but only about 20% on PakSign (5 people filmed on phones, 11 of our 100
  words, 273 clips). Sources: `results/analysis_hfad_rep/REP.md` (Q2 table) and `results/analysis_paksign/A.md`.
- **Three training experiments did not close it** (FDMSE in pretraining hurt PakSign; Spreadthesign and person205 in
  training: UNCLEAR on PakSign). Only PakSign's own people in training helped (Version B), and that is "same lab".
- **PakSign is the outlier in its points** (31 Oct look-back, `results/analysis_fdmse_why/`): elbows high, the signing
  hand far to the side and low, more jitter, the signing hand missing in about 28% of frames.
- **Team recordings on phones may not happen** (memory §30). So PakSign stays our only phone test, and the question
  must be asked of the data we have.
- **The question:** does the phone gap come mostly from the **recording and extraction set-up** (things a
  preprocessing step or an augmentation could fix), or not? If the set-up factors we can model are not enough, the
  rest is people, sign form, or set-up we could not model; this diagnostic cannot say which.

## 2. Questions

- **Q1 (forward arm, primary).** If we make clean clips look like PakSign's set-up, one factor at a time and all
  together, how much accuracy do they lose? Is it more or less than half of the phone gap on the same words?
- **Q2 (reverse arm, primary).** If we clean PakSign clips with a few fixed steps, how much accuracy do they gain? Is
  it more or less than half of the gap?
- **Q3 (descriptive).** Which single factor costs the most? Does any cleaning step help on its own? Per clean set and
  per PakSign person.

One verdict combines Q1 and Q2 (§7): **MODELLED SET-UP EXPLAINS MOST OF THE GAP**, **MODELLED SET-UP DOES NOT
EXPLAIN THE GAP (people, sign form, or set-up we did not model)**, or **CANNOT TELL**.

## 3. Data, models and metric

**Models.** The six saved fine-tuned control models of the person205 run:
`results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-{0..5}__model.pt` (model J, 2-shot
dictionary takes, seeds 0-5). Nothing is trained.
- They are stored in half precision. A local re-score of the same models on the old test sets differed from the
  Kaggle run's logits by up to 0.40, with top-1 agreeing on 97.6-100% of clips
  (`results/analysis_hfad_rep/stage1_gate/GATE.md`).
- **So every comparison here is local against local.** The unchanged clips are scored again locally, in the same
  script run, as the baseline. Local levels are never compared with Kaggle levels.
- Each model file carries its loader settings. `gap_score.py` refuses to run if the six differ, or if they differ
  from the loader the calibration used (25 fps, no gap filling, 16:9 canvas, missing points at (-3.78, -2.94)).

**Clean sets** (rep_common test lists, unchanged):

| set | clips | who | how cut | words shared with PakSign |
|---|---|---|---|---|
| `hfad` | 100 | HFAD-old studio signer, 640x480, 25 fps, our legacy extractor | whole clips | 11 |
| `hassan` | 41 | Hassan, indoor, 1920x1080, legacy extractor | cut to the sign (frozen list) | 4 (fail, brother, come, good) |
| `p205` | 100 | person205, studio, 1080x1920, maintainer's Tasks extractor | whole clips | 11 |

**PakSign:** `configs/paksign_test.csv`, 273 clips, 5 people (P1-P5), 11 words, whole clips.

**Plumbing set:** `dict3`, 3 dictionary training videos (first 3 rows of `configs/test_pairs_100.csv`). Used only to
check the code runs. Never analysed.

**Metric.** Reciprocal rank (RR) of the true word among all 100, per clip (ties count for the model, as in
`rep_stats.py`). For a variant with random steps, a clip's RR is the mean over its 5 draws. Then per seed (= model).
- **Clean level:** for each word, the mean over the clean clips of that word (HFAD, person205 and, for 4 words,
  Hassan, pooled); then the mean over words.
- **PakSign level:** per person, the mean over words of the (person, word) cell means; then the mean over the 5
  people (the PakSign convention).
- **Matched words (the main analysis):** PakSign's 11 words only, on both sides, so word difficulty is not mistaken
  for a phone effect. The clean side has 26 clips on these words (11 + 11 + 4).
- Also reported: top-1, and 11-way top-1 (logits restricted to the 11 words), on the matched words; the forward
  drops on all the words the clean sets have (descriptive).

**Uncertainty** (the `rep_stats.py` conventions): crossed bootstrap, 10,000 replicates, seed 0. Each replicate draws
the words with replacement, then PakSign's 5 people with replacement. The same draws serve every quantity, so all
differences are paired. Plus seed noise: var of the 6 per-seed values / 6. SE = sqrt(SE_boot^2 + seed term). No
floor (no earlier contrast of this kind exists). The three clean signers are fixed, not resampled. Replicates that
come out undefined (NaN) are counted and printed in GAP.md; the scorer refuses if more than 5% of the replicates of
any rule quantity are NaN.

**Reuse.** HFAD and Hassan have been scored about 26 times; PakSign 5 times (Version A, Version B, FDMSE,
Spreadthesign, person205); person205 once. Levels are optimistic. Differences between variants of the same clips
suffer less, because the same model reads both.

## 4. Calibration: PakSign's points only, no model output

`scripts/gap_calibrate.py` (run 23 Nov 2026 by the builder; outputs in `results/analysis_phone_gap/calibration/`).
It reads the landmark files and runs the unchanged loader. **No model is run in calibration, and no parameter value
is set from a model score on PakSign (or on any set).** Each transform's strength is set so that a clean set's
statistic matches PakSign's. But the **choice of which factors to look at** was made knowing the 31 Oct look-back,
which correlated model J's per-clip PakSign correctness with these same point statistics (§6, §9).

- `params.json`: the parameters (aggregate numbers only). It is frozen in Addendum 1. It may be committed to the
  private repo only. (The v2 changes did not change any parameter, so it was not re-run.)
- `CALIBRATION.md`, `after_transform.json`: set medians and the check that each step moves each clean set toward
  PakSign (aggregate numbers).
- `per_clip.csv`: one row per clip, including PakSign clips. **Local only, never committed** (a `.gitignore` in that
  folder keeps it out; the PakSign terms are academic use only, never public).

Definitions. "Active" frames of a hand = frames where that side's pose wrist is above its pose elbow; the other
frames are "rest". The dominant hand is the side whose pose wrist travels further. Raw positions are on the pixel
grid, in shoulder widths (sw). Jitter is measured on the model's own input (27 points after the loader, 25 fps),
dominant side: the median size of the second difference of a point's track, over frames where the point is found.

**Measured (medians over clips; "pooled" = frames pooled over the set):**

| statistic | PakSign | HFAD | Hassan | person205 | dictionary (training) |
|---|---|---|---|---|---|
| frame rate (fps) | 30 | 25 | 30 (mixed 25 / 30) | 30 | 24.8 |
| clip length (s) | 3.20 | 1.82 | 3.13 | 2.13 | 2.14 |
| rest frames before / after the sign (s) | 0.60 / 0.73 | 0.24 / 0.32 | 0 / 0 | 0.47 / 0.60 | 0.12 / 0.08 |
| share of rest frames | 0.53 | 0.30 | 0.00 | 0.51 | 0.09 |
| dominant hand missing, active frames (pooled) | 0.320 | 0.166 | 0.020 | 0.265 | 0.064 |
| dominant hand missing, rest frames (pooled) | 0.275 | 0.930 | 0.037 | 0.196 | 0.370 |
| other hand missing, active / rest (pooled) | 0.670 / 0.286 | 0.123 / 0.948 | 0.003 / 0.005 | 0.229 / 0.072 | 0.078 / 0.888 |
| missing runs of the dominant hand | 2,596 runs, median 0.067 s | | | | |
| dominant wrist jitter (model input) | 0.0617 | 0.0454 | 0.0199 | 0.0306 | 0.0215 |
| hand-shape jitter (index tip minus wrist) | 0.0902 | 0.0610 | 0.0216 | 0.0321 | 0.0236 |
| elbow jitter (model input) | **0.0947** | 0.0194 | 0.0031 | 0.0196 | 0.0071 |
| shoulder width / frame height | 0.285 | 0.436 | 0.331 | 0.148 | 0.361 |
| shoulder centre (x, y), fraction of frame | (0.51, 0.50) | (0.53, 0.53) | (0.24, 0.49) | (0.50, 0.36) | (0.34, 0.46) |
| dominant elbow at rest, below the shoulder (sw) | **0.52** | 0.75 | 0.84 | 0.80 | 0.73 |
| dominant elbow at rest, outward from the shoulder (sw) | 0.33 | 0.24 | 0.29 | 0.12 | 0.26 |

What stands out:
- **Pose jitter is 5 to 30 times larger on PakSign** (elbow 0.095 vs 0.003-0.020). This is the clearest set-up
  signature in the points. It fits an extraction run without temporal smoothing or with a lighter model; the PakSign
  authors' MediaPipe version and settings are unknown, so this is a reading, NOT VERIFIED.
- **The PakSign elbows sit high at rest** (0.52 sw below the shoulder vs 0.73-0.84). From points alone this cannot be
  told apart: posture (people), camera angle, or extractor bias.
- **PakSign shows resting hands** (dominant hand found in 72% of rest frames; HFAD 7%, dictionary 63%). A transform
  can remove hands but cannot add them, so this difference cannot be simulated on HFAD.
- Hand loss while signing is moderate: PakSign 32% vs person205 26.5%, HFAD 16.6%, Hassan 2%.
- Correction to the 31 Oct table (`clip_stats.py`): its "tip_jitter" used hand point 4 of the 27-point layout, which is
  the **middle knuckle**, not a fingertip, and "hand_size" ended at the ring knuckle. The numbers were right for those
  points (middle knuckle here: PakSign 0.0635, HFAD 0.0479, matching 0.065 / 0.048). No decision used them.

**Strengths that follow (params.json).** Jitter sigmas are always listed in the order **(shared hand offset, per
hand point, per pose point)**, in shoulder widths.

| step | what it does | strength, and where it comes from |
|---|---|---|
| (a) hands | removes hand detections, in runs, until each hand's missing share in active and in rest frames reaches PakSign's; only removes | targets = PakSign pooled shares: dominant active 0.320, rest 0.275; other hand active 0.670, rest 0.286. Run lengths drawn from PakSign's 2,596 / 1,732 missing runs (dominant / other) |
| (b) jitter | adds noise per frame: one shared offset per hand, one per hand point, one per pose point (pixel grid) | found by bisection so the clean set's medians of hand-shape, wrist and elbow jitter equal PakSign's. Alone (shared, point, pose): HFAD (0.0040, 0.0095, 0.0234); Hassan (0, 0.0177, 0.0296); person205 (0, 0.0176, 0.0314). Inside `all` / `all_f`, calibrated again on the clip the earlier steps make: HFAD (0.0012, 0.0166, 0.0322); Hassan (0.0022, 0.0195, 0.0320); person205 (0.0011, 0.0123, 0.0312) |
| (c) frame rate | re-samples to PakSign's 30 fps (linear in time) | 30 fps = PakSign. Identity for person205 and the 30 fps Hassan clips. **Not a neutral control:** for 25 fps clips the 25 -> 30 -> 25 fps re-sampling smooths (HFAD wrist jitter 0.045 -> 0.034, `CALIBRATION.md`, `fps` row) |
| (d) rest frames | adds rest frames before and after, up to PakSign's lead-in 0.60 s and lead-out 0.73 s (only adds); blends rest to sign over 0.4 s | the rest pose is the clean signer's OWN (pooled from their rest frames; Hassan's from the whole files around the cut), arms from that template, hands not found. Posture is a people property, so it is not taken from PakSign |
| (e) frame | films the body again in a 480x480 frame at PakSign's size (shoulders 0.285 of the height) and position (0.511, 0.500); a hand is lost when its wrist or over half its points leave the frame | PakSign medians. Without cropping this step cannot change the model input (the loader centres and scales on the shoulders); a unit test checks this, and the reviewer found the identity path exact on all 514 clips |
| (f) elbows | moves the pose elbows by PakSign's median rest offset minus the clean set's | (outward, down) in sw. HFAD dominant (+0.089, -0.230), other (+0.151, -0.254); Hassan (+0.031, -0.312), (+0.106, -0.324); person205 (+0.209, -0.271), (+0.186, -0.301) |

After each step the clean sets move to PakSign's values on the matched statistic (`CALIBRATION.md`, last section):
for example HFAD `all` has dominant active missing 0.36, wrist / shape / elbow jitter 0.062 / 0.087 / 0.096, lead-in
/ out 0.60 / 0.70 s (PakSign 0.32; 0.062 / 0.090 / 0.095; 0.60 / 0.73). Known misses are listed in §9.

## 5. Forward arm (clean sets; no PakSign clip is scored here)

Variants (`gap_common.FORWARD`), each scored on all 241 clean clips by all six models:

| variant | steps (in this order) | draws |
|---|---|---|
| `base` | none (the unchanged clips, scored locally) | 1 |
| `hands` | (a) | 5 |
| `jitter` | (b) | 5 |
| `fps` | (c) | 1 |
| `rest` | (d) | 1 |
| `frame` | (e) | 1 |
| `elbow` | (f) | 1 |
| **`all`** (primary) | (d) rest, (e) frame, (c) frame rate, (a) hands, (b) jitter | 5 |
| `all_f` (secondary) | (d), (e), (c), (a), (f) elbows, (b) | 5 |

- The order inside `all` follows a phone recording: framing and rest first, then what the camera rate and the
  extractor do to each frame.
- **(f) is not in the primary `all`.** Whether PakSign's high elbows are an extractor bias (set-up) or posture
  (people) cannot be told from points. `all_f` gives the verdict "if the elbows are set-up" as a second line; it never
  replaces the primary verdict.
- Random steps use a fixed seed per (set, variant, draw, clip) (`gap_common.clip_rng`), so all six models read
  exactly the same transformed clip, and a rerun gives the same clips.
- Inputs: HFAD 100 x 25 = 2,500 transformed clips, Hassan 1,025, person205 2,500. Each is scored by 6 models on the
  CPU, one clip at a time (the plumbing check: 75 inputs in about 7 s with one model, including set-up; so roughly 1
  hour for all four sets, NOT measured).

## 6. Reverse arm (PakSign; its sixth scored use, needs Addendum 7)

A small fixed set of cleaning steps. **No parameter value is set from a PakSign score:** every parameter comes from
non-PakSign evidence or from PakSign's points only. **But the choice of which factors to look at was made knowing
earlier correlations with PakSign scores:** the 31 Oct look-back (PakSign plan Addendum 4;
`results/analysis_fdmse_why/answers.md`) correlated model J's per-clip PakSign correctness with these same point
statistics (Spearman: clip length +0.45, wrist_y (image y, larger = lower) -0.19, signing hand missing +0.16).

| step | what | parameter and its source |
|---|---|---|
| R1 trim | cut to the signing part: `rumooz_ml.hassan.active_range`, rest pose pooled over that PakSign person's clips, "span", no padding, whole clip if the cut keeps under 40% | exactly the person205 / Spreadthesign rule (`scripts/rep_trim.py`); no new parameter |
| R2 fill | fill internal hand gaps of at most 0.3 s linearly (both hands) | 0.3 s is the loader's documented gap-fill ablation value (`rumooz_ml/dataset.py`), not chosen on PakSign |
| R3 smooth | Gaussian smoothing in time of every point, inside each run of found frames (never fills) | sigma 0.0639 s: the value that brings PakSign's median dominant-wrist jitter (0.0617) down to our dictionary training takes' (0.0215); PakSign points only |

Variants (`gap_common.REVERSE`): `raw`, `trim`, `fill`, `smooth`, **`all` = R3 smooth, then R1 trim** (the cut sees
the smoothed clip). **`all` does NOT include R2.** Reason (pre-existing, non-PakSign evidence): `rumooz_ml/dataset.py`
lines 19-26 record that a 0.3 s gap fill cut INCLUDE ST-GCN accuracy from 91% to 73%, and these models were trained
without filling. `fill` stays as its own single-step variant. **Exactly 5 variants** x 273 clips x 6 models, all
deterministic, **scored once**. Nothing is tuned afterwards. The score files record, per variant, the trim range R1
actually used (in `all`, the range found on the smoothed clip).

Prior evidence on R1 (already reported): cutting person205's clips changed RR by -0.015 (SE 0.011)
(`REP.md`, "rest frames"). So trimming alone is not expected to help much. **A null reverse arm is expected** (§7).

Alternatives considered and left out to keep the arm small: hiding resting hands (our training takes mostly lack
them); re-reading PakSign with another frame shape (the square frame is inferred). They can be a later, separate plan.

## 7. Decision rules (fixed before any score)

All on RR, matched words (PakSign's 11), local scores. Let:
- **G** = clean(`base`) - PakSign(`raw`): the phone gap on the same words.
- **F_v** = clean(`base`) - clean(v): the forward drop of variant v.
- **R_v** = PakSign(v) - PakSign(`raw`): the reverse gain of variant v.
- **D_f** = F_all - 0.5 G. It is above 0 exactly when the simulated set-up explains more than half of the gap.
- **D_r** = R_all - 0.5 G. It is above 0 exactly when cleaning recovers more than half of the gap.

D_f and D_r are linear in the levels, so they get the usual SE (bootstrap + seed term). The share F/G is reported too,
but a ratio with a noisy denominator is unstable, so no rule uses it.

**Verdict (gap_stats.verdict):**
1. If G <= 1.645 SE(G): **CANNOT TELL**, reason "no clear gap on the matched words". (Then the 100-word gap may be word
   difficulty; this is itself reported.)
2. Else, if D_f > 1.96 SE(D_f) **or** D_r > 1.96 SE(D_r): **MODELLED SET-UP EXPLAINS MOST OF THE GAP**. (1.96, not
   1.645: either of two arms can give it, so 2.5% one-sided per arm.) The report names which arm.
3. Else, if D_f < -1.645 SE(D_f) **and** D_r < -1.645 SE(D_r): **MODELLED SET-UP DOES NOT EXPLAIN THE GAP**, always
   printed with "(people, sign form, or set-up we did not model)".
4. Otherwise: **CANNOT TELL**.

Second line, never replacing the first: the same rule with `all_f` in place of `all` ("if the elbows are set-up").

**Overshoot flag (no change to the verdict).** If F_all - G > 1.96 SE(F_all - G), GAP.md prints: "the simulation costs
clearly more than the whole gap: it is harsher than the phone; read the first verdict with that in mind". The same
flag is printed for `all_f`.

**Reading each outcome (fixed now):**
- MODELLED SET-UP EXPLAINS MOST OF THE GAP, by the forward arm only: the measured set-up differences are enough to cost
  as much as most of the gap, but our cleaning does not recover it. Next step: phone-style augmentation in training (a
  new plan), not preprocessing.
- The same verdict by the reverse arm: a preprocessing step recovers most of the gap. Next step: put that step in the
  app pipeline (a new plan, tested on new phone data, not on PakSign again).
- MODELLED SET-UP DOES NOT EXPLAIN THE GAP: the factors we could model are not enough. The remaining candidates are
  people, sign form, or set-up we could not model. This does not prove any of them.
- CANNOT TELL: say so. Do not read the point estimates as a verdict.

**Also reported, no rule:** every F_v and R_v with SE; F_v on all words; levels in RR, top-1 and 11-way top-1; G in
top-1 and 11-way top-1; G and F per clean set (each clean set against PakSign on the PakSign words that set has, on
both sides: Hassan on its 4 shared words, HFAD and person205 on all 11); R per PakSign person; NaN replicate counts.

**What the test can see.** These figures were computed on 23 Nov 2026 by the blind reviewer
(`results/analysis_phone_gap/review/se_from_kaggle.py`) from the **already-scored** Kaggle `ctrl` logits of the
person205 run: `hfad`, `hassan`, `p205` and `paksign` unchanged, with `hfad_t`, `hassan_t` and `p205_cut` (the same
clean clips re-extracted or cut, also already scored) as a stand-in "transformed clean" set and R = 0 for PakSign.
Nothing new was scored. The builder re-ran the reviewer's script on 23 Nov and got the same numbers:
- G = 0.297, SE(G) = 0.149, so G/SE = 1.99: **step 1 ("CANNOT TELL: no clear gap") is a real possibility** (the
  threshold 1.645 SE is 0.245).
- SE(D_f) about 0.072, SE(D_r) about 0.075.
- So the first verdict needs D_f > 1.96 x 0.072 = 0.141, that is **F_all of about 0.29: the whole gap**.
- Two arms that change little already meet the second verdict: with the stand-in forward drop (F = 0.026) and R = 0,
  z(D_f) = -1.71 and z(D_r) = -1.99, both below -1.645.
- The stand-in (other extractor, cut clips) cost only F = 0.026.

**The rules of this section were written before these numbers were seen and were NOT changed after.** Only the
verdict names and the readings were made more modest (review H1). A null reverse arm is expected, and with it the
second verdict is reachable even if the forward arm costs a little; that is why its name says only that the modelled
set-up does not explain the gap.

## 8. Guards and freeze

- **No scoring before the freeze.** `gap_score.py` refuses any test set (hfad, hassan, p205, paksign) unless
  `gap_common.check_frozen` passes. `gap_stats.py` refuses the same way. Only `dict3` (with `--plumbing`) runs before.
- **check_frozen** (own code, in the style of `rep_common.check_frozen`): the plan has an `## Addendum 1` heading (at
  the start of a line; a mention in a sentence or a quote does not count); it lists every core file with a SHA-256
  (line endings normalised); each listed file exists and matches; the plan text above Addendum 1 equals the text at
  the named commit; the PakSign plan has an `## Addendum 7` heading whose section names `PHONE_GAP_PLAN`.
- **Scoring guards for a test set** (`gap_common.scoring_guards`, after check_frozen; review M3): `--params` must be
  the frozen `params.json`; no tracked file may be changed; both plan files must be committed at HEAD exactly as they
  are on disk (so both addenda are committed); no earlier output of that set may exist in the output folder (each
  test set is scored once; there is no overwrite option); every frozen file under `scripts/`, `configs/`, `tests/`
  and `rumooz_ml/` must have its frozen hash in HEAD.
- **Core files** (`gap_common.core_files`, 538 files): the five `gap_*` scripts and `tests/test_gap.py`; the code they
  depend on (`scripts/rep_common.py`, `scripts/st_trim.py`, `rumooz_ml/dataset.py`, `hassan.py`, `train.py`,
  `openhands_compat.py`); the lists (`configs/test_pairs_100.csv`, `hassan_test_pairs.csv`, `rep_test_p205.csv`,
  `paksign_test.csv`, `paksign_words.csv`); `results/analysis_phone_gap/calibration/params.json`; the six model
  files; and every landmark file the four sets use (100 + 41 + 100 + 273). `python -I scripts/gap_common.py
  freeze-lines` prints the lines (it refuses until the plan text is committed).
- **The scorer refuses** a missing score file; a score file made by another model file or another `params.json`; a
  plumbing output; a dirty or unknown code commit, or a commit at which a frozen file under `scripts/`, `configs/`,
  `tests/` or `rumooz_ml/` differs; clips that are not the frozen list's; non-finite logits; a wrong number of draws;
  more than 5% NaN replicates in a rule quantity.
- **No silently smaller set:** the scorer and `gap_score.py` require exactly 100 / 41 / 100 / 273 clips.
- **Same clip for every model:** transforms are seeded per clip, not per model.
- **No tracked file of an earlier plan is edited.** New files only. The PakSign plan gets its Addendum 7 (text in
  §11) in the freeze commit, written before the first PakSign score.
- **Order of work (architect):** commit plan, scripts, tests, params.json -> freeze lines into Addendum 1 + PakSign
  Addendum 7 -> commit -> `gap_score.py --set hfad`, then hassan, p205, paksign (one process at a time; check free RAM
  first) -> `gap_stats.py` -> independent scorer check -> write-up.

## 9. What this cannot tell

- **Degrading clean clips can only bound the set-up effect.** If the forward arm reproduces the gap, set-up is a
  sufficient explanation; that does not prove people do not matter. If it does not, either people or sign form
  matter, or our simulation misses a set-up factor.
- **The transforms are simple models of a phone.** Noise is white and Gaussian; missing runs are placed at random
  (real hand loss follows fast motion and hand overlap); added rest frames have no hands while PakSign's resting
  hands are visible; the frame step assumes MediaPipe keeps pose points outside the frame.
- **Jitter is matched on one statistic:** the median second difference over frames where the point is found. That
  mixes noise with signing speed and with which frames still have hands.
- **"Active / rest" and the lead-in / lead-out depend on elbow height.** Moving the elbows alone raises HFAD's
  lead-out from 0.32 to 0.40 s and its rest share from 0.30 to 0.41 (`CALIBRATION.md`, `elbow` row).
- **The frame crop removes person205's resting hands:** his dominant hand missing at rest goes from 0.196 to 0.785,
  against PakSign's 0.275 (`frame` row).
- **`all` over-removes hands while signing:** dominant missing in active frames 0.36-0.37 (HFAD 0.362, Hassan 0.358,
  person205 0.372) against PakSign's 0.320.
- **The last three points all push F_all up, toward the first verdict.** The overshoot flag (§7) is there to show it.
- **Some differences cannot be simulated.** A transform can remove a hand, not add one. HFAD hides its resting hands
  (93% missing at rest) where PakSign shows them (27.5% missing).
- **The elbows are ambiguous** (posture, camera angle, or extractor). Hence the separate `all_f` line.
- **Cleaning cannot restore what the phone lost.** A small reverse gain does not prove the set-up is harmless.
- **RR has a floor.** The forward arm starts from a high level (room to fall), the reverse arm from a low one (PakSign
  RR about 0.29), so equal-sized causes need not give equal-sized changes in the two arms.
- **Factors interact.** Single-factor drops need not add up to `all`.
- **The three clean signers are fixed, not resampled.** The clean side on the matched words is 26 clips from 3 single
  signers; SEs do not include "which clean signers".
- **The factors were chosen knowing earlier score correlations** (31 Oct look-back: clip length +0.45, wrist_y
  (larger = lower) -0.19, signing hand missing +0.16 with J's per-clip PakSign correctness). No parameter value came from them, but the
  choice of what to model did.
- **One phone dataset, one lab, one unknown extractor run, 5 people, 11 words.** Wide intervals; CANNOT TELL is
  possible (§7).
- **Local half-precision models.** Levels differ a little from the Kaggle runs'; only local differences are used.
- **Reuse.** HFAD and Hassan about 26 scored uses, PakSign 5 before this one, person205 1.
- **The square-frame geometry of PakSign is inferred** from body proportions, not stated by the authors.
- **Word difficulty is controlled only on these 11 words,** and the 11 include weak sign matches (tomorrow, you,
  night: PakSign plan §6).

## 10. If something does not work

- **A step fails on a clip** (for example a clip too short after trimming): `gap_score.py` stops. Fix the code, say
  so in a dated addendum written before any score, freeze again.
- **The models' loader settings differ from the calibration's:** stop; do not score.
- **RAM:** one set at a time, one model at a time (about 1 GB at most was the limit given; the plumbing check stayed
  well under it). If a set does not fit, split it by model seed; the outputs are per seed anyway.
- **A run stops part-way:** the set's finished seed files stay; the guard refuses to score that set again into the
  same folder. Any rerun needs a dated addendum first that says why, and both runs are reported.
- **A bug found after scoring:** report the frozen result as it is, fix in a new dated addendum, and report both.
  Never rescore quietly.
- **The verdict is CANNOT TELL:** that is the answer. No further variants are scored on PakSign under this plan.

## 11. Draft text for the PakSign plan's Addendum 7 (to be added to `docs/ml/PAKSIGN_TEST_PLAN.md` in the freeze commit)

> ## Addendum 7: sixth scored use as a test set (<date>, before the score)
>
> - PakSign (273 clips, `configs/paksign_test.csv`, unchanged) is used once more, as a **test set only**, by the
>   phone-gap diagnostic: `docs/ml/PHONE_GAP_PLAN.md` (frozen in its own Addendum 1, with its own scorer
>   `scripts/gap_stats.py`).
> - **What is scored:** the six saved `ctrl` models of the person205 run (no training), locally, on the 273 clips in
>   exactly 5 versions: unchanged, cut to the sign, short hand gaps filled, smoothed, and smoothed + cut. No parameter
>   value is set from a PakSign score (every parameter comes from non-PakSign evidence or from PakSign's points only),
>   but the choice of which factors to look at was made knowing the correlations of Addendum 4's look-back (model J's
>   per-clip correctness against clip length, wrist position and hand loss). Scored once; nothing is tuned or selected
>   afterwards.
> - **Point statistics** of PakSign (no model) set the strength of the transforms applied to the clean test sets
>   (HFAD, Hassan, person205). Per-clip PakSign numbers stay local; only aggregate numbers are frozen.
> - No PakSign clip is trained on. No model is trained.
> - Earlier scored uses: Version A, Version B, FDMSE, Spreadthesign, person205. Addendum 4 scored no model.
> - Nothing in Addendum 2's frozen files changes. The earlier results stand as reported.
> - After this use PakSign may still go into final training, after which it is no longer a test set.

## 12. Choices made while building (for the review)

- **Linear rule (D = drop - 0.5 G) instead of a share with a bootstrap interval.** Same meaning when G > 0; avoids a
  ratio whose denominator can be near zero in some replicates. The share is still reported.
- **Two arms, either can give the first verdict (1.96 each); both must agree for the second (1.645 each).**
- **Clean words pooled across sets per word,** not each set weighted a third: Hassan has only 4 of the 11 words.
- **Rest pose from the clean signer, not from PakSign;** elbows kept out of the primary `all`.
- **Jitter in `all` calibrated again after the earlier steps,** because the frame-rate step smooths (HFAD wrist jitter
  0.045 -> 0.034 after 25 -> 30 -> 25 fps re-sampling). Without this, `all` would under-shoot PakSign's jitter. The
  same smoothing is why `fps` is not a neutral control (§4).
- **Hand targets per role and state (active / rest),** not one share: PakSign loses the signing hand while signing,
  HFAD loses its resting hand at rest. One pooled share would mix the two.
- **5 draws** per random variant (a trade-off between run time and draw noise). Draw noise is NOT in the seed term:
  all six models read the same draws, so it is common to the seeds and cancels there. It enters through the word
  bootstrap (each clip's draw-averaged value is resampled with its word).
- **The reverse arm has 3 steps** (5 variants); `all` = smooth + cut, without filling (review M4).
- **Hassan's per-set gap is computed on its 4 shared words on both sides** (not against PakSign's 11).

## 13. Not verified

- Why PakSign's pose jitter is so high (the authors' extractor settings are unknown).
- Whether PakSign's high elbows are posture, camera or extractor.
- The run time (about 1 hour is a guess from the plumbing check).
- Whether the six models' local scores of the unchanged clips match the Kaggle run's closely on person205 and
  PakSign (GATE.md checked HFAD and Hassan only). It does not matter for the rules (local against local).

## Review log (v1 -> v2)

Blind review by the architect's reviewer, 23 Nov 2026: **"run with fixes"**. Its files:
`results/analysis_phone_gap/review/` (own scorer `my_stats.py`, `se_from_kaggle.py`, `crosscheck.py`, outputs). Before
these changes its scorer cross-check agreed with `gap_stats.py` to 1.1e-16 on 8 synthetic sets with no verdict
mismatch; the identity path was exact on all 514 clips; no leak in any parameter value.

- **H1, verdict names over-claimed and the power was a guess:** verdicts renamed (§2, §7, scorer, tests); the second
  is always printed with "(people, sign form, or set-up we did not model)"; its reading no longer says "more phone
  signers are the lever". The §7 power guess is replaced by the reviewer's figures from already-scored Kaggle logits
  (re-run by the builder: G 0.297, SE(G) 0.149, SE(D_f) 0.072, SE(D_r) 0.075, stand-in F 0.026, z -1.71 / -1.99, all
  reproduced). Thresholds and logic of §7 unchanged.
- **M1, calibration side effects that push F_all up:** listed in §9 with their figures (elbows move active / rest and
  the lead-out; the crop removes person205's resting hands; `all` over-removes signing-hand frames; jitter statistic
  mixes noise and speed).
- **M2, the factors were chosen after the 31 Oct score correlations:** disclosed in §4, §6, §9 and the Addendum 7
  draft; "never from a PakSign score" replaced by "no parameter value from a PakSign score".
- **M3, guards for test sets:** `gap_common.scoring_guards` (frozen params only, clean tree, both plans committed at
  HEAD as on disk, scored once, every frozen code file including `rumooz_ml/` checked at HEAD); the scorer's commit
  check now covers `rumooz_ml/` too (own `gap_common.commit_problems`; `rep_common` untouched). A test per refusal.
- **M4, reverse `all` included gap filling, which is known to hurt these models:** `all` = smooth then trim; `fill`
  kept alone (§6, Addendum 7 draft, `gap_common.REVERSE`, tests).
- **M5, an over-harsh simulation could pass as "set-up explains":** overshoot flag in GAP.md (§7); no change to the
  verdict.
- **Low items:** `fps` described as not neutral (§4, §12); sigma order stated once (§4); draw-noise sentence corrected
  (§12); Hassan's per-set gap on its 4 shared words on both sides (§7, scorer); NaN replicates counted and printed,
  refusal above 5% (§3, scorer); trim ranges in the score files are the ranges actually used per variant; the RR floor
  and the fixed clean signers added to §9.
- **Found by the builder while applying the fixes:** the v1 freeze check looked for the text "## Addendum 1" anywhere
  in the plan, and §8 itself quotes that text, so the check would have parsed the wrong place (it failed safe: it
  refused). Headings now count only at the start of a line (`gap_common.section`), with a test. (`rep_common`'s check
  has the same pattern; it was not touched.)
- **After the changes:** `params.json` unchanged (no parameter changed, calibration not re-run); `tests/test_gap.py`
  46 passed; the reviewer's cross-check, copied to `results/analysis_phone_gap/review_v2/crosscheck_v2.py` with only
  the verdict names mapped and the import path changed, agrees to 1.1e-16 on all 8 sets with no verdict mismatch
  (`review_v2/crosscheck_v2_out.txt`).
