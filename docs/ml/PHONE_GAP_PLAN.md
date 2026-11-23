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

## Addendum 1: freeze (23 Nov 2026, about 15:35 PKT; before any score of this diagnostic)

- plan text frozen at commit `d89d071`
- **Nobody has scored a transformed clip.** No model has been run on an HFAD, Hassan, person205 or PakSign clip for
  this plan. The only model run so far is the builder's plumbing check on 3 dictionary TRAINING videos (outputs
  deleted). Ali is offline for this step; he delegated it on 23 Nov ("you have full autonomy").
- **What has been seen before this freeze (said openly):** the point statistics of §4 (no model); the reviewer's
  figures in §7, computed from the already-scored Kaggle logits of the person205 run (G = 0.297, SE(G) = 0.149 on
  the 11 matched words; nothing new was scored); and the earlier reports named in §1 and §6.
- **Claude's own check of the calibration (points only, separate code, 23 Nov):** median second difference in
  shoulder widths, from the raw landmark files at their own frame rate, elbow / wrist / shoulder: PakSign 0.081 /
  0.060 / 0.046; HFAD 0.011 / 0.038 / 0.003; person205 0.006 / 0.009 / 0.003; Hassan 0.0015 / 0.003 / 0.001. It
  agrees with §4 that PakSign's body points shake far more. All four sets are stored the same way (float16, no coarse
  rounding), so this is not a storage artefact.
- **Tests at the freeze:** `tests/test_gap.py` 46 passed (Claude's run).
- **Scorer cross-check before the freeze:** the reviewer's own implementation agrees with `gap_stats.py` on 8
  synthetic sets (largest difference 1.1e-16, no verdict mismatch), repeated on the v2 scorer
  (`results/analysis_phone_gap/review_v2/crosscheck_v2_out.txt`).
- **PakSign:** this is its sixth scored use; the PakSign plan's Addendum 7 is in the same commit as this addendum.
- **Order of the run:** `gap_score.py --set hfad`, then `hassan`, `p205`, `paksign`; then `gap_stats.py` once.
- Frozen files (SHA-256 after CRLF -> LF for text; 538 files):

- `scripts/gap_common.py` sha256 `263ec9df0bb162efbffe89455c2ade3ad6562154f60b222e63d0942aeb0ba174`
- `scripts/gap_transforms.py` sha256 `53be898d28512c10c480a2855ebe3644d88c267f986cfee583c3909f6d5a1edf`
- `scripts/gap_calibrate.py` sha256 `8185810dce0e05206238ea3b69b3c302027042832c2c8bc29a6cd1e949aaa485`
- `scripts/gap_score.py` sha256 `58d140a37af17a5e08381346bc2bdd566ae6c3baac5e8df73fcac547b88f788e`
- `scripts/gap_stats.py` sha256 `2b5112018b35dfdbba09b7d78ba5889d3feb0be1cdef8eab2bda304922a83789`
- `tests/test_gap.py` sha256 `29daa1e82f22a54ec6f3121ce5f70fa3b820f47c6bfc7667cab88eb15a133bd1`
- `scripts/rep_common.py` sha256 `3f181cc674447ee65c4bf918ed710aab0d02051c430b42e52d62180dbd0afb78`
- `scripts/st_trim.py` sha256 `58b59391d8b4e1790331370586687314b3cbdb4068d03efd6debe555309d1c85`
- `rumooz_ml/dataset.py` sha256 `d6ae2912e83a942f785fe0fa2438b4d22af7b0748b0ce4bb88813e492daaaf5f`
- `rumooz_ml/hassan.py` sha256 `88e40834c8dab4455a908305eabb85823ec726a1ca0a84f053c0d5028f439108`
- `rumooz_ml/train.py` sha256 `8b524ae462c375296ea807851c2352f574ea0e0a9f9e6b75eff77896f259990b`
- `rumooz_ml/openhands_compat.py` sha256 `69883a581885374df66254cbca06dc92fae23bfa572115765d3c2a9d80231df4`
- `configs/test_pairs_100.csv` sha256 `d5d88afcdc8c6c432cbef66a55ba4db13f96bfaa5d9fa17cce9d6087d2906ce2`
- `configs/hassan_test_pairs.csv` sha256 `23799217e8c1028dfe2aa8ec6c74c56c86a6dfbb59031d57f832578d98889fd3`
- `configs/rep_test_p205.csv` sha256 `51b37e5d7aa518479ef36cfb198dc111532af2aa74a7d9aaf315cd69076f6f71`
- `configs/paksign_test.csv` sha256 `bbf42cee4ccf83aa4165808cb03eb8a6637cb511bbe54758cd2c045b8edc7a57`
- `configs/paksign_words.csv` sha256 `996a31bcb63be228c18064c45c0c1ae44224cbbeb391b37b88f44634f0bd50fc`
- `results/analysis_phone_gap/calibration/params.json` sha256 `cd23f1f60934d4fc650f9e51285c0f3f7e96bb4a6b86735371824c2eb21b9347`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__model.pt` sha256 `7553719bb2506e81dbdd7994e84c916220b336989edc0e18089ec58c83abb02d`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__model.pt` sha256 `1094736d906db230a62528e58124a03259db879786c668b95e34920038e9ccf4`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__model.pt` sha256 `a4a1a72469997dd8a4dc0ae0d3ec4591e101f588bedf09336b6aefab125871d6`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__model.pt` sha256 `75c41c155b007fb329f11104e4fea72f66ff4370c80a34a90065210a2a0bb1ce`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__model.pt` sha256 `b6162f3e6f1561f139f89225b8771d7d2a4aa4a28553e12fbb4f92e069ba7d7b`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__model.pt` sha256 `1f21dae4f1727b794b7578f14e7eb5a57c538069f47530186cc453f53a3a816a`
- `data/landmarks/hassan/9cS3RpxvRRY_02.npz` sha256 `f35c8208aae974d31f59f25d87e53934ad42b3dc43233242fb5c5355f30283fb`
- `data/landmarks/hassan/9cS3RpxvRRY_05.npz` sha256 `27a31bd82c06512175b448f9098105a5d692177ac718050f108ea58f979b785d`
- `data/landmarks/hassan/9cS3RpxvRRY_06.npz` sha256 `b07907eda8135dad77cd19aec1e4f2135f9a566ea1f74aeca0ca20b900fc9a9e`
- `data/landmarks/hassan/9cS3RpxvRRY_07.npz` sha256 `a363c6a837f24b404a0476a8a634b4cba5ca83a7017850bcc57ec08e48609aa5`
- `data/landmarks/hassan/9cS3RpxvRRY_08.npz` sha256 `723808821f9d932bede5141786f55e1a5aff4f54cf7d04dd05e83b5866d7efca`
- `data/landmarks/hassan/9cS3RpxvRRY_09.npz` sha256 `8955bb587164d05791a29c9b38e19100596d920a7d8b5afc1f9ea24ed77ca253`
- `data/landmarks/hassan/9cS3RpxvRRY_10.npz` sha256 `b79838d030f95fb042b5b9d4557ee03cfb9da58677f0af1ea2469672fa25bd0d`
- `data/landmarks/hassan/9cS3RpxvRRY_11.npz` sha256 `b6e8f0906be0b4896daefd0a4ef45a38633531fe374faa8a53798bb9370ce9ff`
- `data/landmarks/hassan/F-VUhO8c7Qo_05.npz` sha256 `b1fefe10139fbab8d00486a53228c74774eb14f7370968ed1f161ff91a8cc138`
- `data/landmarks/hassan/HSkpYka6Jfo_01.npz` sha256 `58e40c204d8dd70e25b3279f5f57cb5185136be14e15c9cb5fae534524735bbb`
- `data/landmarks/hassan/NkrBTZl0vG8_01.npz` sha256 `da6a8132ef7dae606c97494939b55a6d7273a697c09e021948e58178f2ef78ce`
- `data/landmarks/hassan/NkrBTZl0vG8_03.npz` sha256 `d35650ecf85cfa585f0c4b510d1bab7f4b965d6c78652f1dbb42705d849a91b0`
- `data/landmarks/hassan/NkrBTZl0vG8_04.npz` sha256 `2aa0f99273afe4998877b6c808b624fa7c461359a10fa3a5d0046cc50560a602`
- `data/landmarks/hassan/NkrBTZl0vG8_14.npz` sha256 `cf9316c46513999037fa4d07cdb83ab860bfe7ff43f2ee38f9e01c9f1d3c6321`
- `data/landmarks/hassan/NkrBTZl0vG8_15.npz` sha256 `f4c99e6944d389c3db47de4d554a651364f2a66cd298625a4fe9b1216e54573e`
- `data/landmarks/hassan/NkrBTZl0vG8_16.npz` sha256 `e8f0365d63be26377124fca25df9636f03ee0be51e9cb836946ac199321110a3`
- `data/landmarks/hassan/NkrBTZl0vG8_17.npz` sha256 `ee1c9b1c8f422842e1d184629a94034555321008e2d940cdf3002047d809636b`
- `data/landmarks/hassan/YyUS7Aw9aiA_04.npz` sha256 `fab33fb5014e8f297e63f4982e37d9d0f7ecfd2a928f4084213b38a12fefc0d9`
- `data/landmarks/hassan/YyUS7Aw9aiA_07.npz` sha256 `47f2bdb11a790e52d207b5ae97952757f7c3647bda5e2bdf5a099659aa492d42`
- `data/landmarks/hassan/YyUS7Aw9aiA_09.npz` sha256 `76bf76d97f422eb458d39149c0d902f8a5c8cd94575c602d35b96bf3cea2f425`
- `data/landmarks/hassan/YyUS7Aw9aiA_10.npz` sha256 `53768929009d87a0577836ea68d44205cdcad611a0e5c0e22197ccadc23b6d4e`
- `data/landmarks/hassan/YyUS7Aw9aiA_20.npz` sha256 `eaa1cd10b1bdff3666ce9ec2e9e58ea5ce49a14d108e55f5963ed8e388c97bfe`
- `data/landmarks/hassan/ZSrNnUIB6jQ_01.npz` sha256 `ab6b08f5f1c5a8d907f58196c37c744663370a5ab9ad0697ca6d7292fb26cced`
- `data/landmarks/hassan/ZSrNnUIB6jQ_02.npz` sha256 `6003bbbf2bb92c2460a1bf37d203602ed720de23cacd8159765539df02e3483a`
- `data/landmarks/hassan/ZSrNnUIB6jQ_04.npz` sha256 `3194459cfa5c4ec7725408ee6236d061f93d45ed505974c62c9e930e8f90e3b0`
- `data/landmarks/hassan/ZSrNnUIB6jQ_06.npz` sha256 `99fe335cec2dbe4a120ab598fc7abc06304014e73a40ad3e8ef2f7541b4efe6d`
- `data/landmarks/hassan/ZSrNnUIB6jQ_08.npz` sha256 `e030024480037fb7c33318747622d44b0f9b4cd47130663ec6270bcb3e7a1562`
- `data/landmarks/hassan/ZSrNnUIB6jQ_09.npz` sha256 `fef43204aee0f5c555e7f520fdb47b0176aa1727c811618890af056a5bb1736f`
- `data/landmarks/hassan/ZSrNnUIB6jQ_10.npz` sha256 `e65d8dbd349ce74206dad16a73f4ec111e449f355514b84e172c1c2cbf6b9756`
- `data/landmarks/hassan/ZSrNnUIB6jQ_11.npz` sha256 `09222a0a35594b025a5fb35cc30a55d5289fdb8b8b32d3162e3d06ae388d59ba`
- `data/landmarks/hassan/ahwB77lchB0_04.npz` sha256 `e0650ccdcd20936c802acf6575cf9bbcdfd47d363ba56ae3e7091ee15b5776d0`
- `data/landmarks/hassan/ahwB77lchB0_06.npz` sha256 `cfa964f189adc1b57d28e45f962399e48e550260daa1739f8ae1589690546a27`
- `data/landmarks/hassan/ahwB77lchB0_15.npz` sha256 `2b84055160f4bb27132b5f1f68f13ec2ec952ec0589e8323753c6880ea026657`
- `data/landmarks/hassan/ahwB77lchB0_16.npz` sha256 `037de8d83c0b699e85267b82aa8cd26ba151ee60272caf990a221291b78e5502`
- `data/landmarks/hassan/ahwB77lchB0_17.npz` sha256 `c633713c9eae80d9cd77938b70a3afb51b7f0ca3167916ab6f25379e834f32ac`
- `data/landmarks/hassan/ahwB77lchB0_18.npz` sha256 `935b50affc69cf5fe438a185a4461ba16a0e67ed9f62ed018fd5f91604cc3f46`
- `data/landmarks/hassan/ft7M3_zfuDk_02.npz` sha256 `7e26d36e9f2a808769b3c22a8d4e114dbe34593d57cdf36bef03a0c50f229040`
- `data/landmarks/hassan/p7tkjqLvSds_01.npz` sha256 `2849f19628baa165944e1f796265a858f094eeea6bdd5cd995a0043790bface3`
- `data/landmarks/hassan/p7tkjqLvSds_06.npz` sha256 `3a7109f8c68ace12180eb8b9a7654ca6d3834b31c817424a341b39ec057a557d`
- `data/landmarks/hassan/p7tkjqLvSds_09.npz` sha256 `851eb778e84807751416f65a94173af8a6d3e798ab7566e6b10da44f73a62820`
- `data/landmarks/hassan/u5rmVpqgzDs_11.npz` sha256 `648c3137267f24b384783c074e5c5171991c9a93814394d6f261cc478c42f9d2`
- `data/landmarks/hfad/pk-hfad-1_1.npz` sha256 `29d1868812293a9fee32eb620a9d663ecbbc6868b52b927dbe058170d92e4608`
- `data/landmarks/hfad/pk-hfad-1_10.npz` sha256 `c4fb9c69bdf181c66cc1d6c4ecfdd10628209655b3ef148b5dd6d6629bca3aa2`
- `data/landmarks/hfad/pk-hfad-1_4.npz` sha256 `4dc1ee20725c22012002b10f8964448e9f1581855403f89e4800dc315839dfee`
- `data/landmarks/hfad/pk-hfad-1_5.npz` sha256 `ff36334c79dfdbb51ea3de5403b0c0449813164980403482b81b88c626676f34`
- `data/landmarks/hfad/pk-hfad-1_6.npz` sha256 `bf69a2eda14cb3b4efa6545db7216a75ec5aa4a312de452f875610cdde7ca7fb`
- `data/landmarks/hfad/pk-hfad-1_7.npz` sha256 `382e2bcced620c8dd52eaa66701afbf26e86cda4c641a94d4f6588ea2148b7c3`
- `data/landmarks/hfad/pk-hfad-1_8.npz` sha256 `562764957d9edbbc8b62642068790d234749492c6a1eabf2e14f2133a31977b1`
- `data/landmarks/hfad/pk-hfad-1_9.npz` sha256 `17a8f4500ead2f861142ace47663d1cac5c46be27ca2fca317e79ccb0d811907`
- `data/landmarks/hfad/pk-hfad-1_aaein.npz` sha256 `ae368ad388db06eb787ed1d3457ac54e0e9f5425b7d042648d5d504413c499a1`
- `data/landmarks/hfad/pk-hfad-1_aap.npz` sha256 `a6a2aa204615862eca6b35ba1f68f68566be341b4e79a9f8e7bb8ad38414d71c`
- `data/landmarks/hfad/pk-hfad-1_ab.npz` sha256 `9f6ba5d97ddd1ed15915c8b3421db6cfcd22e392c8d31cab9509fb829d7dcda2`
- `data/landmarks/hfad/pk-hfad-1_airplane.npz` sha256 `69a3f96d80903f35f49d869cd1354e1c0f040b9183917e3e0f982e6b939d1bd9`
- `data/landmarks/hfad/pk-hfad-1_all.npz` sha256 `90871fe24b501c0b93ba9c36fd0584d869dbed406b45c96fca66371abacbc306`
- `data/landmarks/hfad/pk-hfad-1_beautiful.npz` sha256 `9e73fdf89bdfce506151a0bc3c99273a25698fed932eba69cc0670ec6494f7b0`
- `data/landmarks/hfad/pk-hfad-1_black.npz` sha256 `3b9717b32955dc40828f86ee4c1724a6f13840f5d67d51b592777dad10d24376`
- `data/landmarks/hfad/pk-hfad-1_blue.npz` sha256 `fc5bc0f293ca228ad56bf266c436f64923bd0b61338c7847724b322e3c48cda2`
- `data/landmarks/hfad/pk-hfad-1_book.npz` sha256 `f48bef397b5a38f5d10750d200b0bb79fa5c4d4f65cde3dd6dcd31249225d7ec`
- `data/landmarks/hfad/pk-hfad-1_boy.npz` sha256 `5480d1b2b13c405bfa51c147277b7f2170d3e153b1743f1d3751b2c362d1cba6`
- `data/landmarks/hfad/pk-hfad-1_brother.npz` sha256 `21b0683c482906ea87642d95e659cc1a12aa1e983261c0c2dd18806a8c7fbb56`
- `data/landmarks/hfad/pk-hfad-1_brown.npz` sha256 `7192f52724c143f4801f959e2781f353c8d7d0c6dfaf8f38143fa2b0a8787c73`
- `data/landmarks/hfad/pk-hfad-1_busy.npz` sha256 `913cf670fbf1461647209651a1d4b0936927e645d3e9c97cff816575981cd443`
- `data/landmarks/hfad/pk-hfad-1_calculator.npz` sha256 `8fcad67a6cbed0c3673c5484e31f64df84a5af58d24633b4fb4bb1191cfb000a`
- `data/landmarks/hfad/pk-hfad-1_cartoon.npz` sha256 `630dd2427dce8018bb638dec8c25a4481d363f25f425dc0ad09e447b75f81378`
- `data/landmarks/hfad/pk-hfad-1_classroom.npz` sha256 `6f3ef0b01897db6faecbf4d4bc73e7d0e0d34799bf13d1333c0f941ee5cf7494`
- `data/landmarks/hfad/pk-hfad-1_cow.npz` sha256 `6e7ef8166ec827c675e66fd723caed194f2064d5267f4491e1e5053ae38d559d`
- `data/landmarks/hfad/pk-hfad-1_crow.npz` sha256 `57be88d756d9fd479ffc836c68cf2057a3c06197af1c0ca80004c9a7d684155c`
- `data/landmarks/hfad/pk-hfad-1_daughter.npz` sha256 `6d7577134f8f75f06d0fb55d28858a71af3cf958475be119cd3a385108c9c5cf`
- `data/landmarks/hfad/pk-hfad-1_day.npz` sha256 `7669631adb4c8f9ffbb5b72de7cf1d3d7e47f50a3638c937dd9d9899462f7cb3`
- `data/landmarks/hfad/pk-hfad-1_dekhein.npz` sha256 `9622c52a8e4d9509ae1969b04477baf0f8310630f9392791fe1efc6b0b8d42d2`
- `data/landmarks/hfad/pk-hfad-1_desk.npz` sha256 `4a84c2fed95dd92313cde4bfc57fae787d30545467426cdc5dbd2e251ef48704`
- `data/landmarks/hfad/pk-hfad-1_difficult.npz` sha256 `60a3ce66f1464891e278aa745a3c7fb0c5ec7382a4c27b0815b60b069fcdc166`
- `data/landmarks/hfad/pk-hfad-1_doctor(physician).npz` sha256 `2dc0bbd99112f0ee1f434c84563a741cc1b80ddf1a02d6bb0940f4af9f76242e`
- `data/landmarks/hfad/pk-hfad-1_dog.npz` sha256 `0fad34a5cd9ed2302e2a2b728bcb8379b5ba3820b3d0e9eb892cad205069d2c3`
- `data/landmarks/hfad/pk-hfad-1_easy.npz` sha256 `5019a4b8502fcbee64602497622374634518722a6270e87169edffcdea31ee81`
- `data/landmarks/hfad/pk-hfad-1_elephant.npz` sha256 `079598a66645f15acdab2543392ef2f4144257ecb14694625399af1312953b4b`
- `data/landmarks/hfad/pk-hfad-1_english(language).npz` sha256 `d4189d3d0c5d9773c4f6945427cca3f0a53dbd07c32d26e34f4de8a91919f679`
- `data/landmarks/hfad/pk-hfad-1_evening.npz` sha256 `b71dd5f26001001fb7fcd7b92fc4533d82b9a6afc57f4f500c8bfe4003b8524c`
- `data/landmarks/hfad/pk-hfad-1_examination.npz` sha256 `cdd373e62eeea7c214e8cb82068d0e56513331e760b76d8ccc26aaf65a990958`
- `data/landmarks/hfad/pk-hfad-1_fail.npz` sha256 `4ef16baa27d51489661df8152eca794ca663e0b647458e4482f555afba1548c1`
- `data/landmarks/hfad/pk-hfad-1_first.npz` sha256 `a327390aa6e0bb870298f5ff7aa87cf43b11fe3f8ad7b61970a12877141f72aa`
- `data/landmarks/hfad/pk-hfad-1_friday.npz` sha256 `63cf08c4294675d65f2727aab702ccb2f1655fe4279870a907f11baf49b8425f`
- `data/landmarks/hfad/pk-hfad-1_garden.npz` sha256 `2553049cb4dbc684b582a87aac97e78505e7bcf7fc0adeb41ca17ff614a4d17a`
- `data/landmarks/hfad/pk-hfad-1_girl.npz` sha256 `927f2e897b31e09a5fd9797c6ab1bef02b9bebbfb6671e36330cd68d63379a95`
- `data/landmarks/hfad/pk-hfad-1_give.npz` sha256 `afac19697232890d7343fdceb0df4a6ad393c7f16a8c77014961db68a40ce522`
- `data/landmarks/hfad/pk-hfad-1_good.npz` sha256 `1014aa874335797ee210e88fcddd2359a343676364fa14514eafa580e876849c`
- `data/landmarks/hfad/pk-hfad-1_grey.npz` sha256 `3c1cb97c7220e2d239f165e048b6be5009d3c9a17566c9ddf974706fd9227dd8`
- `data/landmarks/hfad/pk-hfad-1_help.npz` sha256 `850d50349d36e12d219a966b92d0a48cf2e6cc0176fb68b8d0babf75b33ba475`
- `data/landmarks/hfad/pk-hfad-1_here.npz` sha256 `7501fdfd4badb4c3e80c818865ebd4a4937fa2eacd6450ae819ca7a516fa265f`
- `data/landmarks/hfad/pk-hfad-1_hmara.npz` sha256 `132ae69bb59e282b2c76a71fd204902fb1645db493abd00c3371b27e15ed1410`
- `data/landmarks/hfad/pk-hfad-1_house.npz` sha256 `bc1148a718962126b45374b9ebbd54be333ab35571eac444eb02b484b5341c23`
- `data/landmarks/hfad/pk-hfad-1_husband.npz` sha256 `57a5e644471d53f73eb24da78b37b0d2b7637ad4e068278178d40b72d431067f`
- `data/landmarks/hfad/pk-hfad-1_jaein.npz` sha256 `1629de1ef3c8decabe283bd5eabe8b7dddb9397c9d192694081f62490ab60f58`
- `data/landmarks/hfad/pk-hfad-1_kesa.npz` sha256 `d1a0f4c70b14f267474fc3929e5490c6f86f4803c888270095271a5b670dcede`
- `data/landmarks/hfad/pk-hfad-1_krein.npz` sha256 `fa38a5000322f2975fe415da017cb8572253f4280cfa3f5f3cb57d704b8b9006`
- `data/landmarks/hfad/pk-hfad-1_library.npz` sha256 `40ee061d460475a117d3a1d1738c085d67ec993c3e4e61b5a5eecc87bf92eaa6`
- `data/landmarks/hfad/pk-hfad-1_make.npz` sha256 `a28f2d88f622a2b4b368ccd5c3e9fc210274adcb5bfadeccd69136c32e61454c`
- `data/landmarks/hfad/pk-hfad-1_mera.npz` sha256 `d6ffb9a4b7820c973999ec758863de3d2de55fe76449d2429308422f02758a47`
- `data/landmarks/hfad/pk-hfad-1_minute(unit-of-time).npz` sha256 `39b9f073a040832bdd020300c0716945b194ce070de11b978f289554d4768a94`
- `data/landmarks/hfad/pk-hfad-1_month.npz` sha256 `072de3d5526b60eae505fd77650e6f3d2f690483a9ad41409eaa85cb5da61cda`
- `data/landmarks/hfad/pk-hfad-1_morning.npz` sha256 `1e1b5d481d2e222796373ea4130c5524434087d4ac9e3c4d661330ddf08d1047`
- `data/landmarks/hfad/pk-hfad-1_mother.npz` sha256 `93c23b5abc474165d5d7f2c7f70bb3deec1be452ae6056d79867f3cf179a56f0`
- `data/landmarks/hfad/pk-hfad-1_name.npz` sha256 `d98c46404852e7e4a7228b966a41af7eaa505def77803eeab5f9370f21832926`
- `data/landmarks/hfad/pk-hfad-1_new.npz` sha256 `d31b34abecf777a1c180e0e6e8060f9a04d54567de7dc105c6f1797e215aab5f`
- `data/landmarks/hfad/pk-hfad-1_night.npz` sha256 `f8cf01bcd03eed913efb963083652b00630ec34b90f02516a9c3dc85a6faff62`
- `data/landmarks/hfad/pk-hfad-1_notebook.npz` sha256 `423eb17bb903f296755602749aa571cb00c6e2b9cfea085ca75571f7942197fe`
- `data/landmarks/hfad/pk-hfad-1_peacock.npz` sha256 `93a722328f0d4e829b082fe4cafa257482d7bfd40076143778f348d67e3407ca`
- `data/landmarks/hfad/pk-hfad-1_pen.npz` sha256 `6200a795403719a2eea8adb212dc076fa074b7cc9f115b0433c47971d899cebe`
- `data/landmarks/hfad/pk-hfad-1_pencil.npz` sha256 `18b6574e4df296563aeb2b4c8602053fb9be21bc8d593417901b34cd6c9cb29a`
- `data/landmarks/hfad/pk-hfad-1_people.npz` sha256 `c040e941080ece8b62bd827e3e927d087e39d89f59e9f9bb4674a712e5945761`
- `data/landmarks/hfad/pk-hfad-1_pink.npz` sha256 `6b5dddfe5b275e190b45ba3067418fde18a61053ce4dc1fddb88e6b968bdd28a`
- `data/landmarks/hfad/pk-hfad-1_principal.npz` sha256 `60ea6806f94f9840519f07b1b1d36bb343e88f98428417a055be61986a43bfda`
- `data/landmarks/hfad/pk-hfad-1_red.npz` sha256 `af1fefd02dcc7d821c06a9781670af83875e8a1a60d1014ebc8ad7bd52d4a32e`
- `data/landmarks/hfad/pk-hfad-1_school.npz` sha256 `1d221a688a27e7177165da2e4e37d59d5f332190c397cde40e71aa3077742765`
- `data/landmarks/hfad/pk-hfad-1_science.npz` sha256 `5c5cc28b7de0f84195353c9fdcf7f5863e8f21f5f430dcfbf393b5211d3c12d8`
- `data/landmarks/hfad/pk-hfad-1_sharpener.npz` sha256 `3c4124fc645b07f5426096f60a81b52963d5ed6f9c26fbcbbce68170c699517b`
- `data/landmarks/hfad/pk-hfad-1_sister.npz` sha256 `f9eb2b526decb3b6713b1f14108b894c44a119a7cca6853a16f6b5a17dbdae08`
- `data/landmarks/hfad/pk-hfad-1_son.npz` sha256 `f578c58aac23c3ae060b9e478a781fc6d3d09c1c10dfca8e87195c5c83782ba7`
- `data/landmarks/hfad/pk-hfad-1_start.npz` sha256 `ad96175febfd25ca71ad528e8c746e05af9ac199ea7c08b44099a99de262c894`
- `data/landmarks/hfad/pk-hfad-1_student.npz` sha256 `9d5699812599afa146f0a748771ece0a2b163c1b7b7c7e42b6434e0792ebc374`
- `data/landmarks/hfad/pk-hfad-1_teacher.npz` sha256 `49700a825591d4d0fdb3d192ddb4a25bec51c9b485d7712dd5cb7ad8a4305f32`
- `data/landmarks/hfad/pk-hfad-1_timetable.npz` sha256 `4556d0c244b23049e52f7d8ff8d9fe7f6422a5f5b53e991d8505a18232a6d4c4`
- `data/landmarks/hfad/pk-hfad-1_today.npz` sha256 `888c1630be8fc1f0fe170c6da269b76df4420e38ef445dd73c7849ec6e5d11c3`
- `data/landmarks/hfad/pk-hfad-1_tomorrow.npz` sha256 `8b2b3f99aa8d09f5d605429ce318ad342b3b19ab2686a260aec6608e16e396be`
- `data/landmarks/hfad/pk-hfad-1_true.npz` sha256 `f64d097885dc0281c0978c33d6e34d5a036380bf31d1201d61a3bee443a5e780`
- `data/landmarks/hfad/pk-hfad-1_university.npz` sha256 `c30e61c59824e49ba607644be5a56838921c9e113230df890328a2971c9b3f74`
- `data/landmarks/hfad/pk-hfad-1_urdu.npz` sha256 `80691ba8c89550dd3e80cb564a583a50710be0c8794d4a9648cb8600d52329b1`
- `data/landmarks/hfad/pk-hfad-1_wait.npz` sha256 `ece50bf94320bae0f9496829f247921951543813eff6db8169930681ecfb22f7`
- `data/landmarks/hfad/pk-hfad-1_walk.npz` sha256 `813170b42a830d41d639c347167567e3cca2de3a9771a409ae0c07ac195bd60d`
- `data/landmarks/hfad/pk-hfad-1_we.npz` sha256 `979a7e0efbe9dbfbeba2aae083e7cbcf35c0bdb6b8a664e2c53a9bf725ae71cb`
- `data/landmarks/hfad/pk-hfad-1_week.npz` sha256 `3b5aaf455293ced7f4c7e14a1802c49f53f3debd637e9424792b5dd515a6fbeb`
- `data/landmarks/hfad/pk-hfad-1_welcome(reception).npz` sha256 `3f2b5d014c5e42607733475766169814b7b8c8bf49acfecb1288c7a7bae06645`
- `data/landmarks/hfad/pk-hfad-1_what.npz` sha256 `28a3074fca7e29305cb8c8a279e24a28626cb9d3c0311d3d33c57280a1f499fc`
- `data/landmarks/hfad/pk-hfad-1_when.npz` sha256 `3d538d3af9548d0d91a6f96a9ace2e06049f67769c38f2ed5dce2e1ca0e07dd6`
- `data/landmarks/hfad/pk-hfad-1_white.npz` sha256 `c17e3eb42044d1469a2428c3f3fdbb0f91a1c856cb62cab741015c65b84aca62`
- `data/landmarks/hfad/pk-hfad-1_who.npz` sha256 `80bd9cfe77eff91fac52e70d464b1a147d01ffcda5c1c582f57599c04f7e8a65`
- `data/landmarks/hfad/pk-hfad-1_wife.npz` sha256 `85e30514839212c891ac6cc11b9e3810a311692521cf2fadaa851bd8189cc4a3`
- `data/landmarks/hfad/pk-hfad-1_work.npz` sha256 `7c51c242621f503d5d241ec3987c83d0aa1c507388ba10db1970be5242ab683a`
- `data/landmarks/hfad/pk-hfad-1_wrong.npz` sha256 `36ffee34929f97284ec4fb48e8cc54a771cff684a8fa1662ff4dbd0d356b90b9`
- `data/landmarks/hfad/pk-hfad-1_year.npz` sha256 `991b3b6052bd9b054803ac2216a30cbe884b9e66fe8e7ab477c8187b6dd87826`
- `data/landmarks/hfad/pk-hfad-1_yellow.npz` sha256 `cb4515e5324e6ede656995b6a8c09cc4e3745d444036650ac93b8fea1b7dd3c8`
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
- `data/landmarks/paksign/P1_S11_V1.npz` sha256 `4e923fb0c8b02e0450ea3c2c6b5460e49b94e860e9a7be0b18967ddf505f2a55`
- `data/landmarks/paksign/P1_S11_V2.npz` sha256 `55fa44fa45d5ba4b8ceee448ed9c7e19cca73b331cea31917141e14b093272b6`
- `data/landmarks/paksign/P1_S11_V3.npz` sha256 `11b6e03ef40f280e0b528078e0849db591ce1813f285686db199c12cd698d5d2`
- `data/landmarks/paksign/P1_S11_V4.npz` sha256 `fca01c596532b96e407e55cd350bc9121b17b34c45294c9d0510426ae907589d`
- `data/landmarks/paksign/P1_S11_V5.npz` sha256 `fb78b5843d3e6fc78d69e3576de4d8e1b39460d62600c5c2d3b6f438e7801af9`
- `data/landmarks/paksign/P1_S19_V1.npz` sha256 `d8a03b2af4fbf1cd7cec4c7af871296b2fa246c1c41e70038c0039e230382370`
- `data/landmarks/paksign/P1_S19_V2.npz` sha256 `069e53ca0742692b2b29ff9744b9b90bafa88276dbf2da1128ad6d912a709a43`
- `data/landmarks/paksign/P1_S19_V3.npz` sha256 `0fec54746d0fcda6067246f29ade348b5cce1212cdb9c1f09867d818289a1daf`
- `data/landmarks/paksign/P1_S19_V4.npz` sha256 `46f5c00dcb965800be24f8f07378c35cff2b29901b23ffccb51c9d14fe7020c7`
- `data/landmarks/paksign/P1_S19_V5.npz` sha256 `cc8f9ed762eca346ab008ffbb9210dbd30bd3ab52012cf90a67e25e6360ea2a1`
- `data/landmarks/paksign/P1_S23_V1.npz` sha256 `6ed1030e9b9cd70c60ad0d55bcf5ea72bbab70177c320388cfae66f65e2adcb1`
- `data/landmarks/paksign/P1_S23_V2.npz` sha256 `0f09681657a27d9c2c4a3a391cb76a8b35c5c8a4eb36b754ea7fa46fe3ce8735`
- `data/landmarks/paksign/P1_S23_V3.npz` sha256 `d238ba263b387253032ffca72f4f6511e4ef263711d5e7e8dff11929c112769d`
- `data/landmarks/paksign/P1_S23_V4.npz` sha256 `925541e74288a00f5848eba84008a4aae80e1f3b8caa9e956ee97b9f2042fddd`
- `data/landmarks/paksign/P1_S23_V5.npz` sha256 `bc894693694f88bc123241439c3451f9d843fb5ca069005f83897f3dd12149da`
- `data/landmarks/paksign/P1_S24_V1.npz` sha256 `72542c79668fa0aa2300e0913748d72d00a4181688a4ab775f19b8ecc62075f8`
- `data/landmarks/paksign/P1_S24_V2.npz` sha256 `a44c8edd82e0a8682a9d346d495493d20a474fdb47bd9ed0a06ffc0afa345c4e`
- `data/landmarks/paksign/P1_S24_V3.npz` sha256 `43cb0dda7c6f7327a734ab561ece22f7594d25caf84a2d64f9195c210157ceb1`
- `data/landmarks/paksign/P1_S24_V4.npz` sha256 `06bc686c56de7f92b4f866b78f9f840b3d011eb1749afdf7783ae6f1ce3a55d0`
- `data/landmarks/paksign/P1_S24_V5.npz` sha256 `39c7d780241c688fd02ec6922ead79d714b1e1aad138235699a5b353b1622eac`
- `data/landmarks/paksign/P1_S29_V1.npz` sha256 `8f136930a4751570f62fa507104efa21c28e57e34d3c400fe32be5892a79ba2b`
- `data/landmarks/paksign/P1_S29_V2.npz` sha256 `d28888bc214f953169246438160005e600bb9c3dfb1edd1aa87a17275b73158b`
- `data/landmarks/paksign/P1_S29_V3.npz` sha256 `b365533303cacab2be3002e0779b2c74cb66658b17af50b9ba39691ea6e729ff`
- `data/landmarks/paksign/P1_S29_V4.npz` sha256 `b9cc62bb1e8e0b891de89c187ba6c5165fb94df8b7bd2db4776d22b381a21e6e`
- `data/landmarks/paksign/P1_S29_V5.npz` sha256 `3c5bde76fede7e679513a81fbe003972af4652c708b12bc35c442625fd1b106d`
- `data/landmarks/paksign/P1_S37_V1.npz` sha256 `4ad39fee7decc9ad7e1c6113c105432d5cd4ecaf6c6339f30037907c2008af86`
- `data/landmarks/paksign/P1_S37_V2.npz` sha256 `1102a4b3defe51ff393ca5c809719d989e337423a80cdd866ab995a3c922c9cf`
- `data/landmarks/paksign/P1_S37_V3.npz` sha256 `059354bb6915fe4234c636be4ea8dae5409c6a5309d236fdd59e1e4ce2d2689f`
- `data/landmarks/paksign/P1_S37_V4.npz` sha256 `f20a28896c850aae8e27ae967cfe31015e3b32f56c1a78b9aae1bf75a77e77b6`
- `data/landmarks/paksign/P1_S37_V5.npz` sha256 `9d284420620dc7a8d1cb5adbcc70498fb0aa9db5047eaed8d86b593379fb3a19`
- `data/landmarks/paksign/P1_S38_V1.npz` sha256 `533638fe052173ffcd4a61b41cc2e206607d90433cad44bb9fab0a8146221938`
- `data/landmarks/paksign/P1_S38_V2.npz` sha256 `d48944ffe8887957695766eabe84b02f1f968063276a918a3b3401c1208dca24`
- `data/landmarks/paksign/P1_S38_V3.npz` sha256 `394f88e5d55f43ab793ed974ebf0e74212962e9981c4e923e9b4214fe1f37df9`
- `data/landmarks/paksign/P1_S38_V4.npz` sha256 `84d16c1c1c735c716132ff8e094e5d6abc21350bb8d3e758e6a6df68838929b6`
- `data/landmarks/paksign/P1_S38_V5.npz` sha256 `9bdc333615b794422b5ec57b6c932cca9aa2b96309a92c1aaf9bdb3a23e14649`
- `data/landmarks/paksign/P1_S46_V1.npz` sha256 `d2944e73b2db8b5956adc0eaff2be52dd7bf165b9a79d2873b0e8febf69dc25d`
- `data/landmarks/paksign/P1_S46_V2.npz` sha256 `61acd41d77767dbb80545e599b3ab80839f6a68d318800c74dcdc7ffdd13c1a9`
- `data/landmarks/paksign/P1_S46_V3.npz` sha256 `2056c32ed3e8747bcfab86c0f11d5e0fbd034a3327857e5f599b37b731a7897e`
- `data/landmarks/paksign/P1_S46_V4.npz` sha256 `ac8c6d536a4ec39ff3e0ffd89c95977685976dc195601df48d10405b76187873`
- `data/landmarks/paksign/P1_S46_V5.npz` sha256 `89094dcb1f69d51433070f579e15efd939dc97af566e25465720071af66fc11f`
- `data/landmarks/paksign/P1_S49_V1.npz` sha256 `bdee6c5718a6ddcfda57652505fde77930099fd3bce26667ee14438953aca8af`
- `data/landmarks/paksign/P1_S49_V2.npz` sha256 `7b5a350de63e16bb321bdbffd84b36cb2b48d2738fd52903b284432a57a39c80`
- `data/landmarks/paksign/P1_S49_V3.npz` sha256 `cfcffdf05369b5f1d5b5446d91fc5ffb27319ddca9429006028f94ed03f3c39b`
- `data/landmarks/paksign/P1_S49_V4.npz` sha256 `0246feafefe9e6c233399a72a423b2ff67c3844925c26d5e02c14e39f559ab2e`
- `data/landmarks/paksign/P1_S49_V5.npz` sha256 `56ddbcbec2a2bd9b5c189c8a98e2cc5c76fa606d88020d443fb44ac198c78706`
- `data/landmarks/paksign/P1_S52_V1.npz` sha256 `f98808549d6c53d88bf8f93c331252d608f1b1282d4629d48b98cc1bd6373b83`
- `data/landmarks/paksign/P1_S52_V2.npz` sha256 `8449140bd0227ffb97785329df058e28a75cc96cc88f86424c6ae03b8410abdb`
- `data/landmarks/paksign/P1_S52_V3.npz` sha256 `68c393ad1cd146550f807ea4ef8cb7c429341e17ef5e2b053233b38f00c46837`
- `data/landmarks/paksign/P1_S52_V4.npz` sha256 `15e4d83ee388a9a1402778e1403ac9c0d093bfc5925e7eccaa409b2139d1ae0a`
- `data/landmarks/paksign/P1_S52_V5.npz` sha256 `e03d9e12b2bedc4459c5f03b51bd92f6958d84ca9cc555b4bba0342406649313`
- `data/landmarks/paksign/P1_S9_V1.npz` sha256 `56a124805cb78d3dc3d133c819386e52260d8b5442eca264e9232311e2fac86d`
- `data/landmarks/paksign/P1_S9_V2.npz` sha256 `1350173d0a599d8654d44b502e7c5dd3915a03969812a58135c0278fb15cdc93`
- `data/landmarks/paksign/P1_S9_V3.npz` sha256 `bf4102ab134301dcda47ec6fea231710a4fb121a4479379b29b4e7d5fb01779a`
- `data/landmarks/paksign/P1_S9_V4.npz` sha256 `5bb2ce26ceb85615383474e80c7060497daba79b3f75f608bcf967ceef196639`
- `data/landmarks/paksign/P1_S9_V5.npz` sha256 `a3d1cb91d22a0e1adf3569e9a60ce3dfe832d104259fe60b40e97d5aaf3ebad0`
- `data/landmarks/paksign/P2_S11_V1.npz` sha256 `a07216e944fe2e3607842ea05701a36173b1e6899aa67d8b23c599154a1313c3`
- `data/landmarks/paksign/P2_S11_V2.npz` sha256 `9080d6e55a11e894af6151693fd0583399a7a5d07fbeaa458f503c0388d831d3`
- `data/landmarks/paksign/P2_S11_V3.npz` sha256 `bf0fdc68c4caf5101813bbda8ade02707282f9dd7ba24f33ead76822dc8f2744`
- `data/landmarks/paksign/P2_S11_V4.npz` sha256 `e13ccee3db00aa616fc3c5812fd94ab3b017ddb7b4c09c694e472825b6b3a18b`
- `data/landmarks/paksign/P2_S11_V5.npz` sha256 `fa338784acf4a4e0f7ad414f1e1a3bc54502fc92504ffd79793fcf9c087b1356`
- `data/landmarks/paksign/P2_S19_V1.npz` sha256 `ed24736a49423234762e763f4f2fcb43bfd9844bb8488b5a677cd8aa2157d9ba`
- `data/landmarks/paksign/P2_S19_V2.npz` sha256 `799ead00ee9a6e7404dbc6d1f1c60d6cc54586b58ac9846116c119b4e1f419dc`
- `data/landmarks/paksign/P2_S19_V3.npz` sha256 `5207b6c49dcbcd8a6b2f0caf58b960fe03ec3e860574d36043c8647410fa17eb`
- `data/landmarks/paksign/P2_S19_V4.npz` sha256 `a771ec6d3a5fdd5f667a6152d70f80df55f3ee4baa1c3da8fe04f922bc440c0a`
- `data/landmarks/paksign/P2_S19_V5.npz` sha256 `7d40ff3da838101c900207e2deb4a70503ab5ca8df1f84713c33e9a797f82463`
- `data/landmarks/paksign/P2_S23_V1.npz` sha256 `1bf1a0da08797ca5a902b36f8bd03ff6f13cec8345b442e108e54fe77d16d655`
- `data/landmarks/paksign/P2_S23_V2.npz` sha256 `dc595d9cac8da78e646b0fc0ed7fdea743596a3838c9398bd8740c24f38e2dc4`
- `data/landmarks/paksign/P2_S23_V3.npz` sha256 `6d3f239fbf744a4bfa89acc13db39927bb4eebd010235a92eced40e2bad77537`
- `data/landmarks/paksign/P2_S23_V4.npz` sha256 `1514c1c25288d3fd0b6ef1620ce59180c2540fac777aa21ba7bb2b6440dc36b5`
- `data/landmarks/paksign/P2_S23_V5.npz` sha256 `e54d44fd1fff7227ea0ca9b77a84834cb9e11dc95fc0e5c4735aa7ff2fe3d9ab`
- `data/landmarks/paksign/P2_S24_V1.npz` sha256 `3bd6421e73e46b78790d328fae640ccb835c5bda5751851393ca2a714bbaae69`
- `data/landmarks/paksign/P2_S24_V2.npz` sha256 `3466e360a0e4da3d1a4d850398ee5f6ea57ad7e532f3c9d9f5f3f856cc797b2c`
- `data/landmarks/paksign/P2_S24_V3.npz` sha256 `8faf3c1b0cbb46ee383eb2ed105b5ecb4783e4512adcaab9ab052df9f3790b59`
- `data/landmarks/paksign/P2_S24_V4.npz` sha256 `31ff811133adc1d7ac98a10110f3fb836f32fb0ba48c8e0841670b455995d747`
- `data/landmarks/paksign/P2_S24_V5.npz` sha256 `1dfeddd326807749a8b22322fad41357f9b2a56b15fee685f1247923e796aba0`
- `data/landmarks/paksign/P2_S29_V1.npz` sha256 `d02bd5455a67cfc8c868ef5c7888b5342a50ffa29179780c1e2e971d26ed4040`
- `data/landmarks/paksign/P2_S29_V2.npz` sha256 `118ea14093eb2cea14fa45d0e7c433cf08d286374a8631a0a0124ecf7ec01c08`
- `data/landmarks/paksign/P2_S29_V3.npz` sha256 `e4707017db9e242624346f121e7e86c35297b3141f9f587ba4cadb0b1fbf80a7`
- `data/landmarks/paksign/P2_S29_V4.npz` sha256 `7ec2182a18160a58eda926f80bfd7857509e90b0d307fce421f799ca6f433b38`
- `data/landmarks/paksign/P2_S29_V5.npz` sha256 `25514a13d11bed09faf3fc09802d5cf29a557914683cb5b03255ca2a2af8c0ea`
- `data/landmarks/paksign/P2_S37_V1.npz` sha256 `503ddeb8ea4b9bf72586f8a8773ab8ba139c7738c727a2832de9d3f007ff5fdf`
- `data/landmarks/paksign/P2_S37_V2.npz` sha256 `53544b5065e7976a093c1d7347e8ac5e6b9d7a6e021fa63ac048bd55ec59c427`
- `data/landmarks/paksign/P2_S37_V3.npz` sha256 `e583a02d1ab04a4ad4da6d7e38f2818a6f70ca509f2204ed90473f3499514ef0`
- `data/landmarks/paksign/P2_S37_V4.npz` sha256 `86cfa1bab1e2f9064c921601a8e2d92def8a4ede7d9d9007fd9ea3ef7c7bff42`
- `data/landmarks/paksign/P2_S37_V5.npz` sha256 `3ca38043e67795fc27c5410b7a7584b13ae93c9517e02354aaabd0099e82360b`
- `data/landmarks/paksign/P2_S38_V1.npz` sha256 `7a019a9ae052bace3580c7836d7a664803cc16bdbb70830d6ddaaa1c3493af49`
- `data/landmarks/paksign/P2_S38_V2.npz` sha256 `c19c94f821018b150b48bdec6f6b4351633d41bebead36f43f3e6296e2a82c16`
- `data/landmarks/paksign/P2_S38_V3.npz` sha256 `df85b3e2f5868ab0a370568ff5bb9f4a71cf1eab899369f7728be542b02a2e6a`
- `data/landmarks/paksign/P2_S38_V4.npz` sha256 `6c5c8c357cb58aec880fddf09f4b47e84e83ae9ddabcc86de352185594d7e609`
- `data/landmarks/paksign/P2_S38_V5.npz` sha256 `fb96240431c68aed9fff2081bff67cb6e1a64178b34e1211ceed3521b334eb92`
- `data/landmarks/paksign/P2_S46_V1.npz` sha256 `068cd01acfccf12c94b412b785a6f48e1020c77bb9bc395182458e0460123934`
- `data/landmarks/paksign/P2_S46_V2.npz` sha256 `3a55081b4af8ddd10be82e1bb5c1665749c6f91556d452f1636d789b100aeac6`
- `data/landmarks/paksign/P2_S46_V3.npz` sha256 `e7547a14965dc755cc32dbf4e8b986cc6127adaae09b5808bdfed688f48cfeb2`
- `data/landmarks/paksign/P2_S46_V4.npz` sha256 `9607ff982624ab0647ded5b694f1eedfd7e4d9e28ea19b177b99c8054a27f4fb`
- `data/landmarks/paksign/P2_S46_V5.npz` sha256 `1f6c64dab59f578115351e10f23968667d08ff7df1d0e5440218db46824d2c1a`
- `data/landmarks/paksign/P2_S49_V1.npz` sha256 `bef4a70ee2718783cd4d4c54418b77441f0e754d639a8a6a28d9d39375e13f62`
- `data/landmarks/paksign/P2_S49_V2.npz` sha256 `78ba9bc22d93284ba038575c22f536747839c893c0f2c2628fdb4d9729e83eb4`
- `data/landmarks/paksign/P2_S49_V3.npz` sha256 `6876a92334007be592307dd947624555ceded1b94c124ab8c247bb27e6c4a124`
- `data/landmarks/paksign/P2_S49_V4.npz` sha256 `02ffe9c7489e2976f114eb0575c7967a1c565f8a38ef79d8b1c04d3a3c276b73`
- `data/landmarks/paksign/P2_S49_V5.npz` sha256 `b7426e8e3cf813b18a035931e0a29d076372afe203d8181dff2dee5d32e09074`
- `data/landmarks/paksign/P2_S52_V1.npz` sha256 `8370c18e1e698545d8aa77339f5622bc55d610c8d12c57aa2ded5630e8b7ee68`
- `data/landmarks/paksign/P2_S52_V2.npz` sha256 `23d51e846756db70dce249b23ea456bc32bb289cc04649f20de07c40dcb5f0e7`
- `data/landmarks/paksign/P2_S52_V3.npz` sha256 `2eee707de505d275864a883d2467f7deb4321651b2771e90b027dbd8dea72286`
- `data/landmarks/paksign/P2_S52_V4.npz` sha256 `9ed3eebbc9bedda82ff2d1a73c22070f61eb011061d2a2fec07a15c1cba76631`
- `data/landmarks/paksign/P2_S52_V5.npz` sha256 `550b6af05cc31a67d12be03651f16a592ac7f016da0d3aaed2ba5eda3a1bf08f`
- `data/landmarks/paksign/P2_S9_V1.npz` sha256 `759aa0258afea7d440dc7d61432ea544ad96dd60f84dd9dd08fef81521dc702e`
- `data/landmarks/paksign/P2_S9_V2.npz` sha256 `14d353fd32d75166d7419114c6a953497b95f1076821ea752a3772dc08ee2c44`
- `data/landmarks/paksign/P2_S9_V3.npz` sha256 `cf934eedc58b82f17b1178f696bd12a982562314307194ac20fb06c291500de8`
- `data/landmarks/paksign/P2_S9_V4.npz` sha256 `00755d89202964bb27721fa8ec18c0f9909d29185fa8f325bf6eeeebb8ecd3f0`
- `data/landmarks/paksign/P2_S9_V5.npz` sha256 `6254d74fa8e93de27695ea4b80bcf6bd70a2b0524e7fd1b11fac2b61b5cff6e2`
- `data/landmarks/paksign/P3_S11_V1.npz` sha256 `cfc38b8a608cf14e87b4e8a68bb87d676904c48eb06eb3b402ff1d8450d6ea3f`
- `data/landmarks/paksign/P3_S11_V2.npz` sha256 `bc4564259511fe6b0afc7bafd4099ba449a65ec8936bf9d13073406cb600c530`
- `data/landmarks/paksign/P3_S11_V3.npz` sha256 `5c93edd7b5f2ae108c94cff3833473d8d99d8df9d07a8306a15c44d1bb5107bd`
- `data/landmarks/paksign/P3_S11_V4.npz` sha256 `5ee37c434668d9733b6f81a733b4c12a6db883462760920cf137c552b10b750a`
- `data/landmarks/paksign/P3_S11_V5.npz` sha256 `f3031415325fee6fcbb98d68dccf5091ae2b106149d38a5ff71183254eed292f`
- `data/landmarks/paksign/P3_S19_V1.npz` sha256 `8bd2caf350cbda94165fdfafeeb52532ce6510b8ad945b6ef4abd350f470fa85`
- `data/landmarks/paksign/P3_S19_V2.npz` sha256 `517e0a8fc5970064b5ce062dbfcac09587a0fddae697972bc836f955d1296dd6`
- `data/landmarks/paksign/P3_S19_V3.npz` sha256 `d142781206b85ac7efb9f3d4c689427bbb01309d3d3192f4bf3c3d9e024a05f8`
- `data/landmarks/paksign/P3_S19_V4.npz` sha256 `950f9a672d898f8c5710dc4e8c1ccc98ff8d613791126bb6c0576aa5aa16b8bf`
- `data/landmarks/paksign/P3_S19_V5.npz` sha256 `4699b756743ccd9e72383b742f025be1f23518547b01627a7fbf8c851f826044`
- `data/landmarks/paksign/P3_S23_V1.npz` sha256 `7e372652c1a10bcc8fb1d8c89e7f145e86367bfd05dae0f48b62119dd87cacdc`
- `data/landmarks/paksign/P3_S23_V2.npz` sha256 `3664073aafe4fc28b48ca2d983476f8a7b0664b7c45da88533246951e9235549`
- `data/landmarks/paksign/P3_S23_V3.npz` sha256 `a1b84aa992910f3168502815e3313ac0e20698eba34679a798ce401eda0e21e6`
- `data/landmarks/paksign/P3_S23_V4.npz` sha256 `bae3da7e3331c3effe0c82eafa5e881d165a8dd6c3c06d10c31279a07440b6e5`
- `data/landmarks/paksign/P3_S23_V5.npz` sha256 `2df643dc9a67d1d6f5bc4ccaffa5fd9b9a46d48f1d998e4fc0970f7c46fc4f7e`
- `data/landmarks/paksign/P3_S24_V1.npz` sha256 `c8e0e2d3b1b6cca33cbf53cf4b32992d4c600dbf6de5c1fcfc4763ba208d5fcd`
- `data/landmarks/paksign/P3_S24_V2.npz` sha256 `61d72a58aaaed0a9a606d951d2782d2d202de619ce2b75f37b1dd49481ea76fb`
- `data/landmarks/paksign/P3_S24_V3.npz` sha256 `390e6568975f18045c82bd63d7a7b3a587ac231b67970162d1ddc91ef4aec5e2`
- `data/landmarks/paksign/P3_S24_V4.npz` sha256 `42a0bfb4e75ac0f81704e349e81cf44862570eaffbd1c8d921107c1d7620c76b`
- `data/landmarks/paksign/P3_S24_V5.npz` sha256 `52b00c94e20cd2a0c283c2a7da852e2d7e05222aee4aa8009ee3bee1131c3ed6`
- `data/landmarks/paksign/P3_S29_V1.npz` sha256 `4814e3d51854816b77753534b22bfa20d4afd4dfadadfd211cd001e91b3c225e`
- `data/landmarks/paksign/P3_S29_V2.npz` sha256 `9bca6fdff9dc9361cdd4ec37741037a2ab9886d3a4ddd8c327fb330de4747e7e`
- `data/landmarks/paksign/P3_S29_V3.npz` sha256 `03b63f00ed5d654c39e417e9cd7f0f3e61df1b270e72283d126b20c3a225e56e`
- `data/landmarks/paksign/P3_S29_V4.npz` sha256 `775ce350edec2dd54ae78b26d79a39ccd63dcf96f0492dde2a078b0d08ed4e6e`
- `data/landmarks/paksign/P3_S29_V5.npz` sha256 `0b0e90d4287931a08f378a48cecaef24441176a1ff7e9d7b185084aa2569498e`
- `data/landmarks/paksign/P3_S37_V1.npz` sha256 `1f8892557beee692829bcafb68912a60b98c3e60b0eadfe8877d958e9a595ef4`
- `data/landmarks/paksign/P3_S37_V2.npz` sha256 `a338cf1055717a0500685c410ddb70e09862b07f28525d20d997e755fb68281f`
- `data/landmarks/paksign/P3_S37_V3.npz` sha256 `6d463540fa5895113df2f4a54abb55e93bf44d3f77e62225f11ff21db3ca2b04`
- `data/landmarks/paksign/P3_S37_V4.npz` sha256 `67efb9b379388c75788303eddc71f977b604167aea4d49a31a35d4bb316125d1`
- `data/landmarks/paksign/P3_S37_V5.npz` sha256 `bcf0bb7838213928830d79c84f10911a3ad7fc27c814f6dd015792afb9d1b4dd`
- `data/landmarks/paksign/P3_S38_V1.npz` sha256 `b176d87083eafd71a87d5d02e3d605461a5e4649593cdb27f4b51017d64bc66f`
- `data/landmarks/paksign/P3_S38_V2.npz` sha256 `4ecb7bee4df49614762ab327c110870be18e41089a9be6ef6a02ebebaf082f13`
- `data/landmarks/paksign/P3_S38_V3.npz` sha256 `cecd206984758cabfa67a6de6c18bfc1fcf7557d5f9668c4d8f5c5e6b8ef51a7`
- `data/landmarks/paksign/P3_S38_V4.npz` sha256 `47573a1690e6d19635f5f2fa5fd92dde1e093cd94ab4f4574da9e013b6d7512d`
- `data/landmarks/paksign/P3_S38_V5.npz` sha256 `043a496e626addcd17dfea4edb2680a51f4f081f70f35aab4844fb48d6087a20`
- `data/landmarks/paksign/P3_S46_V1.npz` sha256 `f93e192cc951ce648bce801c224c5090cf14449eeb88a4f57f78b783035773fc`
- `data/landmarks/paksign/P3_S46_V2.npz` sha256 `5af03f425625c900adf85c50bb28ba7870fd0a2a3449a359a2bce0eba5532b5a`
- `data/landmarks/paksign/P3_S46_V3.npz` sha256 `7f0d711997cdbb25a68ce0a3e1d76230ca2ec21e2048b49ff5f2ad51ffaeab29`
- `data/landmarks/paksign/P3_S46_V4.npz` sha256 `2d3be8fa99baceffbda0069eb71881132b066097dfbfcd18f0ab33459be1288a`
- `data/landmarks/paksign/P3_S46_V5.npz` sha256 `63043db5e91c756651bc79f50a731381a79593c55e8a141e6dac5372cc4e95fd`
- `data/landmarks/paksign/P3_S49_V1.npz` sha256 `34772625fd058941c045b8e581b0d643d6ceab662f09e0f9a36a9eb0e45db899`
- `data/landmarks/paksign/P3_S49_V2.npz` sha256 `ba5ac9782157fa74d75e184d6e8aedc924bbe2d1915ce9b7ed3dd11ee1ea9bc3`
- `data/landmarks/paksign/P3_S49_V3.npz` sha256 `17389d83029ae2f796164e8507ed35b3243a924859b53e5f9829aab0655aad74`
- `data/landmarks/paksign/P3_S49_V4.npz` sha256 `b7975b09f64c983ee8d8380c937341a7c56d246db64f464553579e6a2bcd06ba`
- `data/landmarks/paksign/P3_S49_V5.npz` sha256 `96747cc809f2b4c508ac8a3d71df16dbd2c8615413fe673e374664c0ed71a94c`
- `data/landmarks/paksign/P3_S52_V1.npz` sha256 `5612971171631fc0bb7fbb179e63bf42bc72a1f619a54460703a8839a2d49a5f`
- `data/landmarks/paksign/P3_S52_V2.npz` sha256 `7d83cba57e9c3af968e2d5a3b0d82f216595c8eefb7e1bae002569f9d30924f0`
- `data/landmarks/paksign/P3_S52_V3.npz` sha256 `f41e992313cb8b73ae9701afeb378ba42dd0f2d3d832087607cd2e3773af3b06`
- `data/landmarks/paksign/P3_S52_V4.npz` sha256 `25cd2e80ac66e0e90eeb3facf4ff77757ac11c735cbde258171c501653703650`
- `data/landmarks/paksign/P3_S52_V5.npz` sha256 `72117b2b06987ab50480293e613c3265c70333a1f8463a68388220ae2992fe44`
- `data/landmarks/paksign/P3_S9_V1.npz` sha256 `9754e413fd71afdf1f66decdc931c307127833364280af3f89305dc90978ad9e`
- `data/landmarks/paksign/P3_S9_V2.npz` sha256 `624fdc2028a033fc638dd7eabf5ea7bee4be9198b34d2fe56c7077daf7434c66`
- `data/landmarks/paksign/P3_S9_V3.npz` sha256 `5576ec2faf6eae5b9a30731336e132e89c43ad6874c66c49b3487ae377aeec91`
- `data/landmarks/paksign/P3_S9_V4.npz` sha256 `85582d0e32f11455442786efd68d9e6a749bae04b9f26f0961fead417469653d`
- `data/landmarks/paksign/P3_S9_V5.npz` sha256 `768f1aad4898531969aeea18e841bab8177526e8b867cd811b5080fb92a43444`
- `data/landmarks/paksign/P4_S11_V1.npz` sha256 `68447a1c3979d6c4d5304de53c4be52e21c41dc2184ff87f3a8e6bf4c728ed15`
- `data/landmarks/paksign/P4_S11_V2.npz` sha256 `5551474d741afabcc861c1f85bed0cc8df08355fcf3625d9a4a4375a784dc3b9`
- `data/landmarks/paksign/P4_S11_V3.npz` sha256 `6fddc622028ab0273d1bbb53aef999f3b54d9b0608a24184016729d245407cd3`
- `data/landmarks/paksign/P4_S11_V4.npz` sha256 `466320482d2382d4ff5605e08c35b4aa60d3338e755475dd5f8aac66e8946539`
- `data/landmarks/paksign/P4_S11_V5.npz` sha256 `c591fefd803daa2f164a21cf74deb99c5137229f0477d2b9dccf630a23baf74f`
- `data/landmarks/paksign/P4_S19_V1.npz` sha256 `ed20824fc825fdb6c39c4a7a2f379c9f8b613c45accb0eb904124c5881f48f4d`
- `data/landmarks/paksign/P4_S19_V2.npz` sha256 `65d33431db2a0ade65b6889697dc1e58b303a58a1f4a12d4f1fca98e5c210058`
- `data/landmarks/paksign/P4_S19_V3.npz` sha256 `497c1bc50f4cc76625216831be50e7a87596e3e3066eaec0446247d38716391e`
- `data/landmarks/paksign/P4_S23_V1.npz` sha256 `ab2146c8b5ca9d365e608e4505d5ce32be0f8db90ba5294be0fb59334625b6ea`
- `data/landmarks/paksign/P4_S23_V2.npz` sha256 `1f240fee249ea68ba3fc9843315468f855e6eab7a9097a25f0afbb9516f7997b`
- `data/landmarks/paksign/P4_S23_V3.npz` sha256 `1e1ea075bae7da9d3d57450fb2526d6b0da869643cdbe057d9e0d76f3ed9a854`
- `data/landmarks/paksign/P4_S23_V4.npz` sha256 `082b221e4a90c23a80243bd130f742e44f3b45697db3d14d2afe0dbd647312d3`
- `data/landmarks/paksign/P4_S23_V5.npz` sha256 `4e9556e0f8b2ddecd870f3dd61d472b89229efe18decb4598f7bdb97419f036d`
- `data/landmarks/paksign/P4_S24_V1.npz` sha256 `c4d5bdaea82f6537d2f6a688640881964a1b6bd3b0304472071e0d50df2df0d0`
- `data/landmarks/paksign/P4_S24_V2.npz` sha256 `98382e7594a19f33cd33929a088b29820cdacd835a23eacd62b76581e0c602da`
- `data/landmarks/paksign/P4_S24_V3.npz` sha256 `73ce4de99c21a77d48b8d16335b92a17661c3013f42e6c70c7a859f96a7de21b`
- `data/landmarks/paksign/P4_S24_V4.npz` sha256 `4b7722a60b93cfdcc2f7bc1cef8c093d9e28538b9244077b2e91e552b64be682`
- `data/landmarks/paksign/P4_S24_V5.npz` sha256 `830f92602f94235607ac976e5bfb940e88f1d381bffd3853cf74a1b63e88980e`
- `data/landmarks/paksign/P4_S29_V1.npz` sha256 `8c8ae13a47107892dcd958c2656d28d66bb90afe4ec5cdace039685d8b6a4323`
- `data/landmarks/paksign/P4_S29_V2.npz` sha256 `c53c4f94944f5310f64828436ac07bebab229feefa3be1f31df13bd5a62fe759`
- `data/landmarks/paksign/P4_S29_V3.npz` sha256 `6f5b1a59e515dea8da3001b94f003949e992c8e77df37aa199b5db6ca14da815`
- `data/landmarks/paksign/P4_S29_V4.npz` sha256 `f47f942c1143c6f1c9e9b8714350883d50502b0b1463678abcf5c58b65a0ab7b`
- `data/landmarks/paksign/P4_S29_V5.npz` sha256 `ec4c40556dc9016347eb830439bfe21985f1afd9d147bb5707a6ff3e87d94494`
- `data/landmarks/paksign/P4_S37_V1.npz` sha256 `cb6cb2d519770c711bbe71b32b35f6a1e4bf696fdb0b57e52781f344346dcd4f`
- `data/landmarks/paksign/P4_S37_V2.npz` sha256 `1225f7edfb60418548c011b648251f0271eaa85a368e0ca06be840ec658206db`
- `data/landmarks/paksign/P4_S37_V3.npz` sha256 `1215b8f0c6d68d0db9306747d49dd7e0b857a579aca6b51fdb5b60c7f3edb70f`
- `data/landmarks/paksign/P4_S37_V4.npz` sha256 `97254bc735d6406dad1588461227eb0ab1eebf4d85cb017c41331cf161ce9139`
- `data/landmarks/paksign/P4_S37_V5.npz` sha256 `b2405af76e0792701fd858aa46525f87a9ba73b0766f830627814c43d4f90516`
- `data/landmarks/paksign/P4_S38_V1.npz` sha256 `65d7cf2d9d92bb3e9b71ba8a19bb357fc6d4bc67577e929b6c22759119d60a80`
- `data/landmarks/paksign/P4_S38_V2.npz` sha256 `c682f82b65446638a8ffea747d66c612599d7bf2bf7bcd0f426bc1af9f72a2de`
- `data/landmarks/paksign/P4_S38_V3.npz` sha256 `7ead75a41416106a875b23489f23b45358d6a5a25f36e9fe9280b0225b5b554b`
- `data/landmarks/paksign/P4_S38_V4.npz` sha256 `3abd056e954417cedd7fe7187256325b33c2edceac8dfa6cb73d2fec1983d80b`
- `data/landmarks/paksign/P4_S38_V5.npz` sha256 `7e70a4d0c889bb02151c9a5ffcab9c6782199fabeab28d8152c4ff79dd8d87ad`
- `data/landmarks/paksign/P4_S46_V1.npz` sha256 `9f86fc6361e63fd8a846f403983ec6f8c39a8cad874c803eaa9997c38a655309`
- `data/landmarks/paksign/P4_S46_V2.npz` sha256 `ce38cec7fa15619ab93e8a909fc0d714fc045199dbac0bedf7346851f8c318ba`
- `data/landmarks/paksign/P4_S46_V3.npz` sha256 `9860cac9806fd6cef8d241a59c6e73c59539f47362b4cb7b0971982a5a8c2b8f`
- `data/landmarks/paksign/P4_S46_V4.npz` sha256 `8b37f69b1107c5754e40db2609b19256e2b89091c2c6890e19084e197fd5b5e4`
- `data/landmarks/paksign/P4_S46_V5.npz` sha256 `6f5e3bcd2882e6c83eba6c8be9a867debe8c7cbc982524affc8f2fec010e7ac0`
- `data/landmarks/paksign/P4_S49_V1.npz` sha256 `0fdf2405c25d5b520a11ac6c106d1506d5a852b11248b4572c4459319adad3eb`
- `data/landmarks/paksign/P4_S49_V2.npz` sha256 `6663c24a9f8d32e7f016b48443fd1155ad1747afa88fc2133fd46d25ee1fd941`
- `data/landmarks/paksign/P4_S49_V3.npz` sha256 `fd122b1cbe19847b783c8cc1703c6ca15f0578c5512a0e51cb7fb2cffd2f795e`
- `data/landmarks/paksign/P4_S49_V4.npz` sha256 `54a05340fe8e0cc1109434d09294bcc8f801195079d7471015971af016c7e6d7`
- `data/landmarks/paksign/P4_S49_V5.npz` sha256 `3a24f616e684f551bc51fdfd2a02927d29f7b0d6ae49e24d359260e2b2c3df08`
- `data/landmarks/paksign/P4_S52_V1.npz` sha256 `5dd4be33fb50c5eb3a679ebeba768f483a04176242f9d985186732ab6063b77c`
- `data/landmarks/paksign/P4_S52_V2.npz` sha256 `08410fa3e13c804abc1e3dc609655858d49b867698ccdf2e0c96dd484b7a99ef`
- `data/landmarks/paksign/P4_S52_V3.npz` sha256 `962a58ff9f7c8953cf0372c312921850f097963fa8f4db1a55b15906151425d5`
- `data/landmarks/paksign/P4_S52_V4.npz` sha256 `926afaeb5661ce427b36db9667a847af3d17cddd18ab08cb9584e837d05638f3`
- `data/landmarks/paksign/P4_S52_V5.npz` sha256 `d2f0b2cf3fc00f270d9c9f84348e917380337dfb69e729dc98c85a5c5fdbddf2`
- `data/landmarks/paksign/P4_S9_V1.npz` sha256 `70a4a757f5e2f18035d5cc4f5f9de522aa583b0c4ee2b72ab59522bc0b9fc283`
- `data/landmarks/paksign/P4_S9_V2.npz` sha256 `fd7bdb76587249e7bb3ef7c6d03220d186370acaba0f11b82eb660b86258d6ca`
- `data/landmarks/paksign/P4_S9_V3.npz` sha256 `cd3a278ce1ce0aad426ec59e1eddd2f238749b32f58b3afc92c350bae58d686a`
- `data/landmarks/paksign/P4_S9_V4.npz` sha256 `9dbacee47b0585fb803225757f24661e3218c47b6022935ad9a3c68a4e4e41f3`
- `data/landmarks/paksign/P4_S9_V5.npz` sha256 `3541ec794c8bd5fb5b150db840ab98a84d9bad84ad51e4e6d0ec26df7cea7941`
- `data/landmarks/paksign/P5_S11_V1.npz` sha256 `1f7e3c32654820c1ede3f9d5b6427fd65e81557becc119e9aa5f6e50cdd569e7`
- `data/landmarks/paksign/P5_S11_V2.npz` sha256 `6f0772ad6f014b80653f403ae6e69ad7930fb7940a2e91a81642bada616e1883`
- `data/landmarks/paksign/P5_S11_V3.npz` sha256 `b018b601fd4b6e07e3c8c0ad9ed340d7a32a8332665c1baf21bebb21613e3d75`
- `data/landmarks/paksign/P5_S11_V4.npz` sha256 `59c6fd2782094ffd89c240212d33b000a4733ee38b592dc522bce0bbb812b6f7`
- `data/landmarks/paksign/P5_S11_V5.npz` sha256 `f0b5abe013a01024013a699b137b1d9b4561659cba47c28a7cc3a81f30cc7227`
- `data/landmarks/paksign/P5_S19_V1.npz` sha256 `80f9d9f45ea30552b58da76e3beb524705793bc11ffb76e6bff7b2f769f9d398`
- `data/landmarks/paksign/P5_S19_V2.npz` sha256 `3e09503a5bf88b5958f2da085e3392d6abb6884bfdb126cbf2ce93a637a82ea4`
- `data/landmarks/paksign/P5_S19_V3.npz` sha256 `fec846fbf6df7bcc6abfcac222c5502e48f1cefc706f318c6576aab2df633594`
- `data/landmarks/paksign/P5_S19_V4.npz` sha256 `4e583e282c6db0e4ef95017f4ca617de286c521d1ceb1fe62cf0dbec6d4039a4`
- `data/landmarks/paksign/P5_S19_V5.npz` sha256 `517ae7b2bcde180f9d050371a2622d9a85c8ceec3b6385edbb509a755171a765`
- `data/landmarks/paksign/P5_S23_V1.npz` sha256 `cbb09fd398c6a937760496a747ab2eefdd65c2f23c5c0c6972cdb1364a2fa84e`
- `data/landmarks/paksign/P5_S23_V2.npz` sha256 `0cff5a0c1f556a23e10f69bbca3f11933e6e693adac06010a5e4f84e41213cce`
- `data/landmarks/paksign/P5_S23_V3.npz` sha256 `9ac0f5fc4be5ff648a14158cd57fae82eea2fbb5b0ff70de771f94f0865db66c`
- `data/landmarks/paksign/P5_S23_V4.npz` sha256 `4ec4153dacc753663a5359b049d4014e40489a9414b99097c46fd43e97547c19`
- `data/landmarks/paksign/P5_S23_V5.npz` sha256 `e671711e0c422e8d6717a2f787d462950b3966a6404258ce1cf276af848bc0a6`
- `data/landmarks/paksign/P5_S24_V1.npz` sha256 `c6ab7ed64f4e8838bf6c3db5663fa02d7fbfabd803108d8afbd73d6ce478bb28`
- `data/landmarks/paksign/P5_S24_V2.npz` sha256 `9b7910de51e75c240ce4ce26b5a4908805181ac05f5c162baee05a3f73859547`
- `data/landmarks/paksign/P5_S24_V3.npz` sha256 `d8b779db27a7cd9963ca73277fa295862496adb2df91eca2266ac189d14eba48`
- `data/landmarks/paksign/P5_S24_V4.npz` sha256 `d6694ced463dda6a7deded94463e9360b154c53b73a047278e6173b15846e864`
- `data/landmarks/paksign/P5_S24_V5.npz` sha256 `1602f068597e285c594df2050e44b24a546672bb982deebf4bb21d515b6ca583`
- `data/landmarks/paksign/P5_S29_V1.npz` sha256 `2d87d02118369283d31e510fea1fcf22ba71909f2899bd96c10cd5f3c12e2237`
- `data/landmarks/paksign/P5_S29_V2.npz` sha256 `8e829f81aac8730e52a9d5a0b671285f525818e23444819f3b631f9b82c5205a`
- `data/landmarks/paksign/P5_S29_V3.npz` sha256 `f44cf7a3cfb24f7a474660e28d6df47520cd8de4899f1e6e17a6c46155f85db3`
- `data/landmarks/paksign/P5_S29_V4.npz` sha256 `63873ea35be55da542a7694f76dcfbe436c7ecfced0a89ef10f616ca567d95b0`
- `data/landmarks/paksign/P5_S29_V5.npz` sha256 `2601c6a553d8f1be6cf01e3fdc9bf8af2b5ce284dff4f8b8bb1dcd60ee80fa2d`
- `data/landmarks/paksign/P5_S37_V1.npz` sha256 `60d1f24ab5e4601672f41600165085272a772c7af6c9a28ad2b62b9782036a2a`
- `data/landmarks/paksign/P5_S37_V2.npz` sha256 `ee257e0c1c96de916b38c81dc2179401070e3865f0d17780ff6aad0c1be679e5`
- `data/landmarks/paksign/P5_S37_V3.npz` sha256 `d67300a762858e28d7c8fa8759e2ec3651e7c61a09463e1ca53db02450c7825b`
- `data/landmarks/paksign/P5_S37_V4.npz` sha256 `756f7564f484eb06cb3e52489bb41ad64e204627d4608ab7501c6cb0272b6650`
- `data/landmarks/paksign/P5_S37_V5.npz` sha256 `2d9a1ac9e6894d36ef8b8a1536ab8b59b81a84b0a1ea670a84bf95e241dd8c5f`
- `data/landmarks/paksign/P5_S38_V1.npz` sha256 `0d9d4ea159a1bfd761947cefdaf25a8328e6e1c2a01a050ae7011a1b6d583fd3`
- `data/landmarks/paksign/P5_S38_V2.npz` sha256 `fc37485e4fe456d9ff79fe8f9ea75dc750579c151086cc30ac1123f828aca836`
- `data/landmarks/paksign/P5_S38_V3.npz` sha256 `62efe510f4c4b7ffb86afe953e90a9dee311c667976c2cf2fe48354d0ab398c4`
- `data/landmarks/paksign/P5_S38_V4.npz` sha256 `150c40b2a2413693bbfbeef706377b3da98ea8ddbd1002427d176527a5ef2aad`
- `data/landmarks/paksign/P5_S38_V5.npz` sha256 `4d381584193cd76b9a1c21b2554e0b44a81ffe2fbada18b0bab55151ff62da89`
- `data/landmarks/paksign/P5_S46_V1.npz` sha256 `86af07fbf6aabb5e85bc3db7153ed68a5d15fd3ac5785313bd734d4112d6bd9b`
- `data/landmarks/paksign/P5_S46_V2.npz` sha256 `a5a8d9b6d99b39b1169ffa18fc45b05bf192c237b8af9f2320cd75cd66a0c595`
- `data/landmarks/paksign/P5_S46_V3.npz` sha256 `b73f8b77df099ac6afe0368664870cbcb33ae5b3458c837fa88bd96ff82cbba0`
- `data/landmarks/paksign/P5_S46_V4.npz` sha256 `aae9ac9bbecb71cf00fc36936247c9a970fba6fbf389f2d28c1f52aba51cbe89`
- `data/landmarks/paksign/P5_S46_V5.npz` sha256 `cef78d3a183125809fbf3ddeddd700d77d845673d74c051b2093ed9d4d85d16c`
- `data/landmarks/paksign/P5_S49_V1.npz` sha256 `783bb447ae935392d4b59adcefa46dfbd69a732d7cccfc27fb2c4dc821df0cce`
- `data/landmarks/paksign/P5_S49_V2.npz` sha256 `b53035e29919ed0b271742d6ffe0ba791d31f31bf9c36e4067e7bc0adca3f822`
- `data/landmarks/paksign/P5_S49_V3.npz` sha256 `699542f15cc853e1662c95fc96762d18cc863346e70289f87776514d3af9d3be`
- `data/landmarks/paksign/P5_S49_V4.npz` sha256 `3d123f7ab1a8a9583aad876109c942cc512ccc78841ffc8b386a62c24c4bbb60`
- `data/landmarks/paksign/P5_S49_V5.npz` sha256 `34c47269b04ff565a976492c46d6168cd6e45652d91c36e4224ffc0179c69b08`
- `data/landmarks/paksign/P5_S52_V1.npz` sha256 `6b1bc609d7c2a46074cc4d204e645ce71421cb5a85b3045d7bd55da350692fc5`
- `data/landmarks/paksign/P5_S52_V2.npz` sha256 `30fc2a2c81db606c6441ebda51c75363d927896ba3b58cc886532563db9bb104`
- `data/landmarks/paksign/P5_S52_V3.npz` sha256 `50d845bca3aba57c99c6a76d7b3ad354601b1a34c2afa3f6dcf3ea48ec8c3349`
- `data/landmarks/paksign/P5_S52_V4.npz` sha256 `fdfb29b93a9ae935400d7a1604fe3b88e6249e4344a94482303ce087a8939cce`
- `data/landmarks/paksign/P5_S52_V5.npz` sha256 `580fd0ec58445a3ebebb23af188cf0770a553356c28f75ae5da67e66e086c62d`
- `data/landmarks/paksign/P5_S9_V1.npz` sha256 `cc3cc1c8030efc6bd51eb3437f97db795b6e35ddcb313b4f4d6f446ecc0e11ad`
- `data/landmarks/paksign/P5_S9_V2.npz` sha256 `f5d1fcaecf2684cbcb2a267d1c4bdccb6e1f86cf6314764a846c18be23f16636`
- `data/landmarks/paksign/P5_S9_V3.npz` sha256 `49fede9fa3d1dd2f1e3887c32335bf0a29d7ab88275f1d6f950828da2aaa0502`
- `data/landmarks/paksign/P5_S9_V4.npz` sha256 `c9bc902bc4547007280e9108580d20f4ea006b2ef56cb573a17b119b788653ec`
- `data/landmarks/paksign/P5_S9_V5.npz` sha256 `7d376eb3f6afc62c039fb3a2c2210083ff4815d82c68692b1053fc55c40b837b`
