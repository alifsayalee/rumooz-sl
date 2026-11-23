# HFAD replication signers 2 to 12: held-out test signers and the "how many signers" question (DRAFT v1, 23 Nov 2026)

**Status: DRAFT v1, NOT FROZEN.** Written on 23 Nov 2026, before any replication signer other than person205 exists
on this machine (only person205 has been downloaded; VERIFIED 23 Nov: the only archive folder under
`data/external/hfad_replications/` is `person205_front_raw/`). Nothing in this plan has been run. Items marked **DECISION NEEDED** are open choices for the
architect (Ali); each has a recommendation. The plan is frozen by an Addendum (as in `HFAD_REP_PLAN.md`) before the
first scored look.

**One part must be fixed even before the freeze:** the role rule of §3 (salt and threshold). It must be committed to
git before the name of the next archive is seen, so that nobody can choose it after knowing the person codes.
**DECISION NEEDED (D1):** commit this draft (or at least §3) now. Recommendation: yes, today.

Sources are named after each number: `REP.md`, `FINDINGS_REP.md` and `rep_results.json` are in
`results/analysis_hfad_rep/`; "the person205 plan" is `docs/ml/HFAD_REP_PLAN.md`; "log §N" is the project log
(`Claude Notes/memory.md`).

## 1. Background: what person205 taught us

- **The data.** The maintainer of sign-language-datasets has 12 people each re-performing the same 788-sign HFAD
  dictionary; the v0.0.4 release notes say "788 * 12 * 4 = 37,824" (log §34e), i.e. 4 camera angles. He extracts
  them for us one person at a time with the MediaPipe Tasks HolisticLandmarker (model 1.2.3) and shares points only
  (log §31). We have person205, front angle (log §33). On 23 Nov we asked for the front angle of the other people
  first (log §31b, §34). Order and dates of arrival are unknown. The mid-defence is in mid-December 2026 (Ali, log
  §33; exact day NOT VERIFIED).
- **person205 as a test signer** (current model, never trained on him): top-1 36.8%, top-5 54.5%, RR 0.458 on 100
  words (`REP.md`, Q2).
- **person205 as a training signer:** adding his 100 clips gave RR +0.0254 on the two counted test sets against a
  threshold of 0.0557: **UNCLEAR** (`REP.md`, Q3). Hassan +0.0526 (positive in all 6 seeds), PakSign −0.0019
  (`rep_results.json`, `q3_contrast`). By the frozen role rule he **stays a TEST signer** (`REP.md`, role decision).
- **HFAD-old never counts.** When person205 joined training, HFAD-old went from 46.7% to 78.0% top-1 (`dup` → `rep`,
  `REP.md` levels; `FINDINGS_REP.md`), RR +0.3106 (`rep_results.json`, `q3_hfad`). He re-performs the HFAD dictionary,
  so his clips teach HFAD's own sign forms. Every replication signer re-performs the same dictionary, so this holds
  for all of them.
- **The extractor.** On the same videos the Tasks extractor costs RR −0.0152 against our legacy Holistic (threshold
  0.0131): "the Tasks extractor costs accuracy" (`REP.md`, Q1). Training the dictionary clips on Tasks points gave no
  clear help on Tasks test sets (+0.0050) and no clear cost on the old ones (+0.0053) (`REP.md`, Q4).
- **The packaging slip.** Run 1 of the person205 grid (3.63 h) could not be scored because one config file went into
  the code bundle with LF instead of CRLF line endings, which changed the recorded `data_hash` (log §34d; person205
  plan Addendum 2). A new check, `scripts/kaggle_preflight.py`, now catches this before upload (§11).
- **The person205 plan already said** (its §6): "When more replication signers arrive (3 or more), the training
  question is asked again with whole signers held out; that design, not this one, decides the recipe for the full
  set." This is that design.

## 2. Questions

Why this differs from person205: with one new person we could only ask "does one more person help?", and the answer
was too small to see. With several new people we can do two new things:
(a) **hold whole people out as TEST signers** of the same 100 words, a real unseen-signer PSL test with several
people instead of single-person sets (today: HFAD-old 100 clips, Hassan 41, person205 100, PakSign 273 clips of 11
words by 5 people; `REP.md`), and
(b) **ask whether training on k new people helps unseen people**, at k = 1, 2, 4, ... up to all TRAIN signers in.

- **R1 (Stage 1, descriptive). The current model on held-out signers.** Levels (top-1, top-5, RR) of the `ctrl`
  runs (never trained on any replication signer) on every held-out replication signer, with a crossed (words ×
  signers) interval. No rule. This is the honest "new signer" number for the report.
- **R2 (primary; decides the product recipe). Do K replication signers in training help INDEPENDENT unseen people?**
  d = `rep_K` − `dup_K` on Hassan and PakSign (people who share nothing with the replication studio), K = all TRAIN
  signers in at that look.
- **R3 (primary; the clean "more people" question). Do more DIFFERENT people help, at the same number of clips?**
  d = `rep_K` − `one_K` on the held-out replication signers. `one_K` trains on ONE replication signer's clips repeated
  K times: the same studio, extractor, HFAD sign forms and clip count, but one person instead of K. Only the number of
  people differs.
- **R4 (secondary). The practical total on held-out replication signers.** d = `rep_K` − `dup_K` on the held-out
  replication signers. **Expected to be HELPED almost surely and NOT a generalisation result:** the held-out signers
  share the studio, framing, extractor and HFAD sign forms with the training signers. Proxy: one replication signer
  moved HFAD-old by RR +0.31 with SE 0.037 (`rep_results.json`, `q3_hfad`). Reported, labelled "same lab, same
  dictionary"; it takes no part in the role rule.
- **R5 (dose-response, descriptive with one reading fixed now).** d(k) = `rep_k` − `dup_k` for each k on the R2 and
  R4 summaries, as a table and a plot.

"Test first, then training" holds by construction: R1 uses only `ctrl` runs; every run of a look is in one fixed grid.

## 3. Who is TEST and who is TRAIN (fixed now, before any new archive is seen)

**Rule.** For a person code c exactly as written in the archive name (for example `person205`):

    u(c) = int(sha256("rumooz-hfad-rep12-roles-v1|" + c).hexdigest()[:13], 16) / 16**13
    TEST if u(c) < 0.40, otherwise TRAIN.

    .venv\Scripts\python -I -c "import hashlib,sys; c=sys.argv[1]; u=int(hashlib.sha256(f'rumooz-hfad-rep12-roles-v1|{c}'.encode()).hexdigest()[:13],16)/16**13; print(c, round(u,4), 'TEST' if u<0.40 else 'TRAIN')" person2NN

- **Why it cannot be gamed:** the salt string and the threshold are written here before any other code is known;
  u depends only on the code, not on the data, the arrival order or any score. The role is computed and written down
  (project log and `configs/rep12_roles.csv`, a new file) from the archive NAME, before the archive is downloaded
  or opened (runbook step 1). The salt was chosen once; no other salt was tried.
- **Same person, one role.** All angles of one person get that person's role, forever: a TEST person's other angles
  are never trained on, in this plan or later.
- **Identity groups (rule fixed now).** If Stage 0 (§9) finds two codes are the same person, or "cannot tell", both
  take the role of the code with the smaller u, and as TEST they count as one person (their clips are averaged per
  word). Same person as Hassan: never in training; as TEST, not counted (a second recording of Hassan). Same person as
  a dictionary signer: as TEST, descriptive only (not unseen); as TRAIN, allowed. Same person as HFAD-old's signer:
  allowed in either role; as TEST, HFAD-old and he are reported as one person (HFAD-old never counts anyway).
- **Minimum split (deterministic fallback, used at Look 2 only).** If, when all sets are in, the rule has left fewer
  than 2 TRAIN signers or no new TEST signer among those that passed intake, the signer whose u is nearest 0.40 on the
  larger side switches role, one at a time, until both minimums hold. The switch depends only on u, never on data or
  scores, and happens before any score of that look. At Look 1 there is no switching: the look waits (§8). With
  threshold 0.40 and 11 new people, the chance that none is TEST is 0.6^11 = 0.4%, and that fewer than 4 are TRAIN is
  about 3% (binomial arithmetic, Claude, 23 Nov).
- **DECISION NEEDED (D2): the TEST share.** Recommendation 0.40 (expected 4.4 TEST and 6.6 TRAIN of 11 new people,
  plus person205 as TEST: about 5 held-out people and a dose up to k = 4 to 8). Alternatives: 0.33 (more dose, weaker
  R1 / R3), 0.50.

**person205 (said openly).** His results are already seen: his `ctrl`, `dup`, `pair` and `pair_t` levels on `p205`
(`REP.md`), and the effect of adding him to training on Hassan, PakSign and HFAD-old (`REP.md`, Q3, Q5). The frozen
role rule kept him a TEST signer (`REP.md`). Under the hash rule above he would be TRAIN (u = 0.5292, computed
23 Nov; disclosed so that it is not discovered later). Options:
- (A) **TEST, counted in R3 / R4 contrasts** (not in R1 levels as a fresh number). No contrast of this plan has been
  seen on him; only his `ctrl` / `dup` levels are known, and contrasts do not depend on a known level. Keeps the
  frozen decision of the person205 plan.
- (B) TEST, descriptive only. Cleanest, loses one of about 5 held-out people.
- (C) TRAIN. Rejected: with seeds and lists as before, `rep_1` with him would reproduce the old `rep` arm, whose
  Hassan / PakSign result is known (RR +0.0254); and it reverses a frozen decision because of a later rule.
- **DECISION NEEDED (D3).** Recommendation (A): person205 overrides the hash rule and is TEST, by the person205 plan's
  frozen role decision, not by anything seen in this plan. His R1 level is shown, marked "seen before".

## 4. Test sets, extractors and metric

| Name | Clips | Points (extractor) | Role |
|---|---|---|---|
| `hassan` | 41 | legacy (ours) | counted in R2 |
| `paksign` | 273 (11 words, 5 people) | PakSign authors' Holistic | counted in R2; every scored use needs a PakSign addendum (§8) |
| `rep12_<code>` | 100 each, whole clips | Tasks (maintainer) | each held-out replication signer; counted in R3 / R4 |
| `p205` | 100, whole | Tasks (maintainer) | held-out (if D3 = A); counted in R3 / R4 |
| `hfad` | 100 | legacy (ours) | grid's main test set (train_grid needs it); reported, **never counts** |

- **Training points, every arm:** dictionary takes on **legacy** points (the product's extractor today); replication
  TRAIN clips on the maintainer's **Tasks** points (the only points that exist; the videos are not shared).
- **Why not Tasks dictionary arms (`_t`) again:** Q4 found no clear effect of Tasks dictionary clips (`REP.md`), and
  they would double the GPU cost. **DECISION NEEDED (D4):** drop the `_t` arms. Recommendation: drop.
- **Extractor consequence, stated now.** In R2, `rep_K` adds Tasks-point clips and `dup_K` adds legacy clips, so R2
  is "people + studio + extractor + HFAD forms" together: the practical total, which is what the product would do.
  In R3 both arms add Tasks-point replication clips from the same studio, so the extractor cancels. Levels on held-out
  replication signers (R1) are on Tasks points, which cost about 0.015 RR against legacy on the same videos (`REP.md`,
  Q1); they are not adjusted, only labelled.
- **Metric:** reciprocal rank (RR) of the true word among 100, per clip, seeds 0–5 averaged per clip. Hassan: mean over
  clips. PakSign: mean over its 5 people of their cell-weighted means (as the person205 plan §3). Replication family:
  mean over held-out people of their per-person means (each person weighs the same). Also top-1, top-5, and top-1 on
  each TEST signer's clean subset (§9).
- **Reuse:** HFAD and Hassan have been scored about 26 times, PakSign 5 times (person205 plan §3 and Addendum 2), so
  their levels are optimistic. The held-out replication signers are fresh.

## 5. Arms (one grid per look; everything else as the person205 grid)

Common: checkpoint J (`joint_stgcn/joint_stgcn.ckpt`), M5 rung C, 200 epochs, seeds 0–5, shots 2 (the 2-shot
dictionary takes, 200 clips), the person205 grid's loader and training settings unchanged. K = number of TRAIN
signers in at the look; D = {1, 2, 4, ...} below K, plus K.

| Arm | Training clips | Clips | Use |
|---|---|---|---|
| `ctrl` | 2-shot dictionary takes | 200 | R1; reproduction gate (= person205 grid `ctrl`) |
| `dup_k` | 2-shot takes + k extra dictionary clips per word (take 1, take 2, take 1, ...) | 200 + 100k | R2 / R4 / R5 control; `dup_1` = the `st_dup` list unchanged (reproduction gate) |
| `rep_k` | 2-shot takes + 1 cut clip per word from each of the first k TRAIN signers | 200 + 100k | R2, R4, R5 |
| `one_K` | 2-shot takes + the first TRAIN signer's cut clips repeated K times | 200 + 100K | R3 control |

- **"The first k TRAIN signers"** = the k TRAIN signers with the smallest u (§3), so the sets are nested
  (`rep_1` ⊂ `rep_2` ⊂ `rep_4` ...) and do not depend on arrival order. `one_K` uses the TRAIN signer with the
  smallest u.
- **Counts match inside each contrast:** `rep_k` / `dup_k` / `one_k` have exactly 200 + 100k clips. Steps per epoch
  therefore match too.
- **TRAIN clips are cut to the signing part** with the person205 rule (`rumooz_ml.hassan.active_range` on the pixel
  grid, rest pose pooled over that signer's 100 clips, whole-clip fallback under 40%; person205 plan §5), in a new
  script (runbook "to generalise"). TEST clips stay whole, like `p205`.
- **No word is dropped from a TRAIN signer** because of a same-sign flag: curation after looking would be a
  data-driven choice. Flags are only used to split the results (§6, also reported).
- **DECISION NEEDED (D5): `one_k` only at K, or at every k?** Recommendation: only at K (R3 is decided at K; every k
  adds about 25% to the GPU time).

## 6. Decision rules (numbers fixed now)

Machinery as the person205 plan §6: crossed bootstrap of paired per-clip differences, 10,000 replicates, seed 0, the
100 word ids drawn once per replicate and applied to every test set; PakSign's 5 people and the held-out replication
people drawn with replacement; plus seed noise, SE = sqrt(SE_boot² + max(seed var, floor) / 6).

**Threshold z = 1.96** (one-sided 2.5%) instead of 1.645, because there can be two scored looks (§8): two looks at
2.5% keep the chance of a false HELPED at or below 5% (Bonferroni).

**Seed-noise floors (fixed now):**
- R2 summary (Hassan + PakSign): **0.000420**, the person205 plan's floor for this two-set summary (`dup` − `ctrl`,
  from `results/analysis_st/st_results.json`; person205 plan §6).
- R3 / R4 summary (replication family): **0.000265**, the largest single-seed variance of a training contrast on a
  same-dictionary test signer in the person205 grid (`pair_t` − `pair` on `p205`; also 0.000087 for `dup` − `ctrl` on
  `p205`, 0.000075 on `hfad`, 0.000032 for `pair_t` − `pair` on `hfad`). Computed by Claude on 23 Nov from the grid's
  logits with `rep_stats.clip_metrics`; no new data.

**R2 (primary).** d = `rep_K` − `dup_K`, mean of Hassan and PakSign (each weighs the same).
- **HELPED** if d > 1.96 SE, d_t > 0 in both sets, and neither has d_t < −1.96 SE_t.
- **HURT** if d < −1.96 SE, d_t < 0 in both sets, and neither has d_t > 1.96 SE_t.
- Otherwise **UNCLEAR** (not "no effect").

**R3 (primary).** d = `rep_K` − `one_K`, mean over held-out replication people.
- **HELPED** if d > 1.96 SE, d_s > 0 for more than half of the held-out people, and no person has d_s < −1.96 SE_s.
- **HURT** mirror image. Otherwise **UNCLEAR**.

**R4 (secondary, same-lab).** The R3 rule for `rep_K` − `dup_K` on the replication family. No part in the role rule.

**R5 (one reading fixed now).** "More signers help more" if d(K) − d(1) > 1.96 SE on the R2 summary (the same
crossed bootstrap on the difference of contrasts). Otherwise the table is descriptive.

**Role rule (product training recipe).**
- The TRAIN-pool signers **join the product training** only if R2 = HELPED at K and, in neither Hassan nor PakSign,
  `rep_K`'s all-words top-1 is below `ctrl`'s by more than 1.96 SE (as the person205 rule).
- Otherwise the product recipe stays as it is (dictionary only); R3 / R4 are recorded as leads.
- **TEST signers never join training** under this plan, whatever the result, so the held-out test stays clean for the
  final report.
- A Look 1 decision is provisional (for the mid-defence); Look 2 replaces it.
- **DECISION NEEDED (D6): strict or lenient role rule.** Recommendation: strict (above), as for person205. Lenient
  alternative: also join if R2 is UNCLEAR with d > 0 in both sets and R3 = HELPED, labelled "same-lab evidence".

**Also reported:** R1 levels; R2 / R3 / R4 per test set and per person; `rep_K` − `ctrl`; d split by each TEST
signer's same-sign flag and by one- / two-handed words (`configs/rep_select.csv` `hands` column); hand presence per
test set (person205 plan §4); levels on `hfad`, labelled "same dictionary as the added signers".

## 7. Power: what the test can see, and what is likely

**R2 (Hassan + PakSign).** Its SE is set by the test sets, not by the number of training signers. From
`rep_results.json` (`q3_contrast`): SE_boot 0.0327, seed var 0.000473 (floor 0.00042), **SE 0.0339**.
- z = 1.96: threshold **0.066 RR**; 80% power needs a true effect of about **0.095 RR** (2.80 SE).
- (For comparison, with one look at 1.645: threshold 0.056, 80% power at 0.084; `REP.md` gives 0.0557 and 0.0844.)
- Per set: Hassan SE 0.0469, PakSign 0.0477 (`rep_results.json`), so the "both sets" condition needs PakSign to move.
- One signer gave Hassan +0.053 and PakSign −0.002 (`rep_results.json`). If Hassan's gain doubled with K signers and
  PakSign stayed flat, d ≈ 0.05: **UNCLEAR**. HELPED needs roughly Hassan +0.10 and PakSign +0.04 together.

**R3 / R4 (held-out replication people).** Per-person SE shrinks with the number m of held-out people, but not fully:
part of the word-level noise is shared between people (same words). Model, with numbers from the person205 grid:

    SE(m)² ≈ s1² (ρ + (1 − ρ)/m) + τ²/m + 0.000265/6

- ρ = 0.25: the largest correlation, over the 100 words, between two same-dictionary signers' per-word contrast
  (`dup` − `ctrl` on `hfad` vs `p205`: 0.254; `pair_t` − `pair`: 0.161; `pair` − `ctrl`: 0.049; Claude, 23 Nov, from
  the grid logits).
- s1 = one person's word-bootstrap SE: low case 0.0102 (`dup` − `ctrl` on `p205`, same computation); high case 0.0372
  (`rep` − `dup` on HFAD-old, a big contrast; `rep_results.json` `q3_hfad` SE 0.0372).
- τ = spread of the effect between people: 0 (low) or 0.0375 (high: SD of the five PakSign people's `rep` − `dup`,
  `rep_results.json` `per_person`; an upper value, because each person's own noise is in it).

| held-out people m | SE (low: s1 0.0102, τ 0) | SE (middle: s1 0.0102, τ 0.0375) | SE (high: s1 0.0372, τ 0.0375) | 80% power at z 1.96 (low / middle / high) |
|---|---|---|---|---|
| 2 | 0.010 | 0.029 | 0.040 | 0.029 / 0.080 / 0.112 RR |
| 3 | 0.010 | 0.024 | 0.035 | 0.027 / 0.067 / 0.097 |
| 4 | 0.010 | 0.021 | 0.032 | 0.027 / 0.059 / 0.089 |
| 5 | 0.009 | 0.019 | 0.030 | 0.026 / 0.054 / 0.083 |
| 6 | 0.009 | 0.018 | 0.028 | 0.026 / 0.050 / 0.079 |

(Claude's arithmetic from the numbers above, 23 Nov; the model is a rough guide, not a measurement.)

**What is likely (stated now so it is not read later as a surprise or a failure):**
- R1: levels near person205's (top-1 36.8%, `REP.md`), with a wide spread between people.
- R4: HELPED, large (proxy +0.31 RR on HFAD-old), and uninformative about the product.
- R2: **UNCLEAR is the most likely verdict**, as for person205 and Spreadthesign (person205 plan §6; log §29b): the
  phone test (PakSign) did not move with one signer. So the product recipe most likely stays as it is.
- R3: open. With about 4–5 held-out people it can see an effect of about 0.06–0.09 RR (middle to high case).
- With 2 or fewer TRAIN signers (an early Look 1), nothing but R1 is worth reading.

## 8. Partial arrival: when a run is allowed

Sets may arrive one at a time over weeks. To stop the experiment being re-scored each time one more person arrives:

- **Intake on arrival** (§9, runbook) is allowed at any time; it uses no model.
- **Before Look 1, at most one "Stage 1 only" kernel** may be run: `ctrl` × 6 seeds on the TEST signers in, no
  PakSign, no training contrast (about 0.4 h, §10). Descriptive only; it uses no look. **DECISION NEEDED (D7):**
  allow it. Recommendation: yes, for the mid-defence numbers.
- **Look 1 (interim):** at the first of
  - (a) at least **4 TRAIN** and at least **2 new TEST** signers have passed intake, or
  - (b) the cut-off date **3 Dec 2026**, if at least 2 TRAIN and 2 TEST (person205 included) have passed intake;
    otherwise no training look happens before the mid-defence, only the Stage 1 kernel.
- **Look 2 (final):** when all 11 front-angle sets have passed (or failed) intake, or on **31 Jan 2027**, whichever
  comes first, and only if at least 2 more TRAIN or TEST signers passed intake after Look 1.
- **At most 2 scored looks in total.** A look is a whole grid run and scored once. A look that stops at a gate
  (§11) is not scored and does not count, as in the person205 plan Addendum 2. Signers arriving after Look 2 (or other
  angles) need a new plan.
- **Each look gets its own dated Addendum** in this plan before its Kaggle run: the roles table, K, D, m, the list
  hashes, the grid. **PakSign:** each scored look is a scored use and needs a dated addendum in
  `docs/ml/PAKSIGN_TEST_PLAN.md` before the score, with the **next free addendum** number (7 today, unless the
  phone-gap diagnostic takes it first).
- **DECISION NEEDED (D8): the two dates.** Recommendation: 3 Dec 2026 (leaves about 10 days for a 6–11 h run, the
  score, an independent check and slides before mid-December) and 31 Jan 2027.

## 9. Per-signer intake (Stage 0, no model): what must pass before a signer is used

Exact commands are in `docs/ml/hfad_rep_intake_runbook.md`. The role (§3) is written down BEFORE the archive is
opened. A signer is used only if all of these pass; the results are recorded in the project log and frozen in the
look's Addendum.

1. **Archive:** zip test passes; exactly **788** JSON entries, all named
   `pk-hfad-1_<gloss>_<code>_<angle>.landmarks-mediapipe-v1m2p3-holistic.json` for this one code and angle.
2. **Our words:** all **100** `hfad_gloss` values of `configs/test_pairs_100.csv` present. Fewer → the signer is put
   on hold and a dated note is written; no silent smaller set.
3. **Conversion:** 788 of 788 pass `validate_clip`; metadata model string is `MediapipeHolisticLandmarker:1.2.3` (as
   person205, log §33); frame size and fps recorded.
4. **Points look sane (hold, look by eye, record):** median pose found ≥ 0.90 of frames; median signing-hand found
   ≥ 0.25 (person205 0.80; our dictionary takes about 0.42 legacy, person205 plan §1); median left / right wrist
   match ≥ 0.90 (person205 1.0). A failure is a "hold and look", not an automatic exclusion; excluding a signer needs
   a dated note giving the reason before any score.
5. **Handedness:** share of wrist travel by the left hand on our 100 words (`hfad_rep_qc.py`, `left_travel_share`).
   Left-handed signers are kept as they are in both roles (the training already mirrors 10% of clips,
   `mirror_p: 0.1` in `rep_grid.yaml`); handedness is reported.
6. **Identity (points only, both sides Tasks), as person205 plan §1:** against HFAD-old, Hassan and the 16 dictionary
   signer groups (their Tasks re-extractions under `data/landmarks/tasks/`), **and against every other replication
   signer already in (person205 included)**, with the calibrated criterion of
   `scripts/analysis/hfad_rep_identity_tasks_face.py` (same / different / cannot tell). Consequences are fixed in §3.
7. **Same-sign flags** against dictionary take 1 (same / variant / different), by eye on skeleton sheets, recorded
   before any score; for a TEST signer the clean subset = words flagged `same`. Not PSL-fluent (as before).
   **DECISION NEEDED (D9):** full by-eye review (100 words) for TEST signers; for TRAIN signers the automatic path
   distance plus a by-eye look at the 10 most distant words. Recommendation: yes (TRAIN flags only split results).
8. **TRAIN signers only:** the cut to the signing part (§5) with its trim sheets looked at by eye; fallbacks counted.
9. **Eyeball QC:** at least 3 QC sheets (12 words) looked at: points on the body and hands, the sign looks like the
   word, hands not swapped.

## 10. GPU budget

Rate from the person205 grid: 42 runs with 200 / 300 / 300 / 200 / 200 / 300 / 300 clips × 6 seeds = 10,800
clip-runs in 3.41 h (log §34e), so about **0.000316 h per training clip per run** (4 runs side by side on a T4).
Assumption, NOT VERIFIED: time grows in proportion to training clips (200 epochs each); scoring the extra test sets
costs little.

| K (TRAIN signers) | dose set D | clip-runs | hours | kernels (≤ 7 h hard stop each) |
|---|---|---|---|---|
| 2 | 1, 2 | 1,200 + 3,600 + 7,200 = 12,000 | 3.8 | 1 |
| 4 | 1, 2, 4 | 1,200 + 3,600 + 4,800 + 10,800 = 20,400 | 6.4 | 1 (tight) or 2 |
| 6 | 1, 2, 4, 6 | 1,200 + 3,600 + 4,800 + 7,200 + 14,400 = 31,200 | 9.9 | 2 |
| 8 | 1, 2, 4, 8 | 1,200 + 3,600 + 4,800 + 7,200 + 18,000 = 34,800 | 11.0 | 2 |

(`ctrl` 6 × 200; each k < K: `rep_k` + `dup_k`, 2 × 6 × (200 + 100k); at K also `one_K`: 3 × 6 × (200 + 100K).
Stage 1 only kernel: 6 × 200 = 1,200 clip-runs, about 0.4 h.)

- **Split rule:** kernel A = `ctrl` + `rep_K` + `dup_K` + `one_K` (everything R2 and R3 need); kernel B = the lower
  doses. Every contrast is inside one kernel, so a different Kaggle image between kernels cannot touch a primary
  verdict; R5 compares contrasts across kernels and reports both images.
- **Budget:** Kaggle gives 30 GPU hours a week per account, two accounts. Two looks of at most 11 h, plus one
  repeat if a gate stops a run, stay under 35 h in total: inside one account-week, or split across alifsayali and
  wania1. The 12-hour Kaggle session limit is NOT VERIFIED; the 7 h hard stop keeps each kernel under it.

## 11. Guards and freeze

- **Code bundle pre-flight (new, required).** Before any upload: `scripts/kaggle_preflight.py --zip <bundle>
  --grid <grid yaml> --reference <a ctrl run JSON of the person205 grid>` must exit 0. It rebuilds the `data_hash`
  the run will record from the files inside the zip, names any file whose line endings differ from the reference,
  and checks that GIT_COMMIT is a clean commit whose tracked files equal the zip's. Its output goes into the look's
  Addendum. (Tested: it reproduces `8f9ea3ffc3cc` for the current bundle and `57a32170c679` with an LF overrides
  file; `tests/test_kaggle_preflight.py`.)
- **Bundle from git, not the working tree** (log §34d lesson), and with CRLF line endings for the three hashed config
  files: `git archive` follows `core.autocrlf` (VERIFIED 23 Nov: with this machine's `core.autocrlf=true` it writes
  `configs/split_overrides.csv` with CRLF, 2,002 bytes; with `core.autocrlf=false` or `input`, LF, 1,975 bytes). A
  `.gitattributes` pin is proposed separately; the pre-flight catches it either way.
- **Reproduction gate:** `ctrl` and `dup_1` against the person205 grid's `ctrl` and `dup`
  (`results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/`), with the person205 plan §7 fallback ("approximate"
  if logits differ but list hashes, settings, data hash and code are as frozen; stop if a list hash or setting
  differs).
- **Leak guard by person, not by file name.** No clip of a TEST person (any angle, any identity-group member) is in
  any training list; no TRAIN signer is in a test list; checked by (test set, full relative path) as in the person205
  plan, plus a person-level check against `configs/rep12_roles.csv`. HFAD-old, person205 and every replication signer
  share file names, so names alone prove nothing.
- **No silently smaller test set:** the run refuses to start unless every test set has exactly its frozen clip count
  and every file's SHA-256 matches.
- **The scorer refuses to run** unless the look's Addendum exists and every frozen hash matches (as `rep_stats.py`).
- **Freeze list of each look's Addendum** (before its Kaggle run): the commit of this text; `configs/rep12_roles.csv`
  with u values and the time each role was written; per signer: archive name, size, raw SHA-256 AND the
  freeze-convention SHA-256 (Addendum 1 of the person205 plan hashed his binary archive after CRLF → LF: `eb1631c6…`,
  while its raw SHA-256 is `9cae3920…`, both computed 23 Nov by `rep12_archive_check.py`), the converted npz and
  manifest, QC stats, identity verdicts, same-sign flags, trim selection; all lists; the grid YAML; the scorer and its
  tests; the pre-flight output; checkpoint J's hash; the PakSign addendum; Kaggle dataset versions.
- **Hashes** as in every earlier freeze: SHA-256 after CRLF → LF for text (`rep_common.text_sha256`).
- No frozen file of an earlier plan is edited. New files only. person205's frozen files are never regenerated
  (the person205 scripts write to fixed paths: see the runbook).
- **Smoke test before each freeze:** one local CPU run of the largest arm, 1 epoch, to check it trains on exactly
  200 + 100K clips; scores not used.

## 12. What this cannot tell

- **One studio.** All replication people were recorded by one lab with one set-up and extracted by one person with
  one extractor. R3 / R4 say "new people of this lab". Only R2 speaks to other labs, and its test sets are small
  (Hassan 41 clips, one person; PakSign 5 people, 11 words).
- **HFAD sign forms.** Every replication person signs HFAD's forms, which differ from our dictionary in about half the
  words for person205 (46 same, 49 variant, 5 different; person205 plan §1). R4 mostly measures learning those forms.
- **Who the people are** rests on points only; there are no videos.
- **Phone recordings** by many signers still decide the product; PakSign stays the only phone test.
- **Tasks vs legacy at test time:** replication levels are on Tasks points (about 0.015 RR below legacy, `REP.md` Q1).
- **Same-sign flags are not a PSL-fluent check.**
- **Front angle only.** Other angles are a different question (and a TEST person's other angles stay out of
  training).
- With several questions, only R2 and R3 are primary.

## 13. If something does not work

- **The maintainer sends fewer people than expected:** looks follow §8; with fewer than 2 TRAIN signers only R1 is
  reported.
- **A signer fails intake:** recorded with the reason, before any score; the others go on. Its role stays recorded.
- **The pre-flight fails:** do not upload; fix the named file's line endings (or rebuild from git), rebuild, re-run.
- **A gate stops a look:** not scored, does not count as a look; find out why, Addendum, run again (person205 plan
  Addendum 2 pattern).
- **A Kaggle session is cut:** the grid resumes inside the same kernel version; if the image changes mid-way, the
  whole kernel is run again (person205 plan §9).
- **GPU budget short:** drop the lowest dose (k = 1, since person205 already gave a one-signer reading) before
  touching K.

## Open decisions (summary)

| # | Decision | Recommendation |
|---|---|---|
| D1 | Commit this draft (at least §3) before the next archive name is seen | yes, today |
| D2 | TEST share threshold | 0.40 |
| D3 | person205's role | TEST, counted in R3 / R4 contrasts; R1 level marked "seen before" |
| D4 | Drop the Tasks-dictionary (`_t`) arms | drop |
| D5 | `one_k` only at K | only at K |
| D6 | Role rule strict or lenient | strict (R2 HELPED) |
| D7 | One "Stage 1 only" kernel before Look 1 | yes |
| D8 | Look 1 cut-off and final date | 3 Dec 2026 and 31 Jan 2027 |
| D9 | Same-sign review depth | full for TEST, top-10 for TRAIN |
| D10 | `.gitattributes` pin for the three hashed config files | see the pre-flight report (not applied) |

## To build before the first look (new files only; proposed names)

`scripts/rep12_common.py` (roles, arms, test sets, constants of this plan), `scripts/rep12_assign.py` (u and role
from a code; appends to `configs/rep12_roles.csv`), `scripts/analysis/rep12_archive_check.py`,
`scripts/analysis/rep12_identity_face.py`, `scripts/analysis/rep12_review_sheets.py`,
`scripts/analysis/rep12_same_sign.py`, `scripts/rep12_trim.py`, `scripts/rep12_make_sets.py`, `scripts/rep12_stats.py`,
`scripts/rep12_kaggle_kernels.py` (bundle from `git archive`, then calls the pre-flight), `tests/test_rep12.py`; and an
independent scorer check, as for person205. The runbook lists what each must generalise.

## Decisions taken on 23 Nov 2026 (still DRAFT; not a freeze)

Taken by Claude as the architect, under Ali's delegation of 23 Nov 2026 ("you have full autonomy"). Ali can overrule
any of them until the first look's Addendum freezes the plan. No replication archive other than person205's has been
seen by Claude or by the helper who wrote this draft (the release page was not opened for other names).

| # | Decision |
|---|---|
| D1 | **Taken: the role rule of §3 (salt `rumooz-hfad-rep12-roles-v1|`, threshold 0.40) is committed with this file, before any other archive name is known.** Re-computed by Claude: `person205` gives u = 0.5292. |
| D2 | TEST share 0.40. |
| D3 | person205 is TEST (option A): counted in the R3 / R4 contrasts; his R1 level is shown as "seen before". |
| D4 | The Tasks-dictionary (`_t`) arms are dropped. |
| D5 | `one_k` only at K. |
| D6 | Strict role rule (R2 = HELPED). |
| D7 | One "Stage 1 only" kernel before Look 1 is allowed. |
| D8 | Look 1 cut-off 3 Dec 2026, final date 31 Jan 2027. **Provisional:** the exact mid-defence day is not known; Ali to confirm. |
| D9 | Same-sign review: all 100 words for TEST signers, the 10 most distant words for TRAIN signers. |
| D10 | **Applied:** a root `.gitattributes` pins `configs/split_overrides.csv`, `configs/test_pairs_100.csv` and `configs/test_subsets.json` to CRLF in the working tree (checked: git reports no change; index stays LF; sizes 2,002 / 12,714 / 2,143 bytes). The pre-flight stays required. |

This plan has NOT had a blind review yet. It gets one, and the scripts listed below get built, when the second
archive arrives.
