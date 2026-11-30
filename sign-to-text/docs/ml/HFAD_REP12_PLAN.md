# HFAD replication signers 2 to 12: held-out test signers and the "more people" question (DRAFT v3.1, not frozen, 24 Nov 2026)

**Status: DRAFT v3.1, NOT FROZEN.** v1 was committed on 23 Nov 2026 at 15:07 PKT (commit `eeb6f13`), before the name
of any replication archive other than person205's was known. It had a blind review: **"FIX FIRST"**. v2 (commit
`0f2198a`) applied the architect's decisions on that review (review log at the end). **v3 (24 Nov) settles the open
item D13, the pose-glitch repair rule (§9a), and updates the PakSign use count. v3.1 (24 Nov, later the same day)
widens the rule to frames where the shoulders have swapped sides, after the first repair left 115 glitch frames, and
writes down the builder's choices (§9b). v3 and v3.1 have not had their own review yet; they get one before the
freeze.** The hash rule of §3 is unchanged byte for byte.
`configs/rep12_roles.csv` exists (commit `22a3cfa`). The second archive name, **person255**, was first seen on the
release page at 16:09 PKT on 23 Nov, after the rule was committed: u = 0.9127, **TRAIN**. Ali approved its download;
its intake was done on 23 Nov (log §35l, §35m): a different person from every signer we hold, all numeric checks
passed. On 24 Nov the release page still holds two signer archives (person205, person255; read with the GitHub API).
**No model has been run on any replication signer other than person205, and nothing in this plan has been scored.**
The plan is frozen by an Addendum (as in `HFAD_REP_PLAN.md`) before its first kernel.

Sources are named after each number: `REP.md`, `FINDINGS_REP.md` and `rep_results.json` are in
`results/analysis_hfad_rep/`; "the person205 plan" is `docs/ml/HFAD_REP_PLAN.md`; "log §N" is the project log
(`Claude Notes/memory.md`).

## 1. Background: what person205 taught us

- **The data.** The maintainer of sign-language-datasets has 12 people each re-performing the same 788-sign HFAD
  dictionary; the v0.0.4 release notes say "788 * 12 * 4 = 37,824" (log §34e), i.e. 4 camera angles. He extracts
  them for us one person at a time with the MediaPipe Tasks HolisticLandmarker (model 1.2.3) and shares points only
  (log §31). We have person205, front angle (log §33), and person255, front angle (intake done, log §35m). On 23 Nov
  we asked for the front angle of the other people first (log §31b, §34). Order and dates of arrival are unknown. The
  mid-defence is in mid-December 2026 (Ali, log §33; exact day NOT VERIFIED).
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
  plan Addendum 2). `scripts/kaggle_preflight.py` now catches this before upload, and a root `.gitattributes` pins
  the three hashed config files to CRLF (§11).
- **The person205 plan already said** (its §6): "When more replication signers arrive (3 or more), the training
  question is asked again with whole signers held out; that design, not this one, decides the recipe for the full
  set." This is that design.

## 2. Questions

With one new person we could only ask "does one more person help?", and the answer was too small to see. With several
new people we can (a) **hold whole people out as TEST signers** of the same 100 words, and (b) **compare training on
several different people with training on one person's clips repeated**.

**The main value of this experiment is R1 and R3.** R1 is a real multi-person unseen-signer test of the current model,
far bigger than what we have (today: HFAD-old 100 clips, Hassan 41, person205 100, each one person; PakSign 273 clips
of 11 words by 5 people; `REP.md`). R3 is the clean "more people" question. **R2 stays as the gate for the product
recipe, and its most likely verdict is UNCLEAR** (§7).

- **R1 (Stage 1, descriptive). The current model on held-out signers.** Levels (top-1, top-5, RR) of the `ctrl`
  runs (never trained on any replication signer) on every held-out replication signer, with a crossed (words ×
  people) interval. No rule. The family mean is reported twice: **the headline WITHOUT person205** (his level was seen
  before, `REP.md` Q2) and, next to it, with him.
- **R2 (primary; the gate for the product recipe). Do K replication signers in training help INDEPENDENT unseen
  people?** d = `rep_K` − `dup_K` on Hassan and PakSign (people who share nothing with the replication studio).
- **R3 (primary). K different people's clips vs one person's clips repeated K times.** d = `rep_K` − `one_K` on the
  held-out replication people. `rep_K` has K × 100 distinct replication clips (one per word from each of K people);
  `one_K` has 100 distinct clips of one person, each repeated K times. Both add the same number of training rows from
  the same studio, extractor and HFAD sign forms. So R3 compares "K people, K × 100 different clips" with "one person,
  100 clips seen K times": the number of people and the number of distinct clips change together, and R3 cannot
  separate them.
- **R4 (secondary). The practical total on held-out replication people.** d = `rep_K` − `dup_K` on the held-out
  replication people. **Expected to be HELPED almost surely and NOT a generalisation result:** the held-out people
  share the studio, framing, extractor and HFAD sign forms with the training people. Proxy: one replication signer
  moved HFAD-old by RR +0.31 with SE 0.037 (`rep_results.json`, `q3_hfad`). Reported, labelled "same lab, same
  dictionary"; it takes no part in the role rule.

There is **one scored look** for R2–R4 (§8). There is no dose-response question in v2.

## 3. Who is TEST and who is TRAIN (rule committed in eeb6f13 before any other archive name was seen)

**Rule.** For a person code c exactly as written in the archive name (for example `person205`):

    u(c) = int(sha256("rumooz-hfad-rep12-roles-v1|" + c).hexdigest()[:13], 16) / 16**13
    TEST if u(c) < 0.40, otherwise TRAIN.

    .venv\Scripts\python -I -c "import hashlib,sys; c=sys.argv[1]; u=int(hashlib.sha256(f'rumooz-hfad-rep12-roles-v1|{c}'.encode()).hexdigest()[:13],16)/16**13; print(c, round(u,4), 'TEST' if u<0.40 else 'TRAIN')" person2NN

(`scripts/analysis/rep12_archive_check.py role --signer <code>` computes the same.)

- **What protects the rule, and what does not.** The salt string and the threshold were committed (eeb6f13, 15:07 PKT)
  before any person code other than person205 was seen, and no other salt was tried. u depends only on the code, not
  on the data, the arrival order or any score. The codes follow a `person2NN` pattern, so anyone could compute u for
  every likely code: the protection rests on the **commit order** (rule first, names later), not on secrecy. The
  role is written to `configs/rep12_roles.csv` and the project log from the archive NAME, before the archive is
  downloaded or opened (runbook step 1); person255 was the first such case (16:09 PKT).
- **Said openly (added in v3):** person255's archive had been on the release page since 19 Nov 2026, 23:56 UTC
  (GitHub's time for the file, read on 23 and 24 Nov). The rule is "committed before the name was SEEN by us": the
  project log (§35i) says the file list was not looked at between the first download and 16:09 PKT on 23 Nov. That
  cannot be proven from the repository; what can be checked is that u depends only on the code and on a salt
  committed at 15:07 PKT.
- **Same person, one role.** All angles of one person get that person's role, forever: a TEST person's other angles
  are never trained on, in this plan or later.
- **Locked roles.** A signer's role is **locked** once the signer is used in any kernel of this plan (the Stage 1
  kernel or the look). Nothing changes a locked role.
- **Identity groups (fixed now).** Stage 0 (§9) compares each new signer with every replication signer already in.
  - "Same person" makes one group. Groups are **transitive**: if A = B and B = C, then A, B and C are one group.
  - **person205's group is always TEST.**
  - Otherwise, if any member's role is locked, the whole group takes the locked role; a later match inherits it.
    (Only TEST signers are used before the look, so two members cannot be locked to different roles if every
    identity check is done before the look's freeze, which §9 requires.)
  - Otherwise the group takes the role of its member with the smallest u.
  - As TEST, a group counts as one person (its clips are averaged per word).
  - "Cannot tell" between two replication signers is treated as "same person" (one group).
  - Same person as **Hassan**: never in training; as TEST, not counted (a second recording of Hassan).
  - Same person as a **dictionary signer group**: as TEST, descriptive only (not unseen); as TRAIN, allowed.
    **"Cannot tell" against a dictionary signer group is recorded and reported, as for person205, and changes no
    role** (person205 had 3 such groups; person205 plan §1).
  - Same person as **HFAD-old's signer**: allowed in either role; as TEST, HFAD-old and he are reported as one person
    (HFAD-old never counts anyway).
  - The roles file records the group in its `identity_group` column (the code of the group's first member; a signer is
    its own group until Stage 0 says otherwise).
- **Minimum split (deterministic fallback, final look only).** If, when the final look is set up, the rule has left
  fewer than 2 TRAIN signers or no new TEST signer among those that passed intake, the signer whose u is nearest
  0.40 on the larger side switches role, one at a time, until both minimums hold. **Only signers never scored in any
  kernel may switch** (a TEST signer used in the Stage 1 kernel is locked). The switch depends only on u, never on
  data or scores. With threshold 0.40 and 11 new people, the chance that none is TEST is 0.6^11 = 0.4%, and that fewer
  than 4 are TRAIN is about 3% (binomial arithmetic, Claude, 23 Nov).

**person205 (said openly).** His results are already seen: his `ctrl`, `dup`, `pair` and `pair_t` levels on `p205`
(`REP.md`), and the effect of adding him to training on Hassan, PakSign and HFAD-old (`REP.md`, Q3, Q5). The frozen
role rule kept him a TEST signer. Under the hash rule he would be TRAIN (u = 0.5292; `configs/rep12_roles.csv`
records `rule_role` TRAIN, `role` TEST). **Decision D3:** person205 is TEST, by the person205 plan's frozen role
decision, not by anything seen in this plan. He is counted in the R3 / R4 contrasts (no contrast of this plan has been
seen on him; contrasts do not depend on a known level). His R1 level is shown, marked "seen before", and is left out
of the R1 headline. (Rejected: TRAIN, because `rep_K` would then contain a signer whose one-signer effect on Hassan /
PakSign is known, and it would reverse a frozen decision because of a later rule.)

## 4. Test sets, extractors and metric

| Name | Clips | Points (extractor) | Role |
|---|---|---|---|
| `hassan` | 41 | legacy (ours) | counted in R2 |
| `paksign` | 273 (11 words, 5 people) | PakSign authors' Holistic | counted in R2; scored only in the look (§8) |
| `rep12_<code>` | 100 each, whole clips | Tasks (maintainer) | each held-out replication person; R1, R3, R4 |
| `p205` | 100, whole | Tasks (maintainer) | held-out; R3 / R4 contrasts; R1 "seen before" |
| `hfad` | 100 | legacy (ours) | grid's main test set (train_grid needs it); reported, **never counts** |

- **Training points, every arm:** dictionary takes on **legacy** points (the product's extractor today); replication
  TRAIN clips on the maintainer's **Tasks** points (the only points that exist; the videos are not shared).
- **Pose-glitch repair (v3, §9a):** every replication clip of this plan, TRAIN and TEST, is read from the repaired
  copies under `data/landmarks/hfad_rep_fixed/`. For person205 the repair changes nothing (0 glitch frames), so his
  frozen `p205` list and files are used as they are. `hassan`, `paksign` and `hfad` are not touched.
- **No Tasks-dictionary (`_t`) arms** (D4): Q4 found no clear effect of Tasks dictionary clips (`REP.md`), and they
  would double the GPU cost.
- **Extractor consequence, stated now.** In R2, `rep_K` adds Tasks-point clips and `dup_K` adds legacy clips, so R2
  is "people + studio + extractor + HFAD forms + resting hands" together: the practical total, which is what the
  product would do. In R3 both arms add Tasks-point replication clips from the same studio, so the extractor cancels.
  Levels on held-out replication people (R1) are on Tasks points, which cost about 0.015 RR against legacy on the same
  videos (`REP.md`, Q1); they are not adjusted, only labelled.
- **Metric:** reciprocal rank (RR) of the true word among 100, per clip, seeds 0–5 averaged per clip. Hassan: mean over
  clips. PakSign: mean over its 5 people of their cell-weighted means (as the person205 plan §3). Replication family:
  mean over held-out people of their per-person means (each person weighs the same). Also top-1, top-5, and top-1 on
  each TEST signer's clean subset (§9).
- **Reuse:** HFAD and Hassan have been scored about 27 times, PakSign 7 times (its plan's Addenda up to 8; the sixth
  use was the phone-gap diagnostic, the seventh the arm-position experiment, both 23 Nov), so their levels are
  optimistic. The held-out replication people are fresh.

## 5. Arms (one grid, one kernel; everything else as the person205 grid)

Common: checkpoint J (`joint_stgcn/joint_stgcn.ckpt`), M5 rung C, 200 epochs, seeds 0–5, shots 2 (the 2-shot
dictionary takes: 200 clips nominally, 191 after the duplicate-take rule; person205 grid run JSONs, `n_train_main`),
the person205 grid's loader and training settings unchanged.

**K = min(number of TRAIN signers that passed intake, 6)**; the K TRAIN signers used are those with the **smallest u**
(so the choice does not depend on arrival order). The cap of 6 keeps the look in one kernel (§10).

| Arm | Training rows | Rows | Use |
|---|---|---|---|
| `ctrl` | 2-shot dictionary takes | 200 | R1; reproduction gate (= person205 grid `ctrl`) |
| `dup_K` | 2-shot takes + K extra dictionary rows per word (take 1, take 2, take 1, ...) | 200 + 100K | R2 / R4 control |
| `rep_K` | 2-shot takes + 1 cut clip per word from each of the K TRAIN signers | 200 + 100K | R2, R3, R4 |
| `one_K` | 2-shot takes + one TRAIN signer's 100 cut clips, each repeated K times | 200 + 100K | R3 control |

- **`one_K` rotates by seed:** seed s uses the TRAIN signer of rank (s mod K) + 1 by u (rank 1 = smallest u). So with
  K = 6 each of the 6 signers is the "one person" in exactly one seed, and R3 is not tied to one person.
- **Counts match inside each contrast:** `rep_K`, `dup_K` and `one_K` have 200 + 100K rows; steps per epoch match.
- **Repeated rows are kept by the loader (checked 23 Nov, `rumooz_ml/extra_train.py` and what it calls):**
  `extra_tests.read_test_pairs` keeps every CSV row that has a word id (`rumooz_ml/extra_tests.py` lines 44–46);
  `extra_tests.load_test_set` makes one Example per row with no de-duplication (lines 72–84);
  `extra_train.load_extra_train` uses those examples unchanged (`rumooz_ml/extra_train.py` lines 75–83); and
  `train.run_one` appends them to the k-shot draw (`rumooz_ml/train.py` line 527, `tr = tr + list(...)`). The person205
  grid confirms it: `configs/rep_dup_t.csv` has 300 rows but only 191 distinct (file, start, end), and its run JSON
  records `n_extra_train` 300 (`dup_t__shots-0__seed-0.json`). So `dup_K` and `one_K` can list repeated rows directly;
  no file copies are needed. The smoke test (§11) checks the counts again.
- **TRAIN clips are cut to the signing part** with the person205 rule (`rumooz_ml.hassan.active_range` on the pixel
  grid, rest pose pooled over that signer's 100 clips, whole-clip fallback under 40%; person205 plan §5), in
  `scripts/rep12_trim.py`, **run on the repaired copies (§9a)**. TEST clips stay whole, like `p205`.
- **No word is dropped from a TRAIN signer** because of a same-sign flag: curation after looking would be a
  data-driven choice. Flags only split the results (§6).

## 6. Decision rules (numbers fixed now)

Machinery as the person205 plan §6: crossed bootstrap of paired per-clip differences, 10,000 replicates, seed 0, the
100 word ids drawn once per replicate and applied to every test set; PakSign's 5 people and the held-out replication
people drawn with replacement; plus seed noise, SE = sqrt(SE_boot² + max(seed var, floor) / 6).

**Threshold z = 1.645** (one-sided 5%), as in the person205 plan: there is one scored look.

**Seed-noise floors (fixed now):**
- R2 summary (Hassan + PakSign): **0.000420**, the person205 plan's floor for this two-set summary (`dup` − `ctrl`,
  from `results/analysis_st/st_results.json`; person205 plan §6).
- R3 / R4 summary (replication family): **0.000265**, the largest single-seed variance of a training contrast on a
  same-dictionary test signer in the person205 grid (`pair_t` − `pair` on `p205`; also 0.000087 for `dup` − `ctrl` on
  `p205`, 0.000075 on `hfad`, 0.000032 for `pair_t` − `pair` on `hfad`). Computed by Claude on 23 Nov from the grid's
  logits with `rep_stats.clip_metrics`; no new data.

**R2 (primary, the product gate).** d = `rep_K` − `dup_K`, mean of Hassan and PakSign (each weighs the same).
- **HELPED** if d > 1.645 SE, d_t > 0 in both sets, and neither has d_t < −1.645 SE_t.
- **HURT** if d < −1.645 SE, d_t < 0 in both sets, and neither has d_t > 1.645 SE_t.
- Otherwise **UNCLEAR** (not "no effect").

**R3 (primary).** d = `rep_K` − `one_K`, mean over held-out replication people (person205 included, D3).
- **A verdict is given only with at least 3 held-out replication people** (person205 counts as one). With fewer, the
  numbers are shown as descriptive and no verdict is written.
- **HELPED** if d > 1.645 SE, d_s > 0 for more than half of the held-out people, and no person has
  d_s < −1.645 SE_s.
- **HURT** mirror image. Otherwise **UNCLEAR**.

**R4 (secondary, same-lab).** The R3 rule (and the same minimum of 3 people) for `rep_K` − `dup_K` on the replication
family. No part in the role rule.

**Role rule (product training recipe).** The TRAIN signers **join the product training** only if all hold:
- R2 = HELPED;
- `rep_K` − `ctrl` > 0 (RR) in **both** Hassan and PakSign;
- in neither Hassan nor PakSign is `rep_K`'s all-words top-1 below `ctrl`'s by more than 1.645 SE (crossed bootstrap
  plus seed noise on top-1, as the person205 rule).

Otherwise the product recipe stays as it is (dictionary only); R3 / R4 are recorded as leads. **TEST signers never
join training** under this plan, whatever the result, so the held-out test stays clean for the final report.

**Also reported:** R1 levels (headline without person205, and with him); R2 / R3 / R4 per test set and per person;
`rep_K` − `ctrl`; d split by each TEST signer's same-sign flag and by one- / two-handed words (`configs/rep_select.csv`
`hands` column); hand presence per test set, at rest and raised (person205 plan §4); levels on `hfad`, labelled "same
dictionary as the added signers".

## 7. Power: what the test can see, and what is likely

**R2 (Hassan + PakSign).** Its SE is set by the test sets, not by the number of training signers. From
`rep_results.json` (`q3_contrast`): SE_boot 0.0327, seed var 0.000473 (floor 0.00042), **SE 0.0339**.
- z = 1.645: threshold **0.0557 RR**; 80% power needs a true effect of about **0.0844 RR** (2.49 SE), exactly as in
  `REP.md` (Q3).
- **Caveat (review):** this SE was measured for one added clip per word. With K × 100 added rows the contrast's
  per-clip spread is likely larger, so 0.0339 is probably a **lower bound** and the true threshold higher.
- Per set: Hassan SE 0.0469, PakSign 0.0477 (`rep_results.json`), so the "both sets" condition needs PakSign to move.
- One signer gave Hassan +0.053 and PakSign −0.002 (`rep_results.json`). If Hassan's gain doubled with K signers and
  PakSign stayed flat, d ≈ 0.05: **UNCLEAR**. HELPED needs roughly Hassan +0.09 and PakSign +0.03 together.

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

| held-out people m | SE low (s1 0.0102, τ 0) | SE middle (s1 0.0102, τ 0.0375) | SE high (s1 0.0372, τ 0.0375) | threshold 1.645 SE (low / middle / high) | 80% power, 2.49 SE (low / middle / high) |
|---|---|---|---|---|---|
| 2 (no verdict) | 0.010 | 0.029 | 0.040 | 0.017 / 0.047 / 0.066 | 0.026 / 0.071 / 0.100 RR |
| 3 | 0.010 | 0.024 | 0.035 | 0.016 / 0.039 / 0.057 | 0.024 / 0.059 / 0.086 |
| 4 | 0.010 | 0.021 | 0.032 | 0.016 / 0.035 / 0.052 | 0.024 / 0.052 / 0.079 |
| 5 | 0.009 | 0.019 | 0.030 | 0.015 / 0.032 / 0.049 | 0.023 / 0.048 / 0.074 |
| 6 | 0.009 | 0.018 | 0.028 | 0.015 / 0.029 / 0.046 | 0.023 / 0.044 / 0.070 |

(Claude's arithmetic from the numbers above, 23 Nov; the model is a rough guide, not a measurement.)

**Caveats (review):**
- The "low" s1 comes from the **smallest** contrast in the grid (`dup` − `ctrl`), so the low column is optimistic;
  read the middle and high columns.
- ρ is uncertain: with **ρ = 0.6**, the high-case SE at m = 5 is **0.036** (not 0.030; Claude re-computed 0.0356).
- The R2 SE above is likely a lower bound for K > 1 (see R2).

**What is likely (stated now so it is not read later as a surprise or a failure):**
- **R1** is the most useful result: levels near person205's (top-1 36.8%, `REP.md`), with a wide spread between people,
  on several hundred fresh clips.
- **R4:** HELPED, large (proxy +0.31 RR on HFAD-old), and uninformative about the product.
- **R2: UNCLEAR is the most likely verdict**, as for person205 and Spreadthesign (person205 plan §6; log §29b): the
  phone test (PakSign) did not move with one signer. So the product recipe most likely stays as it is.
- **R3:** open. With 4–5 held-out people it can see an effect of about 0.05–0.08 RR (middle to high case).
- With fewer than 2 TRAIN signers there is no look; only R1 is reported.

## 8. When a run is allowed (one look)

Sets may arrive one at a time over weeks. The training questions are scored **once**.

- **Intake on arrival** (§9, runbook) is allowed at any time; it uses no model.
- **"Stage 1 only" kernel (before the mid-defence), at most once before the final look:** `ctrl` × 6 seeds, scored on
  the TEST signers that have passed intake; **no PakSign, no training contrast** (about 0.4 h, §10). Descriptive (R1
  only); it is not the look and not a PakSign use. **It may run only if at least one NEW TEST signer (not person205)
  has passed intake.** With person205 as the only TEST signer it brings nothing new (his `ctrl` level is already in
  `REP.md`) and is **not run**. Today (23 Nov) the only new signer seen, person255, is TRAIN, so it cannot run yet.
  The final look's own `ctrl` runs replace its numbers.
- **The final look (the only scored look for R2–R4):** when all 11 front-angle sets have passed or failed intake, or
  on **31 Jan 2027**, whichever comes first. Arms `ctrl`, `dup_K`, `rep_K`, `one_K` (§5). It needs K ≥ 2.
- **If the look never happens with K ≥ 2** (fewer than 2 TRAIN signers passed intake by 31 Jan 2027): R2–R4 are not
  asked; only R1 is reported, from the Stage 1 kernel if it ran, otherwise from one `ctrl`-only kernel run at that date
  (if at least one new TEST signer passed intake). If neither exists, this plan reports nothing new and says so.
- **No metric before the gates (review H1).** The Kaggle wrapper of this plan (`scripts/rep12_kaggle_run.py`, to
  build) must not print any per-test-set metric: it filters the trainer's per-run result lines and the aggregate table
  out of the console and shows counts, hashes, losses and progress only. Nobody opens a run JSON, a `*_pred.csv`,
  logits or `aggregate.md` of the look before the scorer has passed its gates; the scorer's gate report prints no
  metric either.
- **A look that stops at a gate does not count ONLY if no metric of it was seen.** If any metric of it was seen (by
  anyone, in any file or console), it **counts as the look and as a PakSign use**, and there is no second look: R2–R4
  are then reported as "not answered (stopped at a gate)" and only R1 remains.
- **The look gets a dated Addendum** in this plan before its Kaggle run: the roles table, K, the K signers and the
  `one_K` rotation, m, list hashes, the grid. **PakSign:** the look is a scored use and needs a dated addendum in
  `docs/ml/PAKSIGN_TEST_PLAN.md` before the score: **Addendum 9**, the next free number on 24 Nov (PakSign has had
  seven scored uses; the arm-position experiment took Addendum 8 on 23 Nov). The look's own Addendum names the number
  that is free on that day.
- Signers or angles arriving after the look need a new plan.

## 9. Per-signer intake (Stage 0, no model): what must pass before a signer is used

Exact commands are in `docs/ml/hfad_rep_intake_runbook.md`. The role (§3) is written down BEFORE the archive is
opened. A signer is used only if all of these pass; the results are recorded in the project log and frozen in the
look's Addendum. **Every identity check is finished before the look's freeze.**

**Numeric exclusion criteria (the only reasons to exclude a signer once any kernel result of this plan has been
seen; review M10):**
- **N1** the archive does not have exactly **788** entries for this code and angle, or not **788 distinct glosses**;
- **N2** any of our **100** `hfad_gloss` words (`configs/test_pairs_100.csv`) is missing;
- **N3** any entry's model string is not `MediapipeHolisticLandmarker:1.2.3` (every entry is read), or the zip test
  fails;
- **N4** fewer than 788 of 788 clips pass `validate_clip`;
- **N5** on our 100 words: median pose found **< 0.90** of frames;
- **N6** on our 100 words: the **signing hand** (the hand whose pose wrist travels more, summed over our 100 words)
  found in a median **< 0.25** of frames (person205: right hand, 0.792; our dictionary videos about 0.42 with legacy,
  person205 plan §1);
- **N7** on our 100 words: median left or right wrist match **< 0.90** (hands swapped; person205 1.0 / 1.0);
- **N8** an identity rule of §3 (Hassan; dictionary signer as TEST: descriptive, not excluded);
- **N9 (v3; "bad frame" as widened in v3.1)** on our 100 words: more than **5** clips keep a run of bad pose frames
  that is too long to repair, or more than **5%** of the frames are bad pose frames (§9a; person255: none of his 788
  clips has a run over 15 frames, and 0.79% of all his frames are bad).

N1–N7 are checked by `scripts/analysis/rep12_archive_check.py` (`archive`, `converted`); N9 by
`scripts/rep12_fix_glitches.py` (§9a). **Before any kernel result of
this plan has been seen**, a signer may also be held or excluded by judgement after the eyeball checks (items 4, 8
below), with a dated note giving the reason. After that, judgement can only add a note.

Checks:
1. **Archive** (N1, N3): zip test; 788 entries named
   `pk-hfad-1_<gloss>_<code>_<angle>.landmarks-mediapipe-v1m2p3-holistic.json`; 788 distinct glosses; the model string
   and the description of every entry.
2. **Our words** (N2).
3. **Conversion** (N4): `scripts/hfad_rep_to_npz.py`; frame size and fps recorded.
4. **Points** (N5–N7), plus a look by eye at the QC sheets.
5. **Handedness:** left share of pose-wrist travel on our 100 words (archive check `converted`, and
   `hfad_rep_qc.py` `left_travel_share`). Left-handed signers are kept as they are in both roles (training already
   mirrors 10% of clips, `mirror_p: 0.1` in `rep_grid.yaml`); handedness is reported.
6. **Identity (points only, both sides Tasks), as person205 plan §1:** against HFAD-old, Hassan and the 16 dictionary
   signer groups (their Tasks re-extractions under `data/landmarks/tasks/`), **and against every other replication
   signer already in (person205 included)**, with the calibrated criterion of
   `scripts/analysis/hfad_rep_identity_tasks_face.py` (same / different / cannot tell), in
   `scripts/analysis/rep12_identity_face.py`. Consequences are fixed in §3.
7. **Same-sign flags** against dictionary take 1 (same / variant / different), recorded before any score; for a TEST
   signer the clean subset = words flagged `same`. Not PSL-fluent (as before). TEST signers: all 100 words by eye;
   TRAIN signers: the automatic path distance for all words plus a by-eye look at the 10 most distant (D9).
8. **TRAIN signers only:** the cut to the signing part (§5) with its trim sheets looked at by eye; fallbacks counted.
9. **Eyeball QC:** at least 3 QC sheets (12 words): points on the body and hands, the sign looks like the word, hands
   not swapped.
10. **Pose-glitch repair (v3, §9a):** run after the conversion and before items 7 (automatic distance) and 8 (the
    cut); N9 checked; a by-eye look at 3 repaired clips before and after.

## 9a. Pose-glitch repair (decision D13, settled 24 Nov 2026, before any kernel has used a new signer)

**What was seen.** In person255's files the two pose shoulders collapse to almost one point for a few frames. From
his raw JSON files: 401 of 69,559 frames (0.58%) in 134 of 788 files; 236 runs, 135 of them one frame long, the
longest 8 frames (`results/analysis_hfad_rep12/person255_front/raw_glitch_*.json`; the converted float32 copies give
400). person205: 0 of 58,440 frames. Whether a frame is a tracker fault or a real body turn is **NOT VERIFIED**.

**Why it matters.** The cut rule divides by shoulder width, so these frames look like huge movements (person255's
first cut: 1 clip with no signing found, at least 1 of 6 whole-clip fallbacks). The model's loader scales each clip
by its shoulders, so the frames reach the model as jumps of the pose points.

**Evidence gathered for the decision (24 Nov, points only, no model;
`scripts/analysis/rep12_glitch_sets.py` -> `results/analysis_hfad_rep12/glitch_sets.json`):**

| Set (all files we hold) | Files | Frames | Glitch frames | Files with a glitch | Longest run |
|---|---|---|---|---|---|
| Dictionary videos (legacy) | 106 | 34,769 | 0 | 0 | 0 |
| HFAD-old (legacy) | 100 | 4,812 | 0 | 0 | 0 |
| Hassan (legacy) | 41 | 11,950 | 0 | 0 | 0 |
| Spreadthesign (legacy) | 117 | 5,182 | 0 | 0 | 0 |
| Our videos re-extracted with Tasks | 241 | 50,100 | 2 | 2 | 1 |
| person205 (Tasks, maintainer) | 788 | 58,440 | 0 | 0 | 0 |
| person255 (Tasks, maintainer) | 788 | 69,559 | 400 | 134 | 8 |
| **PakSign (its authors' Holistic), every file we hold** | 1,279 | 132,158 | **691 (0.52%)** | 151 | 10 |

- **Hands in person255's glitch frames:** the left hand was found in 314 of 400 glitch frames and the right in 285
  (all frames: 98.9% and 98.2%). Where the hand was found in the glitch frame and in the good frame before and after,
  the wrist is usually on its path: its distance from the straight line between the two good frames has a median of
  0.003 (left) and 0.020 (right) shoulder widths, against 0.003 and 0.008 on good frames. But 9.5% (left) and 10.5%
  (right) are more than 0.25 shoulder widths off, against 0.15% and 0.16% on good frames. So most hands are right
  and about one in ten is not.

**The rule (one rule for every replication signer, in both roles; `scripts/rep12_fix_glitches.py`, to build).**
- **Glitch frame (definition unchanged since 23 Nov):** a frame that has a pose and whose shoulder width (pose points
  11 and 12 in pixels: x × width, y × height) is under **0.5** of the median shoulder width over the frames of that
  file that have a pose.
- **Swapped frame (added in v3.1, see "What the first repair showed" below):** a frame that has a pose and whose two
  shoulders are on the other sides from the file's usual ones. Side = the sign of (x of pose 11) − (x of pose 12);
  the usual side is the one most pose frames of the file have (in every one of the 3,460 files we hold it is "left
  shoulder on the picture's right").
- **Bad frame:** a glitch frame or a swapped frame.
- **Run:** consecutive bad frames. The frame just before a run and the frame just after it are its neighbours; by
  construction both have the usual side and a normal shoulder width.
- **Repair of a run of at most 15 frames** (0.5 s at 30 fps; the limit was fixed in v3, when the longest glitch run
  seen was 8 in person255 and 10 in PakSign; with swapped frames counted, person255's longest run is 15 and
  PakSign's is 10):
  each of the **75 body and hand points** (pose 33, left hand 21, right hand 21; every stored channel) of each frame
  of the run is replaced. Where the point exists in both neighbours: the straight line in time (by frame number)
  between them. Where it is missing in one or both: the value of the nearer neighbour, which may be "missing" (a tie
  takes the later neighbour). This is the loader's own rule for resampling in time
  (`rumooz_ml/dataset.py`, `resample_time`).
- **A run that touches the first or the last frame of the file** has one neighbour: every one of the 75 points is
  copied from it.
- **A run longer than 15 frames is not repaired.** It stays as downloaded and is counted (N9, §9).
- **After the repair the script counts bad frames again** in the repaired copies and reports any that are left, with
  the file names. N9 counts bad frames (glitch or swapped), before the repair.
- **Not changed:** the face points, the frame times, `vis`, the meta data, and every frame that is not in a repaired
  run. The identity check uses face points, so its results stand.
- **Copies, never the originals:** the script writes `data/landmarks/hfad_rep_fixed/<person>_<angle>/` with the same
  file names: a byte-for-byte copy of every file with no repaired run, a rewritten file otherwise, and
  `glitch_manifest.csv` (per file: frames, glitch frames, runs, repaired frames, long-run frames, SHA-256 before and
  after). `data/landmarks/hfad_rep/` is never written. The manifest's hash is frozen in the look's Addendum.
- **Used by:** the cut (`rep12_trim.py`), the automatic same-sign distance, every training and test list of this plan.
  Flags already given by eye stay as they are.
- **person205:** 0 glitch frames, so every one of his 788 repaired files must be byte-identical to the original (the
  script checks it). His frozen files and the `p205` list stay in use.
- **person255's first cut** (`configs/rep12_select_person255_front.csv`, made on unrepaired files) is replaced by a
  cut made on the repaired copies, and its trim sheets are looked at again.

**What the first repair showed (24 Nov, the builder's run of the v3 rule; points only).** With only glitch frames
treated, 115 of person255's 400 glitch frames were still glitch frames after the repair. In 84 of his 235 glitch runs
the good frame before and the good frame after had the shoulders on opposite sides, so the straight line between them
made the shoulders cross. Checked by the architect
(`scripts/analysis/rep12_swap_check.py` -> `results/analysis_hfad_rep12/swap_check.json`):

| Set | Glitch frames | Swapped frames | Swapped, not glitch | Bad frames | Bad runs | Longest bad run | Runs over 15 |
|---|---|---|---|---|---|---|---|
| Dictionary, HFAD-old, Hassan, Spreadthesign (legacy) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Our videos re-extracted with Tasks | 2 | 0 | 0 | 2 | 2 | 1 | 0 |
| person205 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| person255 | 400 | 293 | 152 | 552 (0.79% of 69,559) | 224 | 15 | 0 |
| PakSign, every file we hold | 691 | 246 | 105 | 796 (0.60% of 132,158) | 465 | 10 | 0 |

- **The collapse is the moment of switching.** The tracker gives the left shoulder as the right one for a few frames;
  the collapsed frames are where it changes over.
- **It is mostly not a real turn of the body:** in person255's 152 swapped frames that are not glitch frames, the face
  was found in 98, and in 80 of those the face keeps its usual left-right order.
- **The hands are swapped with the shoulders:** in those frames a found hand is nearer to where the OTHER hand was in
  the last good frame in 43 of 51 cases (left) and 71 of 77 (right); the left hand is not found at all in 91 of the
  152 frames and the right in 65.
- So a swapped frame gives the model the right hand as the left one. That is worse than a collapsed frame, and the
  v3 rule did not treat it.

**Result of the v3.1 rule (24 Nov; the builder's run, re-counted by the architect with his own script).**
- person205: 0 bad frames; all 788 repaired files are byte-identical to the originals.
- person255: 552 bad frames in 224 runs, in 138 files; all repaired; **0 bad frames left** (the architect's count on
  the repaired copies: 0 glitch, 0 swapped). 650 files are byte-identical copies. The original folder was not written
  (newest file 23 Nov, 16:22).
- N9 on our 100 words: 46 bad frames of 8,142 (0.57%) in 13 clips, no run over 15: pass.
- **His cut on the repaired copies** (`configs/rep12_select_person255_front.csv`), against the first cut: 11 of 100
  ranges changed; whole-clip fallbacks 6 -> 4 (Week, Tomorrow, Now, welcome); "wait", where no signing had been
  found, is now cut 24-57; "dog" 22-66; "Six" 19-51.
- **Looked at by eye (Claude, 24 Nov):** three repaired clips before and after
  (`scripts/analysis/rep12_repair_sheets.py`; chaudhary, wait, dog) and the four trim sheets of the new cut. In
  "chaudhary" the frames with left and right exchanged (27 in that clip) are gone. The 96 cuts sit on the signing
  part; 4 words keep the whole clip.

**Why hands are rebuilt too.** One in ten found hands is off its path in these frames, and telling which ones would
need a second rule with its own threshold. Rebuilding all of them moves the nine good ones by a median of 0.003 to
0.020 shoulder widths, which is nothing.

**Rejected:** (a) leave the files as they are and only report the count: the cut rule and the model would see jumps
that are in neither the dictionary videos nor person205; (b) mark the hands missing in glitch frames: it throws away
the nine in ten that are right.

**What this does not settle.**
- **The cause** (tracker fault or body turn) is NOT VERIFIED. A shoulder width under half would need a turn of more
  than 60 degrees; in a run of one frame (135 of the 236 runs) that is very unlikely to be a real movement. For the
  7 runs of 5 to 8 frames a real turn cannot be ruled out. Either way the repair draws a straight line over at most
  half a second.
- **Frames just above the limit stay (seen by eye, 24 Nov).** The frames next to a bad run are often half
  collapsed (shoulder width between 0.5 and 0.8 of the median). They are "good" by the rule, so they stay and they
  are the ends of the straight line. Example: in "wait" the shoulders stay at about 0.7 of their usual width for
  about 12 frames after the repair. The rule is not changed for this; it is a question for the blind review
  (a second, higher limit for the neighbours would be the obvious change).
- **Other tracker faults are not treated.** Seen on the trim sheets: single-frame jumps of a wrist (for example
  "elephant", "crow"), and in "House" and "nine" about ten frames in the middle of the sign in which neither hand is
  found and the pose wrists sit at the rest place ("House": checked in the original file, which has no bad pose frame
  and was copied unchanged). Whether the signer paused there or the tracker lost the arms is NOT VERIFIED.
- **PakSign has the same kind of frames** (table above; counted on every PakSign file we hold, not only the 273 test
  clips). Its files are **not** repaired in this plan: its test list is frozen by its own plan, both arms of R2 see
  the same PakSign files, and scoring a repaired PakSign would be a new scored use with a new question. It is
  recorded as a lead for the phone gap, nothing more. **Its size is small:** of the 273 PakSign TEST clips, 21 hold
  a glitch frame (61 of 27,243 frames; 13 of the clips are person P2's, 6 are P4's, 2 are P5's, none P1's or P3's;
  longest run 4; `scripts/analysis/rep12_glitch_paksign_test.py`, points only, no prediction read). So it can touch
  at most 21 of 273 test clips.
- **The product.** The dictionary videos (legacy points) have no such frame, so today's training data needs no
  repair. Whether the phone's own tracker makes such frames is NOT VERIFIED; PakSign suggests a phone pipeline can.

## 9b. Points the plan left open, fixed with the builder (v3.1, 24 Nov 2026, before any run)

The builder of the scripts listed where the plan did not say enough. The architect accepts these readings; the code
(`scripts/rep12_common.py`, `rep12_make_sets.py`, `rep12_stats.py`, `rep12_kaggle_run.py`) follows them.

1. **Intake status file.** `configs/rep12_intake.csv` (person_code, angle, intake READY / EXCLUDED / PENDING, same_as
   "" / hassan / dictionary / hfad, scored_in_kernel, note) is the machine-readable record of §9. The architect fills
   it in when a signer's intake is finished. A signer with a roles row and no intake row counts as PENDING: he is
   left out and named in the design notes. An intake row with no roles row is refused.
2. **Minimum split (§3).** "Nearest 0.40 on the larger side" means the side that has to give a signer up. A switch
   that would break the other minimum is not made. person205's group, locked signers and anyone matched to Hassan
   never switch.
3. **Identity groups.** K counts people, not recordings. A TRAIN group with several recordings trains only its
   smallest-u member. A TRAIN signer matched to Hassan is dropped from training and is not a test person. A "new TEST
   signer" excludes person205's group and anyone matched to Hassan.
4. **`one_K` in the grid.** The trainer cannot run different seeds per condition, so each rank is its own condition
   (`one_<K>_r<r>`), run only on its seeds (seed s uses rank (s mod K) + 1). The GPU hours of §10 do not include the
   extra data loading of this and are not re-measured.
5. **Names and row order.** Arms are `dup_<K>`, `rep_<K>`, `one_<K>_r<r>`. Repeated rows are written as blocks, words
   in word-id order inside each block.
6. **Stage 1 kernel test sets:** `hfad`, `p205` and the new TEST signers; no Hassan, no PakSign. Its reproduction
   check uses `hfad` and `p205`.
7. **Addendum numbers.** The scorer takes the look's Addendum heading as an argument. The PakSign addendum number is
   the one that is free on the day of the look (9 today) and is checked against the code before the freeze.
8. **R3 / R4, per person.** "d_s" is one held-out person's difference; SE_s is a word bootstrap plus that person's
   seed variance, with no floor.
9. **Bootstrap.** The headline family without person205 reuses the same draws of people; replicates in which only
   person205 was drawn are left out and counted.
10. **Same-sign flags.** person205's come from `configs/rep_select.csv`; every other signer's from his own
    `same_sign_flags.csv`. A group uses its first member's flags.

## 10. GPU budget

Rate from the person205 grid: 42 runs with 200 / 300 / 300 / 200 / 200 / 300 / 300 nominal rows × 6 seeds = 10,800
row-runs in 3.41 h (run 2, log §34e), so about **0.000316 h per training row per run** (4 runs side by side on a T4).
**Overhead +6.5%:** run 1 of the same grid took 3.63 h (3.63 / 3.41 = 1.065), measured by the reviewer; added to every
figure below. Assumption, NOT VERIFIED: time grows in proportion to training rows (200 epochs each); scoring the extra
test sets costs little.

| K | row-runs: `ctrl` 6 × 200 + 3 arms × 6 × (200 + 100K) | hours at the run-2 rate | hours with +6.5% |
|---|---|---|---|
| 2 | 1,200 + 7,200 = 8,400 | 2.65 | **2.82** |
| 3 | 1,200 + 9,000 = 10,200 | 3.22 | **3.43** |
| 4 | 1,200 + 10,800 = 12,000 | 3.79 | **4.04** |
| 5 | 1,200 + 12,600 = 13,800 | 4.36 | **4.64** |
| 6 | 1,200 + 14,400 = 15,600 | 4.93 | **5.25** |

Stage 1 only kernel: 6 × 200 = 1,200 row-runs, about **0.40 h** with the overhead.

- **The look is ONE kernel** for every K up to the cap of 6 (at most 5.25 h, under the 7 h hard stop), so every
  contrast shares one Kaggle environment.
- **Budget:** Kaggle gives 30 GPU hours a week per account, two accounts. The look (≤ 5.25 h), the Stage 1 kernel
  (0.40 h) and one repeat if a gate stops the look with no metric seen (≤ 5.25 h) total at most about 11 h. The
  12-hour Kaggle session limit is NOT VERIFIED; the 7 h hard stop keeps the kernel under it.

## 11. Guards and freeze

- **Code bundle pre-flight (required).** Before any upload: `scripts/kaggle_preflight.py --zip <bundle> --grid <grid
  yaml> --reference <a ctrl run JSON of the person205 grid>` must exit 0. It rebuilds the `data_hash` the run will
  record from the files inside the zip, names any file whose line endings differ from the reference, and checks that
  GIT_COMMIT is a clean commit whose tracked files equal the zip's. Its output goes into the look's Addendum. (Tested:
  it reproduces `8f9ea3ffc3cc` for the current bundle and `57a32170c679` with an LF overrides file;
  `tests/test_kaggle_preflight.py`.)
- **Bundle from git, not the working tree** (log §34d lesson). `git archive` follows `core.autocrlf` (VERIFIED 23 Nov:
  with this machine's `core.autocrlf=true` it writes `configs/split_overrides.csv` with CRLF, 2,002 bytes; with
  `false` or `input`, LF, 1,975 bytes). The root `.gitattributes` (D10) now pins the three hashed files to CRLF; the
  pre-flight stays required.
- **No metric before the gates** (§8, review H1): the wrapper hides per-test-set metrics; nobody opens run JSONs,
  prediction files, logits or `aggregate.md` before the scorer has passed its gates.
- **Reproduction gate:** `ctrl` against the person205 grid's `ctrl`
  (`results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/`), with the person205 plan §7 fallback ("approximate"
  if logits differ but list hashes, settings, data hash and code are as frozen; stop if a list hash or setting
  differs).
- **Leak guard by person, not by file name.** No clip of a TEST person (any angle, any identity-group member) is in
  any training list; no TRAIN signer is in a test list; checked by (test set, full relative path) as in the person205
  plan, plus a person-level check against `configs/rep12_roles.csv` (`role`, `identity_group`). HFAD-old, person205
  and every replication signer share file names, so names alone prove nothing.
- **No silently smaller test set:** the run refuses to start unless every test set has exactly its frozen clip count
  and every file's SHA-256 matches.
- **The scorer refuses to run** unless the look's Addendum exists and every frozen hash matches (as `rep_stats.py`);
  it refuses an R3 / R4 verdict with fewer than 3 held-out people.
- **Freeze list of the look's Addendum** (before its Kaggle run): the commit of this text; `configs/rep12_roles.csv`
  with u values, groups and the time each role was written; per signer: archive name, size, raw SHA-256 AND the
  freeze-convention SHA-256 (Addendum 1 of the person205 plan hashed his binary archive after CRLF → LF: `eb1631c6…`,
  while its raw SHA-256 is `9cae3920…`, both computed 23 Nov by `rep12_archive_check.py`), the converted npz and
  manifest, **the repaired copies' `glitch_manifest.csv` (§9a) and the repair script**, QC stats, identity verdicts,
  same-sign flags, trim selection; all lists; the grid YAML; the wrapper, the scorer and their tests; the pre-flight
  output; checkpoint J's hash; the PakSign Addendum (number 9 if no other use comes first); Kaggle dataset versions.
  The Stage 1 kernel, if run, gets the same kind of Addendum (without PakSign) before it runs.
- **Hashes** as in every earlier freeze: SHA-256 after CRLF → LF for text (`rep_common.text_sha256`).
- No frozen file of an earlier plan is edited. New files only. person205's frozen files are never regenerated
  (the person205 scripts write to fixed paths: see the runbook).
- **Smoke test before the freeze (review M12):** one local CPU run, 1 epoch, of `dup_K` and of `one_K` (the arms with
  repeated rows inside one extra list), counting the clips actually trained on (`n_train`, `n_extra_train` in the run
  JSON): it must be 191 + 100K (2-shot draw after the duplicate-take rule, plus the list's rows). Scores not used or
  looked at.

## 12. What this cannot tell

- **One studio.** All replication people were recorded by one lab with one set-up and extracted by one person with
  one extractor. R3 / R4 say "new people of this lab". Only R2 speaks to other labs, and its test sets are small
  (Hassan 41 clips, one person; PakSign 5 people, 11 words).
- **People and distinct clips together.** R3 changes the number of people and the number of distinct clips at once
  (§2).
- **A visible resting hand** (person205 plan §8). Replication recordings show the non-signing hand while it rests
  (person205: left hand found in 92% of rest frames), as do Hassan (97%) and PakSign (71%), while HFAD-old (3%) and our
  dictionary takes (21%) mostly do not (`REP.md` hand presence; person205 plan §4). So `rep_K` could gain on Hassan and
  PakSign (R2) by learning what a resting hand looks like, not by adding people. In R3 both arms have it, so it cancels
  there. The one- / two-handed split and the hand-presence table are reported to show this.
- **HFAD sign forms.** Every replication person signs HFAD's forms, which differ from our dictionary in about half the
  words for person205 (46 same, 49 variant, 5 different; person205 plan §1). R4 mostly measures learning those forms.
- **Who the people are** rests on points only; there are no videos.
- **Phone recordings** by many signers still decide the product; PakSign stays the only phone test.
- **Tasks vs legacy at test time:** replication levels are on Tasks points (about 0.015 RR below legacy, `REP.md` Q1).
- **Same-sign flags are not a PSL-fluent check.**
- **Front angle only.** Other angles are a different question (and a TEST person's other angles stay out of
  training).
- **No dose-response.** v2 asks K people vs one, not how the gain grows with k.
- With several questions, only R2 and R3 are primary; R1 is descriptive.

## 13. If something does not work

- **The maintainer sends fewer people than expected:** with fewer than 2 TRAIN signers by 31 Jan 2027 there is no
  look; only R1 (§8). With fewer than 3 held-out people, R3 / R4 are descriptive.
- **A signer fails intake:** recorded with the reason (N1–N8, or a judgement note before any kernel result), before any
  score; the others go on. Its role stays recorded.
- **The pre-flight fails:** do not upload; fix the named file's line endings (or rebuild from git), rebuild, re-run.
- **A gate stops the look:** if no metric was seen, it is not scored and does not count: find out why, Addendum, run
  again (person205 plan Addendum 2 pattern). If any metric was seen, it counts as the look (§8).
- **A Kaggle session is cut:** the grid resumes inside the same kernel version; if the image changes mid-way, the
  whole kernel is run again (person205 plan §9).
- **GPU budget short:** lower K (smallest-u signers kept) before anything else; record it in the Addendum before the
  run.

## Decisions (23 Nov 2026; still DRAFT, not a freeze)

Taken by Claude as the architect, under Ali's delegation of 23 Nov 2026 ("you have full autonomy"); v2 applies the
architect's decisions on the blind review. Ali can overrule any of them until the look's Addendum freezes the plan.

| # | Decision |
|---|---|
| D1 | **Taken and done:** the role rule of §3 (salt `rumooz-hfad-rep12-roles-v1|`, 13 hex digits, threshold 0.40) was committed in `eeb6f13` (15:07 PKT) before any other archive name was known; unchanged in v2. person255 (seen 16:09 PKT) is TRAIN by it. |
| D2 | TEST share 0.40. |
| D3 | person205 is TEST (his identity group always TEST): counted in the R3 / R4 contrasts; his R1 level shown as "seen before" and left out of the R1 headline. |
| D4 | No Tasks-dictionary (`_t`) arms. |
| D5 | **Changed in v2:** no dose arms. Arms `ctrl`, `dup_K`, `rep_K`, `one_K`; `one_K` rotates over the K signers by seed. |
| D6 | Strict role rule: R2 = HELPED, **and** `rep_K` − `ctrl` > 0 in both Hassan and PakSign, and no top-1 harm. |
| D7 | **Changed in v2:** one "Stage 1 only" kernel, at most once before the final look, only if at least one new TEST signer passed intake (not run with person205 alone). |
| D8 | **Changed in v2:** no Look 1. One final look when all 11 front-angle sets are through intake, or on 31 Jan 2027, whichever is first. |
| D9 | Same-sign review: all 100 words for TEST signers, the 10 most distant words for TRAIN signers. |
| D10 | **Applied:** a root `.gitattributes` pins `configs/split_overrides.csv`, `configs/test_pairs_100.csv` and `configs/test_subsets.json` to CRLF in the working tree (checked: git reports no change; index stays LF; sizes 2,002 / 12,714 / 2,143 bytes). The pre-flight stays required. |
| D11 | **New in v2:** K = min(TRAIN signers through intake, 6), the smallest-u signers; one kernel. |
| D12 | **New in v2:** z = 1.645 (one look). R3 / R4 verdicts need at least 3 held-out people. |
| D13 | **New in v3, widened in v3.1 (24 Nov):** bad pose frames (shoulder width under half the file's median, or shoulders on swapped sides) are repaired in copies of every replication signer's files, in both roles: the 75 body and hand points are rebuilt from the good frame before and after, runs of at most 15 frames; longer runs stay and are counted (N9). The cut and all lists use the repaired copies. PakSign, Hassan and HFAD-old are not touched (§9a). |
| D14 | **New in v3.1:** the builder's choices of §9b are part of the plan. |

## To build before the first kernel (new files only)

Done (23 Nov): `scripts/rep12_common.py` (intake paths and roles), `scripts/rep12_trim.py`,
`scripts/analysis/rep12_identity_face.py`, `scripts/analysis/rep12_review_sheets.py`,
`scripts/analysis/rep12_same_sign.py`, `tests/test_rep12_intake.py`;
`scripts/analysis/rep12_archive_check.py` (role, archive and converted-set checks N1–N7; v2 reads every entry's
model string, requires 788 distinct glosses and checks the signing hand) with `tests/test_rep12_archive_check.py`;
`scripts/kaggle_preflight.py` with `tests/test_kaggle_preflight.py`. Done (24 Nov):
`scripts/analysis/rep12_glitch_sets.py` (the evidence table of §9a).

Done (24 Nov, by a builder; 107 tests pass on made-up signers and grids, re-run by the architect):
`scripts/rep12_fix_glitches.py` (§9a; N9) with `tests/test_rep12_fix.py`; the cut and the automatic same-sign
distance re-run on person255's repaired copies; `scripts/rep12_common.py` (experiment part),
`scripts/rep12_make_sets.py`, `scripts/rep12_stats.py`, `scripts/rep12_kaggle_kernels.py`,
`scripts/rep12_kaggle_run.py`, `tests/test_rep12.py`; `configs/rep12_intake.csv` (person205 and person255 READY).
On the real signers `rep12_make_sets.py --check` answers "no look: 1 TRAIN people and 0 new TEST people", as it
should today.

**Still to do before the freeze:** (1) a blind review of v3 and v3.1; (2) the independent scorer check (a second
implementation of §6 run on the same made-up grids, as for person205 and the arm experiment); (3) the smoke test of
§11 (one local 1-epoch run of `dup_K` and `one_K`, counting clips), which needs at least 2 TRAIN signers; (4) the
Kaggle wrapper has only been tested offline: its console filter on sample lines, the bundle path on an existing
grid. Nothing has been run on Kaggle.

The original to-build list, kept for the record: `scripts/rep12_make_sets.py` (lists, with repeated rows for `dup_K` / `one_K`, §5),
`scripts/rep12_kaggle_kernels.py` (bundle from `git archive <commit>`, then the pre-flight must exit 0),
**`scripts/rep12_kaggle_run.py`** (the wrapper: set-up checks as `rep_kaggle_run.py`, and it must **filter every
per-test-set metric** out of the console, keeping counts, hashes, losses and progress only; review H1),
`scripts/rep12_stats.py` (the scorer; crossed bootstrap over words and people; refuses R3 / R4 verdicts below 3
people; prints no metric when it stops at a gate), `tests/test_rep12.py`; and an independent scorer check, as for
person205. The runbook lists what each generalises.

## Review log (v1 -> v2)

Blind review of v1 (commit `eeb6f13`), 23 Nov 2026: **"FIX FIRST"**. The architect accepted the reviewer's "simplest
design" and decided every point below; v2 (this text) applies them. The §3 hash rule is unchanged byte for byte.

- **Simplest design (accepted):** one scored look for the training questions (the final look); Look 1, the dose arms
  and R5 deleted; z back to 1.645, so R2's threshold is 0.0557 and its 80% power 0.0844 as in `REP.md`; the R3 table
  recomputed at 1.645 (§7). Before the mid-defence only the Stage 1 kernel, at most once and only with a new TEST
  signer (§8). Final look when all 11 sets are through intake or on 31 Jan 2027. K = min(TRAIN through intake, 6),
  smallest u. GPU time for K = 2..6 with the reviewer's +6.5% overhead, one kernel under the 7 h stop (§10). §2 and
  §7 now say that R1 and R3 are the main value and that R2 is the product gate, most likely UNCLEAR.
- **H1, metrics could be seen before the gates:** the wrapper must filter per-test-set metrics from the console; no run
  JSON, prediction file, logits or `aggregate.md` is opened before the gates pass; a stopped look counts (as the look
  and as a PakSign use) if any metric was seen (§8, §11, to-build `rep12_kaggle_run.py`).
- **H3, R3 over-claimed "only the number of people differs":** reworded: K people's K × 100 distinct clips vs one
  person's 100 clips repeated K times (§2, §12). `one_K` rotates by seed: rank (s mod K) + 1 by u (§5).
- **H4:** covered by the cap K ≤ 6 (§5, §10).
- **M5, the product rule did not require a gain over `ctrl`:** added: `rep_K` − `ctrl` > 0 in both Hassan and PakSign
  (§6, D6).
- **M7, roles and identity:** locked roles once used in any kernel; later matches inherit the locked role; person205's
  group always TEST; transitive groups; "cannot tell" against a dictionary signer group recorded and reported, no
  role change (§3).
- **M8, the minimum-split fallback could switch a scored signer:** only signers never scored in any kernel may switch
  (§3).
- **M9, verdicts with too few held-out people:** R3 / R4 verdicts need at least 3 held-out replication people;
  otherwise descriptive (§6, scorer).
- **M10, exclusion by judgement after seeing results:** once any kernel result has been seen, only the numeric
  criteria N1–N8 can exclude a signer (§9).
- **M11, the hand check used the better-found hand:** `rep12_archive_check.py` and §9 now use the signing hand (more
  pose-wrist travel over our 100 words). On person205: right hand, 0.792 (unchanged verdict). Tested on synthetic sets
  where the resting hand is found and the signing hand is not.
- **M12, repeated rows in one extra list:** `rumooz_ml/extra_train.py` and the functions it calls keep repeated rows
  (lines cited in §5; confirmed by the person205 grid's `dup_t` run, 300 rows trained from 191 distinct clips). The
  smoke test now runs `dup_K` and `one_K` and counts the clips (§11).
- **Low:** `configs/rep12_roles.csv` gained `angle` and `identity_group` columns (the two existing rows' content
  kept) and the runbook matches its columns; the PakSign text says six uses, next Addendum 8; the status text says
  person255 was seen at 16:09 PKT, after the rule, TRAIN; the visible-resting-hand confound is in §12; the archive
  check reads the model string of every entry and requires 788 distinct glosses; "cannot be gamed" softened to the
  commit-order argument (§3); R1's family mean is reported without person205 (headline) and with him; what happens if
  the look never happens (§8, §13); the reviewer's power caveats (§7).
- **H2 and M6 (added by the architect, who read the review):** H2 was "Look 1's date trigger allows a scored look
  with 2 TRAIN signers, which §7 says is not worth reading, and it uses up a look and a PakSign use". M6 was "R5's
  only rule needs the k = 1 dose, which the budget fallback drops". Both are removed by the simplified design: there
  is no Look 1 and no R5.

## Review log (v2 -> v3, 24 Nov 2026)

No review yet: v3 is the architect's own change and gets a blind review before the freeze. Changes:

- **D13 settled (§9a, §9 item 10 and N9, §4, §5, §11, the decisions table).** It was an open item of v2, found at
  person255's intake on 23 Nov, when no kernel had used a new signer. The decision was taken on 24 Nov with points
  only: the count of glitch frames in every set we hold and the behaviour of the hands in person255's glitch frames
  (`results/analysis_hfad_rep12/glitch_sets.json`). No model was run and no score was looked at.
- **New fact recorded:** PakSign's files hold the same kind of frames (691 of 132,158 frames, 151 of 1,279 files). They
  are not repaired in this plan (§9a).
- **PakSign use count:** seven scored uses, Addenda up to 8; the look needs Addendum 9 if no other use comes first
  (§4, §8, §11).
- **§3:** person255's archive had been on the release page since 19 Nov; the rule's protection is that we had not
  looked (project log §35i), said openly.
- **Status text:** person255's intake is done; the release still holds two signer archives on 24 Nov.
- Not changed: the role rule, the questions, the arms, every decision number of §6, the one look of §8.

## Review log (v3 -> v3.1, 24 Nov 2026)

No review yet (see above). Changes, all made before any kernel has used a new signer and with points only:

- **§9a widened to swapped frames.** The builder ran the v3 rule on person255 and reported that 115 of his 400 glitch
  frames were still glitch frames afterwards, because in 84 runs the two neighbours had the shoulders on opposite
  sides. The architect confirmed it with his own count (table in §9a) and added "swapped frame" to the rule. The limit
  of 15 frames, fixed in v3, is unchanged; person255's longest run of bad frames is exactly 15.
- **§9b added:** ten points the plan had left open, as the builder read them.
- No model was run and no score was looked at between v3 and v3.1.
