# Track A: independent review (28 Oct 2026)

Scope: M4 (ASL pretraining), M6a (ASL + M5 tricks, Hassan check), M6 controls, M6 J / J-noaug (joint ASL + ISL
pretraining), M7 (role flip, INCLUDE borrowing), plus the earlier M4/M5 review. Read-only: nothing outside this folder
was changed, no Kaggle run was started.

How it was checked:
- `review_trackA.py` is written from scratch. It does not import `m3_stats.py`, `m6_stats.py`, `m7_stats.py` or
  `scores.py`. It reads only the raw per-run files (`<run>.json`, `__pred.csv`, `__logits.npy` and the `__hassan__`
  versions) and the test definitions in `configs/`.
- `product_check.py` loads the saved J weights on CPU. It re-scores the local HFAD and Hassan landmark files, stress-tests
  the input and measures size and speed.

Outputs in this folder:

| file | content |
|---|---|
| `integrity.md` / `.json` | per-run integrity, provenance, leakage, claims vs recomputed, Holm sensitivity, lesson-of-k, M7 prior shift |
| `claims_check.csv` | 71 numbers from the findings files vs recomputed |
| `accuracy.csv` | every group × shots × test × subset × metric, with per-seed values |
| `contrasts.csv`, `contrasts_vs_repo.csv` | own paired tests, and a comparison with the repo's 182 contrasts |
| `holm_families.csv` | Holm under the repo's families and under wider single families |
| `lesson.csv`, `lesson_category.csv` | lesson-of-k (exact + Monte Carlo); lessons = real dictionary categories |
| `m7_prior_shift.csv` | share of guesses on the extra-trained classes, closed-set re-scoring |
| `seed_ensembles.csv`, `exploratory_signer_attractors.csv` | post-hoc extras |
| `product_check.md` / `.json` | J size, FLOPs, latency, re-scoring, frame-rate and clip-trim stress tests |

## Bottom line

- **The numbers are right.**
  - All 71 headline numbers I checked match the raw prediction files exactly.
  - All 182 repo contrasts match mine: same differences, permutation p within Monte Carlo error.
  - Lesson-of-k values match to 0.1 points (all 80 rows that have a repo counterpart).
  - The saved J weights reproduce 100% of the saved predictions when re-scored on CPU.
- **No direct leakage.**
  - No HFAD or Hassan clip is in any training set, except the two M7 arms that add them by design.
  - Those two arms' scores on their own training signer are excluded from the analysis.
  - Pilots never score a test clip.
  - The subsets and the M7 word list were fixed before results.
- **The weak points are in what the numbers are taken to mean:**
  - Both test sets have been used to choose the recipe.
  - Two attribution claims in FINDINGS_J are stronger than the design allows.
  - One "significant on both signers" sentence depends on the Holm family.
  - The M7 role-flip gain is inflated by a class-prior shift of the same kind M7 diagnosed for INCLUDE.
- **J stays the right product candidate.** It is ahead of `asl_stgcn_C` in all 8 top-1 cells (2 signers × 2 shot
  levels × all/clean). It is also robust to a 10–15 fps landmark rate and to sloppy clip boundaries. Its size of 2.9 M
  parameters and about 3 GFLOPs per sign is easily phone-sized. But how far ahead it is, and why, is not established.

## 1. Verdict on each Track A claim

Top-1 % unless stated, 2 examples per word unless stated. "Recomputed" = from the raw per-run files.

| # | Claim (source) | Verdict | Recomputed evidence |
|---|---|---|---|
| A1 | ASL-pretrained ST-GCN is far better than the ISL models on HFAD; the M3-protocol re-run reproduces M4 exactly (FINDINGS_d, m6a) | **Holds** | asl_stgcn HFAD 39.0 all / 56.2 clean (= M4). Hassan 24.4 / 42.6. |
| A2 | On Hassan the ASL model is only level with the best ISL model (m6a) | **Holds** | asl_stgcn_C 25.2 vs include_slgcn_C 26.8 (Hassan all). |
| A3 | M5 rungs B / C do not change ASL top-1 (m6a) | **Holds** | asl_stgcn_C − asl_stgcn: HFAD −1.7 to +2.8; Hassan −0.8 to +9.3; all p ≥ 0.5. |
| A4 | J is the strongest model, level with or ahead of asl_stgcn_C everywhere (FINDINGS_J) | **Holds (point estimates)** | Ahead in 8/8 top-1 cells: HFAD all +10.0 / +7.0 (1 / 2 shots), clean +11.1 / +8.3; Hassan all +15.4 / +9.8, clean +25.9 / +9.3. Top-5 within −1.9 to +9.8. |
| A5 | J is "significantly ahead at 1 example per word on both signers" (FINDINGS_J.md:62) | **Does not hold** under a consistent family | HFAD all 1-shot: raw p 0.002, Holm 0.003 (repo family) / 0.010 (6-family) / 0.014 (one family of 8 for the J-vs-ASL question): **holds**. Hassan all 1-shot: raw p 0.011, Holm 0.045 / 0.068 / 0.080: **not robust**. The file's own end note says so; line 62 was not corrected. |
| A6 | J beats include_slgcn_C by +20 to +35 on HFAD (Holm p ≤ 0.002); +8 to +30 on Hassan, not significant | **Holds** | HFAD +19.7 to +35.4 (Holm ≤ 0.002). Hassan +8.1 to +29.6 (Holm 0.08–0.36). |
| A7 | "The extra ISL data drives the HFAD gain" (FINDINGS_J.md:90) | **Does not hold as stated** | J-noaug − asl_stgcn_C on HFAD all: +7.0 (raw p 0.022, Holm 0.11) / +5.3 (p 0.13); clean +6.2 / +6.9 (p ≥ 0.23). It is not significant, and it is confounded with the pretraining schedule (§4). |
| A8 | "The brakes carry the gain over to the second signer" (FINDINGS_J.md:90) | **Holds with caveat** (trend) | J − J-noaug on Hassan: all +14.6 / +12.2, clean +24.1 / +18.5. 12 words better vs 3 worse (1-shot), raw p 0.028, Holm 0.14–0.88. "Brakes" = augmentation and weight decay together, one run each, so the two cannot be separated. |
| A9 | Lesson-of-10 values for J / J-noaug / asl_stgcn_C / include_slgcn_C (FINDINGS_J, m6a) | **Holds** as arithmetic; **optimistic** as an app estimate | Exact = Monte Carlo = repo: J 64.6 / 83.0 (HFAD all / clean), 60.8 / 88.2 (Hassan). Lessons made of real dictionary categories (numbers, colours, family …) give J **61.4% (HFAD) and 57.4% (Hassan)**, against 68.1 / 65.6 for random lessons of the same sizes. |
| A10 | M7: adding Hassan raises HFAD on his 41 words by +15.4 top-1 / +16.3 top-5. "Adding one signer raised the other signer's accuracy … by about 15 points" (FINDINGS_M7.md:61) | **Holds with major caveat**; the general sentence **does not hold** | The numbers are exact. But the arm gives those 41 classes 3 clips instead of 2: the share of all HFAD guesses landing on them rises from 41% to 59%, and from 19% to 32% among the other 59 words' clips. Scored as a 41-way closed set (prior removed), the gain is **+5.7 (CI −6.5 to +17.9, p 0.45)**. The other direction (+HFAD, tested on Hassan) is +4.9 (n.s.). As a 41-way closed set it is +11.4 (CI +0.8 to +22.8, p 0.075). In one family of the 4 primary E1 tests, nothing survives Holm (best 0.062). |
| A11 | Plain INCLUDE borrowing over-guesses the borrowed words and hurts Hassan; do not ship it (M7) | **Holds** | Share of guesses on the 45 borrowed classes: HFAD 40 → 72%, Hassan 55 → 89%. Hassan all −15.4, full −18.8, clean −35.2. |
| A12 | "Scored among the 45 borrowed words only, which removes that pull: Hassan −18.1" (FINDINGS_M7.md:53) | **Does not hold** | Only 24 of the 45 borrowed words are on Hassan's test. The other 21 borrowed classes still act as magnets. Closed over the 24 that are on his test: **−1.4 (CI −13.9 to +11.1)**. The Hassan loss is explained by the prior shift; there is no evidence that ISL clips damage discrimination. HFAD: +5.9 (n.s.), as reported. |
| A13 | The M7 control reproduces M6a rung C exactly | **Holds** | Same 191 training clips, identical top-1 / top-5 lists. Logits differ by at most 0.09 (GPU non-determinism). The `data_hash` differs (57a32170c679 vs 8f9ea3ffc3cc), cause unexplained. |
| A14 | Epoch budgets come from a pilot that never saw HFAD or Hassan (all files) | **Holds**, but the pilot carried no information | J and J-noaug pilots: 100.0% at 200, 400 and 600 epochs. The M6a pilot: ≥ 99.5%. 200 is in effect a default. |
| A15 | M6 controls: pipeline effect small; language at equal size large on HFAD and nil on Hassan; data size large (CONTROLS.md) | Not fully recomputed (outside the requested list); **holds with caveat** | One pretraining run per control. "Language" = the whole dataset style. CONTROLS.md:51 says "28-point clean-word lead", but asl_stgcn − include_stgcn on clean words is 56.2 − 13.2 = 43 points, which is what the three steps add up to (6.2 + 21.5 + 15.3). |

## 2. Problems, ranked by severity

### High

1. **Both test sets have been used to choose the recipe, so neither is held out any more.**
   - About 25 pretraining / fine-tuning configurations, each at 1–2 shot levels, were scored on the same 141 test clips (HFAD 100 + Hassan 41) between M3 and M7. J was chosen as the winner.
   - Hassan was introduced as a second opinion, then used to steer the design (the M6a "Hassan check" led to J).
   - The hand-dropout augmentation was motivated by an analysis of HFAD errors (FINDINGS.md, "Possible shortcut").
   - None of this is a bug. But J's 44% (HFAD all) and 35% (Hassan all), and its margin over the alternatives, are optimistic estimates (winner's curse).
   - The first unbiased number will come from signers who played no part in any decision. See experiment 1 in §8.

2. **The J-vs-ASL attribution is confounded** (FINDINGS_J.md:90), and pretraining noise is unmeasured.
   - `asl_stgcn` comes from an early-stopped run: it stopped at epoch 88 with patience 20, and the checkpoint is from epoch 68, at learning rate 4.0e-4 of a 120-epoch cosine schedule.
   - J and J-noaug ran all 120 epochs, with checkpoints from epoch 113 at learning rate 8.5e-6. They were also selected on the mean of GISLR and INCLUDE validation, not GISLR alone.
   - So J-noaug − asl_stgcn_C mixes four things: ISL data, a fully annealed schedule, a different selection rule and a second output head. J − J-noaug mixes augmentation and weight decay.
   - Fine-tuning is identical across the three. I checked that `train_cfg`, the loader and the data options are equal; only the checkpoint differs. All differences therefore come from pretraining.
   - Each pretraining arm was run once, with `deterministic=False` and AMP (`scripts/asl_pretrain.py:476`). The CIs cover word sampling and fine-tuning seeds, not the pretraining run.

3. **The M7 role-flip effect is inflated by a class-prior shift** (FINDINGS_M7.md:27, 35, 61).
   - "+Hassan" gives his 41 words 3 clips each, and the others 2. The model then sends 59% of all HFAD guesses to those 41 classes, against 41% before.
   - With the prior removed, the gain on his words is +5.7, not significant.
   - The headline "about 15 points" is the larger, prior-inflated direction. The symmetric arm (+HFAD → Hassan), which adds one clip to every class, gives +4.9.
   - The README-level conclusion ("more signers is the right direction") is plausible and consistent with both arms. These data do not establish it.

### Medium

4. **Significance depends on the family chosen.**
   - The same J-vs-asl_stgcn_C test sits in two Holm families with different adjusted p: 0.045 in "joint", 0.068 in the J-noaug family of 6.
   - FINDINGS_J.md:62 keeps the stronger wording, and the note at the end of the file contradicts it.
   - Families are defined per test × subset × metric, so nothing is corrected across subsets, metrics or signers. Only the M7 families were written down before the results.
   - Under one family for the question "is J better than asl_stgcn_C?" (top-1, all + clean, both signers, both shot levels; 8 tests), only HFAD all at 1 shot survives (Holm 0.014).

5. **The HFAD-informed bottom-crop range is still in every Track A model.**
   - The range 0.8–2.2 shoulder widths comes from where the image edge lies in the HFAD videos. It is hard-coded in the J pretraining preset (`scripts/asl_pretrain.py:486`).
   - It is also in every rung-B/C config (`configs/experiments/m6a_grid.yaml:49`, `m6_joint_grid.yaml:49`, `m7_grid.yaml:57`) and is the `TrainConfig` default (`rumooz_ml/train.py:78`).
   - The earlier review flagged it for M5. The only PSL-only-range check (include_dpc rung B) was never repeated for rung C or J, and FINDINGS_m6a / J / M7 do not mention it.
   - It is label-free and probably small (−1.7 / −1.4 points in the one ablation), but it means HFAD is not a clean test of the augmentation.

6. **The M7 closed-set check is misdescribed** (FINDINGS_M7.md:53). It does not remove the prior shift on Hassan (see A12).

7. **The evidence is not in git.**
   - 442 result files are untracked: every per-run JSON, `__pred.csv`, `__logits.npy` and `__model.pt`, the pilots and the pretraining logs and histories. Only aggregates and analysis outputs are committed.
   - So no statistic can be reproduced from a clone.
   - The J weights exist only on this D: drive and in two Kaggle accounts (`wania1`, `alifsayali`). Details in §5.

8. **Lesson-of-k as an app estimate is optimistic.**
   - Lessons are random draws. Real lessons group similar words (numbers, colours, pronouns), and those are harder: J scores 6–8 points lower on category lessons, with pronouns 27% and colours 50% on HFAD.
   - The "clean" lesson values also remove the unclear words from the distractor pool.

9. **Dictionary signer and word are confounded.**
   - Each of the 100 words is signed by one of about 16 psl.org.pk signers (`results/analysis_m3/psl_signer_visual.csv`).
   - Exploratory, post-hoc: on Hassan, 46–58% of the ASL-based models' wrong guesses (J 48%) go to the 25 words signed by one dictionary signer, `woman_A`, against 25% of classes. Most of these are not same-category confusions (5 of 38 for J). On HFAD there is no such pull.
   - This may be a recording-style shortcut. Several signers per word is the fix.

### Low

10. The epoch pilot is at its ceiling, so "chosen by the pilot" really means "default 200" (A14).
11. CONTROLS.md:51 says "28-point clean-word lead"; it is 43 points (A15). CONTROLS.md is still marked "interim". `docs/ml/M6_pretraining_controls.md:66` points to a `FINDINGS_M6.md` that does not exist.
12. Two small inconsistencies around `extra_train`:
    - `rumooz_ml/extra_train.py:23` says the run JSON lists `extra_train_sources`. The code writes `extra_train_name` and `extra_train_hash` (`rumooz_ml/train.py:554`).
    - The committed `results/kaggle_rumooz-m7/results/m7_grid/aggregate.md` shows unlabelled 100% rows for the arms scored on their own training signer. The analysis drops them correctly.
13. `data_hash` hashes file sizes and raw CSV bytes. M7 and M6a differ although their training clips are identical, so the hash is not a reliable data-version fingerprint.
14. FINDINGS_M7.md:35 says "every effect points the same way". HFAD clean top-5 went down 1.4 points.
15. J-noaug's GISLR input came from a different Kaggle prep run (`alifsayali/rumooz-m6-gislr-prep`) from J and asl_stgcn (`wania1/rumooz-m4-asl-prep`). The sequence counts and mirrored-signer lists match, but nothing was hash-checked.

### What is solid

- Every number in the findings files matches the raw files.
- The statistics code is correct:
  - sign-flip permutation, exact for ≤ 16 non-zero words, otherwise 200k Monte Carlo draws with a +1 correction;
  - percentile bootstrap over words;
  - Holm as written.
- Fine-tuning settings are identical across J, J-noaug, asl_stgcn_C and m7_ctrl.
- The M7 word list was rule-based and frozen in commit 9cbe61d, before the results in a29cd96.
- The HFAD subsets date from M2 (aa08004), before M3. The Hassan subsets were committed with the test set (00c19cc), from still-frame judgements made without looking at model outputs.

## 3. Leakage and test peeking

| Item | Finding |
|---|---|
| Test clips in training | None in J, J-noaug, asl_stgcn(_C), include_*_C or m7_ctrl / m7_inc_*. I checked every run's `train_clips` against the 100 HFAD and 41 Hassan npz names. m7_add_hfad has exactly 100 HFAD clips and m7_add_hassan exactly 41 Hassan clips, by design. |
| Scores on a signer the run trained on | Excluded in `m7_stats.py` (`TRAINED_ON`). They still appear, as 100%, in the committed m7 aggregate. |
| `extra_train` code path | Off unless a condition has the key. HFAD clips are passed in through `hfad_test=test`, and no augmentation edits in place (`augment27` always clones), so test tensors are never altered. |
| Epochs / checkpoint | Pilots score only held-out dictionary takes (checked: 0 test clips in the J and J-noaug pilots). Fine-tuning uses the last epoch. The pretraining checkpoint is chosen on GISLR held-out signers plus INCLUDE's own test list, with no PSL. |
| Subsets / word lists | Fixed before results (see "What is solid"). |
| Augmentation ranges | Bottom crop is derived from unlabelled HFAD framing (Medium 5). Hand dropout was motivated by HFAD error analysis. These are design-level, not parameter tuning on scores. |
| Model selection | Recipe-level selection on HFAD and Hassan scores across milestones (High 1). |

## 4. Confounds: what can and cannot be concluded

| Comparison | Differs in | Can conclude | Cannot conclude |
|---|---|---|---|
| J vs asl_stgcn_C | ISL data (3.5k clips × 3 per epoch); augmentation, including the HFAD-derived crop; AdamW weight decay; 120 annealed epochs vs early-stopped epoch 68; selection rule; two output heads | The J recipe as a whole beats the ASL-only recipe on HFAD at 1 shot (robust). It is ahead everywhere else in point estimates. | Which ingredient matters, or whether a second J run would land as high. |
| J-noaug vs asl_stgcn_C | ISL data, schedule, selection rule, heads | Nothing significant: +5 to +7 on HFAD, −2 to +2 on Hassan. | That ISL data drives the HFAD gain. |
| J vs J-noaug | augmentation and weight decay together | A consistent Hassan trend (+12 to +24 points, 12 words better vs 3 worse). | Which of the two brakes matters, or why hand-dropout-style augmentation helps a signer whose hands are always visible. |
| M7 +INCLUDE | about 18 vs 2 clips per borrowed class | Plain borrowing creates magnet classes. Do not ship it. | Whether ISL clips per se help or hurt. With the prior removed: HFAD +5.9, Hassan −1.4 (both n.s.). |
| M7 +Hassan / +HFAD | 3 vs 2 clips per class for Hassan's 41 words; one extra signer | Small, consistent gains in both directions with the prior removed (+5.7 / +11.4, n.s.). | The size of a signer effect. That requires balanced, multi-signer data. |
| HFAD vs Hassan | Each is one signer × one camera × one segmentation rule. HFAD: 640 × 480, hands often out of frame, whole-file clips. Hassan: YouTube teaching video, 1080p, both hands always visible, cut by a rest-pose rule, 41 words chosen by caption availability. | Rankings: J ≥ asl ≥ ISL models on both. | Anything about "new signers" in general (n = 2). Whether a difference comes from the signer or from the filming. Results that flip between the two (e.g. include_slgcn_C) are as likely camera effects as signer effects. |

One more useful fact for planning: **1 shot ≥ 2 shots for J on both signers** (HFAD 46.3 vs 44.3; Hassan 36.6 vs 35.0).
A second take by the same dictionary signer adds nothing. Diversity of signers, not takes, is the lever.

## 5. Reproducibility

| Question | Answer |
|---|---|
| Code commit recorded per run? | Yes, and none are dirty. J and J-noaug: 21cb5b5. asl_stgcn_C and asl_stgcn (M3 protocol): eec3570. M7: 9cbe61d. include_dpc_C: 8527f92 / eb01e99. include_slgcn_C: eb01e99. Pretraining summaries record 21cb5b5 (J) and 7324f2a (asl_stgcn). |
| Configs frozen? | Yes. No change to `configs/` data files between eec3570 and HEAD. The only code change since 21cb5b5 is the opt-in `extra_train` (`rumooz_ml/train.py`, `scripts/train_grid.py`, `rumooz_ml/extra_train.py`). |
| Per-run outputs in git? | **No** (442 untracked files). Commit the small text files (`<run>.json`, `__pred.csv`, pilot JSONs, pretraining `history.json` and logs). Archive the `.npy` and `.pt` files with sha256 in a versioned private dataset or release. |
| Saved weights locally? | **Yes.** J pretraining checkpoint `results/kaggle_wania1_rumooz-m6-joint/m6_joint_stgcn_pretrain/joint_stgcn/joint_stgcn.ckpt`, whose sha256 prefix 29404c4248babb48 matches the hash printed when the Kaggle fine-tuning loaded it. The 6 fine-tuned J `__model.pt` files (1 / 2 shots × seeds 0–2) are in `.../results/m6j_grid/`. J-noaug, asl_stgcn_C and M7 weights are also present. `models/openhands/joint_stgcn/` does not exist, so a local fine-tuning re-run needs the checkpoint copied there. |
| Can J be rebuilt from the repo alone? | **No.** It needs the GISLR data via a Kaggle mirror and a CPU prep kernel. It needs the INCLUDE pose pickles (`data/external`, gitignored) and a private Kaggle prep dataset. It needs the PSL landmark dataset. Pretraining is non-deterministic and ran once (about 4.7 h on a T4), so a rebuild would be a different model. Treat the existing checkpoint as the artefact and archive it. Data licences (GISLR, INCLUDE, HFAD, Hassan's YouTube videos) should be checked before any of them are used for a shipped model, especially if HFAD or Hassan go into training. |

## 6. Product readiness of J

Measured (`product_check.md`). J 2-shot fine-tuned network, CPU, eager PyTorch:

| Item | Value |
|---|---|
| Parameters | 2.89 M (fp32 11 MB; saved fp16 file 5.6 MB; about 3 MB at int8) |
| Compute per sign | 1.5 / 2.9 / 5.6 GFLOPs for 1 / 2 / 4 s clips at 25 fps (27 points × 2 coordinates) |
| Latency on this laptop | 37 ms (1 thread) / 19 ms (4 threads) for a 2 s clip; 77 / 31 ms for 4 s |
| Phone estimate (not measured) | Roughly 50–200 ms per sign on a mid-range Android CPU (XNNPACK / TFLite or ExecuTorch), once per sign rather than per frame. The per-frame MediaPipe Holistic landmarker will cost far more than the classifier. |
| Export | Ops are Conv2d, BatchNorm, ReLU, Linear, einsum (graph conv) and global average pooling. TorchScript tracing works and accepts variable clip lengths. ONNX was not tested (onnx is not installed). The einsum can be rewritten as a matmul if a runtime lacks it. |
| Re-scoring the saved weights | 100% of top-1 predictions equal the saved `__pred.csv` (HFAD and Hassan). |
| Landmark rate 15 / 10 fps instead of 25 | HFAD 44.3 → 44.0 / 43.7; Hassan 35.0 → 36.6 / 37.4. **No loss.** |
| Hassan clip boundaries: tight / as used / +0.5 s / whole span with repetitions | 38.2 / 35.0 / 39.0 / 39.8 (clean 64.8 / 61.1 / 66.7 / 74.1). **Robust** (asl_stgcn_C drops to 20.3 on the whole span). |
| Optional 3-seed ensemble | +0.7 to +1.7 points on HFAD all, 0 to +5.6 on Hassan clean. Not significant. A single model is fine. |

### What the input pipeline must reproduce at inference (`rumooz_ml/dataset.py:prepare_clip`)

1. **Landmarks.**
   - Use MediaPipe Holistic: pose 33 plus both 21-point hands, x and y only.
   - Use the same solution and version as the extraction (recorded in the manifests). The legacy Holistic and the newer Tasks landmarkers differ.
2. **Canvas.**
   - Map image-normalised x to a 16:9 canvas using the real frame aspect: `x' = 0.5 + (x − 0.5) · (w/h) / (16/9)` for narrower frames.
   - A portrait phone frame (9:16) gives a factor of 0.316. That geometry was seen only in GISLR pretraining (portrait selfie clips), never in PSL fine-tuning or testing.
3. **Frame rate.** Resample to 25 fps by timestamps. Lower camera or landmark rates are fine (measured above).
4. **Missing points.**
   - No gap filling.
   - Any missing point is placed at the fixed spot (−3.78, −2.94) after normalisation.
   - Normalisation is clip-level, centred on the shoulders and scaled by shoulder width over the whole clip. The shoulders must be visible.
5. **Segmentation.**
   - The model scores one pre-cut sign. Every test clip was pre-cut: HFAD whole files, Hassan by a rest-pose rule, dictionary takes by the splitter.
   - The app needs a sign spotter (for example the Hassan rest-pose rule in `rumooz_ml/hassan.py:active_range`) or a hold-to-sign button.
   - J tolerates loose cuts. A live stream with false triggers is untested.
6. **Handedness / mirroring.**
   - Feed un-mirrored camera frames. The front-camera preview is mirrored; if mirrored frames reach MediaPipe, left and right swap.
   - Training is right-dominant. Fine-tuning has only `mirror_p = 0.1`. Left-handed users are untested.

### Train/test mismatch still untested

Phone portrait framing, front camera, live segmentation, lighting and motion blur affecting detection, continuous signing
without a rest pose, and users who are not the 2 test signers.

## 7. Recommended final recipe and what still needs evidence

**Recipe** (freeze now, before the next test):
- **Backbone:**
  - the existing J pretraining checkpoint, `joint_stgcn.ckpt` (sha256 29404c42…, GISLR + INCLUDE, one head per dataset, M5 augmentation, AdamW 0.05, 120 epochs);
  - archive it with its hash rather than retraining.
- **Fine-tuning:**
  - M5 rung C exactly as in `configs/experiments/m6_joint_grid.yaml`;
  - head initialised at zero, 10% head-only stage at learning rate 1e-2, then head 1e-3 and backbone 1e-4;
  - batch 32, 200 epochs, M5 data fixes.
- **Product training data:**
  - the dictionary takes;
  - all extra PSL signers that may be used: team recordings not held out for test, and HFAD and Hassan if licence or consent allows;
  - **class-balanced sampling** (equal clips or equal loss weight per word), to avoid the M7 magnet effect;
  - no INCLUDE clips relabelled as PSL.
- **Bottom-crop range:** decide before the next test. Either keep 0.8–2.2 and disclose it as HFAD-derived, or derive it from training and team data only. Do not change it after seeing the next results.
- **Inference:** single model (no ensemble), restricted to the current lesson's words, showing the top 3. The input contract is §6.

**Still needs evidence:**
1. Accuracy on new signers filmed on phones through the live pipeline.
2. Whether J really beats asl_stgcn_C there.
3. How much a second pretraining run of J varies.
4. Which J ingredient matters.
5. PSL-fluent confirmation of the same-sign judgements.
6. Left-handed users.
7. Data licences and consent for every training source.

## 8. The three most valuable next experiments

1. **A pre-registered evaluation of the frozen recipe on team phone recordings.** This is the first unbiased number.
   - Write down first:
     - the model;
     - the training data, with HFAD and Hassan moved into training using class balancing;
     - the primary metric: top-1 on all words, plus category-lesson top-1;
     - one primary contrast, J vs asl_stgcn_C, with its Holm family.
   - Record several team signers on phones (portrait, front camera) for the 100 words.
   - Run them through the real app pipeline: segmentation, canvas, mirroring.
   - Analyse with a bootstrap clustered over both signer and word.
   - This turns J's optimistic numbers into a real estimate and tests every phone mismatch at once.

2. **Signer scaling in PSL with balanced sampling.** This decides the data-collection plan.
   - Use team recordings plus any PakSign / PSL-128 signs that overlap the 100 words.
   - Fine-tune J with 1, 2, 4 and 8 training signers per word, equal clips per word, testing on held-out signers.
   - The evidence so far points this way: 1 shot equals 2 shots from the same signer, M7 shows small gains from one extra signer, and wrong guesses pile up on one dictionary signer's words.
   - This measures the real signer effect without the prior shift, and tells you how many signers to record. If PSL-128 does not overlap, it can feed pretraining instead.

3. **FDMSE-ISL in pretraining, with attribution controls.** Three T4 runs of about 5 h each, scored on the experiment-1 test set:
   - J2 = GISLR + INCLUDE + FDMSE-ISL (2,002 words, 20 signers), with J's exact recipe;
   - J with a second seed, to measure pretraining noise;
   - ASL-only with J's schedule (120 epochs, no early stop), to separate "ISL data" from "schedule".

   This answers whether more varied ISL helps, and whether J's lead over asl_stgcn_C is real or noise.

## 9. Was the earlier review (analysis_review_m4m5) acted on?

| Earlier issue | Status |
|---|---|
| The lesson-of-k "A rung" column showed single runs under an ensemble heading | **Fixed** (683c5ef) |
| Bottom-crop range informed by HFAD framing; the C headline not re-run with the PSL-only range | **Disclosed in FINDINGS_M5 only, not fixed.** The range was carried into asl_stgcn_B/C, J pretraining and fine-tuning, and M7, without a re-test and without mention in the later findings (Medium 5). |
| Holm correction scope is per subset × metric | **Disclosed in M5.** The same convention continued, and J added overlapping families (Medium 4). |
| M4 saved no fine-tuned weights, so Hassan needed retraining | **Fixed** (M6a M3-protocol re-run with weights; it reproduces M4 exactly) |
| Pilot budget at the cap for 4 of 8 conditions | For the ASL and J models the pilot is now at its ceiling and uninformative (Low 10) |
| Hassan score sensitive to trimming? | Checked for M5 models then; now also for J: robust (§6) |
