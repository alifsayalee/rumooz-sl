# FDMSE-ISL in pretraining (J2), with second seeds and an ASL-only run on J's recipe

Status: FROZEN v2, 30 Oct 2026, before any run (approved by Ali, "yes go ahead"). Revised after a blind review
(Opus 5.5, verdict "run with fixes"; findings H1-H3, M1-M6, L1-L5 addressed below). Freeze in two steps:
Addendum 1 (end of this file, before the first Kaggle run): this text as of its commit, plus the SHA-256 of the
pretraining code, the fine-tuning grid and the test lists. Addendum 2 (after pretraining, before any fine-tuning run):
the SHA-256 of every pretrained checkpoint, the fine-tuning runner and the scorer `scripts/fdmse_stats.py` (written
while pretraining runs; pretraining touches no test clip, so no score can be seen before it is frozen).
Origin: Track A review, `results/analysis_review_trackA/REVIEW_trackA.md` §8 experiment 3 and High 2.

## 1. Questions

- **Q1 (main).** Does adding FDMSE-ISL (20 Indian signers, 2,002 signs, 40k clips) to J's pretraining make the PSL
  recogniser better on new signers?
- **Q2 (noise).** How much does a result move when the same pretraining is run again with another seed? Every
  pretraining arm so far was run once.
- **Q3 (attribution, secondary).** Is J's lead over `asl_stgcn_C` from the INCLUDE data or from J's recipe
  (augmentation + weight decay + full annealed 120-epoch schedule)? Today these are confounded.

## 2. Pretrained models

All new arms use `scripts/asl_pretrain.py` with J's recipe: OpenHands ST-GCN (include_stgcn config, 27 points),
one output head per dataset, `--aug-preset m5 --optimizer adamw --weight-decay 0.05`, label smoothing 0.1, batch 64,
lr 1e-3, cosine with 1 warm-up epoch, AMP, bucket batching, **exactly 120 epochs** (`--fixed-epochs`, §8),
`--patience 1000` (J never early-stopped), GISLR validation signers = the M4 three (`--split-seed 0`). Kept
checkpoint = best epoch on the mean of the sources' validation top-1 (J's rule; J's was epoch 113 of 120, at lr
8.5e-6, and INCLUDE validation is saturated at 97%, so the rule barely matters); `*_last.ckpt` (epoch 120) is kept too.

| Arm | Checkpoint name | Data (repeat per epoch) | Seed | Account | T4 h |
|---|---|---|---|---|---|
| **J** | `joint_stgcn` | GISLR (x1) + INCLUDE train (x3) | 0 | exists (wania1) | - |
| **J-s1** | `j_s1_stgcn` | as J | 1 | wania1 | ~4.7 |
| **J2** | `j2_stgcn` | GISLR (x1) + INCLUDE train (x3) + FDMSE 18 signers (x1) | 0 | alifsayali | ~9 |
| **J2-s1** | `j2_s1_stgcn` | as J2 | 1 | alifsayali | ~9 |
| **A120** | `a120_stgcn` | GISLR only (x1) | 0 | wania1 | ~4 |
| `asl_stgcn` | exists | GISLR, M4 recipe (no aug / wd, early-stopped, epoch 68) | 0 | exists | - |
| `joint_noaug_stgcn` | exists | as J, no aug / wd (J-noaug) | 0 | exists | - |

Differences that cannot be avoided:
- `--seed` changes weight init, batch order and augmentation draws; the GISLR split stays fixed.
- A J2 epoch has ~39% more items than J's (36,030 FDMSE clips on top of 81,626 + 3 x 3,468) and ~1.9x the frames,
  so J2 takes more optimiser steps for the same 120 epochs. GISLR and INCLUDE are seen exactly as often as in J.
- J2 selects on the mean of 3 validation sets; A120 on GISLR alone. A120 has one head, J two, and a J epoch has
  13% more items than an A120 epoch (92,030 vs 81,626).

## 3. FDMSE data

- Our front-view landmarks (MediaPipe 0.10.21 Holistic, complexity 2, every 2nd frame of 60 fps video), unpacked and
  validated by `scripts/fdmse_unpack.py`: 40,033 clips, 20 signers, 2,002 signs, 0 invalid.
- `scripts/fdmse_prep.py` writes the asl_prep chunk format exactly as `include_prep.py` does (same
  `dataset.prepare_clip` and loader settings: 16:9 canvas, 25 fps from `t_ms`, no gap filling, PoseSelect(27) +
  CenterAndScaleNormalize, missing points at (-3.78, -2.94), max 256 frames, X0 as recorded / X1 mirrored, float16),
  one chunk per signer, manifest `"tag": "fdmse"`.
- **Split** (signer-independent): validation = FDMSE's own validation signers s0003, s0015 (4,003 clips); training =
  the other 18 signers (36,030 clips). The script stops if a signer spans two FDMSE splits.
- **Handedness: not mirrored** (`"mirror": "none"`). By wrist travel every signer is right-dominant (measured on all
  clips, see the end of this file). The GISLR frame-count rule fails here as on INCLUDE (upper body in frame); the
  prep stops if any signer's wrist-travel left-dominant share is above 0.5.
- **Data rules** (FDMSE agreement: academic, non-commercial, no redistribution). FDMSE-derived landmarks leave D:
  only as ONE private Kaggle dataset on alifsayali, where the extraction outputs already are. J2 and J2-s1 are
  trained, and all fine-tuning runs, on alifsayali. Only the non-FDMSE checkpoints (J, J-s1, A120) move, from
  wania1 to alifsayali, as a private dataset. Nothing public, nothing FDMSE in git or OneDrive; FDMSE papers cited.

## 4. Fine-tuning and scoring (one kernel on alifsayali, after Addendum 2)

- New `configs/experiments/fdmse/fdmse_grid.yaml` = `paksign_grid.yaml`'s `pak_ctrl` condition (which reproduced the saved J
  exactly) once per checkpoint, 7 conditions: J, J-s1, J2, J2-s1, A120, asl_stgcn, J-noaug. Everything else fixed:
  M5 rung C, PSL dictionary only, **2 shots, seeds 0-2, 200 epochs for every arm** (J's pilot choice; no new pilot).
- Test sets: HFAD (`test_on: hfad`, 100 clips), extra sets `paksign` (273) and `hassan` (41). No clip of them is in
  pretraining or fine-tuning (asserted from each run's saved training list).
- 21 runs, ~8 min each, ~3 h.

## 5. Test sets and metrics

- **Primary test: PakSign, 5 new signers** (Naz et al. 2025; 11 of our words, 273 clips; `configs/paksign_test.csv`),
  with no PakSign clip in training. It is the only test set that played no part in choosing J. Third scoring of
  PakSign: its plan gets a dated Addendum 3 pointing here before the first score.
- **Primary metric: PakSign mean reciprocal rank (MRR) of the true word among all 100 words** (1 if ranked first,
  1/2 if second, ...), from the saved logits, per clip averaged over the 3 fine-tuning seeds, cell-weighted over
  signer x word. Why not top-1: J's PakSign top-1 is 0-7% on 7 of 11 words, so top-1 hangs on 4 words. On the
  Version A data (J vs asl_stgcn_C, computed 30 Oct) MRR has the best signal-to-noise: difference / bootstrap SD =
  1.60 for MRR, 1.34 for 11-way top-1, 1.15 for top-1 (log-probability: -0.12, calibration-dominated, not used).
- **Secondary (reported, not decisive):** PakSign top-1, top-5, 11-way top-1; HFAD and Hassan all / clean top-1 and
  MRR (both reused ~25 times, levels optimistic); lesson-of-10 top-1 on HFAD and Hassan.
- When team phone recordings exist (review experiment 1), all fine-tuned arms are scored on them under that
  experiment's own plan; that overrides this result for the product decision.

## 6. Decision rules (written before any run)

Per clip: metric averaged over fine-tuning seeds; J̄ = mean of J and J-s1, J2̄ = mean of J2 and J2-s1.
- d = J2̄ - J̄ on PakSign MRR (cell-weighted); d_p = the same for signer p.
- Run noise: σ̂² = [(J - J-s1)² + (J2 - J2-s1)²] / 4 (each a pooled PakSign MRR difference between two seeds of one
  recipe, whose variance is 2σ²). Run-noise variance of d = σ̂² (two runs per side).
- SE_boot = SD of d over a two-way bootstrap (signers x words, 10,000 replicates, seed 0) of the paired difference
  cell matrix.
- SE = sqrt(SE_boot² + σ̂²).

**Q1.** **HELPED** if d > 1.645 SE **and** d_p > 0 for at least 4 of the 5 signers. **HURT** if d < -1.645 SE and
d_p < 0 for at least 4 of 5. Otherwise **UNCLEAR**.

**Q2.** Reported: σ̂, and J - J-s1 and J2 - J2-s1 on every test set and metric. The earlier J - asl_stgcn_C gaps
(HFAD +7.0, Hassan +9.8 top-1 at 2 shots) are set against the seed differences descriptively.

**Q3 (secondary, descriptive).** Contrasts on PakSign MRR, with HFAD / Hassan alongside:
J̄ - A120 (INCLUDE at J's recipe; run-noise variance 1.5σ̂²), A120 - asl_stgcn (augmentation + weight decay + full
schedule; 2σ̂²), J - J-noaug (augmentation + weight decay with INCLUDE; 2σ̂²). A contrast is called attributable
only if it exceeds 1.645 sqrt(SE_boot² + kσ̂²) with its k; otherwise "within noise".

**Product decision.** J2 (seed 0, fixed in advance, not the better of two) replaces J as the product candidate only if
Q1 = HELPED **and** J2̄ is below J̄ by more than 1.645 SE (computed the same way, bootstrap over words) on neither
HFAD all nor Hassan all top-1. Otherwise J stays.

Expected power (reviewer's estimate from J vs asl_stgcn_C per-signer spread, top-1 scale): ~25% for a true +2 points,
~50% for +5, ~85% for +10. MRR is somewhat more sensitive. A small true gain will most likely read UNCLEAR.

## 7. Statistics notes

- The bootstrap resamples the paired difference matrix (not each arm separately). With 5 signers there are only 126
  distinct signer resamples, so the interval is somewhat anti-conservative; the 4-of-5 sign rule guards against one
  signer driving the result.
- σ̂ rests on 2 seed pairs (2 degrees of freedom); it is reported, not tuned.

## 8. Code changes (all tested locally before packaging; Kaggle code from a clean commit)

1. `asl_pretrain.py --fixed-epochs`: never re-plan the schedule and ignore `--time-budget-h`; keep only the
   per-session hard stop; on resume, refuse a checkpoint whose `plan_epochs` differs from `--epochs`. (Review H1:
   the training budget accumulates across sessions, so a resumed run would otherwise stop at once.)
2. Resume identity: refuse a `*_last.ckpt` whose seed, sources (manifest source + n_sequences), repeat, aug preset,
   optimizer, weight decay or checkpoint name differ; fail if more than one candidate is found. (H2)
3. Distinct checkpoint names per arm (table §2), added to `kaggle_setup.OWN_CHECKPOINTS`; the fine-tuning setup
   fails if a name matches more than one file. (H2)
4. `--prepared auto-<name>` finds `<name>_prep_manifest.json`; the head tag comes from the manifest's `"tag"`; for
   an official split, check one split value per signer id and log the validation signers. (M4)
5. `scripts/fdmse_prep.py` committed with a unit test (fixture clips). (L5)
6. `scripts/fdmse_stats.py` (new): Q1-Q3, its own freeze check against Addenda 1-2 of this plan (not the PakSign
   plan's). (M3)
7. `scripts/fdmse_kaggle_kernels.py`: one pretraining kernel per arm (pretraining is the only step, so the whole
   session is its budget) and one fine-tuning kernel.

## 9. Guards

- Each pretraining summary must show 120 of 120 epochs, the sources and counts in §2-3, FDMSE validation signers
  s0003 / s0015 not in training, mirror none for FDMSE and INCLUDE, GISLR validation signers ['30680', '34503',
  '49445']. A run with fewer than 120 epochs is incomplete and is not scored.
- The re-run J condition must reproduce the saved J (PakSign top-1 20.4%, HFAD 2-shot 44.3%). If not, stop.
- The scorer refuses to run if any frozen hash differs.

## 10. Compute

alifsayali: J2 ~9 h + J2-s1 ~9 h + fine-tuning ~3 h = ~21 h. wania1: J-s1 ~4.7 h + A120 ~4 h = ~8.7 h. Total ~30 of
the 60 weekly GPU hours (quotas reset 31 Oct 2026 00:00 UTC). J2 estimate: 6.18 M frames per epoch vs J's 3.23 M ->
~4.4 min/epoch, 8.8-9.2 h with validation; one 10.75 h session if pretraining is the kernel's only step, otherwise
it resumes once.

## 11. What this cannot tell

- Whether gains carry to phone recordings by team signers (experiment 1 decides that).
- Which part of FDMSE helps (more signers, more signs, studio framing, or ISL signs shared with PSL).
- PakSign covers 11 of the 100 words; changes on the other 89 show only in HFAD / Hassan, which are reused.
- The product setting will likely differ: PakSign Version B showed that fine-tuning on several real PSL signers adds
  ~+57 points (11-way), and pretraining gains may shrink once the final model is fine-tuned that way.
- Fine-tuning uses 200 epochs chosen on J (slightly favours J: conservative for Q1, a small bias in Q3).

## Measurements made while writing (30 Oct 2026)

- Full prep (`scripts/fdmse_prep.py`, 868 s, local): 40,033 clips (36,030 train / 4,003 validation), 2,002 classes,
  0 errors; 25 fps frames mean 81.2, median 75, p95 112, max 237; 674 MB on D:.
- Handedness on all clips: wrist-travel left-dominant share per signer 0.08-0.20 (all 20 right-dominant). The GISLR
  rule's share, left / (left + right) by frame counts, is 0.55-0.77, so that rule would wrongly mirror all 20
  signers (review L1 corrected the draft's "8 signers").
- Eyeball check: prepared FDMSE frames plotted next to INCLUDE frames (same normalised scale, head about +1.2
  shoulder widths above the shoulders, resting hand near -3.3, both hands in plausible places).

## Addendum 1: freeze before the first run (30 Oct 2026)

This plan's text is frozen as of the commit that adds this addendum. SHA-256 (CRLF -> LF normalised, as
`paksign_eval.text_sha256`):

- `configs/experiments/fdmse/fdmse_grid.yaml` sha256 `aaefbc6fce079b1d9df0810e8abec9ed45c80f763ed2752f538d25b49ef1a9ce`
- `configs/paksign_test.csv` sha256 `bbf42cee4ccf83aa4165808cb03eb8a6637cb511bbe54758cd2c045b8edc7a57`
- `configs/hassan_test_pairs.csv` sha256 `23799217e8c1028dfe2aa8ec6c74c56c86a6dfbb59031d57f832578d98889fd3`
- `configs/test_pairs_100.csv` sha256 `d5d88afcdc8c6c432cbef66a55ba4db13f96bfaa5d9fa17cce9d6087d2906ce2`
- `scripts/asl_pretrain.py` sha256 `60a1692b0e0e9a5295d81e7e34ca4bfe2991b483ccd43410d3e71a337ae69fbc`
- `scripts/fdmse_prep.py` sha256 `58671476a2c5a25c882f29ade1ae8e5a858bfcf7504e691123fa93ed8fbead76`
- `scripts/fdmse_kaggle_kernels.py` sha256 `6f853921a366d1400ace056604ae93ba0d9fd4f1ac5b6cc1c9bbd0abf335357a`
- `rumooz_ml/kaggle_setup.py` sha256 `0b9c6493c2e3d2069f7abe768e844f67f164c34fa586a941247f1c1b29a4cbcb`
- `tests/test_fdmse.py` sha256 `0e8c053432454d998a7adbd6f1313e39991641b9fd35d3dc57981aff48d33df4`

- FDMSE preparation (`data/landmarks/fdmse_prep/`, not in git): fdmse_prep_manifest.json 330594a61cf4f2d4 (manifest; chunks listed in it).
- Changes made at freeze time, before any run: the fine-tuning grid lives in `configs/experiments/fdmse/`
  (the frozen PakSign guard test only scans `configs/experiments/*.yaml`; `tests/test_fdmse.py` adds a stricter
  recursive guard: PakSign may appear only as a test set); the scorer is frozen in Addendum 2, not here.

## Addendum 2: freeze before fine-tuning (31 Oct 2026)

Written after all four new pretraining runs finished and passed the §9 guards, and before any fine-tuning run. No
new checkpoint has been scored on any test clip. SHA-256 of the text files as in Addendum 1 (CRLF -> LF normalised);
checkpoints are hashed as raw bytes, and the fine-tuning console prints the first 16 hex digits of each installed copy.

- plan text frozen at commit `e440411`
- `scripts/fdmse_stats.py` sha256 `abcf574e683f58ddb21f1f18ac76f3f8f3b6412f5f8f562069c098c11f961125`
- `scripts/fdmse_kaggle_run.py` sha256 `77173356824a8cf49981fbd7178b47413484760f7abcdf0be773b644a93b7323`
- `tests/test_fdmse_stats.py` sha256 `78e1257522541ec16ef6f0fac898175648f67426a90f0fe037e2a2ce232e458e`

- ckpt `joint_stgcn` sha256 `29404c4248babb48b713e9e9f61929839c038cebc37116b6eb47ac3829e2c382`
- ckpt `j_s1_stgcn` sha256 `0c621613e6e267005b846ac85cc4e77749828d9fee2cd31e133a6df47d49142a`
- ckpt `j2_stgcn` sha256 `a95510a697ebcc9ae49660ed8ba6064d0fbfcdc70aef574a336b6d4f4b672772`
- ckpt `j2_s1_stgcn` sha256 `b4f3105426a17b7babcae1abf7e0fec5e837b40d058d2e09c9998dcf7c85a2c6`
- ckpt `a120_stgcn` sha256 `a7e17ddfb9aaa7cb2316181318579ae68bb74c5585b7450782588ea844050b58`
- ckpt `asl_stgcn` sha256 `e207033c9aca9f80c293079a631c33a5bc5948cfff506d250f50988bea8ea322`
- ckpt `joint_noaug_stgcn` sha256 `aaad54ecd6fff9f24e49b2f3b6ed33eeb19158f003af645f5c96acc4818b6a81`

- **Where the checkpoints come from:**
  - J, asl_stgcn and J-noaug: the same files the earlier Kaggle runs loaded (their console logs print these hash
    prefixes; J is the one PakSign Version A / B reproduced).
  - J-s1, A120, J2 and J2-s1: this plan's runs, downloaded and checked by the watcher (120 / 120 epochs, sources,
    validation signers, reload).
- **On Kaggle** (all private, alifsayali): dataset `rumooz-fdmse-ckpts` (J, J-s1, A120, asl_stgcn, J-noaug; hashes
  checked before upload, sizes checked after), plus the kernel outputs `rumooz-fdmse-j2` and `rumooz-fdmse-j2-s1`.
  `kaggle_setup.install_own_checkpoint` refuses two different files with one name.
- **Pretraining validation top-1 (best epoch; descriptive, not part of any rule):**

  | Arm | Best epoch | GISLR | INCLUDE | FDMSE |
  |---|---|---|---|---|
  | J | 113 | 51.58 | 96.94 | - |
  | J-s1 | 117 | 51.29 | 97.06 | - |
  | J2 | 107 | 52.43 | 98.16 | 96.35 |
  | J2-s1 | 114 | 51.17 | 98.77 | 96.35 |
  | A120 | 114 | 50.87 | - | - |

- **Fine-tuning code:** the commit that adds this addendum. It also contains the Spreadthesign plan's `extra_train`
  support, which `fdmse_grid.yaml` does not use. The J reproduction gate (§9) catches any drift.
- **Scorer check:** Claude read `fdmse_stats.py` against §5-§7 before this freeze: Q1, the run-noise formula, the
  Q3 k values, the product rule, and the leak check (bare clip names, the same form as the runs' `train_clips` and
  prediction files). The reproduction targets are cell-weighted over seeds 0-2, the same as the saved J.
