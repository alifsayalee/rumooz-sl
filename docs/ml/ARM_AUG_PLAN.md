# Arm-position augmentation: does training on moved elbows help phone signers? (v2 (after the blind review), 23 Nov 2026, not frozen)

Written before any run and before any score of this experiment. Drafted and built by a helper (Opus 5.5 high) on the
architect's design. The architect (the main session) gets it blind-reviewed, freezes it (Addendum 1 + the PakSign
plan's Addendum 8) and only then runs it on Kaggle and scores it once. Nothing in this file is a result.

v1.1 (23 Nov 2026, before any review and before any score): the architect added a HIGH-dose pair (`dup3`,
`arm_sym3`: three copies of take 1 per word) and made it the one that decides Q0 and Q1; the v1 pair (`dup`,
`arm_sym`) stays as a second, secondary dose point. Reason: with one copy only 34% of the training clips are shifted,
so a weak result could just mean too small a dose. Console hygiene on Kaggle was added at the same time (§7).

v2 (23 Nov 2026, before any score): blind review "RUN WITH FIXES" (no High findings); the architect's decisions on
it are applied (review log at the end).

## 1. Background

- **The gap.** The product model (checkpoint J, fine-tuned on 2 dictionary examples per word) reads PakSign (5 people
  filmed on phones, 11 of our words, 273 clips) far worse than clean video: on PakSign's 11 words, top-1 49.8% on the
  clean sets vs 20.2% on PakSign, G = 0.299 RR (SE 0.149) (`results/analysis_phone_gap/GAP.md`, diagnostic of
  `docs/ml/PHONE_GAP_PLAN.md`, frozen and scored 23 Nov 2026).
- **What the diagnostic found** (six saved `ctrl` models of the person205 grid, scored locally):
  - Making clean clips phone-like in five ways (lost hands, shake, rest frames, framing, frame rate) cost almost
    nothing: 0.008 RR (SE 0.020) on the matched words.
  - **The one imitated factor that cost accuracy was moving the pose elbows to where PakSign's sit:** 0.045 RR (SE
    0.021) on the matched words; **0.020 RR (SE 0.0076) on all words** of the three clean sets (GAP.md lines 39, 54).
  - Cutting PakSign clips to the sign (rule R1) gained +0.031 RR (SE 0.027; GAP.md line 62); 4 of 5 people gained.
  - Neither lead is proven. The verdict was CANNOT TELL.
- **Where the elbows sit** (rest frames, shoulder widths below / outward of the own shoulder, pixel grid; medians over
  clips; `results/analysis_phone_gap/calibration/params.json`, `set_medians`):

| set | dominant arm (outward, down) | other arm (outward, down) | source lines in params.json |
|---|---|---|---|
| PakSign (273 clips) | 0.32456, 0.52393 | 0.32828, 0.52507 | 4887-4888, 4891-4892 |
| dictionary (the 100 `st_dup_takes.csv` clips) | 0.25854, 0.72615 | 0.16604, 0.76802 | 5055-5056, 5059-5060 |
| HFAD-old / Hassan / person205 | down 0.75-0.84 | down 0.78-0.85 | CALIBRATION.md lines 32, 36 |

  PakSign's elbows rest about 0.2 shoulder widths higher and a little further out than every clean set's. Whether this
  is the people's posture, the phone's angle or the PakSign extractor is not known.
- **This experiment** tests the first lead with training: if the model sees dictionary clips with the elbows moved,
  does it stop caring where the elbows are (Q0), and does it then read PakSign better (Q1)? It re-measures the second
  lead (the cut) on the trained models (Q3).

## 2. Questions

- **Q0 (primary, mechanism, HIGH dose).** On the clean test sets, how much accuracy does the diagnostic's elbow step
  cost, and does `arm_sym3` training reduce that cost compared with `dup3`?
- **Q1 (primary, the product question, HIGH dose).** Does `arm_sym3` (generic arm-position variety, three shifted
  copies per word) read PakSign better than `dup3` (the same clip count with no new position), without harming the
  clean sets?
- **Low dose (secondary).** The same quantities for `arm_sym` against `dup` (one shifted copy per word), as a second
  dose point. It cannot give a verdict on its own.
- **Q2 (supporting).** `arm_pak` against `dup` (low dose), whose shifts are aimed at PakSign's measured elbow position.
  It is tuned to the test set's POINTS, so it can never change the recipe on its own.
- **Q3 (supporting, test-time).** Does cutting PakSign clips to the sign (rule R1) help, under `ctrl` and under
  `arm_sym3`?

## 3. Test sets and metric

Every run scores all eight sets.

| Name | Clips | What | Notes |
|---|---|---|---|
| `hfad` | 100 | HFAD-old, whole clips | the grid's main test set (`configs/test_pairs_100.csv`) |
| `hassan` | 41 | Hassan, cut to the sign | `configs/hassan_test_pairs.csv` |
| `paksign` | 273 | PakSign, unchanged (11 words, 5 people) | test only, never trained on |
| `p205` | 100 | person205, whole clips | `configs/rep_test_p205.csv` (the person205 plan's test set) |
| `paksign_cut` | 273 | the same PakSign clips, start / end from rule R1 | `configs/arm_test_paksign_cut.csv`; same files |
| `hfad_elb` | 100 | `hfad` with the diagnostic's elbow step | static files `data/landmarks/aug_arm/elb/hfad/...` |
| `hassan_elb` | 41 | `hassan` with the elbow step | `aug_arm/elb/hassan/...`, same start / end |
| `p205_elb` | 100 | `p205` with the elbow step | `aug_arm/elb/hfad_rep/person205_front/...` |

- **Metric:** reciprocal rank (RR) of the true word among all 100, per clip, averaged over the 6 seeds. Per set: the
  mean over clips; both PakSign versions: the mean over its 5 people of their cell-weighted means over words (as
  `scripts/rep_stats.py`). Also reported: top-1, top-5, and 11-way top-1 on PakSign.
- **Twins are never averaged as separate people:** `*_elb` and `paksign_cut` are the same clips as their twins and
  are only ever compared with them clip by clip.
- **Reuse:** HFAD and Hassan have been scored very often, person205 once in training-grid form, PakSign six times.
  This is PakSign's **seventh scored use** (two versions: unchanged and cut); the PakSign plan gets a dated
  **Addendum 8** before the first score (draft in §12). Levels are optimistic; fixed contrasts suffer less.

## 4. The elbow step (what exactly moves)

- **What moves:** the two pose elbows only: MediaPipe pose points 13 (left elbow) and 14 (right elbow), their x and y.
  Their z, the wrists (pose 15 / 16), the shoulders, both hands (rows 33-74), the time base, `vis` and `meta` are
  untouched (checked file by file in `tests/test_arm.py`).
- **Frame and units:** the offset is (outward, down) in **shoulder widths** on the **pixel grid** (x · width,
  y · height of the stored image-normalised coordinates). Shoulder width = median over the clip's frames of the pixel
  distance between pose points 11 and 12. "Outward" is horizontal, away from the other shoulder (the sign comes from
  the median x-order of the two shoulders); "down" is image +y. The dominant arm is the side whose pose wrist travels
  further on the pixel grid. This is exactly `scripts/gap_transforms.shift_elbows` (the diagnostic's step "f"),
  called on the frames the loader reads (start..end; the whole file when empty).
- **The same constant shift is added to every frame** of the file; a missing elbow stays missing.
- **Storage:** a full copy of the source file, same keys, same float16 dtype, `np.savez_compressed`, with the face rows
  (75..542) set to NaN exactly as the Kaggle landmark package stores every dictionary file (training reads only the
  first 75 points). Float16 storage moves an elbow by at most 3.9e-4 image units against the diagnostic's in-memory
  float64 clip (measured by `arm_make_sets.py` on all 241 elbow test copies).
- **Training-time caveat:** the frozen trainer's body-stretch augmentation (p 0.5) rebuilds the forearm from the elbow,
  so on a shifted copy the hand moves by δ × (f_up − f_fore), with f_up, f_fore ~ N(1, 0.1): about 0.14 × the elbow
  shift, mean zero. The stored files move only the elbows; this side effect of the unchanged trainer is stated, not
  removed.

## 5. Arms (one Kaggle grid; everything else as the person205 grid)

Common to all arms: checkpoint J (`joint_stgcn/joint_stgcn.ckpt`), M5 rung C, 200 epochs, **seeds 0-5**, shots 2,
the person205 grid's loader and training settings unchanged (`configs/experiments/arm/arm_grid.yaml` equals
`configs/experiments/rep/rep_grid.yaml` apart from name, output folder, conditions and extra test sets; a test checks it).

| Arm | Training clips | Extra list (`extra_train` name) | Clips per run | Use |
|---|---|---|---|---|
| `ctrl` | the 2-shot dictionary takes | none | 191 | reproduction gate (person205 grid `ctrl`); Q3 |
| `dup` | 2-shot takes + take 1 again, unchanged | `configs/st_dup_takes.csv` (`st_dup`, unchanged) | 291 | reproduction gate (person205 grid `dup`); low-dose control; Q2 control |
| `arm_sym` | 2-shot takes + take 1 with both elbows moved, symmetric random | `configs/arm_train_sym.csv` (`arm_sym`) | 291 | low dose (secondary) |
| `arm_pak` | 2-shot takes + take 1 with both elbows moved toward PakSign's position | `configs/arm_train_pak.csv` (`arm_pak`) | 291 | Q2 (supporting) |
| `dup3` | 2-shot takes + take 1 three times, unchanged | `configs/arm_train_dup3.csv` (`arm_dup3`) | 491 | **high-dose control (Q0, Q1)** |
| `arm_sym3` | 2-shot takes + three moved copies of take 1, each its own symmetric draw | `configs/arm_train_sym3.csv` (`arm_sym3`) | 491 | **Q0, Q1 (primary)**; Q3 |

- **Repeated rows are trained on.** `rumooz_ml/extra_tests.py` reads every CSV row (lines 44-46) and makes one example
  per row with no de-duplication (lines 72-84); `extra_train.py` passes them on unchanged (lines 75-83); `train.py`
  appends them all to the training draw (line 527). The smoke run of `arm_sym3` trained on 491 rows (build record).
- **High dose:** `dup3`'s list is `st_dup_takes.csv` three times (300 rows); `arm_sym3`'s list is three blocks of the
  same 100 clips, copies `aug_arm/sym/` (= `arm_sym`'s copy: the doses are nested), `aug_arm/sym2/`, `aug_arm/sym3/`.
  So 300 of 491 clips (61%) are shifted, against 100 of 291 (34%) at the low dose. `dup3` and `arm_sym3` contain
  exactly the same 491 clips, differing only in the elbow position of the 300 added copies.

- **The base** is the 2-shot dictionary takes (191 clips: 200 takes, 9 words deduplicated to one take). **The copied
  clip** of every word is the clip `st_dup_takes.csv` already adds: take 1, same start / end frames. So `dup` is the
  person205 grid's `dup` exactly (same list, same name: a second reproduction gate), and `dup`, `arm_sym` and
  `arm_pak` contain exactly the same 291 clips, differing only in the elbow position of the 100 added copies.
- **`arm_sym` offsets:** one draw per word, (outward, down) ~ U(−0.30, +0.30) shoulder widths each, applied to BOTH
  elbows (each in its own outward / down frame). Symmetric around zero; the range covers the size of PakSign's offset
  (largest component 0.243) but not its direction. Drawn: medians 0.010 / 0.004, extremes ±0.30.
- **`arm_pak` offsets:** one strength per word, s ~ U(0, 1.5), times PakSign's vector per role:
  **dominant (+0.06602, −0.20222), other (+0.16224, −0.24295)** = PakSign's median rest elbow position minus the
  dictionary's (table in §1; the dictionary medians were measured on exactly the 100 clips being copied). Drawn:
  dominant down from −0.012 to −0.299 (median −0.151), other down from −0.015 to −0.359 (median −0.181).
- **`arm_sym3`'s copies 2 and 3** use the same U(−0.30, +0.30)² rule with their own draws (copy 2: medians −0.036 /
  −0.016; copy 3: −0.025 / −0.025; all within ±0.30).
- **Reproducible:** each draw comes from `numpy.random.default_rng([20261123, family code (11 arm_sym, 12 arm_pak),
  word id] + [copy index if 2 or 3])`; copy 1 keeps the v1 seed, so `arm_sym`'s files did not change content. Every
  copy's source, frames, family, copy index, the arms that use it, its seed, dominant side, shoulder width, draws,
  offsets and the normalised delta added to each elbow are recorded in `configs/arm_offsets.csv` (641 rows: 400
  training copies, 241 elbow test copies). The arrays are reproducible; the file bytes carry the zip write time, so
  their hashes are fixed only at the freeze (§11).
- **Elbow test copies** use the diagnostic's own per-set offsets (PakSign minus that set, `params.json`
  `forward.elbow`), so `hfad_elb`, `hassan_elb`, `p205_elb` are the diagnostic's "elbow" variant stored as files.
- **Runs:** 6 arms × 6 seeds = 36. **GPU estimate** from the person205 rate (0.000316 h per training clip per run, 4
  runs side by side on a T4): 6 × (191 + 3 × 291 + 2 × 491) = 12,276 clip-runs × 0.000316 = 3.88 h, plus the 6.5%
  overhead measured on the person205 run (architect's figure) = **about 4.1 h**. Scoring eight test sets (1,028 clips
  per run, vs 755) may add a little more. Hard stop 7 h. Account alifsayali (about 7.1 h of 30 used this week before
  this run), everything private.

## 6. Decision rules (written before any run)

Machinery exactly as `scripts/rep_stats.py` (imported, not copied): crossed bootstrap of paired per-clip differences
(10,000 replicates, seed 0; the 100 word ids drawn once per replicate and applied in every test set; PakSign's 5
people drawn with replacement), plus seed noise. SE = sqrt(SE_boot² + seed term). Seed term per test set: var of the 6
seed-wise values / 6 (no floor); on a summary: max(var, floor) / 6 where a floor is given.

**Q0 (primary, mechanism, decided on the HIGH dose).** Per clean set t (hfad, hassan, p205), the elbow cost of an arm
is C_t = RR(t) − RR(t_elb), paired by clip. Summary = mean of the three sets, each weighing the same. HFAD counts here
(this is a question about the model's sensitivity, not about a person).
- D = C(`dup3`) − C(`arm_sym3`) (difference of differences). Seed floor on the summary **0.000088** = 2 × 0.000044,
  the single-seed variance of the elbow drop over the six `ctrl` models (GAP.md line 54). This floor assumes the two
  arms' costs vary independently over seeds; `dup3` and `arm_sym3` share batches and augmentations per seed, so their
  seed-wise D varies less, the floor will likely bind, and it is conservative.
- **First, there must be a cost to reduce:** if C(`dup3`) is not > 1.645 SE(C(`dup3`)), Q0 is **UNCLEAR** with the
  reason "no clear cost of the elbow shift under dup3", whatever D is.
- Otherwise **REDUCED** if D > 1.645 SE. If `arm_sym3` still keeps a clear cost (C(`arm_sym3`) > 1.645 SE), the report
  adds the label **"partly reduced"**.
- Otherwise **NOT REDUCED** if H = C(`arm_sym3`) − 0.5 × C(`dup3`) > 1.645 SE (`arm_sym3` clearly keeps more than half
  of the cost).
- Otherwise **UNCLEAR**.
- Reported alongside: C(`ctrl`) (against the diagnostic's 0.020), the share removed D / C(`dup3`), and the same table
  for `arm_pak` against `dup` (shown, not judged: it is trained toward the very position the elbow sets imitate).

**Low dose (secondary, a second dose point).** The same quantities for `arm_sym` against `dup`: C(`dup`), C(`arm_sym`),
D(low) with the same floor, and for PakSign d(low), its SE (with Q1's floor) and the clean-set summary. Its Q0
quantities are described by the same logic as the high dose (including "no clear cost ..." and "partly reduced"), as a
description, not a verdict. No verdict is attached to the low dose, and it cannot change anything on its own.

**Dose reading (fixed now, descriptive, no test attached):** "**dose-response consistent**" if D(high) > D(low),
otherwise "dose-response not consistent". Both D values are printed next to it.

**Q1 (primary, the product question, HIGH dose).** d = `arm_sym3` − `dup3` on `paksign` (RR). SE = sqrt(SE_boot² +
max(var, **0.00077**) / 6): the floor is the 6-seed variance of `dup` − `ctrl` on PakSign (0.000767), measured by the
reviewer from the person205 grid's already-scored logits (`results/analysis_arm_aug/review/power_from_rep.json`;
nothing new was scored). The same floor applies to Q2 and to the low-dose PakSign quantity.
- **HELPED** if d > 1.645 SE **and** no harm on the clean sets: the mean of `hassan` and `p205` for `arm_sym3` − `dup3`
  is not below −1.645 SE (its own SE, no floor). `hfad` is reported and never counted (the recipe was chosen on it; it
  is the most re-used set).
- **HURT** if d < −1.645 SE.
- Otherwise **UNCLEAR** (not "no effect"). A PakSign gain together with clean-set harm is UNCLEAR and labelled so.

**Q2 (supporting).** The Q1 rule (with the same floor) for `arm_pak` − `dup` (low dose). It cannot change the
recipe on its own.

**Q3 (supporting, test-time).** `paksign_cut` − `paksign`, paired by clip, under `ctrl` and under `arm_sym3` (the
other arms shown): "cutting helps" if d > 1.645 SE, "cutting costs" if d < −1.645 SE, else "no clear effect". Under
`ctrl` this re-measures the diagnostic's +0.031 with the same six models (now at full precision on the GPU); it is not
new evidence about the cut.

**Role rule.** The arm-position augmentation joins the product recipe **only if Q1 = HELPED at the high dose AND
`arm_sym3` − `ctrl` > 0 on PakSign** (point estimate; the product today is `ctrl`, so the new recipe must at least not
read PakSign worse than it). The recipe would then add three shifted copies of take 1 per word. Q0 = REDUCED with Q1
UNCLEAR is recorded as "the model can be made elbow-robust, but that did not show on PakSign". A low-dose gain or
Q2 = HELPED with Q1 UNCLEAR is a lead for a later plan, never a recipe change.

**What the test can see (stated now so that UNCLEAR is not read as a surprise).**
- Q1 is one test set. The reviewer measured, from the person205 grid's already-scored logits, that `dup` − `ctrl`
  on PakSign (adding repeated copies of take 1, the closest earlier contrast to this one) has **SE 0.0173** (bootstrap
  part 0.0132, seed variance 0.000767). **If the high-dose contrast behaves like that one (NOT VERIFIED)**, then with
  the 0.00077 floor SE = sqrt(0.0132² + 0.00077 / 6) = 0.0174, the **1.645 SE threshold is about 0.029 RR**, and about
  **0.043 RR** gives 80% power (2.49 SE). The floor alone sets a lower bound: even with no bootstrap noise the SE
  cannot fall below sqrt(0.00077 / 6) = 0.0113 (threshold 0.019). Adding a whole person (`rep` − `dup`) had SE 0.048,
  so a contrast that changes predictions more could be noisier.
- **What is not known:** whether a higher dose gives a larger PakSign gain at all, and how large. The diagnostic only
  says that the elbow step costs the clean sets about 0.045 RR on PakSign's matched words; if PakSign's own elbow
  placement costs it as much and the high dose removed all of it, d would be about 0.045, below the size this test sees
  reliably. Nothing measured says the dose pair changes this. **UNCLEAR is the likely Q1 verdict, and by the role rule
  UNCLEAR keeps the recipe as it is.**
- Q0 has more power but is not strong either: C(`ctrl`) was 0.020 (SE 0.0076); SE(D) is expected around
  0.008-0.012 (not measured for this design), so REDUCED needs `arm_sym3` to remove most of the cost (about
  0.015-0.020 RR). The higher dose makes that more plausible than at the low dose, but by how much is not known. If
  `arm_sym3` does nothing, H ≈ 0.010 with a similar SE, so NOT REDUCED is also hard to reach; UNCLEAR is a real
  possibility for Q0.
- The dose reading compares two noisy D values with no test; it can come out "not consistent" by chance.

## 7. Guards and freeze

- **Reproduction gates:** `ctrl` and `dup`, seeds 0-5, are compared with the person205 grid's `ctrl` and `dup`
  (`results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/`, run 2) on `hfad`, `hassan`, `paksign`, `p205`.
  - Exact equality is possible (run 1 and run 2 of the person205 grid were bit-identical on one image).
  - **Fallback (as HFAD_REP_PLAN.md §7):** if not exactly equal but every run's training clips, class order, settings
    and data hash equal the reference's and the code commit is as frozen, the analysis goes on with this grid's own
    contrasts (none depends on the older run) and the report says "reproduction approximate" with the largest logit
    difference and the share of clips with an identical top-5. If a training list, a setting or the data hash
    differs, stop.
- **Leak guard by (test set, full relative path):** no training clip, shifted or not, is a test clip, and no training
  copy is made from a test clip; every shifted training copy is made from a dictionary training take; every elbow
  test copy is made from its own test clip; every extra list is its block(s) of `st_dup_takes.csv`'s clips row by
  row (`dup`, `arm_sym`, `arm_pak`: one block; `dup3`, `arm_sym3`: three), so each dose pair adds the same clips (word,
  frames, source) and differs only in the copy paths.
- **Exact clip counts:** 100 / 41 / 273 / 100 / 273 / 100 / 41 / 100. The Kaggle run refuses to start unless every file
  the lists and test sets name is present with its frozen SHA-256 (`arm_data_manifest.csv`) and every test set has
  exactly its clips; the scorer requires the exact clip set, words and frames per test set and the frozen test-set
  hash and data hash.
- **The scorer refuses** unless the plan has an Addendum 1 heading **at the start of a line** (a mention inside a
  sentence or a quoted block does not count), every core file (lists, offsets, grids, the experiment's scripts, the
  code they run including every `rumooz_ml/*.py`, the tests, `params.json`, every aug_arm file and every source / test
  file, the reference runs) is listed with a matching hash, the plan text above Addendum 1 equals the frozen commit's,
  the checkpoint in the console log is the frozen J, and the PakSign plan has an Addendum 8 heading line pointing here.
  It refuses a dirty working tree, plans not committed as on disk, a dirty or unknown code commit in any run (and at
  HEAD), any frozen file under `scripts/`, `configs/`, `tests/`, `rumooz_ml/` that differs at that commit, an earlier
  `ARM.md` in the output folder (a grid is scored once), non-finite logits and copied runs.
- **Code bundle:** `scripts/arm_kaggle_kernels.py --code` builds `rumooz-code-arm.zip` from the freeze commit and runs
  `scripts/kaggle_preflight.py` on it (data hash must equal the person205 run's `8f9ea3ffc3cc`; GIT_COMMIT clean and
  matching); it refuses to finish otherwise.
- **Addendum 1** (before the Kaggle run, so before any score) records the commit of this text, the hashes of every
  core file (`python -I scripts/arm_common.py freeze-lines`), checkpoint J's hash (as the person205 plan's Addendum 1),
  the Kaggle datasets, and the PakSign plan's Addendum 8.
- **Console hygiene and sealed outputs.** `scripts/arm_kaggle_run.py` sends the trainer's whole output to
  `results/SEALED_train_grid_console.log` and lets through to the Kaggle console only lines that start with a known
  progress / count / hash / loss prefix and hold no metric word; the `[result]` lines and the aggregate table never
  reach the console, and the kernel wrapper prints no summary file. **What the console really shows with 4 workers**
  (reviewer's finding): the setup lines (file counts, SHA-256 check, checkpoint hash), the trainer's data-loading
  lines, `[workers]` start / exit lines, and a line "[runs] k of 36 finished" every 2 minutes that the runner computes
  by counting run JSON file NAMES (never opening them). The workers' own run / epoch / progress lines do not reach
  the console (they go to the workers' logs).
- **Nobody opens anything under the run's `results/` except file counts before `scripts/arm_stats.py` has passed all
  its gates:** not the run JSONs, `aggregate.md` / `aggregate.csv` / `results.csv`, `train_grid.log`,
  `train_grid.w*.log`, nor `SEALED_train_grid_console.log`. Before that, only the console and file counts are read.
- **Freeze hashes (review M4):** binary files (npz, npy, zip, model files) are frozen by their RAW bytes, i.e. their
  real SHA-256; only text files use the CRLF → LF convention of earlier freezes. (217 of the 641 aug_arm npz files
  contain CRLF byte pairs, so the text convention would not have given their real SHA-256.)
- **The staged data manifest** `kaggle_upload/arm/rumooz-arm-data/arm_data_manifest.csv` is a core frozen file; the
  scorer checks that its data rows are exactly the aug_arm files in use and that each row's `sha256` is the local
  file's raw SHA-256 (the Kaggle run checks the same SHA-256 on the uploaded copies).
- **Read-only data check:** `arm_make_sets.py --check` recomputes every aug_arm copy in memory from its source and
  its offset (offsets recomputed from the seeds and `params.json`, compared with `configs/arm_offsets.csv`), compares
  all arrays with the files on disk, recomputes every list, writes nothing, and exits non-zero on any difference.
- **Order (fixed):** final `arm_make_sets.py` run (done, 23 Nov) → `arm_make_sets.py --check` → commit → freeze lines
  (`python -I scripts/arm_common.py freeze-lines`) → Addendum 1 and PakSign Addendum 8 → commit → build the code
  bundle from that commit (`arm_kaggle_kernels.py --code --no-data`) → pre-flight → upload → run. **No rebuild of
  data after the freeze lines** (rebuilding would change the npz bytes; the data-staging builder refuses if its
  manifest would change).
- **Smoke test before the freeze:** one local CPU run of the largest arm (`arm_sym3`), 1 epoch, to check it trains on
  exactly 491 rows and loads every test set with the right count; its output goes to a file and only the clip-count
  lines are read. Its outputs are deleted; no number from it is used.
- No frozen file of an earlier plan is edited. New files only.

## 8. What this cannot tell

- **Where PakSign's elbows come from.** A gain from moved elbows does not say whether PakSign's high elbows are
  posture, camera angle or extractor.
- **The dose.** The high dose shifts 300 of 491 clips (61%, three fixed shifts per word), the low dose 100 of 291
  (34%). Two points do not give a dose curve, and the high dose also adds 200 more repeats of take 1 (matched by
  `dup3`). UNCLEAR or NOT REDUCED at the high dose may still mean "too little" or "wrong kind of variety".
- **Generic vs aimed.** `arm_sym` / `arm_sym3`'s range (±0.30) was chosen from the SIZE of PakSign's offset; only its direction is
  generic. `arm_pak` is aimed at PakSign's points (aggregate medians), which is why it is supporting evidence only.
- **Q0 for `arm_pak`** is close to true by construction (trained toward the position the elbow sets imitate).
- **Q3 under `ctrl`** uses the same six models as the diagnostic: it is a full-precision re-measurement, not new
  evidence about the cut.
- **Other people.** PakSign is 5 people and 11 words; the clean sets are three single signers. A recipe change still
  needs phone recordings from more signers.
- **The stretch side effect** (§4) moves the hand slightly with the shifted elbow during training.
- **What a Q1 gain would mean.** `arm_sym3` differs from `dup3` only in the elbows of the repeated copies, but a
  PakSign gain could come from ANY variety on those copies (the model seeing the same clip slightly differently),
  not specifically from elbow position. Only Q0 speaks to elbows, and only on the clean sets.
- With several questions asked at once, only Q0 and Q1 at the high dose are primary; the low dose, the dose reading,
  Q2 and Q3 are supporting.

## 9. If something does not work

- **A reproduction gate fails on a training list, a setting or the data hash:** stop, find out why, do not score.
- **The Kaggle session is cut off:** the grid resumes; finished runs are kept. If the resumed session runs on a
  different Kaggle image, all 36 runs are run again in one session rather than mixing environments.
- **The pre-flight fails:** do not upload; fix the bundle (line endings or commit) and build again.

## 10. Choices made while building (the architect can overrule any before the freeze)

1. **Base and copied clip.** The base is the 2-shot takes and the copied clip is take 1 (`st_dup_takes.csv`'s clip),
   one copy per word, rather than "one copy of each base clip" (both takes: 382-clip arms). Reason: then `dup` IS the
   person205 grid's `dup` (same list and name), which gives the second reproduction gate the brief asked for "if
   possible", and the clip counts equal a contrast that has been run before. Cost: a smaller dose (34% of clips).
   The shots-0 `st_pair` construction was not used because its control (`pair` + the pair again, 400 clips) exists
   nowhere and duplicated-take words would get take 1 four times.
2. **Data copies, not a trainer option.** No option of the frozen trainer does a per-clip pose-joint offset:
   `stretch_p` scales the upper arm about the shoulder AND rebuilds the forearm and hand from the new elbow
   (`rumooz_ml/augment27.py` `body_stretch`), so it is not equivalent. The copies are new files under
   `data/landmarks/aug_arm/` added through the existing `extra_train` (pairs_csv) mechanism.
3. **Roles, not sides.** The brief says "per arm side"; the diagnostic's step and the calibration use roles (dominant /
   other arm, by wrist travel), so the vectors are per role. On a clip the role maps to one side.
4. **One draw per clip moves both elbows** (a posture change moves both arms), in both shifted arms.
5. **`arm_sym` range ±0.30 shoulder widths, uniform per component.** Covers PakSign's largest component (0.243) with
   room; size taken from PakSign's aggregate, direction not.
6. **Constant shift over all frames,** measured on the frames the loader reads, as the diagnostic does on the clip it
   is given.
7. **Face rows NaN, float16, compressed** (as the Kaggle landmark package); float16 rounding stated in §4.
8. **Elbow test sets use the diagnostic's per-set offsets** (so they are the diagnostic's "elbow" variant), not the
   dictionary vector.
9. **Q0 verdicts.** "REDUCED" is one-sided on D. "NOT REDUCED" is defined as "the step clearly costs under the control
   (`dup3`) and the shifted arm (`arm_sym3`) clearly keeps more than half of it", so that NOT REDUCED is a positive finding, not a missing one.
10. **Q1 HURT** is read on PakSign alone; a PakSign gain with clean-set harm is UNCLEAR, labelled.
11. **Floors.** Only Q0's summary has a floor (from the diagnostic's six `ctrl` models). Q1 / Q2 / Q3 are single test
    sets (rep_stats' per-set rule: no floor). The clean-harm summary has no floor: there is no earlier contrast of the
    same shape, and a larger SE would only make harm harder to see.
12. **person205's test files** come from the existing `rumooz-rep-data` dataset (the run places only those 100 files);
    the new `rumooz-arm-data` holds only the 641 aug_arm files plus the manifest.
13. **PakSign cut (rule R1)** computed with the diagnostic's own code (`gap_transforms.trim_to_sign`, rest pose pooled
    per PakSign person over the unchanged clips, min keep 0.4): 273 clips, median 59.6% of frames kept (minimum
    40.6%), 4 whole-clip fallbacks (aggregate numbers only).
14. **A grid is scored once:** the scorer refuses if `ARM.md` already exists in the output folder.
15. **The dose pair was added by the architect** (23 Nov 2026, v1.1), before any review and before any score, after
    the builder flagged the small dose of v1. The high dose decides Q0 and Q1; the low dose became secondary.
16. **Nested doses.** `arm_sym3`'s first copy is `arm_sym`'s copy (same file); copies 2 and 3 have their own draws
    (seed adds the copy index). So the high dose = the low dose + two more independent copies.
17. **`dup3`'s three blocks** are the unchanged dictionary file listed three times (extra-list name `arm_dup3`); no
    new file is needed.

## 11. Not verified

- That the Kaggle run reproduces the person205 grid's `ctrl` / `dup` exactly (the Kaggle image may change; the
  fallback covers it).
- The size of the stretch side effect in practice (§4 is arithmetic, not a measurement).
- Whether the GPU estimate holds (4.1 h = the person205 training rate plus the architect's 6.5% overhead figure,
  which the builder did not re-measure; eight test sets may add more).
- Whether the PakSign SE or the size of any gain changes with the dose (§6); that the high-dose contrast behaves like
  `dup` − `ctrl` (SE 0.0173) is an assumption.
- The arm_sym3 − ctrl point estimate in the v2 cross-check is taken from the scorer's output (the reviewer's
  implementation does not compute it).
- The aug_arm file BYTES (not the arrays) change every time `arm_make_sets.py` runs (zip write time inside the npz),
  so the files must not be rebuilt between the freeze and the upload.
- The power ranges in §6 are rough: the PakSign SE for this kind of contrast is bracketed, not measured.
- Which dictionary video take is "take 1" is whatever `st_make_sets.py`'s draw gives (as in every earlier plan).
- The local CPU smoke run checks clip counts and loading only, not GPU behaviour.

## 12. Draft of the PakSign plan's Addendum 8 (to be pasted into `docs/ml/PAKSIGN_TEST_PLAN.md` at the freeze)

> ## Addendum 8: seventh scored use as a test set (23 Nov 2026, before the score)
>
> - PakSign (273 clips, `configs/paksign_test.csv`, unchanged) is used once more, as a **test set only**, by the
>   arm-position augmentation experiment: `docs/ml/ARM_AUG_PLAN.md` (frozen in its own Addendum 1, with its own
>   scorer `scripts/arm_stats.py`).
> - **What is scored:** 36 new fine-tuning runs (6 arms × seeds 0-5, checkpoint J) on Kaggle, each scored once on the
>   273 clips in exactly **two versions**: unchanged, and cut to the sign with rule R1 (start / end frames frozen in
>   `configs/arm_test_paksign_cut.csv`, computed from PakSign's points only, as the phone-gap diagnostic's "trim"
>   variant). Scored once; nothing is tuned or selected afterwards.
> - **PakSign points shape one training arm:** `arm_pak` moves the elbows of dictionary training copies toward
>   PakSign's median rest elbow position (aggregate medians already frozen in
>   `results/analysis_phone_gap/calibration/params.json`). This arm is labelled "tuned to the test set's points" and
>   cannot change the recipe on its own. `arm_sym`'s range was chosen from the size of that offset only.
> - No PakSign clip is trained on. Per-clip PakSign numbers stay local; only aggregate numbers are reported.
> - Before the freeze, two 1-epoch local smoke runs (CPU, checks of clip counts) loaded and scored PakSign as part of
>   the trainer's normal end-of-run evaluation. The builder saw the first run's chance-level table by accident and
>   used nothing from it; the second run's output was not read (only its clip-count lines). Both outputs were deleted.
> - Earlier scored uses: Version A, Version B, FDMSE, Spreadthesign, person205, phone-gap diagnostic.
> - Nothing in Addendum 2's frozen files changes. The earlier results stand as reported.
> - After this use PakSign may still go into final training, after which it is no longer a test set.

## Build record (before the freeze, before any score)

Files written by the builder (new files only; no tracked file changed): `scripts/arm_common.py`, `arm_make_sets.py`,
`arm_stats.py`, `arm_kaggle_kernels.py`, `arm_kaggle_run.py`; `configs/experiments/arm/arm_grid.yaml`;
`configs/arm_train_sym.csv`, `arm_train_pak.csv`, `arm_train_dup3.csv`, `arm_train_sym3.csv`,
`arm_test_paksign_cut.csv`, `arm_test_hfad_elb.csv`, `arm_test_hassan_elb.csv`, `arm_test_p205_elb.csv`,
`arm_offsets.csv`; `tests/test_arm.py`; 641 landmark files under `data/landmarks/aug_arm/` (git-ignored). Builder's
checks, 23 Nov 2026 (v1.1; to be re-checked by the architect):

- `arm_make_sets.py`: 400 training copies (sym, sym2, sym3, pak × 100), 100 / 41 / 100 elbow test copies, 273 cut
  PakSign rows; lists arm_sym 100, arm_pak 100, dup3 300, arm_sym3 300 rows; offsets CSV 641 rows; elbow test copies
  equal the diagnostic's in-memory step to 3.9e-4 image units (float16).
- v2: `pytest tests\test_arm.py -q`: **31 passed** (adds the M1 / M3 branches, the Q1 floor, raw-byte hashing,
  the data-manifest check, the read-only `--check`, the run counter). v1.1: **27 passed** (synthetic grids only for the scorer: high-dose REDUCED / HELPED,
  UNCLEAR, NOT REDUCED, HURT, gain-with-harm, a low-dose-only gain that decides nothing, both dose readings, cut
  readings, every refusal, reproduction exact / approximate / stop; the console filter).
- **Smoke run v1** (CPU, `arm_pak`, 1 epoch): 291 clips; its console printed its own 1-epoch aggregate table (chance
  level), which the builder saw; not used. **Smoke run v1.1** (CPU, `arm_sym3`, seed 0, 1 epoch, checkpoint J from
  `results/st_smoke/models`; output to a file, only clip-count lines read): trained on exactly **491** rows (191 main +
  300 extra), loaded 100 / 41 / 273 / 100 / 273 / 100 / 41 / 100 test clips; its recorded list hash and all seven
  test-set hashes are among the scorer's candidates. Outputs of both deleted; no number from them is used.
- **v2 `arm_make_sets.py --check`** (read-only): 641 aug_arm files recomputed in memory and compared with the files
  on disk (all arrays), 8 lists recomputed: **0 differences, nothing written**; a raw-SHA-256 snapshot of the 641
  files, the lists, the offsets CSV and the data manifest (656 files) was identical before and after.
- **v2 cross-check** (`results/analysis_arm_aug/review_v2/crosscheck_v2.py`, `crosscheck_v2_out.txt`): the v2 scorer
  on the reviewer's six synthetic grids against the reviewer's `my_stats.py`: 88 numbers per grid agree to 1.7e-16 or
  better; every verdict equals the v2 rules applied to the reviewer's own numbers. The only differences from the v1.1
  rules are the expected ones: the floored PakSign SE of Q1 / low dose / Q2 on all six grids (e.g. Q1 0.0204 → 0.0226
  on s1), and Q0 on grid s5 (no cost under `dup3`, negative cost under `arm_sym3`): REDUCED → UNCLEAR (M3). No Q1
  verdict or role changed on these grids.
- **Kaggle staging** (`kaggle_upload/arm/`, git-ignored, nothing uploaded): `rumooz-arm-data` 641 npz (39.4 MB) +
  manifest with 614 verify rows; kernel folder `alifsayali/rumooz-arm-ft`; code zip built from the dirty working tree
  for the check only.
- **Pre-flight on that zip:** DATA HASH OK (`8f9ea3ffc3cc` = the person205 run's); COMMIT PROBLEM `9f90e4a-dirty`
  (expected: nothing is committed yet) → PRE-FLIGHT FAILED for this test zip. The real zip must be rebuilt from the
  freeze commit (`arm_kaggle_kernels.py --code` without `--allow-dirty`) and pass. The bundle also picks up the
  untracked `configs/experiments/m3_prelim_cpu.yaml` from the working tree (pre-flight warning; not part of this
  experiment).

## Review log (v1.1 → v2)

Blind review of v1.1 (Opus 5.5 high), 23 Nov 2026: "RUN WITH FIXES", no High findings. It checked all 641 data files
and the guards, and its own scorer agreed with `arm_stats.py` to 1.7e-16 on 6 synthetic grids
(`results/analysis_arm_aug/review/`). The architect's decisions, applied by the builder:

- **M1, role rule:** joins only if Q1 = HELPED at the high dose AND `arm_sym3` − `ctrl` > 0 on PakSign (point
  estimate). Done: §6, `arm_stats.py` (`high_beats_ctrl`), test `test_review_v2_rules_m1_m3`.
- **M2, Q1 seed floor 0.00077** (6-seed variance of `dup` − `ctrl` on PakSign, 0.000767 in
  `review/power_from_rep.json`, verified by the builder in that file; from already-scored logits), also on Q2 and the
  low-dose PakSign quantity. Done: `arm_common.Q1_FLOOR`, scorer, §6, tests.
- **M3, Q0 needs a cost to reduce:** UNCLEAR "no clear cost of the elbow shift under dup3" unless C(`dup3`) > 1.645 SE;
  label "partly reduced" when REDUCED but C(`arm_sym3`) > 1.645 SE; same logic as a description at the low dose.
  Done: `arm_stats.q0`, §6, tests.
- **M4, freeze and bytes:** raw-byte hashes for binary files (`arm_common.file_hash`, used by the freeze lines, the
  freeze check and the commit check); the staged `arm_data_manifest.csv` is a core frozen file and the scorer checks
  every data row's raw SHA-256 (`arm_stats.manifest_problems`); `arm_make_sets.py --check` (read-only; run once: 0
  differences); the order of steps in §7; the data-staging builder refuses if its manifest would change.
- **L5:** Addendum 8 draft says that two smoke runs scored PakSign as part of the trainer's normal evaluation and what
  was and was not seen (§12).
- **L6:** §7 says what the console really shows with 4 workers; the runner now prints "[runs] k of 36 finished" from
  file names; the "nobody opens" list covers everything under `results/` including `train_grid.w*.log`.
- **L7 (architect):** the two untracked project files are committed by the architect before the freeze.
- **L8:** §6 says the Q0 floor assumes independent arms and is conservative here.
- **L9:** §8 says a Q1 gain could come from any variety on the repeated copies; only Q0 speaks to elbows.
- **Power text:** §6 now uses the reviewer's measured SE 0.0173 for `dup` − `ctrl` (threshold about 0.029 RR with the
  floor, about 0.043 RR for 80% power), marked NOT VERIFIED for the high-dose contrast.
- **Cross-check of the changed scorer:** see the build record (v2 cross-check).
