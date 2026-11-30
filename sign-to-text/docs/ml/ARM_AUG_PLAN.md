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
## Addendum 1: freeze (23 Nov 2026, about 17:20 PKT; before the Kaggle run and before any score)

- plan text frozen at commit `96bf79d`
- ckpt `joint_stgcn` sha256 `29404c4248babb48b713e9e9f61929839c038cebc37116b6eb47ac3829e2c382`
- **Nobody has scored any arm of this experiment.** The only training runs so far are the builder's two 1-epoch
  CPU smoke runs (`arm_pak`, then `arm_sym3`); their outputs were deleted. The first one's chance-level table was seen
  by the builder by accident; nothing from it is used. Ali is offline for this step; he delegated it on 23 Nov ("you
  have full autonomy", "do the rest").
- **What was known before this freeze (said openly):** the phone-gap diagnostic's results (`results/analysis_phone_gap/
  GAP.md`), which motivated the experiment; the reviewer's figures from already-scored person205 logits (§6); the
  point statistics of PakSign that set `arm_pak`'s direction and the ±0.30 range (§5).
- **Checks at the freeze (Claude's runs, 23 Nov):** `tests/test_arm.py` 31 passed; `arm_make_sets.py --check`: 641
  files recomputed in memory, 0 differences, nothing written.
- **Reviewer's data check and scorer cross-check:** `results/analysis_arm_aug/review/` and `review_v2/` (641 files
  verified; the scorer agrees with an independent implementation on 6 synthetic grids, largest difference 1.7e-16).
- **PakSign:** this is its seventh scored use; the PakSign plan's Addendum 8 is in the same commit as this addendum.
- **After this commit, in this order:** code bundle built from this commit, pre-flight, upload, run. No data rebuild.
- Frozen files (text: SHA-256 after CRLF -> LF; binary files: raw SHA-256; 1,425 files):

- `configs/arm_test_hassan_elb.csv` sha256 `bc38e079cfbe1f306b7459d8edaf55a1847fb2ed020b37c49e2d3e797e1d8eb9`
- `configs/arm_test_hfad_elb.csv` sha256 `5a2749a5e866b5abfe86d6417ddeb6a26f3e18c2af463c321fcccd32e3c6f37d`
- `configs/arm_test_p205_elb.csv` sha256 `535a367024082af8ab1428ccbbee0f48e0aff9586b871336056d1412a1557bb7`
- `configs/arm_test_paksign_cut.csv` sha256 `5054b243bd9d541ae4d01881741366f081e5a9bdba3e8e62b2c5f2e0b891fd99`
- `configs/arm_train_dup3.csv` sha256 `10c62b9db668f4d4a7bd82aa780895ac4e8e4fd1042e5f8a995880dc6562ba10`
- `configs/arm_train_pak.csv` sha256 `3078d2c516d2cbbd9dd1ee0d687f069e8d4352095bd142bbaa2639cf20bef03c`
- `configs/arm_train_sym.csv` sha256 `edfc0f21a67de945cbc6cd12db0a5604fcf4fd9bbfc9db7d7a284e2f12e7b9c5`
- `configs/arm_train_sym3.csv` sha256 `a36d11a08e1e4ca8cc6b38fde5d6fcc72aeb147523ce3aa272d4265e4abfbd72`
- `configs/hassan_test_pairs.csv` sha256 `23799217e8c1028dfe2aa8ec6c74c56c86a6dfbb59031d57f832578d98889fd3`
- `configs/paksign_test.csv` sha256 `bbf42cee4ccf83aa4165808cb03eb8a6637cb511bbe54758cd2c045b8edc7a57`
- `configs/rep_test_p205.csv` sha256 `51b37e5d7aa518479ef36cfb198dc111532af2aa74a7d9aaf315cd69076f6f71`
- `configs/st_dup_takes.csv` sha256 `168b7108a390321e9b99657e5d7c8e5115ed79cf983bee81c6b3c5451839e810`
- `configs/test_pairs_100.csv` sha256 `d5d88afcdc8c6c432cbef66a55ba4db13f96bfaa5d9fa17cce9d6087d2906ce2`
- `configs/experiments/arm/arm_grid.yaml` sha256 `4602d511e17376b33eb2e82e4c7d451dca4dad2573705a6cc9a1885f86d14877`
- `configs/experiments/rep/rep_grid.yaml` sha256 `4f8b2b35cf0db4ca2d3e4174e79ea49a7947155a7822ee93d5d495b082ff1b91`
- `scripts/arm_common.py` sha256 `afba21e51ee6f01a75a5ddfbdbb62e42415859bd62196de4cf35ef23d56bb2a2`
- `scripts/arm_make_sets.py` sha256 `947af7e8eb9376914b2e5d93efa06650190bba0e3fa0604a082cd65876d62a0e`
- `scripts/arm_stats.py` sha256 `9abd83ca3a0602f8236e8c35c2d80a7d1341e26ec5b57f0ce072b81359de4430`
- `scripts/arm_kaggle_kernels.py` sha256 `742594e3acc38d32793fe0ab4fbbec56847ff1c7ee8a2a3ab5fa536cbe3aec76`
- `scripts/arm_kaggle_run.py` sha256 `dac37535dfd16677aed6a667e8654a0bd3a8accb38c62c560bcf1a1ec545d9b0`
- `scripts/rep_common.py` sha256 `3f181cc674447ee65c4bf918ed710aab0d02051c430b42e52d62180dbd0afb78`
- `scripts/rep_stats.py` sha256 `f573a77403c2429c0d8bfc4dec4e0679b451080883cda91af24d437008c167bb`
- `scripts/gap_transforms.py` sha256 `53be898d28512c10c480a2855ebe3644d88c267f986cfee583c3909f6d5a1edf`
- `scripts/gap_common.py` sha256 `263ec9df0bb162efbffe89455c2ade3ad6562154f60b222e63d0942aeb0ba174`
- `scripts/train_grid.py` sha256 `fe9da72fc857924d8413571e51ebed76df4bb1ef138b0beca61f8f3291c30f15`
- `scripts/kaggle_preflight.py` sha256 `8aa19bd2bb55c17011f8d56719b3480bed8715621050b255a38b9172374064dc`
- `scripts/paksign_kaggle_run.py` sha256 `f38680053ebcff81a64cd7d7a55dd7bdd038faf9f2a5772a267743449c3d5f7d`
- `scripts/st_kaggle_run.py` sha256 `4d615ba00e57aa4931259d7cd67cf30c44642440b5d5b21f1d8c5ccef4a6103a`
- `scripts/m6_kaggle_kernels.py` sha256 `ca174999d7319612e70867a0c7d861af3d266ec7c78fa33372a8ebce833be3c8`
- `scripts/package_for_kaggle.py` sha256 `d00a68b78173520aeb227930355e34fd48ff81ff90a6156e532cce9d1849f7b3`
- `rumooz_ml/__init__.py` sha256 `52672e9c5e043a6ef0bb383100fea05871b8e64600317516ab0c951bbdd333fb`
- `rumooz_ml/asl_data.py` sha256 `fc5e8f199047029db5b7d0c30d774b31f4354002a0626a03efd7c34c66a98b00`
- `rumooz_ml/augment.py` sha256 `134969d8bb29b6c41fcf6c52a99c599bdef30b08eea7c6d1d7607493c12f6532`
- `rumooz_ml/augment27.py` sha256 `2b26a78fea4c5f44f1a8f88cb2f1941f434a3468b558de01f19c371f9dcb8191`
- `rumooz_ml/crawl.py` sha256 `133adfd6aff6bf807974ef2056d791a57f4287bc9a00c3f9075874917a614fa2`
- `rumooz_ml/dataset.py` sha256 `d6ae2912e83a942f785fe0fa2438b4d22af7b0748b0ce4bb88813e492daaaf5f`
- `rumooz_ml/extra_tests.py` sha256 `048a2d1bb3826be2f52033e42b78b6f06e2d4d9682d3e06fb15de94d012002b9`
- `rumooz_ml/extra_train.py` sha256 `31e42117399eaf5d9bf6083e2cb45f45ccb2c6d32a46fe0cbc0bfde833392b63`
- `rumooz_ml/hassan.py` sha256 `88e40834c8dab4455a908305eabb85823ec726a1ca0a84f053c0d5028f439108`
- `rumooz_ml/kaggle_setup.py` sha256 `0b9c6493c2e3d2069f7abe768e844f67f164c34fa586a941247f1c1b29a4cbcb`
- `rumooz_ml/landmarks.py` sha256 `a4a1c2fad79995a13e1b445e3f1e87848cc4a02fbc64d385761874b86ef30c1f`
- `rumooz_ml/landmarks_io.py` sha256 `6f91f5d94fc30d2584e2cc9adf5563b4fe22256e2eb80087da889bc0b8f1d0db`
- `rumooz_ml/manifest.py` sha256 `af0de038e012f0bab7578b41d86642149bfad77a3348b1f3970760bbb22a5b4a`
- `rumooz_ml/metrics.py` sha256 `fc92dbbb06c3d74e47625f91b79fb95223a4a5cf7ff7c10a03b259dd7ed6505d`
- `rumooz_ml/openhands_compat.py` sha256 `69883a581885374df66254cbca06dc92fae23bfa572115765d3c2a9d80231df4`
- `rumooz_ml/postprocess.py` sha256 `5fbbbc2e3af8d8dcdc31bfd0627cd938a0b268955f7969c468fbbd9788e8f236`
- `rumooz_ml/scores.py` sha256 `91c2acea5f2bf80975e7ef2896c0e53d5fb3ddc405eb01c34bbea1351d309672`
- `rumooz_ml/splits.py` sha256 `2454ad04efc8e99a6f725d609a8ae84f00993373658d62a7a52bf864e39d1bd9`
- `rumooz_ml/splitter.py` sha256 `ab38562dce362ac7770967b5303509cd5332b6e9a45dbab613f4b9c2e29cf6fb`
- `rumooz_ml/stitch.py` sha256 `fe3bba858a9a6fe8b623b87ed9d718f1908cc191f21e074161c2ee2b2f786f07`
- `rumooz_ml/train.py` sha256 `8b524ae462c375296ea807851c2352f574ea0e0a9f9e6b75eff77896f259990b`
- `tests/test_arm.py` sha256 `434b99623b4b3b53bacdaa28da8836078ba401d7e6bf081302ba0205772a1145`
- `configs/st_pair.csv` sha256 `5c14b83056a7d7180ba0bbd589c3ce43c04e8e15bd167048374c25ace092226b`
- `configs/paksign_words.csv` sha256 `996a31bcb63be228c18064c45c0c1ae44224cbbeb391b37b88f44634f0bd50fc`
- `configs/test_subsets.json` sha256 `375cb5affe6f9ba3525e8ae0545791078c830c3afe204b13ecc7b4f3e7263a00`
- `configs/hassan_test_subsets.json` sha256 `3fee62d61da1f5dfc17cf2ea684c096fed1c397a5ed7febcd6a9e92e3dbd5b7b`
- `configs/split_overrides.csv` sha256 `05245da990339cf59d78385897a651ff5e569645bb8746fb416e94c62ba07b4d`
- `configs/extra_variants.csv` sha256 `f64109afe8cf1b04600150a4d761efde7b495f7dd052cbf940a39636c4ca0627`
- `configs/arm_offsets.csv` sha256 `ff693fdbd525b7bde720af18cf9fd59b320399d5b9a940ebe16591a9df349026`
- `results/analysis_phone_gap/calibration/params.json` sha256 `cd23f1f60934d4fc650f9e51285c0f3f7e96bb4a6b86735371824c2eb21b9347`
- `kaggle_upload/rumooz-psl-landmarks/parts_manifest.json` sha256 `0c5cb0e24e8e7c7d5030f5b926942bf4605b1c7e6e64a6d162c29166cf1e8290`
- `kaggle_upload/arm/rumooz-arm-data/arm_data_manifest.csv` sha256 `6812eed8b33efb66d9e72fa3b1cf782e4dec7149c116bfa1393e5ffdf6f6410d`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_02.npz` sha256 `bab3befb98cb61e721b5dd84248cecd615e9cfaea8817669c5245cd9a69cf883`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_05.npz` sha256 `fea909b69ec15b05d6433ab404120f7de58958ba9f884a71754af8278cb10c94`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_06.npz` sha256 `b159b276703886c444e44e040ec2073f9e7af03332f5a8d99ee35ed876fbc2aa`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_07.npz` sha256 `dd61b8406e130ed049ef8339449f05603f45f7c559c4a9d798bb9231f05db9fd`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_08.npz` sha256 `cd05798a5bac297b3aa933407ecc17e27a2bc65be00e5ba331eadd855bed32c0`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_09.npz` sha256 `ead73117d6ba1553de4d536f25a04a794d1ecaa2e1696189ccc291e6bec9c4f3`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_10.npz` sha256 `44534db7a688fc9671375dfc1eda53b66fc73f67f56b0139fed58a99f3d04ff6`
- `data/landmarks/aug_arm/elb/hassan/9cS3RpxvRRY_11.npz` sha256 `93d381394c1211098d535d664ad3071bb6634e01543719bac3809af6984d01a7`
- `data/landmarks/aug_arm/elb/hassan/F-VUhO8c7Qo_05.npz` sha256 `ba6978170045c240922d433899fda7bf4120853fa9e361cd3e39b99798d862ab`
- `data/landmarks/aug_arm/elb/hassan/HSkpYka6Jfo_01.npz` sha256 `3733acbeaebcde378a1f297d890e73373d854f9947a638d5552b692daddd061a`
- `data/landmarks/aug_arm/elb/hassan/NkrBTZl0vG8_01.npz` sha256 `404489b63e272a729414f322eb894e086695b2a361faa09f0adb1f9204195b09`
- `data/landmarks/aug_arm/elb/hassan/NkrBTZl0vG8_03.npz` sha256 `df6b8af468f81d8f3e08e5cc9add988feec054a952a95aeda1d0097b853a4c19`
- `data/landmarks/aug_arm/elb/hassan/NkrBTZl0vG8_04.npz` sha256 `799b441795d087f1f48174d520d5072c949e6332a1197e18e6d0e7743dd2c107`
- `data/landmarks/aug_arm/elb/hassan/NkrBTZl0vG8_14.npz` sha256 `80180b35ed02d07fabd77b64ca697baf68ec42124669fa0c8023c7bcc6a433a4`
- `data/landmarks/aug_arm/elb/hassan/NkrBTZl0vG8_15.npz` sha256 `f1fc2232e0b67cf4930ca7294a1df5500ffe8aebc225d34f25887c920fefdcbb`
- `data/landmarks/aug_arm/elb/hassan/NkrBTZl0vG8_16.npz` sha256 `95c489ef229aa321b5599d639ca93c032bcf68b7447a9b8509c85d24a964d51d`
- `data/landmarks/aug_arm/elb/hassan/NkrBTZl0vG8_17.npz` sha256 `8899f3cc7ece5ed4d3b0050bc2301a433dcdecc5f9b0f0fb2f4f9f6763eabca5`
- `data/landmarks/aug_arm/elb/hassan/YyUS7Aw9aiA_04.npz` sha256 `43cff4915ee4c33492d5495a88a9905a9b6abfdc3de5046195f575faa0165a99`
- `data/landmarks/aug_arm/elb/hassan/YyUS7Aw9aiA_07.npz` sha256 `882a0f693227c8bbd9a9b24bda29469a37ce951a592ce7e834d1aa40848cfb89`
- `data/landmarks/aug_arm/elb/hassan/YyUS7Aw9aiA_09.npz` sha256 `d799d5c9a6719e369a3a245a8f552dede9f9ab2d979ea74f3ab0a57d387baff7`
- `data/landmarks/aug_arm/elb/hassan/YyUS7Aw9aiA_10.npz` sha256 `726c12331c50a56d4c2305b8b8f853d89f1cd55194058c5f2a4c717beb2c2b36`
- `data/landmarks/aug_arm/elb/hassan/YyUS7Aw9aiA_20.npz` sha256 `80219e981e5937ded5855421ea7b4505be1fd5a4f7bb2c2db650ac8feb5ff34b`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_01.npz` sha256 `6171c8911a8c75be22f838de1044745317c93239d4bda84070e97fb509d74d49`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_02.npz` sha256 `13a2993abb381e341d7829164748dd7c2e5e171b00c275004660281fcb43a850`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_04.npz` sha256 `55e7ad2bf777917ea556e4b4ba195e97ea78338a998476cc5c3dcb9242a4ca01`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_06.npz` sha256 `6b008195aa8a3550cd516fc1bc56575efe43d83c079965e0e8bf7e1c0575bdf8`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_08.npz` sha256 `15cc48077cac0851d1ca58a81d3b7f4603d5b17b16d495a44ba09c36fdb7a72c`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_09.npz` sha256 `a399891c81aa51c75729c104d7be0eeb2e626592ba3b39d0df394368e0414c1f`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_10.npz` sha256 `6e68d269e3cfe1b3460322de0564b718f79fa84b653a95c9913bd4df6bb1e4a9`
- `data/landmarks/aug_arm/elb/hassan/ZSrNnUIB6jQ_11.npz` sha256 `e30126c6f3686b41e30f50e9b122bd88d8b7808a27845df7dd4d82b00570ba69`
- `data/landmarks/aug_arm/elb/hassan/ahwB77lchB0_04.npz` sha256 `497b09cd93d415ddfd020b2e9ba8c780254f67b1bf4bcea67899511ae03dfc2b`
- `data/landmarks/aug_arm/elb/hassan/ahwB77lchB0_06.npz` sha256 `e5565d096525c12d719d1a9dcd2ab999f0655ccf650947c53e9bd20f680eea9f`
- `data/landmarks/aug_arm/elb/hassan/ahwB77lchB0_15.npz` sha256 `d1dc9a3aa6b7b6ae320d68c49970d5ffe0b0354031d96a231cc2e2f4b3c72139`
- `data/landmarks/aug_arm/elb/hassan/ahwB77lchB0_16.npz` sha256 `56c88eb10154b3c8e9d3c2d5b6b0d921d91331c3e9e0d9166cfbc0269689b321`
- `data/landmarks/aug_arm/elb/hassan/ahwB77lchB0_17.npz` sha256 `d4d5bbf843486f32e74069d985305c1a6a6881e81aa7258e4294039c28f7ca2c`
- `data/landmarks/aug_arm/elb/hassan/ahwB77lchB0_18.npz` sha256 `d3d205753830cd1c0c80ea613d01a6b667622076fa6812f6681f430c722dd601`
- `data/landmarks/aug_arm/elb/hassan/ft7M3_zfuDk_02.npz` sha256 `f0c66b0cc3cb59d29fd2ef887cf7fe4ac1280da01631b65d7e95740e5527dbb0`
- `data/landmarks/aug_arm/elb/hassan/p7tkjqLvSds_01.npz` sha256 `d259721121efd8bed4f2bcf03b10696bb45401dc45e7fd6edfc2e3e1c0626b1a`
- `data/landmarks/aug_arm/elb/hassan/p7tkjqLvSds_06.npz` sha256 `856f0a9d8e415012c24fae2fb362bd37f128935988104919dd9e91f5486e8771`
- `data/landmarks/aug_arm/elb/hassan/p7tkjqLvSds_09.npz` sha256 `6f3e11c207fd20fb237c0698cdd1670b47607bcd52349d5bceff40fb51283195`
- `data/landmarks/aug_arm/elb/hassan/u5rmVpqgzDs_11.npz` sha256 `c6b6ca80d3f3fc0d6f4f3a94d258607c8d3630ef36275bc351245c93d1af3887`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_1.npz` sha256 `aba3b4001628e256063b8fa93cd71d5282c21307dd39e31c045f2c9cd0c246ff`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_10.npz` sha256 `388324f1704c9af10745e86690975d412e55f005bcbda9adc071fb9886a894e6`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_4.npz` sha256 `8482b18ad727258d2120e30acd345f62fae5ae4ddfa89ccc766dd57164e54eec`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_5.npz` sha256 `7640da649841f756bd849868274d15b0555b4ac9f0283bd1f7aab9e38ba8e8b2`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_6.npz` sha256 `15a3f57b3483e2da8fa737bebf1e09198f1783fc1fb19d76387036b635b81d3e`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_7.npz` sha256 `85c9ed1e5f65b8c6a1e3ebd1b774e6e9653f8b5da400efeee54244f01d461c6e`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_8.npz` sha256 `f7f99534c882d41c4d625353034f19914b9d73a25ca07187fb4875c70199a470`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_9.npz` sha256 `71cb5cc8f5ad66cb8e46af8a3abf85a558f3b0a63e72a1d2b41b434480e5d84f`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_aaein.npz` sha256 `53cbccc122ec1a39e70396a691a662ef1aa6e24dd9e701604cae003a531dfabe`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_aap.npz` sha256 `1ac20917a51d53d23fb035bcd03249053c550befa3fa69947e15553f56910c52`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_ab.npz` sha256 `832cbc87ed2fb7e4cac198990ccf2ad9e2f0b59323e8dc0af903f3735484a120`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_airplane.npz` sha256 `97c0c2bc393f439417cd701f063fb179c1881233270708bad193a7d15164ec9a`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_all.npz` sha256 `5ed713c8c9782e46cec83377bd196ec38ea5abebf0cb4a1de3da16fab2417c60`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_beautiful.npz` sha256 `48754cd605aa9807be60967ee38a80c217c36ed55a2fa01f4b0a61265713608c`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_black.npz` sha256 `f1c28078060879cf4871d4060c240d7b2818dcdc51b88a44c598f52384b51de8`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_blue.npz` sha256 `991a638d6421dba58b9ded266fe4101eb9becb78178e85815dcc4b7cacfcb4b5`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_book.npz` sha256 `72b5fcb337190873b7ffc8ecfce4bb5bbb60ba2c468c09860f2e842fcbc2a7f8`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_boy.npz` sha256 `3e2ee672519cf642b8620f82a4721fe6385f6e5bf63ffce2b3f489a8e22fd5d8`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_brother.npz` sha256 `ac1e65659ad6b7d439652d47447f6ae1b92d356b685751a4a90a5133b55d2637`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_brown.npz` sha256 `46a5cd9ede3f6063ef37fe0c5606dc4c17ded1cb5606b0dba13197ce1b656289`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_busy.npz` sha256 `74f2fc45d65a181245f40032dd7eba7c178615979d0a1aa1904a9bf0e5e44765`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_calculator.npz` sha256 `bc7a2506583cc848f77f341a24b8321ec3d76207a1724d28f8ae71953179ff5c`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_cartoon.npz` sha256 `ff9c9106f85eeb049620922bfd10f0908e37212a6485f7f4a53492e658f769c6`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_classroom.npz` sha256 `fb081bee01a2c65b9752993ebdd095b5a1e2bcd847094d6fbd6b34062ee92dc4`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_cow.npz` sha256 `129d2066529e80dc0f7beae62768129baa1b9eee6dcd80514d1af5bcdeab699f`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_crow.npz` sha256 `2af021fdd04e5d8218b444b65f534027fc8af11d4c63b3069bef9bbd6fbff430`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_daughter.npz` sha256 `1ccacdd31666baa4354fbf4746dbf38fdf8bab6b2542745ee9acc085304f2f52`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_day.npz` sha256 `44c6a2c5b84b593684093e75857cf3852135ca7ba7d44fe5408814f63ffa9718`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_dekhein.npz` sha256 `07211fbd823c08b216a9386ceef3d314f4a779c104303d765fe82b16b0626b3f`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_desk.npz` sha256 `7a4252932aad1762f687f8b1aba3c7ae895ecaded6f5012f39a60cd5e3a64a79`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_difficult.npz` sha256 `965eca081e013667bbe7ca76342f0e608d24336a97b3283670254555a24e3f07`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_doctor(physician).npz` sha256 `bc1cefbf245bd70a2ed557b1cf18e99f83bfa662385fc21a54150446e3c0501b`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_dog.npz` sha256 `d53bc1a2abc128994299dda9f573c7619866dd621e9bfa9b54007a43e13dbb15`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_easy.npz` sha256 `c42c508dd16cf53fd79cb539e2a0833fe73154824e8d657703849fb6a5f2c3d5`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_elephant.npz` sha256 `201e6ec42bcbf8ddab29e58986284d2af09f8c5b51cfa3f3fe573bdb7070c9c5`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_english(language).npz` sha256 `43b929dad6d19bf84d678a0ea79b01b74bfc46af02ef96e1ef22c33ae3b3fa21`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_evening.npz` sha256 `5b953a66e7e7e8b49ffebcc56532f0fccbc089127fecb5db7484b390d9cbd0ee`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_examination.npz` sha256 `b2856bc2e6ae9dcc4fdb9bfa7874c43c4c9611943190a560fa0b11093eff27af`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_fail.npz` sha256 `9bd5594ed02e103eccfeaec08d20ac6e8280c25e4b86353226e7eadae8c93085`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_first.npz` sha256 `f3eb27f212c5df0774430d33322dc23ce428e3c62dee0febc48e054893f64ddd`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_friday.npz` sha256 `2b8d61b5c8bbc30ce80559b6aa1f60db45a3081d5191062f1f886dabdad79f1b`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_garden.npz` sha256 `9e161042881089ce8ff573d71139619dbf24ff66b8e4183eed20c50535510473`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_girl.npz` sha256 `5d332a741fdeb3c66c4f97c4cdd12e0ea3b21046bfcda73b78d086faa25363d5`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_give.npz` sha256 `15f922d7718d45bebf671dd119744b4ae915f59d3f3225a1e769b895dc742cf3`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_good.npz` sha256 `0b190ffbb55e83e7c2c20aaccd7accbf3c86a7e70159b29025d53f35d46d1eff`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_grey.npz` sha256 `5f832c80c7b90a5325f079327a58de3ade7f3ed0ecb2a091de7b0ac911cdc4dc`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_help.npz` sha256 `a747f152d9d1aaf0cdc8cb2bb59363b306142b0cb3f95bc92b6e4720745de765`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_here.npz` sha256 `618f22cf58b4fbff83d0ceaa1b9d8df58e78897c9f8afef3ae69d7af9e8f174e`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_hmara.npz` sha256 `4a9f83079c982af39172769175398a1c8f31528c29cebb275e1ad863fad6e5ba`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_house.npz` sha256 `f85ad18a10656e385540d738fa99c5fe9171117b7ee9f057caee4b1c076cf2ed`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_husband.npz` sha256 `d9d4e5e4a868d7829fd956717d91f45fcb8da1e5aa742cb6db8457e22cf8db3a`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_jaein.npz` sha256 `723a490354bf36ead2b4940290f37220056f16c4a4c0c86cde8347221002a924`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_kesa.npz` sha256 `9d2b6b960b0d3fe62fee6b7036f340119ed9fb52cd98fb69827a4b97058055c6`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_krein.npz` sha256 `008dd8758c4191e8beb98cf583a81a10a6fe6ba1fcb90d5259185b8008fedbb1`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_library.npz` sha256 `b3aedd121a6c45a7e06c165ccc54543014c89cbb054a46fba3c5d8a530710688`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_make.npz` sha256 `24e45e22b2a64d110d43fffaade7e1025161c3041353cd66087958e3e45c8047`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_mera.npz` sha256 `df8e06d19616b55b1f5daa4344f6a979adb7bddb621d10ee3e7cc2192310edfa`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_minute(unit-of-time).npz` sha256 `9bf772df6f56cfb0b5f61e09f5c41ce78b3afa35303a1df088c8e77ed7a2eb40`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_month.npz` sha256 `9cc6fdc6c985039263c5f8106fb6ba30883ccd3343f6cb10fadd4121227116da`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_morning.npz` sha256 `8b4971d955a3c1bb27990f27c9d1b1e9edd89faec0bada9d6b814fee92f84fd6`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_mother.npz` sha256 `b7e673bc351297fdf06a5480e6950a2229010f3c9e1ddebe38efe372b2c1359d`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_name.npz` sha256 `0b900d0d15b71b512869916ec0a450829455d8c8b99386f7d51316bfe3d8d51c`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_new.npz` sha256 `80e7eae62145e5f140242848d3b6363ff9c21111d21e88d4916584133903442f`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_night.npz` sha256 `fd0869beed389e59a2e80380f479918715730667a219e2490a54623f9f4ba671`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_notebook.npz` sha256 `d2d8441c199403df0ef6bc232be165656cfd345880251747182da0e7abf954f9`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_peacock.npz` sha256 `bcd37faca3b291c14bddb3ebd528a2498e3f44463a94293f09449bcc69e29cd0`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_pen.npz` sha256 `de3d1a36f3a183e6e51c5cfa46c9bebabf95346329d1ffcd2dd73e54c861df4c`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_pencil.npz` sha256 `89390f16381bce2db4876934ed15df98c8987bda3044c24d9d2570de266d3b0e`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_people.npz` sha256 `546e321129948e415e414bf91c7ac85e50b2fdc164979c794cee05a2866dd980`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_pink.npz` sha256 `cceb43b834bd92ee243b98153a3dfd7f3eb6b3c0bd448be63caa33cada24b5f2`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_principal.npz` sha256 `a3a7ec9a20effdec8e96e056761f320efc544f0623bfe0e91a8852a01ec27d2c`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_red.npz` sha256 `465f57a54c6ff5e038ced1a93dc920a81a01594e697233d99e485d18a6b9c144`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_school.npz` sha256 `c5450c001a7424b5c0b545317eeca55d91fcdda31537703d4ed47275cb9640d4`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_science.npz` sha256 `e453a022ab2b0419861db2e92ef3315a1e235493c632853747e1595e8fb613be`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_sharpener.npz` sha256 `d8c8985ff0ca7fa0f0a015910c493c4ccca7c4ddb45e45927b845b1e438e9e28`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_sister.npz` sha256 `6e86fa4c49bb666ed32b76792a165f32c835b16b72458df4637d3919ab307e51`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_son.npz` sha256 `f8710b25c913da07fdf469bce5f349b2ef12dcda7ef1e87cd1ea40986cd4342f`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_start.npz` sha256 `a6f69ebb1ad94c9ddfc0b863ed080a87c43a0905269620780ea0840d3bcb5c14`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_student.npz` sha256 `4ffb8d7b9d280841ccd2904fcd022879cbd48f07bf311eb8a305cfb0a96a35a8`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_teacher.npz` sha256 `7c05e2f3c7686cee1097dcb2233ff866b50045550f79e1434a3d1f8fb8af7e8d`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_timetable.npz` sha256 `b079109ff45b688c72647cf69fb92289e4623aa67017972d35cb62281b44d3b3`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_today.npz` sha256 `ffcd410fd9551fbb32ea7604268d1bde4021b008b62da80ae51c9b0eaa23a7df`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_tomorrow.npz` sha256 `6d884308ca2d4bfa03dd28bbbf2fc1a1baded16710b397cc627247c96187cf30`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_true.npz` sha256 `2765e788122ebfd63c79ba1eda007fb33ac043b3e896641b42d3c6e968a53bad`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_university.npz` sha256 `dbc0df442c8d30e9d0d79664f701335e1a1026579eb006d19045f26596f1599f`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_urdu.npz` sha256 `db2b07097a0688bc53995b0d7a1077366a7a0bc56adb1eaacd48e4302b03f784`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_wait.npz` sha256 `fd3a79f2596c4de59cc1f92f74ed654ef6544e86ded1ab61f7947ec41d3d03a0`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_walk.npz` sha256 `712ae43b66fdbaef2c8972a022b89e4b20dfb25d8fa0a0924c2b7e0169678f46`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_we.npz` sha256 `06463168882252e28bcf3c5f2508541b60df3b6b0a76657e2f1a9b7f2b89b5d0`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_week.npz` sha256 `a08c3379afd353dee4d84e238e0299b501052b57fb31ed4696f5ad55e5e18f64`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_welcome(reception).npz` sha256 `7665837a62380f2be13cb4b8a7588f510c3c5f66d1205ef56eae2d9368d2c288`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_what.npz` sha256 `0a68fadf96c3d97e962f6b7b1bb8561ecc675d6a8f80e1859493b5ddb6a3182b`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_when.npz` sha256 `28c606a6b3474617947a60a8c3a01f8fd91fb0ab46da64f1a013880c02f1d912`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_white.npz` sha256 `b3f3c301e5e7e89ff8df19b01c02709afc106ab1229a4a6282e98bd6e2471df9`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_who.npz` sha256 `52eef09e2707fee1ae47287b4b87f3fecc9a6a810687b6b086a4658e66b14807`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_wife.npz` sha256 `be96a1486427ad67a8a2d04a5f73c48c7c05a5e78467e02a5b33122bdc9bd754`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_work.npz` sha256 `900553837684b3a987f7cad058682fe115f1e798367ea87158cb8d4a1423e9a1`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_wrong.npz` sha256 `24ac59a353beb1e7b52612f454c00d61c08fe0306559e7e731ba891c992b4439`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_year.npz` sha256 `ae94537ab2584370510c7e06d839d245a7817efd8ec91d09b8ab093306908065`
- `data/landmarks/aug_arm/elb/hfad/pk-hfad-1_yellow.npz` sha256 `57d8f3d3104ed2113610aa7ad11e09c8c6e861133678733780392bcf2094982b`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_1.npz` sha256 `ba7446dad0bcf6fc533c71e4ecb2f04c3833f251e9f8f39ee2cad0b6fbb75f86`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_10.npz` sha256 `9dfcf736bf707133b470e757c3b090358ae38698bb10bd087abc49869dcf1df3`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_4.npz` sha256 `0336379cedabb8ee358a14d0f8f7ee6f8368909ce2619444230b9316643e243a`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_5.npz` sha256 `22e340bf1ce942c6ff6c1afb14c9a22f18e4829338e65561a6cc493cb5b18d8b`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_6.npz` sha256 `5f0f48fe5ccc293f50cf9a260b46351b68b1c175ae5a3aa10fd85a0b567d30cc`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_7.npz` sha256 `eddaf7cb81e5d5f5094e33eb602c17884eac8b9f028039218a4ca3f248b5b390`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_8.npz` sha256 `d4d49a1888733b2d912c35c765a29f0cbcb2a47cf888c1ad5edf68077648b404`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_9.npz` sha256 `649b120691a3e9f5b51bbe04ca244c89992c3144ec077160a334a741a107966f`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_aaein.npz` sha256 `deb88e2108b7315cfe1df50f9fb5c741b76a8d6c4b676f99b1b917815095fed9`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_aap.npz` sha256 `7cf1ea945ed8bd3a2205bee325626467f8c2d7b7cfe60164130d204ceedec5af`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_ab.npz` sha256 `4e4eccf9e569b9471efdaf32611f24d9657f4aa9c2776c9099291c2987f29691`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_airplane.npz` sha256 `ed3e9ea3fc50dd246c790572fefaf0dbf758ce98874c60a40ee5c40daa22eaf9`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_all.npz` sha256 `4934c09d4e1da0261f0e38a120978541db4b1bdb7389cd4b9435be9174975e1c`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_beautiful.npz` sha256 `8caf37ea057ce9ab41c4f1bb7e48e5961a1adac990e3beee715b022d8b0bef93`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_black.npz` sha256 `3b4224958f9a97c0277bb38832676668ed063e6dc18f381a98090c477126a0ec`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_blue.npz` sha256 `3f95da188c7758f298d43c2bc1beb9660c7480b94bcb1729683379e666cf8e42`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_book.npz` sha256 `9eb461b30497c5f9f3d6650c6069d5d2522169bc7ca729aa1d4cfb07a49b91f5`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_boy.npz` sha256 `80e5a45a8f441f946ad1cea7b5a354fe595e11c2d41acbd77367ca92a368e228`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_brother.npz` sha256 `57b4369e36db0fea08288d38e174456a7da4c48c507b0a015d50fe646f8a61e9`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_brown.npz` sha256 `7e2fce8cb663f70a20a6497a25dba5ba1ffd6876e8b30db7fd0b5b47f8abd662`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_busy.npz` sha256 `ed4c995c5c4da59f7cb57be6f3b450d1d136a5f257060169bb48d912ee13f571`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_calculator.npz` sha256 `d6b04daa93e3a89c180681c4ed6f458e1565b62c66b06a0946bdeb5fd422b4e0`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_cartoon.npz` sha256 `443a71e80d40cf8f89b199deafb35a6d77350714da6c617fd2ef68d47ec6eb25`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_classroom.npz` sha256 `a594d3438c413f01c62c351c6fff46a2560738cf19971c22252d6b0bb0c9f400`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_cow.npz` sha256 `c28400f8b04b8709ab6db97a446323e5619a436b0abaed890ce68265cc4daf8d`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_crow.npz` sha256 `787f7c6e5570c393c7c052e8eec518c3b7ebce1b555775db89d11a2285ae9795`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_daughter.npz` sha256 `5b5c57ad02d623407d8e4d5c9a232926b8f9a1fb60d5582a4b76ed4250f68306`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_day.npz` sha256 `654f0d2ee741675e0ef0af1d96a1333c1a240111ae4918e122238325d0152dc1`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_dekhein.npz` sha256 `cd67bca0bc783b6c9d74cf58c88bb861ed490e73184fe3daad89dc94f0d25c2f`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_desk.npz` sha256 `f5014511a2c6c31415091573197cdb606e890b383856bfe1935c24eae6a69800`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_difficult.npz` sha256 `db2b4616380ca21d3270963c6ce94447f2054608a9e8f86349a8ca9a201045db`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_doctor(physician).npz` sha256 `e8dac55125ec0c2b9f3d433a590955c3b98b9de42b1163c697561140048b08ef`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_dog.npz` sha256 `791344f851a57f99768431af9abd6ff64f714f6eed4dc9317a99ef19a1bb88c1`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_easy.npz` sha256 `43089b8a4533f4794f2f1549cc243412194357fb4f7fe675b45f86049a0147eb`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_elephant.npz` sha256 `1272656522a6be1a3e97254b2f2090a2e9db68fa4025488ddca5e238e49ad1e8`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_english(language).npz` sha256 `d7786ebb03bc60393db55726ddb16863b893e54855e90982e743fca3c9db395d`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_evening.npz` sha256 `1f8b08a2f29dcf75cb9864daca803e504cc605ad1746bc8ea95d1b34fd59d6a3`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_examination.npz` sha256 `5badb631de300e0bc1a56cac46206c24c49203f076d9c14cb6a5b6bd6ac57cdd`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_fail.npz` sha256 `c7ffa65c7df678badac7e6d2d34cd428a858aad1f51450b53dc5307b6be26e67`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_first.npz` sha256 `5fbe3388a69ed0052a1f223d9bce6f1d3eb7db1f8ccbdc364aba327e4634d9a2`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_friday.npz` sha256 `f81bef65f1a94ff8531834e19d1d030268240986672a02fa7607677f278d3645`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_garden.npz` sha256 `87866828f565b2020219d73ea1e947c96a4161febf35d4e8294932379543034e`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_girl.npz` sha256 `4e8da020345f73a6e4f3fc6b081f4bc1e936691ce118a79186f54eb59f47a824`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_give.npz` sha256 `fee1d1b8ecf96cb2f374c3f187d1e8290bd700c362007ce8bfe9d94bdc2c435d`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_good.npz` sha256 `b92a75493079b13c421d6643a0387239d0e37a700ebee2bd730aa5ae3479fe11`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_grey.npz` sha256 `23794409a21bd99b7f82009bebbbdde9a2207a3f4d38286608f90fe279f24438`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_help.npz` sha256 `313c1f3013f2f64b20ec51d0a00dc4ea1d1c2bf7404b2c3f549acff6800e99a2`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_here.npz` sha256 `77fde5eb19162f904af895921ec38422bcae2118445b12d93605338784276b47`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_hmara.npz` sha256 `ea907d3ea7766618e013f3d47d6a085a27e1bc2f3de1d31f936f11ee00ab4010`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_house.npz` sha256 `515da0c58ca07efe32d317ec18fa72d47d01b1c0d4e9b5ac13b9efc0d1d88a57`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_husband.npz` sha256 `0fbbe669a04d84ffd76b9c12d74f8bfdd7e309ba2b95421438e4f279d508d4b2`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_jaein.npz` sha256 `20a32d95ed8d78e79e5cdd46ba7d39882758cc47e5588f000bf0466036543d28`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_kesa.npz` sha256 `f4de9bc816f50635b0a16be4a3c9a4cab6afe681dae5af74e7ae2aa165020b38`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_krein.npz` sha256 `4cce5710883dbf540e35d77979e518c5afa8c42a3e3809641247f2faf4295ef6`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_library.npz` sha256 `648fb58856970742f59fc6b0ebeb6cab8f4d06a030f0f700d4a85dd260434fde`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_make.npz` sha256 `bf23b6a8a89f2ffd1031b9eaed8bc261880b4b83d353986d6ad5aaad97ea9fa0`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_mera.npz` sha256 `22126b5983337a31891b0eeaed2c4277d530b5fd919cfd3274eb503bed877ff8`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_minute(unit-of-time).npz` sha256 `6a8fe1516f9358fe73eb47af8a3e4f25164e264f6b7c1355b2ac79d3f712a773`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_month.npz` sha256 `dd3aa7d8779bf4c9bca6dfca396aefdb0e53d2e986c9d967d87068563c91aae4`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_morning.npz` sha256 `60e604029ff81ae743a135a9f52068951594b983469ad899f2696d769e6a59c4`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_mother.npz` sha256 `92b6f2159826412b58cac5cbed3c1ba01b8ea0768fb93c67193199f251736bc7`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_name.npz` sha256 `7ee1008c08b43712c9d26edfc02f9b3576346b0858967c6ac2a9fcbf6e16a979`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_new.npz` sha256 `a7e95d6c4d181d2568279b2393bc053d6890a0d75b1758b99ddc1ce975d8ae20`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_night.npz` sha256 `76d3e021c5260334e935b2d5077f8c46fcb9f435b4ddb35dc7955e8c2153b512`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_notebook.npz` sha256 `57e69877b1e2f8a45dcbdf16e5bc0b1ae44b0c36b825bbb86595ed0aff6315fb`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_peacock.npz` sha256 `866ff0823b12ad5d9ef335a4ab2d8a0dd0550da5f8566850b1994a8a8d7a00a1`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_pen.npz` sha256 `c1b697536a202950f069a07e1d1c36336c3005026842977cf8fbef881d848a4d`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_pencil.npz` sha256 `60e20468a03d1c68f2084cf64c2d9b0c426b12d78cb4351b3ae29c1e01f96a55`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_people.npz` sha256 `e810abda60c971ca82546b698a13ac9d418deac539c5a477177688cef3e6e799`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_pink.npz` sha256 `bb91a43ceb81f8e7e5d078d90d639e0abd5ac0954708484e6e919c23db009aca`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_principal.npz` sha256 `7d1315689b9dc4551324a5fe7406ab9023af65d253e60f2ca270d3fbb4bc43bc`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_red.npz` sha256 `733d5982639b9ff75ac9f1d2853021d3930f7745cdb94b6e1f94eaff672955f2`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_school.npz` sha256 `9e30c0f48625c43c85e040dc2383ad58bc62a8179d76d4740a7a09ba10496500`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_science.npz` sha256 `f969742afad556df99dabc8903eb3d7a366f2d1e037c4bbfbd772b7ce917543e`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_sharpener.npz` sha256 `5caf144c844af28631bb066d6a1fd6cd934f53277b8d9f600b7ebc326d77b977`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_sister.npz` sha256 `df09dc424caa4dc56d1d5e8f7730a18feb12f16a373fcdc428babd0ddc9b9df8`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_son.npz` sha256 `990a89dc2fbe19c5f444f100052cf994563014f0bbde4ea58c2a4657c542e3b8`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_start.npz` sha256 `6549dc7cf8d10a9521aa38cc208ee2cda84c9d5d53c69d2b61996b806b9e825f`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_student.npz` sha256 `3ad726d507492dd18befa17b490ddbb735092203d46cd8cdd205a964c437641e`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_teacher.npz` sha256 `e7868606e11585870770a0b8569fc649f37aa9471b9e5878c75dcef95bf9a1f4`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_timetable.npz` sha256 `f85a2c02ccd5e70887fb2721455d110eca59fdd5a0a21eb8e84192d0c7d4583c`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_today.npz` sha256 `024a3c52128788212c3a9352715075e25290448b1c24a905371d74cf13b0b66d`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_tomorrow.npz` sha256 `1d9887fb23cbd5fbd7bc894bf4b1647ba205247e0bda2c7aaa22d4e685a5c6c2`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_true.npz` sha256 `6af4656150bfd5f215a93d1389649d0608f82890d90f9014abd1b960483309cc`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_university.npz` sha256 `349c109b8b2412df6b5acf44249f0341b5e403f1e1766ce22e35f2de4f1db301`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_urdu.npz` sha256 `433a90830336ab41d5f29a700cc8ce2f28d6ed8199ba518a10b4211daba7366c`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_wait.npz` sha256 `d74be7fa1397ed922de3a783b4200e4034b804c88f0348416b66cd93b8c2aea1`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_walk.npz` sha256 `616746fd873ed962a82b0cea17118ee3686885b78c39bb9f278f33ce5516b258`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_we.npz` sha256 `142d16b48bc88871bb9edc02b6baecd5d66a86685fc0ae21151729c1daf115ab`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_week.npz` sha256 `11a0416ee9f2d3add37a37c4cb519d7c0a9125bb8ad80a10f0b5e25d9e971dfc`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_welcome(reception).npz` sha256 `6bcc0a322e50bf2fc5dfdc7a83571f215c1753f6d6c60774bf5b4af33d0e1252`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_what.npz` sha256 `1680ab6ce234cbbe9337972653af11c93dd0f87750aa3c5511674580c03c484c`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_when.npz` sha256 `e128f0774d627768e6e72505e3f530194cc0d9e1b439fbd8f8ff70c197074506`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_white.npz` sha256 `4b9f6c1005b2faba08be918fd2cafddb75292e3918e145227cdee0e82abf56b4`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_who.npz` sha256 `144f9f7fa8e83880157caa34ce89d801446c632031824ab93ee5692e380ba28a`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_wife.npz` sha256 `4c70829471c8225f0eb84320166e2f8e3b44550eb4919543abea2b85dbeebde6`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_work.npz` sha256 `95cfb85c8e86280f59a25cf4c64a397932e29387ff84e3795d654c421b32f0d1`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_wrong.npz` sha256 `9af73c4fa318d8f5621aea27832c155c1be47e2db5688baff694a7e7e3000764`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_year.npz` sha256 `e302ad7cee400123b7b24738a69d313a00c2e56bb02570a70b9e8cf1b27f7982`
- `data/landmarks/aug_arm/elb/hfad_rep/person205_front/pk-hfad-1_yellow.npz` sha256 `339733c7e00c68707dc9a60e4b067483c81bcb917f7d3e083ee8fb43618fd888`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/5456-beautiful.npz` sha256 `bda0753e9a2e643f5af157ac1c2d9eb1a83cf79efc60377a40cef0eefd1ce16a`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/5478-busy.npz` sha256 `408b68e3f04dadaf66a68fed171600163c092dd0637405618454e493113461ae`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/5539-difficult.npz` sha256 `5335e1b6c0c3a8133d5428af83d0f6b994e81b9bdb8607db1a9d28dad8eb5a8f`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/5558-easy.npz` sha256 `0c87d6f09f3c8394658d80294300f706937505c55cbb9de82947511fca144f42`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/5751-new.npz` sha256 `b270db8eb3e19b57a9306be590fe5383eb195a5331628b53d776d489d11c2ee9`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/5937-TRUE.npz` sha256 `d55d70808328dcf0b49553baa221e9f56b010d0837fb94d30388b27791b56e08`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/5990-wrong.npz` sha256 `4ad77ad6c79ff399e497695f8ccdac24e79071a67f2e9fc343a42ecb605ef8f7`
- `data/landmarks/aug_arm/pak/psl_dictionary/1-adjectives/8037-good.npz` sha256 `b9f7a2f67c16058a0e5ec408eb548f00e0df3e00b54d4c4f2e15c320168ab3a7`
- `data/landmarks/aug_arm/pak/psl_dictionary/10-around-the-house/421-garden.npz` sha256 `ca474de4eaa138b0631264e47e1ff56520b98933b022c880a3e5f3877eec0009`
- `data/landmarks/aug_arm/pak/psl_dictionary/10-around-the-house/8060-house.npz` sha256 `16d076e2b5f9e62ec952a1dc8a3d491eb06d1ffaa289fe8423756ac617daad0c`
- `data/landmarks/aug_arm/pak/psl_dictionary/11-arts/435-cartoon.npz` sha256 `9f194a4fe6ffe13a19d07fbcf8afe719851b43e0568391f7f3b2f46e44ad9094`
- `data/landmarks/aug_arm/pak/psl_dictionary/12-banking/600-name.npz` sha256 `b6be10a843a655dbfb58fbeeb1b71ea6e7b330481820366ee4310605443681a8`
- `data/landmarks/aug_arm/pak/psl_dictionary/17-birds/742-crow.npz` sha256 `55858a6798bbb22589f5666f6b4a5168b1318e92d06c5301200221dd4493d2fe`
- `data/landmarks/aug_arm/pak/psl_dictionary/17-birds/761-peacock.npz` sha256 `ef9740b3bbd24c2b47f4ccf6c8afb2a3c3b1c54d1b75376a613988a3f35d0d68`
- `data/landmarks/aug_arm/pak/psl_dictionary/2-adverbs/248-now.npz` sha256 `65df9fd1a49512425bc1abee937d3130ec02d4f1b670624976aa05ef195f76a9`
- `data/landmarks/aug_arm/pak/psl_dictionary/20-buildings-places/1015-library.npz` sha256 `bae252c5e82d56d57f90f72b29b969df95009d2c05ea48f1c85427edf2734abf`
- `data/landmarks/aug_arm/pak/psl_dictionary/20-buildings-places/1052-university.npz` sha256 `09939d1cea865b9a58a757dffdae8b2f267f6b2a51a7ae4ed701bf966b14ad07`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1157-day.npz` sha256 `c78b8e9e0591b3fe577cb27c3e1839241910a5942640876c8d117c3e96ebc1ac`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1160-evening.npz` sha256 `6629037adde4835632d82ba43c841d5367786c6f01a8cff667d5161b9dff7f10`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1162-friday.npz` sha256 `52c6c8cd37580915c75b573095fcda98def0b4daa6140ff6cc0f3d64903c748a`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1173-minute.npz` sha256 `18991c907b3f5832537f2f789ebdfb4659ec0dabc5a420fae4b0364c45c9cec1`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1175-month.npz` sha256 `15214559fa0b12d407962137014971a6d2493010809065340b5ff036d0c2379a`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1176-morning.npz` sha256 `c5a8fc378841837fb86377df74af3af9897c53205c49cf547dceac07896d70ca`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1178-night.npz` sha256 `dc72c77d385158dfdb2cfd8e6e27a89b1f24fb37dc117389c3bacdd309e3aa90`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1193-today.npz` sha256 `050ee098367bc2368d92c2ea33a0cd0c1815cc4147afe7867ad99312f86d4731`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/1199-year.npz` sha256 `8a6c6ad6caf1eb8073dc36f483324d136d8b976c74a0bce0f04a9e788dc8dec3`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/8041-week.npz` sha256 `5fe0c8683b4fcb44cd43ee84493086d5dddc7d56ce76ff5d5df624a0ffd84f5f`
- `data/landmarks/aug_arm/pak/psl_dictionary/22-calendar-time/8043-tomorrow.npz` sha256 `3d520e8acab051ded114ffc26ae54f60e9be620968c9ec6323c9bd549d9b2dbb`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1273-book.npz` sha256 `200b8a2687553203cdf892e7e05252f427641b939ffce12262c08e653166a770`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1278-classroom.npz` sha256 `c401e730c89e2603684e6d24059a4d861e8f2c3a60f41d53dcde9a92fd4737ce`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1281-desk.npz` sha256 `6caa364cead8a7b298459094cd21f491f8d19b214d98f9df689f4d0506afed65`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1288-examination.npz` sha256 `23fc69edcf7083166a411f64c6d08bde1a84468df155b9c7b9875dcd8a3f6c23`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1289-fail.npz` sha256 `a1ee9b196549733d2ca3e88f9ef9de7ba239fa6d79932824b47801a7c3ec376a`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1303-notebook.npz` sha256 `95d1cf46dfdc86c2a43fdd73cc3e2b5bf0d0b71cbcf7e9e5b628ddaf2494fb6e`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1306-pen.npz` sha256 `850bbd9a3216a374a5bf62b72dd2d839695dcde1374568add842c4afae34739d`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1307-pencil.npz` sha256 `03a524b49be6a2314824ec3ee39d8d95ae1aed74722cd8a56f0c330ab99f2019`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1313-school.npz` sha256 `d5c2ca9345548aa26d6967f03f7e4194ffc2774a3ae210e8b65e4264a26c5244`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/1317-sharpener.npz` sha256 `b3654260baad78e30ff0c2e684231adbe9da8a64a0dde1f8d512a5f6158299c5`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/7387-english.npz` sha256 `4d908430898120da5ed23c53a28893528d5d99884f2f793e62798b78f455bd7b`
- `data/landmarks/aug_arm/pak/psl_dictionary/24-classroom/7764-timetable.npz` sha256 `d5e954fb08a2f726355f2ea5f16648e3b57762826a166e32df0030c74e77cff2`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1435-black.npz` sha256 `79551bd4baa5f832d6abaf6b70432d39ed273e8a95fd34050c411f7122b669e6`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1436-blue.npz` sha256 `9823ca2a9457da3e7b3ab1f7cc700060e12dd218865a2b2045e1b8db7561e096`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1437-brown.npz` sha256 `18d4400f0b66838a0c1b5eb46a57fcd7b56a2edee88ce013113ec888afdb88e5`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1442-grey.npz` sha256 `8e39158b071b9ffc6c4fdf00a68894b5a0cc28bc6b4333ce6a6cb635d244b481`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1446-pink.npz` sha256 `83adb1e1404d941d49a9b8f012f8f0a177c4826c5621d0f3cbcbad4a8fd1ef12`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1448-red.npz` sha256 `7cd26eec45be1ac0901161d9a7cb4385416916c8e035d9e8e5a09ac2db6e166c`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1450-white.npz` sha256 `98a8a1aff1f170b958fdff7571d45d768b15ffcedb3e9a9959bff42ce07c066e`
- `data/landmarks/aug_arm/pak/psl_dictionary/27-colors/1451-yellow.npz` sha256 `7ae41ef9fb85da83bf3c4064a471a8d69cb868ac3e359e1fe004813b880d3bd9`
- `data/landmarks/aug_arm/pak/psl_dictionary/3-airport/162-airplane.npz` sha256 `160086542693953c2856e65f53d31b643d50473959cb713b6b39d789fd25accb`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1606-boy.npz` sha256 `a14f66f57f74d36a3f383b344a9b4dab5578f116672d0ba4335e2f198537a19b`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1608-brother.npz` sha256 `5fd983e2fcf5470cf39dc54c319dcf7055b62d8f003c28358c6ff87d7d2c8600`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1622-daughter.npz` sha256 `0df3541436ba2d8b7918856daed9ca9f03d69d7168ab99e6dea5f3c49dbc1c67`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1650-girl.npz` sha256 `7e0c88893787d90a167d71fc3851ebfa711cb1f4bc74dbfbc2246714cf701e3b`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1670-husband.npz` sha256 `82d5a70f9973d49a91fd2f49b9890cc58e2b712037bc396efe594745d2ea5ee9`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1696-mother.npz` sha256 `987adc656b5561d0f0173306da460982ca25bcc05eed82f519d0321457bc4b4d`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1715-people.npz` sha256 `17411a89707d8846ce63e3fb21d9bd4e4b212791f525408b30722f066fd60870`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1728-sister.npz` sha256 `1040d25ce478539bd8e0dd644e92ee186b694862594932d9f6b809c6c9315f3b`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1732-son.npz` sha256 `587f2db769759451d21fba77b5b7390090115bb88431d4d6995dfc251e5ce7fa`
- `data/landmarks/aug_arm/pak/psl_dictionary/32-family-marriage/1745-wife.npz` sha256 `225a20ade16037c749f7f3364bce063184b5fd2a57bf23ea08134e050abcd051`
- `data/landmarks/aug_arm/pak/psl_dictionary/41-grammar/7483-here.npz` sha256 `9abb2b85455c236d01da69fa3573e8f9fa746cd796ecc0161b0fc6d0354243f7`
- `data/landmarks/aug_arm/pak/psl_dictionary/51-mammals/2857-cow.npz` sha256 `f1aa7f24c7262b64ce2905c830dd578796229c997866c55c44b338b2f6438d97`
- `data/landmarks/aug_arm/pak/psl_dictionary/51-mammals/2861-dog.npz` sha256 `df4b3a41caf1201a2b77417a18f2b316d9676ea94fc11bcc305d6768f428cea8`
- `data/landmarks/aug_arm/pak/psl_dictionary/51-mammals/2863-elephant.npz` sha256 `cc15b47006c7bb65999a1c48586ea86e5ee60a990922f025e6a468e410ded302`
- `data/landmarks/aug_arm/pak/psl_dictionary/53-mathematics/2943-calculator.npz` sha256 `59c33a03da191d0b4dd001d9202cdbdde552c17debc927df4ad7cf40356d4e13`
- `data/landmarks/aug_arm/pak/psl_dictionary/57-nouns-general/3622-science.npz` sha256 `ed05a956f9b81da826f10e6f70de3c0bec095763458cf3c79a93e9e6bec5e846`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/3702-10.npz` sha256 `4030255f443c7b2ef62274222ed42928c271712afe0446babb8bedd8aea543da`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/3719-first.npz` sha256 `d53a145a011ce7607481bcd3a3c393c22ae9c51b631f17d5abe4766301873569`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/6006-one.npz` sha256 `33708928b1435e3e911e3fd27a1347676217a8735f5ffdd2b49acb49e179d335`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/7378-eight.npz` sha256 `1d9522c9dc285e18c5760878248eab6e9330377971a4e76c6aea819c6d6382c0`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/7426-five.npz` sha256 `d47fd3af485ea2adb4bf457557549e431f4a675026198a08d748dceae60c8242`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/7598-nine.npz` sha256 `c2220544d42ca6f9445dac9854b85bf7cce4d8355947252afd35382863307f83`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/7708-seven.npz` sha256 `2a576875b956f81d8ecdaed9221a9615b91f108f20ed6635eafa9a960f3d0994`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/8032-four_number.npz` sha256 `6799f02e3a218b3e752a2c06a26c299731e22845e4988c1010d99dc6201c4987`
- `data/landmarks/aug_arm/pak/psl_dictionary/58-numbers/8033-six_number.npz` sha256 `74b93c89e2bdd49d8d0233c260dd3e511171f54cb22bc5a18fd18e17209fffc0`
- `data/landmarks/aug_arm/pak/psl_dictionary/60-pakistan-places/3862-urdu.npz` sha256 `317578f148fb97cd49cc3596c019a6b7f823371f64203952e030ea6f264c174f`
- `data/landmarks/aug_arm/pak/psl_dictionary/62-professions/3957-doctor.npz` sha256 `237f3fd906542d9eafb84a701260e196e3a67539547e3a92c605cf27f20737ac`
- `data/landmarks/aug_arm/pak/psl_dictionary/62-professions/4043-principal.npz` sha256 `6745095718f9807267caaff2a66ca00b9698065bd1e2d354f2d4f00202ec3894`
- `data/landmarks/aug_arm/pak/psl_dictionary/62-professions/4072-student.npz` sha256 `b6bf1620b0e6e533d834be56b6dc4ef9322e084b834613471cd65c12dd18768b`
- `data/landmarks/aug_arm/pak/psl_dictionary/62-professions/4079-teacher.npz` sha256 `dbd2c6e39981b813feb2ff6a4b4c518e0ef70ef65ac14657359b817d1e778cc4`
- `data/landmarks/aug_arm/pak/psl_dictionary/63-pronouns/4092-all.npz` sha256 `92e9f9c43e7189f92cb952e67dd1b067659e7607362cea201d99f405f6d119c6`
- `data/landmarks/aug_arm/pak/psl_dictionary/63-pronouns/4106-mine.npz` sha256 `4e491f2ef675e73537e7b1a6410a2acb7b1b95e773166e5cc27777013d32eee3`
- `data/landmarks/aug_arm/pak/psl_dictionary/63-pronouns/4113-our.npz` sha256 `c728265809fe6d43579d46ef278c2a323bf76eec4337b7e362bd073b29c2fee3`
- `data/landmarks/aug_arm/pak/psl_dictionary/63-pronouns/4123-we.npz` sha256 `c603f04714e84b41f8b522065b30c8d72dd120a1ec4b4bd20a91381897a3b1b1`
- `data/landmarks/aug_arm/pak/psl_dictionary/63-pronouns/4124-you.npz` sha256 `e774d7e7671bda9f6995b2d310b919f7ca839a77a857f7fdf9705baa655fb4a6`
- `data/landmarks/aug_arm/pak/psl_dictionary/65-sentences/4324-how-question.npz` sha256 `796a7b146caca68a297387ebb47be99793c994e63262325f992e32aa28cf765a`
- `data/landmarks/aug_arm/pak/psl_dictionary/65-sentences/4380-welcome.npz` sha256 `21efff8c1bcae2c65c796085a9068709d2c4837322996b3c900c57af39ec57a0`
- `data/landmarks/aug_arm/pak/psl_dictionary/65-sentences/4386-what.npz` sha256 `ec4251f812f98c5c5f7ecdb560a6ff11bcff0c3d320c208c365418ddfbf359b1`
- `data/landmarks/aug_arm/pak/psl_dictionary/65-sentences/4387-when.npz` sha256 `4bd52230ff8bb8609a4129bbb96770cec410aa7aa604aab3a50eaa6156078912`
- `data/landmarks/aug_arm/pak/psl_dictionary/65-sentences/4391-who.npz` sha256 `9154f8a457f247e00d14999c81d2b21c606163f3326a67e9351de1e5709dda84`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/4909-come.npz` sha256 `3a7e65ec393268b51eb5a35fcdbd353a70a83089ddd7c27265b9e7287899828c`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/4981-do.npz` sha256 `8b170d98ca2676359bbaa0dc9d3d0e1112fe90e5edb713307fe8ae34dc7141c4`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/5058-give.npz` sha256 `23b22134142579ad1e56eed32ef925ca5193dedb4f35788fa5c7cea3107abb4b`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/5059-go.npz` sha256 `11c1dbe7aeb2489162249f87dd17306745876fbe8deac0be2b3b9476677b8041`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/5071-help.npz` sha256 `be088a22e8262ea2eef968f6039a82a2b8f5af066b77e26764e6c9cbf7d4cfa0`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/5124-make.npz` sha256 `ef1e7592743b51902e884080d90888a60d6164f43f30276447b8055a85af5a99`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/5312-wait.npz` sha256 `3b8f1e4ffad3b6cc11b8bb9437e5343e7c7084c7f73eabd0b040f6492f8fb27e`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/5314-walk.npz` sha256 `af7d31a24fd23097eeac71f45ff673a68f33dd445d10c032b67059bce334162e`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/5322-work.npz` sha256 `059cf0dd21e7244c6b81ace6b080ed38b95b2e2449ecae2c5d2a3b2e492ad4b3`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/8046-start.npz` sha256 `56842d3e7351e6689dd949e586b2942fe62081276a2bd3a83f83a472544229a3`
- `data/landmarks/aug_arm/pak/psl_dictionary/72-verbs/8102-see.npz` sha256 `2c60474baaefbe55e94ebffb90b6d2397b33e01a01e45f3088605f2d556dc077`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/5456-beautiful.npz` sha256 `d6f945a3df235b5c0b57a49d2702f7c1e6be802dba59d09427447cf647b21034`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/5478-busy.npz` sha256 `d067c4099ef8b0fa4ab6e1d06ddae4232ebccbfd2e5c865ed13471d07a8a25ab`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/5539-difficult.npz` sha256 `a38d544eff4742c18a5f5f1e6605b4a8b68f13cbce451be0a30ac57f2832faf4`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/5558-easy.npz` sha256 `012225792369284e97cbc583830f1d24e4d87379eef52ad076e948f4c4ddea69`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/5751-new.npz` sha256 `ced2dfc998dbc7b892f8540d2a3165116c6553773316e59a36215e3d1723a241`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/5937-TRUE.npz` sha256 `33d25fdc9ae5df22b3df7ee4a819fd2690559b411e38aa4aab134eb561c226b4`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/5990-wrong.npz` sha256 `dc7c2b75ea175945b9df3557329f84cd223a6ecb15c515c02280b4f8aa5d242b`
- `data/landmarks/aug_arm/sym/psl_dictionary/1-adjectives/8037-good.npz` sha256 `91e40e5235f1c3662149d33e125e9ae965756472897373287fce998b8f6fc277`
- `data/landmarks/aug_arm/sym/psl_dictionary/10-around-the-house/421-garden.npz` sha256 `ee494a49264a2ac2aeeeb3c2b02d05d478f8b38fc7c0f245512d58c9c1b4a896`
- `data/landmarks/aug_arm/sym/psl_dictionary/10-around-the-house/8060-house.npz` sha256 `518c5ba0ae15cd58b7143bc520083242295a657efb4626467f9601e543712b21`
- `data/landmarks/aug_arm/sym/psl_dictionary/11-arts/435-cartoon.npz` sha256 `f2dc6ffaef065ca309cd49c6e51cdbd1b70f76647cbe956aef6a1712f77b0a63`
- `data/landmarks/aug_arm/sym/psl_dictionary/12-banking/600-name.npz` sha256 `ac40e29881fdf651141a1186c975503dddcd4c417a042b4bc9fd9a9c463c7a2c`
- `data/landmarks/aug_arm/sym/psl_dictionary/17-birds/742-crow.npz` sha256 `ef6cf39343fa5666ede5b5bf03df6bb15c77998302a8c3784b35c5d8bb21cca7`
- `data/landmarks/aug_arm/sym/psl_dictionary/17-birds/761-peacock.npz` sha256 `95f512c932ee19fba6f0ea3607d6998c7bc219e75d3f985f60723e51ae067c98`
- `data/landmarks/aug_arm/sym/psl_dictionary/2-adverbs/248-now.npz` sha256 `82813181a66d348c89dff5b4e099930efead19443b8c5d3c423820304521fb0c`
- `data/landmarks/aug_arm/sym/psl_dictionary/20-buildings-places/1015-library.npz` sha256 `26d8b98e1a602c9717743ccd37f0aae19f905c5218e93de387d5d524f76285bf`
- `data/landmarks/aug_arm/sym/psl_dictionary/20-buildings-places/1052-university.npz` sha256 `609f7d1c6b4e26fc4a66cbfa2593e1d3b2036f05c3ea1a4e6371ceb4c3790a96`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1157-day.npz` sha256 `277761f2531d8b9717fe0b97b1a9a3786101130cd26b8ea85377de82846ebeea`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1160-evening.npz` sha256 `7489471d0e43ff2e586dc1ffea5b7cf3d4fd02d6fee91c39e7910fa884bef16d`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1162-friday.npz` sha256 `925c14873a0cb69bef874bf0d2872295641f38e9e0805692244bcb4b6b267116`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1173-minute.npz` sha256 `1ef7a63d5fca33b60b3a90b253d3bbd6fd2626320ec1c67d96ee48d5b3ee9fd7`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1175-month.npz` sha256 `2f9af33808d0fe5367bfb18650df94db69770f6d5a88c317c5167a3b9a5f4e8e`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1176-morning.npz` sha256 `24016a0d33722cd3b1b1c14000206b473e6c4673071c8843a1ec4e578a57244b`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1178-night.npz` sha256 `301acfa897feefd4f12c27a0aac0736c7eb7d503c3d22ce01fd1b9e0fa0b8c78`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1193-today.npz` sha256 `30557b013189ddd86d67d88ef1b914048193d106b8862ed7e3f4f8f90db60f40`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/1199-year.npz` sha256 `421ea78d92ba7925fd12e6d08f1c69a2b00cfce8b6b922d0145fb2398f64dfff`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/8041-week.npz` sha256 `207a84433c247332f07a9b2c7d425b825e5dfe612197aa4e7dc32ca820610f34`
- `data/landmarks/aug_arm/sym/psl_dictionary/22-calendar-time/8043-tomorrow.npz` sha256 `4854f09cd69f9e94a1d623ed47c035ccca7497eb5f38543d1fa53f4be8863a00`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1273-book.npz` sha256 `18d4478625368f9f4bf85ac6fac19e65d6f68564a8fc2a0de0dde5e3a129576e`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1278-classroom.npz` sha256 `823d2ce93d2a643cee400663508a2e51aeecf7fb9c11d17badd795e7398a38ad`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1281-desk.npz` sha256 `f85dbd8a19939c3a554e6b2a7aff44b410b8fa9348d6249028d1ac618385534f`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1288-examination.npz` sha256 `14719d9e0b604495f9a09262812489298ce6d5a5ad8151f2404938dca9c63437`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1289-fail.npz` sha256 `311ffabbda9d2792c9e22c9c586842ececc51453b9bbcccfad187c8d2c4f4c47`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1303-notebook.npz` sha256 `7633c83fba8d63ee028848eef1ed969a276e517b17b7db0f73a8472d6b87a919`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1306-pen.npz` sha256 `c874ab42708bc3e0dc54767a1c9b0dd27d22e93a3b237ffb5eea4fb57d5d369c`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1307-pencil.npz` sha256 `13aa319d59ba0adb867993ebe8c856b3c972575c4ddd740e2208c29c0a17b312`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1313-school.npz` sha256 `625d15bac35bedbfe22e2c3fe65429d1f8dc0e5389d6ea585d3ec218a50e057b`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/1317-sharpener.npz` sha256 `89da9eba93f8faf5d48ea1a45a7b34e88122b5aeb0e1052df0e65c7e02a49076`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/7387-english.npz` sha256 `7503bb2112066ce3a13383d03ab624859c27f7a664adb00a50728b71b91219e0`
- `data/landmarks/aug_arm/sym/psl_dictionary/24-classroom/7764-timetable.npz` sha256 `717429485e641413eafefa31e2bbb877c96ce7a61de5f44af51f6ebc91fcb1c6`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1435-black.npz` sha256 `3df92dae89bf61a999ed3350601673385486a4b1ee795ad947de05c6638c0b1a`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1436-blue.npz` sha256 `aa971e2557c30031cff1354a54cf1a6edbc7d19855ffce96c59dfa579735a239`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1437-brown.npz` sha256 `42e8e9c6ac8228cca1a406851c01afbf3fbfa304c76f9b538c2b647deaed9045`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1442-grey.npz` sha256 `ff8b1bdc31f2ed08af8b1f8ae9b75117d00dbb26666b424cdb541659973b7514`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1446-pink.npz` sha256 `bb129db13037e4afa640b021029a0b0a4c1c14099563ffc8bc35114af2b383a0`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1448-red.npz` sha256 `17aeafdfb106d1380d1292d167b1be70c2d16397ad0ff3955546e43f65f589c8`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1450-white.npz` sha256 `80db743fde794b16fb4edc80ef4783fba5585aa76ebdcc9004b4383fcb7236a9`
- `data/landmarks/aug_arm/sym/psl_dictionary/27-colors/1451-yellow.npz` sha256 `ab2e9ba349dce7b5a45cc51b309db466b839513e7ac02640b6bfeba44b5392d9`
- `data/landmarks/aug_arm/sym/psl_dictionary/3-airport/162-airplane.npz` sha256 `8a6fa3ca481a5ec6044d97f14ef790a37e914a4fdd16500ac72011d58b97c5da`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1606-boy.npz` sha256 `2a8b1f5c31becbc5b43e967866954c210955e0e34b286720becde53775e31f37`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1608-brother.npz` sha256 `0fb79016dfc1620cc7efb7cd2307b7e2acb1a34d66baec64d8c7ec13671eba60`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1622-daughter.npz` sha256 `5968d549a20ccd000521552d02379f758a052f306f0d635d7edf64d064d12d7c`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1650-girl.npz` sha256 `a6ae4c118d02ce49ff609e3999e453534f9e961142d1683c2bb6aea9044b74c0`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1670-husband.npz` sha256 `944d64948aaabec2e482e8ff5de733e69cad5597775da5b60ed109f53a4d4c89`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1696-mother.npz` sha256 `2587204c5930e2c8225359c7ad8350d76b3e030a1558cbda2deae342094c7793`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1715-people.npz` sha256 `75994b8b17ae7b8c282a752dde91dbb82c650c3aa048b16978ed9dc0d21432b9`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1728-sister.npz` sha256 `a0604e8423689550e072142243c2a3750c1c26ece5e658b5dcb9abb8d618fbef`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1732-son.npz` sha256 `e56d17462d165eff95b7b7f7c80c7d1752588412d7fa3294e239622417aee614`
- `data/landmarks/aug_arm/sym/psl_dictionary/32-family-marriage/1745-wife.npz` sha256 `cd3adf618077f74837db0e0bce198b70f6f17fd728f883cd2231bab42120f789`
- `data/landmarks/aug_arm/sym/psl_dictionary/41-grammar/7483-here.npz` sha256 `a826353b5f939e0be6640968993e18f0e51f5b8e1a3be6af6d6135b4a78af982`
- `data/landmarks/aug_arm/sym/psl_dictionary/51-mammals/2857-cow.npz` sha256 `a5b38ba16a782f6a17211e2dca715874a8525a70acfca54b9795515d12cd8d84`
- `data/landmarks/aug_arm/sym/psl_dictionary/51-mammals/2861-dog.npz` sha256 `90085fbadcaa4288cc8b74810d06f9a2b824a5ef6a1cde202dc51922e8ce136d`
- `data/landmarks/aug_arm/sym/psl_dictionary/51-mammals/2863-elephant.npz` sha256 `e63312ddee1b43d742f0fb9e4b3b23f0e915e5297388a7bfda9f8e448eb49591`
- `data/landmarks/aug_arm/sym/psl_dictionary/53-mathematics/2943-calculator.npz` sha256 `7ad0cc851a73e5979a36e097c650a2ea0ebb7eea5c11089cfbcc4308a53d41ab`
- `data/landmarks/aug_arm/sym/psl_dictionary/57-nouns-general/3622-science.npz` sha256 `2cdc985c8531d73d9315926ad9c91dbba33607bd226b76e8a81ee58eb015a721`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/3702-10.npz` sha256 `c89110e4907b41b7c4212eea7bf31699a25b262bf8f74104b17475c1e189e47a`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/3719-first.npz` sha256 `ab3da3744ce06df79c913ce1d8c69db3bcc2611bafdbb24a6a51958e79592d1d`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/6006-one.npz` sha256 `a8a419d5ef835b3890c71d1dc11c8f549e18ff24104ba542295bb5c2046eef83`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/7378-eight.npz` sha256 `3ae138865b82f824232e23c7361ff442c96c037688c9169e22d850c55b0fc4ef`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/7426-five.npz` sha256 `b968a0f3755e675645de13871813b422192bbb487eddee6b07f6062e9a6938fd`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/7598-nine.npz` sha256 `ae6d5cb08fd17590e194d8a4e27ca98518ffa54c1d4b55428246533658db61ad`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/7708-seven.npz` sha256 `5249de9389beeefc78921fe1c0a56935e706edf311185ab3e5880a8fca0b6e28`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/8032-four_number.npz` sha256 `50e3ce47c8a6af29832ba4ef7cd56a61e45508a8789a963ad9c057a92eeb2f44`
- `data/landmarks/aug_arm/sym/psl_dictionary/58-numbers/8033-six_number.npz` sha256 `0cf9123cc50168bfe5ba925941367755a635b0a0e9724d4c1a3b6d455d76fbf4`
- `data/landmarks/aug_arm/sym/psl_dictionary/60-pakistan-places/3862-urdu.npz` sha256 `17967dbd9382a1fa0e30c8771dbf57aad6daf0dddb71899dcc450552522d6ced`
- `data/landmarks/aug_arm/sym/psl_dictionary/62-professions/3957-doctor.npz` sha256 `972e80e6439ea3737611d8032de6b986584f279343f19421ee2be3c3e61e788c`
- `data/landmarks/aug_arm/sym/psl_dictionary/62-professions/4043-principal.npz` sha256 `5519d26cf08d61783183a0b9c5e9abcd2985c1987828435f49d8b16ba2ca59c6`
- `data/landmarks/aug_arm/sym/psl_dictionary/62-professions/4072-student.npz` sha256 `a723135d4b88601085cf24e499914693152f5678c5d14e96701820ff45db38ed`
- `data/landmarks/aug_arm/sym/psl_dictionary/62-professions/4079-teacher.npz` sha256 `350e3c6f8df5618b6d58fb1d5fa0e24a042f8cf710473cf4e14fa0989802f09e`
- `data/landmarks/aug_arm/sym/psl_dictionary/63-pronouns/4092-all.npz` sha256 `f5f416ce2236a23caf411b92d14665101215bda5c8fdbe7926f6585e1a5775d2`
- `data/landmarks/aug_arm/sym/psl_dictionary/63-pronouns/4106-mine.npz` sha256 `ebf31cda8a4a2bc08407d4203cf526eac658e55f2adbd981fea343cd2d4b030c`
- `data/landmarks/aug_arm/sym/psl_dictionary/63-pronouns/4113-our.npz` sha256 `1d37f8e64fae0f19c57a2a76a09aec2910516eb025de83c534c65e2db5d2f39d`
- `data/landmarks/aug_arm/sym/psl_dictionary/63-pronouns/4123-we.npz` sha256 `1c8fbf7c43ddcf6dbc5fb015b0e8d20732859f0b42b30181816289ee90814daa`
- `data/landmarks/aug_arm/sym/psl_dictionary/63-pronouns/4124-you.npz` sha256 `3c0c7f8846aa23f55858673dddaf20b0436a22b485c27224fa5fa85e1179ff9c`
- `data/landmarks/aug_arm/sym/psl_dictionary/65-sentences/4324-how-question.npz` sha256 `a2921add6bf2ff1a2d7301207e693e7391c110656fd8a5492623ea6d63780dca`
- `data/landmarks/aug_arm/sym/psl_dictionary/65-sentences/4380-welcome.npz` sha256 `021352ee3e391e78d53bdd1a19224ed908b9661513abc74185ec9df54cf8b88b`
- `data/landmarks/aug_arm/sym/psl_dictionary/65-sentences/4386-what.npz` sha256 `ea7492af42996afa3636d0401618280c83b2c96fc7f29f4b7e4f13c857422ad1`
- `data/landmarks/aug_arm/sym/psl_dictionary/65-sentences/4387-when.npz` sha256 `ad696e78600ad3e000644dc5183aaa147af3effa57dad3fe713b80bad7460b4a`
- `data/landmarks/aug_arm/sym/psl_dictionary/65-sentences/4391-who.npz` sha256 `e4b279cddb125e595a05d95805ccfed424e71725e16ed9ec9e9454da216c9f36`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/4909-come.npz` sha256 `613da45516d89fd8e763207bbf84279d50dd124f832830ceb2706d9055e10613`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/4981-do.npz` sha256 `45cdc9ecab5e5ebdce756bd4ec2ea451b0e8b9d6aca804c07cfec079d9dae0ce`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/5058-give.npz` sha256 `bda4460c6541dd61e7918a15c352c8e12c32244e60f15fe51cc9d1bd60272886`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/5059-go.npz` sha256 `93d602a1cf00db85be47e125b8de27186df03dcb12121fcb272102fff2a3baf8`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/5071-help.npz` sha256 `300b854844411db2ddda4086222877bb96507f3f071a67d3a74b942dd52245c7`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/5124-make.npz` sha256 `825206a226f67410b71f94bf04e46243386a05a7dafba24a7309f714eece4022`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/5312-wait.npz` sha256 `cbfbe0283c07e6062f9fd53f27cb10435d2fe1cff0d695f08c8a67d811821835`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/5314-walk.npz` sha256 `fb8dbecd5ce4cb41292bd74e8189e18c1c7b909d5862b53c1d04ea359a6fd695`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/5322-work.npz` sha256 `df94667bfba385a3b6029e7e9d9cbef910db1a6491c2d966deb1a1bbf842dd29`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/8046-start.npz` sha256 `e65039ccc206d623c629bf9adca5843c757579f16e86e3d717308e47c45d2f1d`
- `data/landmarks/aug_arm/sym/psl_dictionary/72-verbs/8102-see.npz` sha256 `1baae46d45b7116f998af6b18f712350c757537466fcb14796256da263675a96`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/5456-beautiful.npz` sha256 `3ed691e2bf46e26210d0519ec422bde14ac6e80bf6a9a9b850e80ac1f945ae6b`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/5478-busy.npz` sha256 `bf4002d5b939a8a387236d6280d90e87efb4baab462d504902621571058e2c42`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/5539-difficult.npz` sha256 `c12c741ab44f251aaaf457e2dea51080b13e9c58254c624bb7ffeff3773637c3`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/5558-easy.npz` sha256 `f25b7a1c42217f96864a8d1c1f8104160c86a74a35736fb6381070e4b1f120d7`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/5751-new.npz` sha256 `7c55cc6c24cabc5867a613349b48e176e15e6ce63f60cb27679b1e63bced9400`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/5937-TRUE.npz` sha256 `acf19166f86cfe12c03724c92c2aba80e18dd8cf2577dd23ca2ec9714df265ee`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/5990-wrong.npz` sha256 `1f475eb9bc6712403f67c7fa107d8809519a62c1c6754e564b42c1a41d5670e6`
- `data/landmarks/aug_arm/sym2/psl_dictionary/1-adjectives/8037-good.npz` sha256 `dcd898d1a0989b669d026cabaca6952e72435c1215b91982c003e3f1f43b0f2a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/10-around-the-house/421-garden.npz` sha256 `f07891de2a3988dd146fa12291e4db1f5b17cc59a2aafa09ed4c37ed2d361182`
- `data/landmarks/aug_arm/sym2/psl_dictionary/10-around-the-house/8060-house.npz` sha256 `23a4193b1b97b5e9dd5230758d488069db1828bc818b487c53f739b45ca21be9`
- `data/landmarks/aug_arm/sym2/psl_dictionary/11-arts/435-cartoon.npz` sha256 `fd982f3928d5c73f4dbf1dfec0f1178ed98c0ee952684ec23b761edbdbd35882`
- `data/landmarks/aug_arm/sym2/psl_dictionary/12-banking/600-name.npz` sha256 `51f34330b32dddf003669e04a60df5dfe4dfacbe956e0f0c34a1c578c469a69e`
- `data/landmarks/aug_arm/sym2/psl_dictionary/17-birds/742-crow.npz` sha256 `1a124ee422b2535f5f07363a03a835faa376a73803e00de7347ecbdf4b82cfe3`
- `data/landmarks/aug_arm/sym2/psl_dictionary/17-birds/761-peacock.npz` sha256 `939f43a134dee2c82689ddb7fa5c54850df24d85260a7f88897aa4af14cc03d2`
- `data/landmarks/aug_arm/sym2/psl_dictionary/2-adverbs/248-now.npz` sha256 `b179262fdaf61411c8d6892d4841e3f676f878a88ac3e446dd30a9d9e8d7034e`
- `data/landmarks/aug_arm/sym2/psl_dictionary/20-buildings-places/1015-library.npz` sha256 `2a588832387ce1743e454c81fb544d60241233be7e2e0030a99391ab3f76f7d1`
- `data/landmarks/aug_arm/sym2/psl_dictionary/20-buildings-places/1052-university.npz` sha256 `0f3475f2002a4c7076afe53b99f0705ea194cfa5a790f8de7da0f5e30e6fa553`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1157-day.npz` sha256 `ff5c5f6d3dc4b127d452f9f042a8c06c138c7db1fd637514b4e949e25e954fbb`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1160-evening.npz` sha256 `405a9c67927206e486fe37c8352ab8d1ac05eedebe941b6e11371daa6dff8768`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1162-friday.npz` sha256 `0e6d194de3af1d42edeaa988ace3a2c68f7ceb5bc334e3b47db410f4934350f3`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1173-minute.npz` sha256 `100cbab6ee0f0f4bfb1c9464e2aa2764ee7ec844a7aa3e6d6bf0820bde25b4b7`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1175-month.npz` sha256 `424346d4c4ffbb819370048ec52abdec355138f0a8daa14bf0763de37fb3bcde`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1176-morning.npz` sha256 `a097d426e1626745b0240ec361b56e09dab69d79f4720c2fbda7410256cf0fde`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1178-night.npz` sha256 `e8cdf22dc5581bd8d6d8e14612f18da5793729e5ab29d3fc4e9e6fc4d8da8ad8`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1193-today.npz` sha256 `9bf3b31286611339fe635f6e429d170b9fd21632edaa1cd29ffd0eaa8cd7c0d4`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/1199-year.npz` sha256 `00262224f14a75cefeb44166bf8d40bacff93277eb6b890fca1abe70a25fbe8f`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/8041-week.npz` sha256 `dd74ca37b0bc502d0f575c8df1d9af72a547c65d5d1daa43298012eeb9fd8f28`
- `data/landmarks/aug_arm/sym2/psl_dictionary/22-calendar-time/8043-tomorrow.npz` sha256 `4281c292bd7f2369334c181d22606e6544f5bb0ce0c521c69296f04fd488878e`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1273-book.npz` sha256 `4ec8b9d9e83fb9aba179adf184ac516bc3c97786668e604be84d215772065432`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1278-classroom.npz` sha256 `f07dab4f3939ba63f548e621c9f1203483057c5661be58f7b3767aadf3aa1634`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1281-desk.npz` sha256 `bd0a3aed432512ac9f0532e6acdd6d866e0382b77c3b237096da4a192cc0030e`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1288-examination.npz` sha256 `15f3b8dce4e7ae501e55e26d51cf55b9aba2c891f73a6607cea08823af141d91`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1289-fail.npz` sha256 `97ad0790203a6e2a1fa62a2ddaab4da194624e014b506ab388d49f4091e262d0`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1303-notebook.npz` sha256 `6172ff72356229f8c3dcd60074f1f8d3934b3828a060e9ee1061458dd12aaaa5`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1306-pen.npz` sha256 `746b8efb69075c6113f91718edb163edac1268375526e761694164e41d02dce9`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1307-pencil.npz` sha256 `915d2f39b8f4f0c639e03db1d37d5d9b72e926ff74bffd73242bb5cb3e2d0740`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1313-school.npz` sha256 `4bc868278624e7b75f1bf82f4fbd2f9dc2724be253ae5a8a3b06986359a1dba3`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/1317-sharpener.npz` sha256 `929954503930f09478fc562e5cae2adeccd6a0eac3d76030e368f8429b777652`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/7387-english.npz` sha256 `bd31b2fbb345fea76e7734b173ea1ecb58873daa9a79e4c1fd34cb122645a00a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/24-classroom/7764-timetable.npz` sha256 `6836153413a0bd88b6649770f21dfdadc0bb51d1caa3e01d984dfaf45fde990d`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1435-black.npz` sha256 `2378a36864ccd187999c97b4adee913e14a5222dd70313cf7e9a0268f5c6e73e`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1436-blue.npz` sha256 `5ba7414f2bc4ea5373d78659ad1e7414f4a39aa79929a307dc1b28256181fde9`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1437-brown.npz` sha256 `87f17c43221f3e10fc99128e1d431ae65c379a8fe211daebc10374c90b536251`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1442-grey.npz` sha256 `cde03fd339e47c40eff5364a81d7800381e6fb5310a199eaa473864639f5321a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1446-pink.npz` sha256 `32cfff0b4307430ee4c33e667bdc79e549aab34fb217bbcc9af2423cccab3ad3`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1448-red.npz` sha256 `757de5bc900262f5af00382e6ba66bccf839394e22d7d065c0e660c7cbb68651`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1450-white.npz` sha256 `8814a02534b31f4bf2633187c379c5a860ecca39817c56976521c234b41af082`
- `data/landmarks/aug_arm/sym2/psl_dictionary/27-colors/1451-yellow.npz` sha256 `92f0e9a3f12e6d06e0f74da6a3c0fda5d473570a4b9c405e830f303b4e920969`
- `data/landmarks/aug_arm/sym2/psl_dictionary/3-airport/162-airplane.npz` sha256 `699922538206eb492d3c5173d50b1c2cb1a8b484a1da0c69ec828aa4b8602292`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1606-boy.npz` sha256 `a686bdcafd8d523d4c16f1a7e4dc0858264b40bc7d99842d5a6fbdd0b79dfc9b`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1608-brother.npz` sha256 `58b38a862b7de58e918be7f27967786621fe4abfcc23481500cb92461dc1734d`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1622-daughter.npz` sha256 `f048dfe8209d6dc15ad3543a03d228f212d49eeaf850fe43090d0584c36198d9`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1650-girl.npz` sha256 `3ba30940f346ee69ccaa722273b44df73f79c9a90039103cb8331d25f57a4d35`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1670-husband.npz` sha256 `29a4cc9590e3a1c75f0d6446663ac380bb1cf581b49c5c5ada0a588e493cb51d`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1696-mother.npz` sha256 `11fe73db56a9a97b21536d2fcb9839e383bc91a52db2d009df32de7200e730ee`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1715-people.npz` sha256 `e1f48ba50d22dfab7a510886265dc4c44945eda49d49a1d8b2ab56db58c333b8`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1728-sister.npz` sha256 `4881338a292752be0d57ed1e6f4a8e17e35db8e2cf960bbf2846a6cab98f640a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1732-son.npz` sha256 `defe6d6b577eeaa905abf709bf753a4adbaebebfae08a36d79e996b37f0f1606`
- `data/landmarks/aug_arm/sym2/psl_dictionary/32-family-marriage/1745-wife.npz` sha256 `442bcf24661cf16e7d7f84476429138490fdb28354f7f5748a15a5b1c7e8564d`
- `data/landmarks/aug_arm/sym2/psl_dictionary/41-grammar/7483-here.npz` sha256 `1e63e258e2490646f511e2e6c4085d5c04704e0b2a4b5d6b8e6c4b4771959752`
- `data/landmarks/aug_arm/sym2/psl_dictionary/51-mammals/2857-cow.npz` sha256 `dd009d02edd9f57f28229d35123495f7b74495328f3403bac7368e2037e84516`
- `data/landmarks/aug_arm/sym2/psl_dictionary/51-mammals/2861-dog.npz` sha256 `9a0afa13777abc4c3796d30eb73735513e740fd37b73975ea01df1125404a7e7`
- `data/landmarks/aug_arm/sym2/psl_dictionary/51-mammals/2863-elephant.npz` sha256 `5b5f5be21e6a00225cad005667ceab80265c41cbf074a3724967dffb074b9b7a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/53-mathematics/2943-calculator.npz` sha256 `66f9507461aa6c03ffed341d13c783fb231be039cf9b428b546c06997132aa08`
- `data/landmarks/aug_arm/sym2/psl_dictionary/57-nouns-general/3622-science.npz` sha256 `52f1c1b6aa01853cac90c0009140f8a15a8813142aa74d0da73774fdf0bf4796`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/3702-10.npz` sha256 `4c053f620849d25079c4ac1fa23ac801ca8fa7a48d2d3bc8cd1e1ee62b054344`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/3719-first.npz` sha256 `7a6b9121c7caf2a907f6661edba0116b2b23c702a164bc4e56bbf82a4a828444`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/6006-one.npz` sha256 `5dd33215a67db8abddaec7961424f2495b40b6e1dc776f3f03be18bbf7956676`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/7378-eight.npz` sha256 `fb77ee18637296d86539bd760af1bc3e8bfc9886dce2cf7b37edcb49885dc2fc`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/7426-five.npz` sha256 `718a76c81b591aebda5fcc5f751e7067d2e37550b05c1ba1be690788dab11803`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/7598-nine.npz` sha256 `218e54280a2767a48409f2219e03edb99a53d040f3384b0689392a235ed175f3`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/7708-seven.npz` sha256 `2676571bbcc8ba5e91d265f2acbe2232ead32050f9b1b743c9573d1cf8c267c8`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/8032-four_number.npz` sha256 `9eccbe7a2fe14388464d7da3b99e6894f47c62e7844aa6e4a3f35a9db132a3e2`
- `data/landmarks/aug_arm/sym2/psl_dictionary/58-numbers/8033-six_number.npz` sha256 `9d85715f46540f4d26696fe2615cceaab1fc1deacc2d6b6996f570d6d53d5fa6`
- `data/landmarks/aug_arm/sym2/psl_dictionary/60-pakistan-places/3862-urdu.npz` sha256 `bde4228562c1a5d23b984caf54736b79a1e2b3cb52cdda22ebd50c7dca68e05a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/62-professions/3957-doctor.npz` sha256 `e51329187d0b89f476cc2ddd7266411bc3b485d02640f573aa0beabbdb3c6f89`
- `data/landmarks/aug_arm/sym2/psl_dictionary/62-professions/4043-principal.npz` sha256 `2ede26c272145e4d25baec125eec7dec48d161c2203882741a1c0e8b10a0229e`
- `data/landmarks/aug_arm/sym2/psl_dictionary/62-professions/4072-student.npz` sha256 `b0cf6a3a0bcb8c7f1379c33c8e0c691ade83752d1567395b4ab5dfd63fad5d79`
- `data/landmarks/aug_arm/sym2/psl_dictionary/62-professions/4079-teacher.npz` sha256 `940fe79dbeadf7c97d5dcfebbcc930bdcf7c2c61cd857e323be926ae3660d727`
- `data/landmarks/aug_arm/sym2/psl_dictionary/63-pronouns/4092-all.npz` sha256 `f17806b290890a52c5be0b00baebd1bc57ed21e2bb72cf0f9cc33f42b7493285`
- `data/landmarks/aug_arm/sym2/psl_dictionary/63-pronouns/4106-mine.npz` sha256 `e1ffabef76ab032afb1f8332a87c55ae3efa85e93d281d57ec0d64a3d80391eb`
- `data/landmarks/aug_arm/sym2/psl_dictionary/63-pronouns/4113-our.npz` sha256 `2733f7eb860d1cbbbc04d10645460c45f568e42f41458f7dde544faa3221ffe1`
- `data/landmarks/aug_arm/sym2/psl_dictionary/63-pronouns/4123-we.npz` sha256 `457fd903e7134dd97f1061393b9640b179befba5a47197dafc598700af6cbaa5`
- `data/landmarks/aug_arm/sym2/psl_dictionary/63-pronouns/4124-you.npz` sha256 `30fc7a5887ae86ec1f468dab1c7afbdd03ae1b589b82cf3a237cc28f1b020519`
- `data/landmarks/aug_arm/sym2/psl_dictionary/65-sentences/4324-how-question.npz` sha256 `e1e95c4af09a2ad5081b5edf715f3a17fb33989880b6f2ccd72e646ad72a90db`
- `data/landmarks/aug_arm/sym2/psl_dictionary/65-sentences/4380-welcome.npz` sha256 `f04c8fcc101c5bbab0c99bbd52a2b387a0d493d8513b8d925c6da6a18534e8eb`
- `data/landmarks/aug_arm/sym2/psl_dictionary/65-sentences/4386-what.npz` sha256 `f08c450864fd6f689bd5b9fc87370d1deb803f344f96806b7e15fd421e6391d4`
- `data/landmarks/aug_arm/sym2/psl_dictionary/65-sentences/4387-when.npz` sha256 `9e074f842d169687a7b14a740978603f8d765136eade5088cfe0774c61ee8885`
- `data/landmarks/aug_arm/sym2/psl_dictionary/65-sentences/4391-who.npz` sha256 `32b680efdaf9c7929f8c0346ea72388aad6ac80f3767cbc0b5e789c054bb991a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/4909-come.npz` sha256 `8949884bcdb5f8ab4f28ae2068ed411c041c6cc8f530fd475b750aa28bc4d5a6`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/4981-do.npz` sha256 `dff2716042dad6422372fa8844bb4c67c7d5b239a75b0f0f17dba1475719dff5`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/5058-give.npz` sha256 `19116d32a1062ae68342d031bac709a22de93a26e96fb13091254657bc936b87`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/5059-go.npz` sha256 `6c150b8db3d70fd77ad93f7ff46905e18bb5f180414ad9540290fc85fa6a7f16`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/5071-help.npz` sha256 `518b4677cf77738143a0baa18496bde0cfdf400af2cf8bf0d68a68749eb07cdb`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/5124-make.npz` sha256 `633b6b48a5a0c12d73e4f45858b22e26e79aa0d3579c384a054758fe0c050179`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/5312-wait.npz` sha256 `10a5c9b6175db2061cd0bc2d76427c9078bf36cc5010043c362290acf8fcbc7a`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/5314-walk.npz` sha256 `8ff3fc13a7e2907187b401c439141dd4e4c904caf26ff39e38d5830639620300`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/5322-work.npz` sha256 `b1d2f684b59a80cf5ddaee3d24572000b5916afe1648f49c176e49f76b216c1e`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/8046-start.npz` sha256 `8c915c1cc04be42605df3d634cfbdbf94612008cda52eb2a11168714266d8451`
- `data/landmarks/aug_arm/sym2/psl_dictionary/72-verbs/8102-see.npz` sha256 `7138b014593d0c04dd21c1018c1083c367e61dfb80226cef0b95dc4d84e41d4e`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/5456-beautiful.npz` sha256 `b78d01303646ed8e8cfc073b1db451e2bf1d86dc838db896f60bdb908533e531`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/5478-busy.npz` sha256 `1d15fed5c4992273449913980834dc3ab2e5598590cc19d53e179ba9fa8dd689`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/5539-difficult.npz` sha256 `31a4968b39971dbcbd92405f5ffdd88ab9ea2e13f90959c4c6e5efb8d3dacaa1`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/5558-easy.npz` sha256 `cf90851691b15198fd349d90ecf55bb9302377142d41bd8fc762132ab9a11717`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/5751-new.npz` sha256 `043c4aabefaa5edf2f117ee518a8837531315fb9b784f8e88018648d1df1833b`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/5937-TRUE.npz` sha256 `cb80c43f5cf3c9d8e25a69d64b40266029a5a342dc9954fd454d2659d7484f4c`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/5990-wrong.npz` sha256 `698575c89c6b0878495875439f013fcb1330ada2cfb680f1c79057bda02ff976`
- `data/landmarks/aug_arm/sym3/psl_dictionary/1-adjectives/8037-good.npz` sha256 `96c27bca0af39ff6c61697215ad64e04a7b29d7272ccd45cd0e624d29002b75f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/10-around-the-house/421-garden.npz` sha256 `bd665ff908ff9c71c4be602f79c23a471395ca786bb300ff587e5e4f82ca501f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/10-around-the-house/8060-house.npz` sha256 `d403b316791c5d08c988010b5cb18bc2b568f2b0dbeda5606b14138c07e61ad0`
- `data/landmarks/aug_arm/sym3/psl_dictionary/11-arts/435-cartoon.npz` sha256 `6751066c3e2b95eef78a842dea25331a8a8c192c88d4a08abdf5707684241d17`
- `data/landmarks/aug_arm/sym3/psl_dictionary/12-banking/600-name.npz` sha256 `f32f6aa48ff0dda0f9807d3e9bacf747d9645ea1c048b0e2f610bf2a6c1f182e`
- `data/landmarks/aug_arm/sym3/psl_dictionary/17-birds/742-crow.npz` sha256 `55ce8b7855324009125de1fdb619a4245896d974504c9c9c405c1389feccb705`
- `data/landmarks/aug_arm/sym3/psl_dictionary/17-birds/761-peacock.npz` sha256 `79e94197b21624eff7b1366ca51a3bd42cfbb78ebee60685b9a4128b90cb182a`
- `data/landmarks/aug_arm/sym3/psl_dictionary/2-adverbs/248-now.npz` sha256 `0e55cb65b743bbbd130c53ef64d7a6cf7605423348f9262d0996f64d05dc07ea`
- `data/landmarks/aug_arm/sym3/psl_dictionary/20-buildings-places/1015-library.npz` sha256 `283bc719ed515f4e25dfc1577d17e3e4a2c306b85823e1d75b7c381d02a40861`
- `data/landmarks/aug_arm/sym3/psl_dictionary/20-buildings-places/1052-university.npz` sha256 `b2991b71369f7a115fc361faf641e81f4ba88ae594ccffc2badf6baaed3e837a`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1157-day.npz` sha256 `a3baeb7307dfda068f307f2513d910f65f9e38aa081edcf68293bc71461b938b`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1160-evening.npz` sha256 `4c6ffed8d04248912903480eb626a505fa380db9c6db7c618bb6e4ecd540582b`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1162-friday.npz` sha256 `17fbfed23bd02543fd1e8b0de3cec2066522a3b4c0558ad28a048a133cb1f167`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1173-minute.npz` sha256 `4f5b6a616f8be8a09790e7efec7690cc34c6c2a5d6af1c7185f7ee34a9735bb6`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1175-month.npz` sha256 `fbc98be603692095e0cac1704a18a86ee397aadec38ad87de28efab645f9bba6`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1176-morning.npz` sha256 `db7eebdb491d542ffc3d25ebb13adb1c05f7fea7ae44adc04ed596e0c934a71f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1178-night.npz` sha256 `a05cd84e45ef1f37f665b14913c096ad139972466e6d532cf76d30413854d220`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1193-today.npz` sha256 `0dbadf6d148c03b22e7b40c9542cb81785b1ec0cde6642633d5c6c5ac00d8d50`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/1199-year.npz` sha256 `e601d7152718db74cf33f32af10e5c7705f7cfe92461dc55a668ac530c2460cd`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/8041-week.npz` sha256 `8b36a869f7149d0b7a702164d2fcf40355a9c885393a414570df67b5b6b23e68`
- `data/landmarks/aug_arm/sym3/psl_dictionary/22-calendar-time/8043-tomorrow.npz` sha256 `017446afd8714fcf5cd362fa154e606653b0c778bed04241f737961ee63ae7a9`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1273-book.npz` sha256 `0f3f4d4adbb65905e43e52c883c9af5e4440a2b0009b845e473b7bb2a8d2b3fd`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1278-classroom.npz` sha256 `ca2cb24b9befc79c9bb994be039cf99513f4f6b964ad7ef573553e633640c0b2`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1281-desk.npz` sha256 `934685239a0a899b48d73cecc8aca937cd09b64fb0ccb750d2292eee97c53d81`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1288-examination.npz` sha256 `1219385b85cb4c8e4718b5d1d1adb903558f7715970fb29b1c7c1ad24ed4e7e8`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1289-fail.npz` sha256 `76e689d54ed7219b7b2e4160f4bbbd646cfc4081f4ccad725a0070b20476f5c5`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1303-notebook.npz` sha256 `40833c4257bab62c6e0b73ded801ab8cd25b39f98acfbf356fd88d686b2247cb`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1306-pen.npz` sha256 `f8343fc7409eed241afaefa3e46e45f78ca10151c16e047825576a103e282cb2`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1307-pencil.npz` sha256 `3e5d224add011cf8be45520b5ca9a02f0d80e340f6092394851a975206c51e62`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1313-school.npz` sha256 `a030e6046232fce2d6ffcc4b83c647d2b7aac07949333a38f2d8d62e3132a7ca`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/1317-sharpener.npz` sha256 `51639adb2d4668da1fc36e81e3d5b3d1bf7e12e42f66933fbd95e40d2313d30a`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/7387-english.npz` sha256 `2b4a6cc1142f6079b589d8218504cdd60bf636c24a1a3b5c0365cf15c10ee03c`
- `data/landmarks/aug_arm/sym3/psl_dictionary/24-classroom/7764-timetable.npz` sha256 `c3edad631c236d3fc45f9fdf4241c73e5810dd7fb148ba41f2655c39bebb68e7`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1435-black.npz` sha256 `ab4340c88a5c0318c68d751a246a92146dc7e42c4707aefc88390da6be3ac456`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1436-blue.npz` sha256 `1e483313c61388649ba6d2c4f1c922526ed81afcf2d1a58a2fa99195ca45a9cf`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1437-brown.npz` sha256 `7981fc30b5916afe6d3791eeb7f9c314bad35bb63218109a49206a68255ab9ae`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1442-grey.npz` sha256 `b9541d5229d471f51e0e5e22a071f2f18b4dc9ef0c5d450f7ce9d8bc11c6f04f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1446-pink.npz` sha256 `396d513fba3f8fcd7e57ad3be1c6b4b89e99402fff5f36d1ccd554a9d4f8984a`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1448-red.npz` sha256 `6cf7e0680225f8123ef11f8d5b6629dc21976523a138e792e88b909b2a116dff`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1450-white.npz` sha256 `a275ac4d2c7c64ce735ebfc8033f9d959947ebf2025a256f4cdd309e9cf34a1f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/27-colors/1451-yellow.npz` sha256 `71c4d3ce47aa8f73e8aa2bdf5d72b7ace352e50b11f75262313eb13eac593505`
- `data/landmarks/aug_arm/sym3/psl_dictionary/3-airport/162-airplane.npz` sha256 `794a988344786da59ae57d4943e5fb7146d850a147ab377cb16fb78f1afa775d`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1606-boy.npz` sha256 `259ed9ae7fff0c6cd2c678cfac9c80e727b43f45c0d8ec13204970c3a014a4a2`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1608-brother.npz` sha256 `0949f6ab16bdef12f9bca29bc05831812fe7f345e1bc413ec3e409c2bd7a5104`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1622-daughter.npz` sha256 `c665ce6a34d6e45334a62be7f1deba7fc8fa6594c6a43909f83ce269cb49e5bb`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1650-girl.npz` sha256 `3ed15756d1118604e3da0329e340fe3804e0e462554db54c12f1d5a94de7425e`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1670-husband.npz` sha256 `407a68e0954bf8eb6ef6ad2014c22e89ab77a599fc9b37f852343a41472c84a1`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1696-mother.npz` sha256 `391896f6ec967839afba183838583eb52f143bc4d4cf9cb6d57357b9593aed1a`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1715-people.npz` sha256 `d82274916e9d6955da4ab8770d7c9211a6be27cc1ac12428e636ba016d03f590`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1728-sister.npz` sha256 `0d017eba37f8e18d28214992a7bc2c0815b9cc62e1e943599d113372390ef72f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1732-son.npz` sha256 `ebb2c4c1e3cb6fc449f0f672a26fe8ec170ffae6eed630079ec68c4c135d02a4`
- `data/landmarks/aug_arm/sym3/psl_dictionary/32-family-marriage/1745-wife.npz` sha256 `60618e05876c9ff707aba68479834e76efd6e7d0efc17965d7867bf5018dfb77`
- `data/landmarks/aug_arm/sym3/psl_dictionary/41-grammar/7483-here.npz` sha256 `13457d2e632fad3dc4a40149808786c3bb3ec2a6929299d1da8b5391b0465fd7`
- `data/landmarks/aug_arm/sym3/psl_dictionary/51-mammals/2857-cow.npz` sha256 `2f3a571a8fd587b284b78d5a1a6652826d0b990e916b80f3588dc303adbb722a`
- `data/landmarks/aug_arm/sym3/psl_dictionary/51-mammals/2861-dog.npz` sha256 `db9b2d501ccc8f66927913935470f63a1673b2b91a9faa5387b60174e59a6564`
- `data/landmarks/aug_arm/sym3/psl_dictionary/51-mammals/2863-elephant.npz` sha256 `696948dc09c96ffca4125cee4451763e2627e382c73e5d6e3a049b7ddadd4b6f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/53-mathematics/2943-calculator.npz` sha256 `30bdc6595e81e2fb3e37303750e752681273c26a321d8937e26c0039d76167f3`
- `data/landmarks/aug_arm/sym3/psl_dictionary/57-nouns-general/3622-science.npz` sha256 `836bf5f9ad88fe9c86d4d24be471f22ff70d189195803949ced7eac3aace669b`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/3702-10.npz` sha256 `426c0414dbe98e073a08c9ddb0238854df7c946572b5fcd80aa1622c86fe01da`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/3719-first.npz` sha256 `482d920833c3d6ca85425eca89f394dfddde332c4c161946d28de84dd2d2ff7f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/6006-one.npz` sha256 `10b554bf053708e6e8210ee56eceae3267ce4f4079c4a2dd9cafd3d49fe2624e`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/7378-eight.npz` sha256 `39e1bf450ccebe9014f6d542d818934e92f99e67ba4b74f54d93fbbbc3ec97b7`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/7426-five.npz` sha256 `f9dd209ea29b7a6ef33da8a2675a277f45d87938bfc9e70126b9f044229996ed`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/7598-nine.npz` sha256 `546f31ec9b28c4e7ae9c4254223e4e3dd3ba6696b403dd10ff75cb262320de61`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/7708-seven.npz` sha256 `18b05d9fc2dd8387711156dbe78cc5b30df0ea8f2a0a7ef85b22e88589153f2f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/8032-four_number.npz` sha256 `bb4b47cf55119285dfd36041a63432e0594a7635cf7a7fc5c68fcf52656740dc`
- `data/landmarks/aug_arm/sym3/psl_dictionary/58-numbers/8033-six_number.npz` sha256 `467bce48fb27fd9eccf14ee572145aa38faadef3763604976c03da894e22c20c`
- `data/landmarks/aug_arm/sym3/psl_dictionary/60-pakistan-places/3862-urdu.npz` sha256 `2670ed3c7a1ebcc48ab9111d898f23b5aad870e184808ec754404fca9abcea3d`
- `data/landmarks/aug_arm/sym3/psl_dictionary/62-professions/3957-doctor.npz` sha256 `27c42eb6b70d3646aee23e9ef29dcde44768120670912476e0315b3f22be597c`
- `data/landmarks/aug_arm/sym3/psl_dictionary/62-professions/4043-principal.npz` sha256 `dfe842c84277927c89650ff02626580bf6b10424b57b8260e9e88ea4d53ce861`
- `data/landmarks/aug_arm/sym3/psl_dictionary/62-professions/4072-student.npz` sha256 `9e43f97f993007bd5aa10342b62b6b7988ebe866fad8c5ae3344653d577604d2`
- `data/landmarks/aug_arm/sym3/psl_dictionary/62-professions/4079-teacher.npz` sha256 `e6e3d1d1c6d61e5d2fafbc1e59114aba376a3ebb7f6e0f83c44ec356bcb84804`
- `data/landmarks/aug_arm/sym3/psl_dictionary/63-pronouns/4092-all.npz` sha256 `2275eadf0fac36b1d5e24f5d1a05a270470922b36c0ede7383625830c791b212`
- `data/landmarks/aug_arm/sym3/psl_dictionary/63-pronouns/4106-mine.npz` sha256 `f02371c23f7a0b2ec3c8769d6481f3504140a8dc12bb9019fdcd2e3aa711f24e`
- `data/landmarks/aug_arm/sym3/psl_dictionary/63-pronouns/4113-our.npz` sha256 `b95db7a7cfbde874c8e95c9d8325a753830d79d338c34cce9aefb1ea77183984`
- `data/landmarks/aug_arm/sym3/psl_dictionary/63-pronouns/4123-we.npz` sha256 `441c42e43d65670f5dfa86e31f86741e0992baf6dfc5ca47a7b4bfc599b2b071`
- `data/landmarks/aug_arm/sym3/psl_dictionary/63-pronouns/4124-you.npz` sha256 `76b0ae3ffaee83442f856a1d0de89fbac4d4dba51c32b4e24bb43a3ac49bbd1e`
- `data/landmarks/aug_arm/sym3/psl_dictionary/65-sentences/4324-how-question.npz` sha256 `ae97bcdcef2aec81f108af93c1bf0c28e2419d32eda079331894a6c761aabded`
- `data/landmarks/aug_arm/sym3/psl_dictionary/65-sentences/4380-welcome.npz` sha256 `c18576c7ccc384cd9efa6d4b55a2a2a63f894e2880889c681a921232b81f4c25`
- `data/landmarks/aug_arm/sym3/psl_dictionary/65-sentences/4386-what.npz` sha256 `dfd9ebcf4255e7c3c7d3bdd3700078c0e9d98300ab422c66e886ef0c2ebdd9de`
- `data/landmarks/aug_arm/sym3/psl_dictionary/65-sentences/4387-when.npz` sha256 `9dfa5a265ae9d6345f6c545e05284bce8a0355711c4810aca1ed993d9be20d2e`
- `data/landmarks/aug_arm/sym3/psl_dictionary/65-sentences/4391-who.npz` sha256 `9ec0a7945b8380c8fb45e9273ef429fb316db453c61d2ef82d3e26b19cd9c3c0`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/4909-come.npz` sha256 `7ac5fab689edb8cf247f834997979b73e1770dfeca22bf4a1feba25faebec0dd`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/4981-do.npz` sha256 `170d213c490690df05bc92cf1b37fa61cef72431bcdfcce27d05c341b887d125`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/5058-give.npz` sha256 `7e7093b5deca31eb129f4fabaeff7a74f6ce8a8e65b5e100e729f473d1b80259`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/5059-go.npz` sha256 `3279d60e23ef424dff647f9d0c502fc5a74dd4ce7d3539980e68866bf1c308c6`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/5071-help.npz` sha256 `30c4c51d648da3319092f06781c75b32d7a9e79e66697052bd71b927682d8fe2`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/5124-make.npz` sha256 `bbd7ac595b25a1b2dbf68547d9bff238bbf4f5df7ca5e6a6e6f54adae23f183f`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/5312-wait.npz` sha256 `245d3535ce924f739ca806a54b4d73424c37f5bf937bd85b4d6640d3cdb25bc2`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/5314-walk.npz` sha256 `4009bf91b6354310bc839e8d067a90cd5864222185a00d9c411449fd6b27a838`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/5322-work.npz` sha256 `5edaa37b994ab3932a7325317b95cf6c8a60a06c810b6883a7c2f8956d3168a5`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/8046-start.npz` sha256 `a8cedb1e6841f4dbca61de4153645d932376a5630bacc5827f04b640b3116edb`
- `data/landmarks/aug_arm/sym3/psl_dictionary/72-verbs/8102-see.npz` sha256 `a067849a53e671382d6fd5da7699eef26b7fdd45b7bbf15878bc1c68806f36ad`
- `data/landmarks/hassan/9cS3RpxvRRY_02.npz` sha256 `459e3f83e2dcb348190f98ce7c9250801c873496ac05bcfdde60e75d4ad5185c`
- `data/landmarks/hassan/9cS3RpxvRRY_05.npz` sha256 `f63c29fa662badf235f726e9aada65ba53663b7746708615e0ab3090c6528abe`
- `data/landmarks/hassan/9cS3RpxvRRY_06.npz` sha256 `f685fb08defa96e06940a44c71b659c4306444852d5491c1b105eec401392ed3`
- `data/landmarks/hassan/9cS3RpxvRRY_07.npz` sha256 `b4e90cde1ce2c658ff082fc02bdcddc5573b8d474b806f90d2fa99ab70b17072`
- `data/landmarks/hassan/9cS3RpxvRRY_08.npz` sha256 `a7b980af249822bffa85351daaec8daae023022bf6f89814e6816730598c7aea`
- `data/landmarks/hassan/9cS3RpxvRRY_09.npz` sha256 `cc390e727c7661d8473608017a0006b4607c13e7a0dae7ee9ce64c4298f26f2c`
- `data/landmarks/hassan/9cS3RpxvRRY_10.npz` sha256 `b5679d7084dd307ab158cbe8ad59983b94b109adbc022b4252b3986e6d57d832`
- `data/landmarks/hassan/9cS3RpxvRRY_11.npz` sha256 `d435f213fca6ca1a730d55c41b106a1ec5f5ed9b78967c94f1102b2812be17d4`
- `data/landmarks/hassan/F-VUhO8c7Qo_05.npz` sha256 `dee4e7af5097e259dbbc3e44880536d5d1975cde0122b94f36b74b2f84305e44`
- `data/landmarks/hassan/HSkpYka6Jfo_01.npz` sha256 `46de4a8ae85af8a4c968388e7761e3901644fbee8df3241096a12da7c6acdf38`
- `data/landmarks/hassan/NkrBTZl0vG8_01.npz` sha256 `c948ba46ceeac0c4e73bd39309cb435b7cc21713f58591c429920ed02e29fb99`
- `data/landmarks/hassan/NkrBTZl0vG8_03.npz` sha256 `e147a3e4e0f29d59293d9e2d95316fdd8c74862b091292fb3484173466c7c012`
- `data/landmarks/hassan/NkrBTZl0vG8_04.npz` sha256 `103ae4e94237b93e22b503e248f54c37ba35e573764218c21ca90eb4cca1bf95`
- `data/landmarks/hassan/NkrBTZl0vG8_14.npz` sha256 `9d4990e29ccb0d21d2c78edacdc8b40f5ee227845db99eebaaebf8220ef8b7fe`
- `data/landmarks/hassan/NkrBTZl0vG8_15.npz` sha256 `ceb6a5d6c0e9c9f28c45529c68b12e6a87b28bbc7e27d7b6a3e993238e1cd6ef`
- `data/landmarks/hassan/NkrBTZl0vG8_16.npz` sha256 `4ad61da07b94a5b0d68a927c0f5db293096b2c800a9d6011c26307430dae697c`
- `data/landmarks/hassan/NkrBTZl0vG8_17.npz` sha256 `a235de0c7245ad5b2cdd194e77957f02f2b16124b5f218fa76ad1f1645f328af`
- `data/landmarks/hassan/YyUS7Aw9aiA_04.npz` sha256 `0b88764c084e323a42832019eadd2714b59c562837968b2d052ca8d5f1c5b14a`
- `data/landmarks/hassan/YyUS7Aw9aiA_07.npz` sha256 `d48a6f8f767a33b03887aaa1dafab7d38417a91d46a917d92bf8f49ac0d0e141`
- `data/landmarks/hassan/YyUS7Aw9aiA_09.npz` sha256 `366380c183f5ad94015fb03d97f74c10503125415826318a7fb09b1474f1be67`
- `data/landmarks/hassan/YyUS7Aw9aiA_10.npz` sha256 `b2dbcd96a5087c9dff8e5eb9ed0941dd865b34ccd00cac0c39aeda465881c2b5`
- `data/landmarks/hassan/YyUS7Aw9aiA_20.npz` sha256 `bcbfa462e05293a4be65db83ed45573ff7bf0a2e91cb2240c94d8fb1fec6f6d6`
- `data/landmarks/hassan/ZSrNnUIB6jQ_01.npz` sha256 `af3ee3553e29866bbe3ca24bf8e244f07d9208cb902c603deb07cf8c7c6f31fa`
- `data/landmarks/hassan/ZSrNnUIB6jQ_02.npz` sha256 `0b07aeaa951d22b183225615a7e25360189d8d9182862dedb3eb6f68b65a22c8`
- `data/landmarks/hassan/ZSrNnUIB6jQ_04.npz` sha256 `62f7064591f2b5f22c8db377854db17ae14d50c2dfb8fb0b78d9af657b27df5a`
- `data/landmarks/hassan/ZSrNnUIB6jQ_06.npz` sha256 `30c7cb09935cc0f1fe5484cd2ec11bf78ba4130403e9dd89e10929ac48403f54`
- `data/landmarks/hassan/ZSrNnUIB6jQ_08.npz` sha256 `803c1ffa6193b8ec050f5e054e51fa19300d7fd35d466648723b72125c33b0ee`
- `data/landmarks/hassan/ZSrNnUIB6jQ_09.npz` sha256 `6931b7cc7c89314d96dafe5844764cbd22d3f217732b04b4f1961d0c78f948c7`
- `data/landmarks/hassan/ZSrNnUIB6jQ_10.npz` sha256 `aab1ebb18622612f88a0a7a6308526a225db08658b13288e0fa97da150828082`
- `data/landmarks/hassan/ZSrNnUIB6jQ_11.npz` sha256 `733033df3576d646c3e2ec71851967f4249adae4cbb81ee090d0a0e745240c04`
- `data/landmarks/hassan/ahwB77lchB0_04.npz` sha256 `ad2967694ae689cc77005bbb5606422a0527bd3987c98a995f5da0c4f020e098`
- `data/landmarks/hassan/ahwB77lchB0_06.npz` sha256 `399ecddaffda61cc19f05a4cf1d7bd82c52f4abfd1083e8ecbbbcf24420353a7`
- `data/landmarks/hassan/ahwB77lchB0_15.npz` sha256 `c806cd4a526358dd080ea3457b398713acb0bf609c59652fdb870c04080300e4`
- `data/landmarks/hassan/ahwB77lchB0_16.npz` sha256 `d63a35b8d53c9dadeb89730be0c72d5ffabec7b3b21ae977fea82e7edbb36e5f`
- `data/landmarks/hassan/ahwB77lchB0_17.npz` sha256 `0cdcd8ceab73949bfae93f05732186827b865d85626fc0bdac9ec8aa9d4c6f04`
- `data/landmarks/hassan/ahwB77lchB0_18.npz` sha256 `7cdc618e7a524fd07b5a36bdf7df9316ddbfba6454b397c39cbf9cd136ef6583`
- `data/landmarks/hassan/ft7M3_zfuDk_02.npz` sha256 `d77dc4f9f699f212dd44964f3afa1346ac48a827c4025efc7f2be37f00eebf7d`
- `data/landmarks/hassan/p7tkjqLvSds_01.npz` sha256 `942c61569a0e13ba616c3d278f698a03a2db3260d187e787107efb3e239110ff`
- `data/landmarks/hassan/p7tkjqLvSds_06.npz` sha256 `0519752865193d9d997ab4e0a187ab2099883f7b42f4a221d12a4183fcc26b1a`
- `data/landmarks/hassan/p7tkjqLvSds_09.npz` sha256 `8e112d22f540391325c63cbb260b0c1b9367cd5bad14c0a51688ae2b3477ee17`
- `data/landmarks/hassan/u5rmVpqgzDs_11.npz` sha256 `a7d9950f1ead33b8a60f39b69644d1af9fc735fd31fc286be8570f521bb878b8`
- `data/landmarks/hfad/pk-hfad-1_1.npz` sha256 `29d1868812293a9fee32eb620a9d663ecbbc6868b52b927dbe058170d92e4608`
- `data/landmarks/hfad/pk-hfad-1_10.npz` sha256 `f4b0f9d8cc94c859fb42179de0577988083fa01b2f835be681a52c11429f4bd3`
- `data/landmarks/hfad/pk-hfad-1_4.npz` sha256 `d591e90425019dec21f5391c5c654454d8efe7ae5ddf2d9c7432fff19d1e1c55`
- `data/landmarks/hfad/pk-hfad-1_5.npz` sha256 `6b4290269984c8899bfaadf45df9ac8311a4c4ce5b37beeaeaf3b867e2c4b4a9`
- `data/landmarks/hfad/pk-hfad-1_6.npz` sha256 `9e84de975464b17c59d9d4be4a73b88229e865eb7419d9b1b2545143d50bf8a6`
- `data/landmarks/hfad/pk-hfad-1_7.npz` sha256 `41703000a83199b42b0d61db75765dc2ff93e8c78f168edab46858a5da456acd`
- `data/landmarks/hfad/pk-hfad-1_8.npz` sha256 `f2d07d4353b70935026a4342eaa4a85c2c6d58150be409bbc673b4895c9745f1`
- `data/landmarks/hfad/pk-hfad-1_9.npz` sha256 `17a8f4500ead2f861142ace47663d1cac5c46be27ca2fca317e79ccb0d811907`
- `data/landmarks/hfad/pk-hfad-1_aaein.npz` sha256 `ae368ad388db06eb787ed1d3457ac54e0e9f5425b7d042648d5d504413c499a1`
- `data/landmarks/hfad/pk-hfad-1_aap.npz` sha256 `9f29890894175ef1a9bdffc3f0fc48113b986763c3f42ebeb306fd1f89a97eed`
- `data/landmarks/hfad/pk-hfad-1_ab.npz` sha256 `9f6ba5d97ddd1ed15915c8b3421db6cfcd22e392c8d31cab9509fb829d7dcda2`
- `data/landmarks/hfad/pk-hfad-1_airplane.npz` sha256 `69a3f96d80903f35f49d869cd1354e1c0f040b9183917e3e0f982e6b939d1bd9`
- `data/landmarks/hfad/pk-hfad-1_all.npz` sha256 `90871fe24b501c0b93ba9c36fd0584d869dbed406b45c96fca66371abacbc306`
- `data/landmarks/hfad/pk-hfad-1_beautiful.npz` sha256 `bd94d2abc433bce8165a8b566ba7032de8ada576edbcbde2a78e9024e4bd55b2`
- `data/landmarks/hfad/pk-hfad-1_black.npz` sha256 `6823c3d0c44faab88fff8cc386b0afc5206b8790781ef7c85bbc62b8bc5138a9`
- `data/landmarks/hfad/pk-hfad-1_blue.npz` sha256 `fc5bc0f293ca228ad56bf266c436f64923bd0b61338c7847724b322e3c48cda2`
- `data/landmarks/hfad/pk-hfad-1_book.npz` sha256 `f48bef397b5a38f5d10750d200b0bb79fa5c4d4f65cde3dd6dcd31249225d7ec`
- `data/landmarks/hfad/pk-hfad-1_boy.npz` sha256 `5c40bce6a4ddf7aac315dccc701c644675e1e0f509b7221f65af62862dd4fae5`
- `data/landmarks/hfad/pk-hfad-1_brother.npz` sha256 `e84c12463f8a1863713b45ecce94db43cc6e47ba9795de600e3b4d1e67689c76`
- `data/landmarks/hfad/pk-hfad-1_brown.npz` sha256 `6d706f402655d2165ea7950580160fa402f1b9fdd6b145d88657d6207846669f`
- `data/landmarks/hfad/pk-hfad-1_busy.npz` sha256 `05b145bc79adc827a6a3d7c060ad6c540f01587f4db9995865e6f416051f1f35`
- `data/landmarks/hfad/pk-hfad-1_calculator.npz` sha256 `8fcad67a6cbed0c3673c5484e31f64df84a5af58d24633b4fb4bb1191cfb000a`
- `data/landmarks/hfad/pk-hfad-1_cartoon.npz` sha256 `f00c2ec807b33f36e8f16d745b0683118e14eef350709f9690ea6aa5e353f358`
- `data/landmarks/hfad/pk-hfad-1_classroom.npz` sha256 `2e5acea81f6198713cd412afb54b1b0c5a604de75f4bd15f6f7bb6ab5d0fd470`
- `data/landmarks/hfad/pk-hfad-1_cow.npz` sha256 `dff2fb83b582ec8eaebb338897836fc92891941e5f959230e64df7f0ece95a3e`
- `data/landmarks/hfad/pk-hfad-1_crow.npz` sha256 `675437e6ca46103820d6ed2c93b796a779c1eac42a6b44d7da7d277f40f1c8db`
- `data/landmarks/hfad/pk-hfad-1_daughter.npz` sha256 `45c45c430077d2782efcc8353dfa204105d5eacd065d9a7562b1482bd9ae7f20`
- `data/landmarks/hfad/pk-hfad-1_day.npz` sha256 `f96c6bc7b562bc050f35042c7e32c9f21a08160b5d8b710b1b44e34af0388315`
- `data/landmarks/hfad/pk-hfad-1_dekhein.npz` sha256 `513f7fd6f66535a7d470edf124ac6de43840a6a19436e0bf0a5afbfd4f31298a`
- `data/landmarks/hfad/pk-hfad-1_desk.npz` sha256 `2d4a83e723a255d412d5db8ad18e17bd4c814c5bcbbc7cad5847ad9e14d6d3b9`
- `data/landmarks/hfad/pk-hfad-1_difficult.npz` sha256 `60a3ce66f1464891e278aa745a3c7fb0c5ec7382a4c27b0815b60b069fcdc166`
- `data/landmarks/hfad/pk-hfad-1_doctor(physician).npz` sha256 `2dc0bbd99112f0ee1f434c84563a741cc1b80ddf1a02d6bb0940f4af9f76242e`
- `data/landmarks/hfad/pk-hfad-1_dog.npz` sha256 `9431b34ca605200cd37bc930fdbda5c709ebe46028dc85cf5ce5e460a6c56509`
- `data/landmarks/hfad/pk-hfad-1_easy.npz` sha256 `5019a4b8502fcbee64602497622374634518722a6270e87169edffcdea31ee81`
- `data/landmarks/hfad/pk-hfad-1_elephant.npz` sha256 `04ee18aa6401f3e5ced8664cde94e111622f6ae0eea677eefc5c3fdfd55d1b31`
- `data/landmarks/hfad/pk-hfad-1_english(language).npz` sha256 `31b4514b75faecbd63321434804b73ea836503649954d8793441c7ee007dd3be`
- `data/landmarks/hfad/pk-hfad-1_evening.npz` sha256 `e4bea080ae2f41e67a83553c80bf5951647d141a9a4f6922868a22cf5b0f9071`
- `data/landmarks/hfad/pk-hfad-1_examination.npz` sha256 `d33bb4d744aeff1298cadc73708dbbd1cb8d7c108bd2f347ef7fabb037978707`
- `data/landmarks/hfad/pk-hfad-1_fail.npz` sha256 `4ef16baa27d51489661df8152eca794ca663e0b647458e4482f555afba1548c1`
- `data/landmarks/hfad/pk-hfad-1_first.npz` sha256 `a327390aa6e0bb870298f5ff7aa87cf43b11fe3f8ad7b61970a12877141f72aa`
- `data/landmarks/hfad/pk-hfad-1_friday.npz` sha256 `7610059e927242cb552a636494ade67311368b6212b41b07b5f019d927ba6e0f`
- `data/landmarks/hfad/pk-hfad-1_garden.npz` sha256 `464a0bf8dff21bd4ea95be3184b8d65bfdf5a92bcb15b2a060382468faa34748`
- `data/landmarks/hfad/pk-hfad-1_girl.npz` sha256 `28abe1eed9b22129866846d55af6681825af365e09fde58d4c689e1b3074f424`
- `data/landmarks/hfad/pk-hfad-1_give.npz` sha256 `afac19697232890d7343fdceb0df4a6ad393c7f16a8c77014961db68a40ce522`
- `data/landmarks/hfad/pk-hfad-1_good.npz` sha256 `25e7a1b89640d0b334b8f19a80f49814c43ab548c6acc5a0bc4f668d84c9ed7e`
- `data/landmarks/hfad/pk-hfad-1_grey.npz` sha256 `60a1b355fb1335d020aea704cf83f5bb291d373836cdc14b0ebe866ba8886fd0`
- `data/landmarks/hfad/pk-hfad-1_help.npz` sha256 `0b93c162b124a3f6206b3ac495d5acf7b34893ce773ba0c616da1e2e23b234cf`
- `data/landmarks/hfad/pk-hfad-1_here.npz` sha256 `7501fdfd4badb4c3e80c818865ebd4a4937fa2eacd6450ae819ca7a516fa265f`
- `data/landmarks/hfad/pk-hfad-1_hmara.npz` sha256 `6197d2f4a47492a1cd15e00943cba0683e2489f05a3dba82204cecbb45c02ef8`
- `data/landmarks/hfad/pk-hfad-1_house.npz` sha256 `bc1148a718962126b45374b9ebbd54be333ab35571eac444eb02b484b5341c23`
- `data/landmarks/hfad/pk-hfad-1_husband.npz` sha256 `a91ccf75c437d7a4371f08ecc66a86140fed8c50058cfb2b548fa47721c3fdab`
- `data/landmarks/hfad/pk-hfad-1_jaein.npz` sha256 `1629de1ef3c8decabe283bd5eabe8b7dddb9397c9d192694081f62490ab60f58`
- `data/landmarks/hfad/pk-hfad-1_kesa.npz` sha256 `d1a0f4c70b14f267474fc3929e5490c6f86f4803c888270095271a5b670dcede`
- `data/landmarks/hfad/pk-hfad-1_krein.npz` sha256 `fa38a5000322f2975fe415da017cb8572253f4280cfa3f5f3cb57d704b8b9006`
- `data/landmarks/hfad/pk-hfad-1_library.npz` sha256 `40ee061d460475a117d3a1d1738c085d67ec993c3e4e61b5a5eecc87bf92eaa6`
- `data/landmarks/hfad/pk-hfad-1_make.npz` sha256 `b69ec8dd7509889fead8f35b432f3922fef5aee37c698b78cf165e573c49131f`
- `data/landmarks/hfad/pk-hfad-1_mera.npz` sha256 `5820d4ab76bde9f06c5e34ef66174b1048b22bebd3c7266c3f8709f217063937`
- `data/landmarks/hfad/pk-hfad-1_minute(unit-of-time).npz` sha256 `f46a25a29dd7b6e10d58ba968fab848b5478c16ee7858f79682d3c12c5328f3e`
- `data/landmarks/hfad/pk-hfad-1_month.npz` sha256 `93b89a3ca758732164f66888516b0bb11b01f032e22a41c60e44501c053cfa27`
- `data/landmarks/hfad/pk-hfad-1_morning.npz` sha256 `1e1b5d481d2e222796373ea4130c5524434087d4ac9e3c4d661330ddf08d1047`
- `data/landmarks/hfad/pk-hfad-1_mother.npz` sha256 `2fc0e5bbcb9b4319d77f40d04fdf94823fc304e9c9ebed91a555c0128176ab0b`
- `data/landmarks/hfad/pk-hfad-1_name.npz` sha256 `d98c46404852e7e4a7228b966a41af7eaa505def77803eeab5f9370f21832926`
- `data/landmarks/hfad/pk-hfad-1_new.npz` sha256 `8a10e0ff8ff69f2319f3d28a75dcc2f47d62753abf0f6e7848cb3a277cebe9f5`
- `data/landmarks/hfad/pk-hfad-1_night.npz` sha256 `ee47647409a0509aec15d371efd7f3c45474a6a7700e5a4da462455b883ed15f`
- `data/landmarks/hfad/pk-hfad-1_notebook.npz` sha256 `fc703385ad40ad9361059c846748cc1e5849a5e7b812f401485950c1627e8118`
- `data/landmarks/hfad/pk-hfad-1_peacock.npz` sha256 `2999426f9ef8f6bcb75eb31f5e0ffc8a83435bca73e33cc0fae64ee4b2b19ec1`
- `data/landmarks/hfad/pk-hfad-1_pen.npz` sha256 `6ed8556cf3385a61b93a0b290add4bea3339bf7c5ecbe4c9d61b77f37a2bae8f`
- `data/landmarks/hfad/pk-hfad-1_pencil.npz` sha256 `85979d4dd7cf360e1b00cf6a1482fcb9e1bfa7b2e02654e7432e9526abf336e0`
- `data/landmarks/hfad/pk-hfad-1_people.npz` sha256 `0b432caafe55a55d627fa6d83ad5fa40822a43c1014d895c9acceb08b544b957`
- `data/landmarks/hfad/pk-hfad-1_pink.npz` sha256 `f8b7fba989fc0fd6760f26a7bfa0f994eba6f33fe09ac6524315489b6b4a569f`
- `data/landmarks/hfad/pk-hfad-1_principal.npz` sha256 `60ea6806f94f9840519f07b1b1d36bb343e88f98428417a055be61986a43bfda`
- `data/landmarks/hfad/pk-hfad-1_red.npz` sha256 `1adf8d67f2460c302447c2f554fc9c354860297b651d078d9992734903e77fe8`
- `data/landmarks/hfad/pk-hfad-1_school.npz` sha256 `5aedac3bc99a233ffa7f3a9829ff294f1571d3be272664b823674f350b97d513`
- `data/landmarks/hfad/pk-hfad-1_science.npz` sha256 `12f01b8530464e7f16d10563fb2c5284dc5ddea075206adf1b6c3c6be9349b44`
- `data/landmarks/hfad/pk-hfad-1_sharpener.npz` sha256 `3c4124fc645b07f5426096f60a81b52963d5ed6f9c26fbcbbce68170c699517b`
- `data/landmarks/hfad/pk-hfad-1_sister.npz` sha256 `9bb4754073a63b7f393803637af506e08ba722c56cc142aff5bca1faa0ef89fd`
- `data/landmarks/hfad/pk-hfad-1_son.npz` sha256 `3abad083d8a5850b0911eb2d4acb094760d6c71b1a4a341c1673bdb4afb8ed53`
- `data/landmarks/hfad/pk-hfad-1_start.npz` sha256 `ad96175febfd25ca71ad528e8c746e05af9ac199ea7c08b44099a99de262c894`
- `data/landmarks/hfad/pk-hfad-1_student.npz` sha256 `e7626f2f3f37bf1da2862838301ae4d90df5242c1a9cf4b14051c735ac2d1f7d`
- `data/landmarks/hfad/pk-hfad-1_teacher.npz` sha256 `5608af4ba272fec0bc711b10618e32eb5505f96034736799cebd41a7abfd9c8e`
- `data/landmarks/hfad/pk-hfad-1_timetable.npz` sha256 `1cff978f75daba02e52504ec551a35c450822bb35c4776b6b8ac1a0d434efd69`
- `data/landmarks/hfad/pk-hfad-1_today.npz` sha256 `9469b4d0d72a3082aa4def8df353ba75e53285b433614258777e3f75282312f4`
- `data/landmarks/hfad/pk-hfad-1_tomorrow.npz` sha256 `8b2b3f99aa8d09f5d605429ce318ad342b3b19ab2686a260aec6608e16e396be`
- `data/landmarks/hfad/pk-hfad-1_true.npz` sha256 `7fa75135606b4670998cb5e979b097fe163e35357ffcaf00a6e4bd0541e30a0c`
- `data/landmarks/hfad/pk-hfad-1_university.npz` sha256 `a59bee5d2e4a686e4b8cee581ff4aefb2697da9bee60c6bca000f4741f3cb766`
- `data/landmarks/hfad/pk-hfad-1_urdu.npz` sha256 `e11754590716fcc5546e7851b8921006134c398acb4d0e4756097da484aabe35`
- `data/landmarks/hfad/pk-hfad-1_wait.npz` sha256 `b60ea86fc297991339038002a4ad206253e9dec22d6fc912aefc899570bcb4dd`
- `data/landmarks/hfad/pk-hfad-1_walk.npz` sha256 `813170b42a830d41d639c347167567e3cca2de3a9771a409ae0c07ac195bd60d`
- `data/landmarks/hfad/pk-hfad-1_we.npz` sha256 `2875f9ff7f22c9971961c912d748cf1e4e3e6f8b410d4d48c71c1c92c7bf2a17`
- `data/landmarks/hfad/pk-hfad-1_week.npz` sha256 `85f125345096d9d1ceff4db3421f7d9fadbc8b3e4dba10d723d7764b75d520bc`
- `data/landmarks/hfad/pk-hfad-1_welcome(reception).npz` sha256 `c7ba93a89dc6481e1d3eae9aae09ff9119e508bd53c0cc5cb55130b03cda5fb5`
- `data/landmarks/hfad/pk-hfad-1_what.npz` sha256 `f9c00c51746dc4d19f32c827702d84bdc13277b9e2f3adb26d0a4d8740b86ebf`
- `data/landmarks/hfad/pk-hfad-1_when.npz` sha256 `6b9e92668cc203b99725bbd2ba8b5743fc358c866c0d4e2974f0972273485744`
- `data/landmarks/hfad/pk-hfad-1_white.npz` sha256 `d23f3000ee37191521782d111c2eb8b9dab918121ef2095a0a344744f06f6e69`
- `data/landmarks/hfad/pk-hfad-1_who.npz` sha256 `4c22025cda6e8a36791dadcc9397c8a18916a32cb3702cac0cfed051e139aee6`
- `data/landmarks/hfad/pk-hfad-1_wife.npz` sha256 `958b9b9142ccf9eab889ee1ee81fb8758d7275daf536603900522a5b9b72b08b`
- `data/landmarks/hfad/pk-hfad-1_work.npz` sha256 `e7f516e01d45c885ce7779f4ef20877d988e3da0232fd8e3f9b974cac0fcebfa`
- `data/landmarks/hfad/pk-hfad-1_wrong.npz` sha256 `a8ec36c530f12eb9c1c8689013c3e97a0f09484176876fe154a750b39aece163`
- `data/landmarks/hfad/pk-hfad-1_year.npz` sha256 `d606880c096fda853e78f4e04b96128d136d224a77792e7733079bad056b3c59`
- `data/landmarks/hfad/pk-hfad-1_yellow.npz` sha256 `cb4515e5324e6ede656995b6a8c09cc4e3745d444036650ac93b8fea1b7dd3c8`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_1.npz` sha256 `cde1384af175d4b25609dd1614865bbfc6506c504608c03e36f9c03dd80ccd35`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_10.npz` sha256 `4e7873eaa9cb57de84ff12fa1ccbb5ef17cb803a947704025731679b3cdbe028`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_4.npz` sha256 `02d991f6ccdc81680bd6235dce951b11597de226310841e9aaa0e4bf5593a839`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_5.npz` sha256 `dbc5ad9c822646624f3bce951da09d3c160ee408a664daea9b984622a217773b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_6.npz` sha256 `6041701ec9f5fd829b7bd99e8d2b4c4dffdd4d1ad4107c7966b00d8f830fc9ee`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_7.npz` sha256 `017a647a6305549459a05d71ced45e59b18e05a4f34acb3d535a7ccdf479a694`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_8.npz` sha256 `43ad0cd2aec7202c67f9e9c531d72ecfafa4bacbbf7e01b36ce39bacbe8fbe7d`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_9.npz` sha256 `80c52331d32ce8efeed5f191c0fad4630f9b07000fe842e9323059543af77d66`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_aaein.npz` sha256 `71d1910f3545b9e7933a4eab6418421e00f7a5bbccacc1e8320838737eee8d67`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_aap.npz` sha256 `b2810396b5925624342cd581bde6a17bc17ff13f83571f326c9e2a7eb59440b5`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_ab.npz` sha256 `a51d99ebbd1e3513429961431e4ef92d8fac59d9f5bfe4a0dc67c1aed35dc9c8`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_airplane.npz` sha256 `51dd84a8ef14fd6fd69bf282cbf5b3bdf8ef3fb89464dc9b5cb6efd66bc8ebd1`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_all.npz` sha256 `c7106389b30615b539327bc343e0daf8efa30d3d81a196c53509f162d4cfc4ed`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_beautiful.npz` sha256 `be9524ad7bdf2fba5713aaa5ef8bf15dcdab9823291496030f8b0c6040dcb3fe`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_black.npz` sha256 `f4f9988b31d4f0782b1357ddb4bed7f36dfd1437efd93abb795510a2da31c18c`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_blue.npz` sha256 `aa18e1a13fb6c46c586d138bd3dfd8f9953c9b78f7a076d5822a9421cebcbaa5`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_book.npz` sha256 `9c8e932f84a2010904dd8cdb4fefdaee69da25d04306ef579bad539516633461`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_boy.npz` sha256 `70247785f4873a599a013ca79e79eeec47ced8d982586347c283efa2870278a2`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_brother.npz` sha256 `2585a325436c3a0833f145fb023379b5f20ba18b66fdfa22c5e20a93e741c65b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_brown.npz` sha256 `20f7762de966ab3b8bec20fadf31972d245879e4c497ebca1894e4f0a896243f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_busy.npz` sha256 `bfe547dd5723572259915276e907a71be077491fcce52a7751ff70fca67e5c79`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_calculator.npz` sha256 `51abb72b783f2561e0a2179bc432a82cd0f830fdf159ded230b1bd4048bf41a4`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_cartoon.npz` sha256 `be50cfa76fb728d288d74f804b2de6f0a99ea756134ab7e1fc15cd9e453cab5e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_classroom.npz` sha256 `6cdb584dccf75cc1c84d7f08195365cd1f59f886e5e9efffa9b0ccd4b6d54ce9`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_cow.npz` sha256 `a1a54d0af798917e6c33ff2359733b1bc088261a03d6c6a73f46e09cbe4e67d1`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_crow.npz` sha256 `4e233ec2be7f6a9dbe27d668bc629e9c58f4e477620dc6e7674bcfe22578217d`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_daughter.npz` sha256 `9e44b06ab629f2c9061ee99490fe49d7dee025280dd882438a4b9887c110e667`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_day.npz` sha256 `c55f39ad43b507431bd48c3116765abeb719e7dc92090db02de45c97cd112bb3`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_dekhein.npz` sha256 `78a8651f9ef3e81e35a4025bb4dcd0195a371f578a963d8d18b919cc4afbb6b5`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_desk.npz` sha256 `c3d3e947349d612d68174fda1ea1a5f9ce00b2776a78d6683aaa13acf9770af0`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_difficult.npz` sha256 `5b24c2afd674dd77641c960a2e036ee5f8907c896d57abe80fc31906e6df44f4`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_doctor(physician).npz` sha256 `9981a841a2d2d936f685df73aad53952b317208b96b8101b1443ace159178525`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_dog.npz` sha256 `fb0f3d92f797911067a8de1b882644ee09cfe7441e2073238818ac3db1ec7cbb`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_easy.npz` sha256 `19937e435eab70e4d090de39c07a2d008755143f0c30c8c3719ea071f9327ca3`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_elephant.npz` sha256 `73c497cda1b6fa6efaca0c77485a91489fe67c09694ae824a654c253fd099533`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_english(language).npz` sha256 `a940ab798f2ccc432b8f4894c5a61066d8ca219c1cb6eb0ffe0eddfa13870ed8`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_evening.npz` sha256 `5027b14fd2f7fe7fae2335accc71682984826daad231c8da298322edf2f2f922`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_examination.npz` sha256 `bd6ed4b3a85660155a8ba9621ebd27428eff105c3bdc1874ccf3eac3beafc703`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_fail.npz` sha256 `ceac21fbde6e75fca0efc5bc1ddfa9281366105ac0dc16ebca101c332885c077`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_first.npz` sha256 `97c1e0fa1fb0795779e3559f74a749bb9b96bd745daae50ce7e87d71fd140c2e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_friday.npz` sha256 `db7d0ac37f54fd5b6c72f1c2081c4dc5507e96fb6fb6c02e7c7a440ef04ca006`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_garden.npz` sha256 `6ce12221df98c17939867f6596f527461e114b9b92078cdcde349eacfe044786`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_girl.npz` sha256 `0f66d5e4df58a9f2c776da0d1391267b05c04f03509e17994d288baf8574a2d7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_give.npz` sha256 `54741605de38b4e6d5d580140be5e64bb62abb95ea9aeae034fd3ee892a4c258`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_good.npz` sha256 `e0e42ddf3a891797b3ca16af5483cc9b004deb2d34764edc3dd543e80d0228cc`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_grey.npz` sha256 `d450312406438ac00e71f83fdb65500f998f921e1c14216af57cc540c27867a8`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_help.npz` sha256 `443a2358c248c9a5cb55241bda584fec954fde8ae5b6eda4665fe5d855f4a67a`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_here.npz` sha256 `d89d7f6968943ad7625c8c2f4e75f7f05757cc4189757b6f9a31190b522bb315`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_hmara.npz` sha256 `7e194591520e0d8303f9aba83a41207099eb57cfdf8febc1ecf153686a538b62`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_house.npz` sha256 `bbb83c270c9326f6ebba9ad01fb45d0ffb1611c6868a361eaff1fe5af697115e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_husband.npz` sha256 `92e03e4e7efe04183a270928924902ed35e8ad379a6566be38f476dbf504cab7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_jaein.npz` sha256 `5d799a887aadf1e4457f80696e0da8cb62650b4f1e1236230d82ce2b2403411b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_kesa.npz` sha256 `88c7c008db8050e1d33254b87ccf57acc586b8946f17e1a01d7186a94f799f22`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_krein.npz` sha256 `629f94527b08a70d2be4d6e7ec683d697e96b0bae4c69a3c0500184ec9f87e3e`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_library.npz` sha256 `bb2f0f9e790af7d11c7e3cfc260dfb3342ab938546d9346184924f0d4ea9ce49`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_make.npz` sha256 `65b96047a25d4d7d5f9b39bbf3ef895d2b58edfa263025604a5819e356628a54`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_mera.npz` sha256 `534997f60c2bbf874e5b110d1f451f8ec89a5b68ad5d16905ba908439489d096`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_minute(unit-of-time).npz` sha256 `cd130b41cc385f806d85aa92fa5609a3d0b9898e26e05e5e895bd855043674ac`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_month.npz` sha256 `1bf16be7a10b114355d8a85e2aac53a27ac4579ba0285f08e9a2874aacfafe13`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_morning.npz` sha256 `968176d2ed8b860ac9a630eb97b480a53acb00e789fce46d2e8f3360471fe057`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_mother.npz` sha256 `c3c315e89acbf9703aae3edc6a2674ecda3d60065ed18abac19f9738095827b4`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_name.npz` sha256 `e5112ac1632d8dc62eff3b276efac2f6ddbb31b2b17149e63ba0baca0644c871`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_new.npz` sha256 `a397e6935d3dd0ae45f81170788d682555c81eebee694e0130a3932e7aa3eddc`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_night.npz` sha256 `a6113d61407cc2543b0d207a09a61d85019ea615446d268cf7ee38f3d7cd2375`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_notebook.npz` sha256 `532546cc5347c99aae8b209016f1262818699c29b2bfe2bdf6a6190a1baa0a65`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_peacock.npz` sha256 `1f5267c63eebbc489660b1b6aa5c5330d82b9b0f987540087fdb07b55b8f4919`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_pen.npz` sha256 `aa950d7142eac4e9cd4e0b884ac19b83fb830dffe64897b7a906fd25a8a606d5`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_pencil.npz` sha256 `2a5f015bd628c4d4e633eef2445dcfaa02c08611520cfd6554e6cd6bfea1b128`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_people.npz` sha256 `c71d1e9d75294df46198223ed68f4eef860b46ac10dcb031590dbe433b0c033d`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_pink.npz` sha256 `5b3181fbfdf136e89af4ff8ea0fedbc3613a9455ec91373318474cb2b42875c6`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_principal.npz` sha256 `c45e4a0677d6050b56be0547d0fc35e5d987b9ba4756623437be476653d79a91`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_red.npz` sha256 `66924532c04c671c520fd74be80d5705d4081eddec556ded25934eabbd694dc0`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_school.npz` sha256 `41b92ecf2190a81f9e70719f2c54e22dd2b99692131c891c952af6dd4e7e569c`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_science.npz` sha256 `73f9ba0d93203cb971a3df3949ce3b5c73c276223151108ee5b8efe2b9f3e4d9`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_sharpener.npz` sha256 `b2397b8db94b55284077ee5fee46461c0a138a54bb4f285ca0013b4b363f4fe9`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_sister.npz` sha256 `83d8e00d43f57a157d14b925bf3a70a7f3484de37ff5c6877e81fec60763c86b`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_son.npz` sha256 `409647c3612e30230eaf07cf6a94347001ce0129a271bf63753e02c5bb0cc6e6`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_start.npz` sha256 `217562916de90deccea5924fe11d33772b64c7f2b074ab8a4ccb1ae7342e76bb`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_student.npz` sha256 `6ced8a072d99e7ec940b16f25ed48b8e64c2c3267cb858abfdfb923e2834af90`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_teacher.npz` sha256 `c0324de98780f4d37b1153d3a74582d1f0b8607c6fcde99f4448b730af1045ac`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_timetable.npz` sha256 `eaf4904d2883a1579035ac16ae187f2c6eca50589a5cb38804cacfef7c97d11c`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_today.npz` sha256 `e852faa8174775478c41ebd6897151aa91cf45a1ff515758cf1d33470f571b58`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_tomorrow.npz` sha256 `a25af35b8a1687c40d822f36eec0618b6d08cbab728a4efe53ebbf556365c11f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_true.npz` sha256 `9f13de0a77e3f9c91d3cbf7d018a13daeb28287a4652ddfa3d7d1f0696a0af71`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_university.npz` sha256 `f9e071d7dfa5b9747ee27fb213e67f3a8acb590d3d4b10971fa1358c9045f4ce`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_urdu.npz` sha256 `0a905fa8f793ed86c79499797102264cdd1c06502af8b2abe807f817b479bed1`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_wait.npz` sha256 `271c22accc7aaebffbb832a8cefbf58e2824a6b05e096b3cd32d4c0dc5a7694f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_walk.npz` sha256 `5685d23fd3ddf52602b2951d4f9b61b4ab02552ae261651b1dcb885c5cf9b226`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_we.npz` sha256 `01bf45d3f33dcc298d3d9d99735d16b71561945c54012ef65ce9d390880f8a42`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_week.npz` sha256 `af0456963a57615dcc36b5c87c3eee0e3d6a60a804c6486576e6a58d732adfe0`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_welcome(reception).npz` sha256 `130db3bd6656c0b25a8b56fef2072502cff525e3f9122ac7e160d10f4c9fa543`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_what.npz` sha256 `f5006be07abd60ccc596cfeff82063b5c9aac9991a9927daf22a9c47f9beb942`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_when.npz` sha256 `605d46b8ca5d2c68749f596a3394912b30491ee870cd60987952b7ea269ce8cb`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_white.npz` sha256 `e82754d83dfec5400d9efec22298e8bf57e65f9338e019fd3deb857af9e4afd4`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_who.npz` sha256 `045b57f169b54ebd35666d3b0f656387ed48296724f08d898fa705906777d230`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_wife.npz` sha256 `ae4f9f09d1800f8f8652a750624bd1e210e2619b10d58a2e6c244a9260411800`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_work.npz` sha256 `0061796220ed2e9738deb37368ace45e874aef3ad4184a8390f2edf39dccef7f`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_wrong.npz` sha256 `8cbb46126647e26fab65ece2d71a2260cad1306c19f17333be8a6fed835080a7`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_year.npz` sha256 `81b22b2c2260bacb2ed3bb7056595c80e96e81b9d3480d45a54d7b5e90b469ba`
- `data/landmarks/hfad_rep/person205_front/pk-hfad-1_yellow.npz` sha256 `af60b2408a127dd89bcd6606d14f60699805b96627f9fe3f55e20bbbe0bbd55b`
- `data/landmarks/paksign/P1_S11_V1.npz` sha256 `e1139f10af82a9069c30f20e3f1550a30eda22b07ce6057c4dc17cc7f5e66658`
- `data/landmarks/paksign/P1_S11_V2.npz` sha256 `55fa44fa45d5ba4b8ceee448ed9c7e19cca73b331cea31917141e14b093272b6`
- `data/landmarks/paksign/P1_S11_V3.npz` sha256 `11b6e03ef40f280e0b528078e0849db591ce1813f285686db199c12cd698d5d2`
- `data/landmarks/paksign/P1_S11_V4.npz` sha256 `fca01c596532b96e407e55cd350bc9121b17b34c45294c9d0510426ae907589d`
- `data/landmarks/paksign/P1_S11_V5.npz` sha256 `0f514a2b097bcf3de096444e1f903edd0735e9ffd827e02fdc52b56f1bc56947`
- `data/landmarks/paksign/P1_S19_V1.npz` sha256 `d8a03b2af4fbf1cd7cec4c7af871296b2fa246c1c41e70038c0039e230382370`
- `data/landmarks/paksign/P1_S19_V2.npz` sha256 `9ba7034a3e2884c42dd233fb4635c633d9412338e6b0b75f165bcc6bed6d380e`
- `data/landmarks/paksign/P1_S19_V3.npz` sha256 `0fec54746d0fcda6067246f29ade348b5cce1212cdb9c1f09867d818289a1daf`
- `data/landmarks/paksign/P1_S19_V4.npz` sha256 `46f5c00dcb965800be24f8f07378c35cff2b29901b23ffccb51c9d14fe7020c7`
- `data/landmarks/paksign/P1_S19_V5.npz` sha256 `cc8f9ed762eca346ab008ffbb9210dbd30bd3ab52012cf90a67e25e6360ea2a1`
- `data/landmarks/paksign/P1_S23_V1.npz` sha256 `9d0b2e6d67c30af5141ab64cf3b6d02b01938851eac4fc4bf2eb9be17632baec`
- `data/landmarks/paksign/P1_S23_V2.npz` sha256 `0f09681657a27d9c2c4a3a391cb76a8b35c5c8a4eb36b754ea7fa46fe3ce8735`
- `data/landmarks/paksign/P1_S23_V3.npz` sha256 `d52b58bf8d31089a0ba8f1dc64f036b9efced868be2645990d1e20ea95436d09`
- `data/landmarks/paksign/P1_S23_V4.npz` sha256 `925541e74288a00f5848eba84008a4aae80e1f3b8caa9e956ee97b9f2042fddd`
- `data/landmarks/paksign/P1_S23_V5.npz` sha256 `bc894693694f88bc123241439c3451f9d843fb5ca069005f83897f3dd12149da`
- `data/landmarks/paksign/P1_S24_V1.npz` sha256 `72542c79668fa0aa2300e0913748d72d00a4181688a4ab775f19b8ecc62075f8`
- `data/landmarks/paksign/P1_S24_V2.npz` sha256 `a44c8edd82e0a8682a9d346d495493d20a474fdb47bd9ed0a06ffc0afa345c4e`
- `data/landmarks/paksign/P1_S24_V3.npz` sha256 `43cb0dda7c6f7327a734ab561ece22f7594d25caf84a2d64f9195c210157ceb1`
- `data/landmarks/paksign/P1_S24_V4.npz` sha256 `06bc686c56de7f92b4f866b78f9f840b3d011eb1749afdf7783ae6f1ce3a55d0`
- `data/landmarks/paksign/P1_S24_V5.npz` sha256 `5b7f21def9ad1e707465fc223f8ce61492888ae39d5c67c6fb39d4d57a061ccb`
- `data/landmarks/paksign/P1_S29_V1.npz` sha256 `2cd9c0d40f1c2a2c77cb1c6b74470d4620219f605cf74e3b3c4cdf39a535be01`
- `data/landmarks/paksign/P1_S29_V2.npz` sha256 `d28888bc214f953169246438160005e600bb9c3dfb1edd1aa87a17275b73158b`
- `data/landmarks/paksign/P1_S29_V3.npz` sha256 `b365533303cacab2be3002e0779b2c74cb66658b17af50b9ba39691ea6e729ff`
- `data/landmarks/paksign/P1_S29_V4.npz` sha256 `b9cc62bb1e8e0b891de89c187ba6c5165fb94df8b7bd2db4776d22b381a21e6e`
- `data/landmarks/paksign/P1_S29_V5.npz` sha256 `cef85f36a03d37006c1ea8358ad1c487f74f50c3fcfab57686feb40825624c68`
- `data/landmarks/paksign/P1_S37_V1.npz` sha256 `4ad39fee7decc9ad7e1c6113c105432d5cd4ecaf6c6339f30037907c2008af86`
- `data/landmarks/paksign/P1_S37_V2.npz` sha256 `1102a4b3defe51ff393ca5c809719d989e337423a80cdd866ab995a3c922c9cf`
- `data/landmarks/paksign/P1_S37_V3.npz` sha256 `059354bb6915fe4234c636be4ea8dae5409c6a5309d236fdd59e1e4ce2d2689f`
- `data/landmarks/paksign/P1_S37_V4.npz` sha256 `71975df447a5736c8164a7b61404849d88fc40b9af9395446d6d11faab0774cd`
- `data/landmarks/paksign/P1_S37_V5.npz` sha256 `9d284420620dc7a8d1cb5adbcc70498fb0aa9db5047eaed8d86b593379fb3a19`
- `data/landmarks/paksign/P1_S38_V1.npz` sha256 `629d99d3a48c10b0ff33931232c5e5d5f32bb599f3a702a6dac7f50b0d4a8e84`
- `data/landmarks/paksign/P1_S38_V2.npz` sha256 `d48944ffe8887957695766eabe84b02f1f968063276a918a3b3401c1208dca24`
- `data/landmarks/paksign/P1_S38_V3.npz` sha256 `394f88e5d55f43ab793ed974ebf0e74212962e9981c4e923e9b4214fe1f37df9`
- `data/landmarks/paksign/P1_S38_V4.npz` sha256 `84d16c1c1c735c716132ff8e094e5d6abc21350bb8d3e758e6a6df68838929b6`
- `data/landmarks/paksign/P1_S38_V5.npz` sha256 `9bdc333615b794422b5ec57b6c932cca9aa2b96309a92c1aaf9bdb3a23e14649`
- `data/landmarks/paksign/P1_S46_V1.npz` sha256 `d2944e73b2db8b5956adc0eaff2be52dd7bf165b9a79d2873b0e8febf69dc25d`
- `data/landmarks/paksign/P1_S46_V2.npz` sha256 `86ba0d9fd1366b595be3489c2a06febbf695778671afdfad154768bf356be8c3`
- `data/landmarks/paksign/P1_S46_V3.npz` sha256 `4b1af55143afc948bcadaee470ce00e3e5e1449d8d0faf826d8dc11c0d5cf468`
- `data/landmarks/paksign/P1_S46_V4.npz` sha256 `ac8c6d536a4ec39ff3e0ffd89c95977685976dc195601df48d10405b76187873`
- `data/landmarks/paksign/P1_S46_V5.npz` sha256 `89094dcb1f69d51433070f579e15efd939dc97af566e25465720071af66fc11f`
- `data/landmarks/paksign/P1_S49_V1.npz` sha256 `bdee6c5718a6ddcfda57652505fde77930099fd3bce26667ee14438953aca8af`
- `data/landmarks/paksign/P1_S49_V2.npz` sha256 `6fa049df982477326f253a91a0c5e23919922c154765c01aca126fdd02f76496`
- `data/landmarks/paksign/P1_S49_V3.npz` sha256 `cfcffdf05369b5f1d5b5446d91fc5ffb27319ddca9429006028f94ed03f3c39b`
- `data/landmarks/paksign/P1_S49_V4.npz` sha256 `0246feafefe9e6c233399a72a423b2ff67c3844925c26d5e02c14e39f559ab2e`
- `data/landmarks/paksign/P1_S49_V5.npz` sha256 `2bc1153c035c18e9ab85b5dce9f9cb92be5dde3762fd741909b73afa55c86f46`
- `data/landmarks/paksign/P1_S52_V1.npz` sha256 `f98808549d6c53d88bf8f93c331252d608f1b1282d4629d48b98cc1bd6373b83`
- `data/landmarks/paksign/P1_S52_V2.npz` sha256 `8449140bd0227ffb97785329df058e28a75cc96cc88f86424c6ae03b8410abdb`
- `data/landmarks/paksign/P1_S52_V3.npz` sha256 `68c393ad1cd146550f807ea4ef8cb7c429341e17ef5e2b053233b38f00c46837`
- `data/landmarks/paksign/P1_S52_V4.npz` sha256 `15e4d83ee388a9a1402778e1403ac9c0d093bfc5925e7eccaa409b2139d1ae0a`
- `data/landmarks/paksign/P1_S52_V5.npz` sha256 `e03d9e12b2bedc4459c5f03b51bd92f6958d84ca9cc555b4bba0342406649313`
- `data/landmarks/paksign/P1_S9_V1.npz` sha256 `077189a8e31b46cc3e82c69c67743ff0cc7f0816a0f2e84dd0b51c663cee303e`
- `data/landmarks/paksign/P1_S9_V2.npz` sha256 `1350173d0a599d8654d44b502e7c5dd3915a03969812a58135c0278fb15cdc93`
- `data/landmarks/paksign/P1_S9_V3.npz` sha256 `bf4102ab134301dcda47ec6fea231710a4fb121a4479379b29b4e7d5fb01779a`
- `data/landmarks/paksign/P1_S9_V4.npz` sha256 `5bb2ce26ceb85615383474e80c7060497daba79b3f75f608bcf967ceef196639`
- `data/landmarks/paksign/P1_S9_V5.npz` sha256 `804f3b35561237b5702d324f6e1a985d83c2ed6aaf515f3ed2e5e7955b571c95`
- `data/landmarks/paksign/P2_S11_V1.npz` sha256 `a07216e944fe2e3607842ea05701a36173b1e6899aa67d8b23c599154a1313c3`
- `data/landmarks/paksign/P2_S11_V2.npz` sha256 `aed860c3717b46dcf441c8051d57106257870aabc242e8bd0de37c27d62ae053`
- `data/landmarks/paksign/P2_S11_V3.npz` sha256 `bf0fdc68c4caf5101813bbda8ade02707282f9dd7ba24f33ead76822dc8f2744`
- `data/landmarks/paksign/P2_S11_V4.npz` sha256 `f5a56de56d6b548b807a75468169b5ba815943569ce8379cc1c3aaddfc15cecf`
- `data/landmarks/paksign/P2_S11_V5.npz` sha256 `fa338784acf4a4e0f7ad414f1e1a3bc54502fc92504ffd79793fcf9c087b1356`
- `data/landmarks/paksign/P2_S19_V1.npz` sha256 `cf22c868c6f3abd51e440be234f01f2063488fa55bb1504a4f915c6db11f2687`
- `data/landmarks/paksign/P2_S19_V2.npz` sha256 `799ead00ee9a6e7404dbc6d1f1c60d6cc54586b58ac9846116c119b4e1f419dc`
- `data/landmarks/paksign/P2_S19_V3.npz` sha256 `cf6a8e78d85dc2e28c45684c9ae717439a18d1b48a4665204139bef068affb8e`
- `data/landmarks/paksign/P2_S19_V4.npz` sha256 `a771ec6d3a5fdd5f667a6152d70f80df55f3ee4baa1c3da8fe04f922bc440c0a`
- `data/landmarks/paksign/P2_S19_V5.npz` sha256 `7d40ff3da838101c900207e2deb4a70503ab5ca8df1f84713c33e9a797f82463`
- `data/landmarks/paksign/P2_S23_V1.npz` sha256 `1bf1a0da08797ca5a902b36f8bd03ff6f13cec8345b442e108e54fe77d16d655`
- `data/landmarks/paksign/P2_S23_V2.npz` sha256 `dc595d9cac8da78e646b0fc0ed7fdea743596a3838c9398bd8740c24f38e2dc4`
- `data/landmarks/paksign/P2_S23_V3.npz` sha256 `6d3f239fbf744a4bfa89acc13db39927bb4eebd010235a92eced40e2bad77537`
- `data/landmarks/paksign/P2_S23_V4.npz` sha256 `1514c1c25288d3fd0b6ef1620ce59180c2540fac777aa21ba7bb2b6440dc36b5`
- `data/landmarks/paksign/P2_S23_V5.npz` sha256 `346d5e9daa6b9d9894ceaceb6e0943138f7bd27e17e984b7ecd231f422287a83`
- `data/landmarks/paksign/P2_S24_V1.npz` sha256 `3bd6421e73e46b78790d328fae640ccb835c5bda5751851393ca2a714bbaae69`
- `data/landmarks/paksign/P2_S24_V2.npz` sha256 `050e612071b041502c307c0ffb736c77d44574a586aca765cc93923742b0c4df`
- `data/landmarks/paksign/P2_S24_V3.npz` sha256 `8faf3c1b0cbb46ee383eb2ed105b5ecb4783e4512adcaab9ab052df9f3790b59`
- `data/landmarks/paksign/P2_S24_V4.npz` sha256 `31ff811133adc1d7ac98a10110f3fb836f32fb0ba48c8e0841670b455995d747`
- `data/landmarks/paksign/P2_S24_V5.npz` sha256 `af73693cff3b54ae51cdd06d26bb3d67d0f595e50737378fa269679ff10cd2af`
- `data/landmarks/paksign/P2_S29_V1.npz` sha256 `d02bd5455a67cfc8c868ef5c7888b5342a50ffa29179780c1e2e971d26ed4040`
- `data/landmarks/paksign/P2_S29_V2.npz` sha256 `118ea14093eb2cea14fa45d0e7c433cf08d286374a8631a0a0124ecf7ec01c08`
- `data/landmarks/paksign/P2_S29_V3.npz` sha256 `e4707017db9e242624346f121e7e86c35297b3141f9f587ba4cadb0b1fbf80a7`
- `data/landmarks/paksign/P2_S29_V4.npz` sha256 `1e89403ae4a26044cbb0f9983f2d6d5d26c3b06b35e73128f0184cf8cb80e437`
- `data/landmarks/paksign/P2_S29_V5.npz` sha256 `25514a13d11bed09faf3fc09802d5cf29a557914683cb5b03255ca2a2af8c0ea`
- `data/landmarks/paksign/P2_S37_V1.npz` sha256 `503ddeb8ea4b9bf72586f8a8773ab8ba139c7738c727a2832de9d3f007ff5fdf`
- `data/landmarks/paksign/P2_S37_V2.npz` sha256 `53544b5065e7976a093c1d7347e8ac5e6b9d7a6e021fa63ac048bd55ec59c427`
- `data/landmarks/paksign/P2_S37_V3.npz` sha256 `e583a02d1ab04a4ad4da6d7e38f2818a6f70ca509f2204ed90473f3499514ef0`
- `data/landmarks/paksign/P2_S37_V4.npz` sha256 `86cfa1bab1e2f9064c921601a8e2d92def8a4ede7d9d9007fd9ea3ef7c7bff42`
- `data/landmarks/paksign/P2_S37_V5.npz` sha256 `3ca38043e67795fc27c5410b7a7584b13ae93c9517e02354aaabd0099e82360b`
- `data/landmarks/paksign/P2_S38_V1.npz` sha256 `7a019a9ae052bace3580c7836d7a664803cc16bdbb70830d6ddaaa1c3493af49`
- `data/landmarks/paksign/P2_S38_V2.npz` sha256 `c19c94f821018b150b48bdec6f6b4351633d41bebead36f43f3e6296e2a82c16`
- `data/landmarks/paksign/P2_S38_V3.npz` sha256 `5b930c067b23f77296b1efe1c2cdb4ce4536c06ef2b425e0d956602635a39303`
- `data/landmarks/paksign/P2_S38_V4.npz` sha256 `bac6816f55396f43f37b82ea5d381952b4fe8db684cfbee65fac80c0e038876b`
- `data/landmarks/paksign/P2_S38_V5.npz` sha256 `a5e3db35c88ec492f383b4e7cc34035c38e08bc9ad416a1279bc188f49129627`
- `data/landmarks/paksign/P2_S46_V1.npz` sha256 `068cd01acfccf12c94b412b785a6f48e1020c77bb9bc395182458e0460123934`
- `data/landmarks/paksign/P2_S46_V2.npz` sha256 `3a55081b4af8ddd10be82e1bb5c1665749c6f91556d452f1636d789b100aeac6`
- `data/landmarks/paksign/P2_S46_V3.npz` sha256 `e7547a14965dc755cc32dbf4e8b986cc6127adaae09b5808bdfed688f48cfeb2`
- `data/landmarks/paksign/P2_S46_V4.npz` sha256 `9607ff982624ab0647ded5b694f1eedfd7e4d9e28ea19b177b99c8054a27f4fb`
- `data/landmarks/paksign/P2_S46_V5.npz` sha256 `1f6c64dab59f578115351e10f23968667d08ff7df1d0e5440218db46824d2c1a`
- `data/landmarks/paksign/P2_S49_V1.npz` sha256 `dabb677a1d3fc031405f770f2561a2c7f9ffac727da2ecdc3847d327642044a8`
- `data/landmarks/paksign/P2_S49_V2.npz` sha256 `5d41f9d3dda111b677429d4f730c2d2384446ec76420bd962aaa2d0a1f9d7ba0`
- `data/landmarks/paksign/P2_S49_V3.npz` sha256 `6876a92334007be592307dd947624555ceded1b94c124ab8c247bb27e6c4a124`
- `data/landmarks/paksign/P2_S49_V4.npz` sha256 `02ffe9c7489e2976f114eb0575c7967a1c565f8a38ef79d8b1c04d3a3c276b73`
- `data/landmarks/paksign/P2_S49_V5.npz` sha256 `b155dd73f95e73059137ce3a6ffda5da84ece95f5f2d34c8021f59a536512831`
- `data/landmarks/paksign/P2_S52_V1.npz` sha256 `8370c18e1e698545d8aa77339f5622bc55d610c8d12c57aa2ded5630e8b7ee68`
- `data/landmarks/paksign/P2_S52_V2.npz` sha256 `7d7b2bc69812f603557be6e6a6028e1436a826e9deddef6c3a6b1c052d452c98`
- `data/landmarks/paksign/P2_S52_V3.npz` sha256 `2eee707de505d275864a883d2467f7deb4321651b2771e90b027dbd8dea72286`
- `data/landmarks/paksign/P2_S52_V4.npz` sha256 `9ed3eebbc9bedda82ff2d1a73c22070f61eb011061d2a2fec07a15c1cba76631`
- `data/landmarks/paksign/P2_S52_V5.npz` sha256 `550b6af05cc31a67d12be03651f16a592ac7f016da0d3aaed2ba5eda3a1bf08f`
- `data/landmarks/paksign/P2_S9_V1.npz` sha256 `759aa0258afea7d440dc7d61432ea544ad96dd60f84dd9dd08fef81521dc702e`
- `data/landmarks/paksign/P2_S9_V2.npz` sha256 `14d353fd32d75166d7419114c6a953497b95f1076821ea752a3772dc08ee2c44`
- `data/landmarks/paksign/P2_S9_V3.npz` sha256 `7a220efc1f489692f11cf2c918e1c5647e224121cc870352b1590d3d4baabef4`
- `data/landmarks/paksign/P2_S9_V4.npz` sha256 `e55b9365437a86202b1cd36b0b4866cad074ea30017da71d0fa6ef2eed5fc41d`
- `data/landmarks/paksign/P2_S9_V5.npz` sha256 `6254d74fa8e93de27695ea4b80bcf6bd70a2b0524e7fd1b11fac2b61b5cff6e2`
- `data/landmarks/paksign/P3_S11_V1.npz` sha256 `cfc38b8a608cf14e87b4e8a68bb87d676904c48eb06eb3b402ff1d8450d6ea3f`
- `data/landmarks/paksign/P3_S11_V2.npz` sha256 `bc4564259511fe6b0afc7bafd4099ba449a65ec8936bf9d13073406cb600c530`
- `data/landmarks/paksign/P3_S11_V3.npz` sha256 `5c93edd7b5f2ae108c94cff3833473d8d99d8df9d07a8306a15c44d1bb5107bd`
- `data/landmarks/paksign/P3_S11_V4.npz` sha256 `5ee37c434668d9733b6f81a733b4c12a6db883462760920cf137c552b10b750a`
- `data/landmarks/paksign/P3_S11_V5.npz` sha256 `f3031415325fee6fcbb98d68dccf5091ae2b106149d38a5ff71183254eed292f`
- `data/landmarks/paksign/P3_S19_V1.npz` sha256 `8bd2caf350cbda94165fdfafeeb52532ce6510b8ad945b6ef4abd350f470fa85`
- `data/landmarks/paksign/P3_S19_V2.npz` sha256 `517e0a8fc5970064b5ce062dbfcac09587a0fddae697972bc836f955d1296dd6`
- `data/landmarks/paksign/P3_S19_V3.npz` sha256 `e1d4953fb2754e2e684bc8d872cf0371ef23172d8447284dd36a5e6db2780b98`
- `data/landmarks/paksign/P3_S19_V4.npz` sha256 `29e602a9365e5da752128636b866c9ad94f836f7e9e20ebe25f9950212b211a6`
- `data/landmarks/paksign/P3_S19_V5.npz` sha256 `4699b756743ccd9e72383b742f025be1f23518547b01627a7fbf8c851f826044`
- `data/landmarks/paksign/P3_S23_V1.npz` sha256 `8b1bec7c8560518ae0e4e5a9bcb83fc0df511972e12e2b5367119c4676364d27`
- `data/landmarks/paksign/P3_S23_V2.npz` sha256 `3664073aafe4fc28b48ca2d983476f8a7b0664b7c45da88533246951e9235549`
- `data/landmarks/paksign/P3_S23_V3.npz` sha256 `a1b84aa992910f3168502815e3313ac0e20698eba34679a798ce401eda0e21e6`
- `data/landmarks/paksign/P3_S23_V4.npz` sha256 `bae3da7e3331c3effe0c82eafa5e881d165a8dd6c3c06d10c31279a07440b6e5`
- `data/landmarks/paksign/P3_S23_V5.npz` sha256 `2df643dc9a67d1d6f5bc4ccaffa5fd9b9a46d48f1d998e4fc0970f7c46fc4f7e`
- `data/landmarks/paksign/P3_S24_V1.npz` sha256 `c8e0e2d3b1b6cca33cbf53cf4b32992d4c600dbf6de5c1fcfc4763ba208d5fcd`
- `data/landmarks/paksign/P3_S24_V2.npz` sha256 `6145ea48480308bf7f24f3cff1763a427ac125275809d3e944208ccccb3f9348`
- `data/landmarks/paksign/P3_S24_V3.npz` sha256 `3e906f930d7f7dc1d07908fdfd21932e37df2699260af35b6a2b4b3ca2468b7e`
- `data/landmarks/paksign/P3_S24_V4.npz` sha256 `5ba80849376f560fa85406ef6c635031b21683801d6a4c5b8bc0d0a327ea9df3`
- `data/landmarks/paksign/P3_S24_V5.npz` sha256 `8c8c4805c887cdf73a073ba067d8099bff72435b276b3e3a950640c6ddc64d3e`
- `data/landmarks/paksign/P3_S29_V1.npz` sha256 `4814e3d51854816b77753534b22bfa20d4afd4dfadadfd211cd001e91b3c225e`
- `data/landmarks/paksign/P3_S29_V2.npz` sha256 `9bca6fdff9dc9361cdd4ec37741037a2ab9886d3a4ddd8c327fb330de4747e7e`
- `data/landmarks/paksign/P3_S29_V3.npz` sha256 `03b63f00ed5d654c39e417e9cd7f0f3e61df1b270e72283d126b20c3a225e56e`
- `data/landmarks/paksign/P3_S29_V4.npz` sha256 `e32d3c2cb09bfde35390a9f3ff836ea894713183e9ea528912c4c3b66bf1a5f8`
- `data/landmarks/paksign/P3_S29_V5.npz` sha256 `0b0e90d4287931a08f378a48cecaef24441176a1ff7e9d7b185084aa2569498e`
- `data/landmarks/paksign/P3_S37_V1.npz` sha256 `1f8892557beee692829bcafb68912a60b98c3e60b0eadfe8877d958e9a595ef4`
- `data/landmarks/paksign/P3_S37_V2.npz` sha256 `a338cf1055717a0500685c410ddb70e09862b07f28525d20d997e755fb68281f`
- `data/landmarks/paksign/P3_S37_V3.npz` sha256 `165b84759e8a5116d95f2dadc49536e160b95ab2b4c52fe887658f8c3e096215`
- `data/landmarks/paksign/P3_S37_V4.npz` sha256 `67efb9b379388c75788303eddc71f977b604167aea4d49a31a35d4bb316125d1`
- `data/landmarks/paksign/P3_S37_V5.npz` sha256 `bcf0bb7838213928830d79c84f10911a3ad7fc27c814f6dd015792afb9d1b4dd`
- `data/landmarks/paksign/P3_S38_V1.npz` sha256 `b176d87083eafd71a87d5d02e3d605461a5e4649593cdb27f4b51017d64bc66f`
- `data/landmarks/paksign/P3_S38_V2.npz` sha256 `4ecb7bee4df49614762ab327c110870be18e41089a9be6ef6a02ebebaf082f13`
- `data/landmarks/paksign/P3_S38_V3.npz` sha256 `cecd206984758cabfa67a6de6c18bfc1fcf7557d5f9668c4d8f5c5e6b8ef51a7`
- `data/landmarks/paksign/P3_S38_V4.npz` sha256 `47573a1690e6d19635f5f2fa5fd92dde1e093cd94ab4f4574da9e013b6d7512d`
- `data/landmarks/paksign/P3_S38_V5.npz` sha256 `043a496e626addcd17dfea4edb2680a51f4f081f70f35aab4844fb48d6087a20`
- `data/landmarks/paksign/P3_S46_V1.npz` sha256 `f93e192cc951ce648bce801c224c5090cf14449eeb88a4f57f78b783035773fc`
- `data/landmarks/paksign/P3_S46_V2.npz` sha256 `5af03f425625c900adf85c50bb28ba7870fd0a2a3449a359a2bce0eba5532b5a`
- `data/landmarks/paksign/P3_S46_V3.npz` sha256 `ace65b2ecd3dd87b457cdadc547563051e88f57f446c4458f240f882e6ea0bb7`
- `data/landmarks/paksign/P3_S46_V4.npz` sha256 `79d473fcf5c8f3b39065d598e8a04a998c60a1ba552fe35d73c5666393351e08`
- `data/landmarks/paksign/P3_S46_V5.npz` sha256 `63043db5e91c756651bc79f50a731381a79593c55e8a141e6dac5372cc4e95fd`
- `data/landmarks/paksign/P3_S49_V1.npz` sha256 `34772625fd058941c045b8e581b0d643d6ceab662f09e0f9a36a9eb0e45db899`
- `data/landmarks/paksign/P3_S49_V2.npz` sha256 `98649751e2329ea19beaa9cf6e11c9d3d78c8be05d6b643b20249fab7240221c`
- `data/landmarks/paksign/P3_S49_V3.npz` sha256 `17389d83029ae2f796164e8507ed35b3243a924859b53e5f9829aab0655aad74`
- `data/landmarks/paksign/P3_S49_V4.npz` sha256 `b7975b09f64c983ee8d8380c937341a7c56d246db64f464553579e6a2bcd06ba`
- `data/landmarks/paksign/P3_S49_V5.npz` sha256 `96747cc809f2b4c508ac8a3d71df16dbd2c8615413fe673e374664c0ed71a94c`
- `data/landmarks/paksign/P3_S52_V1.npz` sha256 `5612971171631fc0bb7fbb179e63bf42bc72a1f619a54460703a8839a2d49a5f`
- `data/landmarks/paksign/P3_S52_V2.npz` sha256 `7d83cba57e9c3af968e2d5a3b0d82f216595c8eefb7e1bae002569f9d30924f0`
- `data/landmarks/paksign/P3_S52_V3.npz` sha256 `3ea873be9ea644697b5932ad90248efbf7fcd8a49fe041c3071f93a4ad4698fc`
- `data/landmarks/paksign/P3_S52_V4.npz` sha256 `25cd2e80ac66e0e90eeb3facf4ff77757ac11c735cbde258171c501653703650`
- `data/landmarks/paksign/P3_S52_V5.npz` sha256 `72117b2b06987ab50480293e613c3265c70333a1f8463a68388220ae2992fe44`
- `data/landmarks/paksign/P3_S9_V1.npz` sha256 `2ce7be4a6a8496ab565a988e1abeb6999430d1cd2e298f80b006e831f4f0afb5`
- `data/landmarks/paksign/P3_S9_V2.npz` sha256 `624fdc2028a033fc638dd7eabf5ea7bee4be9198b34d2fe56c7077daf7434c66`
- `data/landmarks/paksign/P3_S9_V3.npz` sha256 `eb09bca7b2a27fc21aaeca3108b7ab22072c43f16e5a1ed8a56636b7027bd1fd`
- `data/landmarks/paksign/P3_S9_V4.npz` sha256 `85582d0e32f11455442786efd68d9e6a749bae04b9f26f0961fead417469653d`
- `data/landmarks/paksign/P3_S9_V5.npz` sha256 `f300e1d9f1c24bf879c7ac00bf3f5d489adc127e1cbb0898ada9f0c58b299b22`
- `data/landmarks/paksign/P4_S11_V1.npz` sha256 `68447a1c3979d6c4d5304de53c4be52e21c41dc2184ff87f3a8e6bf4c728ed15`
- `data/landmarks/paksign/P4_S11_V2.npz` sha256 `5551474d741afabcc861c1f85bed0cc8df08355fcf3625d9a4a4375a784dc3b9`
- `data/landmarks/paksign/P4_S11_V3.npz` sha256 `6fddc622028ab0273d1bbb53aef999f3b54d9b0608a24184016729d245407cd3`
- `data/landmarks/paksign/P4_S11_V4.npz` sha256 `466320482d2382d4ff5605e08c35b4aa60d3338e755475dd5f8aac66e8946539`
- `data/landmarks/paksign/P4_S11_V5.npz` sha256 `c591fefd803daa2f164a21cf74deb99c5137229f0477d2b9dccf630a23baf74f`
- `data/landmarks/paksign/P4_S19_V1.npz` sha256 `ed20824fc825fdb6c39c4a7a2f379c9f8b613c45accb0eb904124c5881f48f4d`
- `data/landmarks/paksign/P4_S19_V2.npz` sha256 `65d33431db2a0ade65b6889697dc1e58b303a58a1f4a12d4f1fca98e5c210058`
- `data/landmarks/paksign/P4_S19_V3.npz` sha256 `6af555a9f45dfeec13a25cdcb6a160d5ed156ba427d797db98f47de5becef98e`
- `data/landmarks/paksign/P4_S23_V1.npz` sha256 `ab2146c8b5ca9d365e608e4505d5ce32be0f8db90ba5294be0fb59334625b6ea`
- `data/landmarks/paksign/P4_S23_V2.npz` sha256 `c253d678e908721fbe7399e8912ad4f07fa118ba3e7476754f949c9daa9fb37e`
- `data/landmarks/paksign/P4_S23_V3.npz` sha256 `1e1ea075bae7da9d3d57450fb2526d6b0da869643cdbe057d9e0d76f3ed9a854`
- `data/landmarks/paksign/P4_S23_V4.npz` sha256 `d1419e64e49149f7ff71c309b9d4145a28efc3c40b3bb361775e3cef13181774`
- `data/landmarks/paksign/P4_S23_V5.npz` sha256 `31fcb81f73c30c85f743c38a66a6988c225b88bbe52be91837a19668a048272a`
- `data/landmarks/paksign/P4_S24_V1.npz` sha256 `c4d5bdaea82f6537d2f6a688640881964a1b6bd3b0304472071e0d50df2df0d0`
- `data/landmarks/paksign/P4_S24_V2.npz` sha256 `4d622d6b72de11341c3297b8573f3c794e705f979fce761a528b72e6a4ad15f6`
- `data/landmarks/paksign/P4_S24_V3.npz` sha256 `73ce4de99c21a77d48b8d16335b92a17661c3013f42e6c70c7a859f96a7de21b`
- `data/landmarks/paksign/P4_S24_V4.npz` sha256 `4b7722a60b93cfdcc2f7bc1cef8c093d9e28538b9244077b2e91e552b64be682`
- `data/landmarks/paksign/P4_S24_V5.npz` sha256 `6b696341699b94eff7ec483636d1821d42d03d8ae3b7367bd8b35e3f43acc32e`
- `data/landmarks/paksign/P4_S29_V1.npz` sha256 `225b0e7ac7a18af48d85d912063b2dc71c8ee938b5e050e3f70e478b6e3f2db6`
- `data/landmarks/paksign/P4_S29_V2.npz` sha256 `c53c4f94944f5310f64828436ac07bebab229feefa3be1f31df13bd5a62fe759`
- `data/landmarks/paksign/P4_S29_V3.npz` sha256 `6f5b1a59e515dea8da3001b94f003949e992c8e77df37aa199b5db6ca14da815`
- `data/landmarks/paksign/P4_S29_V4.npz` sha256 `7eef73872b2cc677112c0857d9852dfb57ec9cd56d8f0ec70c091856b205c996`
- `data/landmarks/paksign/P4_S29_V5.npz` sha256 `ec4c40556dc9016347eb830439bfe21985f1afd9d147bb5707a6ff3e87d94494`
- `data/landmarks/paksign/P4_S37_V1.npz` sha256 `cb6cb2d519770c711bbe71b32b35f6a1e4bf696fdb0b57e52781f344346dcd4f`
- `data/landmarks/paksign/P4_S37_V2.npz` sha256 `1225f7edfb60418548c011b648251f0271eaa85a368e0ca06be840ec658206db`
- `data/landmarks/paksign/P4_S37_V3.npz` sha256 `5c72a740cd187fed884455a8da4a1878d1bfea4523626375015297ce7fdab635`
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
- `data/landmarks/paksign/P4_S49_V3.npz` sha256 `2c0718d245aa5e3d6d564db70febf34a3158f1700ddc44210c254845deea2049`
- `data/landmarks/paksign/P4_S49_V4.npz` sha256 `274c815e39651c98e694d6f2c80bc28b2efce7b3550facd8e741c34b198b07dd`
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
- `data/landmarks/paksign/P5_S19_V1.npz` sha256 `4812eb56d9460bdb78542dd0b970e55face3ac95c80e6ca6dbcade313dac1971`
- `data/landmarks/paksign/P5_S19_V2.npz` sha256 `3e09503a5bf88b5958f2da085e3392d6abb6884bfdb126cbf2ce93a637a82ea4`
- `data/landmarks/paksign/P5_S19_V3.npz` sha256 `fec846fbf6df7bcc6abfcac222c5502e48f1cefc706f318c6576aab2df633594`
- `data/landmarks/paksign/P5_S19_V4.npz` sha256 `4e583e282c6db0e4ef95017f4ca617de286c521d1ceb1fe62cf0dbec6d4039a4`
- `data/landmarks/paksign/P5_S19_V5.npz` sha256 `899c5205b3e180357cc87f78b2397ed617106f0e116f1410dc948503af7190e5`
- `data/landmarks/paksign/P5_S23_V1.npz` sha256 `59d9d507ebad0d5b99fc48a8c927243f91eb4dbf840fe21f35e6943b9a5071f1`
- `data/landmarks/paksign/P5_S23_V2.npz` sha256 `0cff5a0c1f556a23e10f69bbca3f11933e6e693adac06010a5e4f84e41213cce`
- `data/landmarks/paksign/P5_S23_V3.npz` sha256 `9ac0f5fc4be5ff648a14158cd57fae82eea2fbb5b0ff70de771f94f0865db66c`
- `data/landmarks/paksign/P5_S23_V4.npz` sha256 `4ec4153dacc753663a5359b049d4014e40489a9414b99097c46fd43e97547c19`
- `data/landmarks/paksign/P5_S23_V5.npz` sha256 `2fd8ab0dd46e6bc4772596c49b4b071bc5097ed41984624be8f99f23d5553952`
- `data/landmarks/paksign/P5_S24_V1.npz` sha256 `c6ab7ed64f4e8838bf6c3db5663fa02d7fbfabd803108d8afbd73d6ce478bb28`
- `data/landmarks/paksign/P5_S24_V2.npz` sha256 `9b7910de51e75c240ce4ce26b5a4908805181ac05f5c162baee05a3f73859547`
- `data/landmarks/paksign/P5_S24_V3.npz` sha256 `d8b779db27a7cd9963ca73277fa295862496adb2df91eca2266ac189d14eba48`
- `data/landmarks/paksign/P5_S24_V4.npz` sha256 `a942154e85f9adfcfe763f0753d261322d632108115c91fb91852a576f2a23af`
- `data/landmarks/paksign/P5_S24_V5.npz` sha256 `858352dc81ae85c896d1135500ba4393bb7ad01b277700d3b272cfd4174dd9ea`
- `data/landmarks/paksign/P5_S29_V1.npz` sha256 `2d87d02118369283d31e510fea1fcf22ba71909f2899bd96c10cd5f3c12e2237`
- `data/landmarks/paksign/P5_S29_V2.npz` sha256 `8e829f81aac8730e52a9d5a0b671285f525818e23444819f3b631f9b82c5205a`
- `data/landmarks/paksign/P5_S29_V3.npz` sha256 `f196ba8a4ed5b19933a7e8e72c962c4f99e61c60af325c5067f0fd6135228b3f`
- `data/landmarks/paksign/P5_S29_V4.npz` sha256 `63873ea35be55da542a7694f76dcfbe436c7ecfced0a89ef10f616ca567d95b0`
- `data/landmarks/paksign/P5_S29_V5.npz` sha256 `2601c6a553d8f1be6cf01e3fdc9bf8af2b5ce284dff4f8b8bb1dcd60ee80fa2d`
- `data/landmarks/paksign/P5_S37_V1.npz` sha256 `60d1f24ab5e4601672f41600165085272a772c7af6c9a28ad2b62b9782036a2a`
- `data/landmarks/paksign/P5_S37_V2.npz` sha256 `ee257e0c1c96de916b38c81dc2179401070e3865f0d17780ff6aad0c1be679e5`
- `data/landmarks/paksign/P5_S37_V3.npz` sha256 `f890e30983ec7a019a294137f13b97565d75d5f2b287e1e5a74fa66b372c0d9d`
- `data/landmarks/paksign/P5_S37_V4.npz` sha256 `756f7564f484eb06cb3e52489bb41ad64e204627d4608ab7501c6cb0272b6650`
- `data/landmarks/paksign/P5_S37_V5.npz` sha256 `6468eebe7d77bf372622a6a1151b4fdb4e7e0d809bfe9c916175645c3c5205ab`
- `data/landmarks/paksign/P5_S38_V1.npz` sha256 `0d9d4ea159a1bfd761947cefdaf25a8328e6e1c2a01a050ae7011a1b6d583fd3`
- `data/landmarks/paksign/P5_S38_V2.npz` sha256 `fc37485e4fe456d9ff79fe8f9ea75dc750579c151086cc30ac1123f828aca836`
- `data/landmarks/paksign/P5_S38_V3.npz` sha256 `62efe510f4c4b7ffb86afe953e90a9dee311c667976c2cf2fe48354d0ab398c4`
- `data/landmarks/paksign/P5_S38_V4.npz` sha256 `150c40b2a2413693bbfbeef706377b3da98ea8ddbd1002427d176527a5ef2aad`
- `data/landmarks/paksign/P5_S38_V5.npz` sha256 `2f9812166572779042d14c8a68ba197ab1b3ae35f8438b7838eb5dc83edadcdf`
- `data/landmarks/paksign/P5_S46_V1.npz` sha256 `86af07fbf6aabb5e85bc3db7153ed68a5d15fd3ac5785313bd734d4112d6bd9b`
- `data/landmarks/paksign/P5_S46_V2.npz` sha256 `a5a8d9b6d99b39b1169ffa18fc45b05bf192c237b8af9f2320cd75cd66a0c595`
- `data/landmarks/paksign/P5_S46_V3.npz` sha256 `559a6e3cf957e439b6aafbf07a7da39ff3b950c8350552ac7b6353967b103735`
- `data/landmarks/paksign/P5_S46_V4.npz` sha256 `89347b4b6bc6193845e20abcf2d65eada0d29512096cb4c3daa8eb41e5c75397`
- `data/landmarks/paksign/P5_S46_V5.npz` sha256 `4f5d363641641131d129cc3eb828011e0793877b79f6eb6a01718a0b9893e543`
- `data/landmarks/paksign/P5_S49_V1.npz` sha256 `57bec52d9cb7fcece293f7bc5a725b9795b84ce2785a3f6bed284a2eaec72a88`
- `data/landmarks/paksign/P5_S49_V2.npz` sha256 `d42499bbdc889e33599bdda5aa73e91fa806d64f5d7f7807d71fdaa2160a5705`
- `data/landmarks/paksign/P5_S49_V3.npz` sha256 `699542f15cc853e1662c95fc96762d18cc863346e70289f87776514d3af9d3be`
- `data/landmarks/paksign/P5_S49_V4.npz` sha256 `3d123f7ab1a8a9583aad876109c942cc512ccc78841ffc8b386a62c24c4bbb60`
- `data/landmarks/paksign/P5_S49_V5.npz` sha256 `5e979ba0b353a6898fef2765e8327eb47c610f5db7af54085cc83045507b9849`
- `data/landmarks/paksign/P5_S52_V1.npz` sha256 `6b1bc609d7c2a46074cc4d204e645ce71421cb5a85b3045d7bd55da350692fc5`
- `data/landmarks/paksign/P5_S52_V2.npz` sha256 `30fc2a2c81db606c6441ebda51c75363d927896ba3b58cc886532563db9bb104`
- `data/landmarks/paksign/P5_S52_V3.npz` sha256 `50d845bca3aba57c99c6a76d7b3ad354601b1a34c2afa3f6dcf3ea48ec8c3349`
- `data/landmarks/paksign/P5_S52_V4.npz` sha256 `fdfb29b93a9ae935400d7a1604fe3b88e6249e4344a94482303ce087a8939cce`
- `data/landmarks/paksign/P5_S52_V5.npz` sha256 `819804312a407e2df93a808b13963229e18bbc92fb3eb4c98f4300dd35813d37`
- `data/landmarks/paksign/P5_S9_V1.npz` sha256 `ebfb1b10e89c8cfc9384c7ea2a4bf1b103a759e3f4dde9785ac3042d7234638e`
- `data/landmarks/paksign/P5_S9_V2.npz` sha256 `2d275571ff06403ae7a478f80bd9f11bdcc3a0c979692605c4fa718be76b04de`
- `data/landmarks/paksign/P5_S9_V3.npz` sha256 `49fede9fa3d1dd2f1e3887c32335bf0a29d7ab88275f1d6f950828da2aaa0502`
- `data/landmarks/paksign/P5_S9_V4.npz` sha256 `c9bc902bc4547007280e9108580d20f4ea006b2ef56cb573a17b119b788653ec`
- `data/landmarks/paksign/P5_S9_V5.npz` sha256 `c105dd572ac83323b98bc6fa956d898671ac21cc7203e706d9f44ffda3f49e69`
- `data/landmarks/psl_dictionary/1-adjectives/5456-beautiful.npz` sha256 `0e06e3e6d399db75aeca7acf2f8b34508d32b0b89e72afec5f27549dc26e3ed0`
- `data/landmarks/psl_dictionary/1-adjectives/5478-busy.npz` sha256 `1608865e0f960db8c608b705050e4a161da17d86e26e5457f06981b579a61ae9`
- `data/landmarks/psl_dictionary/1-adjectives/5539-difficult.npz` sha256 `ce956a7121bc28bbd8b7c121b2986b8cf75d7b10e0be506f7bea5b089db1cee6`
- `data/landmarks/psl_dictionary/1-adjectives/5558-easy.npz` sha256 `b469ae7a6546e79468115f17751988a072218b1f5b0f9f6a1673e0542a327838`
- `data/landmarks/psl_dictionary/1-adjectives/5751-new.npz` sha256 `fd6c4089d7b32f08e701885c7d2d3ea844f485d45df3b334c684cf0772092e13`
- `data/landmarks/psl_dictionary/1-adjectives/5937-TRUE.npz` sha256 `acfefeade850e306089ad6aea896492ee3b21d19d569d0ef04c9b0f684880547`
- `data/landmarks/psl_dictionary/1-adjectives/5990-wrong.npz` sha256 `3826cb0c2f9b89d384f358b4e82ed85577af4b83dfdff203eb27bd1d2a6cca63`
- `data/landmarks/psl_dictionary/1-adjectives/8037-good.npz` sha256 `c1a9ea9e33bd5fb1bc9276533c061c05f1661f26c62222ac6e60661d78182c9e`
- `data/landmarks/psl_dictionary/10-around-the-house/421-garden.npz` sha256 `ba14b4de24f4c3e3f4e6c507569f59907667efcdccf657d6a8fbcdad37b10cd5`
- `data/landmarks/psl_dictionary/10-around-the-house/8060-house.npz` sha256 `a0159cf8a664e439c0adfeaacffe64db1257194b062e3896c103c2b85b83a545`
- `data/landmarks/psl_dictionary/11-arts/435-cartoon.npz` sha256 `fecfde3a0ba9b1b50a512d35a23ef754b079272311385da9d4c384e198fdf1b7`
- `data/landmarks/psl_dictionary/12-banking/600-name.npz` sha256 `0bb89323aa1cd759f1108ddce88af1904b9e9835e09fc9aeee4a4e1671247ae0`
- `data/landmarks/psl_dictionary/17-birds/742-crow.npz` sha256 `3b55ca1d317e26baa31fae9903a9a72e91df054f60c4b7cc2a679fdc891b1341`
- `data/landmarks/psl_dictionary/17-birds/761-peacock.npz` sha256 `a1d88f73f264b5a7b093f235690bac4e68045b45ca17179d948153d805b37850`
- `data/landmarks/psl_dictionary/2-adverbs/248-now.npz` sha256 `305444289d5397a25263d902580c8f66e4f2a5d968e9ab8745a71bc64c5f9ca2`
- `data/landmarks/psl_dictionary/20-buildings-places/1015-library.npz` sha256 `e38c88c01b981700f1647621be6304c2c9023948b9fea649fec4b7cee2cf0b05`
- `data/landmarks/psl_dictionary/20-buildings-places/1052-university.npz` sha256 `cf62fd7e83729ccb9ad8ae6b5fe67b452af282213a78aaa2563ff0e253e0f472`
- `data/landmarks/psl_dictionary/22-calendar-time/1157-day.npz` sha256 `124c2928502e5ee511ba04b2a237afbafb0a7ad3da08d21f21d8a5c514b00e93`
- `data/landmarks/psl_dictionary/22-calendar-time/1160-evening.npz` sha256 `95b1ceabd40b53fbac86f5337e039979126992e2baaa0cbf16494292ed50a7fe`
- `data/landmarks/psl_dictionary/22-calendar-time/1162-friday.npz` sha256 `1781a84dbd833bc719c1dfcce41c153779e2a354e65bab366600017ac94a0a2f`
- `data/landmarks/psl_dictionary/22-calendar-time/1173-minute.npz` sha256 `0cf1f14b9b484d4e924cef221c04df575be0b5e580e7b62f9b71fd67a9488993`
- `data/landmarks/psl_dictionary/22-calendar-time/1175-month.npz` sha256 `de9be350ca9a314f6e604635917891bc9180160db6581ff4f589a1d9b6eeccc8`
- `data/landmarks/psl_dictionary/22-calendar-time/1176-morning.npz` sha256 `f32d5fede9b08e2c1c5e258e7b31e25de68bef6e9fe78e141efb60e41b1d31d0`
- `data/landmarks/psl_dictionary/22-calendar-time/1178-night.npz` sha256 `2c43feff3c5ccbbc213289b1b669a56c68817b173f5ba01d0185b7c7fae03f3a`
- `data/landmarks/psl_dictionary/22-calendar-time/1193-today.npz` sha256 `9309460a6a6661cbc5afb7fbecbffe2eeef6152251f879130e2f9f2d14603cef`
- `data/landmarks/psl_dictionary/22-calendar-time/1199-year.npz` sha256 `406e387cb4166a9cd35fd2fb5defa2ac47cc2467f68ac44c0fec5619db6fb269`
- `data/landmarks/psl_dictionary/22-calendar-time/8041-week.npz` sha256 `4c195a848bb819624ebb2fd36919295837fc39384f139365de918397780965c2`
- `data/landmarks/psl_dictionary/22-calendar-time/8043-tomorrow.npz` sha256 `1f7087a0acbcbd127e9fa54e46accf4aae95f1f08c05fcf81314cc8df65c4d52`
- `data/landmarks/psl_dictionary/24-classroom/1273-book.npz` sha256 `264817013fb492ba859ea7f15a08a5e8f8f070e5b46aa79e3462e93bb0bb190c`
- `data/landmarks/psl_dictionary/24-classroom/1278-classroom.npz` sha256 `d2b94b2be2d3610578c5672413cfa81838a15510a8b2f1497f4c4312dbc9e4e0`
- `data/landmarks/psl_dictionary/24-classroom/1281-desk.npz` sha256 `2352057e86feea930a8d292f1c25d7e03acb7abf456ceae1a35005d2730dbcad`
- `data/landmarks/psl_dictionary/24-classroom/1288-examination.npz` sha256 `b9bd6c29986ce5b2602b0925fec4c05e0a70aab7422db02a4404b14a18a870bc`
- `data/landmarks/psl_dictionary/24-classroom/1289-fail.npz` sha256 `2d29af92c6492c22fefb2aa827e9e9cbbf86ef8b3f417a12d605eea351cc234c`
- `data/landmarks/psl_dictionary/24-classroom/1303-notebook.npz` sha256 `036773c71c90ea2cce7eb4f01f0944a287fcde94beb0df8d0ca6c6c043798503`
- `data/landmarks/psl_dictionary/24-classroom/1306-pen.npz` sha256 `7f4e3a32c63cdc10884ab070576791afe0da76b4866903d0c091a4c00ad7940c`
- `data/landmarks/psl_dictionary/24-classroom/1307-pencil.npz` sha256 `cd056499d0a5b7e12afcf93e725d55252d790987192dfcbcf89c9fe4c2fa495c`
- `data/landmarks/psl_dictionary/24-classroom/1313-school.npz` sha256 `d4cbe123e77cb32c1b2c40dbb5ece9e4d5fa80e1c9487ba1c117812c96b969ef`
- `data/landmarks/psl_dictionary/24-classroom/1317-sharpener.npz` sha256 `8dce3f3a0c615a20e80fb3ae8e31a33a53a31973ee85c77d9d21ffffaecbbee0`
- `data/landmarks/psl_dictionary/24-classroom/7387-english.npz` sha256 `06078c766bc60a7cbfb1a8d6e6762ae2cd559a9b1c2a648d1af1b5ff890fcfb5`
- `data/landmarks/psl_dictionary/24-classroom/7764-timetable.npz` sha256 `e92863d110997c9c5cceb586a1f64c1092021d13e7244548c84b1332e21b719d`
- `data/landmarks/psl_dictionary/27-colors/1435-black.npz` sha256 `f4793169762bd4f93a57bd716d2614884758cdd20d1118167e607c25ce554ea6`
- `data/landmarks/psl_dictionary/27-colors/1436-blue.npz` sha256 `2ee5d9339009709c39e8374799409faff8817c94518d0beda74e7e5595c9befd`
- `data/landmarks/psl_dictionary/27-colors/1437-brown.npz` sha256 `e68bcb4b54c688d1f4835a9f3281378e6f91ff94fbfd6c1302f4a47bb735e2a4`
- `data/landmarks/psl_dictionary/27-colors/1442-grey.npz` sha256 `be2bfff917ab18be7e3ddc36aa4625cbf5b1193c4b398ab2bee3a67f4b80a22e`
- `data/landmarks/psl_dictionary/27-colors/1446-pink.npz` sha256 `7ed15373312606fe69479c0e6b66b53ba174040f5def925de7526c52639f8162`
- `data/landmarks/psl_dictionary/27-colors/1448-red.npz` sha256 `0747127ad1f4bdd8ecf45dba9e1ae5cd61aaf4da3fe262e9bdadacea0dd4afe9`
- `data/landmarks/psl_dictionary/27-colors/1450-white.npz` sha256 `6ed2c26f83e05ced720aef7b47c58c0a3daab854346493c6ea77008b394dd30b`
- `data/landmarks/psl_dictionary/27-colors/1451-yellow.npz` sha256 `0e4aa30d98a9ac99b6a4ad6f8d511d61700321079ec59be1c9ab18051fd202cf`
- `data/landmarks/psl_dictionary/3-airport/162-airplane.npz` sha256 `9998fee74764525da010c1017319d8f9086cb56b11582c14ef50f1a78529811a`
- `data/landmarks/psl_dictionary/32-family-marriage/1606-boy.npz` sha256 `e78a9c09c2505b2920e0101214e832ff9b19fc64b18708e2bf31064a656b97c8`
- `data/landmarks/psl_dictionary/32-family-marriage/1608-brother.npz` sha256 `c1ec0b4da7e3df83038c44bbc596259a88c157833e266224fa769ec8e9bd80b2`
- `data/landmarks/psl_dictionary/32-family-marriage/1622-daughter.npz` sha256 `98f21735c167fe26290f90d5f4caa2b6709140ca21b0c58ec9e13d5d9e7061f1`
- `data/landmarks/psl_dictionary/32-family-marriage/1650-girl.npz` sha256 `1aef62d3127ec8cd826baffbf8a5e1ee5c5a816dfcce46f4aff8bd65aac20aaa`
- `data/landmarks/psl_dictionary/32-family-marriage/1670-husband.npz` sha256 `a60a52c331f73efb7ecbf43b98bc313772e56d89dc22687aab0dd9bc4b4252d7`
- `data/landmarks/psl_dictionary/32-family-marriage/1696-mother.npz` sha256 `e73583d7ce617b6105267e6a33bc2d81b51440a501c2520c7ce235b658ad3142`
- `data/landmarks/psl_dictionary/32-family-marriage/1715-people.npz` sha256 `6ee7f14065f6aecac507d63ba18bcbb084e8e8baed467432a4369b5ffb017bdb`
- `data/landmarks/psl_dictionary/32-family-marriage/1728-sister.npz` sha256 `eb3989d33bef64e32a9ad058361c03f5a8ad43fd9adddb726bc9027192a79075`
- `data/landmarks/psl_dictionary/32-family-marriage/1732-son.npz` sha256 `82cd3a097034aa127eb28607ef738e677cc1ba7bf932594902154024b4bb81d9`
- `data/landmarks/psl_dictionary/32-family-marriage/1745-wife.npz` sha256 `0520248b63776eb13fe6f68b605fd1d00679039387f1e71690d06c8475b2308e`
- `data/landmarks/psl_dictionary/41-grammar/7483-here.npz` sha256 `3ba598964cb692b9e9be6e080771247e7ec3e0185e86bbe602ce31c921d3a282`
- `data/landmarks/psl_dictionary/51-mammals/2857-cow.npz` sha256 `c79ced690f8b9b00b2f14253f837aeeb65b120956e842d9fd93190cc202b43d6`
- `data/landmarks/psl_dictionary/51-mammals/2861-dog.npz` sha256 `1392123e6d7a06741bc90638fe1d56c6732a9a7e320d28150b62234cedd5bcea`
- `data/landmarks/psl_dictionary/51-mammals/2863-elephant.npz` sha256 `4ebd27360027cfae8ad9e85ac93b1da0eba43bea35c8a9a1a120ae9c75a759a8`
- `data/landmarks/psl_dictionary/53-mathematics/2943-calculator.npz` sha256 `26c1faa15de53878cc5e21bcb455b16a0810664488f843964a36f5c9094f339c`
- `data/landmarks/psl_dictionary/57-nouns-general/3622-science.npz` sha256 `7531effe567768d82d91e807ec189290c28077d665c9691971190d81debb280d`
- `data/landmarks/psl_dictionary/58-numbers/3702-10.npz` sha256 `fd2c79e5fa32820c515a038c8e7ef91fb1baad452369c4b0d4d7a39aa8d87979`
- `data/landmarks/psl_dictionary/58-numbers/3719-first.npz` sha256 `fedfddfafce312b00ea98df8d8a31db8fc095841a36ea3bf7b25f13f35991cba`
- `data/landmarks/psl_dictionary/58-numbers/6006-one.npz` sha256 `76382fecc945032a1d566d74b566009289b8a7cc231e2ad1c3b1f665caf4e79f`
- `data/landmarks/psl_dictionary/58-numbers/7378-eight.npz` sha256 `a97f47ce7fc579fbcdeee4ab10a3571516cb99a81b714484a4c389b6ba831d16`
- `data/landmarks/psl_dictionary/58-numbers/7426-five.npz` sha256 `cf45296bd55428b7f7d6127a1c5f8bf030c5582a14aec606f85de6ee4fc758dd`
- `data/landmarks/psl_dictionary/58-numbers/7598-nine.npz` sha256 `1e1553fb9c21a5ef508ae28a7c7f9e2f7ef4e78f16225f21f0052772dac03192`
- `data/landmarks/psl_dictionary/58-numbers/7708-seven.npz` sha256 `dbbe31d52fc111fc768adc2c781bd9fbaf907ab85f394601722bd806256efbb7`
- `data/landmarks/psl_dictionary/58-numbers/8032-four_number.npz` sha256 `86908242197b2255fcd3d74d1e02b77a2f554c45d2862f9b1fe174c8108c3a50`
- `data/landmarks/psl_dictionary/58-numbers/8033-six_number.npz` sha256 `178dc1ba2de28f1362d5f611fc558e4e16acabc3b179a413055b0574d2494542`
- `data/landmarks/psl_dictionary/60-pakistan-places/3862-urdu.npz` sha256 `534639b816de815070b702689412d1818ed89ed944d71afd74782e47ce6483db`
- `data/landmarks/psl_dictionary/62-professions/3957-doctor.npz` sha256 `c4392685a28f3b1482cdeac7f312dd9604e1756a70de2d2a5a7ebfee6ae6c104`
- `data/landmarks/psl_dictionary/62-professions/4043-principal.npz` sha256 `4612f810135bbb723eaac13565fa68a366ed737fbe0e08e080905adfe650f02e`
- `data/landmarks/psl_dictionary/62-professions/4072-student.npz` sha256 `9c203cf0494cbcdf4cff988c97e66f39171e7864a5ebf946ca34fad8fe83a03a`
- `data/landmarks/psl_dictionary/62-professions/4079-teacher.npz` sha256 `4e531ad6296d8ee7809a7b41f6fd855196375fab2b68853b186da93d0c084c48`
- `data/landmarks/psl_dictionary/63-pronouns/4092-all.npz` sha256 `4334c030e0b410641da954f131d8ddb242b358b4cbfe5666dfb0ed241a41a48f`
- `data/landmarks/psl_dictionary/63-pronouns/4106-mine.npz` sha256 `09b84c46c2fd44223cf867929c8d975f3eab01a2d59f311a998d5eeaa6df5feb`
- `data/landmarks/psl_dictionary/63-pronouns/4113-our.npz` sha256 `59e10da889455a6c6c5eb8f616228179e912010d412cd6ee8e9904287c82e16d`
- `data/landmarks/psl_dictionary/63-pronouns/4123-we.npz` sha256 `19ce81b663f1eee847722bb2b82c10328d8e1be5c04ffa2d899db2cf580ef947`
- `data/landmarks/psl_dictionary/63-pronouns/4124-you.npz` sha256 `196e7e7ddcb6a0254bfc1af7adbb487c52da03d7183ccf2b45042723f42b6b5a`
- `data/landmarks/psl_dictionary/65-sentences/4324-how-question.npz` sha256 `7dc525240861fd1aac93ad86c471ca53de10f8dc50e783324de9e65cc7d4c1be`
- `data/landmarks/psl_dictionary/65-sentences/4380-welcome.npz` sha256 `1dccdebd62faca16dc13f953497ba107513f5fd5bbe4e9e76b75c7bab2432bf1`
- `data/landmarks/psl_dictionary/65-sentences/4386-what.npz` sha256 `7f45bda15d57e1d5076d960cf369cad2202c9f36492dd95ef20cc0eaac17f741`
- `data/landmarks/psl_dictionary/65-sentences/4387-when.npz` sha256 `2a4cef7d68df63bcf329536186c2a8fa756e06dfcdcdc4a00b85bf9d2aa362d6`
- `data/landmarks/psl_dictionary/65-sentences/4391-who.npz` sha256 `8b8a8404777fbb6cc83d5c9f6f9bac058d26a3900a75de2966e86f8f13b4c844`
- `data/landmarks/psl_dictionary/72-verbs/4909-come.npz` sha256 `a5364d8043b3da5b48c8a61457281aaa62a30af455a4c9dca49a6e2deb94af30`
- `data/landmarks/psl_dictionary/72-verbs/4981-do.npz` sha256 `c6a94a9ea7a29a545b3ec5fade40bdb3b116a6a1d24b916d70a7c4f538ef704a`
- `data/landmarks/psl_dictionary/72-verbs/5058-give.npz` sha256 `cc66c8b15c15ee21bccb14c58f0ad25ba8c581a2b86cc5eb1c898e9351a84f1f`
- `data/landmarks/psl_dictionary/72-verbs/5059-go.npz` sha256 `73537b38e4fec7c68f8e489d6ea1bf993f317b52dcf75c91be253c8382a6ad00`
- `data/landmarks/psl_dictionary/72-verbs/5071-help.npz` sha256 `d5f9cf026fcf2389cbecbb19ddb7fa20c58b4a0530fa38719d8298dd79ee3705`
- `data/landmarks/psl_dictionary/72-verbs/5124-make.npz` sha256 `41e6eba3c5b05376d6375a897d083fafd088288e2986c66cc5414fce7d677cba`
- `data/landmarks/psl_dictionary/72-verbs/5312-wait.npz` sha256 `88d12f36fe11a9019ac56ed1e717a7a37fd4d09ee523bc9706631c298a7f641b`
- `data/landmarks/psl_dictionary/72-verbs/5314-walk.npz` sha256 `4a8436932e57395ab7e9afc5b6ae664fb15d6ff18c49017353a4d3221293a238`
- `data/landmarks/psl_dictionary/72-verbs/5322-work.npz` sha256 `409ec6bf81e2ed8aeffed4888f24f49eccde03dddcbbc0380d7fd75ed0d4e181`
- `data/landmarks/psl_dictionary/72-verbs/8046-start.npz` sha256 `e57d94fc35d075dd79a88128dcb844aa23708f81c5cb44cb2fe23542365d8b1a`
- `data/landmarks/psl_dictionary/72-verbs/8102-see.npz` sha256 `96c9fa81a8a005348ae7a0d69ee90e784f382e85886d7ceee4c37789c8879a43`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0.json` sha256 `13beb0e64c91399091f2e1dc99405b02bd799fc6bfecd4bdebb69317b554ae0a`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__pred.csv` sha256 `be80c34e99d77a9b4b391817f9bbfcc35964d7b0bec4db5cbd83c9d3133e91f2`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__logits.npy` sha256 `5a18115cbc0fc9979586889e9c03729381c18048d531e55ac8e210f1366b7c76`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__hassan__pred.csv` sha256 `78e1a46b61f906d5659cb97d9d618b826a1c66896722217958232e9339e2b654`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__hassan__logits.npy` sha256 `11f5e05941c68785064ad48668098f646d27bf4a26409352e978d552341e2e4f`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__paksign__pred.csv` sha256 `b3708ebe89e34a352f17a0ac448013418341a98729dda326eaac46c0c3442002`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__paksign__logits.npy` sha256 `92bbf64080556157e39ea2fd0b454a49efcc8753eb45232759dd3cb495ce2698`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__p205__pred.csv` sha256 `44b28ee56bdd8c8903ca063014e283ab26d2bbce998c8f0efaa4b08940fd5ce8`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-0__p205__logits.npy` sha256 `ec8cb5727bcad54256a6b04effb558aa42e57102b3ceac9d15ced9eb0cde135c`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1.json` sha256 `8f78bc8c2fb113fbf021b8c7765f525f6a2292364dc78c321f918bb4c7c37eb5`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__pred.csv` sha256 `9f27f524bfda8c5c0790e281e8a6aeb31592e017e590ebddd9ece4ac18b7d6b9`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__logits.npy` sha256 `23885eb41187099ce1dec94657b10120260a826f76bc47eff805bce106969c52`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__hassan__pred.csv` sha256 `e8a4c63092ceabbe6f31321352d323ff14cd203805944c7578cf782522188bc0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__hassan__logits.npy` sha256 `d9523b2397c6752ac05f788cf76135db74233fe96a172ed16293a2824eacbd7a`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__paksign__pred.csv` sha256 `fe9c9c3301c84a28720391aaa7cb7c3f58751a07725032cdb1c788b3a7940f94`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__paksign__logits.npy` sha256 `7b496b3a3166227c10c5dea180ac3cb952f8be118ef436aa9dd249cbd48552ee`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__p205__pred.csv` sha256 `d537cec2c43844b179124f89edaf0c93239869757bd3be4abcef171f54c7ac6d`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-1__p205__logits.npy` sha256 `568cc08421d5ab049b3528bc6bc388bfa4572619487850c0d4c5e5be7c4fb6a0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2.json` sha256 `018c3662d58922ee1cb7a4332c2a9d31bfb073f9c043a70d3edd636b20149d45`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__pred.csv` sha256 `d29d615bd4cbec790a70ddc2e47588395adecbdc0762152e0ff7829f87b67af0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__logits.npy` sha256 `7c235e1710f10249d69d259c92dee4c7267e76f1ec552f23244511216176d9ca`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__hassan__pred.csv` sha256 `999fea435fc9663ee3c45fbde072c9a2354afa8051daebda2910ce6e29f34281`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__hassan__logits.npy` sha256 `982250f2e3f6ee29e749db107d87f346aa42efd0b17233aa312503abda99030b`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__paksign__pred.csv` sha256 `015b784882735f5e26636dd419d6a0512b4f45ab97042020c0a40c39dcb12af2`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__paksign__logits.npy` sha256 `4193fa6bcb358056c9f6091e421ed6fa950b0c2b80fe8b51272e3caad80f7fa3`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__p205__pred.csv` sha256 `a485e8a7ebfed200b807f60197f596750bf6c71f636e0b54badf83586f5ed840`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-2__p205__logits.npy` sha256 `d8fb351f7aae69c3e75854093655b58d37c940e75f21961fe3b6fc58d39fba8a`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3.json` sha256 `56cdb1167bcf83239e8cc39ff22ccaa713631397a80b5921a41b5e3462ec9dbc`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__pred.csv` sha256 `1533cb8faff0fcfc3329673441780eae9d3de97d5ceb3fe3affbc995d8fd27c0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__logits.npy` sha256 `3a59402a1f100edd93287a71699a01f0c136560bfaf457d9eaa79a9f958d9011`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__hassan__pred.csv` sha256 `e75a7fc18c71d76328ad012db63363a636747493fdab877eee52ee485e46caa8`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__hassan__logits.npy` sha256 `d41370779c90dd65dd0fd3d904d21639f29e884161bc58336df8bda201da4541`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__paksign__pred.csv` sha256 `b7bb7a912a0c797322bcf7e995fd3c2bf0e954d1438fca4a0b43545bf52dbdca`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__paksign__logits.npy` sha256 `11b24a89656cd2f9832b5bdba931a42a6cdadac2090640a606400b6b812e2b1b`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__p205__pred.csv` sha256 `2f961bcbca8cebd3632ce5b8219429d1726a3597c653ec34b4ef5ae56568194f`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-3__p205__logits.npy` sha256 `5a9edd4f11ccebe766a2d204d43767ab92a6df00bcf627f170e0891235fa7360`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4.json` sha256 `79a864a8dec719b7d2c52cfcb6db228bdb371cd2548de2d030ec0d99b23d2020`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__pred.csv` sha256 `3d0e80b985393c547610494d755ace21cca2eb684f3cbedc504566d052d90628`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__logits.npy` sha256 `2e58de4c5419cb581124ce23f269c2eab88f431eb7b21925dc374b6fc0672826`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__hassan__pred.csv` sha256 `bf7d423220dfbf6932ab202d886a87f7ac4a83edb20861ac759ebf2c94a1c988`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__hassan__logits.npy` sha256 `5b7d85a6fd6eae1944163a97ddaaac53034390b8ed7f1827c214e3530ce34431`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__paksign__pred.csv` sha256 `8bdc1bb93b8a75156893ad99ad68690516dbad60179fd1c187ef47aa00e388e6`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__paksign__logits.npy` sha256 `5052e6156c7e5df85fdafb57ed0827cbe1875023990bd841d0888357bdba08b9`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__p205__pred.csv` sha256 `8fab5e0e24c237e264d44ab9c38c6ee889dd8de0ad20416396603720b832dab4`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-4__p205__logits.npy` sha256 `45f2f23c236c468b96e047f7593046e71c6401ba47b5b14dbaf7b4e5f63e06a0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5.json` sha256 `ea81462318552c846ea36091d884d69a7c82b0228242b700c4fc2aca894ea3d9`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__pred.csv` sha256 `25ca916e04cbe8157db3dcf1d7f08eee4877b654fe16c97e8cc98ed0d2661743`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__logits.npy` sha256 `9a8c068f26965864ae2a4591a87ff17d88cff3c3445eb68090231dd16291e910`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__hassan__pred.csv` sha256 `0292ef76a1dd898580846b20300d7284e5f65c416866f471f988fd317b1369ba`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__hassan__logits.npy` sha256 `ecc9c2c87eb9e5b41fb891768a2043b06e8f6504b211850d59625baafbadafdc`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__paksign__pred.csv` sha256 `c0e5db9d88f9533d2df6b868d71404545cfc64d469f455733df418e3aacf1a6d`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__paksign__logits.npy` sha256 `7500230d81e16837c45920424a91e4ed5c1a9f170e2357c99ba3e918d3578de4`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__p205__pred.csv` sha256 `99cd51a548b789c2aaa14ef271be6b92b7e3443380314f1002e0af3e8bac7ea4`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/ctrl__shots-2__seed-5__p205__logits.npy` sha256 `d13907d1f2eb54372ba9214bdaf688d2e2a65aa27e3ae3f293d52772a8cfc1a3`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0.json` sha256 `23d73cf1e6b728f64c53ed6fa3d8e2a6157ee085bfaa1a2340957ec5473920c6`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__pred.csv` sha256 `9d2ee74caa9ad2e6b7d310184558c3c2afa275e0247f6ec8a9ce37b772da9537`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__logits.npy` sha256 `9a002cb308f0e140d24d104c4fe9792aac4c916fbed9190c63e6ceea88e1f114`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__hassan__pred.csv` sha256 `fdaa8545095110f209eed9685f1731741a2f1a72c5c6f728d98b486db2366765`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__hassan__logits.npy` sha256 `63406ce340fa4b3e1518cebc6c01eff5e677b3cc57c6d8492d9401a1995eb4f7`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__paksign__pred.csv` sha256 `d5a7f3fc609eb16f084fcf000d19b944c1626f33680e1b3f776e258a1c9b3139`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__paksign__logits.npy` sha256 `49c4346b456427ef54050c24bdde868e31a0d43cb0e68ed345ae96a3082a62a0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__p205__pred.csv` sha256 `fa22cf974596a13e468109bc25afbbb1532764ee007a9654cacc7fda89dd2370`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-0__p205__logits.npy` sha256 `f5fc26f4bd968e00bcd3de0ef48c592311dd6d980d20b167df099e9724445cf7`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1.json` sha256 `fd78d26f5320719b556aecd64705a6174084b929a2b1966e8dc05df69f4cb069`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__pred.csv` sha256 `41b07837ed9c45772397eb6f1e1d9077af91d4509e23da84bfa3d37194776a41`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__logits.npy` sha256 `d28171c27abf8619035a4ccb7de12a55bc7ff370cb400a10de1ded07a4dcd93e`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__hassan__pred.csv` sha256 `e6dedb24ca2d5ea189dac5ea7d68920179a4f21887bb48fbf3606923b65adf5d`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__hassan__logits.npy` sha256 `70f70e53f1590e0f367805458e09925bee9c0bdc7ca9d99c99b907a06abddbb2`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__paksign__pred.csv` sha256 `055eb84f15373d75560100d901f553dd8c49409d2a6efe351d1ae2703b30a84c`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__paksign__logits.npy` sha256 `b06a72e5983c0579fb168370d140f76bbae7307543d3a1f70ad577e0a5b462c4`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__p205__pred.csv` sha256 `cdd70636f8fab5190de73dd1d9d385c2f865ce9f673abdd505085f18c96b1fec`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-1__p205__logits.npy` sha256 `b345e0611f2538ef56656387fc4a17926333fb154c84085afce5e2d65c028100`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2.json` sha256 `75c88c226eb6af8155375cc4906f3880dae84fe062b9082e470332a58a28b3c0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__pred.csv` sha256 `92fe5639aca07e2f22c5a274d8522ee9b9ebe76a3e06c4ee6390a920c7562de5`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__logits.npy` sha256 `99e62cf68b175b419470c4769867ebc1eb78ec67be7ffd90ecd437bd7a910ea6`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__hassan__pred.csv` sha256 `411f3ea43d9d23e2c8d8b4185a0a68c2aeb1bd10bbed0b1d2695b369f3100fa1`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__hassan__logits.npy` sha256 `ec1c859704a4f0efaccc7116b2cf384036efeff7ad47610c0e77eac09261b163`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__paksign__pred.csv` sha256 `4ed8a64829ef80d6bbd795704f4b0904c36a1aafbd0226b21aa9d84e42eb9cf2`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__paksign__logits.npy` sha256 `2f0586127ead2b12494ddbda4e6375507b449565850d85c1ba69292c374b008a`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__p205__pred.csv` sha256 `1ae32328b923c172944683682b57329b53a453aab6e6b2c5dc0033d6e3e770fe`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-2__p205__logits.npy` sha256 `dd9da51b104b2d175b1a174b9bea9945768772ba2a0e91efdca1492cfebb7bed`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3.json` sha256 `299219c9ccaaeda1b78347eb900022e374820a6363467b3fa1f805ddb66d9eb1`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__pred.csv` sha256 `ee9570beb31eeeef5f0ed5e310593c17d103f24278406d032b20876c706645e9`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__logits.npy` sha256 `a4a5a68c5ccc94c11a8f67b8e812dacb7e5d5e65106f305a7a2166b76c670c8c`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__hassan__pred.csv` sha256 `c8d749e2c1b63c14071d2deac88273d958052ae746535eaa2a020fc81391101b`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__hassan__logits.npy` sha256 `2bdf02c2cfa141064eadea628f161ef66c8aac08f5bb19bd47099e1c82043f47`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__paksign__pred.csv` sha256 `5e2f06549ba7aa53041fdc9590e1f8690300beb148cb1e60ee3a81fc098139fb`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__paksign__logits.npy` sha256 `e01a89f163a0a8e3bc3d62ef12dc0e774395b63c31fc4ce240fc2eabb8185f3d`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__p205__pred.csv` sha256 `f780a29760ae81c7d7d246718bd8f8da434dd3b25aacc14f349cb5355ae346c3`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-3__p205__logits.npy` sha256 `1f6293891fead6304215edd9f2eeda47f01a2d25717fbb02d700c2d2244d3871`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4.json` sha256 `18dba8b8fed9283f0aa632245f340c5541882cdaf564f8105a82583da0f3366e`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__pred.csv` sha256 `aba1975eade956a612e5dcb7ef72d4152e8d18ef711779078fe9ac4b4da29406`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__logits.npy` sha256 `c5cb2e45b3e88db6385f5355444bb9b86414f5ab9cf02c468b5b58d1b8acd36c`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__hassan__pred.csv` sha256 `4e146c47a468755da274c7c31d2150afe1a1ba8780b1bfeb9b7c2ec3ca2fa7bc`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__hassan__logits.npy` sha256 `fa806b61798edd805d90e9cdedae31f6f835667075fcdbe51993d932f4aeeb3b`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__paksign__pred.csv` sha256 `274cb05ee945a1eec971d3f975738e58f810703b2234ebd6ed10f8d75a19b7b0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__paksign__logits.npy` sha256 `ccf3d5061225632dc2857463e75e338aac35c6c3aa3f842588b8bedf822d6227`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__p205__pred.csv` sha256 `ffd01efdcf7dd2d69d3d9f99b207ff5dfe2feef5709dc4f0a1cdacb8f23ec893`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-4__p205__logits.npy` sha256 `faae8ce5d2005cb44b866815f342ef4b76b473d52e40f01f467d16d5def8cf0e`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5.json` sha256 `52c7849b5ac1b7f6b17b94922633d3fe799406a633e841874881becdd72fc44b`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__pred.csv` sha256 `37070072950f98c9180cf6ad1f279884421926d579f916f552421adf426a347b`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__logits.npy` sha256 `2419a9151080cf288dd9e58a590ed78c769e96b6ff419c6ac385498624afe902`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__hassan__pred.csv` sha256 `75f46907f65d44f93622aa58977faf1552fb39e813ec5132b099338271e70fd8`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__hassan__logits.npy` sha256 `1a569f5df916364738a08124f5e5ebdf9174e53640766a73d6fb0f60dead4473`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__paksign__pred.csv` sha256 `c72e4aa03102faa3b6a10350468411d2efc41a316da0ae4a0bc047054f43157a`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__paksign__logits.npy` sha256 `f128f75b537d91509318bb9a8d5b1064cad03fbf3a8bc138d0be0f0b1622c3f0`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__p205__pred.csv` sha256 `478cf9bcf9c89d6d3af3e12748bce8cb82d6eb852cfa291984801b8dcb7fd733`
- `results/kaggle_alifsayali_rumooz-rep-ft/results/rep_grid/dup__shots-2__seed-5__p205__logits.npy` sha256 `cb5faef3e78c125e665c98f47323e1838244ddac16de5beb1154e54c16e96045`

## Addendum 2: the scorer stopped at its plan-text gate; one blank line removed (23 Nov 2026, about 21:54 PKT; before any score)

- **Run:** the Kaggle kernel ended at 21:38 PKT. The watcher verified 36 runs x 8 test sets and the frozen checkpoint
  line in the console log.
- **First scorer call (about 22:00 PKT):** "refusing to score: the plan text above Addendum 1 differs from commit
  96bf79d". This gate comes before any result file is read. No ARM.md was written. Nobody has opened a result file.
- **Cause (VERIFIED):** the freeze script left one blank line between the plan text and the Addendum 1 heading. The
  gate compares the two texts exactly, and that blank line counts as plan text: 40,927 characters against 40,926. The
  two texts are equal once that last line break is ignored.
- **Fix:** that one blank line is removed. No word of the plan or of Addendum 1 changes. No frozen file changes. Data,
  code and results are untouched.
- **Then:** the scorer is run again, once.
- **Correction (23 Nov, 21:58 PKT, after the score):** the first scorer call was at 21:53 PKT (the time on its log file), not "about 22:00". The second call wrote `ARM.md` at 21:55 PKT.
