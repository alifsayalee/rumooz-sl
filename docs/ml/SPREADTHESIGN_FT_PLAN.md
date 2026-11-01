# Spreadthesign PSL clips as an extra signer in fine-tuning (v3, approved 31 Oct 2026)

Written before any training on Spreadthesign data and before any score. It runs only after the FDMSE experiment
(`FDMSE_PRETRAIN_PLAN.md`) has picked the product checkpoint. Ali asked for it on 31 Oct 2026 ("yes plan it") after
the 10-clip check (Claude Notes/memory.md §26). v1 had a blind review by Opus 5.5 (high): "run with fixes". All
fixes are taken into v2 (review log at the end). **Ali approved the plan on 31 Oct 2026** and said that in PSL
"all" = "each one" and "desk" = "bench" are the same signs; v3 takes that in (§2) and changes nothing else.

## 1. Questions

- **Q1 (primary).** Each of our 100 words has one dictionary signer. Does adding **one Spreadthesign (ST) clip per
  word**, by a different person, help recognise **new people**, beyond what **repeating a dictionary clip** gives?
- **Q2 (secondary).** At the same number of clips, is a **second person** worth more than a **second take by the
  same person**? (Take 1 + the ST clip vs take 1 + take 2.) This informs Track B: record more people or more
  repetitions.

## 2. Spreadthesign data (prepared 31 Oct, before any training)

- **Source and terms:** spreadthesign.com lists PSL as "Urdu" (`ur.pk`, media folder 40), with 10,992 PSL videos
  (statistics page, checked 31 Oct). Its terms require permission for research use and downloading. Ali confirmed
  (31 Oct) that the team has written permission covering both.
  - Videos stay on D: (`data/raw/spreadthesign/clips/`, git-ignored).
  - Only extracted points go to Kaggle, as a private dataset. Nothing is public.
  - Cite Spreadthesign / European Sign Language Center.
- **Selection (`configs/spreadthesign_select.csv`):**
  - For each of our 100 words: the ST entry whose English title equals our label and that has a PSL video.
  - Several such entries (english, principal, work, welcome, name): the one whose Urdu gloss matches our dictionary
    sense (principal = پرنسپل, not اہم; name = نام, not نامزد کرنا; work = کام کرنا, our "work" being a verb;
    welcome = خوش آمدید, ours being in "sentences"), lowest id if still tied.
  - "10": the entry titled "10" ("ten" has no video).
  - Near-label matches taken: sharpener → "pencil sharpener", Start → "begin" (شروع کرنا).
  - No PSL video: Urdu, brother, day.
  - Result: **97 of 100 words have an ST clip.**
- **Download and points:** 97 mp4 (5.9 MB total) were downloaded 31 Oct. Points come from
  `scripts/extract_landmarks_v2.py` (legacy Holistic, complexity 2, every frame), the same as our dictionary:
  97 of 97 ok. Clips are 320×240 at 25 fps, 25–116 frames (median 40).
- **Cut to the signing part (`scripts/st_trim.py`; label-free, no test data):**
  - Why: the ST videos are whole clips that start and end with the hands down. Our dictionary takes are cut to
    the sign. Left whole, `st` could win just by showing the model hands-down frames, which several test sets
    have (review H1).
  - Rule: `rumooz_ml.hassan.active_range`, the rule that cut Hassan's clips (wrist distance from the signer's rest
    pose, adaptive threshold), with:
    - the rest pose pooled per ST signer;
    - pick "span" and **no padding**;
    - a cut keeping under 40% of the clip falls back to the whole clip ("here" and "new": low signs whose hands
      stay near rest).
  - Rest-frame share (both wrists below the elbows): **ST whole 39.9% → ST cut 9.9%; our dictionary take 1 11.5%.**
    Hassan's 0.15 s padding would have left 28%.
  - Kept: median 65% of frames, 26 frames (≈1.0 s). Our dictionary takes are ≈2.3 s, so the ST signers sign
    faster or more tightly. That is a person difference, left as it is.
  - Every cut was checked by eye on the activity plot (`data/qc/spreadthesign/trim.png`).
- **Signers:** checked by eye on face crops (`data/qc/spreadthesign/faces.png`). There are **2 people**:
  - one man, in 79 clips (with glasses in most, without in some; the same face);
  - one woman, in 18 clips.
  - **Neither is HFAD's signer or Hassan.** These two appear in the sheet only for this identity check. Neither ST
    person appears among our dictionary signers in the comparison sheets.
  - PakSign has no video, so it cannot be checked (§9).
- **Same-sign check:** by Claude, by eye, before any training, with no test data looked at. Each sheet shows 3
  frames of our dictionary take 1 next to 3 frames of the ST clip with points drawn
  (`data/qc/spreadthesign/compare_01..10.png`).
  - **same: 73 words.**
  - **variant: 24** (same meaning, visibly different place, movement or hands): Airplane, elephant, timetable,
    english, fail, student, teacher, boy, girl, here, year, today, minute, give, help, work, wait, do, easy,
    difficult, wrong, people; and all, desk (see the next point).
  - **all and desk:** v2 flagged them `other_meaning` (ST glosses ہر ایک "each one", one raised index finger; and
    بینچ "bench"). Ali said these are the same signs in PSL (31 Oct). Their forms still differ from our dictionary
    takes (all: two open hands sweeping vs one index finger; desk: two flat hands vs one hand rising), so they are
    used and flagged `variant`.
  - `same` and `variant` are used (**97 words**). The 3 words without a video get a dictionary
    take instead (§4).
  - The flags are frozen with the plan. Results split by flag are descriptive only.
  - Claude is not PSL-fluent: the flags are a coarse filter. An independent check (§3) agrees with them (it ranked all
    and desk far down, median rank 79 of 100, consistent with a different form).

## 3. Measurements made while writing (31 Oct 2026; no test data used unless stated)

- **Hands found** while the hand is raised (wrist above elbow): ST 88% (2,310 / 2,628 frames), our dictionary
  videos of the same words 93% (13,845 / 14,875). Enlarging the video 2× gave no clear gain on 10 clips.
- **How close each ST clip (whole) is to our dictionary:** rank of the right word among our 100, using a
  nearest-template matcher on the dictionary takes (hand path + handshape, `scripts/analysis/signer_variation.py`).

  | Flag | Clips | Top-1 | Top-5 | MRR | Median rank |
  |---|---|---|---|---|---|
  | same | 73 | 26% | 47% | 0.37 | 8 |
  | variant | 22 | 9% | 18% | 0.14 | 29 |
  | all, desk (v2: other_meaning; now variant) | 2 | 0% | 0% | 0.01 | 79 |

  For scale, HFAD scored MRR 0.29 with the same matcher (test data, signer-variation probe of 30 Oct). The earlier
  10-clip check also compared against HFAD. That comparison motivated running this experiment, but chose no clip.
- **Seed noise of an arm contrast**, used for the floor in §6: PakSign Version B grid, `pak_dup` − `pak_ctrl` on
  the §5 summary. Per-seed d = −0.0196, −0.0425, −0.0357; single-seed contrast variance 0.000139 (SD 0.0118).
- **Detectable effect** with the §6 machinery, on that contrast as a proxy:
  - crossed bootstrap SE 0.0138, seed SE (6 seeds, floor) 0.0048, total SE 0.0147;
  - **threshold 1.645 SE ≈ 0.024 MRR**, and 80% power needs a true effect of about **0.036 MRR**.

## 4. Arms (one fine-tuning grid; everything else fixed)

- **Common to all arms:** the product checkpoint chosen by the FDMSE plan (J, or J2 seed 0 if it wins), M5 rung C,
  200 epochs, **seeds 0–5**.
- **Grid:** `configs/experiments/st/st_grid.yaml`, copied from `fdmse_grid.yaml` except name, out_dir, shots
  ([0, 2]) and conditions. It sits in a subfolder because the frozen PakSign guard scans only
  `configs/experiments/*.yaml`; the recursive guard in `tests/test_fdmse.py` still covers it.

| Arm | Training clips per word | Extra list (`extra_train` name) | Use |
|---|---|---|---|
| `ctrl` | 2-shot dictionary takes | none | reproduction gate; st − ctrl |
| `dup` | 2-shot takes + take 1 again | `configs/st_dup_takes.csv` (`st_dup`) | Q1 control |
| `st` | 2-shot takes + the cut ST clip (the 3 non-ST words: take 1 again) | `configs/st_train.csv` (`st_train`) | Q1 |
| `pair` | shots 0 + take 1 + take 2 | `configs/st_pair.csv` (`st_pair`) | Q2 control |
| `mix` | shots 0 + take 1 + the ST clip (non-ST words: exactly `pair`'s two clips) | `configs/st_mix.csv` (`st_mix`) | Q2 |

- **Clip counts match:**
  - `dup` and `st`: one extra clip per word each. The 9 words whose 2-shot draw is deduplicated to a single take
    (Four, Good, House, See, Six, Start, Tomorrow, Week, do) have 1 + 1 clips in both.
  - `pair` and `mix`: exactly 2 clips per word, 200 each. The 9 deduplicated words have take 1 twice in `pair`, and
    take 1 + ST in `mix`.
  - `pair` / `mix` use a fixed take 1 instead of a random 1-shot draw, so the take choice adds no noise
    (review M4, M5).
- **Lists:** made by `scripts/st_make_sets.py` from the grid's own splitter, overrides and dedupe; it asserts that
  every seed draws the same 2 takes. The dictionary rows loaded through an extra list are identical to the
  training-pool clips (checked by the reviewer: max difference 0).
- **Cost:** 30 runs at about 8 min each on a T4, about 4 h (one Kaggle session).

## 5. Test sets and metric

- **Test sets (3), 7 new people:**
  - HFAD: 1 signer, 100 clips;
  - Hassan: 1 signer, 41 clips, already cut to the sign;
  - PakSign P1–P5: 273 clips, 11 words.
  - No test clip is in training. The scorer checks each run's saved training list by full relative path, and each
    run's `extra_train_hash` against the frozen list.
- **Metric:** reciprocal rank (RR) of the true word among all 100, per clip, averaged over the 6 seeds.
  - Per test set: HFAD and Hassan, the mean over clips; PakSign, the mean over its 5 people of their cell-weighted
    means over words.
  - **Primary summary: the mean of the 3 test sets, each weighing the same** (review H2: PakSign's 5 people share
    11 words and move together).
- **Reuse:**
  - HFAD and Hassan have been scored about 25 times. PakSign has been scored 3 times (Version A, Version B, FDMSE).
  - Differences between arms fixed in advance suffer less from reuse than levels do; the levels are optimistic.
  - The PakSign plan gets a dated Addendum 5 pointing here before the first score.
- **Flag mix per test set:**
  - HFAD: 73 same / 24 variant / 3 without a used ST clip;
  - Hassan: 30 / 9 / 2;
  - PakSign: same = book, come, doctor, night, see, tomorrow, you, good; variant = difficult, fail; none = brother.
- **Secondary (reported, not decisive):**
  - top-1, top-5 and 11-way top-1 on PakSign; all / clean top-1 on HFAD and Hassan; per person;
  - d split by the true word's flag;
  - Hassan's d on its own (the test set already cut to the sign, so the least affected by rest frames);
  - the share of top-1 guesses on the 3 non-ST words in each arm (the over-guessing check from M7).

## 6. Decision rules (written before any run)

- **Effect:** d = st − dup on the primary summary; d_t is the same for test set t.
- **SE_boot:** the SD of d over a **crossed bootstrap** of the paired per-clip differences, 10,000 replicates,
  seed 0. Each replicate:
  - draws the 100 word ids with replacement **once** and applies those counts in every test set;
  - draws PakSign's 5 people with replacement.
  - SE_boot,t is the SD of d_t over the same replicates.
- **Seed noise:** d_s = st_s − dup_s for seed s (the same seeds pair up).
  - σ̂²_seed = max(var(d_0..d_5), 0.000139) / 6, where 0.000139 is the floor from §3 (a 6-seed variance still
    has only 5 degrees of freedom).
  - σ̂²_seed,t is the same per test set, with no floor.
- **SE** = sqrt(SE_boot² + σ̂²_seed). SE_t is the same per test set.

**Q1.**
- **HELPED** if d > 1.645 SE, d_t > 0 in at least 2 of the 3 test sets, and no test set has d_t < −1.645 SE_t.
- **HURT** if d < −1.645 SE, d_t < 0 in at least 2 of 3, and no test set has d_t > 1.645 SE_t.
- Otherwise **UNCLEAR**.
- UNCLEAR does not mean "no effect": the design detects about 0.036 MRR reliably (§3), and smaller true gains will
  mostly read UNCLEAR.

**Q2.** e = mix − pair, with the same machinery.
- "A second person beats a second take" only if the HELPED conditions hold for e.
- "A second take beats a second person" if the HURT conditions hold.
- Otherwise "no clear difference".

**Also reported:** st − ctrl, the practical total effect, with the same SE.

**Product decision.** ST clips join the product fine-tuning recipe only if both hold:
- Q1 = HELPED;
- in no test set is `st`'s all-words top-1 below `ctrl`'s by more than 1.645 SE (crossed bootstrap plus seed noise
  on top-1).

Before ST clips enter the product, a PSL-fluent signer reviews the 24 variant words. Either way, recording real
signers stays the plan.

## 7. Code changes (tested locally before packaging; Kaggle code from a clean commit)

1. Written:
   - `scripts/st_trim.py`: cuts the clips and writes start / end into the select CSV;
   - `scripts/st_make_sets.py`: builds the 4 lists.
2. `configs/experiments/st/st_grid.yaml`: 5 conditions, each `extra_train` with its **own name** (review M6:
   `train_grid.py:295` caches extra lists by name).
3. **Smoke test before the freeze:** a local CPU run of `pair` and `mix` with shots 0 for 1 epoch, to check that
   an empty k-shot draw plus the list trains on exactly 200 clips.
   - If shots 0 does not work, Q2 falls back to `ctrl_pad` (2-shot + take 1 again for the 9 deduplicated words)
     against `mix` built on shots 1. The 1-shot take noise is then stated.
4. `scripts/st_stats.py`:
   - computes Q1, Q2, st − ctrl, the product rule and the secondaries;
   - freeze check against this plan's Addendum 1;
   - leak guard by full relative path, plus an `extra_train_hash` check;
   - reproduction gate.
5. Kaggle: one fine-tuning kernel, reusing the `fdmse_kaggle_kernels.py` / `fdmse_kaggle_run.py` pattern.
   - It gets a private dataset with the 97 used ST npz files (points only) and a marker.
   - The run step places them under `<landmarks_root>/spreadthesign/clips/`. The run stops if any is missing
     (`extra_train.py`).
6. Tests (`tests/test_st.py`):
   - the 4 lists have the stated counts; the dup / pair takes are the grid's own; ST rows appear only where
     `use = yes`;
   - `mix` equals `pair` on non-ST words; the extra-list names are distinct;
   - no test clip appears in any list; no config trains on PakSign;
   - the grid equals the FDMSE grid apart from the allowed keys;
   - the scorer is checked on fake grids.

## 8. Guards and freeze

- **Reproduction gate:** `ctrl` seeds 0–2 must match the chosen checkpoint's saved runs **exactly, per seed**
  (J: the PakSign Version B `pak_ctrl` runs; J2: the FDMSE grid's `j2_C` runs). If not, stop.
- **The scorer refuses to run** if any frozen hash differs or a test clip is in a run's training list.
- **Addendum 1 (before the first run)** records:
  - the commit of this text;
  - the hashes of the select CSV, the 4 lists, `st_trim.py`, `st_make_sets.py`, `configs/split_overrides.csv`,
    `configs/extra_variants.csv`, the grid, the scorer, the tests, the 97 used ST npz files and the QC sheets
    (`faces.png`, `compare_*.png`, `trim.png`);
  - the PakSign plan's Addendum 5.

## 9. What this cannot tell

- **Whether many different people would help more.** Very likely they would: PakSign Version B gave +57 points
  11-way with 4 real signers. ST adds 2 people in total.
- **Phone recordings by team signers** decide the product in the end.
- **PakSign vs ST signers:** they can't be compared by face, because PakSign has no video. PakSign's signers are
  non-expert volunteers filmed on iPhones (Naz et al. 2025); ST's are studio signers of the Pakistan team.
  Treated as different people; not verified.
- **What exactly helps:** a gain cannot be split into "different person" vs "different studio / camera / extractor
  quality / signing speed".
- **Claude's same-sign flags** are not a PSL-fluent check.

## Review log (v1 → v2)

Blind review by Opus 5.5 (high), 31 Oct 2026: "run with fixes". Claude re-checked the key measurements.

- **H1, rest frames:** ST whole clips 40% rest vs dictionary takes 11.5% (re-measured: 39.9% / 11.5%). Fixed by
  cutting ST clips (§2), and Hassan is reported separately.
- **H2, the bootstrap treated PakSign's shared words as independent, and the 5-of-7 rule could be met by PakSign
  alone:** now the primary summary weights the 3 test sets equally, the bootstrap crosses words, and the sign rule
  is 2 of 3 with no clearly negative set.
- **M3, 3 seeds give a weak noise estimate and low power:** now 6 seeds, a floor from earlier grids, and the
  detectable effect is stated.
- **M4 / M5, `mix` vs `ctrl` were not count-matched, and the 1-shot take changed with the seed:** now `pair` vs
  `mix` with shots 0 and fixed takes.
- **M6, extra lists are cached by name:** distinct names, plus a hash check in the scorer.
- **L7–L10:** leak guard by full path; freeze list extended; exact per-seed reproduction; Q1 wording ("repeating a
  dictionary clip").

## Change log v2 → v3 (31 Oct 2026, before any training or score)

- Ali approved the plan and said "all" / "each one" and "desk" / "bench" are the same signs in PSL. The 2 ST clips
  are now used, flagged `variant` (their forms differ from our dictionary takes): 97 ST words (73 same, 24 variant),
  3 words without a video. Lists rebuilt with `scripts/st_make_sets.py`. No rule, arm or test set changed.
- Code written and tested (31 Oct): `configs/experiments/st/st_grid.yaml` (J's checkpoint for now; the tests allow
  only J or J2, the same in all 5 conditions), `scripts/st_stats.py`, `tests/test_st.py`, `scripts/st_kaggle_kernels.py`,
  `scripts/st_kaggle_run.py`. Full suite: 277 passed.
- Smoke test (§7 item 3) passed: `pair` and `mix`, shots 0, seed 0, 1 epoch on CPU, each trained on exactly 200 clips.
  The run also scored the test sets, at chance level (top-1 0–5% after one epoch of an untrained head). It was a
  pipeline check only, and no number from it is used.
- Addendum 1 waits for the FDMSE result, which sets the grid's checkpoint.

## Change log before the freeze (1 Nov 2026, before any training on ST data or any score)

- **Checkpoint: J.** The FDMSE plan's frozen rule read Q1 = HURT on 31 Oct (J2 below J on PakSign), so J stays the
  product checkpoint. The grid already names J (`joint_stgcn/joint_stgcn.ckpt`) in all 5 conditions. The reproduction
  reference is PakSign Version B's `pak_ctrl` seeds 0-2.
- **PakSign addendum renumbered 4 → 5** (§5, §8). The PakSign plan's Addendum 4 was used on 31 Oct by the FDMSE
  look-back. The scorer now checks for an Addendum 5 section that points here.
- **One test made independent of the real plan's state** (`test_scorer_refuses_without_addendum_1` now uses a temporary
  unfrozen plan), and a test was added for the Addendum 5 check.
- **Checked:** the Kaggle copy of the landmarks (`alifsayali/rumooz-psl-landmarks`) has the same `parts_manifest.json`
  as `kaggle_upload/rumooz-psl-landmarks/` (sha256 `b8e6a76f…`). The kernel refuses to run unless every landmark file
  matches that manifest in size and sha256, so the scorer's `extra_train_hash` candidates cover the Kaggle run.
- **Independent scorer review** (Opus 5.5 xhigh, 1 Nov), verdict "fix first"; all fixes taken.
  - Its own implementation, written from this plan, matched `st_stats.py` to 4e-16 on 6 fake grids (2 built from
    the real PakSign Version B outputs), with every decision the same. It reproduced §3's floor (0.000139) and the
    real Kaggle `pak_dup` list hash.
  - **Fixes:**
    - non-finite logits are refused (a NaN row would rank the true word first); ties are counted and reported;
    - all 30 runs must share training, loader and selection settings, environment, data and code; ctrl must also
      match the reference runs' training settings;
    - Addendum 1 also freezes the 3 test sets, the Kaggle landmark manifest and J's 21 reproduction reference files;
    - `--freeze-lines` also prints the plan-commit line; a missing reference file is a clean refusal.
  - **Tests added:** non-finite logits, mixed settings, the floor as a maximum, HURT blocked by a clearly positive
    test set, a missing reference file.
  - **Noted, not changed:**
    - the review recomputes §3's SE as 0.0137 / 0.0145 (the text says 0.0138 / 0.0147); these are power figures only;
    - "sha256" in Addendum 1 is taken after CRLF → LF, as in every earlier freeze, so for binary files it can differ
      from `sha256sum`;
    - runs save clip names, not paths: the full-path leak check applies to the frozen lists, and the list hash ties
      each run to its list.
- No rule, arm, list, test set or seed changed.
