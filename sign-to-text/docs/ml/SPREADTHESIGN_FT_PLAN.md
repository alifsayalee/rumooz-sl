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

## Addendum 1: freeze (1 Nov 2026, before any training on ST data and before any score)

- **Checkpoint: J** (`joint_stgcn/joint_stgcn.ckpt`), chosen by the FDMSE plan's frozen rule on 31 Oct (Q1 = HURT for
  J2). Its hash below is the one frozen in the FDMSE plan's Addendum 2. The scorer checks it in the kernel's console
  log (`--console`).
- **Reproduction reference:** PakSign Version B `pak_ctrl` seeds 0-2
  (`results/kaggle_wania1_rumooz-paksign/results/paksign_grid/`, frozen below).
- **PakSign plan:** its Addendum 5 points here (written with this freeze, in the same commit).
- **Kaggle** (all private, account alifsayali): kernel `rumooz-st-ft` (T4, hard stop 6 h); datasets `rumooz-code-st`
  (code from the commit that adds this addendum), `rumooz-psl-landmarks`, `rumooz-paksign-data`, `rumooz-st-data`
  (the 97 used ST point files + marker) and `rumooz-fdmse-ckpts` (J).
- "sha256" below is the SHA-256 of the file after CRLF → LF (`st_stats.text_sha256`, as `paksign_eval.text_sha256`).
  For binary files it can differ from `sha256sum`.
- **Frozen:** 148 files and the checkpoint.

- `configs/spreadthesign_select.csv` sha256 `6295d60d6655f3364ac07b44a0a11114bab5856ad495dac7226066425ace4b22`
- `configs/st_dup_takes.csv` sha256 `168b7108a390321e9b99657e5d7c8e5115ed79cf983bee81c6b3c5451839e810`
- `configs/st_train.csv` sha256 `74c9f14a66a295fdbeda1f59ca551bc0ea7ce45e2b1353429b00d4b5a10bb75f`
- `configs/st_pair.csv` sha256 `5c14b83056a7d7180ba0bbd589c3ce43c04e8e15bd167048374c25ace092226b`
- `configs/st_mix.csv` sha256 `e26a5d90ca09379ce6a3e272bb1330201f2f28618083f46d27b3c838b97b6aea`
- `scripts/st_trim.py` sha256 `58b59391d8b4e1790331370586687314b3cbdb4068d03efd6debe555309d1c85`
- `scripts/st_make_sets.py` sha256 `95e2d0d35efadfbd3246e9c3b1a52d81657da22d585fb9ca999d045062a7c47c`
- `configs/split_overrides.csv` sha256 `05245da990339cf59d78385897a651ff5e569645bb8746fb416e94c62ba07b4d`
- `configs/extra_variants.csv` sha256 `f64109afe8cf1b04600150a4d761efde7b495f7dd052cbf940a39636c4ca0627`
- `configs/experiments/st/st_grid.yaml` sha256 `2ed31cefe2648bca28ef18a03597ca3aed40cf60931a29a1da1d14ac10ef4709`
- `scripts/st_stats.py` sha256 `a51036cb4a410351b7fc6d70ecd33c3a8df1a942346dc47ed3b7d55f4297bf76`
- `tests/test_st.py` sha256 `af9e641b95bd7bd712107e548624c1d94b08225264c97c1ee6e5e09da4df85c7`
- `data/landmarks/spreadthesign/clips/1015_429879.npz` sha256 `96ea170bf7699278d91d105d1bb9897f60d2094c4459c7846afad420495a844c`
- `data/landmarks/spreadthesign/clips/1052_431195.npz` sha256 `1fdb72fec47606f48487db0eb71b96bb328bcc0dfe7a987609cee8797bc8f6b8`
- `data/landmarks/spreadthesign/clips/1160_430529.npz` sha256 `cd00df202385ffce8cc57e3db54623075357074e291ef16d624f51bc57008bb9`
- `data/landmarks/spreadthesign/clips/1162_430579.npz` sha256 `8407f6796b66dc7087705d5214cf5396936d3c1e446c379dbde3cf08db1383f0`
- `data/landmarks/spreadthesign/clips/1173_429835.npz` sha256 `12a9b4448e64e4d6a455c6db9c548884b1759f396deda84fd8b3996d07443502`
- `data/landmarks/spreadthesign/clips/1175_430552.npz` sha256 `9760faa4253d8df982e83f7ddb11cb451e8160ab9ac19242fbdd005ddb074cae`
- `data/landmarks/spreadthesign/clips/1176_430540.npz` sha256 `291f039206e0cb82ceb245bfc444d4d9fd78e506535ad303fa1795f199be8236`
- `data/landmarks/spreadthesign/clips/1178_429828.npz` sha256 `53e2b919e16dbf776bc31675420753f76b590997218d97c4779314b447e95e58`
- `data/landmarks/spreadthesign/clips/1193_430585.npz` sha256 `2f792f1cd43dbb7869a05e0c3e6d2d7e9ec632bc2771264386da876e032a381a`
- `data/landmarks/spreadthesign/clips/1199_430537.npz` sha256 `f29fff29c623b1876ca3eae85a97d9caabcbc0929422775c9e831609587974dc`
- `data/landmarks/spreadthesign/clips/1273_429719.npz` sha256 `215c43231472effe95c3d731dccc9c36b26e0610f8d6c7e33a79baff3ed0251c`
- `data/landmarks/spreadthesign/clips/1278_430532.npz` sha256 `0889bc21e6cd31309b5a7e4202ec4954e534c892708b1708764ddff2829cd6e6`
- `data/landmarks/spreadthesign/clips/1281_426053.npz` sha256 `7aa133c197940fb24365a78212dbe1d8d396219ed149156df2c91d1bf2e6e658`
- `data/landmarks/spreadthesign/clips/1288_425415.npz` sha256 `9edacf7230c2bf88a9bd296043e6b7c8f7af9ae8b9703b069c0aa0ceeac359b0`
- `data/landmarks/spreadthesign/clips/1289_414561.npz` sha256 `5d3be95e3dafaf3a0388a248f71f8ec18dd8910d7098f11e063bb79b63f965f6`
- `data/landmarks/spreadthesign/clips/1303_424661.npz` sha256 `418db034a849555f6a6d24a57eb3bab2b508d64de4d050d38d9de209ca6d0347`
- `data/landmarks/spreadthesign/clips/1306_430112.npz` sha256 `00de03825992238e514b232189d85f9691e8297d67604fb494e3b9caa9840dac`
- `data/landmarks/spreadthesign/clips/1307_430607.npz` sha256 `88fb87f1a4030aed7d08fa4a3c00fd7e9376ded8251736bc44d6aa6d5af52f4c`
- `data/landmarks/spreadthesign/clips/1313_430113.npz` sha256 `a8febe94bfec2be03c1f04032e93a1f7d269e4e00d7eda31fedb5d4eb489cb24`
- `data/landmarks/spreadthesign/clips/1317_430110.npz` sha256 `97eac155901985bf4fd8e331e47f93746c70cb8f5cbdb7223031943ccc5d9e16`
- `data/landmarks/spreadthesign/clips/1435_427603.npz` sha256 `079ed517f9af68e90dd309558a8a4f15a447a326ffd369372a4c3ea99ea4333f`
- `data/landmarks/spreadthesign/clips/1436_427589.npz` sha256 `f70e5a67c7e8a6397aabe03fba2ce3f184b09cac5daf7548c62a8a7777bc6f8b`
- `data/landmarks/spreadthesign/clips/1437_415682.npz` sha256 `471e6ae71a387bf1312bf9c01e563e8a823a8f73381e6851525fd7021ac43f89`
- `data/landmarks/spreadthesign/clips/1442_429922.npz` sha256 `b8d54c2535b2587ab7f57c68bceae1209632fce5801d281d41ffdc649a872111`
- `data/landmarks/spreadthesign/clips/1446_429924.npz` sha256 `ad4c8146f857be4daef66b34c788f44c07e75d82acb490a07e02c1e3320cdd3e`
- `data/landmarks/spreadthesign/clips/1448_430566.npz` sha256 `50b0fea2e8937756835bad7069fbc22fc3067e30248c23c279bc4fe632ab352a`
- `data/landmarks/spreadthesign/clips/1450_430569.npz` sha256 `9242b56d8addb8fb4f163c296690a369eaf2c1962117a8cca894ab59e342983d`
- `data/landmarks/spreadthesign/clips/1451_430521.npz` sha256 `c82bd39f5156a4336afd291922a2579fb8f58ddcb65596e550fda709d0e673b1`
- `data/landmarks/spreadthesign/clips/1606_430591.npz` sha256 `c992e0585afbf2635c16f3864731b32632f3d09c36f2592e4d6613b1ca2df431`
- `data/landmarks/spreadthesign/clips/1622_429943.npz` sha256 `f9b28987b2fad86a22ab5c12adf7d1ed48d9e29d282e3e774f3c43296a1a7adc`
- `data/landmarks/spreadthesign/clips/162_429466.npz` sha256 `a8a1864c3e8fea5e50a0c97bb5d83eae972638928b22618a11651cc82150af98`
- `data/landmarks/spreadthesign/clips/1650_430590.npz` sha256 `4dbc3b74bebcf143aa8692e795049ffd3834858316b1c7a90325a8d1e016d506`
- `data/landmarks/spreadthesign/clips/1670_429856.npz` sha256 `55120fe69d0c8a5f405ed63a6340e765077454a96d5128ab34a76f77cae15472`
- `data/landmarks/spreadthesign/clips/1696_430124.npz` sha256 `4d5c9d9ecd0367c27e16cbcca67dffe11fff3aecf737a298b90722efd7d560e1`
- `data/landmarks/spreadthesign/clips/1715_429745.npz` sha256 `8e4eca7fa1f6d9d44d4494db73981d6dfd93cc022453de082bbfd0d6e240a7dc`
- `data/landmarks/spreadthesign/clips/1728_429942.npz` sha256 `c60a4c4897f08e5872dab49a762829b311e0b1e63775b5d486683e4a29b1e58a`
- `data/landmarks/spreadthesign/clips/1732_429944.npz` sha256 `f0d5d44e3758454c7bf8cc7f36fc130a91a1f8e47d147dae987207d0adfc0c7b`
- `data/landmarks/spreadthesign/clips/1745_429855.npz` sha256 `2a7826e961633c8c5fd71991eb6cc6d809f242d424eda3ce1cf6fb4d4da171c7`
- `data/landmarks/spreadthesign/clips/248_428559.npz` sha256 `d869d93a46b6f9339dca3cdb9f27b0e18c3a059f2ce4294d670dd7553b5519fd`
- `data/landmarks/spreadthesign/clips/2857_430073.npz` sha256 `ff1ef7bdc85752143737118fdfbcf7aca106fea7efdc20414494a7baa874cbaa`
- `data/landmarks/spreadthesign/clips/2861_430060.npz` sha256 `f184f41468b8164168af6f6262699d5e6fb19c3dcbb1687f39443c9e63802ba4`
- `data/landmarks/spreadthesign/clips/2863_430069.npz` sha256 `83de08b517ae02327603046fc6de214b82abfafc52f477d58cebd46acd34606c`
- `data/landmarks/spreadthesign/clips/2943_431006.npz` sha256 `5e5ac6f64e9d2561bce2a2415f19dc344ba45abfd1d8acca3f78e0aa17a73970`
- `data/landmarks/spreadthesign/clips/3622_431048.npz` sha256 `babb03ffff8ddf64dc86607247672a0970746ceab0865e83539c2aaf6aa86d72`
- `data/landmarks/spreadthesign/clips/3702_409971.npz` sha256 `b11b665d6fcfceb6dcd53111c70228663deb76976d1eda9c422b044124217094`
- `data/landmarks/spreadthesign/clips/3719_428034.npz` sha256 `48cf2e219368d9b5172cbf9de7f5f28d89d4dae6922c3fa6f592c62c4c59c894`
- `data/landmarks/spreadthesign/clips/3957_430563.npz` sha256 `342c25e6e25f543ae482f39139c395b511d9bb0e1612c3c0f152eddcf48574d4`
- `data/landmarks/spreadthesign/clips/4043_411262.npz` sha256 `26d1c36a70dc3298b01dbaedd4a52fad55e2f0c0961265826feff4b94b875616`
- `data/landmarks/spreadthesign/clips/4072_430593.npz` sha256 `2c1afb41f5c8ae2e8519904cdee108cd4c4d3e49171fef1eafd37d2d4313ec92`
- `data/landmarks/spreadthesign/clips/4079_430592.npz` sha256 `1256579c245efdbaf77bdb4cc3bc0516f235de034095658c498b8ab69d1d16e8`
- `data/landmarks/spreadthesign/clips/4092_421020.npz` sha256 `26e52136281e725d70acb1bc3f0e448b1e16c60679ff24a72f9e0fedb2c74aa4`
- `data/landmarks/spreadthesign/clips/4106_409780.npz` sha256 `f8f1b47d54a40492c1085688fa7c6f1272f74edacb93efaf7876b5bb08bd1585`
- `data/landmarks/spreadthesign/clips/4113_428078.npz` sha256 `4f44eb8292d22c5aa2eb1a453100c583f15392970244b5bd4af1bf0b1e420ef4`
- `data/landmarks/spreadthesign/clips/4123_409798.npz` sha256 `4bec21aa3497c8cb70331c9c8a6dc1c3fa87bacb0ced0166e137a9b13af9e714`
- `data/landmarks/spreadthesign/clips/4124_409801.npz` sha256 `6867448ec9aec0d573dc6022b27093ab3f480afe1070d7906d70b8d6eb2db2f7`
- `data/landmarks/spreadthesign/clips/421_431041.npz` sha256 `08c724606feffad604744a02763dc87f9b522e2a35a711eaf89dc68428a260cb`
- `data/landmarks/spreadthesign/clips/4324_428595.npz` sha256 `58f946fb466027eccba55c006cc3abcf511afe18d9a54b015c00e04b19758849`
- `data/landmarks/spreadthesign/clips/435_431902.npz` sha256 `6f7a0bd6e81d0ce75193c46ccf4550dbe07c9beb5bc80b0fe17f3a300edbac1f`
- `data/landmarks/spreadthesign/clips/4380_410947.npz` sha256 `08d25fc270d943b40785ae0e6966447f2b5c7f140476c41e25926b47c09f4e93`
- `data/landmarks/spreadthesign/clips/4386_409800.npz` sha256 `c47cac13ed7ec99d926d9d8863ea9e4776f9e0ba32b2d1b638293b2ab151fef7`
- `data/landmarks/spreadthesign/clips/4387_428594.npz` sha256 `75896a641d436083a0a9792d669ec4173953674f0afa8e727c59b82c44cd8460`
- `data/landmarks/spreadthesign/clips/4391_409808.npz` sha256 `80c946de0284bdce667ef8a64355c3e4d7c2cf3c051701e917a07ad692405db4`
- `data/landmarks/spreadthesign/clips/4909_415731.npz` sha256 `2947e792995a41e1f9a767631ac22fd630ab4a5e5315ee75321a197310752794`
- `data/landmarks/spreadthesign/clips/4981_415755.npz` sha256 `1265852dbd9ffe832a8008d18a5c97657240c9d81b0139b8eec24ab61ab355c6`
- `data/landmarks/spreadthesign/clips/5058_414559.npz` sha256 `4a1e8e735e3bb386ccca3959ea09559893380fd1efb25ec033396f74c867496b`
- `data/landmarks/spreadthesign/clips/5059_409649.npz` sha256 `c80e263d00d8ccce264cf767f66d931cdd8d81144966ef779507476ec9c066eb`
- `data/landmarks/spreadthesign/clips/5071_412980.npz` sha256 `16175fe880d4223b92088c4fdfdc109b88aab90694f0d6075499067735969bf2`
- `data/landmarks/spreadthesign/clips/5124_410773.npz` sha256 `14005d30bc76c92e0e5da0ac4d079b22eaf6a29209592cb2501696232ea3ec97`
- `data/landmarks/spreadthesign/clips/5312_409711.npz` sha256 `dca743cb75c5ac8d1d64cc30a3f238f007e6873e14ca33cbcbbac74f6464b841`
- `data/landmarks/spreadthesign/clips/5314_414568.npz` sha256 `8b1f19ab9f982b92aa78c3e35efbb80d675b29a1c89b2e52023a90b3b1a86a78`
- `data/landmarks/spreadthesign/clips/5322_410689.npz` sha256 `b0e1ed7b9b8812291ff75ca9fd5decf2fb7065800ff53d9011a1b023682c8bd4`
- `data/landmarks/spreadthesign/clips/5456_427421.npz` sha256 `b5b175ccbdd1de5eb31ca766b8cc1d3954a20c25754ffcdfd4ce71980182b15d`
- `data/landmarks/spreadthesign/clips/5478_427788.npz` sha256 `0cd614a3d662fac419f8a53afa6dbb2f416a8a107e8d06504256e9ca814cc34b`
- `data/landmarks/spreadthesign/clips/5539_427419.npz` sha256 `0d7e9114ffd9c2a5698101f48ab654a42ae5f2c3db29434a96ec17d1a3287f85`
- `data/landmarks/spreadthesign/clips/5558_427418.npz` sha256 `e9f949cf3a5a0d8d6f950e874c70f606a60f3b88acdf07dc6473d48e461a31d7`
- `data/landmarks/spreadthesign/clips/5751_423292.npz` sha256 `9f8d2cf0e6febee8450c837c66a551e56bb9652bc8846390f7798b07337511cd`
- `data/landmarks/spreadthesign/clips/5937_427402.npz` sha256 `591c5b46df1702c90d8c7f44c5f1957dfaa4d22ecdf0a0b34946f7847b5ee1e2`
- `data/landmarks/spreadthesign/clips/5990_428362.npz` sha256 `b5cbac57a3a8081222b36fe5278e66158a29bef8c76bd3dffcb88cfca3ed7b6a`
- `data/landmarks/spreadthesign/clips/6006_410078.npz` sha256 `85070fa2376ac1c4fe25a6f19c611ae9975fa3b5077cbd78176316a0fed85e1a`
- `data/landmarks/spreadthesign/clips/600_430595.npz` sha256 `23a38fbdf09fd06433b7b9ca8007ba039e1bdc5ebbf50dfa6ea96aba06dede9f`
- `data/landmarks/spreadthesign/clips/7378_410028.npz` sha256 `a256fb3b849f8d61ecf78d738e1068aa491323a07ef0aa4a1edfdffe4c0622f8`
- `data/landmarks/spreadthesign/clips/7387_411547.npz` sha256 `9f7128b0345857ffacdf0529ab9610c4f3b72ebe89581a0fc0c32609a6a479d7`
- `data/landmarks/spreadthesign/clips/7426_410034.npz` sha256 `768f1098a6d82ad329d0e955e3f50f513aaa4efeaa7650756484087c642761b4`
- `data/landmarks/spreadthesign/clips/742_431486.npz` sha256 `406935128a92f9a2d9ae6dc643db51d2e5293005a8bc0fabe7169fb37eeec525`
- `data/landmarks/spreadthesign/clips/7483_428564.npz` sha256 `67fd172fd9e856866a9d581cd65c5b9ba070c1822495d3f5fe38193c549af75c`
- `data/landmarks/spreadthesign/clips/7598_410419.npz` sha256 `f427070cbe344edc2f98f5da68128bb3c5b8d2a89669797221800ef10babb43e`
- `data/landmarks/spreadthesign/clips/761_420237.npz` sha256 `454db75973897c32237d675d93f89fa6ab4b724c80d15cf3e54055dc23e6d451`
- `data/landmarks/spreadthesign/clips/7708_411573.npz` sha256 `904a13c0ff8c755ef41568add022d15a8edf6a10af8e469f06a870746394584e`
- `data/landmarks/spreadthesign/clips/7764_426293.npz` sha256 `16e689f7b1a7110992213322c8bb4ddf157fea2db80a6e6270748b16e19c0ac2`
- `data/landmarks/spreadthesign/clips/8032_411585.npz` sha256 `0c59a0ae39f88480357791ebc8d264c68b762ab9aca588ef48f65e93ae5b07f1`
- `data/landmarks/spreadthesign/clips/8033_411587.npz` sha256 `05195cf53da495494704f35fdaaee9fed3ee360f48ad43ccddd1ea4b418f2fed`
- `data/landmarks/spreadthesign/clips/8037_427924.npz` sha256 `a6d6b5244644091c9822407a320b48b593f584ad9bca0d7cc54c17ce96562c36`
- `data/landmarks/spreadthesign/clips/8041_430587.npz` sha256 `bf7a2b26b2b03304b160e75a0ac427168ee255e12b7158ce76184062d883ed3e`
- `data/landmarks/spreadthesign/clips/8043_430586.npz` sha256 `f70ef1e9b44037f469d8291fdc1cd71142a4598888884d5358f054636b85718b`
- `data/landmarks/spreadthesign/clips/8046_412932.npz` sha256 `eb6cd9fc43ca1065407d1dc404cdca9f644746e254b5dda68154aaadd17d37b2`
- `data/landmarks/spreadthesign/clips/8060_430520.npz` sha256 `5cc713f9e3fad749cd9897faada7d1ef54ee627c7e2489f1e0dac107721baa78`
- `data/landmarks/spreadthesign/clips/8102_409635.npz` sha256 `20866545198fd89e04ac396421a3d85aa91ea4ad66ba5446008ea73aeb93e1f6`
- `data/qc/spreadthesign/faces.png` sha256 `d31ae5ddbebc7367451c6708ac23276806680a31fcba6949150595bea9e23c70`
- `data/qc/spreadthesign/compare_01.png` sha256 `6fa8e3e59757693c6195853a81dad62af83895331755df8b676c74513ba825e9`
- `data/qc/spreadthesign/compare_02.png` sha256 `2cac7dbf2b3238c5f4839ccb6c7d36ee16847f535e62b74bbba22e0e1ed48b8f`
- `data/qc/spreadthesign/compare_03.png` sha256 `801f7a830b7149d590b917bb700513c37c4d6790595f00eb871d1cd01365af03`
- `data/qc/spreadthesign/compare_04.png` sha256 `6c4adfa6664bf7cb890fc6333eb30b5597e6c68f7d0990c64f7683416d6922db`
- `data/qc/spreadthesign/compare_05.png` sha256 `c038f0f6059f6fce4c9d867aabc075ecef398b5f73612fc71b3f048c1fe1c90f`
- `data/qc/spreadthesign/compare_06.png` sha256 `0743d2c0f6664e0d9bbd336e36db026248e7930d927dd499e4823d726ecd4692`
- `data/qc/spreadthesign/compare_07.png` sha256 `90e0770cd1cefa63bc9ceb7d37848bcd3aade4d5bf591b284ee285ae8d8995b6`
- `data/qc/spreadthesign/compare_08.png` sha256 `5a7248fb46fc3f541e2ea09d61235009ff1a4ab763b052cd56c7d49a1421f802`
- `data/qc/spreadthesign/compare_09.png` sha256 `0254d310c6ef666965f1846ea152c6ed4a04a6aba7bccd1b06a2a5d82146bed8`
- `data/qc/spreadthesign/compare_10.png` sha256 `6d06e0ede7eff497a77720949debe7ff3afe134076e04770312ac2d015635859`
- `data/qc/spreadthesign/trim.png` sha256 `08c3e2fbac00fbfb8de611ed1eee79ec1d64e2bed15cbf5375acf9a19b695343`
- `configs/test_pairs_100.csv` sha256 `d5d88afcdc8c6c432cbef66a55ba4db13f96bfaa5d9fa17cce9d6087d2906ce2`
- `configs/test_subsets.json` sha256 `375cb5affe6f9ba3525e8ae0545791078c830c3afe204b13ecc7b4f3e7263a00`
- `configs/paksign_test.csv` sha256 `bbf42cee4ccf83aa4165808cb03eb8a6637cb511bbe54758cd2c045b8edc7a57`
- `configs/hassan_test_pairs.csv` sha256 `23799217e8c1028dfe2aa8ec6c74c56c86a6dfbb59031d57f832578d98889fd3`
- `configs/hassan_test_subsets.json` sha256 `3fee62d61da1f5dfc17cf2ea684c096fed1c397a5ed7febcd6a9e92e3dbd5b7b`
- `kaggle_upload/rumooz-psl-landmarks/parts_manifest.json` sha256 `0c5cb0e24e8e7c7d5030f5b926942bf4605b1c7e6e64a6d162c29166cf1e8290`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-0.json` sha256 `ecf688724d28df197b97c36b300642339344a76abbed67abdd329b37d8ad543b`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-0__pred.csv` sha256 `0b8bd1ff106dafd3e5118662e036170556812ffab92d1cb6968a33251f8356b8`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-0__logits.npy` sha256 `523b8f415dc862dc3d81b5c4b21a9449b5d5d70674140b5f30dafe6f66804a95`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-0__hassan__pred.csv` sha256 `4644bc52c2fd0760b4bde7bf85f160fac9ca2a7a51262d7da97ba4cd6bbd8747`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-0__hassan__logits.npy` sha256 `d3af4d24b312cf3df16aec01706fee1d7abc676da3ee9368d0dc723ad2e2e2dc`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-0__paksign__pred.csv` sha256 `150f185ea1206971f1d776f48011a2c48bda0d3e301d4bd6620f04c8361c18b4`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-0__paksign__logits.npy` sha256 `3f71f79680a3eacc8878c4bf07d59829401062181e19c82de276dc68e0c80c3a`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-1.json` sha256 `48d93913d96f1818f160ec6bbf0b86bb833a33c916f58351876d8bb62a9a1cdb`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-1__pred.csv` sha256 `001d024deaf44dbf908278739d931a1f6434dca1b5bb26f837a7640ac449044c`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-1__logits.npy` sha256 `9f5214d8d1b44454468f7af63b4add8697d3bdd4b83a575d5a0c42e251f773e2`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-1__hassan__pred.csv` sha256 `910b8d8912131d0f7580fc0fde44b8d41b61e28b0371e46af7e9200a22e4a482`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-1__hassan__logits.npy` sha256 `0ef272dd8038a2f242e374d28db1ca6ec4a091539ebf1d4f7adcccd0b54bd5a3`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-1__paksign__pred.csv` sha256 `9e45621016cea19a127e9963d9f99914f68374ec92120cd4898bac359e26fbc3`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-1__paksign__logits.npy` sha256 `125839a69988c1b218b71cdc80ff1c69003a52383c25a37ba620acac584e6304`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-2.json` sha256 `9942bd0f48589fd27b04dc04462ae3f413380d10b51700b905286e9dbd1dac4c`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-2__pred.csv` sha256 `866f1bdbc72cd6aa80562efba0466124539f664b0fa955a3dd8c41ca09b5c998`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-2__logits.npy` sha256 `f94646e8d117afb4922a4f37516ef6c5e77fe1b71a3485529d9d6f1066b8e221`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-2__hassan__pred.csv` sha256 `6142901b021c0d2c002529217a2f7598c58eefe9b9f01aa988d7f4acba5660f5`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-2__hassan__logits.npy` sha256 `9e2be7f0a0fee22db0791054c9d17a33ff5c8e375bddc28cffa8f2a03bb6a795`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-2__paksign__pred.csv` sha256 `c8d8c4b2f3b96b4f48114a92f501869aa5e14eb758f829fb2f08526399d8d0ae`
- `results/kaggle_wania1_rumooz-paksign/results/paksign_grid/pak_ctrl__shots-2__seed-2__paksign__logits.npy` sha256 `a19dc443aa3cbac7be63413ea5130b8886c15254ffd5b4badce65bead220b8cf`
- plan text frozen at commit `a76097f`
- ckpt `joint_stgcn` sha256 `29404c4248babb48b713e9e9f61929839c038cebc37116b6eb47ac3829e2c382`
