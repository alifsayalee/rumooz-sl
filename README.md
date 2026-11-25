# Rumooz: Pakistan Sign Language word recognition

Final-year project, BSCS, NUST SEECS (2026–27).

Rumooz is a classroom app for Pakistan Sign Language (PSL). This repository holds the
**recognition model**: it watches a short video of one signed word and says which of
**100 classroom words** it is. The hard part is that it must work for **people it has never
seen**, filmed on a **phone**.

| | |
|---|---|
| **Team** | Muhammad Ali Usman, Muhammad Waleed Younas, Wania Mateen |
| **Advisor** | Dr. Aimal Tariq Rextin |
| **Status** | Model "J" is the current product candidate. Last update: 24 Nov 2026 |
| **Repo** | Private. Code, plans, configs and result summaries. No videos, no datasets, no model files. |

## How it works

```mermaid
flowchart LR
    V["Video of one sign"] --> M["MediaPipe Holistic<br/>finds body and hand points"]
    M --> P["27 points per frame<br/>(nose, eyes, arms, 10 per hand)"]
    P --> J["Model J (ST-GCN)<br/>2.9 M parameters, 5.6 MB"]
    J --> W["Top 3 words<br/>out of 100"]
```

We do not train from zero. PSL has very little public data (about 2 examples per word).
So the model first learns from big sign-language datasets in other languages, then is
taught the 100 PSL words.

```mermaid
flowchart LR
    A["American signs<br/>(Google ISLR, 94k clips)"] --> PRE["Step 1: pretraining<br/>learn how signing looks"]
    I["Indian signs<br/>(INCLUDE, 4k clips)"] --> PRE
    PRE --> FT["Step 2: fine-tuning<br/>learn the 100 PSL words"]
    D["PSL dictionary, psl.org.pk<br/>2 examples per word"] --> FT
    FT --> T["Step 3: test on<br/>people never seen in training"]
```

## Results so far

All numbers are for **signers the model never saw**, with 2 training examples per word.
"Top-1" means the first guess is right, out of 100 words.

**Progress of the model** (new signer "HFAD", the 48 words we are sure are the same sign):

| Step | What changed | Top-1 |
|---|---|---|
| From scratch | No pretraining | 9% |
| M3 | Start from an Indian Sign Language model | 28% |
| M5 | Add augmentation and two-stage fine-tuning | 42% |
| M4 | Pretrain on American signs (much more data) | 56% |
| **J** | **Pretrain on American + Indian signs together** | **65%** |

The rows are separate experiments, not one added to the next: M4 was run without the M5
training tricks, J with them. With the augmentation tricks, the from-scratch model reaches 20%.

**Model J on all 100 words, four different test groups:**

| Test group | How it was filmed | Top-1 |
|---|---|---|
| HFAD (1 signer, 100 words) | Studio, camera on a stand | 44% |
| Hassan (1 signer, 41 words) | Indoor video | 35% |
| PakSign (5 signers, 11 words) | **Phone** | **20%** |
| person205 (1 signer, 100 words), added 23 Nov | Upright video from a PSL dataset. We only have his points, made by the dataset owner | 37% |

The person205 number comes from a newer set of runs (23 Nov). Those same runs gave 45%, 34% and 20%
on the three groups above.

Inside a lesson of 10 words, J's first guess is right about 65% of the time on HFAD and 61%
on Hassan. Lessons made of similar words from one dictionary category score 6–8 points lower
(61% on HFAD, 57% on Hassan).

**What we tried in order to close the phone gap:**

| Experiment | Result | Decision |
|---|---|---|
| Add 40,000 Indian clips (FDMSE, 20 signers) to pretraining | Phone test fell from 20% to about 9% | Not used |
| Add a second signer per word (Spreadthesign, 97 clips) | Studio tests went up, phone test went down. No clear gain overall | Not used |
| Add one new PSL signer (person205, 100 clips) | Hassan went from 37% to 41%, phone test from 21% to 19%. No clear gain overall | Not used in training. Kept as a test signer |
| Train with copies whose elbows are moved at random | The model cared half as much about elbow position, but the phone test did not move (no clear gain) | Not used |
| Add 4 phone-filmed PSL signers for the same words (PakSign) | Held-out phone signer went from 35% to 92% (choosing among 11 words) | **Biggest lever found** |

**The main lesson:** more data from other languages or from studios does not fix phones.
More PSL signers, filmed the way the app will film them, does.

**Why are phones harder? (a test without training, 23 Nov):** we made clean clips look like
phone clips (lost hands, shaky points, long rests, phone framing and frame rate) and they lost
almost nothing: 3% of the gap. Moving the elbows to where the phone signers hold theirs was the
only change that cost accuracy. Cleaning the phone clips won back about 12% of the gap, not
clearly. By the rule fixed in advance the verdict is "cannot tell", but the easy-to-fix causes
are not what makes phones hard.

**Does training with moved elbows help? (23 Nov, 36 trainings):** partly. With three extra
copies of each word whose elbows were moved at random, the cost of the elbow move on clean
clips fell by half. On the phone test this gave no clear gain (+0.006 in reciprocal rank,
where 0.030 was needed), so by the rule fixed in advance it is not added to the recipe. A
second version moved the elbows toward where the phone signers hold theirs and did lift the
phone test (first guess right 21% → 24%), but it was tuned to that test set, so it is a lead
and not a result. Three plain extra copies made the phone test a little worse.

**A lead from the points themselves (24 Nov, not tested yet):** in the phone test set, the two
shoulder points fall onto one point for a few frames (0.5% of frames, in 151 of 1,279 files), and
around those frames the tracker often gives the left side as the right one. One of the two new
PSL signers has the same fault (0.8% of frames, counting both kinds). Our own extractions of the
dictionary, HFAD and Hassan have none. Only 21 of the 273 phone test clips hold such a frame, so
this can be a small part of the phone gap at most; whether it is any part is not known.

**Model J on the phone (24 Nov):** the model now exists as a phone-format file (ONNX, 11.6 MB at
full precision). On a PC it gives the same first guess as the training code on 100 of 100 test
clips and needs about 32 ms for a two-second sign on one processor thread (the PyTorch model
needed 37 ms on the same laptop). **Nothing has been
run on a phone yet:** speed on a phone, and whether the phone's MediaPipe gives the same points as
ours, are open. See `docs/ml/phone_export.md`.

**Limits to keep in mind:** the test sets are small. HFAD and Hassan have been used more than
25 times, so their numbers are optimistic. The PakSign gain came from the same lab, phone and
extraction as the test signer. The same-sign labels were made by a non-signer and still need a
PSL-fluent check.

## How we keep results honest

Each experiment since PakSign follows the same steps:

1. Write the plan and the decision rule **before** any score exists (`docs/ml/*_PLAN.md`).
2. Get the plan reviewed blind, then **freeze** it: the plan records the SHA-256 hash of every script, list and checkpoint.
3. Run on Kaggle GPUs. A watcher downloads and verifies the outputs.
4. Score once with the frozen scorer (`scripts/*_stats.py`). It refuses to run if a hash changed or if a training clip is also a test clip.
5. Write up the result, including when the answer is "it hurt" or "unclear".

Because of the frozen hashes, **do not move, rename or edit** the files listed in the plan
addenda. Add new files instead.

## Repository map

```
rumooz_ml/      the library: landmark format, augmentation, dataset, training, metrics, splits
scripts/        one script per job (crawl, extract, prepare, train on Kaggle, score)
  analysis/     checks and write-ups behind each result
configs/        word lists, same-sign tables, training lists, experiment grids
docs/ml/        plans (frozen, with addenda), reports, research notes, data format spec
results/        result summaries and per-run predictions
  analysis_*/   the findings for each milestone (start here to read results)
  kaggle_*/     what came back from each Kaggle run
tests/          python -m pytest tests -q
data/           manifests and text QC only (videos and landmarks are git-ignored)
```

Where to read each result:

| Topic | File |
|---|---|
| First models (scratch vs Indian) | `results/analysis_m3/FINDINGS.md` |
| American pretraining | `results/analysis_m4/FINDINGS_d.md` |
| Augmentation and fine-tuning recipe | `results/analysis_m5/FINDINGS_M5.md` |
| Model J | `results/analysis_m6_joint/FINDINGS_J.md` |
| A second PSL signer in training | `results/analysis_m7/FINDINGS_M7.md` |
| Independent review of all of the above | `results/analysis_review_trackA/REVIEW_trackA.md` |
| Phone test (PakSign) | `results/analysis_paksign/FINDINGS_PAKSIGN.md` |
| Indian FDMSE data | `results/analysis_fdmse/FDMSE.md` |
| Spreadthesign | `results/analysis_st/ST.md` |
| First new PSL signer (person205) | `results/analysis_hfad_rep/FINDINGS_REP.md` |
| Why phones are harder (no training) | `results/analysis_phone_gap/FINDINGS_GAP.md` |
| Training with moved elbows | `results/analysis_arm_aug/FINDINGS_ARM.md` |
| How differently people sign the same sign | `results/analysis_signer_variation/` |
| Next test: 11 more PSL signers (plan, not run yet) | `docs/ml/HFAD_REP12_PLAN.md` |
| Model J on the phone: export, checks, what the app must do | `docs/ml/phone_export.md` |

## Setup (Windows)

Two Python environments are needed: one for MediaPipe (old API, Python 3.11) and one for
everything else (Python 3.12). See `scripts/setup_env.ps1` and `docs/ml/env_versions.md`.

```
py -3.11 -m venv .venv-extract; .venv-extract\Scripts\pip install -r requirements-extract.txt
py -3.12 -m venv .venv;         .venv\Scripts\pip install -r requirements-core.txt pytest
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements-train.txt
.venv\Scripts\python -m pytest tests -q
```

## Main commands

```
# 1. get dictionary videos and turn them into points
.venv\Scripts\python scripts\crawl_dictionary.py --urls <psl.org.pk word pages>
.venv-extract\Scripts\python scripts\extract_landmarks_v2.py --videos data\raw\psl_dictionary --out data\landmarks\psl_dictionary
.venv\Scripts\python scripts\qc_landmarks.py --npz data\landmarks\psl_dictionary --out data\qc\m1

# 2. train a grid of runs (locally on CPU for a smoke test, on Kaggle for real)
.venv\Scripts\python scripts\train_grid.py configs\experiments\smoke_cpu.yaml

# 3. score a finished grid with its frozen scorer
.venv\Scripts\python scripts\st_stats.py --grid results\<kaggle run>\results\st_grid

# 4. export a trained run for the phone and check the file (needs .venv-export, see docs/ml/phone_export.md)
.venv\Scripts\python -I scripts\phone_export.py --run <run path without suffix> --out models\phone\<name>
.venv-export\Scripts\python -I scripts\phone_check_onnx.py --dir models\phone\<name>
```

Training on Kaggle is described in `docs/ml/kaggle_runbook.md`.

## Data: what is used and what is not in this repo

No videos, landmark files or model checkpoints are stored here. They stay on the team's
machines and in private Kaggle datasets. For the team, a copy of the PSL point files and the
100 dictionary videos is attached to the private release `data-v1` of this repository
(release files, not part of the git history).

| Data | Used for | Terms |
|---|---|---|
| PSL dictionary, psl.org.pk (FESF / Deaf Reach) | Training: the 100 words | Public website. Used with permission |
| HFAD dictionary (sign-language-translator) | Test signer | CC BY 4.0 |
| HFAD dictionary replications, person205 (sign-language-datasets, release v0.0.4; points only) | Test signer | The repository's licence is CC BY 4.0 |
| Hassan videos | Second test signer | Public videos |
| PakSign (Dr. Neelma Naz, NUST) | Phone test, 5 signers | Academic use only. Never public |
| Google ISLR (American) and INCLUDE (Indian) | Pretraining | CC BY 4.0 |
| FDMSE-ISL (Indian) | Pretraining experiment only | Research only. Kept off git and off the cloud drive |
| Spreadthesign | Training experiment only | Used with written permission |

Pictures that show signers' faces are never committed.

## Credits

The model family and the Indian checkpoints come from
[OpenHands](https://github.com/AI4Bharat/OpenHands) (AI4Bharat, Apache-2.0). Body points come
from [MediaPipe](https://github.com/google-ai-edge/mediapipe) Holistic.
