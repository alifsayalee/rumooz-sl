# person205 (first HFAD replication signer): findings, 23 Nov 2026

Plan and rules: `docs/ml/HFAD_REP_PLAN.md` (frozen before the run; Addendum 2 explains the second run).
Scorer output: `REP.md`, `levels.csv`, `rep_results.json` in this folder. All numbers below are from `REP.md`.

## What was asked and what came out

| Question | Result | Verdict by the frozen rule |
|---|---|---|
| Q1. Does the newer point-finder (MediaPipe Tasks) change accuracy on the same videos? | RR −0.015 (threshold 0.013). Top-1: HFAD 45.3% → 43.8%, Hassan 33.7% → 32.5% | The Tasks extractor costs accuracy (a small cost) |
| Q2. How does the current model do on person205 as a new signer? | Top-1 36.8%, top-5 54.5%, RR 0.458 on all 100 words; top-1 60.1% on the 46 words he signs like our dictionary | Descriptive, no rule |
| Q3 (primary). Does adding his 100 clips to training help other people? | RR +0.025 (threshold 0.056). Hassan top-1 37.4% → 41.5%; PakSign top-1 20.6% → 19.3% | UNCLEAR |
| Q5. The same question with every clip on Tasks points | RR +0.020 (threshold 0.059) | UNCLEAR |
| Q4. Does training on Tasks points help on Tasks points? | +0.005 on both groups of test sets | No clear help, no clear cost |

## Decision

**person205 stays a TEST signer.** The plan admits him to training only if Q3 = HELPED. He is now our third
single-signer test set (HFAD-old, Hassan, person205), next to PakSign's five phone signers.

## Things worth knowing

- **HFAD-old jumped from 46.7% to 78.0% top-1 when he joined training. This does not count**, and the plan said so
  in advance: he re-performs the HFAD dictionary, so his clips teach the model HFAD's own sign forms.
- The gain on Hassan was positive in all six seeds (+0.020 to +0.086 RR). The phone test barely changed (top-1 20.6% → 19.3%, RR −0.002). One signer
  and 100 clips are too few to settle it: the plan put the size needed for a clear verdict at about 0.058 RR.
- On the 5 words where his sign is a different sign from our dictionary's, adding him lowered Hassan's score
  (RR −0.52). Five words only, so this is a pointer, not a result.
- His clips are the only training clips where the resting hand is always found. That could be part of any gain
  (plan §8).

## How far to trust it

- The run was made twice. The two runs are bit-identical on all 294 output files (`RUN1_VS_RUN2.md`).
- The reproduction of the older Spreadthesign runs is "approximate", not exact: Kaggle's software changed between
  the two (CUDA 12.8 → 13.0). All contrasts above are inside this grid, so they do not depend on the older run.
- An independent scorer, written from the plan by the reviewer, gives the same 401 numbers (largest difference
  2.2e-16) and the same verdicts (`scorer_review/out_real/indep_real.json`, `compare.json`).
- Limits: one person, one clip per word; HFAD and Hassan have been reused about 26 times and this was PakSign's fifth scored use, so
  levels are optimistic; same-sign labels were made by a non-signer.
