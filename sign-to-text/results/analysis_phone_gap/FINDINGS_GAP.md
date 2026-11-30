# Why are phones harder? The phone-gap diagnostic: findings, 23 Nov 2026

Plan and rules: `docs/ml/PHONE_GAP_PLAN.md` (blind-reviewed, frozen before any score; PakSign plan Addendum 7).
Scorer output: `GAP.md` and `gap_results.json` in this folder. All numbers below are from `GAP.md`.
No model was trained. The six saved control models were scored on the laptop, so every number here is a local
score compared with another local score.

## The question

Model J is right far less often on PakSign (5 people filmed on phones) than on clean video. Is that mostly the
recording set-up (something preprocessing or augmentation could fix), or mostly the people and how they sign?

## Verdict by the frozen rule: CANNOT TELL

| What was measured (PakSign's 11 words, RR) | Value | SE |
|---|---|---|
| The gap: clean clips minus PakSign clips | 0.299 (top-1: 49.8% against 20.2%) | 0.149 |
| Forward: clean clips made phone-like in five ways at once | lose 0.008 (3% of the gap) | 0.020 |
| The same, plus PakSign's elbow position | lose 0.092 (31% of the gap; interval 8% to 102%) | 0.039 |
| Reverse: PakSign clips cleaned (smoothed and cut to the sign) | gain 0.037 (12% of the gap; top-1 20.2% → 25.8%) | 0.035 |

- The forward arm is clearly below half of the gap (z = −1.90). The reverse arm is below half but not clearly
  (z = −1.28). The rule needs both, so the verdict is CANNOT TELL. With elbows counted as set-up: also CANNOT TELL.
- The gap is real on the same words (2.0 SE), so it is not just that PakSign's 11 words are hard ones.

## What the parts show (descriptive; no rule attached)

- **The five simple phone factors cost almost nothing.** Missing-hand frames, shaky points, long rests before and
  after the sign, the phone's framing and its frame rate, each set to PakSign's own measured level: together 0.008 RR
  on the matched words and 0.002 RR on all words. Model J is robust to them.
- **Arm position is the one factor that costs.** Moving the elbows to where PakSign's sit costs 0.045 RR (SE 0.021)
  on the matched words and 0.020 RR (SE 0.008) on all words. From points alone we cannot tell whether PakSign's high
  elbows are posture (people), camera angle or the point-finder.
- **Cleaning the phone clips helps a little, not clearly.** Cutting to the sign gives most of it (+0.031 RR, SE 0.027);
  smoothing the shake gives +0.008; filling short hand gaps +0.011. Four of the five people gain from the cut.

## Reading (Claude's interpretation, not a result)

- The causes that are easiest to fix (shake, lost hands, rests, framing) are not what makes phones hard.
- What is left: how the PakSign people hold their arms, how they form the signs, or set-up effects we could not
  imitate (for example their visible resting hands, which a transform cannot add to a clean clip).
- Two cheap leads for a later, separate plan: cut phone clips to the sign in the app, and add arm-position variety
  to the training augmentation. Neither is proven here, and neither may be tested on PakSign again under this plan.

## How far to trust it

- An independent scorer written from the plan by the reviewer gives the same numbers on the real scores (largest
  difference 6e-17) and the same verdicts (`review_v2/real_crosscheck.py`).
- The test is weak by design and the plan said so before the run: one phone dataset, 5 people, 11 words, and only 26
  clean clips on those words.
- Degrading clean clips can only imitate a phone. The plan's §9 lists what the imitation misses.
- Local half-precision models; HFAD and Hassan have been reused more than 25 times; this was PakSign's sixth scored use.
