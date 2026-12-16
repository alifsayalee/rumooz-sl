# Learn-to-sign in plain words

For anyone who wants the whole module in one read, and the reason behind every message the learner sees.
Details and numbers: [`SRS.md`](SRS.md), [`SDS.md`](SDS.md), [`TEST.md`](TEST.md).

## What the learner does

1. **Pick a level.** 28 levels in 11 chapters (meeting people, family, food, colours, feelings, school...). All
   levels are open; the next one is marked yellow, finished ones green with a tick.
2. **Learn each sign with the teacher.** One sign per screen: the word in English and Urdu, the teacher on the
   left (a real signer's video, slow and replay buttons; or Waleed's avatar), the camera on the right. A coach on
   the camera says how to sit ("move back so your elbows are in the picture") until it says "You're in the right
   place". The learner presses Record, signs once, and gets the answer in the bottom bar, with their own replay
   beside the teacher.
3. **From memory.** At the end of the level the signs come back in a new order, with only the word shown. The
   learner signs from memory and sees the teacher after the try. Remembering without looking is what makes a sign
   stay.
4. **Review.** Signs the learner got wrong come back sooner (Leitner boxes: 0, 1, 3, 7, 16 days); signs they know
   come back rarely.

## How a try is judged

The browser sends the try to the app on the same laptop. The app turns the video into body and hand points
(MediaPipe, the same settings Ali trained with) and deletes the video. Then:

1. **Checks first.** Is there a person, are the hands seen, did a hand rise from rest and come down, was it not too
   short or too long? If not: **"No sign seen"** and what to fix. Reason: the model always names *some* word, even
   for someone scratching their head, so a try with no sign must never reach it.
2. **Cut to the sign.** Waiting before and after the sign is cut off (Ali's `segment_sign`). Reason: the model
   learned from short clips; with 2 s of waiting added on each side, 31 of 40 signs passed; cut, 40 of 40.
3. **Ali's model** gives a share to each of its 6,420 signs.
4. **The answer:**
   - **Pass:** the model's first answer is the asked sign, with at least 40 % of the share.
   - **Not sure:** the first answer has under 40 %. The app does not say right or wrong when it cannot tell; the
     learner just tries again. 40 % is Ali's own number from his webcam demo (it kept 45 of his 48 right signs).
   - **Try again:** the first answer is a different sign, at 40 % or more.
   - **"You sat too close":** added when the elbows were out of the picture. Measured: the same 40 signs pass 40 of
     40 as filmed and only 12 of 40 when framed like someone close to a laptop.

**Why all 6,420 signs and not only the lesson's words?** If the learner signs "milk" for "water", the model may say
milk 70 %, tea 10 %, water 8 %. Comparing only the lesson's words, water would come first and the wrong sign would
pass. So the asked sign has to win against every sign the model knows. Two names for one sign (father and papa)
count as one.

## Which words the camera checks, and why some are not

The model knows 6,420 signs, most from the PSL dictionary (psl.org.pk), where each word is signed by one person,
so for those words there is no test on a person the model never saw (Ali's plan, `sign-to-text/docs/ml/PSL_SENTENCE_PLAN.md`).
They still count as rivals when a try is judged, but they are not taught. Lessons use only words with an HFAD teacher video (a Lahore school's videos, several signers, free to use): 788 videos. A word is
**checked** only when Ali's tests on people the model never saw show the model can judge it:

- it passed most of those people's correct signs (the 95 % upper bound of its pass rate is at least 80 %), and
- other signs were not taken for it two or more times.

At 40 %, 632 of the 754 tested signs are checked. In the course (all 28 levels together), 88 of the 121 signs are checked. The other 33 are
everyday words with no HFAD video, which only the avatar shows (hello, thank you, yes, please, eat, drink...), or
words the model rejects or confuses. For these the screen says **"Copy the teacher: the camera checks most signs,
but not this one"**, with the camera as a mirror and a Next button. Nothing is recorded and the learner is not asked
to judge their own sign: a beginner cannot tell, and a wrong verdict would teach the wrong thing. The from-memory
round uses only checked signs.

## The teacher: video or avatar

The video is the default. A word can have two correct forms: "new" is two-handed in the HFAD video and one-handed in
the PSL dictionary clip the avatar is built from. The model learned "new" from 17 people, including both forms, so
either can pass; but every accuracy number is on real signers, and the avatar's signs have not been put through the
model yet. Under the avatar the page says: "The camera learned this sign from real signers. If your try does not
pass, copy the Video."

## What is kept, what is shown

- The video never leaves the laptop and is deleted at once; only the points and one log line per try are kept.
- The learner never sees percentages. Team and examiners can add `?examiner` to see the model's top five, the
  checks and the timings, and record labelled tests with `?test=sign&person=NAME` or `?test=non_sign&person=NAME`.
- Progress and review boxes stay in the browser.
- Without the model file the app still checks and records, and says "recorded, not scored".

## How we know it works

- 61 automatic tests, all pass (`results/SUMMARY.md`).
- 853 signs by 8 people the model never saw, at 40 %: 92.3 % of correct signs pass, 0 % of wrong signs, 0 % of
  non-signs (a still person).
- Webcam, 16 Dec: 23 everyday movements by Wania (scratching, fixing hair, rubbing an eye...): 0 passed.
- Not yet: correct signs at a webcam by someone who knows PSL; a usability test with learners; the avatar's signs
  through the model.

## The rest of Rumooz, from the same app

- **Sign to text:** sign any word; the same checks, cut, model and 40 % name it (English and Urdu), or say "not sure"
  with the three closest. The words shown are only suggestions (Ali's demo list).
- **Text to sign:** Waleed's page, unchanged, opened inside Rumooz; "Rumooz" in its corner goes back home.
- Start everything with `start_rumooz.bat`; share a link with `share_rumooz.bat`.
