# Learn-to-sign: Software Requirements Specification

Rumooz (FYDP, BSCS, NUST SEECS), learn-to-sign module. Owner: Wania. Version 1.0, 16 Dec 2026, frozen with the
repository tag `v1.0-mid-defense`. Design: [`SDS.md`](SDS.md). Tests and the requirement-to-test table:
[`TEST.md`](TEST.md).

## 1. Introduction

### 1.1 Purpose

This document states what the learn-to-sign module must do and how well. It is the reference for the design
(SDS) and the tests (TEST): every requirement below has an id that the test document traces to test cases.

### 1.2 Scope

Learn-to-sign teaches a hearing adult (a parent or teacher of a deaf child) single Pakistan Sign Language (PSL)
words. The learner watches a real signer (or Waleed's avatar), signs the word to the laptop camera, and the module
says whether the sign was right, using the word model of the sign-to-text module (Ali). Missed signs come back in
spaced review. Everything runs on the learner's own laptop.

In scope: the beginner course (11 chapters, 28 levels, 121 signs in all), single-word signing, feedback on a recorded try, review,
progress in the browser, test recording sessions and the evaluation scripts, and the sign-to-text page that the
same server gives the Rumooz dashboard.

Out of scope (version 1.0): signing whole sentences, continuous signing, feedback on which part of a sign was wrong
(hand shape, place, movement), accounts or a server on the internet, a mobile app, a second (intermediate) course, a teacher
view of a class. The word model itself is the sign-to-text module's and is not changed here.

### 1.3 Definitions

| Term | Meaning |
|---|---|
| PSL | Pakistan Sign Language |
| Sign, gloss | One PSL word; the gloss is its name in the HFAD video list (`content/words.csv`) |
| Try | One recording of the learner signing one word (a few seconds of webcam video) |
| Word model | Ali's recogniser `H5_MIX_front_ALL_27658/model.pt`: body and hand points in, a share for each of 6,420 signs out |
| Verdict | pass, try again, not sure, or no sign (the try did not show a sign) |
| Cut-off | The smallest share the model's first answer needs for a verdict (40 %, Ali's laptop-test value) |
| Checked (graded) word | A word whose tries get a verdict, because the evidence shows the model can judge it (section 3, FR-10) |
| HFAD | Hamza Foundation Academy for the Deaf (Lahore) sign videos, `pk-hfad-1`, CC BY 4.0: the teacher videos |
| Test session | The page opened with `?test=sign` or `?test=non_sign` and `&person=NAME`, so every try is saved with a label |

### 1.4 References

Module README (`../README.md`); Ali's training and test record (`../../sign-to-text/docs/ml/PSL_SENTENCE_PLAN.md`,
Addenda 75 to 78); HFAD dataset (https://github.com/sign-language-translator/sign-language-datasets); Leitner's
spaced-review boxes; MediaPipe Holistic Landmarker.

## 2. Overall description

### 2.1 Product perspective

Rumooz has three modules: sign-to-text (Ali: the word model), text-to-sign (Waleed: the 3D avatar) and
learn-to-sign (this module). Learn-to-sign reuses the other two without copying them: it starts Ali's
`word_predictor.py` with his model file, imports his point extractor settings and his sign-cut rule, and imports
Waleed's avatar player and clips. The Rumooz dashboard (repository root, `start_rumooz.bat`) is served by this
module's server.

### 2.2 Users

| User | Needs |
|---|---|
| Learner: hearing parent, teacher, sibling; no PSL; not technical | Short lessons, a clear model to copy, a plain answer (right, try again), no numbers or jargon |
| Team member or examiner | Run the module from a fresh clone, see the model's answers (`?examiner`), record labelled tests, read results |

### 2.3 Operating environment

Windows 10 or 11 laptop with a webcam; Python 3.12 or 3.13 and Node.js (installed once by `setup.bat`); Chrome or
Edge; CPU only (no GPU); the server listens on 127.0.0.1 only.

### 2.4 Constraints

1. The word model, its sign list and its point format are fixed by sign-to-text (pose 33 + left hand 21 + right
   hand 21 points, x and y, MediaPipe Holistic with the exact model file used in training).
2. The learner's video must not leave the laptop.
3. HFAD videos are CC BY 4.0: credit them where they are shown.
4. The module must run with no internet after set-up.

### 2.5 Assumptions and dependencies

The learner sits facing the camera in normal light. `../sign-to-text/` and `../text-to-sign/` are in the same
checkout. Waleed's avatar clips (team drive) are optional: without them the avatar and the avatar-only words do
not appear.

## 3. Functional requirements

| Id | Requirement |
|---|---|
| FR-01 | The module shows the beginner course as 28 numbered levels in 11 chapters (121 signs in all). Every level can be played; the next level to play is marked and done levels are ticked; "Continue" opens the next level. |
| FR-02 | For each word the module shows the English word, its Urdu, and a teacher: the HFAD video (with slow and replay) or, where the avatar is set up, Waleed's avatar. |
| FR-03 | The learner can show the teacher and the camera as a mirror or not; the choice is remembered. |
| FR-04 | Before a try, a live coach on the camera tells the learner how to sit (in the picture, shoulders and elbows in, centred, hands down) until they are placed like the training videos. |
| FR-05 | The learner records one try in the browser; the try is sent to the local server. |
| FR-06 | Before any scoring, the server checks the try: enough frames, a person in the picture, a hand found, and a hand that rose from rest and came down. A try that fails gets "no sign" and a message saying what to fix (including "you sat too close"), never a verdict on the sign. |
| FR-07 | A try that passes the checks is cut to the sign (Ali's `segment_sign`) before the word model reads it. |
| FR-08 | The word model scores the try over all 6,420 signs. The try passes only when the first answer is the target sign and its share is at least the cut-off; below the cut-off the verdict is "not sure"; another sign at or above it is "try again". Labels the team treats as one sign (`same_sign.json`) count as one. |
| FR-09 | Feedback shows the verdict in words, the teacher beside the learner's own replay, and a way to try again or go on. No percentages are shown to the learner. |
| FR-10 | Only words with evidence that the model can judge them get verdicts: a word is checked unless, at the cut-off, the Wilson 95 % upper bound of its pass rate on people the model never saw is under 80 %, or it was confused with another sign two or more times (`results/word_evidence.csv`), or it has no model label. Other words are copied along with the teacher with the camera as a mirror; nothing is recorded or judged and the learner is not asked to judge. |
| FR-11 | Each level ends with its checked signs again, from memory, in a new order. |
| FR-12 | Signs the learner tried go into spaced review (5 Leitner boxes, gaps 0, 1, 3, 7, 16 days): a pass moves a sign up a box, "try again" sends it to box 1, "not sure" and "no sign" change nothing. Due signs are offered for review. |
| FR-13 | Progress (levels done, review boxes) is kept in the learner's browser; nothing is sent anywhere. |
| FR-14 | Without the word model installed the module still shows lessons and videos, records tries and runs the checks, and says the try was recorded but not scored. |
| FR-15 | A test session (`?test=sign` or `?test=non_sign`, `&person=NAME`) scores every word and saves each try's points with its label and person; `?examiner` shows the model's top five answers, the checks and the timings. |
| FR-16 | The evaluation script scores the labelled tries at every cut-off, per person, with 95 % intervals: correct-sign pass rate, wrong-sign pass rate, non-sign pass rate. |
| FR-17 | For the Rumooz dashboard, the server names the sign in a try with no target word (sign to text), with the same checks, cut and cut-off as a lesson try, and lists Ali's demo words as suggestions. |

## 4. Non-functional requirements

| Id | Requirement | Measure |
|---|---|---|
| NFR-01 | Privacy | The try video is deleted as soon as its points are read; only points (`.npz`) and one log line per try are kept, on the laptop. |
| NFR-02 | Local only | The server binds 127.0.0.1; no request leaves the laptop during a lesson. |
| NFR-03 | Response time | A 3-second try is answered in about 3 s on a laptop CPU (points about 45 ms a frame, model about 70 ms). |
| NFR-04 | Correct signs pass | At the app's cut-off, at least 80 % of correct signs by people the model never saw pass (also per person in the webcam test). |
| NFR-05 | Wrong signs do not pass | At most 5 % of real signs of a different word pass. |
| NFR-06 | Non-signs do not pass | At most 10 % on the held-out still-frame set, and at most 5 % of everyday movements (scratching, fixing hair) in the webcam test. |
| NFR-07 | Usability | One sign per screen, one main button, plain words, no numbers or method on screen; the learner is never told a sign was wrong when the module could not tell (not sure, no sign). |
| NFR-08 | Robustness | A missing model, a model process that dies, an unknown word, or a too-large upload is reported as a message, never a crash. |
| NFR-09 | Maintainability | The word model sits behind one file (`scorer/recogniser.py`); the course is one editable file (`content/lessons.json`); every file path can be moved with an environment variable (`scorer/config.py`); nothing from the other modules is copied. |
| NFR-10 | Installability | A fresh clone runs on Windows with `setup.bat`, `setup_model.bat` and `run.bat` (or the Rumooz root scripts). |
| NFR-11 | Credit | HFAD (CC BY 4.0), Open Peeps (CC0) and the fonts (OFL 1.1) are credited in the README. |

## 5. Use cases

**UC-01 Learn a level.** The learner opens Learn to sign, presses Continue. For each word: the teacher plays; the
coach says how to sit; the learner presses Record and signs; the bottom bar gives the verdict with the teacher and
the learner's replay side by side; the learner tries again or goes on. Words the camera does not check are copied
along, then Next. At the end the checked signs come back from memory, then "Level N done" opens the next level.
Alternatives: no camera or camera blocked (the page says how to allow it); no sign (the bar says what to fix);
not sure (try again, no penalty).

**UC-02 Review.** The learner opens review; due signs are asked from memory; each verdict moves the sign's box.

**UC-03 Record a test session.** The tester opens `/learn?test=sign&person=NAME` (or `non_sign`), plays levels,
and each try is saved with its label. `evaluation/score_tries.py` then writes `results/score_tries.md`.

**UC-04 Sign to text.** From the Rumooz dashboard the user opens Sign to text, signs one word, and reads the word
(English and Urdu), or "not sure" with the closest signs.
