# Learn-to-sign: Test Plan and Report

Rumooz (FYDP, BSCS, NUST SEECS), learn-to-sign module. Owner: Wania. Version 1.0, 16 Dec 2026, frozen with the
repository tag `v1.0-mid-defense`. Requirements: [`SRS.md`](SRS.md). Design: [`SDS.md`](SDS.md). The latest
automatic run: [`../results/SUMMARY.md`](../results/SUMMARY.md).

## 1. Plan

| Level | Id | What it checks | How it runs |
|---|---|---|---|
| Unit | UT-nn | One function or rule (checks, decision, recogniser slot, evaluation maths, coach, review, levels) | pytest (`backend/tests`), node test (`frontend/src/lib/*.test.ts`) |
| Integration | IT-nn | Content files against each other, the HTTP API with a stand-in model, the real model through the slot | pytest |
| System | ST-nn | A whole lesson through the server: open, sign every word, non-sign and wrong sign, review | pytest (`test_system_lesson.py`) |
| Quality | QT-nn | The scorer on 853 signs by 8 people the word model never saw | `make_report.py` from `results/unseen_passes.json` |
| Webcam | TC-W1, TC-W2 | Real people at a laptop camera: their correct signs pass, their everyday movements do not | test session in the app, then `evaluation/score_tries.py` |
| Experiment | E-nn | Why the coach and the cut exist: measured effect of framing and rest | `evaluation/framing_ablation.py`, `rest_ablation.py` |
| Manual | M-nn | The page in a real browser | by hand, steps below |

**Run everything:** `learn-to-sign\run_tests.bat` (Windows) runs the Python and web tests and writes
`results/SUMMARY.md`. Environment of the run reported here: Python 3.12, Node 22, Chromium, CPU only; the real word
model (`models/model.pt`) for IT-20 and the webcam test; a stand-in model for the API tests, so they run anywhere.

**Pass criteria:** every UT, IT and ST passes. QT-01 >= 80 %, QT-02 <= 5 %, QT-03 <= 10 % (SRS NFR-04 to NFR-06).
TC-W1: at least 80 % of correct signs pass for each person. TC-W2: at most 5 % of non-signs pass.

## 2. Test cases and results (16 Dec 2026)

Python 48 of 48 with an id pass (53 of 53 tests in all), web 10 of 10, quality 3 of 3.

| Id | Test | Requirement | Result |
|---|---|---|---|
| UT-01 | a sign passes both checks | FR-06 | PASS |
| UT-02 | too short | FR-06 | PASS |
| UT-03 | no body in the picture | FR-06 | PASS |
| UT-04 | no hands found | FR-06 | PASS |
| UT-05 | hands seen but nothing moves is not a sign | FR-06 | PASS |
| UT-06 | a small twitch is not a sign | FR-06 | PASS |
| UT-07 | hands never down asks to start at rest | FR-06 | PASS |
| UT-10 | pass when first and sure | FR-08 | PASS |
| UT-11 | not sure below the cut-off even if first | FR-08 | PASS |
| UT-12 | another sign is try again | FR-08 | PASS |
| UT-13 | full vocabulary, no lesson renormalising | FR-08 | PASS |
| UT-14 | same-sign labels count as one | FR-08 | PASS |
| UT-15 | empty answer is not sure | FR-08, NFR-08 | PASS |
| UT-20 | missing model is reported, not raised | FR-14, NFR-08 | PASS |
| UT-21 | protocol: one line in, one line out | FR-08 | PASS |
| UT-22 | a model process that dies is reported | NFR-08 | PASS |
| UT-30 | outcome at cut-offs | FR-16 | PASS |
| UT-31 | table counts false passes of non-signs | FR-16 | PASS |
| UT-32 | load tries rescores labelled points | FR-15, FR-16 | PASS |
| UT-33 | three rates and the word rule | FR-16 | PASS |
| UT-34 | Wilson range matches the abstract | FR-10, FR-16 | PASS |
| UT-35 | untested is not failed | FR-10 | PASS |
| UT-36 | clip verdicts at a cut-off | FR-10 | PASS |
| UT-37 | results per person with intervals | FR-16 | PASS |
| UT-38 | a learner placed like the training videos is told to record | FR-04 | PASS |
| UT-39 | sitting too close: elbows below the picture | FR-04 | PASS |
| UT-40 | a first pass stays in box 1 and is due again today | FR-12 | PASS |
| UT-41 | passes climb the boxes, a miss falls back to box 1 | FR-12 | PASS |
| UT-42 | not sure and no sign change nothing | FR-12 | PASS |
| UT-43 | a sign never really tried is not due | FR-12 | PASS |
| UT-44 | too far, off to the side, hands up, nobody | FR-04 | PASS |
| UT-45 | levels are numbered across chapters and open one after another | FR-01 | PASS |
| UT-46 | sitting too close is named | FR-06 | PASS |
| UT-47 | a try is cut to the sign | FR-07 | PASS |
| UT-50 | the replay picks the frame shown at a time | FR-09 | PASS |
| UT-51 | bones stay inside the 75-point layout | FR-09 | PASS |
| IT-01 | words.csv is up to date with sign-to-text | NFR-09 | PASS |
| IT-02 | every lesson word has a video and a model label | FR-02 | PASS |
| IT-03 | lesson words have several signers and are not repeated | FR-01 | PASS |
| IT-04 | watch-only videos exist | FR-02 | PASS |
| IT-05 | plain word drops sign-list marks | FR-02 | PASS |
| IT-06 | every lesson word is shown and "checked" follows the evidence | FR-01, FR-10 | PASS |
| IT-10 | course and status | FR-01, FR-14 | PASS |
| IT-11 | reference video only for known words | FR-02, NFR-08 | PASS |
| IT-12 | a try without the model still runs the checks | FR-14 | PASS |
| IT-13 | a try that is not a sign | FR-06 | PASS |
| IT-14 | a try scored by the model | FR-05, FR-08 | PASS |
| IT-15 | an unknown word is refused | NFR-08 | PASS |
| IT-16 | the test session label is logged | FR-15 | PASS |
| IT-20 | the real word predictor answers through the slot | FR-08, NFR-09 | PASS |
| IT-21 | sign to text names the sign without a target | FR-17 | PASS |
| IT-22 | sign to text words to try | FR-17 | PASS |
| IT-23 | links for a shared dashboard | FR-17 | PASS |
| ST-01 | the course opens with every lesson word | FR-01 | PASS |
| ST-02 | one lesson has a reference video for every word | FR-02 | PASS |
| ST-03 | signing every word of the lesson returns feedback | FR-05, FR-09 | PASS |
| ST-04 | a non-sign and a wrong sign in the lesson do not pass | FR-06, FR-08 | PASS |
| ST-05 | a miss in the lesson is due for review | FR-12 | PASS |

Tests without an id (supporting the avatar and top-5 exports): `test_avatar_scores.py` (3), `test_export_top5.py`
(2), all pass.

### Quality on people the model never saw (cut-off 40 %)

| Id | Measured | Threshold | Result |
|---|---|---|---|
| QT-01 | Correct sign passes: 787 of 853 (92.3 %) | >= 80 % | PASS |
| QT-02 | Wrong sign passes (a real sign asked as a different word): 0 of 853 (0.0 %) | <= 5 % | PASS |
| QT-03 | Non-sign passes (the same person's first frame held still): 0 of 853 (0.0 %) | <= 10 % | PASS |

The 853 signs are the 8 people Ali held out of training (`results/w34_top5.jsonl`). At 60 % the correct-sign
passes are 781 of 853 (`results/word_evidence_summary.json`).

## 3. Webcam test (TC-W1, TC-W2)

**Procedure.** The tester runs `start_rumooz.bat`, opens `http://127.0.0.1:8765/learn?test=sign&person=NAME`,
plays Levels 2, 4 and 9 (14 checked words), copying the teacher for each word and recording (Skip in the
from-memory round if the sign is forgotten). Then `?test=non_sign&person=NAME`, Levels 14 and 19: for each word,
an everyday movement instead of a sign (scratching the head, fixing hair or dupatta, rubbing an eye, looking at a
phone, drinking, touching the face, covering a cough). Then, from `learn-to-sign/backend`:
`..\.venv\Scripts\python -m evaluation.score_tries`, which writes `results/score_tries.md`.

**Results.** See section 3.1 (filled from `results/score_tries.md`).

### 3.1 Results (16 Dec 2026, Wania's laptop webcam, evening room light)

| Id | Tester | Tries | Outcome at the 40 % cut-off | Target | Result |
|---|---|---|---|---|---|
| TC-W2 | Wania | 23 everyday movements over 12 words (Levels 14, 17, 19, including the from-memory rounds) | **0 passed** (0 %, 95 % Wilson interval 0 to 14 %): 13 stopped by the checks ("no sign"), 4 "not sure", 6 "try again" | <= 5 % pass | PASS on the point estimate; 23 tries are too few to show the 5 % bound with confidence (the interval reaches 14 %) |
| TC-W1 | none yet | 0 | not run | >= 80 % per person | NOT RUN: the tester has never learned PSL, so her copies cannot stand for correct signs; it needs a PSL signer |

No non-sign passed at any cut-off from 0 % to 90 % (`results/score_tries.md`). A "try again" on a non-sign
means the model named a different word with a share of at least 40 %: not a false pass, but the learner is told
"that looked like a different sign" rather than "no sign seen". The tries are in `results/webcam_test/tries.jsonl`
(session `non_sign`, person `wania`) with their points (`results/webcam_test/*.npz`); no video was kept. Anyone can
score them again: from `backend/`, `python -m evaluation.score_tries --tries ../results/webcam_test`; rescored in a
second environment (Linux, the same model file) it gives the same 0 of 23. Median time from
upload to answer: 5.0 s for these 5- to 6-second tries on the laptop's CPU.

Observed while trying TC-W1 (not scored): sitting close to the laptop, with the elbows out of the picture, her
copies of "you" came back "try again" or "not sure", the case E-01 measures (12 of 40 pass when framed like
that). The live coach asks for the elbows before Record.

## 4. Experiments

| Id | Question | Result | File |
|---|---|---|---|
| E-01 | Does sitting too close hurt? 40 checked HFAD signs as filmed / elbows cut off / framed like a learner close to a laptop | pass 40/40, 34/40, 12/40 | `results/framing_ablation.jsonl` |
| E-02 | Does rest before and after the sign hurt, and does the cut fix it? 40 signs with 2 s rest added each side, whole / cut | pass 31/40 / 40/40 (without added rest: 40/40 both, so the cut costs nothing) | `results/rest_ablation.jsonl` |
| E-03 | Do the checks block real signing? All 788 HFAD videos | 788 of 788 pass the checks | `results/checks/` |
| E-04 | Do the checks stop made-up non-signs? 30 still, 30 hands held up and frozen | 60 of 60 stopped | `results/checks/` |

## 5. Manual checks (16 Dec 2026)

| Id | Steps | Expected | Result |
|---|---|---|---|
| M-01 | Chromium, camera fed with an HFAD "mother" clip; Sign to text, Record | "You signed: mother / ماں" | as expected |
| M-02 | Level 3 in a fresh browser; reach "friend" (not checked) | teacher + camera mirror, "Copy the teacher", Next; no question | as expected |
| M-03 | Dashboard; Text to sign card; click "Rumooz" in its corner | Waleed's page fills the window; the corner returns to the dashboard | as expected |
| M-04 | Wania's Windows laptop: `setup_rumooz.bat`, `start_rumooz.bat`, all three cards; level 1 "hello" with the avatar | each page opens; the avatar signs; the camera try is recorded | as expected |
| M-05 | The freeze commit: learn-to-sign tests; `git diff 5677bc2 -- sign-to-text text-to-sign` (5677bc2 = team main before the dashboard) | 0 failed; the other modules' folders unchanged | 53 of 53 pass; the diff is empty |

## 6. Requirement-to-test table

| Requirement | Tests |
|---|---|
| FR-01 levels | UT-45, IT-03, IT-06, IT-10, ST-01, M-02 |
| FR-02 word and teacher | IT-02, IT-04, IT-05, IT-11, ST-02, M-04 |
| FR-03 mirror | M-01, M-02 (manual) |
| FR-04 live coach | UT-38, UT-39, UT-44, E-01 |
| FR-05 record and send | IT-14, ST-03, M-01, M-04 |
| FR-06 checks before scoring | UT-01 to UT-07, UT-46, IT-13, ST-04, E-03, E-04, TC-W2 |
| FR-07 cut to the sign | UT-47, E-02 |
| FR-08 decision over all signs | UT-10 to UT-15, UT-21, IT-14, IT-20, ST-04, QT-01, QT-02 |
| FR-09 feedback | UT-50, UT-51, ST-03 |
| FR-10 checked words only | UT-34 to UT-36, IT-06, M-02 |
| FR-11 recall from memory | M-02 (manual, level end) |
| FR-12 review | UT-40 to UT-43, ST-05 |
| FR-13 progress in the browser | UT-40 to UT-43 (deck format), M-02 |
| FR-14 without the model | UT-20, IT-10, IT-12 |
| FR-15 test session | UT-32, IT-16, TC-W1, TC-W2 |
| FR-16 evaluation | UT-30 to UT-34, UT-37 |
| FR-17 sign to text for the dashboard | IT-21, IT-22, IT-23, M-01, M-03 |
| NFR-01 privacy | design review: `server/app.py` reads the try in a temporary folder that is deleted; only `.npz` and the log line are kept |
| NFR-02 local only | inspection: `run.bat` and `start_rumooz.bat` bind 127.0.0.1 |
| NFR-03 response time | measured on a CPU with the real model: points about 45 ms a frame; a 2-second try answered in 2.0 s, a 6-second try in 7.0 s (sign to text) |
| NFR-04 correct signs pass | QT-01, TC-W1 |
| NFR-05 wrong signs do not pass | QT-02, ST-04 |
| NFR-06 non-signs do not pass | QT-03, TC-W2, E-04 |
| NFR-07 usability | M-01 to M-04; a learner usability test is not done yet (section 7) |
| NFR-08 robustness | UT-15, UT-20, UT-22, IT-11, IT-15 |
| NFR-09 maintainability | IT-01, IT-20 |
| NFR-10 installability | M-04, M-05 |

## 7. Not tested yet

TC-W1 (correct signs by a PSL signer at a webcam); the avatar's signs shown to the word model
(`evaluation/avatar_scores.py`, needs Waleed's clips); a learner copying the avatar instead of the video; a usability test with learners (tasks and SUS); two or three PSL
users rating the same tries against the module's verdicts; a left-handed signer; poor light; non-sign tries by more
people than the one in section 3.1.
