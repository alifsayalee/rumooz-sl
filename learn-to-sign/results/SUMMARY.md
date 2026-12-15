# Learn-to-sign test results (2026-12-15 12:26)

* Unit + integration + system (Python): 39 pass, 0 fail, 0 skipped
* Unit (web): 6 pass, 0 fail, 0 skipped
* Unseen-people scorer: 3 pass, 0 fail

| Test | Result | What |
|---|---|---|
| UT-01 | PASS | a sign passes both checks |
| UT-02 | PASS | too short |
| UT-03 | PASS | no body in the picture |
| UT-04 | PASS | no hands found |
| UT-05 | PASS | hands seen but nothing moves is not a sign |
| UT-06 | PASS | a small twitch is not a sign |
| UT-07 | PASS | hands never down asks to start at rest |
| UT-10 | PASS | pass when first and sure |
| UT-11 | PASS | not sure below cut off even if first |
| UT-12 | PASS | another sign is try again |
| UT-13 | PASS | full vocabulary no lesson renormalising |
| UT-14 | PASS | same sign labels count as one |
| UT-15 | PASS | empty answer is not sure |
| UT-20 | PASS | missing model is reported not raised |
| UT-21 | PASS | protocol one line in one line out |
| UT-22 | PASS | a server that dies is reported |
| UT-30 | PASS | outcome at cut offs |
| UT-31 | PASS | table counts false passes of non signs |
| UT-32 | PASS | load tries rescores labelled points |
| UT-33 | PASS | three rates and the word rule |
| UT-40 | PASS | a first pass stays in box 1 and is due again today |
| UT-41 | PASS | passes climb the boxes, a miss falls back to box 1 |
| UT-42 | PASS | not sure and no sign change nothing |
| UT-43 | PASS | a sign never really tried is not due |
| UT-50 | PASS | frameAt picks the frame shown at a time |
| UT-51 | PASS | bones stay inside the 75-point layout |
| IT-01 | PASS | words csv is up to date |
| IT-02 | PASS | every lesson word has a video and a model label |
| IT-03 | PASS | lesson words have several signers and are not repeated |
| IT-04 | PASS | watch only videos exist |
| IT-05 | PASS | plain word drops sign list marks |
| IT-06 | PASS | demo lessons use only verified words |
| IT-10 | PASS | course and status |
| IT-11 | PASS | reference video only for known words |
| IT-12 | PASS | try without model still runs the checks |
| IT-13 | PASS | try that is not a sign |
| IT-14 | PASS | try scored by the model |
| IT-15 | PASS | unknown word is refused |
| IT-16 | PASS | test session label is logged |
| IT-20 | PASS | real word predictor answers through the slot |
| ST-01 | PASS | the demo course opens with only verified words |
| ST-02 | PASS | one lesson has a reference video for every word |
| ST-03 | PASS | signing every word of the lesson returns feedback |
| ST-04 | PASS | a non sign and a wrong sign in the lesson do not pass |
| ST-05 | PASS | a miss in the lesson is due for review |

| Test | Measured | Threshold | Result |
|---|---|---|---|
| QT-01 | Correct sign passes (people the model never saw, cutoff 40%): 787 of 853 (92.3%) | >= 80% | PASS |
| QT-02 | Wrong sign passes (a real sign of a different word): 0 of 853 (0.0%) | <= 5% | PASS |
| QT-03 | Non-sign passes (the same people's first frame held still): 0 of 853 (0.0%) | <= 10% | PASS |
