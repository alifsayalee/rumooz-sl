# PSL sentence model, stage B: results

Plan: docs/ml/PSL_SENTENCE_PLAN.md, Addendum 7 v2. Written by scripts/psl_sent/b_score_runs.py from the saved run outputs only.

Runs found: 6 of 6.

## Test 1, R1: new sentences [7, 8, 12]

New words: 7: ['see', 'tv'], 8: ['english', 'know', 'speak'], 12: ['hungry'].

| run | S7 content WER / new-word recall | S8 content WER / new-word recall | S12 content WER / new-word recall | average content WER | average new-word recall | full WER pooled | exact: average / pooled | memorised: average / pooled |
|---|---|---|---|---|---|---|---|---|
| B0_seed0 | 87.1% / 31.5% | 100.0% / 0.0% | 105.0% / 0.0% | 97.4% | 10.5% | 87.1% | 0.0% / 0.0% | 0.0% / 0.0% |
| B0_seed1 | 87.1% / 37.1% | 100.0% / 0.0% | 100.0% / 0.0% | 95.7% | 12.4% | 87.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| B1_R1_seed0 | 89.2% / 16.9% | 100.0% / 0.0% | 105.0% / 0.0% | 98.1% | 5.6% | 57.0% | 0.0% / 0.0% | 1.6% / 2.1% |
| B1_R1_seed1 | 94.1% / 12.1% | 100.0% / 0.0% | 145.0% / 0.0% | 113.0% | 4.0% | 59.4% | 0.0% / 0.0% | 18.0% / 23.1% |
| reference: silent (nothing) |  |  |  | 100.0% | | | | |
| reference: best training label (what you ready) |  |  |  | 100.0% | | | | |
| reference: best fixed answer (hungry) |  |  |  | 66.7% | | | | |

**B.5 rule on R1:** per sentence (highest B1 / lowest B0 content WER): S7 94.1% / 87.1%; S8 100.0% / 100.0%; S12 145.0% / 100.0%. B1 below B0 in each sentence: False; average difference -9.0 points (needs at least +10). Verdict: **B1 has not been shown to beat B0 on new sentences.**

## Test 1, R2: new sentences [1, 10, 15]

New words: 1: ['door', 'shut'], 10: ['come', 'house'], 15: ['understand'].

| run | S1 content WER / new-word recall | S10 content WER / new-word recall | S15 content WER / new-word recall | average content WER | average new-word recall | full WER pooled | exact: average / pooled | memorised: average / pooled |
|---|---|---|---|---|---|---|---|---|
| B0_seed0 | 99.1% / 0.9% | 91.7% / 10.0% | 100.0% / 0.0% | 96.9% | 3.6% | 97.5% | 0.0% / 0.0% | 0.0% / 0.0% |
| B0_seed1 | 97.2% / 2.8% | 88.3% / 15.0% | 95.8% / 8.3% | 93.8% | 8.7% | 94.5% | 0.0% / 0.0% | 0.0% / 0.0% |
| B1_R2_seed0 | 103.8% / 0.0% | 91.7% / 12.5% | 113.9% / 0.0% | 103.1% | 4.2% | 103.8% | 0.0% / 0.0% | 9.9% / 11.0% |
| reference: silent (nothing) |  |  |  | 100.0% | | | | |
| reference: best training label (what you hungry) |  |  |  | 116.7% | | | | |
| reference: best fixed answer (door shut) |  |  |  | 66.7% | | | | |

**The rule's numbers on R2 (one B1 seed: a check, not a verdict):** per sentence (highest B1 / lowest B0 content WER): S1 103.8% / 97.2%; S10 91.7% / 88.3%; S15 113.9% / 95.8%. B1 below B0 in each sentence: False; average difference -7.8 points (needs at least +10).

## Test 1, R3: new sentences [4, 13, 14] (sentence 14 is disputed: reported apart, not in the average)

New words: 4: ['ready'], 13: ['go', 'water'], 14: ['go', 'school'].

| run | S4 content WER / new-word recall | S13 content WER / new-word recall | S14 content WER / new-word recall | average content WER | average new-word recall | full WER pooled | exact: average / pooled | memorised: average / pooled |
|---|---|---|---|---|---|---|---|---|
| B0_seed0 | 110.3% / 0.0% | 97.7% / 0.0% | 100.0% / 4.2% | 104.0% | 0.0% | 91.1% | 0.0% / 0.0% | 0.0% / 0.0% |
| B0_seed1 | 110.3% / 0.0% | 97.7% / 0.0% | 100.0% / 2.1% | 104.0% | 0.0% | 94.2% | 0.0% / 0.0% | 0.0% / 0.0% |
| B1_R3_seed0 | 200.0% / 0.0% | 84.1% / 0.0% | 100.0% / 0.0% | 142.0% | 0.0% | 63.4% | 0.0% / 0.0% | 46.6% / 53.8% |
| reference: silent (nothing) |  |  |  | 100.0% | | | | |
| reference: best training label (what you hungry) |  |  |  | 100.0% | | | | |
| reference: best fixed answer (ready) |  |  |  | 50.0% | | | | |

**The rule's numbers on R3 (one B1 seed: a check, not a verdict):** per sentence (highest B1 / lowest B0 content WER): S4 200.0% / 110.3%; S13 84.1% / 97.7%. B1 below B0 in each sentence: False; average difference -38.0 points (needs at least +10).

## Test 1b: psl.org.pk twins of the held-out sentences (listed, no rule)

| run | twin | sentence | repetition | output | word spotting (recall) |
|---|---|---|---|---|---|
| B0_seed0 | fesf/4266-are-you-hungry#r1 | 12 | 1 | (nothing) | 0.0% |
| B0_seed0 | fesf/4266-are-you-hungry#r2 | 12 | 2 | (nothing) | 0.0% |
| B0_seed0 | fesf/4267-are-you-ready#r1 | 4 | 1 | you complete | 50.0% |
| B0_seed0 | fesf/4267-are-you-ready#r2 | 4 | 2 | complete | 0.0% |
| B0_seed0 | fesf/4274-close-the-door#r1 | 1 | 1 | dadi ka khandan | 0.0% |
| B0_seed0 | fesf/4274-close-the-door#r2 | 1 | 2 | dadi ka khandan | 0.0% |
| B0_seed0 | fesf/4277-come-visit-me-sometime#r1 | 10 | 1 | (nothing) | 0.0% |
| B0_seed0 | fesf/4277-come-visit-me-sometime#r2 | 10 | 2 | (nothing) | 0.0% |
| B0_seed0 | fesf/4282-did-you-understand#r1 | 15 | 1 | awkward | 0.0% |
| B0_seed0 | fesf/4282-did-you-understand#r2 | 15 | 2 | lizard | 0.0% |
| B0_seed0 | fesf/4285-do-you-go-to-school#r1 | 14 | 1 | (nothing) | 0.0% |
| B0_seed0 | fesf/4285-do-you-go-to-school#r2 | 14 | 2 | (nothing) | 0.0% |
| B0_seed0 | fesf/4290-do-you-like-to-watch-tv#r1 | 7 | 1 | (nothing) | 0.0% |
| B0_seed0 | fesf/4290-do-you-like-to-watch-tv#r2 | 7 | 2 | ambassador | 0.0% |
| B0_seed0 | fesf/4291-do-you-speak-english#r1 | 8 | 1 | (nothing) | 0.0% |
| B0_seed0 | fesf/4291-do-you-speak-english#r2 | 8 | 2 | ice cream vendor | 0.0% |
| B0_seed1 | fesf/4266-are-you-hungry#r1 | 12 | 1 | maggot | 0.0% |
| B0_seed1 | fesf/4266-are-you-hungry#r2 | 12 | 2 | you | 50.0% |
| B0_seed1 | fesf/4267-are-you-ready#r1 | 4 | 1 | you complete when | 50.0% |
| B0_seed1 | fesf/4267-are-you-ready#r2 | 4 | 2 | crops | 0.0% |
| B0_seed1 | fesf/4274-close-the-door#r1 | 1 | 1 | (nothing) | 0.0% |
| B0_seed1 | fesf/4274-close-the-door#r2 | 1 | 2 | family tree | 0.0% |
| B0_seed1 | fesf/4277-come-visit-me-sometime#r1 | 10 | 1 | farmhouse | 0.0% |
| B0_seed1 | fesf/4277-come-visit-me-sometime#r2 | 10 | 2 | (nothing) | 0.0% |
| B0_seed1 | fesf/4282-did-you-understand#r1 | 15 | 1 | (nothing) | 0.0% |
| B0_seed1 | fesf/4282-did-you-understand#r2 | 15 | 2 | (nothing) | 0.0% |
| B0_seed1 | fesf/4285-do-you-go-to-school#r1 | 14 | 1 | (nothing) | 0.0% |
| B0_seed1 | fesf/4285-do-you-go-to-school#r2 | 14 | 2 | pickles | 0.0% |
| B0_seed1 | fesf/4290-do-you-like-to-watch-tv#r1 | 7 | 1 | (nothing) | 0.0% |
| B0_seed1 | fesf/4290-do-you-like-to-watch-tv#r2 | 7 | 2 | (nothing) | 0.0% |
| B0_seed1 | fesf/4291-do-you-speak-english#r1 | 8 | 1 | (nothing) | 0.0% |
| B0_seed1 | fesf/4291-do-you-speak-english#r2 | 8 | 2 | ice cream vendor | 0.0% |
| B1_R1_seed0 | fesf/4266-are-you-hungry#r1 | 12 | 1 | digital signal | 0.0% |
| B1_R1_seed0 | fesf/4266-are-you-hungry#r2 | 12 | 2 | you | 50.0% |
| B1_R1_seed0 | fesf/4290-do-you-like-to-watch-tv#r1 | 7 | 1 | actual | 0.0% |
| B1_R1_seed0 | fesf/4290-do-you-like-to-watch-tv#r2 | 7 | 2 | actual | 0.0% |
| B1_R1_seed0 | fesf/4291-do-you-speak-english#r1 | 8 | 1 | false | 0.0% |
| B1_R1_seed0 | fesf/4291-do-you-speak-english#r2 | 8 | 2 | agreeable | 0.0% |
| B1_R1_seed1 | fesf/4266-are-you-hungry#r1 | 12 | 1 | flea | 0.0% |
| B1_R1_seed1 | fesf/4266-are-you-hungry#r2 | 12 | 2 | flea | 0.0% |
| B1_R1_seed1 | fesf/4290-do-you-like-to-watch-tv#r1 | 7 | 1 | audiology | 0.0% |
| B1_R1_seed1 | fesf/4290-do-you-like-to-watch-tv#r2 | 7 | 2 | cockroach | 0.0% |
| B1_R1_seed1 | fesf/4291-do-you-speak-english#r1 | 8 | 1 | ice cream shop | 0.0% |
| B1_R1_seed1 | fesf/4291-do-you-speak-english#r2 | 8 | 2 | france | 0.0% |
| B1_R2_seed0 | fesf/4274-close-the-door#r1 | 1 | 1 | pantry | 0.0% |
| B1_R2_seed0 | fesf/4274-close-the-door#r2 | 1 | 2 | pantry | 0.0% |
| B1_R2_seed0 | fesf/4277-come-visit-me-sometime#r1 | 10 | 1 | racecourse park (lahore) | 0.0% |
| B1_R2_seed0 | fesf/4277-come-visit-me-sometime#r2 | 10 | 2 | deadline | 0.0% |
| B1_R2_seed0 | fesf/4282-did-you-understand#r1 | 15 | 1 | opinion | 0.0% |
| B1_R2_seed0 | fesf/4282-did-you-understand#r2 | 15 | 2 | fenugreek powder | 0.0% |
| B1_R3_seed0 | fesf/4267-are-you-ready#r1 | 4 | 1 | you complete | 50.0% |
| B1_R3_seed0 | fesf/4267-are-you-ready#r2 | 4 | 2 | fearsome | 0.0% |
| B1_R3_seed0 | fesf/4285-do-you-go-to-school#r1 | 14 | 1 | diamond jewellery | 0.0% |
| B1_R3_seed0 | fesf/4285-do-you-go-to-school#r2 | 14 | 2 | idiom | 0.0% |

## Test 2: known sentences, held-out clips (B1 doing better here is expected, not a finding)

| run | clips | content WER | full WER | exact |
|---|---|---|---|---|
| B1_R1_seed0 | 102 | 4.8% | 2.9% | 93.1% |
| B0_seed0 on B1_R1_seed0's test-2 clips | 102 | 98.7% | 94.0% | 0.0% |
| B0_seed1 on B1_R1_seed0's test-2 clips | 102 | 98.2% | 93.5% | 0.0% |
| B1_R1_seed1 | 102 | 4.0% | 3.1% | 95.1% |
| B0_seed0 on B1_R1_seed1's test-2 clips | 102 | 98.7% | 94.0% | 0.0% |
| B0_seed1 on B1_R1_seed1's test-2 clips | 102 | 98.2% | 93.5% | 0.0% |
| B1_R2_seed0 | 108 | 5.5% | 3.2% | 90.7% |
| B0_seed0 on B1_R2_seed0's test-2 clips | 108 | 95.7% | 91.6% | 0.0% |
| B0_seed1 on B1_R2_seed0's test-2 clips | 108 | 97.3% | 91.0% | 0.0% |
| B1_R3_seed0 | 109 | 4.5% | 2.7% | 90.8% |
| B0_seed0 on B1_R3_seed0's test-2 clips | 109 | 95.1% | 92.0% | 0.0% |
| B0_seed1 on B1_R3_seed0's test-2 clips | 109 | 97.0% | 90.9% | 0.0% |

## Test 3: psl.org.pk sentences, word spotting against the guessed content words (rough)

| run | all clips: recall / precision | twins: recall / precision | others: recall / precision |
|---|---|---|---|
| B0_seed0 | 0.4% / 1.5% | 1.8% / 8.3% | 0.3% / 1.2% |
| B0_seed1 | 0.4% / 1.4% | 3.6% / 13.3% | 0.2% / 0.7% |
| B1_R1_seed0 | 1.9% / 4.3% | 5.4% / 13.6% | 1.7% / 3.9% |
| B1_R1_seed1 | 0.8% / 2.0% | 0.0% / 0.0% | 0.9% / 2.1% |
| B1_R2_seed0 | 1.2% / 2.8% | 8.9% / 25.0% | 0.8% / 1.8% |
| B1_R3_seed0 | 1.0% / 2.4% | 3.6% / 8.7% | 0.9% / 2.0% |

## Test 4: HFAD real sentences (development) and test 5: second repetitions of dictionary words

| run | test 4 WER | test 4 exact | test 5 right |
|---|---|---|---|
| B0_seed0 | 76.9% (60/78) | 0/30 | 65.0% (195/300) |
| B0_seed1 | 73.1% (57/78) | 0/30 | 70.7% (212/300) |
| B1_R1_seed0 | 69.2% (54/78) | 0/30 | 83.7% (251/300) |
| B1_R1_seed1 | 66.7% (52/78) | 1/30 | 81.0% (243/300) |
| B1_R2_seed0 | 71.8% (56/78) | 0/30 | 81.0% (243/300) |
| B1_R3_seed0 | 73.1% (57/78) | 0/30 | 83.0% (249/300) |

## Twin table (configs/psl_sent/fesf_cslr_twins.csv, matched by English words; check by hand)

| CSLR sentence | psl.org.pk | score | used |
|---|---|---|---|
| 1 Close the door | 4274 Close the door | 1.0 | 1 |
| 2 Did you eat the food? | 4280 Did you eat? | 0.5 | 0 |
| 2 Did you eat the food? | 4308 Have you eaten? | 0.5 | 0 |
| 3 Do you want to drink a soft drink? | 4293 Do you want a soft drink? | 1.0 | 1 |
| 4 Are you ready? | 4267 are you ready? | 1.0 | 1 |
| 5 Did you pass or fail? | 4281 Did you pass or fail? | 1.0 | 1 |
| 6 Do you use a hearing aid? | 4292 Do you use a hearing aid? | 1.0 | 1 |
| 7 Do you want to watch the TV? | 4290 Do you like to watch TV? | 0.5 | 1 |
| 8 Do you know how to speak English? | 4291 Do you speak English? | 0.5 | 1 |
| 9 Are you deaf and mute? | 4265 are you deaf? | 0.333 | 0 |
| 10 Come visit me | 4277 come visit me sometime | 1.0 | 1 |
| 12 Are you hungry? | 4266 are you hungry? | 1.0 | 1 |
| 13 Can I go to drink water? | 4285 Do you go to school? | 0.25 | 0 |
| 13 Can I go to drink water? | 4300 Go away! | 0.25 | 0 |
| 13 Can I go to drink water? | 4333 I have to go shopping | 0.25 | 0 |
| 14 Do you go to school? | 4285 Do you go to school? | 1.0 | 1 |
| 15 Did you understand? | 4282 Did you understand? | 1.0 | 1 |
