# PSL sentence model, stage A: results

Plan: docs/ml/PSL_SENTENCE_PLAN.md v2. Written by scripts/psl_sent/score_runs.py from the saved run outputs only. WER = share of signs wrong, missing or extra (can exceed 100%). Strict counting is the main one; lenient counts forms of one word as the same sign.

Runs found: 13 of 13.
Same point pack in every run: True; same code in every run: True.

## Seed check (arm S, fold 1 (hfad_m1, different framing), seeds 0 and 1, real sentences)

The two seeds differ by 7.7 points (strict; lenient 7.7). Below 10 points: comparisons between arms may be made.

## Q1: how well does each arm read REAL signed sentences of a person it never saw? (test 1)

Pooled over the three folds = 30 clips, 78 signs; one sign is about 1.3 points. The range is over the folds. Below 80.8% means the model reads signs rather than guessing.

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 100.0% | 100.0% | 100.0% | 100.0% (78/78) | 100.0% to 100.0% | 30 / 48 / 0 |
| R | 96.2% | 100.0% | 96.2% | 97.4% (76/78) | 96.2% to 100.0% | 25 / 51 / 0 |
| S | 84.6% | 100.0% | 96.2% | 93.6% (73/78) | 84.6% to 100.0% | 16 / 57 / 0 |
| SM | 76.9% | 92.3% | 96.2% | 88.5% (69/78) | 76.9% to 96.2% | 23 / 46 / 0 |
| reference: always 'that aaia(came)' | 80.8% | 80.8% | 80.8% | 80.8% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient (forms of one word count as the same sign):

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 100.0% | 96.2% | 100.0% | 98.7% (77/78) | 96.2% to 100.0% | 29 / 48 / 0 |
| R | 96.2% | 100.0% | 96.2% | 97.4% (76/78) | 96.2% to 100.0% | 25 / 51 / 0 |
| S | 84.6% | 96.2% | 92.3% | 91.0% (71/78) | 84.6% to 96.2% | 14 / 57 / 0 |
| SM | 76.9% | 92.3% | 96.2% | 88.5% (69/78) | 76.9% to 96.2% | 23 / 46 / 0 |
| reference: always 'that aaia(came)' | 61.5% | 61.5% | 61.5% | 61.5% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Q2: comparisons between arms (test 1, seed 0)

'X beats Y' only if X is lower in all three folds (a tie is not lower), the pooled difference is at least 10 points, AND the paired bootstrap over the 30 clips (10,000 resamples) gives a 95% range of WER(X) - WER(Y) entirely below 0. Note: SM had twice the training time of S.

| X | Y | lower in all folds | pooled diff (points, + = X better) | bootstrap 95% range of X - Y | strict verdict | lenient verdict |
|---|---|---|---|---|---|---|
| W | R | False | -2.6 | +0.0 to +6.4 | cannot tell with 30 clips whether W beats R | cannot tell with 30 clips whether W beats R |
| W | S | False | -6.4 | +1.3 to +12.7 | cannot tell with 30 clips whether W beats S | cannot tell with 30 clips whether W beats S |
| W | SM | False | -11.5 | +5.1 to +18.8 | cannot tell with 30 clips whether W beats SM | cannot tell with 30 clips whether W beats SM |
| R | W | False | +2.6 | -6.4 to +0.0 | cannot tell with 30 clips whether R beats W | cannot tell with 30 clips whether R beats W |
| R | S | False | -3.8 | -1.4 to +8.9 | cannot tell with 30 clips whether R beats S | cannot tell with 30 clips whether R beats S |
| R | SM | False | -9.0 | +2.5 to +15.6 | cannot tell with 30 clips whether R beats SM | cannot tell with 30 clips whether R beats SM |
| S | W | False | +6.4 | -12.7 to -1.3 | cannot tell with 30 clips whether S beats W | cannot tell with 30 clips whether S beats W |
| S | R | False | +3.8 | -8.9 to +1.4 | cannot tell with 30 clips whether S beats R | cannot tell with 30 clips whether S beats R |
| S | SM | False | -5.1 | +1.2 to +10.8 | cannot tell with 30 clips whether S beats SM | cannot tell with 30 clips whether S beats SM |
| SM | W | True | +11.5 | -18.8 to -5.1 | SM beats W | SM beats W |
| SM | R | False | +9.0 | -15.6 to -2.5 | cannot tell with 30 clips whether SM beats R | cannot tell with 30 clips whether SM beats R |
| SM | S | False | +5.1 | -10.8 to -1.2 | cannot tell with 30 clips whether SM beats S | cannot tell with 30 clips whether SM beats S |

- Strict and lenient counting lead to the same conclusions.
- S does not beat W by the rule: stitching has not been shown to matter here.

## Stitched sentences, written order (test 2)

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 98.4% | 98.3% | 99.1% | 98.6% (14274/14475) | 98.3% to 99.1% | 2946 / 11328 / 0 |
| R | 57.9% | 87.9% | 86.5% | 77.5% (11211/14475) | 57.9% to 87.9% | 4716 / 6485 / 10 |
| S | 37.7% | 77.5% | 77.0% | 64.1% (9275/14475) | 37.7% to 77.5% | 4103 / 5148 / 24 |
| SM | 33.9% | 66.2% | 89.7% | 63.3% (9157/14475) | 33.9% to 89.7% | 6016 / 3113 / 28 |
| reference: always 'that aaia(came)' | 96.3% | 96.3% | 96.3% | 96.3% | | |
| reference: always 'that' | 96.6% | 96.6% | 96.6% | 96.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 98.4% | 98.3% | 99.1% | 98.6% (14270/14475) | 98.3% to 99.1% | 2942 / 11328 / 0 |
| R | 57.4% | 87.9% | 85.8% | 77.1% (11153/14475) | 57.4% to 87.9% | 4642 / 6493 / 18 |
| S | 37.0% | 77.1% | 75.9% | 63.3% (9164/14475) | 37.0% to 77.1% | 3992 / 5148 / 24 |
| SM | 33.8% | 66.0% | 88.2% | 62.7% (9070/14475) | 33.8% to 88.2% | 5885 / 3135 / 50 |
| reference: always 'that aaia(came)' | 95.3% | 95.3% | 95.3% | 95.3% | | |
| reference: always 'that' | 96.6% | 96.6% | 96.6% | 96.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Stitched sentences, random order (test 2)

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 97.1% | 97.0% | 98.4% | 97.5% (14111/14475) | 97.0% to 98.4% | 2796 / 11310 / 5 |
| R | 56.5% | 77.9% | 77.5% | 70.6% (10223/14475) | 56.5% to 77.9% | 4366 / 5832 / 25 |
| S | 54.5% | 79.6% | 83.6% | 72.6% (10509/14475) | 54.5% to 83.6% | 4647 / 5826 / 36 |
| SM | 57.7% | 73.0% | 89.4% | 73.4% (10623/14475) | 57.7% to 89.4% | 6391 / 4191 / 41 |
| reference: always 'that aaia(came)' | 99.8% | 99.8% | 99.8% | 99.8% | | |
| reference: always 'that' | 99.9% | 99.9% | 99.9% | 99.9% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 97.1% | 97.0% | 98.3% | 97.5% (14109/14475) | 97.0% to 98.3% | 2794 / 11310 / 5 |
| R | 56.3% | 77.9% | 77.3% | 70.5% (10204/14475) | 56.3% to 77.9% | 4343 / 5834 / 27 |
| S | 54.4% | 79.6% | 83.6% | 72.5% (10499/14475) | 54.4% to 83.6% | 4633 / 5828 / 38 |
| SM | 57.6% | 73.0% | 89.0% | 73.2% (10593/14475) | 57.6% to 89.0% | 6359 / 4192 / 42 |
| reference: always 'that aaia(came)' | 99.2% | 99.2% | 99.2% | 99.2% | | |
| reference: always 'that' | 99.9% | 99.9% | 99.9% | 99.9% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Real sentences of the two training people (test 4)

Strict:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 98.1% | 88.5% | 96.2% | 94.2% (147/156) | 88.5% to 98.1% | 48 / 99 / 0 |
| R | 86.5% | 86.5% | 82.7% | 85.3% (133/156) | 82.7% to 86.5% | 40 / 93 / 0 |
| S | 82.7% | 76.9% | 75.0% | 78.2% (122/156) | 75.0% to 82.7% | 37 / 85 / 0 |
| SM | 78.8% | 82.7% | 76.9% | 79.5% (124/156) | 76.9% to 82.7% | 35 / 89 / 0 |
| reference: always 'that aaia(came)' | 80.8% | 80.8% | 80.8% | 80.8% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

Lenient:

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | range over folds | sub / del / ins (pooled) |
|---|---|---|---|---|---|---|
| W | 96.2% | 88.5% | 92.3% | 92.3% (144/156) | 88.5% to 96.2% | 45 / 99 / 0 |
| R | 86.5% | 82.7% | 82.7% | 84.0% (131/156) | 82.7% to 86.5% | 38 / 93 / 0 |
| S | 80.8% | 76.9% | 75.0% | 77.6% (121/156) | 75.0% to 80.8% | 36 / 85 / 0 |
| SM | 75.0% | 78.8% | 75.0% | 76.3% (119/156) | 75.0% to 78.8% | 30 / 89 / 0 |
| reference: always 'that aaia(came)' | 61.5% | 61.5% | 61.5% | 61.5% | | |
| reference: always 'that' | 84.6% | 84.6% | 84.6% | 84.6% | | |
| reference: silent | 100.0% | 100.0% | 100.0% | 100.0% | | |

## Single signs of the held-out person (test 3): share with the right sign as the only output

| arm | fold 1 (hfad_m1, different framing) | fold 2 (person205) | fold 3 (person255) | pooled | pooled, lenient |
|---|---|---|---|---|---|
| W | 47.6% | 35.1% | 24.8% | 35.8% (833/2325) | 36.1% |
| R | 60.3% | 31.2% | 29.2% | 40.2% (935/2325) | 40.3% |
| S | 57.4% | 29.9% | 22.6% | 36.6% (852/2325) | 36.8% |
| SM | 53.9% | 34.5% | 15.9% | 34.8% (808/2325) | 35.0% |

Arm S, fold 1 (hfad_m1, different framing), seed 1 (seed check only, not in the tables above): test 1 WER 76.9% (20/26).

## Training sentences that contain a real test sentence as a run of signs (reported, not acted on)

| real sentence | S_fold1_seed0 | S_fold1_seed1 | S_fold2_seed0 | S_fold3_seed0 | SM_fold1_seed0 | SM_fold2_seed0 | SM_fold3_seed0 |
|---|---|---|---|---|---|---|---|
| aap ka name what is | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| apna(zati) work kro | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| i(me) aaun | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| that aaei(came) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| that aaey | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| that aaia(came) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| that gia tha | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tm aao | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| we aaein | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| we jaein gy | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## The real sentences and what each arm said

### fold 1 (hfad_m1, different framing)

| clip | true signs | W (seed 0) | R (seed 0) | S (seed 0) | SM (seed 0) | S (seed 1) |
|---|---|---|---|---|---|---|
| pk-hfad-1_aap-ka-nam-kya(what)-hy | aap ka name what is | whom | duty | is | dikha is | apricot is |
| pk-hfad-1_apna(zati)-kam-kro | apna(zati) work kro | meri | gy | kro | mera kro | ga(will) kro |
| pk-hfad-1_hm(we)-aaein | we aaein | meri | ignore | meri | (nothing) | (nothing) |
| pk-hfad-1_hm(we)-jaein-gy | we jaein gy | butter | thief | (nothing) | i(me) mery | we gy |
| pk-hfad-1_main(i)-aaun | i(me) aaun | jaun | (nothing) | (nothing) | (nothing) | (nothing) |
| pk-hfad-1_tm-aao | tm aao | thy | feminine | (nothing) | (nothing) | o(single-handed-letter) |
| pk-hfad-1_wo-aaei(came) | that aaei(came) | blue | thy | suaad | tha | tmhari |
| pk-hfad-1_wo-aaey | that aaey | there | alif-mad | there | that | there |
| pk-hfad-1_wo-aaia(came) | that aaia(came) | blue | tmhara | tha | aaia(came) | 100000 |
| pk-hfad-1_wo-gia-tha | that gia tha | verse(quran) | that suaad i(single-handed-letter) | that ga(will) tha | that t(single-handed-letter) tha | that suaad tha |
| pk-hfad-1_allah-hm(us)-pr-rehm-amen (no sign list, not scored) | ? | volcano | (nothing) | (nothing) | fashion | we |
| pk-hfad-1_hmari-zban-ki-grh-khol (no sign list, not scored) | ? | irrigation | wealth | hmari wealth | hmari has(chuki) | hmari |
| pk-hfad-1_hmary-ilm-mein(in)-azafh-amen (no sign list, not scored) | ? | sindh | hmary sindh | hmary stubbornness fashion | hmary fashion | hmary sindh |

### fold 2 (person205)

| clip | true signs | W (seed 0) | R (seed 0) | S (seed 0) | SM (seed 0) |
|---|---|---|---|---|---|
| pk-hfad-1_aap-ka-nam-kya(what)-hy | aap ka name what is | museum | allah | mountain | rumor |
| pk-hfad-1_apna(zati)-kam-kro | apna(zati) work kro | noise | prophet | defamation | prophet |
| pk-hfad-1_hm(we)-aaein | we aaein | us(we) | (nothing) | rainbow | (nothing) |
| pk-hfad-1_hm(we)-jaein-gy | we jaein gy | meri | (nothing) | us(we) | ab sea |
| pk-hfad-1_main(i)-aaun | i(me) aaun | rebellion | green-chilli | again | khalu |
| pk-hfad-1_tm-aao | tm aao | nonsense | unnecessary | unnecessary | c(single-handed-letter) |
| pk-hfad-1_wo-aaei(came) | that aaei(came) | (nothing) | (nothing) | (nothing) | zoein |
| pk-hfad-1_wo-aaey | that aaey | ginger | brothers-son | airplane | that |
| pk-hfad-1_wo-aaia(came) | that aaia(came) | gia | goat | moon | aaia(came) |
| pk-hfad-1_wo-gia-tha | that gia tha | mountain | (nothing) | (nothing) | stars |
| pk-hfad-1_allah-hm(us)-pr-rehm-amen (no sign list, not scored) | ? | castle | unwell | unwell | blessing |
| pk-hfad-1_hmari-zban-ki-grh-khol (no sign list, not scored) | ? | stroll stroll | noise | defamation jeans-pants | irrigation |
| pk-hfad-1_hmary-ilm-mein(in)-azafh-amen (no sign list, not scored) | ? | calendar | college castle | yogurt bag(noun) | tea |

### fold 3 (person255)

| clip | true signs | W (seed 0) | R (seed 0) | S (seed 0) | SM (seed 0) |
|---|---|---|---|---|---|
| pk-hfad-1_aap-ka-nam-kya(what)-hy | aap ka name what is | ethnicity grave(burial) | apna(zati) | is | is |
| pk-hfad-1_apna(zati)-kam-kro | apna(zati) work kro | post-office | apna(zati) gujranwala | (nothing) | s(double-handed-letter) |
| pk-hfad-1_hm(we)-aaein | we aaein | emergency | (nothing) | (nothing) | busy |
| pk-hfad-1_hm(we)-jaein-gy | we jaein gy | fraud | minute(unit-of-time) | (nothing) | minute(unit-of-time) |
| pk-hfad-1_main(i)-aaun | i(me) aaun | alarm(clock) | alarm(clock) | alarm(clock) | spoiled |
| pk-hfad-1_tm-aao | tm aao | alif-mad | tmhary | (nothing) | alif-mad |
| pk-hfad-1_wo-aaei(came) | that aaei(came) | tmhary | tmhary | aaey | ny |
| pk-hfad-1_wo-aaey | that aaey | tmhary | tmhary | tmhary | ny |
| pk-hfad-1_wo-aaia(came) | that aaia(came) | tmhary | 100000 | (nothing) | ny |
| pk-hfad-1_wo-gia-tha | that gia tha | garden | 10000000 | (nothing) | australia |
| pk-hfad-1_allah-hm(us)-pr-rehm-amen (no sign list, not scored) | ? | ethnicity | (nothing) | (nothing) | assembly(congregation) |
| pk-hfad-1_hmari-zban-ki-grh-khol (no sign list, not scored) | ? | verse(quran) | apni | hmari make | make |
| pk-hfad-1_hmary-ilm-mein(in)-azafh-amen (no sign list, not scored) | ? | foundation foundation | post-office milk foundation | post-office | assembly(congregation) |

