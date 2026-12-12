# Text-to-sign test results (2026-12-12 20:06)

* Unit + integration (frontend): 57 pass, 0 fail, 0 skipped
* Unit + integration (backend): 13 pass, 0 fail, 0 skipped
* System (browser): 15 pass, 0 fail
* Quality / performance: 10 pass, 1 fail

| Test | Result | What |
|---|---|---|
| UT-01 | PASS | normalize: case, contractions, possessives, punctuation, Urdu marks |
| UT-02 | PASS | longest dictionary phrase wins (&quot;absent minded&quot; = one sign) |
| UT-03 | PASS | inflected words use the base-form sign |
| UT-04 | PASS | synonyms map to a sign; a real dictionary label always beats a synonym |
| UT-05 | PASS | words with no sign are fingerspelled letter by letter |
| UT-06 | PASS | filler words with no sign are left out (and kept when the option is off) |
| UT-07 | PASS | pronouns with no sign are gaps, not fingerspelled; my -> MINE |
| UT-08 | PASS | helper &quot;do&quot; is dropped (&quot;Do you understand?&quot;) |
| UT-09 | PASS | &quot;have to&quot; is signed NEED; modal &quot;can&quot; is signed ABLE |
| UT-10 | PASS | PSL word order: time first, verb last, want/need after the verb, NOT and question word last |
| UT-11 | PASS | PSL order can be switched off (English order kept) |
| UT-12 | PASS | each sentence/clause is reordered on its own |
| UT-13 | PASS | label clashes: everyday category beats specialist, exact label beats bracketed one |
| UT-14 | PASS | one-handed / two-handed variant is chosen when the sign has both |
| UT-15 | PASS | Urdu text is matched to the Urdu label |
| UT-16 | PASS | plan -> clip files in playing order |
| UT-17 | PASS | empty, symbol-only and emoji input give an empty plan (no crash) |
| UT-18 | PASS | a 5,000-word text is planned in under 1 second |
| UT-19 | PASS | regression D-08: suffix stripping does not turn words into a different sign |
| UT-20 | PASS | HFAD fills a word psl.org.pk has no sign for |
| UT-21 | PASS | psl.org.pk always wins when both sources have the word |
| UT-22 | PASS | HFAD is not used for filler words or for words psl.org.pk signs by base form |
| UT-23 | PASS | a sentence mixes both sources; HFAD fills the pronoun gap |
| UT-24 | PASS | without HFAD clips only psl.org.pk is used |
| UT-25 | PASS | HFAD clips are loaded from the HFAD folder, psl.org.pk clips from the main folder |
| UT-30 | PASS | paragraphs are split into sentences, keeping the paragraph number |
| UT-31 | PASS | a very long sentence (85 words) is cut into pieces of at most 30 words |
| UT-32 | PASS | every document word maps to the normalized words it became (&quot;don't&quot; = 2 words) |
| UT-33 | PASS | each sign knows which words it came from, so the right word is highlighted |
| UT-34 | PASS | clicking a word starts signing from that word |
| UT-35 | PASS | pasted / .txt text: blank lines separate paragraphs, single line breaks are joined |
| UT-36 | PASS | OCR clean-up keeps real text lines and drops photo noise |
| UT-40 | PASS | the clip index is loaded |
| UT-41 | PASS | missing index gives a clear message (not a crash on HTML) |
| UT-42 | PASS | avatar folder not built -> falls back to the default clips |
| UT-43 | PASS | one clip missing for this avatar -> that clip comes from the fallback folder |
| UT-44 | PASS | a clip is downloaded once and then cached |
| UT-45 | PASS | a failed download is not cached, so it can be retried |
| UT-50 | PASS | a clip is sampled between frames (smooth slow motion) |
| UT-51 | PASS | two poses are blended; a bone missing from one pose counts as rest |
| UT-52 | PASS | signs play one after another with a cross-fade; timing matches the plan |
| UT-53 | PASS | the avatar ends on the last frame of the last sign |
| UT-54 | PASS | speed 2x halves the playing time; letters can have their own speed |
| UT-55 | PASS | playing an empty list does nothing (no crash) |
| UT-60 | PASS | Whisper output that is still Urdu is detected |
| UT-61 | PASS | English speech: the text comes back as is |
| UT-62 | PASS | Roman Urdu left untranslated by Whisper is translated once more |
| UT-63 | PASS | the API key is never sent to the browser |
| UT-64 | PASS | bad requests get clear errors: no key, no audio, over 25 MB, wrong method, Groq down |
| UT-65 | PASS | a pasted key that is not a Groq key is refused before anything is saved |
| UT-70 | PASS | two repetitions with a pause are found |
| UT-71 | PASS | repetitions without a pause are split by motion |
| UT-72 | PASS | no movement keeps the whole video and says so |
| UT-73 | PASS | finger joint is kept in human range |
| UT-74 | PASS | single frame spike removed real motion kept |
| UT-75 | PASS | forearm twist wrapped into allowed range |
| UT-76 | PASS | hand detected far from the arm is rejected |
| UT-80 | PASS | src/player and src/document import no React (reusable outside the web page) |
| IT-01 | PASS | every index entry has a clip and every clip is indexed |
| IT-02 | PASS | clips match the shared clip contract |
| IT-03 | PASS | miko has a clip for every jensen sign |
| IT-04 | PASS | hfad has the credit category |
| IT-05 | PASS | rebuilding a sign from its landmarks gives the stored clip |
| IT-06 | PASS | every clip active range lies inside the clip |
| IT-10 | PASS | everyday sentences: at least 75% of words are signed as whole signs (psl.org.pk only) |
| IT-11 | PASS | with HFAD filling the gaps, coverage goes up and pronoun gaps go down |
| IT-12 | PASS | everyday paragraphs (document reader): at least 75% signed, every planned clip exists |
| IT-13 | PASS | every letter a-z can be fingerspelled in both alphabets (one- and two-handed) |
| IT-14 | PASS | everyday words with no sign of their own use a sign with the same meaning |
| IT-15 | PASS | the synonym table is safe: every target sign exists, no synonym hides a real sign, fillers or pronouns |
| ST-01 | PASS | App opens and the avatar loads with no errors |
| ST-02 | PASS | Typed sentence is signed in PSL order on the avatar (fresh browser uses v4 clips) |
| ST-03 | PASS | A name with no sign is fingerspelled letter by letter |
| ST-04 | PASS | HFAD sign fills a gap and the HFAD credit is shown |
| ST-05 | PASS | Speech input without a saved key asks for the key and never shows one |
| ST-06 | PASS | Response time: click "Sign" -> avatar moves, 10 new sentences (median <= 1.5 s) |
| ST-07 | PASS | Document reader opens a TXT file and shows its sentences |
| ST-08 | PASS | Document reader opens a DOCX file and shows its sentences |
| ST-09 | PASS | Document reader opens a PDF file and shows its sentences |
| ST-10 | PASS | Document is signed sentence by sentence with the current sentence highlighted |
| ST-11 | PASS | Privacy: reading and signing a document sends nothing off the computer |
| ST-12 | PASS | Old .doc and empty files get a clear message (no crash) |
| ST-13 | PASS | A 2,000-word pasted text is ready to sign in under 3 s |
| ST-14 | PASS | Choosing Miko loads Miko and the clips made for Miko's hands |
| ST-15 | PASS | Clip server only serves files inside its own folder |

| Test | Req. | Measured | Threshold | Result |
|---|---|---|---|---|
| QT-01 | NFR-01 | Words signed as whole signs (47 everyday sentences, psl.org.pk only): 82.2% | >= 75% | PASS |
| QT-01b | NFR-01 | Same, psl.org.pk + HFAD / 10 everyday paragraphs (document reader): 95.3% / 96.3% | >= 75% | PASS |
| QT-02 | NFR-02 | Jensen: bone steps > 45 deg in one frame (all 6464 clips): 0.007% of steps; 94.9% of clips glitch-free | <= 0.1% of steps and >= 90% clips glitch-free | PASS |
| QT-03 | NFR-03 | Jensen: finger poses outside the human joint range: 0.0% of 13,363,728 finger-frames | 0% | PASS |
| QT-04 | NFR-04 | Jensen: clips where the hands pass > 1 cm into each other (random 500, seed 42): 15.8% (worst 5.9 cm) | <= 20% of clips | PASS |
| QT-02m | NFR-02 | Miko: bone steps > 45 deg in one frame (all 6464 clips): 0.007% of steps; 94.9% of clips glitch-free | <= 0.1% of steps and >= 90% clips glitch-free | PASS |
| QT-03m | NFR-03 | Miko: finger poses outside the human joint range: 0.0% of 13,363,728 finger-frames | 0% | PASS |
| QT-04m | NFR-04 | Miko: clips where the hands pass > 1 cm into each other (random 500, seed 42): 31.8% (worst 8.01 cm) | <= 20% of clips | FAIL |
| QT-05 | NFR-05 | Complete signs: the two repetitions agree in length (+-25%) / a whole repetition is kept: 97.786% / 100.0% | >= 95% / 100% | PASS |
| QT-07 | NFR-07 | Download for a 10-sign sentence (95th-percentile clip size x 10): 1.50 MB (median clip 106.6 KB) | <= 2 MB | PASS |
| QT-06 | NFR-06 | Time from pressing Sign to the avatar moving (10 new sentences): median 187 ms, max 650 ms | median <= 1.5 s (proposal), target 0.8 s | PASS |
