# Recording sheet v1 (DRAFT, 4 Dec 2026)

For the mid-defence demo: a teammate signs a sentence on a phone and the model writes it.
Plan: `docs/ml/PSL_SENTENCE_PLAN.md`, Addendum 19 (draft).

**Not checked by a signer.** The sign order below is Claude's guess (Urdu order). Sign each sentence the way
you would really sign it. If your order or a sign is different, do not change your signing: write down what
you signed.

## How to record

1. At least 3 people. Decide before recording who is the "unseen person" (not the presenter). That person's
   clips are used for testing only.
2. Phone on a stand, held upright or sideways, the same way for all clips of one person. Say which.
3. Head, both shoulders and both hands must be in the picture the whole time. Plain wall, good light.
4. One clip = one sentence (or one word). Hands down at the start and at the end.
5. Every sentence 3 times, every single word 2 times. Sign at your normal speed.
6. File names: `<person>_<number>_<take>.mp4`, for example `ali_17_2.mp4` (sentence 17, second take) and
   `ali_w05_1.mp4` (word 5, first take).

Count for one person: 38 sentences x 3 + 46 words x 2 = 206 short clips, about 20 to 25 minutes.

## A. The 14 sentences the model already knows (from real videos of other people)

| no. | signs, in order | meaning |
|---|---|---|
| 1 | what, you, school, go | Do you go to school? |
| 2 | what, I, water, drink, go | Can I go to drink water? |
| 3 | what, you, hungry | Are you hungry? |
| 4 | I, house, come | Come visit me |
| 5 | you, understand | Did you understand? |
| 6 | door, shut | Close the door |
| 7 | what, you, food, complete | Did you eat the food? |
| 8 | what, you, hearing-aid, use | Do you use a hearing aid? |
| 9 | what, you, English, speak, know | Do you know how to speak English? |
| 10 | what, you, deaf, mute | Are you deaf and mute? |
| 11 | what, you, pass, or, fail | Did you pass or fail? |
| 12 | what, you, soft-drink, drink, want | Do you want to drink a soft drink? |
| 13 | what, you, TV, see, want | Do you want to watch the TV? |
| 14 | what, you, ready | Are you ready? |

The meanings of sentences 1 to 14 are the source data set's own English text
(`data/manifests/cslrpsl2024_sentences_raw.csv`). The meanings in part B are Claude's.

## B. 24 new sentences (the model has never seen these as sentences)

Sentences marked * are kept as "unseen sentences": nobody's clips of them are used for training.

| no. | signs, in order | meaning |
|---|---|---|
| 15 * | what, you, sick | Are you sick? |
| 16 | what, you, sad | Are you sad? |
| 17 | what, you, apple, want | Do you want an apple? |
| 18 | what, you, mango, want | Do you want a mango? |
| 19 * | I, water, want | I want water. |
| 20 | I, rice, want | I want rice. |
| 21 | I, hungry | I am hungry. |
| 22 | I, sorry | I am sorry. |
| 23 * | he, sick | He is sick. |
| 24 | he, hungry | He is hungry. |
| 25 | water, cold | The water is cold. |
| 26 | food, hot | The food is hot. |
| 27 * | mango, cheap | Mangoes are cheap. |
| 28 | apple, expensive | Apples are expensive. |
| 29 | door, open | Open the door. |
| 30 | what, you, know | Do you know? |
| 31 * | you, right | You are right. |
| 32 | you, wrong | You are wrong. |
| 33 | school, big | The school is big. |
| 34 | house, small | The house is small. |
| 35 * | what, you, English, understand | Do you understand English? |
| 36 | food, ready | The food is ready. |
| 37 | we, hungry | We are hungry. |
| 38 | I, think, you, right | I think you are right. |

## C. The 46 single words (each 2 times)

| no. | word | no. | word | no. | word | no. | word |
|---|---|---|---|---|---|---|---|
| w01 | what | w13 | hearing-aid | w25 | TV | w37 | mango |
| w02 | you | w14 | use | w26 | see | w38 | rice |
| w03 | I | w15 | English | w27 | ready | w39 | sorry |
| w04 | school | w16 | speak | w28 | sick | w40 | he |
| w05 | go | w17 | know | w29 | sad | w41 | cold |
| w06 | water | w18 | deaf | w30 | apple | w42 | hot |
| w07 | drink | w19 | mute | w31 | cheap | w43 | open |
| w08 | hungry | w20 | pass | w32 | expensive | w44 | right |
| w09 | house | w21 | or | w33 | wrong | w45 | we |
| w10 | come | w22 | fail | w34 | big | w46 | think |
| w11 | understand | w23 | soft-drink | w35 | small | | |
| w12 | door | w24 | want | w36 | food | | |

`complete` and `shut` are signed only inside sentences 6 and 7.

## Where the words come from

- Sentences 1 to 14 and the words what, you, I, school, go, water, drink, hungry, house, come, understand, door,
  shut, food, complete, hearing-aid, use, English, speak, know, deaf, mute, pass, or, fail, soft-drink, want, TV,
  see, ready: the model has them as real word pieces cut from real sentence videos.
- sick, sad, apple, mango, rice, sorry, he, cold, hot, cheap, wrong, big, small, open, right, think: the model
  has them from many people (34-signer word set); the demo model reads each of them from unseen people in at
  least 3 of every 4 clips (test 7 of stage D).
- expensive (10 of 16) and we (10 of 14) are weaker; they are in on purpose, to see a weaker word in a sentence.
