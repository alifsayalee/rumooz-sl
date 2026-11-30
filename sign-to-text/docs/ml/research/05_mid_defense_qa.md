# 05. Mid-defense: framing and likely questions

## Opening line
"Our data partner fell through. We re-planned around a question that matters
for most of the world's sign languages: how far can recognition get with almost
no data, and how do you prove it honestly?"

## The one table to show (fill with real numbers)

| Setup (same model, same test set of NEW people) | Top-1 | Top-5 |
|---|---|---|
| Train from scratch on PSL dictionary | | |
| + landmark augmentation | | |
| + ISL pretraining (OpenHands) | | |
| + extra PSL signers / avatar signers | | |
| *Reference: Hamza & Wali style split (same signer, same video)* | | |

Modest numbers are fine if the trend is clear and the test is honest.

## Likely questions

**"Where is your data?"**
PSL dictionary (thousands of signs, FESF), SignSpeak and other PSL sets, ISL/ASL
for pretraining, avatar signers for training only. Testing: N real people we
never trained on. Show the dataset table (`02_datasets.md`).

**"PSL isn't ISL."**
Agreed. Linguists find 62–71% shared signs, so we fine-tune on PSL and never use
the ISL model as-is. We measured scratch vs ISL-pretrained on the same test set.

**"Why is your accuracy lower than the 93% papers?"**
They train and test on the same person signing twice in the same video (and
mostly one signer). We test on new people, which is how the app is used. We
also report their setup for comparison.

**"Isn't synthetic data fake?"**
Only used for training. Every reported number is from real people. NGT200 shows
avatar signers help on unseen signers; we check the same on our test set.

**"Transfer learning didn't work for Hamza & Wali."**
They transferred from ImageNet photos (InceptionV3, ~36%). We transfer from
sign-language pose models trained on 1,129 hours of a related sign language.

**"What about continuous signing?"**
Zuo et al. 2024 method (sliding isolated model + voting) trained with stitched
sentences (Rastgoo et al. 2026 recipe), tested on real PSL story sentences
glossed by a signer. Scoped to everyday phrases for FYDP.

**"Why not AI-generated video?"**
Text-to-video models get handshapes wrong (SignRefine 2026). We generate at the
pose level from real motion (avatar re-rendering), not from text.

**"Is it signer-independent?"**
Yes for every headline number; signer IDs are labelled in the manifest and
test signers never appear in training (enforced in code: `splits.held_out_test`).

## Things to say before they do
- Continuous recognition is a stretch goal.
- The proposal targets assumed DGSE data; we report against them honestly.
- "To our knowledge", never "first".
- "PSLS" in Rastgoo et al. is Persian, not Pakistani.
