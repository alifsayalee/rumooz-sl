# 01. Data strategy (after DGSE fell through)

## Short version (for the team / committee)
We no longer have a partner dataset. We replace it with four layers:

1. **Borrow** from related sign languages: Indian Sign Language (ISL) is a close
   relative of PSL, and free pose models pretrained on 1,129 hours of ISL exist
   (OpenHands). Large ASL landmark sets exist too.
2. **Use all public PSL data**: the psl.org.pk dictionary (thousands of words,
   two repetitions each), its story/tutorial videos (real sentences with
   subtitles), and small research datasets.
3. **Stretch** that data: landmark augmentation and, later, avatar-rendered
   "extra signers".
4. **Test honestly** on ~10 real people we never train on.

The research question becomes: *how good can PSL recognition get with almost no
PSL data?* That's the situation for most of the world's sign languages.

## The trap in earlier PSL work (our main argument)
Both published PSL-dictionary papers (Hamza & Wali 2023, 2025) train on
repetition 1 and test on repetition 2 of the SAME video, so the same person,
clothes, background and session. Their 92–94% says little about a new user.
In their 80-word sample, 63 words were signed by one woman. We test on new
people. Our numbers will be lower and more honest, which is exactly gap #2 in
our proposal ("no PSL paper reports signer-independent accuracy").

## Why ISL transfer is reasonable
- Woodward's word-list study found 62–71% cognate signs between Karachi and
  four Indian cities (Karachi–Delhi 76%) and called them distinct but closely
  related members of one language family. Zeshan describes one "Indo-Pakistani
  Sign Language" family.
- So roughly a third of signs differ: the ISL model is a starting point and
  must be fine-tuned on PSL, never used as-is.
- OpenHands showed pretraining helps most when labelled data is tiny (3 samples
  per sign on ISL: 15.2% → 35.4%) and transfers to other sign languages. It was
  never tested on PSL: measuring that is our experiment.
- Contrast for the defense: Hamza & Wali's ImageNet (photo) transfer learning
  did badly on PSL (best ~36% single model). We transfer from sign-language
  POSE models, the same kind of data.

## "AI-generated videos"
- Text-to-video models (Sora/Veo type): **no**. A 2026 paper (SignRefine)
  reports general video diffusion models produce artifacts that make signing
  unintelligible. Training on that teaches wrong PSL.
- Avatar-rendered signers: **yes, for training only**. NGT200 (Dutch SL)
  rendered sign motions on an avatar from 3 angles, extracted MediaPipe poses,
  and roughly doubled-to-tripled accuracy on an unseen real signer (front view
  14% → 27% with one avatar view, 43% with three). Our M4 already plans SMPL-X
  fits of dictionary videos (SGNify), so the same sign bank can be rendered
  with different bodies and camera angles. Caveat from NGT200's authors:
  synthetic motion could teach false patterns. Never test on synthetic data.
- Pose-level generators (HandCraft 2025) improved accuracy as pretraining on
  INCLUDE and other sets.

## The real test set (cannot skip)
- About 10 people × 50 signs × 2 repetitions ≈ 1,000 clips; roughly 30 minutes
  per person with a phone recording screen (estimate).
- Ideally deaf signers (NSEC-HIC, Deaf Reach, ConnectHear); IRB already approved.
- Plus 30–50 real sentences: glossed story lines and/or 3–5 signers recording sentences.
- Marked `is_test_only=1`; never trained on.

## Risks and honest limits
- Few signers in the dictionary → signer-independence is the hard part.
- Dictionary signs are "citation form" (careful, isolated), unlike signs inside
  sentences (co-articulation). Stitching and story clips address this partly.
- Subtitles are translations, not glosses.
- Landmarks lose some non-manual detail (face/mouth subtleties).
- Targets in the proposal assumed DGSE; consider relabelling as stretch goals.
