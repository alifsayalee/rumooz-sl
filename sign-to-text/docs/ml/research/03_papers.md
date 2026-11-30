# 03. Papers: what each one gives us

PDFs of the first four are in `docs/ml/papers/`.

## Zuo, Wei & Mak 2024: Towards Online Continuous Sign Language Recognition and Translation (EMNLP 2024, arXiv 2401.05336)
**Idea:** train an ISOLATED-sign model, slide it over live video, clean up repeats.
1. Build a sign dictionary by cutting sentence videos into single signs with a
   trained CTC sentence model (TwoStream-SLR, "CTC forced alignment"). Expert
   check on 100 glosses: 93.4% correct (equal-length cutting: 14.4%).
2. Train the isolated model with: background class (transitions/rest),
   **sign augmentation** (windows of W=16 frames centred on every frame of a
   sign; biggest single gain: test WER 48.4 → 24.4), gloss-level sampling
   (4 glosses × 6 instances), saliency loss (auxiliary loss on the foreground part).
3. Online inference: window W=16, stride 1, majority-vote bag B=7, drop
   background, no repeats (Algorithm 2). B=1 (no cleanup) → WER ~55–57%.
- Results (Phoenix-2014T test WER): theirs 22.1% vs the best offline model made
  "online" with W=16: 39.3%; offline full-video: 19.3%. CSL-Daily: 29.3% vs 103.3%.
- Latency: algorithmic 320 ms vs 4,299 ms offline; memory 5.1 vs 15 GB (V100 GPU).
- Extensions: wait-k gloss-to-text translation (k=2); adapter to boost offline models.
- Limits: noisy sign boundaries, loses context, gloss-dependent, Phoenix is
  weather-only.
**For us:** the method is language-independent, but Step 1 needs real sentence
videos + gloss lists. We replace it with stitching (Rastgoo) and story-video
spotting. Their model is RGB + keypoints on a GPU; ours is landmarks-only on a
phone, so their numbers won't transfer. Implemented: `postprocess.OnlineDecoder`,
`stitch.window_crops`.

## Rastgoo, Kiani & Escalera 2026: Recognizing word in continuous sign language using a model trained exclusively on isolated-word datasets (Results in Engineering 31:111443, CC BY)
- Trained only on isolated signs; continuous recognition by sliding window
  (stride 1), softmax threshold 0.51, duplicate suppression ("blank").
- Stitching recipe: 2–4 isolated clips, direct frame cuts, no smoothing,
  random order, original frame rate. Used only for boundary-aware
  regularisation losses, not as sentence labels.
- Signer-independent: 88.9% (ASLLRP, leave-one-signer-out), 91.3% (Persian PSLS).
- Post-processing matters: false recognitions 260 vs 8,990 without it (ASLLRP);
  90 vs 880 (PSLS).
- Caveats: reports accuracy / average softmax, NOT WER; training data far richer
  (RKS-PERSIANSIGN: 10 native signers, 100 signs, 10,000 videos; ASLLRP 17,522
  tokens); PSLS sentences use the same 100 signs and 10 signers; its signer split
  was built "where possible"; heavy model (32.4M params, 14.7 GFLOPs and 28.6 ms
  per window on an RTX 3090, every frame), not phone-ready; hands-only 3D
  keypoints (OpenPose); fixed window = average sign length (50 frames).
- **"PSLS" = Persian Sign Language Sentences, not Pakistani.**
**For us:** borrow the stitching recipe and the threshold/dedupe idea
(`stitch.sample_stitch`, `postprocess.ThresholdDecoder`), not the model.

## Hamza & Wali 2023: Pakistan sign language recognition: leveraging deep learning models with limited dataset (Machine Vision and Applications 34:71)
- 80 dictionary words (from the 1,500 most frequent Urdu words); rep 1 train,
  rep 2 test (80 test clips; 1 clip = 1.25%).
- Signers: 63 words by one woman (different clothes), 17 by two men and a woman.
- C3D / I3D / TSM on RGB video. Original data: C3D 66.67%, I3D 77.50%, TSM 33.75%.
  With rotation + translation: C3D 93.33%, I3D 87.50%. All 5 augmentations: C3D 94.58%.
- Every sign starts with the same arm raise and ends with the same lowering;
  the distinguishing part is in the middle frames.
- Open-set: a confidence threshold labelled 8 of 10 never-seen signs "unknown".
- Weak points: same signer/video in train and test, no validation set, default
  hyper-parameters.
**For us:** baseline to reproduce (`configs/hw2023_vocab.txt`); open-set idea
(`postprocess.open_set`).

## Hamza & Wali 2025: Pakistan Sign Language Recognition: From Videos to Images (SIViP 19:682)
- DIFFERENT 80 words from 2023 (one-handed signs only, because their MediaPipe
  hand setup couldn't tell left from right). Overlap with 2023 set: 58 words.
- MediaPipe hand landmarks drawn as 128×128 trail images; CNN ensemble over the
  top 8 landmarks → 92.5% (F1 90%). 2.8 MB data, 58 s training on a laptop.
- Augmentation (rotation/translation/noise) HURT here: 82.75% → 55.75–76%.
- ImageNet transfer learning (InceptionV3): best single 36.25%, best combined 62.5–65%.
- Interpolating missing landmarks also hurt.
**For us:** baseline (`configs/hw2025_vocab.txt`). Evidence that photo-based
transfer fails → transfer from sign-language pose models instead. MediaPipe
Holistic gives separate left/right hands, so we avoid their one-hand limit.

## OpenHands (Selvaraj et al., ACL 2022, arXiv 2110.05877)
- Pose (MediaPipe Holistic) as the standard input; 27 2D keypoints; released
  datasets for 6 sign languages and 4 models each (LSTM, BERT, ST-GCN, SL-GCN).
- INCLUDE (ISL) accuracy: SL-GCN 93.5%, ST-GCN 91.2%, LSTM 83.0%.
- 1,129 h ISL YouTube corpus for self-supervised pretraining; only Dense
  Predictive Coding (DPC) helped (masking and contrastive did not).
- DPC gains grow as labels shrink: ISL with 3 samples/sign 15.2% → 35.4%;
  crosslingual gains on ASL, Chinese, Argentinian SL.
- Real-time on CPU; LSTM ~10× faster than SL-GCN for ~10% lower accuracy.
- Their augmentations: shear, rotation (±60°), scale, random shift, temporal subsampling.

## Smaller references
- **NGT200** (Ranum et al., ICML GRaM workshop 2024): avatar-rendered signer
  poses improved accuracy on an unseen signer (front 14% → 27% → 43%); a
  >50% relative drop when testing on unseen camera views; uses MediaPipe Holistic
  + OpenHands SL-GCN.
- **Less is more** (da Silva et al. 2024, Libras): 170k–500k fake sentences from
  ~3 videos per sign; weak results (BLEU-4 ≤ ~9); blamed too few interpreters;
  not tested on real sentences. Lesson: stitching alone is not enough; signer
  variety is the bottleneck.
- **HandCraft** (2025): pose-level generated signs as pretraining improved
  recognition on INCLUDE, LSFB, DiSPLaY.
- **SignRefine** (2026): general video diffusion models make signing
  unintelligible; dedicated pose-conditioned models do better.
- **Woodward 1993 / Zeshan 2000, 2003**: PSL and ISL are one language family
  (62–71% cognates; Karachi–Delhi 76%).
- **iSign** (ACL 2024 Findings): 118k ISL video–sentence pairs.
- For M4 (avatar), from the G1 primer: SMPL-X body model, SGNify (fits SMPL-X
  to dictionary videos), Flash & Hogan 1985 minimum-jerk transitions.

## Corrections log (things said earlier in claude.ai that were wrong or too strong)
1. "Both Hamza & Wali papers used the same 80 words": **wrong**, the sets differ (58 shared).
2. "Rotation and translation helped most on the PSL dictionary": true only for
   the 2023 RGB video models; in the 2025 landmark-image setup they hurt.
3. "The dictionary has a variety of signers": FESF's site says so, but in
   Hamza & Wali's 80-word sample most words came from one signer.
