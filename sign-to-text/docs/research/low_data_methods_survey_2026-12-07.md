# Is there a better way than MediaPipe points? What works when data is low?

Literature survey, 7 December 2026.
Question from the project owner: "Is there any way better than using MediaPipe and points and the current approach? What does research say? What about using computer vision on the video, or something else? Some documented better way we could give a shot? What to do when data is low?"

## Check by Claude (7 Dec 2026, after the helper's report)

Report written by a helper (Opus 5.5, extra-high effort). Claude re-read these numbers in the papers' own tables:
- Icelandic 2026 (Tables 5 and 6): 849 signs, from scratch 8.36, ASL start frozen 22.61, ASL start not frozen 13.43; MediaPipe 8.36 against AlphaPose 3.06 and SDPose 4.00. Right.
- ASL Citizen paper: trained on WLASL, tested on ASL Citizen, same 1,075 words: 0.0849 right first, against 0.7416. Right.
- De Coster 2023: 48.15 against 40.01 (validation) for hand / body normalisation plus gap filling; MediaPipe 45.70, OpenPose 35.86, MMPose 36.00 (test). Right.
- Sem-Lex: 4 clips per sign 62.2 to 68.2; 10 clips 72.3 to 73.0. Right.
- Varol 2022: dictionary-only training 2.68 mAP; with continuous video 47.93; mined labels 70.8 / 60.9, with mouthing 80.8 / 62.3. Right.
- **Corrected:** Sigma on WLASL2000 is **64.54** (the helper wrote 64.40, a row of a side table). Uni-Sign 63.52 is right.
- Not re-checked by Claude: Logos, Lanza 2026, Holmes 2022, SHuBERT, SignRep, SignCLIP, NGT200, HandCraft numbers.

Counted in our own data for the ranked list:
- **Item 2 (mine words from the 652 sentence videos):** those sentences use 30 different words; 12 of them are dictionary-only words (door, drink, english, fail, house, pass, ready, school, speak, tv, understand, want). So it can help 12 of the 5,619 dictionary-only words, and stage C already cut the real words out of these sentences. Small.
- **Item 3 (normalisation):** our input already has each hand minus its wrist, divided by the hand's size, and the body centred and scaled by shoulder width (`features.py`); gap filling was tested in stage V. Mostly done.
- **Item 1:** our ASL start (stage P) was NOT frozen and knew 250 ASL signs. The Icelandic table says freezing is what helps at 1 to 2 clips per sign. That is the part we have not tried.

## How to read this report

- Every claim has a link and a label.
  - **VERIFIED (text)**: the number is from the paper's full text or tables. Most papers were read through a web page reader on the arXiv HTML version. Two papers (Lanza 2026, Holmes 2022) were read as the raw PDF.
  - **VERIFIED (abstract)**: only the abstract was read.
  - **NOT VERIFIED**: from a search result summary or memory. Treat as a lead, not a fact.
- Words used a lot:
  - **points / pose**: body and hand landmark coordinates (what MediaPipe gives).
  - **RGB**: the raw colour video frames.
  - **embedding**: a list of numbers describing a clip.
  - **retrieval**: find the closest stored example clip.
  - **frozen**: model weights are not changed.
  - **fine-tune**: keep training a model on new data.
  - **self-supervised**: learns from video without word labels.
  - **Rec@1 / top-1**: right word ranked first.
  - **per-instance**: averaged over clips, not over words.
  - **unseen signer**: test person never seen in training.
- Our numbers come from the brief, not from papers.

## 0. Short answer

1. **Points are not the main problem.** On big benchmarks, the best points-only models are as good as video models. A small points model (PoseFormer on MediaPipe) gets 75.1 % right first on ASL Citizen (2,731 signs), against 63.1 % for a video model (I3D) ([Vandendriessche 2025](https://arxiv.org/abs/2502.20171), VERIFIED (text)). ASL Citizen's official test users are unseen in training; the paper's I3D row (0.631) matches that official test, so I assume the same split. With only 2 training signers, points beat raw video clearly ([Holmes 2022](https://aclanthology.org/2022.sltat-1.7/), VERIFIED (text)).
2. **Video models need huge compute and cannot run on a phone.** For example, one video pre-training run took about two weeks on 64 A100 GPUs ([SSVP-SLT](https://arxiv.org/abs/2402.09611), VERIFIED (text)). Adding video to points gives +0.4 (WLASL2000) to about +6 points (a WLASL ablation). Most of these systems are hundreds of millions of parameters.
3. **Our real problem is the 5,619 one-signer words.** Research shows the same thing: a model trained on one data set fails on another data set of the *same* language (8.5 % vs 74.2 % right first on the same 1,075 words) ([ASL Citizen paper](https://arxiv.org/abs/2304.05934), VERIFIED (text)). Our 5 in 100 fits this pattern.
4. **The best documented answer for one-signer words is "match, do not classify".** Train an encoder on many signers. Freeze it. Then match a new clip to the nearest dictionary clip. This gave 37.4 % right first on a 10,235-sign Flemish dictionary from an encoder trained only on ASL ([Vandendriessche 2025](https://arxiv.org/abs/2502.20171), VERIFIED (text)). In a one-shot Icelandic test, a frozen ASL-trained encoder gave 22.61 % vs 8.36 % from scratch and 13.43 % when not frozen (849 signs, other signers) ([Icelandic ISLR 2026](https://arxiv.org/abs/2609.25862), VERIFIED (text)).
5. **The second documented answer is "get more real signers into the data".** Our 652 real sentence videos have glosses. Research on sign spotting (finding a known sign in sentence video) shows that examples mined from real signing teach much more than dictionary clips alone ([Varol et al. 2022](https://arxiv.org/abs/2205.04152), VERIFIED (text)).
6. Pose trackers bigger than MediaPipe help translation a little (about +1.4 BLEU), but in isolated sign tests MediaPipe was as good or better. The big trackers are far too slow for a phone.

---

## 1. Our situation in one paragraph

We use MediaPipe Holistic points at 25 fps. The model is a 6.7 million parameter transformer with a CTC head over 6,420 words. It must run on a phone. Results for a new person: 91 in 100 on words many people signed, about 49 in 100 on words with 2 to 3 training signers, and about 5 in 100 (56 of 1,218) on words that only the dictionary signer shows. The dictionary has about 2 clips per word (12,042 clips / 5,619 words). Already tried: pre-training on Kaggle ASL (250 signs) plus 262 Indian signs then fine-tuning; many training-time variations (hide hands, crop, stretch, mirror, jitter, drop frames, speed); "made-up signers"; gap filling and voting; stitching dictionary clips into sentences; adding 2 real signers (61 to 78).

---

## 2. Part 1: other inputs than MediaPipe points

### 2.1 Raw-video models (I3D, Video Swin, MViT, VideoMAE, MaskFeat, SignRep, SSVP-SLT, SHuBERT, Logos)

**One table, WLASL2000 (2,000 ASL words, the standard hard test).** Per-instance top-1 unless marked.

| Model | Input | WLASL2000 top-1 | Source |
|---|---|---|---|
| ST-GCN | points | 34.40 | [Sigma table](https://arxiv.org/abs/2509.21223), VERIFIED (text) |
| SignBERT | points | 39.40 | same |
| BEST | points | 46.25 | same |
| SignBERT+ | points | 48.85 | same |
| MASA | points | 49.06 | [MASA](https://arxiv.org/abs/2405.20666), VERIFIED (text) |
| SAM-SLR, keypoints only | points | 51.50 | [SAM-SLR v2](https://arxiv.org/abs/2110.06161), VERIFIED (text) |
| StepNet | RGB only | 56.89 | [SignRep table](https://arxiv.org/abs/2503.08529), VERIFIED (text) |
| SHuBERT (rank-1 LoRA) | hand/face image crops + 7 body points | 60.90 | [SHuBERT v3](https://arxiv.org/abs/2411.16765), VERIFIED (text) |
| SignRep | RGB | 61.05 | [SignRep](https://arxiv.org/abs/2503.08529), VERIFIED (text) |
| NLA-SLR | RGB + points | 61.05 | [NLA-SLR](https://arxiv.org/abs/2303.12080), VERIFIED (text) |
| StepNet | RGB + optical flow | 61.17 | [SignRep table](https://arxiv.org/abs/2503.08529), VERIFIED (text) |
| Uni-Sign, pose only | points (RTMPose) | 63.13 | [Uni-Sign](https://arxiv.org/abs/2501.15187), VERIFIED (text) |
| Uni-Sign | points + RGB hand crops | 63.52 | same |
| Sigma | points only (RTMPose) | 64.54 | [Sigma](https://arxiv.org/abs/2509.21223), VERIFIED (text) |
| Logos-pretrained MViTv2-S, joint training | RGB | 66.82 (top-1) | [Logos](https://arxiv.org/abs/2505.10481), VERIFIED (text) |

What this shows:
- A points-only model (Sigma, 64.54) beats RGB + points (Uni-Sign, 63.52). Points are not a ceiling. But Sigma and Uni-Sign sit on top of mT5, a large language model (Uni-Sign lists mT5-Base at 582.4 M parameters, VERIFIED (text)). Neither can run on a phone as is.
- The best RGB number (Logos, 66.82) is only 2.3 points above the best points number.

**Each video model in short:**

- **SignRep** ([arXiv 2503.08529](https://arxiv.org/abs/2503.08529), VERIFIED (text)). RGB in at test time. Points are used only as training targets. Backbone Hiera-B, first pre-trained with a masked autoencoder on Kinetics. Pre-trained on YouTube-SL-25 on one RTX 3090 for 500,000 steps (batch 20). Parameter count not given. Results: WLASL2000 61.05; NMFs-CSL 84.1; ASL Citizen Rec@1 81.37 (I3D 63.10). **Dictionary retrieval with no training on the target:** Rec@1 49.95 (ASL Citizen), 29.92 (WLASL2000), 63.04 (NMFs-CSL). No speed or phone numbers. I found no code or model link in the paper. Fit for us: needs RGB at test time and a video backbone. Not a phone model.
- **SSVP-SLT** ([arXiv 2402.09611](https://arxiv.org/abs/2402.09611), VERIFIED (text)). Masked-autoencoder video pre-training for translation, not word recognition. Data about 1,000 h YouTube-ASL plus about 80 h How2Sign. "approximately two weeks on 64 A100 GPUs". Reports no isolated-sign results. Fit: no.
- **Self-supervised video transformers for ISLR** ([Sandoval-Castaneda 2023](https://arxiv.org/abs/2309.02450), VERIFIED (text)). MaskFeat pre-trained on Kinetics then OpenASL (288 h) got 79.02 % on a *relabelled* WLASL2000 (1,535 corrected labels). The points model Bi-GCN got 77.43 on the same labels. On the original labels, the points model SAM-SLR (58.73) beat the best video model (52.83). No compute numbers. No low-data test. So even here, video only roughly ties points.
- **SHuBERT** ([arXiv 2411.16765](https://arxiv.org/abs/2411.16765), VERIFIED (text)). Hands and face go in as image crops (DINOv2 features). Body is 7 MediaPipe points. 86 M parameters. About 984 h of ASL. 8 A6000 GPUs for about 7 days. ASL Citizen Rec@1 0.65; Sem-Lex 0.54; WLASL2000 60.90. ASL only. Says it is publicly available. Fit: needs image crops and a big backbone; not phone sized.
- **Logos** ([arXiv 2505.10481](https://arxiv.org/abs/2505.10481), VERIFIED (text)). Russian Sign Language set: 199,668 videos, 381 signers, 2,863 glosses. Model MViTv2-S on RGB only. Pre-training took about 40 h on 4 H100 GPUs. Frozen encoder, few-shot on WLASL: 62.44 (all data), 61.12 (10 per word), 54.10 (3 per word), 37.07 (1 per word). Data set "exclusively for research purposes". Fit: shows the value of a many-signer pre-training set. RGB and too heavy for our phone as is.
- **I3D** on ASL Citizen: Rec@1 0.6310 on unseen users; ST-GCN (points) 0.5952 ([ASL Citizen](https://arxiv.org/abs/2304.05934), VERIFIED (text)).

**Does video help when there are few signers per word?** The only direct test I found says no. With 2 training signers (Irish handshapes, unseen test signers), raw RGB with an ImageNet model scored F1 0.369 to 0.399. MediaPipe landmarks drawn as images scored 0.542 to 0.545 ([Holmes 2022](https://aclanthology.org/2022.sltat-1.7/), VERIFIED (text)). The authors say RGB models learn signer looks (skin, clothes). This is a small, static handshape task, so treat it as a hint, not proof.

### 2.2 Video + points together (NLA-SLR, SAM-SLR, Uni-Sign)

- **NLA-SLR** ([arXiv 2303.12080](https://arxiv.org/abs/2303.12080), VERIFIED (text)). RGB + HRNet keypoints, both through S3D networks. Ablation on WLASL: 32 frames: RGB only 45.73, keypoints only 46.66, both 52.95. 64 frames: RGB 51.15, keypoints 49.10, both 56.95. So fusion adds about +6. "Language-aware label smoothing" (soften labels of similar-meaning words) adds +1.22 top-1 (57.19 to 58.41). No GPU numbers.
- **SAM-SLR v2** ([arXiv 2110.06161](https://arxiv.org/abs/2110.06161), VERIFIED (text)). AUTSL (Turkish) top-1: 2D keypoints 96.47, 3D keypoints 96.53, RGB 95.00, optical flow 90.41, depth 93.75; all-modality ensemble 98.02. WLASL2000: keypoints 51.50 (best single input), RGB 47.51, flow 40.46. The paper says keypoints are the best single input on both. Note: the paper gives two numbers for its WLASL ensemble (59.39 in a table, 57.55 in text).
- **Uni-Sign** ([arXiv 2501.15187](https://arxiv.org/abs/2501.15187), VERIFIED (text)). Pose from RTMPose-x (133 points, 69 used). RGB hand crops 112×112 through EfficientNet-B0. mT5-Base. Pre-trained on CSL-News, 1,985 h. Pose-only vs RGB-pose: WLASL2000 63.13 vs 63.52; MSASL1000 77.88 vs 78.16. Adding 10 % RGB frames costs 1.3× time. GPUs not stated. Fit: the RGB part gives under +0.5 on word tests. Not worth it for us.

### 2.3 Other pose trackers (RTMPose / RTMW / DWPose, Sapiens, SDPose, OpenPose, AlphaPose)

- **For translation**, bigger trackers help a little. On Phoenix (German weather), BLEU: SDPose 11.681, Sapiens 11.525, AlphaPose 11.251, MMPose Wholebody (rtmpose-m) 10.901, OpenPose 10.606, MediaPipe 10.327, SMPLest-X 9.709, OpenPifPaf 9.365 ([O'Brien 2026](https://arxiv.org/abs/2604.24609), VERIFIED (text)). MediaPipe lost at least half a hand's points in 20.22 % (left) and 23.61 % (right) of signing frames. Speed on one V100 GPU: AlphaPose 22.89 fps, Sapiens 3.29 fps, SDPose 0.84 fps; on CPU Sapiens 0.04 fps. They used a 1 B parameter Sapiens.
- **For isolated words**, MediaPipe wins. In the Icelandic test, "MediaPipe clearly outperformed AlphaPose and SDPose", about 5 points higher on all three tasks ([Icelandic ISLR 2026](https://arxiv.org/abs/2609.25862), VERIFIED (text)). On Flemish signs (292 signs, unseen signers), MediaPipe 2D got 45.70 % test, OpenPose 35.86 %, MMPose 36.00 % ([De Coster 2023](https://arxiv.org/abs/2306.17558), VERIFIED (text)).
- **These two findings disagree.** The task differs (translation vs word recognition) and the point sets differ. For our word task and our phone, the word-recognition evidence is the one that fits.
- **Sapiens** is 0.3 B to 2 B parameters at 1K resolution ([Sapiens](https://arxiv.org/abs/2408.12569), VERIFIED (abstract)). Not a phone model.
- **RTMPose** body models: RTMPose-s 72.2 % AP at 70+ fps and RTMPose-m 75.8 % AP at 35+ fps on a Snapdragon 865 ([RTMPose](https://arxiv.org/abs/2303.07399), NOT VERIFIED, from a search snippet). These are body-only (no hand points). I found no phone speed for the whole-body RTMW ([RTMW](https://arxiv.org/abs/2407.08634), NOT VERIFIED). Switching would mean re-extracting all data and losing the MediaPipe sets we already have.

### 2.4 3D hand and body meshes (HaMeR, WiLoR, SMPL-X, SMPLer-X)

- I found **no paper that compares 3D hand meshes with 2D points for isolated word recognition**. HaMeR features are used for sign *segmentation* (cutting sentences into signs) ([Hands-On](https://arxiv.org/abs/2504.08593), NOT VERIFIED, search summary).
- For translation, the body mesh tracker SMPLest-X was worse than MediaPipe (BLEU 9.709 vs 10.327) ([O'Brien 2026](https://arxiv.org/abs/2604.24609), VERIFIED (text)).
- SignX turns many pose formats (SMPLer-X, DWPose, MediaPipe, Sapiens and more) into one learned space, for continuous recognition, not words. No word results ([SignX](https://arxiv.org/abs/2504.16315), VERIFIED (abstract)).
- Fit: no evidence of gain, heavy models, no phone path. Skip.

### 2.5 Optical flow and depth

- Flow and depth are weaker single inputs than keypoints (AUTSL: flow 90.41, depth 93.75, keypoints 96.53; WLASL2000: flow 40.46, keypoints 51.50) ([SAM-SLR v2](https://arxiv.org/abs/2110.06161), VERIFIED (text)). They only help inside big ensembles.
- Most phones have no depth camera. Skip.

### 2.6 Sign "foundation models" and LLM systems (SignGemma, Sign2GPT, Uni-Sign, Sigma)

- **SignGemma**: announced by Google in May 2025. A Google forum post says it is not officially released and access is not available ([forum](https://discuss.ai.google.dev/t/how-to-get-access-to-signgemma/106766), NOT VERIFIED). Reported to work best on ASL to English. Not usable for our language now.
- **Sign2GPT**: translation with a large language model and adapters, on Phoenix-2014T and CSL-Daily. No word recognition ([Sign2GPT](https://arxiv.org/abs/2405.04164), VERIFIED (abstract)).
- **Uni-Sign and Sigma** both use mT5 (hundreds of millions of parameters). Sigma's pre-training data and GPUs were not stated in the parts I read ([Sigma](https://arxiv.org/abs/2509.21223), VERIFIED (text)).
- Fit: none of these runs on a phone. None is trained on our language. Useful later only as ideas for the sentence stage.

### 2.7 Verdict on Part 1

- For our phone app, **keep MediaPipe points**. Every phone-sized result in the literature is points-based. Video models add little on word tests, need far more compute, and may overfit when signers are few.
- If we ever want a video component, the smallest documented one is RGB hand crops through EfficientNet-B0 (Uni-Sign). It added under 0.5 points on WLASL2000. Not worth it.

---

## 3. Part 2: still with MediaPipe points, what works when data is scarce

### 3.1 One-shot and dictionary retrieval (match to the nearest dictionary clip)

This is the most relevant part for our 5,619 one-signer words.

- **Vandendriessche et al. 2025** ([arXiv 2502.20171](https://arxiv.org/abs/2502.20171), VERIFIED (text)). Deeper read:
  - Input: MediaPipe Holistic, body and hand points only. Models that also used mouth points did *worse* at one-shot (no numbers given).
  - Model: PoseFormer (1D convolutions, a small per-frame network, 4 attention layers, 8 heads, embedding size 160). Trained as a classifier on ASL Citizen (83,399 clips, 2,731 signs). Then the classifier head is removed and the encoder is frozen.
  - Matching: attention (a softmax over similarity) between the query embedding and the stored dictionary embeddings.
  - ASL Citizen result: Rec@1 0.751 (I3D 0.631).
  - Flemish dictionary, 10,235 signs: Rec@1 0.374, MRR 0.508, Rec@5 about 67 %. An encoder trained on the Flemish corpus itself got only Rec@1 0.089. The authors say the ASL set wins because it is more diverse, not because of the language. The Flemish corpus is dominated by one pointing handshape.
  - With 100 signs: Rec@1 0.888 (ASL-trained) vs 0.506 (Flemish-trained).
  - Changing which example clip is stored per word: WLASL2000 Rec@1 0.391 ± 0.004; AUTSL 0.581 ± 0.036.
  - The paper does not say whether query signers differ from the dictionary signer. Small inconsistency: text says 0.611, table says 0.614.
  - Licence of the paper: CC BY 4.0. No code link.
  - **What this adds beyond what we tried:** we pre-trained on 250 ASL signs and then trained a 6,420-way head. This paper (a) trains on a set with many more sign types (2,731) and many signers, (b) never fine-tunes on the one-signer dictionary, and (c) matches instead of classifying. New words can be added without retraining.
- **Icelandic low-resource ISLR** ([arXiv 2609.25862](https://arxiv.org/abs/2609.25862), VERIFIED (text)). 1,845 videos, 849 signs, 33 signers. 732 signs have only two clips. The test clip is always from a signer not seen for that sign, so it is "effectively one-shot recognition across signers". Full task (849 signs): SPOTER from scratch 8.36; SPOTER pre-trained on ASL Citizen with the encoder **frozen** 22.61; the same but **not frozen** 13.43; a multilingual OpenHands model 28.86. This is very close to our case.
- **Logos** few-shot with a frozen encoder: 1 clip per word gives 37.07 on WLASL and 82.44 on AUTSL ([Logos](https://arxiv.org/abs/2505.10481), VERIFIED (text)). RGB model, but it shows the same pattern.
- **SignRep** retrieval with no target training: WLASL2000 Rec@1 29.92 ([SignRep](https://arxiv.org/abs/2503.08529), VERIFIED (text)). Different protocol from Vandendriessche, so do not compare the numbers directly.
- **Freeze or fine-tune? Sources disagree.**
  - Freezing won in the Icelandic test (22.61 vs 13.43), where there are about 2 clips per sign.
  - Full fine-tuning won with more data: De Coster 2023 (49.30 fine-tuned vs 46.19 frozen; [link](https://arxiv.org/abs/2306.17558), VERIFIED (text)); Logos on full WLASL (65.57 vs 62.44); Lanza 2026 with 1, 5 or 10 clips per sign ([link](https://aclanthology.org/2026.wslp-1.10/), VERIFIED (text)).
  - My reading: freeze when a word has 1 to 2 clips from one person. Fine-tune when a word has several signers.
- **Why our 5 % is not surprising.** A model trained on WLASL and tested on ASL Citizen (same language, same 1,075 words) got Rec@1 0.0849, against 0.7416 for a model trained on ASL Citizen ([ASL Citizen](https://arxiv.org/abs/2304.05934), VERIFIED (text)). Data set change alone can cut accuracy by about 9 times. The same paper: accuracy rises fast with more clips per sign (25 % of training data: Rec@1 0.162; 100 %: 0.631), and varies 43 % to 75 % across users.

### 3.2 Cross-lingual transfer and multilingual training

- **De Coster 2023** ([arXiv 2306.17558](https://arxiv.org/abs/2306.17558), VERIFIED (text)). Dutch (NGT, 458 signs) to Flemish (292 signs): VGT-only 48.15; fine-tune all 49.30 (+1.15). Joint "language-conditioned" training: 49.52 on Flemish. The authors say the gains over fine-tuning are not significant, but one model is easier to keep.
- **Logos** ([link](https://arxiv.org/abs/2505.10481), VERIFIED (text)). WLASL: trained alone 60.88; transfer with trained encoder 65.57; **joint training with one head per data set** 66.82. The paper says joint training with several heads helps low-resource targets most, and that pre-training size and number of diverse signers matter.
- **Lanza 2026** ([ACL Anthology](https://aclanthology.org/2026.wslp-1.10/), VERIFIED (text), full PDF read). CTR-GCN (1.54 M parameters) on 49 MediaPipe points, trained on Turkish AUTSL, then adapted with 1, 5 or 10 clips per sign to six other languages. Main points for us:
  - A pre-trained donor beats training from scratch by 10.6 points on average (no-donor 28.10 pooled vs 38.70).
  - "Dominance canonicalisation" (mirror clips so the busier hand is always on one side) adds +6.01 points under fine-tune and +5.19 with frozen prototypes.
  - **But plain random mirroring during training (p = 0.5) was on par**: 45.31 vs 44.96. We already mirror. So this adds little for us.
  - Tracking loss census: across 7 corpora, 0.12 % to 65.1 % of clips never detect one hand.
  - Code MIT.
- **Holmes 2023** (Irish SL): pre-training on bigger sets helps; some data set attributes predict good transfer ([CVF page](https://openaccess.thecvf.com/content/ICCV2023W/ACVR/html/Holmes_From_Scarcity_to_Understanding_Transfer_Learning_for_the_Extremely_Low_ICCVW_2023_paper.html), NOT VERIFIED; the PDF was blocked for me). Lanza quotes it: neither donor size nor the count of shared words tracked performance (VERIFIED (text) of Lanza).
- **Bilge 2024** (cross-lingual few-shot, meta-trained on ASL, tested on German and Turkish, per Lanza): benchmark subsets that share word names with the training language transfer no better than disjoint ones (VERIFIED (text) of Lanza; the Bilge paper itself is paywalled, [DOI](https://doi.org/10.1016/j.patcog.2024.110374)).
- **Iconicity paper** ([Artiaga 2026](https://arxiv.org/abs/2603.03316), VERIFIED (abstract)): MediaPipe + MLP + GRU. Transfer of iconic signs: +7.02 % Chinese to Arabic, +1.07 % Greek to Flemish.
- **What this adds beyond what we tried:** we did pre-train then fine-tune with 250 ASL + 262 Indian signs. The documented upgrades are (1) a donor set with many more sign types and signers, (2) joint training with one head per data set instead of two stages, (3) a frozen encoder for the one-signer words. Expect +1 to +6 points on many-signer words, from these papers. None of them tested a "one signer for 5,000 words" case directly except the Icelandic and Flemish dictionary tests.

### 3.3 Self-supervised pre-training on points (SignBERT, SignBERT+, BEST, MASA, Sigma, MoGloss, SignMAE)

- WLASL2000 gains from point-based pre-training: ST-GCN 34.40, SignBERT 39.40, BEST 46.25, SignBERT+ 48.85, MASA 49.06 ([MASA](https://arxiv.org/abs/2405.20666) and [Sigma](https://arxiv.org/abs/2509.21223), VERIFIED (text)). MASA used MMPose points (7 body + 42 hand joints) and pre-trained on the training sets of WLASL, MSASL, NMFs-CSL and SLR500 (400 epochs on RTX 3090s).
- **None of these papers tested a few-labels setting.** MASA varies the amount of pre-training data, not labels.
- SignBERT+ ([arXiv 2305.04868](https://arxiv.org/abs/2305.04868), VERIFIED (abstract)): masks hand points at joint, frame and clip level, with a hand-model prior.
- MoGloss ([arXiv 2611.25333](https://arxiv.org/abs/2611.25333), VERIFIED (abstract)): says the benefit of its pre-training grows as translation training data shrinks. Translation, not words.
- SignMAE ([arXiv 2605.02094](https://arxiv.org/abs/2605.02094), VERIFIED (abstract)): segmentation-driven masking; no numbers on the abstract page.
- SHuBERT (Section 2.1) found pre-training on 98 h vs 984 h changed translation BLEU from 0.7 to 2.2. Self-supervision needs a lot of unlabelled video.
- A MediaPipe keypoint release of YouTube-ASL exists ([record](https://data-dspace.zcu.cz/items/ec23a038-4a87-46ae-aff2-29665739afb9), NOT VERIFIED). That could feed point pre-training later.
- Fit: these help when there is lots of unlabelled signing. We have little unlabelled signing in our language. No paper shows it fixes one-signer words. Later, not now.

### 3.4 Contrastive, metric and text-aligned models (SignCLIP and others)

- **SignCLIP** ([arXiv 2407.01264](https://arxiv.org/abs/2407.01264), VERIFIED (text)). MediaPipe Holistic, 203 points. Text and pose transformers trained together on Spreadthesign: 456,913 clip-text pairs, 18,423 concepts, 41 languages (the abstract says 44), about 500 h. Under three days on one A100.
  - Zero-shot (no target training) R@1: ASL Citizen 0.00, Kaggle asl-signs 0.01, PopSign 0.03, Sem-Lex 0.01. So "zero-shot" does not work out of domain.
  - 10 clips per sign + a linear layer: ASL Citizen 0.23, PopSign 0.31.
  - Fine-tuned + linear: ASL Citizen 0.60 (best other 0.63), asl-signs 0.78 (Kaggle winner 0.89, marked not directly comparable).
  - The authors cannot release the data (Spreadthesign licence). Spreadthesign has usually one signer per concept per language, so it has the same "one signer" weakness as our dictionary.
  - Cross-lingual benefit is a hypothesis in the paper, not shown. Only ASL was tested downstream.
- **Language-aware label smoothing** (NLA-SLR): +0.94 to +1.22 top-1 on WLASL. Cheap to try if we have word meanings. VERIFIED (text).
- **Angle features for cross-lingual few-shot** (fingerspelling only; [Chamachot 2026](https://arxiv.org/abs/2603.09213)): rotation/scale-invariant hand angles transfer frozen across languages (NOT VERIFIED, search summary).
- Fit: a metric loss (pulls clips of the same word together) is the natural way to train the encoder for retrieval in 3.1. SignCLIP itself is not a ready answer for our language.

### 3.5 Learning from weakly labelled continuous video (BSL-1K, "Watch, read and lookup", Varol et al.)

- **Varol et al. 2022, "Scaling up sign spotting through sign language dictionaries"** ([arXiv 2205.04152](https://arxiv.org/abs/2205.04152), VERIFIED (text)).
  - BslDict: 14,210 clips, 9,283 signs, 124 signers. BSL-1K: over 1,000 h of TV.
  - Training only on dictionary clips works badly on continuous signing: mAP 2.68 (seen signs). The authors: "dictionary samples alone do not suffice".
  - Joint training with continuous video plus a contrastive loss across both domains reached 47.93 mAP.
  - Labels mined by dictionary spotting in BSL-1K were then used to train recognisers: 60.9 % (Test-37K) and 70.8 % (Test-2K) top-1. Combined with mouthing labels: 80.8 % and 62.3 %.
  - "dictionary videos of isolated signs tend to be performed more slowly". They sample dictionary clips with random shift and random frame rate.
  - Model is RGB (I3D). The idea is input-agnostic.
- **Pose-based spotting** exists: encoder-only model on pose, 61.88 % accuracy on a word-presence task ([arXiv 2512.08738](https://arxiv.org/abs/2512.08738), VERIFIED (abstract)).
- **Fit:** strong fit for our 652 gloss-annotated sentence videos. We have glosses, which is stronger than subtitles. We can align glosses to time with our CTC model, check each span against the dictionary embedding, and keep confident spans as new training clips from real, different signers. Our own result (adding 2 real signers: 61 to 78) says real signers are the strongest lever we have.

### 3.6 Phonology and handshape supervision (ASL-LEX, Sem-Lex, phoneme heads)

- **Kezar 2023** ([arXiv 2302.05759](https://arxiv.org/abs/2302.05759), VERIFIED (abstract)): predicting phonological features (like handshape) as an extra task gave "nearly 9% absolute gain" on WLASL, from pose input.
- **Sem-Lex** ([arXiv 2310.00196](https://arxiv.org/abs/2310.00196), VERIFIED (text)): 84,568 clips, 3,149 signs, 41 Deaf signers; test signers unseen. SL-GCN on pose.
  - Overall: 66.6 % to 68.6 % with phonology heads (Table 4). The text says 67.7 % to 71.3 %. The paper does not reconcile these.
  - **Few clips per sign:** with 4 training clips, 62.2 % to 68.2 % (+6). With 10 clips, 72.3 % to 73.0 %. So it helps most when data is scarce.
  - Feature accuracy averages 85.8 %; handshape 77.4 %.
- **Zero-shot handshape transfer** ([Granero-Moya 2026](https://arxiv.org/abs/2609.18772), VERIFIED (abstract)): handshape features trained on ASL (PopSign, Sem-Lex) decoded Catalan Sign Language handshapes at 54.5 % with no Catalan labels.
- Fit: we have no phonology labels for our language. A route is to train a handshape head on ASL data and use it as an extra input or extra target. Final-defence work.

### 3.7 Signer-independent training (adversarial signer removal, normalisation)

- **Normalisation is the biggest cheap win in one study**: MediaPipe 2D with normalisation + gap filling 48.15 % vs 40.01 % with neither (Flemish, unseen signers) ([De Coster 2023](https://arxiv.org/abs/2306.17558), VERIFIED (text)). Normalisation: centre on chest, scale by shoulder width; hands centred on wrist and scaled by wrist-to-middle-knuckle length. Please check our pipeline does the hand part too.
- **Adversarial signer removal** (a helper network tries to guess the signer; the main network learns to fool it): Ferreira 2019, Pernes 2020, an Applied Intelligence 2022 paper, and a 2024 Turkish journal paper reporting 94 % / 89 % on BosphorusSign22k / AUTSL ([search summary](https://journals.tubitak.gov.tr/elektrik/vol32/iss3/5), NOT VERIFIED). Zuo and Mak use it for continuous recognition ([arXiv 2212.13023](https://arxiv.org/abs/2212.13023), NOT VERIFIED).
- **Fit for our one-signer words: poor.** For 5,619 words, the signer and the word set are the same thing (only the dictionary signer). A signer-guessing helper cannot separate "who" from "which word" there. It may help the 770 and 81-word groups only.

### 3.8 Data augmentation and synthetic signers

- **HandCraft** ([arXiv 2508.14345](https://arxiv.org/abs/2508.14345), VERIFIED (text)). A small class-conditioned pose generator (CMLPe) on MediaPipe points makes synthetic clips for pre-training. Gains: LSFB +1.2 to +1.3; INCLUDE +0.7 to +3.1; DiSPLaY (55 signs) +2.7 to +9.0. Splits are not stated to be signer-independent. Small internal inconsistency between two tables. Fit: the generator learns from the real clips of each word, so for a one-signer word it can only copy that signer's style.
- **NGT200 avatar** ([arXiv 2409.15284](https://arxiv.org/abs/2409.15284), VERIFIED (text)). Motion capture (3D-LEX) moved onto an avatar, rendered from 3 views, then MediaPipe run on the avatar video. Test on an unseen human signer, front view: 2 real signers only 0.14; + all 3 avatar views 0.43; + avatar + one SignBank human front view 0.48. "The difference between using the human signer from SignBank and the synthetic data is marginal". One held-out signer only. Fit: needs motion capture per word. We do not have it for 6,420 words.
- **Mirroring**: on points, random mirroring helps in-language (80.6 vs 75.8) ([Lanza 2026](https://aclanthology.org/2026.wslp-1.10/), VERIFIED (text)). Lanza cites a paper where flipping RGB frames cost 1.3 points on WLASL. We already mirror points.
- **Our "made-up signers"** changed body shape and paths. The literature gains above came from *real-looking different signers* (human or mocap-driven avatar), not from body-shape changes. That matches our result that made-up signers did nothing for one-signer words.

### 3.9 Pseudo-labelling (model labels unlabelled clips)

- SSLR on WLASL-100 with pose: with 10 % labels 8.1 → 9.7; with 25 % labels 22.5 → 21.3; with 50 % labels 35.3 → 36.8 ([arXiv 2504.16640](https://arxiv.org/abs/2504.16640), VERIFIED (text)). Changes are within about ±1.6 points. Weak evidence.
- Pseudo-labelling of *sentence* video with known glosses is a different, stronger case (Section 3.5).

### 3.10 Test-time or few-clip adaptation to a new signer

- Recent work is for translation, not words: SAME (ACL 2026), a signer-aware mixture of experts adapting at test time ([link](https://aclanthology.org/2026.acl-long.973/), NOT VERIFIED).
- Older HMM work adapted to new signers with speech methods (MLLR, MAP); one report: 80 adaptation sequences gave 78.6 %, 41.6 % relative better than signer-independent (von Agris et al., NOT VERIFIED, search summary).
- **Practical form for a classroom app:** with retrieval (3.1), a teacher can record their own version of a word once and add it to the dictionary index. No retraining. This also solves the "different variant" problem for that classroom. Vandendriessche note that new signs can be added without retraining (VERIFIED (text)).

### 3.11 Model families that do best on points

- **Kaggle Google ISLR** (250 ASL signs): winning model is a 1D-CNN + transformer on MediaPipe landmarks, released as a TFLite (LiteRT) model under MIT ([Hugging Face card](https://huggingface.co/sign/kaggle-asl-signs-1st-place), VERIFIED (text) for licence and format only; architecture details NOT VERIFIED from a [CS231n report](https://cs231n.stanford.edu/2024/papers/live-non-isolated-sign-language-recognition-using-transformers.pdf)). SignCLIP lists the winner at 0.89 top-1 (VERIFIED (text)).
- **PoseFormer** (Vandendriessche): 0.751 Rec@1 on ASL Citizen from MediaPipe points; removing the frame-embedding sub-network drops it to 0.723 (VERIFIED (text)).
- **SPOTER**: best non-pretrained model in the Icelandic test (8.36 on 849 signs; OpenHands models 1.41) (VERIFIED (text)).
- **SL-GCN / CTR-GCN**: SAM-SLR's SL-GCN got 96.47 on AUTSL from 2D keypoints. CTR-GCN at 1.54 M parameters runs on a single RTX 4090 or an Apple M4 laptop (Lanza, VERIFIED (text)).
- Fit: our transformer is in the right family. No paper says a different points architecture fixes one-signer words.

### 3.12 Hand tracking quality

- MediaPipe drops hands often: 20.22 % / 23.61 % of signing frames on Phoenix ([O'Brien 2026](https://arxiv.org/abs/2604.24609), VERIFIED (text)); per-frame hand detection 46.56 % on WLASL-100 vs 78.83 % on AUTSL (Roh 2024, as cited by Lanza 2026, VERIFIED (text) of Lanza).
- Fixes: a better hand region estimate for MediaPipe Holistic ([Moryossef 2024](https://arxiv.org/abs/2405.03545), VERIFIED (abstract), no numbers on the abstract page); anchor-based normalisation and hand reconstruction, reported +6.05 % to 83.26 % on a WLASL subset ([Roh 2024](https://aclanthology.org/2024.signlang-1.36/), NOT VERIFIED; I could not confirm which subset).
- Lanza warns that filling a fully missing hand from the wrist "can impute the artifact" (VERIFIED (text)).
- Fit: cheap to measure. If the dictionary signer's clips and the test signers' clips have different hand-loss rates, part of our 5 % may be tracking, not signing.

---

## 4. Where sources disagree

1. **Best pose tracker.** Translation: SDPose and Sapiens beat MediaPipe by about 1.2 to 1.4 BLEU (O'Brien 2026). Word recognition: MediaPipe beat AlphaPose and SDPose by about 5 points (Icelandic 2026) and beat OpenPose and MMPose (De Coster 2023).
2. **Freeze or fine-tune.** Freeze won at about 2 clips per sign (Icelandic). Fine-tune won with more data (De Coster, Logos, Lanza).
3. **Sem-Lex phonology gain.** Table: 66.6 → 68.6. Text: 67.7 → 71.3.
4. **SHuBERT on Sem-Lex.** Version 1 claims a win (+20.6 %). Version 3 table shows 0.54 vs a baseline of 0.69 (with a footnote).
5. **SignCLIP language count.** Body: 41 languages. Abstract: up to 44.
6. **SAM-SLR WLASL ensemble.** Table 59.39, text 57.55.
7. **Vandendriessche WLASL100.** Text 0.611, table 0.614.
8. **Flip augmentation.** RGB flip cost 1.3 points on WLASL (Kvanchiani 2025, as cited by Lanza). Points flip helped in-language (Lanza).
9. **Video vs points.** On relabelled WLASL, video MaskFeat (79.02) slightly beat points Bi-GCN (77.43). On original labels, points SAM-SLR (58.73) beat the best video model (52.83). Same paper (Sandoval-Castaneda 2023).

---

## 5. (a) Ranked list: at most 5 things worth trying

### 1. Frozen "sign matcher" for the one-signer words (retrieval instead of a 6,420-way head)

- **What:** train an encoder on all many-signer data, freeze it, and label a new clip with the dictionary word whose stored clips are closest.
- **Evidence:** 37.4 % right first on 10,235 Flemish signs from an ASL-trained frozen encoder; 8.9 % if trained on the target corpus (Vandendriessche 2025). One-shot across signers on 849 Icelandic signs: frozen 22.61 vs unfrozen 13.43 vs scratch 8.36 (Icelandic 2026). Frozen 1-shot WLASL 37.07 (Logos). Pre-trained donor +10.6 over scratch at 1 to 10 clips per sign (Lanza 2026). All VERIFIED (text).
- **Data / download / licence:** start with what we have: 81 words × 34 signers, about 770 words × 4 signers, 52 words × 5 signers, Kaggle ASL (94,477 clips), Indian set. Best extra source: ASL Citizen (2,731 signs, 52 signers). No pose release found, so the videos must be downloaded and run through MediaPipe. Licence: Microsoft Research License, non-commercial research use (NOT VERIFIED, from the licence page summary). Train with one head per data set, or with a metric loss.
- **Compute:** first test needs no training: use our current model's last-layer features and nearest-neighbour matching on the 1,218 dictionary-only test clips. Then one encoder retrain: a few Kaggle GPU hours. MediaPipe extraction of ASL Citizen: CPU only, likely one to two days spread over Kaggle sessions (my estimate).
- **Timeline:** first test and a basic version in about one week (mid-defence). Adding ASL Citizen: final defence.
- **Main risk:** if a test person uses a different variant than the dictionary signer, no matcher can fix it. Our landmark-distance check says this is common. Before the mid-defence, have a signer mark which of the 1,218 test clips use the dictionary's variant. Report accuracy on both parts.
- **Bonus for the app:** a teacher can add their own clip of a word to the index without retraining.

### 2. Mine word clips from the 652 real sentence videos (gloss-guided spotting)

- **What:** align each gloss in a sentence to a time span with our CTC model, check the span against the dictionary embedding from item 1, and add confident spans as new training clips from real, different signers.
- **Evidence:** dictionary-only training fails on continuous signing (mAP 2.68), but labels mined by dictionary spotting gave 60.9 % / 70.8 % recognition and 80.8 % when combined with mouthing labels (Varol et al. 2022, VERIFIED (text)). Our own: 2 real signers raised few-signer words from 61 to 78.
- **Data / download / licence:** none new. The brief says the 652 real sentence videos may be used for training. Keep whichever sentence clips are the clean sentence test out of the mining.
- **Compute:** alignment is inference only (minutes to hours). Retraining: a few GPU hours.
- **Timeline:** first count and a small pilot in about one week. Full use by final defence.
- **Main risk:** we do not yet know how many of the 5,619 one-signer words appear in the sentence glosses. Count this first. Signs in sentences are faster and blended, so spans will be noisy. Use random frame-rate sampling of dictionary clips as Varol et al. did.

### 3. Hand-tracking and normalisation audit

- **What:** measure, per data set and per signer, how often MediaPipe loses a hand. Check that hands are normalised by wrist and knuckle length. Try a better hand region or reconstruction if loss rates differ.
- **Evidence:** normalisation + gap filling 48.15 vs 40.01 (De Coster 2023, VERIFIED (text)). MediaPipe drops a hand in about 20 to 24 % of signing frames (O'Brien 2026, VERIFIED (text)); whole-clip hand loss 0.12 % to 65.1 % across 7 corpora (Lanza 2026, VERIFIED (text)). Anchor normalisation + reconstruction reported +6.05 (Roh 2024, NOT VERIFIED).
- **Data / licence:** our own points. Re-extraction only needs our own videos.
- **Compute:** CPU statistics: hours. One retrain: a few GPU hours.
- **Timeline:** about one week.
- **Main risk:** we may already do this. No paper shows it helps one-signer words specifically.

### 4. Handshape (phonology) helper head trained on ASL data

- **What:** train a small head that predicts handshape features (selected fingers, flexion, spread, thumb) on ASL data, and use it as an extra target or extra input.
- **Evidence:** at 4 clips per sign, 62.2 → 68.2 % on unseen signers (Sem-Lex, VERIFIED (text)). "Nearly 9%" on WLASL (Kezar 2023, VERIFIED (abstract)). ASL-trained handshape features read Catalan handshapes at 54.5 % zero-shot (Granero-Moya 2026, VERIFIED (abstract)).
- **Data / licence:** Sem-Lex and ASL-LEX labels; download needed; licences not checked.
- **Compute:** a few GPU hours once data is ready.
- **Timeline:** final defence.
- **Main risk:** no labels in our language. Handshape inventories differ between languages. Gains were measured within ASL.

### 5. Targeted extra real signers for the classroom core words (plus teacher enrolment)

- **What:** pick the few hundred words a classroom needs most. Record 2 to 3 more real signers for those only. Let teachers add their own clips to the matcher.
- **Evidence:** in NGT200, unseen-signer front-view accuracy was 0.14 with 2 real signers, 0.43 after adding one mocap-driven avatar signer (3 views), and 0.48 after also adding one human front view (VERIFIED (text)). ASL Citizen accuracy rises from 0.162 to 0.631 Rec@1 as training data grows from 25 % to 100 % (VERIFIED (text)). Our own: 61 to 78 with 2 real signers.
- **Data / licence:** new recordings with consent.
- **Compute:** small.
- **Timeline:** recording is the bottleneck. Small batch possible before mid-defence if signers are available; otherwise final defence.
- **Main risk:** people time, not compute.

---

## 6. (b) Sounds good, but the evidence says not for our case

| Idea | Why not (now) |
|---|---|
| Switch to a raw-video model (I3D, MViT, VideoMAE, SignRep, SSVP-SLT, SHuBERT, Logos) | Gains over the best points models are about 0 to 2.4 points on WLASL2000. Pre-training costs range from 160 H100-hours (Logos) to about 2 weeks on 64 A100s (SSVP-SLT). With 2 training signers, RGB lost to points (Holmes 2022). Not phone-sized. Logos data is research-only. |
| Fuse RGB with points (NLA-SLR, Uni-Sign, SAM-SLR ensembles) | +0.4 (Uni-Sign, WLASL2000) to about +6 (NLA-SLR, WLASL ablation). Needs video at test time and much more compute. Ensembles of 6 models cannot run on a phone. |
| Switch to Sapiens / SDPose / RTMW / AlphaPose | Better only for translation (about +1.4 BLEU). For words, MediaPipe was as good or about 5 points better. Sapiens is 0.3 to 2 B parameters, 0.04 fps on CPU. Would mean re-extracting everything. |
| 3D hand or body meshes (HaMeR, WiLoR, SMPL-X) | No word-recognition comparison found. SMPLest-X was worse than MediaPipe for translation. Heavy. |
| Optical flow, depth | Weaker single inputs than keypoints. Phones lack depth cameras. |
| LLM systems (SignGemma, Sign2GPT, Uni-Sign, Sigma) | SignGemma not released. Others are translation systems or need mT5-size models. Not trained on our language. |
| Self-supervised pre-training on points (MASA, SignBERT+, BEST, Sigma) | Tested only on many-signer benchmarks, never with few labels. Needs lots of unlabelled signing we do not have. Maybe later with YouTube-ASL keypoints. |
| SignCLIP zero-shot | R@1 0.00 to 0.03 out of domain. Training data cannot be released. |
| Pseudo-labelling isolated clips | Changes within about ±1.6 points (SSLR). |
| Dominance canonicalisation | Random mirroring, which we already do, gave the same transfer (45.31 vs 44.96). |
| More "made-up signers" or body-shape changes | Our own test showed no gain on one-signer words. Literature gains came from real or mocap-driven different signers. |
| Generic pose generators (HandCraft) | Gains 0.7 to 9.0, but splits not signer-independent, and the generator copies the one signer of each dictionary word. |
| Adversarial signer removal | For 5,619 words the signer and the word set are the same, so it cannot separate them. Evidence found is from search summaries only. |

---

## 7. (c) Papers I could not open in full and want the owner to supply

**Paywalled (please get these):**
1. Bilge, Ikizler-Cinbis, Cinbis (2024). "Cross-lingual few-shot sign language recognition." *Pattern Recognition* 151:110374. [DOI](https://doi.org/10.1016/j.patcog.2024.110374). Most relevant: few-shot recognition of signs from a language never seen in training.
2. Adversarial multi-task isolated SLR (identity as a competing task). *Applied Intelligence* (2022). [DOI](https://doi.org/10.1007/s10489-022-03649-3).
3. Pernes et al. (2020). "Learning signer-invariant representations with adversarial training." SPIE vol. 11433. [Link](https://ebooks.spiedigitallibrary.org/conference-proceedings-of-spie/11433/114333D/Learning-signer-invariant-representations-with-adversarial-training/10.1117/12.2559534.full).
4. Kvanchiani et al. (2025). "Training strategies for isolated sign language recognition." *Journal of WSCG* 33(1-2):21-32.
5. von Agris et al., signer adaptation for sign recognition (MLLR / MAP / eigenvoices), RWTH Aachen, about 2006 to 2008.

**Open, but I could not read the full text (blocked or only the abstract read):**
6. Holmes et al. (2023). "From Scarcity to Understanding: Transfer Learning for the Extremely Low Resource Irish Sign Language." ICCV Workshops. [CVF page](https://openaccess.thecvf.com/content/ICCV2023W/ACVR/html/Holmes_From_Scarcity_to_Understanding_Transfer_Learning_for_the_Extremely_Low_ICCVW_2023_paper.html). The PDF returned "403 Forbidden" to me. Want: which pre-training set attributes predict transfer.
7. Kezar, Thomason, Sehyr (2023). "Improving Sign Recognition with Phonology." EACL. [arXiv](https://arxiv.org/abs/2302.05759). Abstract only.
8. Roh et al. (2024). "Preprocessing Mediapipe Keypoints with Keypoint Reconstruction and Anchors for Isolated Sign Language Recognition." [ACL Anthology](https://aclanthology.org/2024.signlang-1.36/). Want: which WLASL subset, and the hand-loss numbers.
9. Moryossef (2024). "Optimizing Hand Region Detection in MediaPipe Holistic..." [arXiv](https://arxiv.org/abs/2405.03545). Abstract only.
10. Kindiroglu et al. (2024). "Transfer Learning for Cross-dataset Isolated Sign Language Recognition in Under-Resourced Datasets." FG 2024. [arXiv](https://arxiv.org/abs/2403.14534). Abstract only. Compares five transfer methods on pose.
11. Kaggle Google ISLR 1st-place write-up. [Kaggle discussion 406684](https://www.kaggle.com/competitions/asl-signs/discussion/406684). The page did not load for me (needs a browser/login).
12. Baytaş and Erdoğan (2024), adversarial signer-independent ISLR. *Turkish J. EECS* 32(3). [Link](https://journals.tubitak.gov.tr/elektrik/vol32/iss3/5).
13. Sigma ([arXiv 2509.21223](https://arxiv.org/abs/2509.21223)): I did not find the pre-training data or GPU budget in the parts I read.

---

## 8. Sources read (with what was read)

| Source | Link | Read |
|---|---|---|
| Vandendriessche et al. 2025, one-shot ISLR | https://arxiv.org/abs/2502.20171 | full text |
| Ingimundarson et al. 2026, Icelandic ISLR | https://arxiv.org/abs/2609.25862 | full text |
| O'Brien et al. 2026, pose estimators for SLT | https://arxiv.org/abs/2604.24609 | full text (first 100k characters) |
| SignRep 2025 | https://arxiv.org/abs/2503.08529 | full text |
| SignCLIP 2024 | https://arxiv.org/abs/2407.01264 | full text (first 100k characters) |
| Uni-Sign 2025 | https://arxiv.org/abs/2501.15187 | full text |
| NLA-SLR 2023 | https://arxiv.org/abs/2303.12080 | full text |
| SSVP-SLT 2024 | https://arxiv.org/abs/2402.09611 | full text |
| Sandoval-Castaneda et al. 2023 | https://arxiv.org/abs/2309.02450 | full text |
| SHuBERT 2025 (v3) | https://arxiv.org/abs/2411.16765 | full text |
| Sigma 2025 | https://arxiv.org/abs/2509.21223 | full text, parts |
| MASA 2024 | https://arxiv.org/abs/2405.20666 | full text |
| De Coster et al. 2023 | https://arxiv.org/abs/2306.17558 | full text |
| Logos 2025 | https://arxiv.org/abs/2505.10481 | full text |
| Lanza 2026 | https://aclanthology.org/2026.wslp-1.10/ | full PDF |
| Holmes et al. 2022 | https://aclanthology.org/2022.sltat-1.7/ | full PDF |
| Varol et al. 2022 | https://arxiv.org/abs/2205.04152 | full text (first 100k characters) |
| Sem-Lex 2023 | https://arxiv.org/abs/2310.00196 | full text |
| HandCraft 2025 | https://arxiv.org/abs/2508.14345 | full text |
| NGT200 2024 | https://arxiv.org/abs/2409.15284 | full text |
| SAM-SLR v2 | https://arxiv.org/abs/2110.06161 | full text |
| ASL Citizen 2023 | https://arxiv.org/abs/2304.05934 | full text |
| SSLR 2025 | https://arxiv.org/abs/2504.16640 | full text |
| Kezar et al. 2023 | https://arxiv.org/abs/2302.05759 | abstract |
| SignBERT+ | https://arxiv.org/abs/2305.04868 | abstract |
| MoGloss | https://arxiv.org/abs/2611.25333 | abstract (search) |
| SignMAE | https://arxiv.org/abs/2605.02094 | abstract |
| Sapiens | https://arxiv.org/abs/2408.12569 | abstract |
| SignX | https://arxiv.org/abs/2504.16315 | abstract |
| Sign2GPT | https://arxiv.org/abs/2405.04164 | abstract |
| Granero-Moya et al. 2026 | https://arxiv.org/abs/2609.18772 | abstract |
| Artiaga et al. 2026 | https://arxiv.org/abs/2603.03316 | abstract |
| Pose-based spotting 2025 | https://arxiv.org/abs/2512.08738 | abstract |
| Moryossef 2024 | https://arxiv.org/abs/2405.03545 | abstract |
| Kindiroglu et al. 2024 | https://arxiv.org/abs/2403.14534 | abstract |
| Kaggle 1st place model card | https://huggingface.co/sign/kaggle-asl-signs-1st-place | page |
| ASL Citizen licence | https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/ | search summary only |
| RTMPose / RTMW | https://arxiv.org/abs/2303.07399 , https://arxiv.org/abs/2407.08634 | search snippets only |
| SignGemma status | https://discuss.ai.google.dev/t/how-to-get-access-to-signgemma/106766 | search summary only |

---

## 9. Three papers supplied by the owner (read by Claude in full, 7 Dec 2026, 13:31)

Read as text made from the PDFs in `december downloaded papers` (the reference lists were skipped; figures were
not seen; in Bilge's Tables 3 and 4 the tick marks were lost, so which row is which input is NOT read).
All numbers below: VERIFIED (text).

### 9.1 Bilge, Ikizler-Cinbis, Cinbis 2024, "Cross-lingual few-shot sign language recognition" (Pattern Recognition 151:110374)
- **What it does.** Matching, not classifying: a clip becomes a vector, a sign is the mean vector of its few
  example clips, the answer is the nearest sign. The model is **trained by practising exactly that** (small
  matching tasks of 5 or 20 signs, again and again), on 120 ASL signs (MS-ASL).
- **Input.** Raw video through a ready video network (I3D trained on Kinetics): the whole picture and the hand
  crops, plus 21 MediaPipe hand points per hand. "using three input modalities ... together leads to highest
  accuracy". One Quadro RTX 5000.
- **Same language (ASL signs never trained), choose among 20 signs:** 1 example 52.2 %, 5 examples 72.4 %
  (choose among 5: 73.9 % and 88.1 %).
- **Other language, never trained:** German (60 signs, SIGNUM): choose among 20, 1 example 61.8 %, 5 examples
  77.4 %. Turkish (60 signs, AUTSL): 25.8 % and 40.9 %. The paper: "the detector mostly fails to detect hands
  in TID".
- **More examples help fast** (German, choose among 5): 84.3 / 93.8 / 95.7 / 96.8 % with 1 / 5 / 10 / 20 examples.
- **Words with the same name in ASL are not read better** than other words ("the signs are greatly diversified
  between different sign languages").
- **Limits for us.** The choice is among 5 or 20 signs, never thousands, so the numbers do not carry over to
  6,420 words. Nothing is said about whether the example clip and the question are from different people. The
  video part needs our raw videos.
- **What it adds.** (a) A second, independent paper where matching carries over to a language never trained.
  (b) A training recipe for the matcher: train it on matching tasks, not as a classifier that is frozen later.
  (c) Numbers for "a teacher adds a few clips of a word": 1 to 5 clips is worth 10 to 16 points here.
  (d) How well it carries over depends strongly on the target data (62 against 26), and on the hands being found.

### 9.2 Kvanchiani et al. 2025, "Training Strategies for Isolated Sign Language Recognition" (arXiv 2412.11553v2)
- **What it does.** A training recipe for **video** models (MViTv2-S / B, I3D; RGB only, no points): speed
  changes (speed up, slow down, random frame drop / add), a random shift of the sign's start and end, picture
  changes (quality, colour, CutMix and MixUp), a helper output that predicts where the sign starts and ends,
  and a loss weighted by how much of the sign is in the window. Four H100 GPUs.
- **Gains of the recipe (MViTv2-S, top-1):** WLASL 49.83 to 56.37; AUTSL 91.69 to 95.62; Slovo 71.45 to 81.57;
  SlovoExt 81.55 to 87.31. I3D gains 1.72 on average.
- **Which part matters (SlovoExt, 87.31 with everything):** without all picture changes -4.06 (CutMix and MixUp
  alone -1.89); without all speed / shift changes -0.54 (slow down alone -0.66); without the start / end helper
  -0.52; without the weighted loss -0.05.
- **Best numbers:** WLASL 62.89 % (the same model first trained on the Russian set SlovoExt: 1,001 signs,
  51,000 videos); Slovo 78.21 % mean accuracy.
- **Mirror:** on WLASL (video) mirroring every clip made it 1.3 lower; on AUTSL 0.11 higher. Some signs change
  meaning when mirrored.
- **Code is released, trained sign models are NOT in the repository** (checked 7 Dec 2026, 13:37:
  github.com/ai-forever/TrainingStrategiesISLR holds code and 16 configs, no model files, no releases, no
  licence file; the only link in a config is to general Kinetics start weights, not a sign model). The paper
  says models are released; none was found there. The data set is "for research purposes only".
- **Limits for us.** All its data sets have many signers per sign (Slovo 194 signers). It does not test few
  examples or few signers. Its best video number on WLASL (62.89) is below the best points number (64.54).
- **What it adds.** (a) NOT a ready model (see above): only a recipe; originally noted as a candidate for "big
  ready-made model, frozen, plus matching", now that the model need not fit on a phone. (b) Starting from
  another sign language helps a video model too (56.37 to 62.89 on WLASL). (c) We already use speed changes
  and frame drops; the start / end helper is new for us but worth about half a point there. (d) Our mirror
  (1 clip in 4) deserves a check with a signer for signs that must not be mirrored.

### 9.3 Sharma, Gupta, Kumar 2021 / 2023, "Continuous sign language recognition using isolated signs data and deep transfer learning" (J. Ambient Intell. Humaniz. Comput. 14:1531-1542)
- **What it does.** Indian Sign Language with **motion sensors on the forearms** (no camera). 50 single signs
  (10,000 recordings, 10 people) and 40 sentences of 2 to 5 words (4,000; 11 signed, 29 made by joining the
  single-sign signals). CNN + two BiLSTM layers + CTC, 17.8 million parameters.
- **Trained on single signs only, tested on sentences: 4.4 %.** Trained on sentences: 89.9 %.
- **Words first, then only the last layers retrained on sentences:** 90.1 % (only the output layer: 45.9 %).
- **With few sentence examples** (3 / 7 / 10 recordings of each sentence): from scratch 38.3 / 75.9 / 83.4 %;
  words first 74.1 / 83.1 / 83.8 %. Word error with 3 recordings: 65.67 % against 28.93 %.
- **Limits for us.** Sensors, not video. The test sentences are the same 40 sentences as in training, by the
  same 10 people (70 / 30 split of recordings), so it shows reading KNOWN sentences from few examples, not new
  sentences and not new people.
- **What it adds.** Nothing new on the word problem. It agrees with our own stages: single signs alone do not
  read sentences (their 4.4 %; our stages A to D), and known sentences are read once a few real examples are
  in training (their 90 %; our stage B test 2: 91 to 95 % exactly right). For the sentence stage it supports
  "start from the word model and retrain the last layers" when there are only about 3 examples of a sentence.

### 9.4 Does this change the ranked list of section 5?
No change of order. Three additions:
1. **Item 1 (frozen matcher)** is supported by a second paper (Bilge), and gets a better recipe: train the
   encoder on matching tasks. Its numbers are for a choice among 20 signs, so they say nothing about 6,420.
2. **A new option under item 1:** a ready video model trained on many signers (Kvanchiani's repository has no
   trained sign model, so one with downloadable weights is still to be found;
   also Logos from the same group) used frozen with matching. Possible now because the owner said (7 Dec) the
   model may run on a classroom machine instead of a phone. It needs our raw videos; PakSign has points only.
3. **Item 5 (teacher adds clips)** gets numbers: 1 to 5 example clips raised matching by 10 to 16 points (Bilge).

Papers of section 7 now received: 1 (Bilge) and 4 (Kvanchiani). Still open: 2, 3, 5.
