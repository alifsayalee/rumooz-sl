# 02. Datasets: what exists, what it's good for

Checked online on 25 Oct 2026 unless marked "unchecked". Links in `sources.md`.

## PSL: sign-level

| Source | What | Size | Format / licence | Use | Caveats |
|---|---|---|---|---|---|
| **PSL Dictionary**, psl.org.pk (FESF / Deaf Reach) | Each word signed twice in one video, with English/Urdu captions | FESF pages say 5,000 / 6,000 / 7,000 words (grew over time) | MP4 per word; FESF owns it ("all PSL content freely available" per their app listing) | **Main training source** | Few signers (Hamza & Wali: 63 of their 80 words by one woman, the rest by two men and a woman). Site rebuilt (Next.js). Get FESF's written OK |
| **hmhamza/psl-dataset** toolkit | Scrape → download → crop captions → split into 2 reps | — | MIT, Selenium | Reference for Phase 1 | Midpoint split (after trimming 0.7 s each end); Selenium paths may be stale |
| **SignSpeak** (COMSATS Abbottabad FYP) | 60+ words × 70 samples (50 webcam + 20 phone), fixed 60 frames | 435 MB | MediaPipe **hand** landmarks (x, y, z); Apache-2.0; HF + Kaggle | Extra PSL signers/sessions | Hands only (no pose/face). Their own notes mark many words as not detected on mobile. Signer count not stated |
| **WLPSL** (Kaggle) | Word-level PSL videos | 31 words, 248 videos | Video | Small extra | Unchecked licence |
| **Saad Butt PSL** (Kaggle, Univ. of Lahore FYP) | 37 Urdu letters + 12 words, 9 non-expert signers | ~2,000 + ~700 images | OpenPose keypoints | Fingerspelling only | Static |
| **UAlpha40** (Mendeley) | Urdu alphabet: 36 static + 4 dynamic | 22,280 images (2,897 original), 393 videos | Images/videos | Fingerspelling only | — |
| **PkSLMNM** (Mendeley, Bahria) | 7 affective facial expressions × 100 people | — | MP4 | Non-manual/face only | Not lexical signs |
| UMT "Pakistan Sign Language (Dataset)" | Deaf signers, alphabets/numbers/common words | unknown | thesis record | Maybe | Access unclear (unchecked) |
| PakSign / Efficient-Sign (NUST) | 52 signs, 5 signers | — | — | Proposal baseline | Public availability NOT confirmed: email authors |
| PSL-CFRT | Continuous PSL fingerspelling, multi-view | unchecked | — | Maybe later | Unchecked |

## PSL: continuous (sentences)

| Source | What | Use | Caveats |
|---|---|---|---|
| **psl.org.pk/stories** | 3 collections: "PSL Stories" (33 stories), "Quaid Say Baatein", "UWR Readers"; English/Urdu switch on each page | Real sentence **test set** (after glossing), sign spotting, pretraining | Subtitle format unknown (text track vs burned-in); signer count unknown; site also advertises "animated stories" |
| psl.org.pk Teacher Tutorials / Classroom Demos / Volunteer videos | More continuous PSL | Pretraining, spotting | Unchecked |
| PSL creators (e.g. Hassan Ahmad's YouTube, Deaf Crew TikTok) | Natural continuous PSL, no labels | Unlabelled pretraining only | Ask the creators first (copyright is separate from IRB) |

## Related sign languages (pretraining / transfer)

| Source | What | Size | Use |
|---|---|---|---|
| **OpenHands** (AI4Bharat, ACL 2022) | Library + released pose datasets for 6 sign languages, 4 ISLR model checkpoints per dataset, ISL self-supervised pretraining corpus | 1,129 h ISL (MediaPipe Holistic poses, ~250 GB, >100M frames) | ISL-pretrained encoder → fine-tune on PSL |
| **INCLUDE** (ISL) | Isolated ISL | 263 signs, 7 deaf signers, 4,287 videos | ISL fine-tune / transfer |
| **iSign** (ISL, ACL 2024 Findings) | ISL video ↔ English sentence pairs | 118k pairs | Later: sentence-level pretraining |
| **Google Kaggle "asl-signs"** (PopSign) | Isolated ASL, MediaPipe Holistic landmarks; competition target was an on-device TFLite model | ~95k clips, 250 signs | Landmark-encoder pretraining; proven phone-size architectures |
| ASL Citizen | Crowdsourced isolated ASL | 2,731 signs, 52 deaf/HoH signers | Optional pretraining |
| NGT200 (Dutch) | Human + avatar signer poses, 3 views | 200 signs | Example of avatar synthetic data |

## Facts worth remembering
- PSL ↔ ISL: 62–71% shared signs (Woodward), Karachi–Delhi 76%.
- MediaPipe Holistic in OpenHands: 75 body+hand keypoints, they used 27 in 2D.
- Kaggle asl-signs stores 543 landmarks per frame (face 468, hands 2×21, pose 33)
  in a different ORDER from ours; convert on import.
