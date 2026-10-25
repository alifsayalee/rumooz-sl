# Handoff brief: data pipeline and first experiments

Goal for the mid defense: one honest results table measured on real people the
model never saw, plus a working demo, plus a clear plan for sentences.

Work top to bottom. Stop at each **CHECKPOINT** and report to a human.

---

## Phase 0: setup
- Separate venvs (`.venv`, Python 3.12; `.venv-extract`, Python 3.11 for MediaPipe). Install `requirements-core.txt` (see `scripts/setup_env.ps1`).
- `python -m pytest tests -q`: 37 tests pass.
- Add `data/` and `models/` to the root `.gitignore` (raw videos and model files never go in git).
- Decide the landmark model:
  - Current PyPI mediapipe (0.10.33) has **no** `mp.solutions.holistic`; it
    uses the Tasks API (`HolisticLandmarker`, needs a `.task` model file).
  - Check what the Flutter/Android side can run (Holistic Landmarker vs separate
    Pose + Hand + Face landmarkers). Training must match the phone.
  - Write the decision + versions into `docs/ml/specs/data_format.md`.

**Done when:** tests pass; landmark model + version decision written down.
**CHECKPOINT** (the decision affects the app; confirm with Waleed).

## Phase 1: crawl the PSL dictionary
- Site is rebuilt (Next.js). Word pages look like
  `https://psl.org.pk/dictionary/<catId>-<category>/<wordId>-<slug>`.
  Find how the page exposes the video file URL (HTML, JSON in the page, or an
  API call; check the browser network tab).
- The 2024 toolkit `github.com/hmhamza/psl-dataset` (MIT) is a reference for
  steps (scrape → download → crop → split) but its Selenium paths may be stale.
- Polite crawler: ~1 request/second, custom User-Agent, cache pages, resumable.
- Output `data/manifests/psl_dictionary_index.csv`: category, category_id,
  word_id, gloss (English), gloss_urdu, page_url, video_url.
- Pilot 20 words → **CHECKPOINT** → full crawl.

**Done when:** index covers every dictionary word; counts per category logged.

## Phase 2: download + extract landmarks
- Download videos to `data/raw/psl_dictionary/` (gitignored). Expect about
  1–2 GB total (estimate from Hamza & Wali: 80 clips ≈ 13.8 MB).
- Run `scripts/extract_landmarks.py` on 3 videos first; plot landmarks over
  frames; confirm left/right hands are the SIGNER's left/right. Then batch with
  `--workers`. Rough timing: ~8 s per 5-s clip per core, so hours, not days.
- Store whole-video landmarks (`data/landmarks/psl_dictionary/*.npz`).

**Done when:** every video has an `.npz`; extraction report shows detection
rates; failures listed.

## Phase 3: split repetitions + QC
- Use `rumooz_ml.splitter.split_repetitions` (rest-pose based; falls back to
  "dip" then "midpoint"). Tune `threshold` on ~20 videos.
- Save QC plots (activity curve + cut points) for a random 50; a human checks.
- Manifest rows: one per repetition, `start_frame`/`end_frame` into the
  whole-video npz, `split_method`, `qc_status`.

**Done when:** manifest exists; ≥95% "rest" or "dip"; "midpoint" ones listed.
**CHECKPOINT** (human eyeballs QC plots).

## Phase 4: label signers
- The dictionary does not say who signs each video. Hamza & Wali found 63 of 80
  words signed by one woman, so expect a handful of signers.
- Cluster by face (face-mesh geometry or a small face-embedding model) plus
  clothing colour; make a contact sheet (one thumbnail per video, grouped).
- A human confirms; write `signer_id` into the manifest.

**Done when:** every dictionary clip has a `signer_id`.
**CHECKPOINT**.

## Phase 5: other data
- SignSpeak (COMSATS): Hugging Face `mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset`
  (Apache-2.0, MediaPipe HAND landmarks only, 60+ words × 70, fixed 60 frames).
  Convert into our layout (pose/face NaN). Note: hands-only.
- WLPSL (Kaggle `jahanzebnaeem/wlpsl`, 31 words, 248 videos): extract like Phase 2.
- Pretraining sources: OpenHands (AI4Bharat; ISL pose corpus + checkpoints;
  check download links still work and copy their exact 27-keypoint selection
  into `landmarks.OPENHANDS_27`), Google Kaggle `asl-signs` (~95k clips, 250
  ASL signs, MediaPipe Holistic landmarks in a different landmark order).
- Ask before downloading anything over ~1 GB.

## Phase 6: stories, tutorials, demos (continuous PSL)
- `psl.org.pk/stories` has 3 collections ("PSL Stories" = 33 stories, "Quaid
  Say Baatein", "UWR Readers"); also `/learning-tutorial`, `/teacher-tutorial`,
  `/volunteer-resources`.
- Find out: are English/Urdu subtitles separate text tracks or burned into the
  video? (Burned-in → OCR with Urdu + English.) How many signers? Any animated
  (non-human) stories? Report before building OCR.
- Extract landmarks; cut by subtitle line; manifest with `source=psl_story`.
**CHECKPOINT** (report subtitle format + counts).

## Phase 7: baselines (reproduce the published PSL numbers)
- Two different 80-word sets: `configs/hw2023_vocab.txt` (Hamza & Wali 2023,
  best 93.33% / 94.58%) and `configs/hw2025_vocab.txt` (2025, one-handed
  signs only, 92.5%). Overlap: 58 words.
- Train a small landmark model (start: LSTM/GRU or small transformer; then
  ST-GCN) on repetition 1, test on repetition 2 (`splits.repetition_split`).
- Report top-1 / top-5. Label clearly: "same signer, same video".

## Phase 8: the real test set (tooling)
- A simple recording flow (script or app screen): prompt a gloss → record 2
  attempts → save video + landmarks → write manifest rows with
  `source=own_recording`, `is_test_only=1`, `signer_id`.
- Target: ~10 people × 50 signs × 2 repetitions ≈ 1,000 clips. Pick the 50
  signs from words present in the dictionary (and ideally SignSpeak).
- Consent form fields per IRB.

## Phase 9: main experiment (the mid-defense table)
Same model, same test set (new people), four rows:
1. Train from scratch on dictionary data.
2. + landmark augmentation (`augment.random_augment`; keep only augmentations
   that help on THIS test set).
3. + ISL pretraining (OpenHands) and/or ASL pretraining (Kaggle), then fine-tune.
4. + extra PSL signers (SignSpeak, own non-test volunteers) and, later, avatar signers.
Report top-1/top-5 and a per-sign confusion list.

## Phase 10: continuous (sentences)
- Training: `stitch.sample_stitch` (2–4 signs, raw cuts) + `stitch.window_crops`
  (Zuo windows + background class from rest/transition frames).
- Inference: sliding window (stride 1) → `postprocess.OnlineDecoder` (B=7) or
  `ThresholdDecoder` (0.51).
- Evaluate WER (`metrics.corpus_wer`) on (a) stitched validation sentences and
  (b) 30–50 glossed story lines (the real test).
- Measure latency like Zuo: algorithmic latency (window length) and per-window
  processing time on a mid-range Android phone.

See `research/04_continuous_plan.md` for details and the story "sign spotting" idea.
