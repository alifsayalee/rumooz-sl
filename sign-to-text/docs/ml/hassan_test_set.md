# Hassan Ahmad: second new-signer test set

## Source and permission
- Videos: YouTube channel @HassanAhmad7x (Hassan Ahmad, a deaf PSL teacher). He gave the team permission to use
  his videos for this FYP.
- The videos stay **local only**, in `data/raw/hassan/` (gitignored). They never go to GitHub or Kaggle.
  Landmarks (`data/landmarks/hassan/*.npz`) may go into the private Kaggle landmarks dataset.
- Layout of the videos: one signer, waist up, plain coloured background. The English word is written on screen to
  his right while he signs it. He rests with his hands clasped in front of his belly, and signs each word about
  twice.
- Downloaded: the 22 vocabulary videos listed in `scripts/hassan_download.py`. Skipped: "ASL Alphabets Signs"
  (American Sign Language) and the Urdu / English alphabet videos.
- "Different Countries" (hBYeoVz-Gg4) is downloaded but not segmented. It is a vertical outdoor vlog with a
  moving camera and a crowd, not the studio layout, and none of its country names is one of our 100 words.
- The downloaded files are MPEG-TS streams (YouTube HLS) with a `.mp4` name. ffmpeg's `-ss` seeking is off by up
  to about 1.5 s in them, so every script reads them frame by frame with OpenCV.

## Pipeline (all scripts run in `.venv`, except landmark extraction)
| step | script | output |
|---|---|---|
| 1 download | `scripts/hassan_download.py` (yt-dlp, video only, best H.264 resolution) | `data/raw/hassan/<id>.mp4`, `hassan_index.csv` |
| 2 caption segments | `scripts/hassan_segment.py` (text mask every 0.2 s + OCR with easyocr) | `data/qc/hassan/segments_raw/`, contact sheets `data/qc/hassan/sheets/` |
| 3 matching | `scripts/hassan_match.py` (+ `configs/hassan_aliases.csv`, `configs/hassan_segment_overrides.csv`) | `configs/hassan_segments.csv`, `configs/hassan_test_pairs.csv` |
| 4 clips + landmarks | `scripts/hassan_clips.py` (cut, extract in `.venv-extract`, finalize, sheets) | `data/raw/hassan/clips/`, `data/landmarks/hassan/`, `data/qc/hassan/landmarks_qc.json` |
| 5 same-sign sheets | `scripts/hassan_pair_sheets.py` | `data/qc/hassan/pairs/<wordId>-<slug>.jpg`, `pairs_overview_NN.jpg` |
| 6 evaluation | `scripts/hassan_eval.py` + `eval.extra_test_sets` | `<run>__hassan__pred.csv` / `__logits.npy` |

Pure logic (caption runs, caption matching, active part) is in `rumooz_ml/hassan.py`, tested in
`tests/test_hassan.py`.

### Caption segmentation
- Every 0.2 s, the region right of the signer (x 42–99 %, y 12–84 % of the frame) becomes a binary text mask:
  unsaturated pixels with every channel at least 228 (white text). In "Color Signs" the text is black on white,
  which is detected automatically.
- A caption segment is a run of samples with the same mask: IoU with the previous sample at least 0.93.
  A new word changes the mask abruptly. One-sample drop-outs are bridged.
- easyocr reads each run at 25 %, 50 % and 75 % of its length; the reading with the highest confidence wins.
  Neighbouring runs with the same text are merged.
- A segment runs from the caption's appearance to the next caption change.
- Intro / outro subtitles in the black bar at the bottom are outside the region.

### Matching captions to our 100 words
- Normalised text (lower case, punctuation removed) must equal one of our `english_label`s exactly.
  Otherwise a listed alias in `configs/hassan_aliases.csv` is needed. There is no fuzzy matching.
- Numerals match number words only for the same number ("4" ↔ "Four").
- "A / B" captions match if one alternative is our word.
- Strong = same word or spelling variant. Weak = related form, for example a compound ("Elder Brother" for
  brother) or a related concept ("Home" for house), used only when no plain caption exists.
- Blocked: "Grand Father", "Grand Mother" and other different concepts.

### Active part
- Hassan's rest pose is in frame, so the dictionary splitter's wrist-height threshold does not work.
- `rumooz_ml.hassan.active_range` measures, per frame, the distance of the wrists from his rest pose, in
  shoulder widths. It keeps the splitter's hand gating (a wrist counts only while MediaPipe detects that hand).
  The rest pose is pooled over all his clips: the lowest wrist positions.
- The threshold adapts to each clip: 30 % of the way from its quiet level (5th percentile) to its signing level
  (95th percentile), and at least 0.35 shoulder widths. A fixed 0.5 merged the two repetitions when the hands
  stayed half-raised between them ("1 Month", "1 Year"), and missed small signs near the rest pose ("Good").
- Gaps under 0.5 s are merged and runs under 0.25 s dropped.
- The test clip is the **first repetition**, padded by 0.15 s, like one dictionary take.
- Each segment usually shows the sign twice; the second repetition is not used.

- The downloaded videos are 1080p H.264 (YouTube offers no higher resolution for them); index:
  `configs/hassan_videos.csv` (copy of `data/raw/hassan/hassan_index.csv`).

## Results (26 Oct 2026)
- **Videos:** 22 downloaded, 21 at 1920x1080 and "Different Countries" at 1080x1920 (vertical), 25 or 30 fps,
  722 MB in total. 20 were segmented: "Different Countries" (vlog) and "COVID-19 in Signs" were skipped.
  COVID-19 has magenta captions on a busy background that the text mask cannot see, and none of its captions
  (read by eye) is one of our words.
- **Segments:** `configs/hassan_segments.csv` has 304 caption segments: 262 words, 20 title cards, 20 closing
  logo cards and 2 explanatory captions ("and so on....").
  - OCR errors fixed by hand in `configs/hassan_segment_overrides.csv`: numbers 10, 11 and 17, and the
    two-line vegetable and salon captions.
  - Every segment was checked on the contact sheets `data/qc/hassan/sheets/<video>_NN.jpg`.
- **Matches:** 41 of our 100 words, in `configs/hassan_test_pairs.csv`.
  - 36 strong.
  - 5 weak: "1 Week", "1 Month" and "1 Year", where the number may be incorporated into the sign; "Welcome",
    whose sense was unclear; and "Home" for house.
  - Captions that were not matched include Father, Grand Father, Elder Brother and Thank you.
- **Same sign as psl.org.pk** (`configs/hassan_same_sign_pass1.csv`): 18 same, 2 different (year, wait),
  21 unsure. This is a still-frame review by a non-signer, and a PSL-fluent / deaf reviewer must confirm it.
  - "Leaning same, low confidence" pairs were kept as unsure.
  - Subsets in `configs/hassan_test_subsets.json`: clean = 18, full = 39.
- **Landmarks:** 41 clips, 11,950 frames, in `data/landmarks/hassan/<seg_id>.npz`.
  - Format: (T, 543, 3) float16, v2 extras, meta `signer_id = hassan`, `is_test_only = 1`.
  - Detection rates: pose 100 %, left hand 99.7 %, right hand 98.6 %. Inside the active part, at least one
    hand is detected in 100 % of frames.
  - 99.8 % of the detected hand points are inside the frame. The worst clip is Airplane: its right hand is
    detected in 67 % of active frames, because the arm sweeps to the frame edge.
  - Every clip has two active runs (the sign shown twice). The first one is used, mean 3.2 s.
  - QC sheets with the skeleton drawn in: `data/qc/hassan/landmarks/*.jpg` (5 clips).
- **Pair sheets:** `data/qc/hassan/pairs/<wordId>-<slug>.jpg`, with overview pages
  `data/qc/hassan/pairs_overview_01..06.jpg`.

## Evaluation
- **M3 saved no model weights**, only metrics and predictions, so the M3 models cannot score new clips.
- From M5 on, `train.save_checkpoint: true` (already in `m5_grid.yaml`) writes `<run>__model.pt`.
  `scripts/hassan_eval.py score <out_dir>` then re-scores every saved model on the Hassan clips with the loader
  settings stored in the model file, without retraining.
- Alternatively, a grid run can score Hassan itself with the opt-in `eval.extra_test_sets`
  (`rumooz_ml/extra_tests.py`); `python scripts/hassan_eval.py config` prints the lines to add.
- Without that key nothing changes. It is not part of the data hash, and pilots (`test_on: heldout_take`)
  ignore it.
- Both routes write `<run>__hassan__pred.csv` / `__logits.npy`. `hassan_eval.py summarize <out_dir>` prints
  top-1 / top-5 on all, clean and full.
- Kaggle needs `data/landmarks/hassan/*.npz` in the landmarks dataset. `scripts/package_for_kaggle.py` copies
  all of `data/landmarks/**`, so the next landmarks version includes them.

## Limitations
- One signer, one take (the first repetition) per word. The videos are teaching videos: the signs are slow and
  clear, and each is shown twice.
- The same-sign verdicts are a non-signer's reading of still frames.
- The activity trimming is automatic. "Day" (1.4 s) may start late.
