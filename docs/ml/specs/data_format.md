# Data format spec

## Folder layout (repo root `D:\rumooz`; `data/raw`, `data/landmarks`, `models/` are gitignored; manifests and text QC outputs such as `qc_summary.json` are committed; QC images `data/qc/**/*.png|jpg` are NOT, because they show identifiable signers, including a child)
```
data/
  raw/                         # original videos, NEVER in git
    psl_dictionary/<catId>-<category>/<wordId>-<slug>.mp4
    psl_stories/<collection>/<storyId>-<slug>.mp4
    own_recordings/<signer_id>/<gloss>_<take>.mp4
  landmarks/                   # whole-video landmark files (.npz)
    psl_dictionary/<catId>-<category>/<wordId>-<slug>.npz
    ...
  manifests/
    psl_dictionary_index.csv   # crawl index (one row per word page)
    clips.csv                  # one row per clip (ClipRecord), see below
  qc/                          # plots, contact sheets, extraction reports
models/                        # .task / checkpoint files, NOT in git
```

## Landmark file (.npz), see `rumooz_ml/landmarks.py`
- `lm`: float16 array `(T, 543, 3)`, order = pose 33 | left hand 21 |
  right hand 21 | face 468. MediaPipe normalised coordinates (x, y in [0,1],
  y down; z relative depth). **Missing = NaN.**
- `meta`: JSON string: source_video, fps, n_frames, mediapipe_version,
  landmark_model, detection rates.
- One file per SOURCE VIDEO. Clips are frame ranges into it (manifest
  `start_frame` / `end_frame`), so splitting never duplicates data.
- Normalise (shoulder-centred, shoulder-width scaled) at load time, not on disk.

### Format v2 extras (`scripts/extract_landmarks_v2.py`, `rumooz_ml/landmarks_io.py`)
v2 keeps `lm` and `meta` exactly as above (so `landmarks.load_clip` reads v2 files unchanged)
and adds OPTIONAL per-frame arrays; `meta` gains `"format_version": 2` and `"extras"`:

| key | dtype, shape | meaning |
|---|---|---|
| `vis` | float16 `(T, 33)` | BlazePose visibility per pose landmark; NaN when no pose was detected |
| `t_ms` | float64 `(T,)` | frame timestamp from OpenCV `CAP_PROP_POS_MSEC` (exposes dropped / irregular frames; the M1 videos are 24.78 fps, not 25) |
| `luma` | uint8 `(T,)` | mean grey level of the frame, 0-255 (fade-in / fade-out and dark-frame trimming in `splitter.split_repetitions(brightness=...)`) |

**Loaders must treat these keys as optional**: files written by `scripts/extract_landmarks.py`
(M1 and the current bulk extraction) do not have them. Use `landmarks_io.load_extras(path)`,
which returns only the keys present. `landmarks_io.validate_clip(path)` checks a file
(np.load, `lm` float16 `(T, 543, 3)`, meta JSON, `n_frames == T`, extras shapes); v2 resumes with it.
v2 writes atomically (`<name>.npz.tmp` then `os.replace`) and appends one CSV row per video to
`<out>/_extraction_report_v2.csv`.

## Manifest `clips.csv` (`rumooz_ml/manifest.py`)
| field | meaning |
|---|---|
| clip_id | unique, e.g. `dict-63-4124-r1`, `own-s07-HELLO-t2` |
| gloss / gloss_urdu | label (English gloss upper-case) |
| source | psl_dictionary, psl_story, signspeak, wlpsl, own_recording, synthetic_avatar, other |
| landmarks_path | path of the whole-video npz, relative to `data/` |
| category, source_url | from the crawl |
| signer_id | REQUIRED for signer-independent splits |
| repetition | "1"/"2" for dictionary clips |
| start_frame, end_frame, fps, n_frames | clip location in the npz |
| mediapipe_version | must match the phone model |
| split_method | rest / dip / midpoint (splitter) |
| qc_status | unchecked / ok / bad / fixed |
| is_test_only | "1" = never train on it |
| notes | free text |

## Decisions to record here (Claude Code: fill in)
- Landmark model used for training: **M1 (provisional): legacy MediaPipe Holistic,
  `mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=2)`, mediapipe
  0.10.21 (Python 3.11 venv `.venv-extract`), every frame at native fps.** Chosen because it is
  exactly what OpenHands used for the INCLUDE pose files behind its checkpoints
  (`openhands/datasets/pipelines/generate_pose.py`). The `pose_landmark_heavy.tflite` model is
  downloaded by mediapipe on first use.
- Landmark model used on the phone: ______ (must match; still open, Phase 0 CHECKPOINT with
  Waleed. If the phone runs the Tasks-API HolisticLandmarker or separate Pose/Hand landmarkers,
  re-extract with the matching model or measure the domain gap.)
- Index CSV `data/manifests/psl_dictionary_index.csv` columns (M1): word_id, gloss, gloss_urdu,
  gloss_roman, category, category_id, category_slug, page_url, video_url, n_videos,
  extra_video_urls, local_path (relative to `data/`), sha256, bytes, duration_s, fps, n_frames,
  width, height, method (playwright / html), crawled_at.
- OpenHands input: 27 points (`landmarks.OPENHANDS_27`), x/y only, NaN -> 0, clip-level
  shoulder centring and scaling (`openhands_compat.to_openhands_input`).
- Average sign length after splitting (frames, at ___ fps): ______ → window W = ______
- Signer count found in the dictionary: ______
