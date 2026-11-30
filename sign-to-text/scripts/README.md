# Scripts still to write (in phase order, see docs/ml/HANDOFF_BRIEF.md)

| Script | Phase | Does |
|---|---|---|
| `crawl_dictionary.py` | 1 | **Exists (M1)**, word-page URLs or category pages -> index + MP4s (download built in). Originally planned: Build `data/manifests/psl_dictionary_index.csv` (category, ids, gloss, Urdu, page URL, video URL). Polite, cached, resumable. `--limit 20` for the pilot |
| `download_videos.py` | 2 | Download from an index CSV into `data/raw/...`; skip existing; checksum; log failures |
| `extract_landmarks.py` | 2 | **Exists**, run on 3 videos in M1 (legacy Holistic, model_complexity=2). Run on 3 videos, check by eye, then batch |
| `extract_landmarks_v2.py` | 2 | **Exists (review fix, not yet the default)**: same landmarks; atomic writes, validated resume, per-video CSV report, pool restart on worker crash, extra `vis` / `t_ms` / `luma` arrays |
| `qc_landmarks.py` | 2-3 | **Exists (M1)** contact sheets, motion plots, OpenHands-27 check |
| `openhands_smoke.py` | 5 | **Exists (M1)** load INCLUDE checkpoints, forward pass |
| `split_dictionary.py` | 3 | Run `splitter.split_repetitions` on each dictionary npz; write manifest rows + QC plots |
| `cluster_signers.py` | 4 | Group dictionary videos by signer (face + clothing); contact sheet for human review |
| `import_signspeak.py` | 5 | Convert SignSpeak hand landmarks into our layout (pose/face NaN) + manifest rows |
| `crawl_psl_stories.py` | 6 | Story/tutorial index + subtitle format check (text track vs burned-in) |
| `train_isolated.py` | 7, 9 | Small landmark model (GRU/transformer, then ST-GCN); configs for scratch / augment / pretrained |
| `eval_isolated.py` | 7, 9 | top-1/top-5, per-sign confusion, signer-independent by default |
| `record_test_set.py` (or app screen) | 8 | Prompt gloss → record 2 takes → save video + landmarks + manifest (`is_test_only=1`) |
| `train_continuous.py`, `eval_continuous.py` | 10 | Stitched training + Zuo windows; sliding-window decode; WER on glossed story lines |

## Hassan Ahmad second new-signer test set (see docs/ml/hassan_test_set.md)
| Script | Does |
|---|---|
| `hassan_download.py` | yt-dlp, video only, best H.264 resolution -> `data/raw/hassan/` (local only) + `hassan_index.csv` |
| `hassan_segment.py` | caption text mask every 0.2 s + easyocr -> caption segments, contact sheets |
| `hassan_match.py` | overrides + aliases -> `configs/hassan_segments.csv`, `configs/hassan_test_pairs.csv` |
| `hassan_clips.py` | frame-exact cuts, landmark extraction (`.venv-extract`), active part, QC |
| `hassan_pair_sheets.py` | psl.org.pk / HFAD / Hassan "same sign?" sheets |
| `hassan_eval.py` | `check`, `config`, `score` (saved `__model.pt`), `summarize` |
