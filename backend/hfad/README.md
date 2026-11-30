# HFAD signs (separate from psl.org.pk)

HFAD = 788 Pakistan Sign Language videos from the Hamza Foundation Academy for the Deaf, Lahore,
published by [sign-language-datasets](https://github.com/sign-language-translator/sign-language-datasets)
under **CC BY 4.0** (credit it wherever the clips are shown). It fills gaps in the psl.org.pk set:
I/me, he/she/they, it, not, and, with, in, at, friend, family, hot, cold and more.

Everything is kept under `data/hfad/`. Nothing here touches `data/raw/psl_dictionary`,
`data/landmarks` or `data/clips*`, and no file in `backend/pipeline/` was changed.

## Run (from the project root, venv active)

```bat
python backend\hfad\prepare_hfad.py          :: download 330 MB (resumable), unzip, write manifest
python backend\hfad\extract_hfad.py          :: MediaPipe on all 788 videos (resumable)
python backend\hfad\build_clips_hfad.py      :: avatar clips + clips_index.json + review.json
```

Only some words: `--words "i(me)" that not and friend` (ids = video name without `pk-hfad-1_`).

## Why HFAD needs its own scripts

| | psl.org.pk | HFAD |
|---|---|---|
| Sign shown | twice | **once** |
| Video | 1280x720, ~7 s | 640x480, 25 fps, ~2 s |
| Words | manifest from the scraper | word list `pk-dictionary-mapping.json` |

`build_clips_v4.py` runs on HFAD but looks for two repetitions: all 8 test videos were flagged
"could not split the two repetitions", and a sign whose halves look alike would be cut in half.
It also names the words `hfad-1_and` (no manifest) and would write into `data/landmarks/videos`.

| File | What it does |
|---|---|
| `hfad_config.py` | paths (`data/hfad/...`), download URLs, licence text |
| `prepare_hfad.py` | download, unzip, `raw/manifest.jsonl` (English/Urdu words, category) |
| `extract_hfad.py` | runs the main `extract_landmarks.py` code unchanged, output `data/hfad/landmarks/` |
| `clean_hfad.py` | one performance per video (no repetition split); slightly looser hand-rejection thresholds |
| `build_clips_hfad.py` | `clean_hfad` + `retarget_v2` + `contact_v3` (unchanged) -> `data/hfad/clips/` |

## Things to know

* Categories: `HFAD`, `HFAD Numbers`, `HFAD Alphabet` (letters; the frontend lookup skips any
  category with "alphabet" in it), `HFAD Phrases` (13 signed-Urdu phrases with no word-list entry).
* HFAD is partly **signed Urdu**: it has signs for "am", "are" and Urdu verb forms (dekho, dekhein).
  Natural PSL drops these - don't use them in the gloss step.
* One HFAD sign can stand for several words: `not` = no / not / green / leaf, `that` = that / he / she / they.
* Different signer and region (Lahore) from psl.org.pk (Karachi): have a signer approve each sign you use.
* `data/hfad/clips/review.json` lists clips where hands were tracked in under 60% of the sign.

## Built so far (Nov 2026)

All 430 HFAD signs that have at least one English word the psl.org.pk v4 clips lack are built
(list: `data/hfad/raw/missing_from_psl.json`). To build the remaining ~358 (words psl.org.pk already has):
`python backend\hfad\extract_hfad.py` then `python backend\hfad\build_clips_hfad.py`.
The frontend "HFAD trial" tab works out the missing words itself and lists those signs by default.
