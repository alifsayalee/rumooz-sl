"""
Paths and settings for the HFAD data set (Hamza Foundation Academy for the Deaf, Lahore).

HFAD is kept apart from the psl.org.pk data on purpose: nothing here reads or writes
data/raw/psl_dictionary, data/landmarks or data/clips*. Everything lives under data/hfad/.

    data/hfad/_download/   zip + word list exactly as downloaded
    data/hfad/raw/videos/  788 .mp4 files (one sign per video, signed ONCE)
    data/hfad/raw/manifest.jsonl   one line per video: words, Urdu, category
    data/hfad/landmarks/   MediaPipe output, one .npz per video
    data/hfad/clips/hfad/  avatar clips (.json), same format as data/clips_v4
    data/hfad/clips/clips_index.json + review.json

Licence: CC BY 4.0, from https://github.com/sign-language-translator/sign-language-datasets
Credit it wherever the clips are used.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                       # text-to-sign/
# reuse the main pipeline (MediaPipe extraction, retargeting, hand contact) without changing it
for p in (ROOT / "backend", ROOT / "backend" / "pipeline", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

HFAD_DIR = Path(os.environ.get("HFAD_DATA_DIR", ROOT / "data" / "hfad"))
DOWNLOAD_DIR = HFAD_DIR / "_download"
VIDEOS_DIR = HFAD_DIR / "raw" / "videos"
MANIFEST = HFAD_DIR / "raw" / "manifest.jsonl"
LANDMARKS_DIR = HFAD_DIR / "landmarks"
CLIPS_DIR = HFAD_DIR / "clips"
CLIP_SUBDIR = "hfad"                     # clips go to clips/hfad/<word>.json -> index file "hfad/<word>.json"

DATASETS = "https://github.com/sign-language-translator/sign-language-datasets"
VIDEOS_ZIP_URL = DATASETS + "/releases/download/v0.0.3/pk-hfad-1.videos-mp4.zip"
VIDEOS_ZIP_BYTES = 330_461_796
MAPPING_URL = ("https://raw.githubusercontent.com/sign-language-translator/sign-language-datasets/"
               "main/parallel_texts/pk-dictionary-mapping.json")
PREFIX = "pk-hfad-1_"
SOURCE = "hfad"
LICENSE = "CC BY 4.0 - sign-language-datasets, pk-hfad-1 (Hamza Foundation Academy for the Deaf, Lahore)"
