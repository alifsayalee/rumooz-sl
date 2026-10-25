"""Dataset manifest: one row per clip (one sign repetition, or one sentence).

Plain CSV (UTF-8, opens in Excel) so the whole team can read and correct it.
See docs/ml/specs/data_format.md for what each field means.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

SOURCES = {
    "psl_dictionary",   # psl.org.pk dictionary (FESF / Deaf Reach)
    "psl_story",        # psl.org.pk stories / tutorials / classroom demos
    "signspeak",        # COMSATS SignSpeak landmarks (Hugging Face / Kaggle)
    "wlpsl",            # Kaggle WLPSL, 31 words
    "own_recording",    # our consented recordings (the real test set)
    "synthetic_avatar", # rendered avatar signers (training only!)
    "other",
}


@dataclass
class ClipRecord:
    clip_id: str
    gloss: str                    # English gloss, UPPER-CASE recommended
    source: str                   # one of SOURCES
    landmarks_path: str           # relative to the data root
    gloss_urdu: str = ""
    category: str = ""            # dictionary category, e.g. "pronouns"
    source_url: str = ""
    signer_id: str = ""           # REQUIRED before any signer-independent split
    repetition: str = ""          # "1"/"2" for dictionary clips
    start_frame: str = ""         # inside the source video
    end_frame: str = ""
    fps: str = ""
    n_frames: str = ""
    mediapipe_version: str = ""
    split_method: str = ""        # rest / dip / midpoint (from splitter.py)
    qc_status: str = "unchecked"  # unchecked / ok / bad / fixed
    is_test_only: str = "0"       # "1" = never used for training
    notes: str = ""

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"unknown source {self.source!r}")


FIELDNAMES = [f.name for f in fields(ClipRecord)]


def write_manifest(path: str | Path, records: Iterable[ClipRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))


def read_manifest(path: str | Path) -> list[ClipRecord]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return [ClipRecord(**{k: (v or "") for k, v in row.items() if k in FIELDNAMES})
                for row in csv.DictReader(fh)]
