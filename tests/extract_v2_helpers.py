"""Picklable job functions for the process-pool tests of scripts/extract_landmarks_v2.py.

They live in their own module so spawned worker processes (Windows) can import them cheaply.
"""
from __future__ import annotations

import os
from pathlib import Path


def ok_job(j: tuple) -> dict:
    return {"video": j[0], "out": j[1], "status": "ok", "pid": os.getpid()}


def crash_once_job(j: tuple) -> dict:
    """Kills its worker process the first time it sees a video named *crash*; succeeds after."""
    video, out = j[0], j[1]
    marker = Path(out).with_suffix(".crashed")
    if "crash" in Path(video).name and not marker.exists():
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("x")
        os._exit(3)  # simulate a native crash: the pool becomes broken
    return {"video": video, "out": out, "status": "ok"}


def always_crash_job(j: tuple) -> dict:
    if "crash" in Path(j[0]).name:
        os._exit(3)
    return {"video": j[0], "out": j[1], "status": "ok"}
