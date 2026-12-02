"""Stage B: read a landmark .npz from disk or straight from inside a zip (no unpacking to disk), pure numpy.

A source is named by a string:
  'data/landmarks/.../x.npz'                      a file (relative to the repo root, or absolute)
  'zip:<zip path>!<member inside the zip>'        a member of a zip (e.g. a Kaggle chunk zip)
The member is read into memory (one clip, ~0.1-1 MB) and opened with np.load(allow_pickle=False).
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ZIP_PREFIX = "zip:"


def zip_spec(zip_path: str | Path, member: str) -> str:
    return f"{ZIP_PREFIX}{Path(zip_path).as_posix()}!{member}"


def split_spec(spec: str) -> tuple[str | None, str]:
    """(zip path or None, member or file path)."""
    if spec.startswith(ZIP_PREFIX):
        z, m = spec[len(ZIP_PREFIX):].split("!", 1)
        return z, m
    return None, spec


@dataclass
class Points:
    xy75: np.ndarray            # (T, 75, 2) float32, raw 0..1, NaN = missing
    vis: np.ndarray | None      # (T, 33) float32
    t_ms: np.ndarray | None     # (T,) float64
    meta: dict
    sha256: str                 # of the .npz bytes

    @property
    def n_frames(self) -> int:
        return int(self.xy75.shape[0])


class SourceReader:
    """Reads sources; keeps zip files open (one handle per zip) while it lives."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else None
        self._zips: dict[str, zipfile.ZipFile] = {}

    def _path(self, p: str) -> Path:
        q = Path(p)
        return q if (q.is_absolute() or self.root is None) else self.root / q

    def read_bytes(self, spec: str) -> bytes:
        z, m = split_spec(spec)
        if z is None:
            return self._path(m).read_bytes()
        if z not in self._zips:
            self._zips[z] = zipfile.ZipFile(self._path(z))
        return self._zips[z].read(m)

    def load(self, spec: str) -> Points:
        data = self.read_bytes(spec)
        digest = hashlib.sha256(data).hexdigest()
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            lm = npz["lm"]
            xy = np.asarray(lm[:, :75, :2], dtype=np.float32)
            vis = np.asarray(npz["vis"], dtype=np.float32) if "vis" in npz.files else None
            t_ms = np.asarray(npz["t_ms"], dtype=np.float64) if "t_ms" in npz.files else None
            meta = json.loads(str(npz["meta"]))
        return Points(xy, vis, t_ms, meta, digest)

    def close(self):
        for z in self._zips.values():
            z.close()
        self._zips.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def list_zip_npz(zip_path: str | Path) -> list[str]:
    """Members ending in .npz (sorted)."""
    with zipfile.ZipFile(zip_path) as z:
        return sorted(n for n in z.namelist() if n.lower().endswith(".npz"))
