"""Stage B point pack: the same format as the stage-A pack (pack.py, readable by pack.PointsPack) plus a few
stage-B columns, written STREAMING with low memory (pure numpy + zipfile). stage A's pack.py is not touched.

Every clip is stored with its frame range already applied (frames start..end of its source file), RESAMPLED TO
25 FRAMES PER SECOND at pack time (Addendum 7 v2: by the time stamps, a point is interpolated only between two
frames where it is found, flags and visibility come from the nearer frame, as features.py does it), only the 49
points of the plan (every other x, y and every visibility outside the 7 body points is NaN), float16; t_ms then
holds the 25 fps grid (0, 40, 80 ... ms) and fps = 25. sign_start / sign_end are relative to the stored clip, in
25 fps frames. Extra arrays (pack.PointsPack ignores them): source, label (JSON list of tokens, '' for single
signs), lemma, group, repetition, flags, file_start, file_end, src_sha256.

How: the big arrays are appended clip by clip to raw files in a work folder; at the end each is put into the
.npz (a zip of .npy files, ZIP_DEFLATED, fixed time stamps so the same inputs give the same bytes) as an .npy
header followed by the raw bytes streamed from disk.
"""
from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np

from .features import BODY_POSE_IDX, DT, IDX49, found_mask, frame_times, grid_25, resample

B_PACK_VERSION = 2
_BODY_VIS = list(BODY_POSE_IDX)


def blank_outside_49(xy75: np.ndarray, vis33: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """float16 copies with only the 49 used points / 7 body visibilities kept (everything else NaN)."""
    t = xy75.shape[0]
    xy = np.full((t, 75, 2), np.nan, np.float16)
    xy[:, IDX49] = np.asarray(xy75[:, IDX49, :2], dtype=np.float16)
    vis = np.full((t, 33), np.nan, np.float16)
    if vis33 is not None:
        vis[:, _BODY_VIS] = np.asarray(vis33, dtype=np.float16)[:, _BODY_VIS]
    return xy, vis


def _nearer(src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """Index of the nearer source frame for every new time (tie -> the earlier), as features.resample."""
    n = len(src_t)
    if n == 1:
        return np.zeros(len(dst_t), np.int64)
    j = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, n - 2)
    w = np.clip((dst_t - src_t[j]) / np.maximum(src_t[j + 1] - src_t[j], 1e-12), 0.0, 1.0)
    return np.where(w <= 0.5, j, j + 1)


def resample_raw_25(xy75: np.ndarray, vis33: np.ndarray | None, t_ms: np.ndarray | None, fps: float):
    """Raw points of one clip -> (xy75 at 25 fps, NaN = missing, only the 49 points; vis at 25 fps or None;
    t_ms of the 25 fps grid; the source times in seconds, for mapping frame numbers).

    The plan's missing rule (features.found_mask: NaN, outside the picture, visibility < 0.5, hands whole) is
    applied on the SOURCE frames first, so a point is interpolated only between two frames where it is found and
    its flag comes from the nearer frame, exactly as features.prepare_clip does it."""
    t = int(xy75.shape[0])
    src_t = frame_times(t, t_ms, fps)
    dst_t = grid_25(src_t)
    pts = np.asarray(xy75[:, IDX49, :2], dtype=np.float32)
    found = found_mask(pts, None if vis33 is None else np.asarray(vis33, np.float32))
    rxy, rf = resample(np.where(found[..., None], pts, 0.0), found, src_t, dst_t)
    out = np.full((len(dst_t), 75, 2), np.nan, np.float32)
    out[:, IDX49] = np.where(rf[..., None], rxy, np.nan)
    vis = None if vis33 is None else np.asarray(vis33, np.float32)[_nearer(src_t, dst_t)]
    return out, vis, (dst_t - dst_t[0]) * 1000.0, src_t


def to25(src_t: np.ndarray, frame: int, n25: int) -> int:
    """Source frame number -> 25 fps frame number (by time stamp)."""
    frame = int(np.clip(frame, 0, len(src_t) - 1))
    return int(np.clip(round((src_t[frame] - src_t[0]) / DT), 0, n25 - 1))


class StreamingPackWriter:
    STR_COLS = ("key", "signer", "gloss", "src_path", "source", "label", "lemma", "group", "flags", "src_sha256")
    NUM_COLS = {"fps": np.float64, "width": np.int32, "height": np.int32, "has_vis": bool, "has_t": bool,
                "sign_start": np.int32, "sign_end": np.int32, "segment_ok": np.int8, "repetition": np.int8,
                "file_start": np.int32, "file_end": np.int32}
    BIG = {"xy": (np.float16, (75, 2)), "vis": (np.float16, (33,)), "t_ms": (np.float64, ())}

    def __init__(self, out_path: str | Path, work_dir: str | Path):
        self.out = Path(out_path)
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.files = {k: open(self.work / f"{k}.raw", "wb") for k in self.BIG}
        self.pos = 0
        self.offsets = [0]
        self.cols = {k: [] for k in (*self.STR_COLS, *self.NUM_COLS)}

    def add(self, xy75, vis33, t_ms, *, key, signer, gloss, src_path, fps, width, height, sign_start, sign_end,
            segment_ok, source, label, lemma, group, repetition, flags, file_start, file_end, src_sha256):
        """Store one clip AS GIVEN (the caller resamples first; see resample_raw_25)."""
        t = int(xy75.shape[0])
        xy, vis = blank_outside_49(xy75, vis33)
        tm = np.asarray(t_ms, np.float64) if t_ms is not None else np.full(t, np.nan)
        self.files["xy"].write(np.ascontiguousarray(xy).tobytes())
        self.files["vis"].write(np.ascontiguousarray(vis).tobytes())
        self.files["t_ms"].write(np.ascontiguousarray(tm).tobytes())
        self.pos += t
        self.offsets.append(self.pos)
        vals = dict(key=key, signer=signer, gloss=gloss, src_path=src_path, source=source, label=label,
                    lemma=lemma, group=group, flags=flags, src_sha256=src_sha256, fps=fps, width=width,
                    height=height, has_vis=vis33 is not None, has_t=t_ms is not None, sign_start=sign_start,
                    sign_end=sign_end, segment_ok=int(bool(segment_ok)), repetition=repetition,
                    file_start=file_start, file_end=file_end)
        for k, v in vals.items():
            self.cols[k].append(v)

    def close(self, info: dict) -> dict:
        for f in self.files.values():
            f.close()
        info = dict(info, pack_version=1, b_pack_version=B_PACK_VERSION, n_clips=len(self.cols["key"]),
                    n_frames=self.pos, fps_all=25.0)
        small = {"offsets": np.asarray(self.offsets, np.int64), "info": np.asarray(json.dumps(info))}
        for k in self.STR_COLS:
            small[k] = np.asarray(self.cols[k], dtype=str)
        for k, dt in self.NUM_COLS.items():
            small[k] = np.asarray(self.cols[k], dtype=dt)

        def entry(name):                     # fixed time stamp: the same inputs give the same bytes
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            return zi

        tmp = self.out.with_name(self.out.name + ".tmp")
        self.out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for name, (dt, tail) in self.BIG.items():
                header = {"descr": np.lib.format.dtype_to_descr(np.dtype(dt)), "fortran_order": False,
                          "shape": (self.pos, *tail)}
                with open(self.work / f"{name}.raw", "rb") as src, zf.open(entry(name), "w", force_zip64=True) as dst:
                    np.lib.format.write_array_header_1_0(dst, header)
                    shutil.copyfileobj(src, dst, 1 << 20)
            for name, arr in small.items():
                with zf.open(entry(name), "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, arr, allow_pickle=False)
        os.replace(tmp, self.out)
        shutil.rmtree(self.work, ignore_errors=True)
        return info
