"""The one-file point pack for stage A (written by scripts/psl_sent/pack_points.py), pure numpy.

Arrays (np.savez_compressed, no pickled objects):
  xy        float16 (F, 75, 2)  pose 33 | left hand 21 | right hand 21 layout, raw 0..1, NaN = missing; ONLY the
                                49 used points (pose 0, 11-16 and both hands) are kept, every other index is NaN
  vis       float16 (F, 33)     pose visibility of the 7 used body points only (NaN elsewhere and where the
                                file had none)
  t_ms      float64 (F,)        frame time stamps (NaN where the file had none)
  offsets   int64   (n + 1,)    clip i = frames offsets[i] : offsets[i+1]
  key       str     (n,)        '<signer>/pk-hfad-1_<gloss>'
  signer, gloss, src_path       str (n,)
  fps       float64 (n,);  width, height  int32 (n,);  has_vis, has_t  bool (n,)
  sign_start, sign_end  int32 (n,)  ORIGINAL frame numbers (inclusive) from the clip index
  segment_ok            int8  (n,)  1 = cut rule decided, 0 = use the clip whole
  info      str     JSON (pack version, sources)
Face points are not in the pack (the plan uses none).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .features import BODY_POSE_IDX, IDX49, Prepared, prepare_clip

PACK_VERSION = 1


@dataclass
class RawClip:
    key: str
    signer: str
    gloss: str
    src_path: str
    xy75: np.ndarray            # (T, 75, 2) float32
    vis: np.ndarray | None      # (T, 33)
    t_ms: np.ndarray | None     # (T,)
    fps: float
    width: int
    height: int
    sign_start: int
    sign_end: int
    segment_ok: bool


@dataclass
class Clip:
    """A prepared clip: 25 fps normalised points plus its cut range in 25 fps frames."""
    key: str
    signer: str
    gloss: str
    prepared: Prepared
    cut_start: int
    cut_end: int
    cut_ok: bool

    @property
    def seq(self):
        return self.prepared.seq


def prepare(raw: RawClip) -> Clip:
    p = prepare_clip(raw.xy75, raw.vis, raw.t_ms, raw.fps, raw.width, raw.height)
    n = len(p.seq)
    if raw.segment_ok and n > 0 and 0 <= raw.sign_start <= raw.sign_end:
        a, b = p.to25(raw.sign_start), p.to25(raw.sign_end)
        if b < a:
            a, b = 0, n - 1
        return Clip(raw.key, raw.signer, raw.gloss, p, a, b, True)
    return Clip(raw.key, raw.signer, raw.gloss, p, 0, max(0, n - 1), False)


def write_pack(path: str | Path, records: Iterable[RawClip], info: dict) -> dict:
    """Write the pack. `records` is consumed one clip at a time; only the 75 points are kept."""
    xs, vs, ts, offs = [], [], [], [0]
    cols = {k: [] for k in ("key", "signer", "gloss", "src_path", "fps", "width", "height", "has_vis",
                            "has_t", "sign_start", "sign_end", "segment_ok")}
    for r in records:
        t = r.xy75.shape[0]
        xy = np.full((t, 75, 2), np.nan, np.float16)                 # only the 49 used points leave the laptop
        xy[:, IDX49] = np.asarray(r.xy75[:, IDX49, :2], dtype=np.float16)
        xs.append(xy)
        vis = np.full((t, 33), np.nan, np.float16)
        if r.vis is not None:
            vis[:, list(BODY_POSE_IDX)] = np.asarray(r.vis, dtype=np.float16)[:, list(BODY_POSE_IDX)]
        vs.append(vis)
        ts.append(np.asarray(r.t_ms, dtype=np.float64) if r.t_ms is not None else np.full((t,), np.nan))
        offs.append(offs[-1] + t)
        for k, v in (("key", r.key), ("signer", r.signer), ("gloss", r.gloss), ("src_path", r.src_path),
                     ("fps", r.fps), ("width", r.width), ("height", r.height), ("has_vis", r.vis is not None),
                     ("has_t", r.t_ms is not None), ("sign_start", r.sign_start), ("sign_end", r.sign_end),
                     ("segment_ok", int(bool(r.segment_ok)))):
            cols[k].append(v)
    if not xs:
        raise ValueError("no clips to pack")
    info = dict(info, pack_version=PACK_VERSION, n_clips=len(cols["key"]), n_frames=offs[-1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f, xy=np.concatenate(xs), vis=np.concatenate(vs), t_ms=np.concatenate(ts),
            offsets=np.asarray(offs, np.int64),
            key=np.asarray(cols["key"], dtype=str), signer=np.asarray(cols["signer"], dtype=str),
            gloss=np.asarray(cols["gloss"], dtype=str), src_path=np.asarray(cols["src_path"], dtype=str),
            fps=np.asarray(cols["fps"], np.float64), width=np.asarray(cols["width"], np.int32),
            height=np.asarray(cols["height"], np.int32), has_vis=np.asarray(cols["has_vis"], bool),
            has_t=np.asarray(cols["has_t"], bool), sign_start=np.asarray(cols["sign_start"], np.int32),
            sign_end=np.asarray(cols["sign_end"], np.int32), segment_ok=np.asarray(cols["segment_ok"], np.int8),
            info=np.asarray(json.dumps(info)))
    tmp.replace(path)
    return info


class PointsPack:
    """Reader. Holds the (small) arrays in memory; `raw(key)` returns one clip.

    With a `guard` (folds.FoldGuard) every `raw()` call first asks the guard, which RAISES for a file on the
    fold's forbidden list: the training code only ever holds a guarded pack.
    """

    def __init__(self, path: str | Path, guard=None):
        self.guard = guard
        with np.load(path, allow_pickle=False) as z:
            self.xy = z["xy"]
            self.vis = z["vis"]
            self.t_ms = z["t_ms"]
            self.offsets = z["offsets"]
            self.keys = [str(k) for k in z["key"]]
            self.signer = [str(s) for s in z["signer"]]
            self.gloss = [str(g) for g in z["gloss"]]
            self.src_path = [str(s) for s in z["src_path"]]
            self.fps = z["fps"]
            self.width = z["width"]
            self.height = z["height"]
            self.has_vis = z["has_vis"]
            self.has_t = z["has_t"]
            self.sign_start = z["sign_start"]
            self.sign_end = z["sign_end"]
            self.segment_ok = z["segment_ok"]
            self.info = json.loads(str(z["info"]))
        self.index = {k: i for i, k in enumerate(self.keys)}

    def __contains__(self, key: str) -> bool:
        return key in self.index

    def path_of(self, key: str) -> str:
        return self.src_path[self.index[key]]

    def raw(self, key: str) -> RawClip:
        if self.guard is not None:
            self.guard.check(key=key, path=self.src_path[self.index[key]] if key in self.index else None)
        i = self.index[key]
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return RawClip(
            key=key, signer=self.signer[i], gloss=self.gloss[i], src_path=self.src_path[i],
            xy75=self.xy[a:b].astype(np.float32), vis=self.vis[a:b].astype(np.float32) if self.has_vis[i] else None,
            t_ms=self.t_ms[a:b].copy() if self.has_t[i] else None, fps=float(self.fps[i]),
            width=int(self.width[i]), height=int(self.height[i]), sign_start=int(self.sign_start[i]),
            sign_end=int(self.sign_end[i]), segment_ok=bool(self.segment_ok[i]))
