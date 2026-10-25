"""Fake sentences from single signs, and Zuo-style training windows.

1) stitch()/sample_stitch(): join 2-4 isolated clips in random order.
   Rastgoo, Kiani & Escalera 2026 used plain frame-level cuts (no smoothing,
   random order) so the model sees what a boundary looks like. That is our
   default (transition_frames=0). Optionally insert linearly interpolated
   transition frames labelled BLANK: a crude stand-in for co-articulation
   (our idea, NOT from the papers; compare both on real story sentences).

2) window_crops(): Zuo, Wei & Mak 2024 "sign augmentation". For every frame
   i inside a sign span [tb, te], cut a window [i - W/2, i + W/2 - 1] with
   that sign's label, so training windows look like what the live sliding
   window sees (part sign, part neighbour/transition). Windows centred on
   BLANK frames become background examples. Each window also returns a
   foreground mask (frames inside the sign), needed for Zuo's saliency loss.

Normalise clips (landmarks.normalize) BEFORE stitching. Choose W close to
the average sign length in frames at our fps (Zuo: 16 frames on 25 fps
data; Rastgoo used the dataset's average length, 50 frames).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

BLANK = "<blank>"


@dataclass
class Stitched:
    seq: np.ndarray                     # (T, J, C)
    frame_labels: list[str]             # length T
    spans: list[tuple[int, int, str]]   # (start, end, label), inclusive; signs only
    boundaries: list[int]               # first frame of each sign after the first


@dataclass
class Window:
    start: int        # may be < 0 or > T-1 (padded with NaN by extract())
    end: int          # inclusive
    label: str
    fg_mask: np.ndarray  # (W,) bool, True where the frame belongs to `label`'s span


def _last_valid(clip: np.ndarray) -> np.ndarray:
    for f in clip[::-1]:
        if not np.isnan(f).all():
            return f
    return clip[-1]


def _first_valid(clip: np.ndarray) -> np.ndarray:
    for f in clip:
        if not np.isnan(f).all():
            return f
    return clip[0]


def stitch(clips: Sequence[np.ndarray], labels: Sequence[str], transition_frames: int = 0) -> Stitched:
    if len(clips) != len(labels) or not clips:
        raise ValueError("need the same, non-zero number of clips and labels")
    parts, frame_labels, spans, boundaries = [], [], [], []
    t = 0
    for k, (clip, lab) in enumerate(zip(clips, labels)):
        if k > 0 and transition_frames > 0:
            a, b = _last_valid(clips[k - 1]), _first_valid(clip)
            w = np.linspace(0, 1, transition_frames + 2)[1:-1][:, None, None]
            trans = (1 - w) * a[None] + w * b[None]
            parts.append(trans.astype(np.float32))
            frame_labels += [BLANK] * transition_frames
            t += transition_frames
        if k > 0:
            boundaries.append(t)
        parts.append(clip.astype(np.float32))
        frame_labels += [lab] * len(clip)
        spans.append((t, t + len(clip) - 1, lab))
        t += len(clip)
    return Stitched(np.concatenate(parts, axis=0), frame_labels, spans, boundaries)


def sample_stitch(
    pool: Mapping[str, Sequence[np.ndarray]],
    rng: np.random.Generator,
    n_min: int = 2,
    n_max: int = 4,
    transition_frames: int = 0,
) -> Stitched:
    """Random fake sentence: n_min..n_max random signs, random clip of each."""
    labels = list(pool.keys())
    n = int(rng.integers(n_min, n_max + 1))
    chosen = [labels[i] for i in rng.integers(0, len(labels), size=n)]
    clips = [pool[lab][int(rng.integers(0, len(pool[lab])))] for lab in chosen]
    return stitch(clips, chosen, transition_frames)


def window_crops(
    n_frames: int,
    frame_labels: Sequence[str],
    spans: Sequence[tuple[int, int, str]],
    window: int = 16,
    include_background: bool = True,
    background_stride: int = 4,
) -> list[Window]:
    half = window // 2
    out: list[Window] = []
    for tb, te, lab in spans:
        for i in range(tb, te + 1):
            s, e = i - half, i + half - 1
            idx = np.arange(s, e + 1)
            fg = (idx >= tb) & (idx <= te)
            out.append(Window(s, e, lab, fg))
    if include_background:
        for i in range(0, n_frames, background_stride):
            if frame_labels[i] == BLANK:
                s, e = i - half, i + half - 1
                out.append(Window(s, e, BLANK, np.zeros(window, dtype=bool)))
    return out


def extract(seq: np.ndarray, w: Window) -> np.ndarray:
    """Cut a window out of a sequence, NaN-padding outside [0, T-1]."""
    t = seq.shape[0]
    length = w.end - w.start + 1
    out = np.full((length,) + seq.shape[1:], np.nan, dtype=np.float32)
    lo, hi = max(0, w.start), min(t - 1, w.end)
    if hi >= lo:
        out[lo - w.start: hi - w.start + 1] = seq[lo:hi + 1]
    return out


def with_rest_padding(clip: np.ndarray, label: str, rest_before: int, rest_after: int) -> Stitched:
    """Isolated clip -> sequence with held still frames before/after, so
    window_crops() can also make background windows from isolated data.
    (Better: keep the REAL rest frames the splitter cut away.)"""
    pre = np.repeat(_first_valid(clip)[None], rest_before, axis=0)
    post = np.repeat(_last_valid(clip)[None], rest_after, axis=0)
    seq = np.concatenate([pre, clip, post], axis=0).astype(np.float32)
    tb, te = rest_before, rest_before + len(clip) - 1
    labels = [BLANK] * rest_before + [label] * len(clip) + [BLANK] * rest_after
    return Stitched(seq, labels, [(tb, te, label)], [])
