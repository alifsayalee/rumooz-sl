"""Load landmark clips into the exact input format of the OpenHands (AI4Bharat) pose models.

Pipeline for one clip (`prepare_clip`), identical for every source:

1. Take the 75 body+hand points (pose 33 | left hand 21 | right hand 21 = the first 75 rows of
   our (T, 543, 3) layout), x and y only. Missing = NaN.
2. Aspect: convert image-normalised x/y to "16:9-equivalent" coordinates (`to_canvas`).
   MediaPipe's x is a fraction of the frame WIDTH and y of the HEIGHT, so the numbers are
   anisotropic and the anisotropy depends on the frame shape. INCLUDE (the data behind the
   OpenHands checkpoints) is 1920x1080, so the checkpoints only ever saw 16:9-normalised
   coordinates (one x unit = 16/9 y units). psl.org.pk is 1280x720 (already 16:9, no-op).
   HFAD is 640x480 (4:3): we place the 4:3 frame in the middle of a 16:9 canvas of the same
   height (pillarbox): x' = 0.5 + (x - 0.5) * (4/3) / (16/9), y' = y. This keeps the body
   geometry exactly as a 16:9 camera would have recorded it, and keeps the position of
   OpenHands' "missing = 0" points (the canvas corner) comparable across sources.
   Converting to pixels instead would make the coordinates isotropic, which is cleaner in
   general but is NOT what the pretrained checkpoints saw (they would see bodies stretched
   by 16/9 in x), so we do not do that.
3. Optional (`max_gap_s` > 0, default OFF): hand gaps of <= max_gap_s (internal runs of missing
   frames with a detection on both sides) are filled by linear interpolation, BEFORE missing
   values become 0. Default 0 = exactly OpenHands' pretraining input. Measured on INCLUDE test
   with the unchanged checkpoints: ST-GCN 91.05% top-1 without filling vs 73.0% with 0.3 s
   filling (SL-GCN 88.9 -> 77.9, include_dpc 75.0 -> 70.5). INCLUDE hands flicker: a 0.3 s fill
   rewrites 10% (left) / 17% (right) of INCLUDE hand frames, so the checkpoints learned the
   "missing = 0" pattern. On our data the same fill changes only 1-3% (PSL) / 1-5% (HFAD) of
   hand frames, so there is little to gain; 0.3 s is kept as an ablation.
4. Cut the clip's frame range (dictionary takes from the splitter), resample to 25 fps by
   linear interpolation in time (nearest neighbour where a neighbour is missing). Uses the
   per-frame timestamps `t_ms` if the npz has them (newer files), else frame / fps.
   (The INCLUDE sanity check confirms that the checkpoints expect exactly this geometry: a
   4:3-like x:y distortion costs 10-15 top-1 points.)
5. NaN -> 0 (OpenHands' convention), then OpenHands' own `PoseSelect(mediapipe_holistic_minimal_27)`
   and `CenterAndScaleNormalize(shoulder_mediapipe_holistic_minimal_27)` (clip level, shoulders
   = 27-pt indices 3, 4). Note that, exactly as upstream, the zeros of missing points are
   centred and scaled too (they end up at a fixed, clip-specific spot, not at 0).

Output: float32 tensor (2, T, 27).
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .landmarks import LHAND, RHAND, POSE

TARGET_FPS = 25.0
CANVAS_ASPECT = 16 / 9
MAX_GAP_S = 0.0  # hand-gap interpolation off by default (matches OpenHands pretraining); 0.3 = ablation

# Fallbacks when the npz meta has no width/height/fps (meta values always win).
SOURCE_GEOMETRY = {
    "psl_dictionary": (1280, 720, 24.8),
    "hfad": (640, 480, 25.0),
    "include": (1920, 1080, 25.0),
}

PARTS = {"pose": POSE, "lhand": LHAND, "rhand": RHAND}

# Note on OpenHands' INCLUDE pose pickles (Zenodo 6674324): they store x * vid_shape[0] and
# y * vid_shape[1] with vid_shape = (1080, 1920) = (H, W), i.e. image-normalised x times the frame
# HEIGHT and y times the WIDTH (x never exceeds ~810, y reaches ~3000). The released checkpoints
# were NOT trained on that geometry: the INCLUDE sanity check (scripts/train_include_sanity.py)
# scores 28% on the pickles as stored and ~90% after dividing back to image-normalised
# coordinates, with a clear peak at the plain 16:9-normalised x:y ratio (y/x scale 0.75 or 1.33
# lose 10-15 points). So the target geometry is plain 16:9 image-normalised; `xy_scale` stays
# (1, 1) and exists only for such experiments.


@dataclass
class LoaderConfig:
    target_fps: float = TARGET_FPS
    max_gap_s: float = MAX_GAP_S
    interp_parts: tuple[str, ...] = ("lhand", "rhand")
    canvas_aspect: float = CANVAS_ASPECT
    xy_scale: tuple[float, float] = (1.0, 1.0)  # extra x/y factors after the canvas step (experiments only)
    vis_threshold: float | None = None  # if set and the npz has `vis`: pose points below it -> NaN
    # Where missing points end up. None = upstream (0 before centring/scaling, so after
    # normalisation they sit at (-centre) * scale: a spot that depends on where and how big the
    # signer is in the frame; median missing-hand spot INCLUDE (-3.78, -2.94) vs PSL (-1.67, -2.21) vs
    # HFAD (-2.13, -2.18) in shoulder widths). (x, y) = put them at this fixed normalised spot
    # instead: framing-independent; unchanged include_stgcn on INCLUDE 90.69% with (-3.78, -2.94)
    # vs 91.05% upstream (but 44.98% with (0, 0)). m3_grid.yaml uses (-3.78, -2.94).
    missing_xy: tuple[float, float] | None = None


# ---------------------------------------------------------------------------------------------
# npz I/O
# ---------------------------------------------------------------------------------------------

def load_npz(path: str | Path) -> dict[str, Any]:
    """lm (T, 543, 3) float32, meta dict, and the optional newer keys t_ms (T,) and vis."""
    out: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as z:
        out["lm"] = z["lm"].astype(np.float32)
        out["meta"] = json.loads(str(z["meta"])) if "meta" in z.files else {}
        out["t_ms"] = z["t_ms"].astype(np.float64) if "t_ms" in z.files else None
        out["vis"] = z["vis"].astype(np.float32) if "vis" in z.files else None
    return out


def geometry(meta: dict, source: str) -> tuple[int, int, float]:
    w0, h0, f0 = SOURCE_GEOMETRY.get(source, (1280, 720, 25.0))
    return int(meta.get("width") or w0), int(meta.get("height") or h0), float(meta.get("fps") or f0)


# ---------------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------------

def to_canvas(xy: np.ndarray, width: int, height: int, aspect: float = CANVAS_ASPECT) -> np.ndarray:
    """Image-normalised (x, y) of a width x height frame -> coordinates normalised to a centred
    canvas of aspect `aspect` (pillarbox for narrower frames, letterbox for wider ones).
    A no-op for frames that already have that aspect. NaNs stay NaN."""
    out = np.array(xy, dtype=np.float32, copy=True)
    a = width / height
    if abs(a - aspect) < 1e-6:
        return out
    if a < aspect:
        out[..., 0] = 0.5 + (out[..., 0] - 0.5) * (a / aspect)
    else:
        out[..., 1] = 0.5 + (out[..., 1] - 0.5) * (aspect / a)
    return out


def interpolate_gaps(xy: np.ndarray, max_gap: int, cols: slice | list[int] | None = None) -> np.ndarray:
    """Linearly fill internal NaN runs of at most `max_gap` frames, per landmark and channel.
    Runs touching the start or end of the sequence, and longer runs, stay NaN.
    xy: (T, V, C). `cols`: which landmarks to treat (default all)."""
    out = np.array(xy, dtype=np.float32, copy=True)
    if max_gap <= 0:
        return out
    t = out.shape[0]
    idx = np.arange(out.shape[1])[cols] if cols is not None else np.arange(out.shape[1])
    for v in np.atleast_1d(idx):
        for c in range(out.shape[2]):
            s = out[:, v, c]
            nan = np.isnan(s)
            if not nan.any() or nan.all():
                continue
            i = 0
            while i < t:
                if not nan[i]:
                    i += 1
                    continue
                j = i
                while j < t and nan[j]:
                    j += 1
                # run [i, j)
                if i > 0 and j < t and (j - i) <= max_gap:
                    a, b = s[i - 1], s[j]
                    w = (np.arange(i, j) - (i - 1)) / (j - (i - 1))
                    s[i:j] = a + (b - a) * w
                i = j
            out[:, v, c] = s
    return out


def interpolate_hand_gaps(xy75: np.ndarray, fps: float, max_gap_s: float = MAX_GAP_S,
                          parts: tuple[str, ...] = ("lhand", "rhand")) -> np.ndarray:
    max_gap = int(np.floor(max_gap_s * fps + 1e-6))
    out = xy75
    for p in parts:
        out = interpolate_gaps(out, max_gap, PARTS[p])
    return out


def resample_time(xy: np.ndarray, times_s: np.ndarray, target_fps: float = TARGET_FPS) -> np.ndarray:
    """Resample (T, V, C) samples taken at `times_s` onto a regular grid at `target_fps`,
    starting at the first sample. Linear where both neighbours exist, nearest neighbour
    where one of them is NaN (so missing hands are not smeared into valid ones)."""
    times_s = np.asarray(times_s, dtype=np.float64)
    if len(times_s) < 2:
        return np.array(xy, dtype=np.float32, copy=True)
    t0, t1 = times_s[0], times_s[-1]
    n = int(np.floor((t1 - t0) * target_fps + 1e-6)) + 1
    grid = t0 + np.arange(n) / target_fps
    i1 = np.clip(np.searchsorted(times_s, grid, side="right"), 1, len(times_s) - 1)
    i0 = i1 - 1
    span = np.maximum(times_s[i1] - times_s[i0], 1e-9)
    w = np.clip((grid - times_s[i0]) / span, 0.0, 1.0)[:, None, None]
    a, b = xy[i0], xy[i1]
    lin = a * (1 - w) + b * w
    near = np.where(w < 0.5, a, b)
    return np.where(np.isnan(lin), near, lin).astype(np.float32)


def openhands_normalize(xy75_filled: np.ndarray):
    """(T, 75, 2) with missing = 0 -> (2, T, 27) via OpenHands' own PoseSelect + CenterAndScaleNormalize."""
    import torch

    from . import openhands_compat as oh

    oh.install_stubs()
    from openhands.datasets.pose_transforms import CenterAndScaleNormalize, PoseSelect

    data = {"frames": torch.tensor(np.ascontiguousarray(xy75_filled, dtype=np.float32)).permute(2, 0, 1)}
    data = PoseSelect(preset="mediapipe_holistic_minimal_27")(data)
    data = CenterAndScaleNormalize(reference_points_preset="shoulder_mediapipe_holistic_minimal_27")(data)
    return data["frames"].contiguous()


def hand_rates(xy75: np.ndarray) -> tuple[float, float]:
    if len(xy75) == 0:
        return 0.0, 0.0
    lh = ~np.isnan(xy75[:, LHAND, 0]).all(axis=1)
    rh = ~np.isnan(xy75[:, RHAND, 0]).all(axis=1)
    return float(lh.mean()), float(rh.mean())


def prepare_clip(lm: np.ndarray, fps: float, width: int, height: int,
                 start: int | None = None, end: int | None = None,
                 t_ms: np.ndarray | None = None, vis: np.ndarray | None = None,
                 cfg: LoaderConfig | None = None):
    """Whole-video landmarks (T, 543|75, 2|3) -> OpenHands tensor (2, T', 27) for frames
    [start, end] (inclusive), plus a stats dict (hand presence before/after gap filling)."""
    cfg = cfg or LoaderConfig()
    xy = np.array(lm[:, :75, :2], dtype=np.float32, copy=True)
    if cfg.vis_threshold is not None and vis is not None:
        v = np.asarray(vis)[:, :33] if np.ndim(vis) == 2 else np.asarray(vis)[:, :33, 0]
        xy[:, :33][v < cfg.vis_threshold] = np.nan
    xy = to_canvas(xy, width, height, cfg.canvas_aspect)
    xy[..., 0] *= cfg.xy_scale[0]
    xy[..., 1] *= cfg.xy_scale[1]
    s = 0 if start is None else int(start)
    e = len(xy) - 1 if end is None else int(end)
    raw_rates = hand_rates(xy[s:e + 1])
    xy = interpolate_hand_gaps(xy, fps, cfg.max_gap_s, cfg.interp_parts)  # whole video: gaps at cut edges get context
    xy = xy[s:e + 1]
    if t_ms is not None and len(t_ms) == len(lm):
        times = np.asarray(t_ms, dtype=np.float64)[s:e + 1] / 1000.0
    else:
        times = np.arange(s, e + 1) / float(fps)
    if cfg.target_fps:
        xy = resample_time(xy, times, cfg.target_fps)
    filled_rates = hand_rates(xy)
    x = openhands_normalize(np.nan_to_num(xy, nan=0.0))
    if cfg.missing_xy is not None:
        import torch

        from .openhands_compat import OPENHANDS_27

        miss = torch.from_numpy(np.isnan(xy[:, OPENHANDS_27]).any(-1))  # (T, 27)
        x[0][miss] = float(cfg.missing_xy[0])
        x[1][miss] = float(cfg.missing_xy[1])
    stats = {"lh_raw": raw_rates[0], "rh_raw": raw_rates[1], "lh": filled_rates[0], "rh": filled_rates[1],
             "frames": int(x.shape[1])}
    return x, stats


# ---------------------------------------------------------------------------------------------
# Examples: PSL dictionary takes + HFAD test clips
# ---------------------------------------------------------------------------------------------

@dataclass
class Example:
    word_id: str
    label: str
    source: str
    npz: Path
    start: int | None = None
    end: int | None = None
    take: int = 0
    signer_id: str = ""
    split_method: str = ""
    x: Any = None            # prepared tensor (2, T, 27)
    stats: dict = field(default_factory=dict)
    variant: int = 0         # 0 = the word's main dictionary video; 2 = its second psl.org.pk video (M5, opt-in)


def raw_to_npz(raw_path: str, landmarks_root: Path) -> Path:
    """'data/raw/hfad/x.mp4' or 'raw/hfad/x.mp4' -> <landmarks_root>/hfad/x.npz"""
    p = raw_path.replace("\\", "/")
    p = re.sub(r"^(data/)?raw/", "", p)
    return Path(landmarks_root) / Path(p).with_suffix(".npz")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def read_pairs(pairs_csv: Path | None, landmarks_root: Path) -> list[dict]:
    """Word pairs (word_id, label, psl_npz, hfad_npz). From configs/test_pairs_100.csv
    (columns word_id, english_label, psl_path, hfad_path, ...) if it exists; otherwise a
    fallback that matches HFAD file names (pk-hfad-1_<gloss>.npz) to dictionary file
    names (<wordId>-<slug>.npz) by exact slug."""
    landmarks_root = Path(landmarks_root)
    rows = []
    if pairs_csv is not None and Path(pairs_csv).exists():
        with open(pairs_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"word_id": r["word_id"], "label": r.get("english_label") or r["word_id"],
                             "psl_npz": raw_to_npz(r["psl_path"], landmarks_root),
                             "hfad_npz": raw_to_npz(r["hfad_path"], landmarks_root) if r.get("hfad_path") else None,
                             "flag": r.get("flag", "")})
        return rows
    hfad = {}
    for p in sorted((landmarks_root / "hfad").glob("*.npz")):
        hfad[_slug(p.stem.split("_", 1)[-1])] = p
    for p in sorted((landmarks_root / "psl_dictionary").glob("*/*.npz")):
        wid, _, slug = p.stem.partition("-")
        if _slug(slug) in hfad:
            rows.append({"word_id": wid, "label": slug, "psl_npz": p, "hfad_npz": hfad[_slug(slug)],
                         "flag": "fallback_slug_match"})
    return rows


def dictionary_takes(npz: Path, n_expected: int = 2,
                     override: list[tuple[int, int]] | None = None) -> tuple[list[tuple[int, int]], str, dict]:
    """Split a dictionary video into its takes with the public splitter API. `override` (from
    configs/split_overrides.csv, M5 opt-in) replaces the splitter's segments; method = "override"."""
    from .splitter import split_repetitions

    d = load_npz(npz)
    if override:
        n = len(d["lm"])
        for s, e in override:
            if not (0 <= s <= e < n):
                raise ValueError(f"{npz}: split override ({s}, {e}) outside the video's {n} frames")
        return [(int(s), int(e)) for s, e in override], "override", d
    _, _, fps = geometry(d["meta"], "psl_dictionary")
    res = split_repetitions(d["lm"], fps, n_expected=n_expected)
    return list(res.segments), res.method, d


def read_split_overrides(path: str | Path | None) -> dict[str, list[tuple[int, int]]]:
    """configs/split_overrides.csv (word_id, video, take, start_frame, end_frame, note) ->
    {video stem: [(start, end) of take 1, take 2, ...]} (inclusive frame indices of the npz).
    Keyed by the npz file stem (e.g. "4092-all", "3719-first-v2"), so a word's main video and its
    second variant are overridden separately. Missing / None path -> {}."""
    if not path or not Path(path).exists():
        return {}
    by: dict[str, dict[int, tuple[int, int]]] = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vid, take = r["video"].strip(), int(r["take"])
            if take in by[vid]:
                raise ValueError(f"{path}: take {take} of {vid} listed twice")
            by[vid][take] = (int(r["start_frame"]), int(r["end_frame"]))
    out = {}
    for vid, takes in by.items():
        if sorted(takes) != list(range(1, len(takes) + 1)):
            raise ValueError(f"{path}: takes of {vid} must be numbered 1..n, got {sorted(takes)}")
        segs = [takes[k] for k in sorted(takes)]
        if any(segs[i][1] >= segs[i + 1][0] for i in range(len(segs) - 1)):
            raise ValueError(f"{path}: takes of {vid} overlap or are out of order: {segs}")
        out[vid] = segs
    return out


def read_extra_variants(path: str | Path | None, landmarks_root: Path) -> list[dict]:
    """configs/extra_variants.csv (word_id, english_label, npz_path relative to the landmarks root, ...) ->
    pair-like rows {"word_id", "label", "psl_npz", "variant": 2} for build_examples(extra_variants=...)."""
    if not path or not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{"word_id": r["word_id"], "label": r.get("english_label") or r["word_id"],
                 "psl_npz": Path(landmarks_root) / r["npz_path"], "variant": int(r.get("variant") or 2)}
                for r in csv.DictReader(f)]


DUPLICATE_TAKE_TOL = 0.0015  # median |hand landmark difference| (image-normalised units)


def take_difference(lm: np.ndarray, segs: list[tuple[int, int]], max_shift: int = 8) -> float:
    """Median absolute difference between the hand landmarks of take 1 and take 2 (best alignment
    within +-max_shift frames, frames where both takes have the hand). Genuine repetitions differ
    by >= ~0.003; some psl.org.pk videos (all six 119.88 fps files seen so far, word ids 803x-806x)
    show the SAME take twice (re-encoded copy: ~0.0001-0.0007, i.e. sub-pixel, identical lengths).
    Returns inf if it cannot be measured (not 2 takes, too few hand frames)."""
    if len(segs) != 2:
        return float("inf")
    (s1, e1), (s2, e2) = segs
    n = min(e1 - s1, e2 - s2) + 1
    hands = np.asarray(lm)[:, 33:75, :2]
    best = float("inf")
    for off in range(-max_shift, max_shift + 1):
        b0 = s2 + off
        if b0 < 0 or b0 + n > len(hands):
            continue
        a, b = hands[s1:s1 + n], hands[b0:b0 + n]
        m = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
        if m.sum() >= 20:
            best = min(best, float(np.median(np.abs(a - b)[m])))
    return best


def build_examples(pairs: list[dict], cfg: LoaderConfig | None = None, with_test: bool = True,
                   signer_map: dict[str, str] | None = None, log=print,
                   split_overrides: dict[str, list[tuple[int, int]]] | None = None,
                   extra_variants: list[dict] | None = None) -> tuple[list[Example], list[Example], dict]:
    """Prepare all PSL dictionary takes (train pool) and HFAD clips (test) for the given pairs.
    Missing npz files are skipped and reported. Returns (train_pool, test, report).

    M5 options (both default off = M3 behaviour): `split_overrides` ({npz stem: segments}, see
    read_split_overrides) replaces the splitter's cut of those videos; `extra_variants` (rows of
    read_extra_variants) adds the takes of a word's second dictionary video to the train pool with
    Example.variant = 2 (never a test clip; only for words that are in `pairs`)."""
    cfg = cfg or LoaderConfig()
    train, test = [], []
    report: dict[str, Any] = {"missing_npz": [], "split_methods": defaultdict(int), "duplicate_takes": []}
    overrides = split_overrides or {}
    words = {str(r["word_id"]) for r in pairs}
    extra = [dict(v, flag="extra_variant") for v in (extra_variants or []) if str(v["word_id"]) in words]
    for r in [*pairs, *extra]:
        if not Path(r["psl_npz"]).exists():
            report["missing_npz"].append(str(r["psl_npz"]))
            continue
        variant = int(r.get("variant") or 0)
        segs, method, d = dictionary_takes(Path(r["psl_npz"]), override=overrides.get(Path(r["psl_npz"]).stem))
        if variant:
            report.setdefault("extra_variants", []).append({"word_id": r["word_id"], "npz": Path(r["psl_npz"]).name,
                                                            "method": method, "segments": segs})
        report["split_methods"][method] += 1
        w, h, fps = geometry(d["meta"], "psl_dictionary")
        diff = take_difference(d["lm"], segs)
        dup = diff < DUPLICATE_TAKE_TOL
        if dup:
            report["duplicate_takes"].append({"word_id": r["word_id"], "npz": Path(r["psl_npz"]).name,
                                              "hand_diff": round(diff, 5), "fps": round(fps, 3)})
        for k, (s, e) in enumerate(segs):
            x, st = prepare_clip(d["lm"], fps, w, h, s, e, d["t_ms"], d["vis"], cfg)
            st["duplicate_take"] = bool(dup)
            train.append(Example(r["word_id"], r["label"], "psl_dictionary", Path(r["psl_npz"]), s, e, k + 1,
                                 (signer_map or {}).get(str(r["word_id"]), ""), method, x, st, variant))
        if variant:
            continue
        if with_test and r.get("hfad_npz") is not None:
            if not Path(r["hfad_npz"]).exists():
                report["missing_npz"].append(str(r["hfad_npz"]))
                continue
            d = load_npz(r["hfad_npz"])
            w, h, fps = geometry(d["meta"], "hfad")
            x, st = prepare_clip(d["lm"], fps, w, h, None, None, d["t_ms"], d["vis"], cfg)
            test.append(Example(r["word_id"], r["label"], "hfad", Path(r["hfad_npz"]), None, None, 1,
                                "hfad_m1", "whole", x, st))
    report["split_methods"] = dict(report["split_methods"])
    if report["duplicate_takes"]:
        log(f"[data] WARNING {len(report['duplicate_takes'])} dictionary videos show the same take twice "
            f"(2-shot = 1 take duplicated; excluded from held-out-take evaluation): "
            f"{[x['npz'] for x in report['duplicate_takes']]}")
    report["hand_presence"] = hand_presence_report(train + test)
    for src, v in report["hand_presence"].items():
        log(f"[hands] {src}: n={v['n']} left {v['lh_raw']:.2f}->{v['lh']:.2f}  right {v['rh_raw']:.2f}->{v['rh']:.2f} "
            f"(raw -> after <= {cfg.max_gap_s}s gap fill); mean frames {v['frames']:.1f}")
    return train, test, report


def hand_presence_report(examples: list[Example]) -> dict:
    by = defaultdict(list)
    for ex in examples:
        by[ex.source].append(ex.stats)
    return {src: {"n": len(v), **{k: float(np.mean([s[k] for s in v])) for k in ("lh_raw", "rh_raw", "lh", "rh", "frames")}}
            for src, v in by.items()}


EXTRA_VARIANT_MODES = ("off", "all_only", "always")


def select_shots(pool: list[Example], shots: int | str, seed: int, dedupe_duplicate_takes: bool = False,
                 extra_variants: str = "off") -> list[Example]:
    """k examples per word (random, seeded) from the training pool; 'all' = everything.

    M5 options (defaults = M3 behaviour, identical picks):
      dedupe_duplicate_takes: after picking, drop a take whose video shows the SAME take twice
        (stats["duplicate_take"]) when another take of that video is already picked, so "2-shot" of
        those words really is 1 example (not the same clip twice). The k-shot draw itself is unchanged.
      extra_variants: what to do with Example.variant > 0 takes (second dictionary video) in the pool:
        "off"      ignore them (as if absent; = M3 when the pool has none),
        "all_only" only shots == "all" uses them; k-shot draws only from the main video (same picks as M3),
        "always"   k-shot from the main video PLUS every variant take of the word."""
    if extra_variants not in EXTRA_VARIANT_MODES:
        raise ValueError(f"extra_variants {extra_variants!r}: one of {EXTRA_VARIANT_MODES}")
    main = [e for e in pool if not getattr(e, "variant", 0)]
    extra = [e for e in pool if getattr(e, "variant", 0)]
    if shots == "all":
        out = list(main) + (extra if extra_variants != "off" else [])
    else:
        k = int(shots)
        rng = np.random.default_rng(seed)
        by = defaultdict(list)
        for ex in main:
            by[ex.word_id].append(ex)
        out = []
        for wid in sorted(by):
            items = by[wid]
            pick = rng.choice(len(items), size=min(k, len(items)), replace=False)
            out.extend(items[i] for i in sorted(pick))
        if extra_variants == "always":
            out += extra
    if dedupe_duplicate_takes:
        seen, kept = set(), []
        for ex in out:
            key = str(ex.npz)
            if ex.stats.get("duplicate_take") and key in seen:
                continue
            seen.add(key)
            kept.append(ex)
        out = kept
    return out


def loso_splits(pool: list[Example]) -> list[tuple[str, list[Example], list[Example]]]:
    """Leave-one-signer-out inside the dictionary (optional; needs signer_id). For each signer s:
    test = clips by s of words that some other signer also signs; train = all clips not by s."""
    signers = sorted({ex.signer_id for ex in pool if ex.signer_id})
    out = []
    for s in signers:
        others = {ex.word_id for ex in pool if ex.signer_id and ex.signer_id != s}
        test = [ex for ex in pool if ex.signer_id == s and ex.word_id in others]
        train = [ex for ex in pool if ex.signer_id != s]
        if test:
            out.append((s, train, test))
    return out


# ---------------------------------------------------------------------------------------------
# OpenHands' own preprocessed pose pickles (INCLUDE sanity check)
# ---------------------------------------------------------------------------------------------

_PICKLE_ALLOWED = {
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"), ("builtins", "dict"), ("builtins", "list"),
    ("collections", "OrderedDict"),
}


def _safe_pickle_load(f):
    """Unpickler that only reconstructs numpy arrays / plain containers (downloaded pickles are
    untrusted data: a normal pickle.load would run any code they reference)."""
    import pickle

    class _Safe(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in _PICKLE_ALLOWED:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")

    return _Safe(f).load()


def load_openhands_pickle(path: str | Path) -> np.ndarray:
    """OpenHands pose pickle -> (T, 75, C) keypoints exactly as their dataset reads them
    (`data["keypoints"]`; missing = 0). Raises if the layout is not 75 points."""
    with open(path, "rb") as f:
        d = _safe_pickle_load(f)
    kps = np.asarray(d["keypoints"], dtype=np.float32)
    if kps.ndim != 3 or kps.shape[1] != 75:
        raise ValueError(f"{path}: expected (T, 75, C) keypoints, got {kps.shape}")
    return kps
