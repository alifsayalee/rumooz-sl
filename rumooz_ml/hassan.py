"""Hassan Ahmad PSL teaching videos: caption segmentation, caption-to-word matching, active-part trimming.

Pure functions (no video / OCR / MediaPipe imports), tested in tests/test_hassan.py and used by
scripts/hassan_segment.py, scripts/hassan_match.py and scripts/hassan_clips.py.

Videos (YouTube @HassanAhmad7x, used with the creator's permission, kept local only): one signer,
waist up, coloured background; while he signs a word, the English word is written in white on the
right half of the frame ("Mother", "Elder Brother", "Wedding / Marriage", "10").

1. Caption track. Every ~0.2 s the right-half caption region is turned into a binary "white text"
   mask. A caption segment is a run of samples whose mask is non-empty and stays the same
   (IoU with the previous sample >= `iou_thresh`, 0.93 in scripts/hassan_segment.py); an abrupt change of the mask (a new word) or an
   empty mask ends it. One-sample dropouts are bridged; runs shorter than `min_dur_s` are dropped.
   OCR (scripts/hassan_segment.py) then reads each run and neighbouring runs with the same text are
   merged (`merge_same_text`).
2. Matching. Captions are normalised (lower case, punctuation off, "Grand Father" -> "grand father")
   and matched against our 100 English labels with an explicit alias table. Only exact normalised
   matches (strong) or listed aliases (strong / weak) count; there is no fuzzy matching, because
   "Grand Father" must not become "father".
3. Active part. Hassan rests with his hands clasped in front of the belly, IN frame, so the
   dictionary splitter's absolute wrist-height threshold (rumooz_ml.splitter) cannot separate rest
   from signing. `active_range` keeps the splitter's hand gating but measures each frame's distance
   of the wrists from his rest pose (shoulder-centred, in shoulder widths; `rest_reference` pools the
   lowest wrist positions over all his clips). Each caption segment shows the sign about twice with a
   rest in between; scripts/hassan_clips.py keeps the FIRST repetition (pick="first"), like one
   dictionary take.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------------------------
# 1. Caption track
# ---------------------------------------------------------------------------------------------


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


@dataclass
class CaptionRun:
    start: int          # first sample index (inclusive)
    end: int            # last sample index (inclusive)
    min_iou: float = 1.0  # lowest IoU between consecutive samples inside the run (QC)


def caption_runs(masks: list[np.ndarray] | np.ndarray, min_pixels: int = 30, iou_thresh: float = 0.6,
                 bridge: int = 1, min_len: int = 2) -> list[CaptionRun]:
    """Runs of samples showing one unchanged caption.

    masks: sequence of equally shaped boolean "white text" masks, one per sample.
    A sample is "on" when its mask has >= min_pixels pixels. Inside a run, consecutive on-samples
    must overlap with IoU >= iou_thresh; a lower IoU starts a new run (caption changed).
    Up to `bridge` off-samples (or one-sample glitches, e.g. a hand crossing the text) between two
    samples whose masks still match are bridged. Runs shorter than `min_len` samples are dropped.
    """
    masks = [np.asarray(m, bool) for m in masks]
    on = [int(m.sum()) >= min_pixels for m in masks]
    runs: list[CaptionRun] = []
    cur: CaptionRun | None = None
    ref: np.ndarray | None = None  # mask of the last on-sample of the current run
    i, n = 0, len(masks)
    while i < n:
        if not on[i]:
            if cur is not None:
                # bridge a short dropout if the caption comes back unchanged
                j = i
                while j < n and not on[j] and j - i < bridge:
                    j += 1
                if j < n and on[j] and j - i <= bridge and mask_iou(masks[j], ref) >= iou_thresh:
                    i = j
                    continue
                runs.append(cur)
                cur, ref = None, None
            i += 1
            continue
        if cur is None:
            cur, ref = CaptionRun(i, i), masks[i]
        else:
            iou = mask_iou(masks[i], ref)
            if iou >= iou_thresh:
                cur.end, cur.min_iou, ref = i, min(cur.min_iou, iou), masks[i]
            else:
                # one-sample glitch? (i+1 matches the run again)
                if bridge and i + 1 < n and on[i + 1] and mask_iou(masks[i + 1], ref) >= iou_thresh:
                    i += 1
                    continue
                runs.append(cur)
                cur, ref = CaptionRun(i, i), masks[i]
        i += 1
    if cur is not None:
        runs.append(cur)
    return [r for r in runs if r.end - r.start + 1 >= min_len]


def merge_same_text(segs: list[dict], max_gap_s: float = 0.6) -> list[dict]:
    """Merge neighbouring segments (dicts with caption_text, start_s, end_s) whose normalised
    caption text is identical and that are at most max_gap_s apart (a caption split by a glitch)."""
    out: list[dict] = []
    for s in sorted(segs, key=lambda d: d["start_s"]):
        if out and normalize_caption(out[-1]["caption_text"]) == normalize_caption(s["caption_text"]) \
                and s["start_s"] - out[-1]["end_s"] <= max_gap_s and normalize_caption(s["caption_text"]):
            prev = out[-1]
            prev["end_s"] = max(prev["end_s"], s["end_s"])
            if float(s.get("ocr_confidence") or 0) > float(prev.get("ocr_confidence") or 0):
                prev["ocr_confidence"] = s.get("ocr_confidence")
            continue
        out.append(dict(s))
    return out


# ---------------------------------------------------------------------------------------------
# 2. Caption -> word matching
# ---------------------------------------------------------------------------------------------

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}


def normalize_caption(text: str) -> str:
    """Lower case, accents and punctuation removed (except '/' which separates synonyms),
    whitespace collapsed. "Grand Father" -> "grand father", "What?" -> "what"."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    t = t.lower().replace("&", " and ")
    t = re.sub(r"[^a-z0-9/ ]+", " ", t)
    t = re.sub(r"\s*/\s*", " / ", t)
    return re.sub(r"\s+", " ", t).strip(" /")


def number_value(text: str) -> int | None:
    """'10' -> 10, 'ten' -> 10, 'One' -> 1; anything else (incl. 'first', '1st', '100') -> None
    unless it is a plain integer string."""
    t = normalize_caption(text)
    if re.fullmatch(r"\d+", t):
        return int(t)
    return NUMBER_WORDS.get(t)


def caption_alternatives(text: str) -> list[str]:
    """'Wedding / Marriage' -> ['wedding / marriage', 'wedding', 'marriage']."""
    n = normalize_caption(text)
    parts = [p.strip() for p in n.split("/") if p.strip()]
    return list(dict.fromkeys([n, *parts])) if len(parts) > 1 else [n]


def label_key(label: str) -> str:
    """Our english_label -> match key: 'what?' -> 'what', 'TRUE' -> 'true', 'doctor' -> 'doctor'."""
    return normalize_caption(label)


@dataclass
class Match:
    word_id: str
    english_label: str
    quality: str        # strong | weak
    rule: str           # exact | alternative | number | alias


def match_caption(caption: str, vocab: dict[str, str], aliases: dict[str, tuple[str, str]] | None = None
                  ) -> Match | None:
    """Match one caption to one of our words.

    vocab:   {word_id: english_label}
    aliases: {normalised caption: (normalised label key, quality)} e.g. {"elder brother": ("brother", "weak")}.
             An alias with label key "" blocks a caption explicitly (e.g. "grand father").
    Rules, in order: alias table; exact normalised match (strong); one alternative of an
    "A / B" caption equal to a label (strong if the caption has no other alternative that is also a
    word of ours); same number value, digits vs words (strong). No partial-word or fuzzy matching.
    """
    aliases = aliases or {}
    by_key: dict[str, tuple[str, str]] = {}
    for wid, lab in vocab.items():
        by_key.setdefault(label_key(lab), (str(wid), lab))
    by_num: dict[int, tuple[str, str]] = {}
    for wid, lab in vocab.items():
        v = number_value(lab)
        if v is not None:
            by_num.setdefault(v, (str(wid), lab))
    n = normalize_caption(caption)
    if not n:
        return None
    if n in aliases:
        key, q = aliases[n]
        if not key:
            return None
        if key in by_key:
            wid, lab = by_key[key]
            return Match(wid, lab, q, "alias")
        return None
    if n in by_key:
        wid, lab = by_key[n]
        return Match(wid, lab, "strong", "exact")
    alts = caption_alternatives(caption)[1:]
    hits = [a for a in alts if a in by_key or a in aliases]
    if hits:
        a = hits[0]
        if a in aliases:
            key, q = aliases[a]
            if not key or key not in by_key:
                return None
        else:
            key, q = a, "strong"
        wid, lab = by_key[key]
        return Match(wid, lab, q if len(hits) == 1 else "weak", "alternative")
    v = number_value(n)
    if v is not None and v in by_num:
        wid, lab = by_num[v]
        return Match(wid, lab, "strong", "number")
    return None


# ---------------------------------------------------------------------------------------------
# 3. Active part inside a caption segment (after landmark extraction)
# ---------------------------------------------------------------------------------------------


def _close_dilate(mask: np.ndarray, gap: int, dilate: int) -> np.ndarray:
    from .splitter import _close_and_dilate

    return _close_and_dilate(mask, gap, dilate)


def wrist_rel(lm: np.ndarray, fps: float = 30.0, gap_s: float = 0.3, dilate_s: float = 0.2) -> np.ndarray:
    """(T, 2, 2) wrist positions [left, right] x (x, y) relative to the shoulder midpoint, in shoulder
    widths. A side is NaN while MediaPipe does not detect that HAND (hand gating as in
    rumooz_ml.splitter: gaps <= gap_s closed, detected stretches widened by dilate_s)."""
    from .landmarks import LHAND, RHAND, P

    ls, rs = lm[:, P["l_shoulder"], :2], lm[:, P["r_shoulder"], :2]
    mid = (ls + rs) / 2.0
    width = np.linalg.norm(ls - rs, axis=1)
    ok = np.isfinite(width) & (width > 1e-6)
    w_fill = np.nanmedian(width[ok]) if ok.any() else np.nan
    width = np.where(ok, width, w_fill)
    if np.isfinite(mid).all(axis=1).any():
        mid = np.where(np.isfinite(mid), mid, np.nanmedian(mid, axis=0))
    gap, dil = int(round(gap_s * fps)), int(round(dilate_s * fps))
    out = np.full((len(lm), 2, 2), np.nan)
    for k, (hand, wi) in enumerate(((LHAND, P["l_wrist"]), (RHAND, P["r_wrist"]))):
        present = ~np.isnan(lm[:, hand, 0]).all(axis=1)
        gate = _close_dilate(present, gap, dil) if len(present) else present
        rel = (lm[:, wi, :2] - mid) / width[:, None]
        out[:, k] = np.where(gate[:, None], rel, np.nan)
    return out


def rest_reference(rels: list[np.ndarray], low_frac: float = 0.3) -> np.ndarray:
    """(2, 2) rest position of each wrist, pooled over clips: the median position over the frames where that
    wrist is LOWEST in the image (largest relative y, top `low_frac` of the frames). Hassan rests with his hands
    clasped in front of the belly and signs above it; each caption segment shows the sign about twice, so a plain
    median would land between rest and signing. A side never seen -> hands low and apart (+-0.5, 2.0)."""
    allr = np.concatenate([r for r in rels if len(r)], axis=0) if rels else np.full((0, 2, 2), np.nan)
    ref = np.full((2, 2), np.nan)
    for k in range(2):
        pts = allr[:, k][np.isfinite(allr[:, k]).all(axis=1)] if len(allr) else np.zeros((0, 2))
        if not len(pts):
            ref[k] = ((0.5 if k == 0 else -0.5), 2.0)
            continue
        low = pts[pts[:, 1] >= np.quantile(pts[:, 1], 1.0 - low_frac)]
        ref[k] = np.median(low, axis=0)
    return ref


def rest_distance(lm: np.ndarray, fps: float = 30.0, rest_ref: np.ndarray | None = None) -> np.ndarray:
    """Per-frame distance (shoulder widths) of the wrists from the rest pose, the larger of the two
    sides. rest_ref (2, 2) defaults to this clip's own median (fine for clips that are mostly rest).
    Frames where neither hand is detected get 0 (= rest: hands down / out of frame)."""
    rel = wrist_rel(lm, fps)
    ref = rest_reference([rel]) if rest_ref is None else np.asarray(rest_ref, float)
    d = np.linalg.norm(rel - ref[None], axis=2)  # (T, 2)
    with np.errstate(all="ignore"):
        d = np.fmax(d[:, 0], d[:, 1])
    return np.where(np.isnan(d), 0.0, d)


def active_runs(d: np.ndarray, fps: float, threshold: float = 0.5, min_len_s: float = 0.25,
                merge_gap_s: float = 0.5) -> list[tuple[int, int]]:
    """Inclusive runs of frames with d > threshold; runs closer than merge_gap_s are merged, runs
    shorter than min_len_s dropped."""
    idx = np.flatnonzero(np.asarray(d) > threshold)
    if not len(idx):
        return []
    runs = []
    s = p = int(idx[0])
    for i in idx[1:]:
        if i - p - 1 > int(round(merge_gap_s * fps)):
            runs.append((s, p))
            s = int(i)
        p = int(i)
    runs.append((s, p))
    return [r for r in runs if r[1] - r[0] + 1 >= max(1, int(round(min_len_s * fps)))]


def adaptive_threshold(d: np.ndarray, frac: float = 0.3, floor: float = 0.35) -> float:
    """Activity threshold of one clip: `frac` of the way from its quiet level (5th percentile) to its signing
    level (95th percentile), at least `floor` shoulder widths. A fixed 0.5 merged the two repetitions of signs
    whose hands stay half-raised between them ("1 Month", "1 Year") and missed small signs near the rest pose
    ("Good")."""
    d = np.asarray(d, float)
    if not len(d):
        return floor
    lo, hi = np.percentile(d, 5), np.percentile(d, 95)
    return float(max(floor, lo + frac * (hi - lo)))


def active_range(lm: np.ndarray, fps: float, rest_ref: np.ndarray | None = None, threshold: float | None = None,
                 min_len_s: float = 0.25, merge_gap_s: float = 0.5, pad_s: float = 0.15, smooth: int = 5,
                 pick: str = "span") -> tuple[int, int, str, int]:
    """(start, end, method, n_runs): inclusive frame range of the signing inside one caption segment.

    Activity = distance of the wrists from the rest pose (rest_distance; hand-gated), smoothed over
    `smooth` frames; active runs from active_runs with `threshold` (None = adaptive_threshold of the clip). pick="span": first to last run (the whole signing,
    repetitions included); "first": the first run only; "longest": the longest run. Padded by pad_s.
    method "rest" normally; "whole" when nothing is active or there is no pose (whole segment)."""
    t = len(lm)
    if t == 0:
        return 0, -1, "empty", 0
    if np.isnan(lm[:, :33, 0]).all():
        return 0, t - 1, "whole", 0
    d = rest_distance(lm, fps, rest_ref)
    if smooth > 1 and t >= smooth:
        k = np.ones(smooth) / smooth
        d = np.convolve(np.pad(d, (smooth // 2, smooth - 1 - smooth // 2), mode="edge"), k, mode="valid")
    thr = adaptive_threshold(d) if threshold is None else threshold
    runs = active_runs(d, fps, thr, min_len_s, merge_gap_s)
    if not runs:
        return 0, t - 1, "whole", 0
    if pick == "first":
        a, b = runs[0]
    elif pick == "longest":
        a, b = max(runs, key=lambda r: r[1] - r[0])
    else:
        a, b = runs[0][0], runs[-1][1]
    pad = int(round(pad_s * fps))
    return max(0, a - pad), min(t - 1, b + pad), "rest", len(runs)
