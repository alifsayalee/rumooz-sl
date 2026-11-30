r"""Pure helper functions for the PSL synthetic-sentence DATA side (word table, clip index, cut points).

Used by build_word_table.py, build_clip_index.py, make_data_report.py and tests/test_psl_sent_data.py.
Nothing here reads or writes files except `load_npz` (one file, allow_pickle=False).

------------------------------------------------------------------------------------------------
LABEL CLEANING (lemma keys)
------------------------------------------------------------------------------------------------
`split_label("bitter (taste)")  -> ("bitter", "taste")`
`split_label("actor/actress")   -> ("actor / actress", "")`
`split_hfad_gloss("free(at-liberty)") -> ("free", "at liberty")`

base  = the label without its bracket parts, lower-case, "-" and "_" turned into spaces, quotes /
        commas / semicolons / "!" / "?" / full stops removed, "/" kept as " / ", "&" "+" "#" and
        apostrophes kept ("c++", "c#", "mother's name").
sense = the text that stood in brackets (several brackets joined by "; ").

------------------------------------------------------------------------------------------------
THE CUT RULE (`segment_sign`): where does the sign start and end inside one clip?
------------------------------------------------------------------------------------------------
Every clip shows: rest (hands down or out of view) -> hands come up -> sign -> hands go down -> rest.
The rule uses the two POSE wrists (BlazePose points 15 and 16) and the two shoulders (11, 12), because the
pose wrists exist even when the hand points are NaN (a hanging hand is often not found). The hand points
are used only as a yes / no signal: "was this hand found in this frame".

1. Work in pixels (x * width, y * height): the files store x and y as fractions of the frame, so on a
   portrait video one "unit" of y is longer than one unit of x.
2. Unit of length u = median shoulder width of the clip. Height of a wrist
       h(t) = (y of the shoulder mid-point - y of the wrist) / u
   so h = 0 is shoulder level, about -1.5 is hip level, bigger = higher. Missing frames are filled by
   linear interpolation; h is smoothed with a moving average of about 0.12 s.
3. Per hand: REST level = 5th percentile of h (its lowest position); TOP level = 98th percentile of h
   over the frames in which MediaPipe FOUND that hand; range = top - rest. A hand "takes part" when it
   was found in at least 3 frames, range >= MIN_RANGE (0.30 shoulder widths) and its rest level is low
   enough (<= REST_MAX_H = -0.9, about elbow height).
4. A taking-part hand is "up" in a frame when h > rest + max(UP_FRAC * range, UP_FLOOR): a quarter of
   the way up, at least 0.15 shoulder widths.
5. The up-frames of one hand form stretches. A stretch is "without a hand" when MediaPipe found a hand
   (either one) in less than HAND_CONFIRM = 10 % of its frames.
     * repeats=True (dictionary videos): such a stretch is THROWN AWAY. These videos fade in and out and
       the pose wrists jump around in those frames although nobody is signing (measured on the 100
       dictionary clips: such stretches have a hand share of exactly 0, real ones 0.3 or more).
     * repeats=False (HFAD signers, no fades): it is KEPT, because there a missing hand usually means a
       hand that MediaPipe lost in the middle of a sign, and the clip gets the note "no_hand_stretch".
   The stretches of both hands are put together; stretches less than MERGE_GAP_S (0.40 s) apart are
   joined (a sign may dip for a moment), stretches shorter than MIN_RUN_S (0.15 s) are dropped. The
   result = the RUNS (column `runs`).
6. One run -> that is the sign. Several runs -> the person went back to rest in between:
     * clip with ONE sign (repeats=False: all HFAD signers): keep everything from the first to the last
       run (generous; a two-part sign may pass through rest), note "joined_N_runs";
     * clip that shows the sign SEVERAL TIMES (repeats=True: the psl.org.pk dictionary videos show every
       sign twice): if the runs have similar length (shortest >= 0.5 x longest) they are repetitions:
       keep the LONGEST run that does not touch the first or last frame (first one on a tie), note
       "repetition_K_of_N"; `runs` lists all of them so the other repetition can be used too.
       Otherwise we cannot tell whether a short run is part of the sign: keep everything from the first
       to the last run and set segment_ok = 0, reason "uneven_runs".
   The kept run without any widening is returned as core_start / core_end: the hands are clearly up.
7. WIDEN the kept range so that a low part of the sign is not cut off: walk outwards from each end, frame
   by frame, for as long as a taking-part hand is still above its LOW level
       low = base + max(LOW_FRAC * (top - base), LOW_FLOOR)      (a tenth of the way up, at least 0.08)
   where base = the lowest height of that hand between this end and the clip edge (or the neighbouring
   run). Using the level on THAT side of the sign matters: a hand often hangs a little higher before
   the sign than after it. The walk never enters a stretch that step 5 threw away (wrist "up" but no
   hand found). Then pad by PAD_S (0.08 s) on both sides, clipped to the clip.
   sign_start and sign_end are 0-based frame numbers, BOTH INCLUDED. They keep the way up and the way
   down on purpose: a few extra frames are better than cutting into the sign. Use core_start / core_end
   when a tighter cut is wanted.
8. No decision (segment_ok = 0, whole clip returned) when:
     "empty"        no frames;
     "no_pose"      shoulders or wrists missing in more than half of the frames;
     "no_hand_seen" MediaPipe found no hand in any frame;
     "no_motion"    no hand takes part because none rises by MIN_RANGE (a sign made at rest height: the
                    height rule is blind to it; `max_speed` is there to find such clips);
     "no_rest_seen" a hand rises enough but its lowest level is above REST_MAX_H, so the clip never
                    shows the rest position and "a quarter above the lowest point" would cut into the sign.
   Notes that do NOT clear segment_ok: "starts_up" / "ends_up" = the range (after widening, before the
   pad) touches the first / last frame, so no rest is cut off on that side; "no_hand_stretch" (step 5);
   "joined_N_runs" and "repetition_K_of_N" (step 6).
   The rule assumes that REST IS THE LOWEST POSITION of the hands. That is true for the HFAD signers and
   the dictionary signer (hands hang down). It is NOT true for Hassan, who rests with his hands clasped in
   front of the belly and lets the other hand drop while signing: for his clips build_clip_index.py takes
   the cut points that already exist in configs/hassan_test_pairs.csv.
Wrist speed (shoulder widths per second) is computed and returned for checking, but it does not move the
cut points: the way up and the way down are the fastest parts of a clip, so a speed rule would say the
same as the height rule there and nothing about a still hold.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------------------------------------
# label cleaning
# ------------------------------------------------------------------------------------------------
_BRACKET = re.compile(r"\(([^()]*)\)")
_DROP = re.compile(r"[\"“”,;:!?¿¡]")
_DOT_NOT_DECIMAL = re.compile(r"(?<!\d)\.|\.(?!\d)")
_SPACES = re.compile(r"\s+")


def norm_text(s: str) -> str:
    """Lower-case key text: see module docstring ("base")."""
    s = unicodedata.normalize("NFKC", s).replace("’", "'").replace("‘", "'").replace("`", "'")
    s = s.lower()
    s = re.sub(r"(?<=[a-z])\?(?=s\b)", "'", s)  # "master?s degree": a broken apostrophe in the source
    s = s.replace("-", " ").replace("_", " ")
    s = _DROP.sub(" ", s)
    s = _DOT_NOT_DECIMAL.sub("", s)
    s = s.replace("/", " / ")
    s = s.replace("(", " ").replace(")", " ")
    return _SPACES.sub(" ", s).strip()


def split_label(label: str) -> tuple[str, str]:
    """(base, sense) of a dictionary label. Bracket parts go to `sense`; a label that is ONLY a bracket
    keeps its text as base."""
    label = unicodedata.normalize("NFKC", label)
    senses = [norm_text(x) for x in _BRACKET.findall(label)]
    base = norm_text(_BRACKET.sub(" ", label))
    senses = [x for x in senses if x]
    if not base:
        return norm_text(label), ""
    return base, "; ".join(senses)


def split_hfad_gloss(gloss: str) -> tuple[str, str]:
    """(base, sense) of an HFAD gloss such as "free(at-liberty)", "i(me)", "brothers-daughter"."""
    return split_label(gloss)


def n_words(base: str) -> int:
    return len([w for w in base.split() if w != "/"])


def is_digits(base: str) -> bool:
    return bool(base) and base.replace(" ", "").isdigit()


def tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9']+", text.lower()) if t]


def prefix_match(a: str, b: str, n: int = 5) -> bool:
    """True when two words share their first n letters (or are equal): "country" ~ "countries"."""
    if a == b:
        return True
    k = min(len(a), len(b), n)
    return k >= 4 and a[:k] == b[:k] and min(len(a), len(b)) >= 4


def resolve_duplicates(rows: list[dict]) -> dict[str, str]:
    """Unique lemma per row for rows {id, base, sense, category}. Returns {id: lemma}.

    base used once            -> lemma = base
    base used several times   -> rows WITH a sense: "base (sense)";
                                 rows without: the plain base if only one such row, else "base [category]";
                                 anything still equal gets " #<id>" appended.
    """
    by_base: dict[str, list[dict]] = {}
    for r in rows:
        by_base.setdefault(r["base"], []).append(r)
    out: dict[str, str] = {}
    for base, grp in by_base.items():
        if len(grp) == 1:
            out[grp[0]["id"]] = base
            continue
        plain = [r for r in grp if not r["sense"]]
        cand = {}
        for r in grp:
            if r["sense"]:
                cand[r["id"]] = f"{base} ({r['sense']})"
            elif len(plain) == 1:
                cand[r["id"]] = base
            else:
                cand[r["id"]] = f"{base} [{r['category']}]"
        seen: dict[str, int] = {}
        for v in cand.values():
            seen[v] = seen.get(v, 0) + 1
        for r in grp:
            v = cand[r["id"]]
            out[r["id"]] = v if seen[v] == 1 else f"{v} #{r['id']}"
    return out


# ------------------------------------------------------------------------------------------------
# point files
# ------------------------------------------------------------------------------------------------
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 11, 12, 15, 16
LHAND = slice(33, 54)
RHAND = slice(54, 75)


def load_npz(path: str | Path) -> tuple[np.ndarray, dict]:
    """(lm float32 (T, 543, 3), meta dict) of one point file. Never unpickles."""
    with np.load(str(path), allow_pickle=False) as z:
        lm = z["lm"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
    return lm, meta


def hands_found(lm: np.ndarray) -> np.ndarray:
    """(T, 2) bool: [left, right] hand points present (not all NaN) in the frame."""
    return np.stack([~np.isnan(lm[:, LHAND, 0]).all(axis=1), ~np.isnan(lm[:, RHAND, 0]).all(axis=1)], axis=1)


def presence(lm: np.ndarray) -> tuple[float, float, float]:
    """(left hand, right hand, pose) share of frames in which the part was found (not all-NaN)."""
    t = len(lm)
    if t == 0:
        return 0.0, 0.0, 0.0
    found = hands_found(lm)
    pose = float((~np.isnan(lm[:, :33, 0]).all(axis=1)).mean())
    return float(found[:, 0].mean()), float(found[:, 1].mean()), pose


# ------------------------------------------------------------------------------------------------
# the cut rule
# ------------------------------------------------------------------------------------------------
MIN_RANGE = 0.30     # shoulder widths a wrist must rise to "take part"
UP_FRAC = 0.25       # "up" = this share of the way from rest level to top level ...
UP_FLOOR = 0.15      # ... but at least this many shoulder widths above rest
LOW_FRAC = 0.10      # widening: the range grows while a hand is above base + this share of (top - base) ...
LOW_FLOOR = 0.08     # ... but at least this many shoulder widths above base
MERGE_GAP_S = 0.40   # runs closer than this are one run
MIN_RUN_S = 0.15     # shorter runs are dropped
PAD_S = 0.08         # kept on both sides after widening
SMOOTH_S = 0.12      # moving average of the height curve
REST_MAX_H = -0.9    # rest level must be at least this low (shoulder widths below the shoulder line)
REP_RATIO = 0.5      # runs are repetitions when shortest >= REP_RATIO * longest
HAND_CONFIRM = 0.10  # a raised stretch counts only if that hand was FOUND in at least this share of its frames
MIN_HAND_FRAMES = 3  # a hand found in fewer frames never takes part


def _interp_nan(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).copy()
    ok = np.isfinite(v)
    if ok.all() or not ok.any():
        return v
    idx = np.arange(len(v))
    v[~ok] = np.interp(idx[~ok], idx[ok], v[ok])
    return v


def _smooth(v: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(v) < k:
        return v
    pad_l, pad_r = k // 2, k - 1 - k // 2
    return np.convolve(np.pad(v, (pad_l, pad_r), mode="edge"), np.ones(k) / k, mode="valid")


def wrist_heights(lm: np.ndarray, width: float = 1.0, height: float = 1.0, fps: float = 25.0
                  ) -> tuple[np.ndarray, float, float]:
    """((T, 2) smoothed height of [left, right] wrist in shoulder widths above the shoulder line,
    shoulder width in pixels, share of frames with shoulders and both wrists present)."""
    t = len(lm)
    if t == 0:
        return np.zeros((0, 2)), float("nan"), 0.0
    scale = np.array([float(width) or 1.0, float(height) or 1.0], dtype=np.float64)
    pts = lm[:, [L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST], :2].astype(np.float64) * scale
    ok = np.isfinite(pts).all(axis=(1, 2))
    share = float(ok.mean())
    sw = np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1)
    good = np.isfinite(sw) & (sw > 1e-6)
    if not good.any():
        return np.full((t, 2), np.nan), float("nan"), share
    u = float(np.median(sw[good]))
    mid_y = _interp_nan((pts[:, 0, 1] + pts[:, 1, 1]) / 2.0)
    k = max(1, int(round(SMOOTH_S * fps)))
    h = np.stack([_smooth((mid_y - _interp_nan(pts[:, 2 + i, 1])) / u, k) for i in range(2)], axis=1)
    return h, u, share


def runs_of(mask: np.ndarray, merge_gap: int, min_len: int) -> list[tuple[int, int]]:
    """Inclusive (start, end) runs of True; runs with fewer than `merge_gap` False frames between them
    are joined first, then runs shorter than `min_len` are dropped."""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if not len(idx):
        return []
    runs: list[list[int]] = [[int(idx[0]), int(idx[0])]]
    for i in idx[1:]:
        i = int(i)
        if i - runs[-1][1] - 1 < max(1, merge_gap):
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [(a, b) for a, b in runs if b - a + 1 >= max(1, min_len)]


def _widen(h: np.ndarray, top: np.ndarray, hands: list[int], a: int, b: int, lo: int, hi: int,
           barrier: np.ndarray) -> tuple[int, int]:
    """Step 7: grow [a, b] inside [lo, hi] while a taking-part hand is above its low level on that side.
    Never steps onto a `barrier` frame (a raised stretch that step 5 threw away)."""
    if a > lo:
        low = {k: float(h[lo:a, k].min()) for k in hands}
        low = {k: v + max(LOW_FRAC * (top[k] - v), LOW_FLOOR) for k, v in low.items()}
        i = a - 1
        while i >= lo and not barrier[i] and any(h[i, k] > low[k] for k in hands):
            i -= 1
        a = i + 1
    if b < hi:
        low = {k: float(h[b + 1:hi + 1, k].min()) for k in hands}
        low = {k: v + max(LOW_FRAC * (top[k] - v), LOW_FLOOR) for k, v in low.items()}
        i = b + 1
        while i <= hi and not barrier[i] and any(h[i, k] > low[k] for k in hands):
            i += 1
        b = i - 1
    return a, b


def segment_sign(lm: np.ndarray, fps: float = 25.0, width: float = 1.0, height: float = 1.0,
                 repeats: bool = False) -> dict:
    """Cut points of one clip: see the module docstring. `repeats` = the clip shows the sign more than
    once with rest in between (psl.org.pk dictionary videos). Returns a dict with
    sign_start, sign_end (inclusive frames, widened and padded), core_start, core_end (the kept run as it
    is), segment_ok (0/1), reason, note, n_runs, runs (all raised stretches), n_dropped (stretches thrown
    away because the hand was not found in them), rest_l, rest_r, top_l, top_r (levels in shoulder
    widths; top is NaN for a hand that was never found), max_speed (shoulder widths / s)."""
    t = len(lm)
    nan = float("nan")
    out = {"sign_start": 0, "sign_end": max(0, t - 1), "core_start": 0, "core_end": max(0, t - 1),
           "segment_ok": 0, "reason": "", "note": "", "n_runs": 0, "runs": [], "n_dropped": 0,
           "rest_l": nan, "rest_r": nan, "top_l": nan, "top_r": nan, "max_speed": nan}
    if t == 0:
        out["reason"] = "empty"
        out["sign_end"] = out["core_end"] = -1
        return out
    fps = float(fps) if fps and np.isfinite(fps) and fps > 0 else 25.0
    h, u, share = wrist_heights(lm, width, height, fps)
    if share < 0.5 or not np.isfinite(h).all():
        out["reason"] = "no_pose"
        return out
    found = hands_found(lm)
    rest = np.percentile(h, 5, axis=0)
    top = np.array([np.percentile(h[found[:, k], k], 98) if found[:, k].sum() >= MIN_HAND_FRAMES else nan
                    for k in range(2)])
    rng = top - rest
    out.update(rest_l=float(rest[0]), rest_r=float(rest[1]), top_l=float(top[0]), top_r=float(top[1]))
    if t > 1:
        scale = np.array([float(width) or 1.0, float(height) or 1.0])
        xy = np.stack([np.stack([_interp_nan(lm[:, w, 0] * scale[0]), _interp_nan(lm[:, w, 1] * scale[1])], axis=1)
                       for w in (L_WRIST, R_WRIST)], axis=1) / u  # (T, 2 hands, 2)
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=2) * fps
        if np.isfinite(speed).any():
            out["max_speed"] = float(np.nanmax(speed))
    if not found.any():
        out["reason"] = "no_hand_seen"
        return out
    moves = np.array([bool(np.isfinite(rng[k]) and rng[k] >= MIN_RANGE) for k in range(2)])
    if not moves.any():
        out["reason"] = "no_motion"
        return out
    hands = [k for k in range(2) if moves[k] and rest[k] <= REST_MAX_H]
    if not hands:
        out["reason"] = "no_rest_seen"
        return out
    confirmed = np.zeros(t, dtype=bool)
    barrier = np.zeros(t, dtype=bool)
    any_hand = found.any(axis=1)
    n_unconfirmed = 0
    for k in hands:
        up = h[:, k] > rest[k] + max(UP_FRAC * rng[k], UP_FLOOR)
        for a, b in runs_of(up, 1, 1):
            if any_hand[a:b + 1].mean() >= HAND_CONFIRM:
                confirmed[a:b + 1] = True
            elif repeats:
                barrier[a:b + 1] = True
                out["n_dropped"] += 1
            else:
                confirmed[a:b + 1] = True
                n_unconfirmed += 1
    barrier &= ~confirmed
    runs = runs_of(confirmed, int(round(MERGE_GAP_S * fps)), int(round(MIN_RUN_S * fps)))
    out["n_runs"], out["runs"] = len(runs), runs
    if not runs:
        out["reason"] = "no_motion"
        return out
    lens = [b - a + 1 for a, b in runs]
    lo, hi = 0, t - 1
    if len(runs) == 1:
        a, b = runs[0]
        out["segment_ok"] = 1
    elif not repeats:
        a, b = runs[0][0], runs[-1][1]
        out["segment_ok"] = 1
        out["note"] = f"joined_{len(runs)}_runs"
    elif min(lens) >= REP_RATIO * max(lens):
        inner = [i for i, (ra, rb) in enumerate(runs) if ra > 0 and rb < t - 1]
        pick = max(inner or range(len(runs)), key=lambda i: (lens[i], -i))
        a, b = runs[pick]
        lo = runs[pick - 1][1] + 1 if pick > 0 else 0
        hi = runs[pick + 1][0] - 1 if pick + 1 < len(runs) else t - 1
        out["segment_ok"] = 1
        out["note"] = f"repetition_{pick + 1}_of_{len(runs)}"
    else:
        a, b = runs[0][0], runs[-1][1]
        out["reason"] = "uneven_runs"
    out["core_start"], out["core_end"] = int(a), int(b)
    a, b = _widen(h, top, hands, a, b, lo, hi, barrier)
    notes = [out["note"]] if out["note"] else []
    if n_unconfirmed:
        notes.append("no_hand_stretch")
    if a == 0:
        notes.append("starts_up")
    if b == t - 1:
        notes.append("ends_up")
    out["note"] = ";".join(notes)
    pad = int(round(PAD_S * fps))
    a, b = max(0, a - pad), min(t - 1, b + pad)
    out["sign_start"], out["sign_end"] = int(a), int(b)
    return out
