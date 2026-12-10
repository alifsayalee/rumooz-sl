"""Stage H (PSL_SENTENCE_PLAN.md, Addendum 66): HFAD words from seven people and four cameras. Pure numpy / python.

The release (sign-language-translator/sign-language-datasets, tag v0.0.4) has one archive per person and camera:
  pk-hfad-1_<person>_<camera>.landmarks-mediapipe-v1m2p3-holistic-json.zip
with one JSON per HFAD entry (pk-hfad-1_<gloss>_<person>_<camera>.landmarks-mediapipe-v1m2p3-holistic.json): metadata
and frames[] with timestamp_ms, pose_landmarks (33: x, y, z, visibility), left / right_hand_landmarks (21: x, y, z).

This file says:
  * which archives exist (ARCHIVES: name -> bytes, as listed by `gh release view` on 11 Dec 2026) and which two we
    already hold in the stage-B pack (OLD_FRONT: read only for the check of the chain, never packed);
  * how one entry becomes a clip (entry_arrays, drop_frames, then the caller runs the frozen repair, cut rule and
    resampling: scripts/psl_sent/h_fetch_pack.py);
  * which clips of the new pack a stage-H run may train on (gloss_tokens, train_rows, forbidden).
Keys of the new pack: h/<person>_<camera>/pk-hfad-1_<gloss>. Source 'hfad_rep'.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np

PLAN = "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 66 (with --h-people: Addendum 69)"
RELEASE_TAG = "v0.0.4"
RELEASE_URL = "https://github.com/sign-language-translator/sign-language-datasets/releases/download/" + RELEASE_TAG
SUFFIX = ".landmarks-mediapipe-v1m2p3-holistic-json.zip"
MODEL = "MediapipeHolisticLandmarker:1.2.3"
H_PACK = "psl_sent_h_points_v1.npz"
SRC_H = "hfad_rep"
KEY_PREFIX = "h/"
FILE_PREFIX = "pk-hfad-1_"
ARMS = ("front", "all4")
FRONT = "front"
FAST_FPS = 35.0                      # H.1 step 2: above this an exact repeat of the frame before is dropped

# (person, camera) -> bytes, from `gh release view v0.0.4 --json assets` on 11 Dec 2026, 01:20 PKT
ARCHIVES = {
    ("person101", "front-low"): 474802317, ("person101", "front"): 672796194,
    ("person101", "left-high"): 535535008, ("person101", "right"): 489144442,
    ("person151", "front-low"): 276041144, ("person151", "front"): 498435612,
    ("person151", "left"): 408837892, ("person151", "right-high"): 539193630,
    ("person203", "front-low"): 447286728, ("person203", "front"): 695522103,
    ("person203", "left-high"): 711709100, ("person203", "right"): 324636291,
    ("person205", "front-low"): 312084980, ("person205", "front"): 552607912,
    ("person205", "left-high"): 261260630, ("person205", "right"): 214194115,
    ("person206", "front-low"): 239175522, ("person206", "front"): 311749759,
    ("person206", "left-high"): 285261610, ("person206", "right"): 123124416,
    ("person253", "front-low"): 509299700, ("person253", "front"): 668322720,
    ("person253", "left"): 658354599, ("person253", "right-high"): 536546783,
    ("person255", "front-low"): 436108632, ("person255", "front"): 615098663,
    ("person255", "left"): 519720262, ("person255", "right-high"): 220600514,
}
OLD_FRONT = (("person205", "front"), ("person255", "front"))      # already in the stage-B pack as <person>/...
NEW_ARCHIVES = tuple(k for k in sorted(ARCHIVES) if k not in OLD_FRONT)
PERSONS = tuple(sorted({p for p, _ in ARCHIVES}))
ENTRY = re.compile(r"^(pk-hfad-1_(.+)_(person\d+)_([a-z-]+))\.landmarks-mediapipe-v1m2p3-holistic\.json$")


def archive_name(person: str, camera: str) -> str:
    return f"{FILE_PREFIX}{person}_{camera}{SUFFIX}"


def archive_url(person: str, camera: str) -> str:
    return f"{RELEASE_URL}/{archive_name(person, camera)}"


def clip_key(person: str, camera: str, gloss: str) -> str:
    return f"{KEY_PREFIX}{person}_{camera}/{FILE_PREFIX}{gloss}"


def split_key(key: str) -> tuple[str, str, str]:
    """h/<person>_<camera>/pk-hfad-1_<gloss> -> (person, camera, gloss)."""
    if not key.startswith(KEY_PREFIX):
        raise ValueError(f"not a stage-H key: {key}")
    folder, stem = key[len(KEY_PREFIX):].split("/", 1)
    person, camera = folder.split("_", 1)
    if not stem.startswith(FILE_PREFIX):
        raise ValueError(f"not a stage-H key: {key}")
    return person, camera, stem[len(FILE_PREFIX):]


# ------------------------------------------------------------------ one JSON entry -> arrays
def _xyz(points, n: int) -> np.ndarray:
    """List of {x, y, z, ...} -> (n, 3) float32; an empty or missing list -> NaN (scripts/hfad_rep_to_npz.xyz)."""
    if not points:
        return np.full((n, 3), np.nan, dtype=np.float32)
    if len(points) < n:
        raise ValueError(f"expected at least {n} points, got {len(points)}")
    return np.array([[p["x"], p["y"], p["z"]] for p in points[:n]], dtype=np.float32)


def entry_arrays(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """One parsed JSON entry -> (lm (T, 75, 3) float32 with NaN = missing, vis (T, 33) float32 with NaN where the
    frame has no pose, t_ms (T,) float64, width, height). The reading of scripts/hfad_rep_to_npz.py, body and hands
    only (pose 0..32, left hand 33..53, right hand 54..74)."""
    frames = d["frames"]
    t = len(frames)
    lm = np.full((t, 75, 3), np.nan, dtype=np.float32)
    vis = np.full((t, 33), np.nan, dtype=np.float32)
    t_ms = np.zeros(t, dtype=np.float64)
    for i, fr in enumerate(frames):
        t_ms[i] = fr["timestamp_ms"]
        pose = fr.get("pose_landmarks") or []
        lm[i, 0:33] = _xyz(pose, 33)
        if pose:
            vis[i] = [p["visibility"] for p in pose[:33]]
        lm[i, 33:54] = _xyz(fr.get("left_hand_landmarks"), 21)
        lm[i, 54:75] = _xyz(fr.get("right_hand_landmarks"), 21)
    size = d["metadata"]["size"]
    return lm, vis, t_ms, int(size["width"]), int(size["height"])


def span_fps(t_ms: np.ndarray) -> float:
    """Frames a second over the whole span of the time stamps (scripts/hfad_rep_to_npz.py), rounded to 3 places as
    the clip index stores it; NaN when it cannot be said."""
    t = len(t_ms)
    span = float(t_ms[-1] - t_ms[0]) if t > 1 else 0.0
    return round(1000.0 * (t - 1) / span, 3) if span > 0 else float("nan")


def drop_frames(lm: np.ndarray, vis: np.ndarray, t_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Addendum 66, H.1 step 2.
    (a) A frame whose time stamp is not later than the last kept frame's is dropped.
    (b) Then, only in a clip faster than FAST_FPS frames a second (by the span of its time stamps): a frame whose 75
        points are exactly those of the frame kept before it (same numbers, same missing points) is dropped. A frame
        in which NO point was found is never a repeat: it stays, so a stretch without points keeps its length.
    The time stamps of the kept frames are unchanged. -> (lm, vis, t_ms, counts)."""
    t = len(lm)
    info = {"frames_file": int(t), "dropped_time": 0, "dropped_repeat": 0, "fps_file": span_fps(t_ms) if t else float("nan")}
    if t < 2:
        info["fps_kept"] = info["fps_file"]
        return lm, vis, t_ms, info
    keep = np.ones(t, bool)
    last = t_ms[0]
    for i in range(1, t):
        if t_ms[i] > last:
            last = t_ms[i]
        else:
            keep[i] = False
    info["dropped_time"] = int((~keep).sum())
    lm, vis, t_ms = lm[keep], vis[keep], t_ms[keep]
    fps = span_fps(t_ms)
    if len(lm) > 1 and np.isfinite(fps) and fps > FAST_FPS:
        a = lm.reshape(len(lm), -1)
        keep = np.ones(len(lm), bool)
        j = 0                                         # index of the last kept frame
        for i in range(1, len(lm)):
            if np.isfinite(a[i]).any() and np.array_equal(a[i], a[j], equal_nan=True):
                keep[i] = False
            else:
                j = i
        info["dropped_repeat"] = int((~keep).sum())
        lm, vis, t_ms = lm[keep], vis[keep], t_ms[keep]
    info["fps_kept"] = span_fps(t_ms) if len(t_ms) else float("nan")
    return lm, vis, t_ms, info


# ------------------------------------------------------------------ which clips a run may train on (no points read)
def gloss_of_b_key(key: str) -> str | None:
    """'<signer>/pk-hfad-1_<gloss>' of the stage-B pack -> gloss; None for another kind of key."""
    if "/" not in key:
        return None
    stem = key.split("/", 1)[1]
    return stem[len(FILE_PREFIX):] if stem.startswith(FILE_PREFIX) else None


def gloss_tokens(own: Iterable[dict]) -> dict[str, str]:
    """HFAD gloss -> output token, from the stage-X run's own HFAD word clips (x_data.own_word_clips rows with source
    'hfad': the clips of hfad_m1, person205 and person255 that D1_ALL may train on). Raises ValueError when two
    people's clips of a gloss have different tokens."""
    out: dict[str, str] = {}
    for r in own:
        if r["source"] != "hfad":
            continue
        g = gloss_of_b_key(r["key"])
        if g is None:
            continue
        if out.setdefault(g, r["token"]) != r["token"]:
            raise ValueError(f"HFAD gloss {g!r} has two tokens: {out[g]!r} and {r['token']!r}")
    return out


def people_list(text: str | None) -> tuple[str, ...] | None:
    """'person101,person151' -> ('person101', 'person151') (sorted, each once, each a person of the release);
    None or '' -> None (= every person that is not held out). Addendum 69."""
    if not text:
        return None
    ppl = tuple(sorted({p.strip() for p in text.split(",") if p.strip()}))
    bad = [p for p in ppl if p not in PERSONS]
    if bad or not ppl:
        raise ValueError(f"not persons of the release: {bad or text!r}")
    return ppl


def people_tag(people: Sequence[str]) -> str:
    """('person101', 'person151') -> 'p101-151' (for a run's name)."""
    return "p" + "-".join(p[len("person"):] for p in sorted(people))


def train_rows(h_keys: Sequence[str], gt: dict[str, str], held: Sequence[str], arm: str,
               people: Sequence[str] | None = None) -> list[dict]:
    """The clips of the new pack a run trains on, in pack order: gloss has a token (gloss_tokens), the person is not
    held out, and for arm 'front' the camera is the front one. With `people` (Addendum 69, the signer curve) only
    clips of those persons; naming a held-out person raises ValueError.
    -> [{'key', 'pack': 'h', 'source': 'hfad_rep', 'token', 'person', 'camera'}]"""
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r} not in {ARMS}")
    out = []
    hs = set(held)
    only = None if people is None else set(people)
    if only is not None and (only & hs or not only <= set(PERSONS)):
        raise ValueError(f"people {sorted(only)}: held out {sorted(only & hs)}, unknown {sorted(only - set(PERSONS))}")
    for k in h_keys:
        person, camera, gloss = split_key(str(k))
        if person in hs or gloss not in gt or (arm == FRONT and camera != FRONT):
            continue
        if only is not None and person not in only:
            continue
        out.append({"key": str(k), "pack": "h", "source": SRC_H, "token": gt[gloss], "person": person,
                    "camera": camera})
    return out


def forbidden(h_keys: Sequence[str], rows: Sequence[dict], held: Sequence[str]) -> dict[str, str]:
    """The new pack's guard: every clip that is not one of the run's training clips, with the reason."""
    keep = {r["key"] for r in rows}
    hs = set(held)
    why = {}
    for k in h_keys:
        k = str(k)
        if k in keep:
            continue
        person = split_key(k)[0]
        why[k] = f"held-out HFAD signer {person} (stage H)" if person in hs else "not a training clip of this stage-H run"
    bad = [r["key"] for r in rows if split_key(r["key"])[0] in hs]
    if bad:
        raise ValueError(f"{len(bad)} training clips are of a held-out person, e.g. {bad[0]}")
    return why


def run_name(arm: str, held: str, steps: int, people: Sequence[str] | None = None) -> str:
    if people:
        return f"H2_{arm}_{people_tag(people)}_{held}_{int(steps)}"
    return f"H1_{arm}_{held}_{int(steps)}"
