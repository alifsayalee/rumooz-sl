"""Stage P (PSL_SENTENCE_PLAN.md, Addendum 23): American (GISLR) and Indian (INCLUDE) single signs as a first step
(`P0_pre`) before the PSL run `P1_ALL_seed0_2N`. Pure numpy / python (no torch); the example maker imports the
stage-K composer lazily, so the GISLR preparation on a Kaggle CPU kernel needs only numpy and pyarrow.

Readers (one clip -> the 75 points pose 33 | left hand 21 | right hand 21, x and y in image-normalised
coordinates, NaN = missing; the pack then keeps the 49 points the model uses, b_packing.resample_raw_25):
  include_points   an OpenHands INCLUDE pose pickle, read ONLY with dataset.load_openhands_pickle (the safe
                   loader). The pickles store x * 1080 and y * 1920 (x times the frame HEIGHT, y times the WIDTH,
                   vid_shape (1080, 1920); note in rumooz_ml/dataset.py and scripts/include_prep.py): a point whose
                   x and y are both 0 is missing; x / 1080, y / 1920 -> image-normalised; frame 1920 x 1080, 25
                   frames a second (as the October preparation). No visibility is read (the safe loader returns
                   the key points only), so the pose visibility test of the missing rule is skipped for INCLUDE.
                   Hand blocks: index 33..53 is the hand MediaPipe calls left (its wrist lies at the pose's left
                   wrist, index 15), 54..74 the right one; checked in tests/test_psl_sent_p_core.py.
  gislr_points     a GISLR parquet (columns frame, type, landmark_index, x, y, z; missing = NaN), mapped by type +
                   landmark_index with asl_data.gislr_to_lm (face rows dropped on read); frame numbers -> time
                   stamps at 30 a second (asl_data.GISLR_FPS, an assumption of October), frame 480 x 640 portrait
                   (asl_data.GISLR_FRAME, measured in October). Not mirrored: the clip is stored as recorded (the
                   October per-signer handedness step is NOT part of Addendum 23; the composer mirrors 1 in 4 as
                   for every source).

Outputs (`configs/psl_sent/p_outputs.json`, written once by scripts/psl_sent/p_pack_include.py and then frozen):
  tokens = sorted 'asl:<sign>' (the 250 signs of GISLR train.csv) followed by sorted 'isl:<name>' (every INCLUDE
  sign that has a clip; name = the sign's folder without its number, lower case). INCLUDE's CSVs name 263 signs,
  but 'Second (Number)' has no pose file (its 8 rows are skipped as OpenHands and include_prep.py do), so INCLUDE
  gives 262 signs and the list holds 250 + 262 = 512 outputs (Addendum 23 says 513).
Held out of P0_pre (never read by training; read only for its pre-check):
  - every clip of the N_HELD_OUT (3) GISLR participants with the FEWEST clips in train.csv (ties: the lower id);
  - every INCLUDE clip of its own test list (test_include.csv), flag 'official_test' in the pack.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .b_data import BGuard, ForbiddenClipError, pack_columns
from .pack import PointsPack, prepare

SRC_ASL, SRC_ISL = "gislr", "include"
ASL_PREFIX, ISL_PREFIX = "asl:", "isl:"
OUTPUTS = "configs/psl_sent/p_outputs.json"
PACK_DIR = "kaggle_upload/psl_sent_p"
INCLUDE_DIR = "data/external/openhands_poses/INCLUDE"
INCLUDE_PACK = f"{PACK_DIR}/psl_sent_p_include_v1.npz"
GISLR_PACK_NAME = "psl_sent_p_gislr_v1.npz"
GISLR_TRAIN_CSV_LOCAL = "data/external/asl_signs/mirror_meta/asl-signs/train.csv"
GISLR_SAMPLE_DIR = "data/external/asl_signs/sample/asl-signs"
INCLUDE_FPS = 25.0
INCLUDE_FRAME = (1920, 1080)              # width, height
INCLUDE_STORED_SCALE = (1080.0, 1920.0)   # stored x = x * 1080, stored y = y * 1920
GISLR_FPS = 30.0                          # = asl_data.GISLR_FPS
GISLR_FRAME = (480, 640)                  # = asl_data.GISLR_FRAME (width, height)
N_HELD_OUT = 3
FLAG_WHOLE, FLAG_TRAIN, FLAG_TEST = "whole_clip", "official_train", "official_test"
SKIP_FOLDER = "Second (Number)"           # rows skipped as OpenHands / scripts/include_prep.py skip them
N_ASL, N_ISL = 250, 262
N_OUTPUTS = N_ASL + N_ISL


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ names
def include_name(folder: str) -> str:
    """'84. small little' -> 'small little'; 'Ex. Monsoon' -> 'ex. monsoon' (only a leading number is removed)."""
    s = re.sub(r"^\s*\d+\s*\.\s*", "", folder).strip()
    return re.sub(r"\s+", " ", s).lower()


def asl_token(sign: str) -> str:
    return ASL_PREFIX + sign


def isl_token(name: str) -> str:
    return ISL_PREFIX + name


def make_outputs(asl_signs: Iterable[str], isl_names: Iterable[str]) -> list[str]:
    return [asl_token(s) for s in sorted(set(asl_signs))] + [isl_token(n) for n in sorted(set(isl_names))]


def check_outputs(tokens: Sequence[str], n_asl: int = N_ASL, n_isl: int = N_ISL) -> list[str]:
    bad = []
    asl = [t for t in tokens if t.startswith(ASL_PREFIX)]
    isl = [t for t in tokens if t.startswith(ISL_PREFIX)]
    if len(set(tokens)) != len(tokens):
        bad.append("an output is listed twice")
    if len(asl) + len(isl) != len(tokens):
        bad.append("an output has neither the asl: nor the isl: prefix")
    if list(tokens) != sorted(asl) + sorted(isl):
        bad.append("the order is not: sorted asl: outputs, then sorted isl: outputs")
    if len(asl) != n_asl or len(isl) != n_isl:
        bad.append(f"{len(asl)} asl / {len(isl)} isl outputs, expected {n_asl} / {n_isl}")
    return bad


def read_outputs(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def outputs_text(d: dict) -> str:
    return json.dumps(d, indent=1, ensure_ascii=False) + "\n"


# ------------------------------------------------------------------ held-out GISLR participants
def read_gislr_train_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{"path": r["path"], "participant_id": str(r["participant_id"]), "sequence_id": str(r["sequence_id"]),
                 "sign": r["sign"]} for r in csv.DictReader(f)]


def held_out_participants(counts: dict[str, int], k: int = N_HELD_OUT) -> list[str]:
    """The k participants with the fewest clips; a tie goes to the lower id (numeric when the id is a number)."""
    def idkey(p):
        return (0, int(p), p) if str(p).isdigit() else (1, 0, str(p))
    return sorted(counts, key=lambda p: (counts[p], idkey(p)))[:k]


def make_outputs_config(gislr_train_csv: str | Path, include_dir: str | Path) -> dict:
    """The frozen outputs file of stage P (see the module text)."""
    rows = read_gislr_train_csv(gislr_train_csv)
    counts = dict(sorted(Counter(r["participant_id"] for r in rows).items()))
    inc, skipped = read_include_split(include_dir)
    names = sorted({r["name"] for r in inc})
    tokens = make_outputs({r["sign"] for r in rows}, names)
    held = held_out_participants(counts)
    d = Path(include_dir) / "Train_Test_Split"
    return {"version": 1, "plan": "docs/ml/PSL_SENTENCE_PLAN.md, Addendum 23", "made_by": "rumooz_ml/psl_sent/p_data.py",
            "n_outputs": len(tokens), "n_asl": sum(t.startswith(ASL_PREFIX) for t in tokens),
            "n_isl": sum(t.startswith(ISL_PREFIX) for t in tokens), "tokens": tokens,
            "order": "sorted asl:<GISLR sign>, then sorted isl:<INCLUDE folder name without its number, lower case>",
            "gislr_clips": len(rows), "gislr_participant_clips": counts,
            "gislr_held_out_rule": f"the {N_HELD_OUT} participants with the fewest clips in train.csv (tie: lower id)",
            "gislr_held_out_participants": held,
            "gislr_held_out_clips": int(sum(counts[p] for p in held)),
            "include_held_out_rule": "every clip of test_include.csv (pack flag official_test)",
            "include_clips": len(inc), "include_test_clips": sum(r["split"] == 1 for r in inc),
            "include_skipped_rows": skipped,
            "sources": {"gislr_train_csv_sha256": sha256_bytes(Path(gislr_train_csv).read_bytes()),
                        "train_include_csv_sha256": sha256_bytes((d / "train_include.csv").read_bytes()),
                        "test_include_csv_sha256": sha256_bytes((d / "test_include.csv").read_bytes())}}


# ------------------------------------------------------------------ INCLUDE
def read_include_split(include_dir: str | Path) -> tuple[list[dict], dict]:
    """train_include.csv (split 0) then test_include.csv (split 1), rows in file order; the 'Second (Number)' rows
    are skipped (no pose file). -> (rows, skipped per file). A row: pkl (Path), file_path, word, folder, name,
    category, split."""
    root = Path(include_dir)
    out, skipped = [], {}
    for flag, name in ((0, "train_include.csv"), (1, "test_include.csv")):
        skipped[name] = 0
        with open(root / "Train_Test_Split" / name, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fp = r["FilePath"].replace("\\", "/")
                parts = fp.split("/")
                if f"/{SKIP_FOLDER}/" in "/" + fp:
                    skipped[name] += 1
                    continue
                out.append({"pkl": (root / "Pose_Signs" / fp).with_suffix(".pkl"), "file_path": fp, "word": r["Word"],
                            "folder": parts[1], "name": include_name(parts[1]), "category": parts[0], "split": flag})
    return out, skipped


def include_key(file_path: str) -> str:
    return "include/" + str(Path(file_path).with_suffix("").as_posix())


def include_points(pkl: str | Path) -> np.ndarray:
    """INCLUDE pickle -> (T, 75, 2) float32 image-normalised x, y; NaN = missing (stored x = y = 0)."""
    from rumooz_ml.dataset import load_openhands_pickle
    kps = load_openhands_pickle(pkl)
    xy = np.array(kps[..., :2], dtype=np.float32)
    miss = (xy == 0).all(-1)
    xy[..., 0] /= INCLUDE_STORED_SCALE[0]
    xy[..., 1] /= INCLUDE_STORED_SCALE[1]
    xy[miss] = np.nan
    return xy


# ------------------------------------------------------------------ GISLR
GISLR_COLS = ["frame", "type", "landmark_index", "x", "y", "z"]


def gislr_points_from_bytes(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """GISLR parquet bytes -> ((T, 75, 2) float32 image-normalised x, y with NaN = missing, t_ms (T,))."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rumooz_ml.asl_data import frames_to_ms, gislr_to_lm
    t = pq.read_table(pa.BufferReader(data), columns=GISLR_COLS)
    c = {k: t.column(k).to_numpy(zero_copy_only=False) for k in GISLR_COLS}
    keep = c["type"] != "face"
    lm, frames = gislr_to_lm(*(c[k][keep] for k in GISLR_COLS))
    return np.ascontiguousarray(lm[:, :75, :2], dtype=np.float32), frames_to_ms(frames, GISLR_FPS)


def gislr_points(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    return gislr_points_from_bytes(Path(path).read_bytes())


def gislr_key(participant: str, sequence: str) -> str:
    return f"gislr/{participant}/{sequence}"


def hand_frames(xy75: np.ndarray) -> tuple[int, int]:
    """Frames with the left / right hand block found (all 21 points finite)."""
    if len(xy75) == 0:
        return 0, 0
    return (int(np.isfinite(xy75[:, 33:54]).all(axis=(1, 2)).sum()),
            int(np.isfinite(xy75[:, 54:75]).all(axis=(1, 2)).sum()))


# ------------------------------------------------------------------ packs -> rows, held-out clips
def pack_rows(paths: Sequence[str | Path]) -> list[dict]:
    """Per-clip rows of one or more stage-P packs (small columns only). Raises ValueError when a key occurs twice."""
    rows, seen = [], set()
    for i, p in enumerate(paths):
        cols = pack_columns(p)
        for k, s, sg, lem, fl in zip(cols["key"], cols["source"], cols["signer"], cols["lemma"], cols["flags"]):
            k = str(k)
            if k in seen:
                raise ValueError(f"clip {k} is in two packs")
            seen.add(k)
            rows.append({"key": k, "source": str(s), "signer": str(sg), "token": str(lem),
                         "flags": [f for f in str(fl).split(";") if f], "pack": i})
    return rows


def held_out(rows: Iterable[dict], participants: Iterable[str]) -> dict[str, str]:
    """key -> why, for every clip that P0_pre must not train on."""
    parts = set(participants)
    why = {}
    for r in rows:
        if r["source"] == SRC_ISL and FLAG_TEST in r["flags"]:
            why[r["key"]] = "INCLUDE official test list"
        elif r["source"] == SRC_ASL and r["signer"] in parts:
            why[r["key"]] = f"held-out GISLR participant {r['signer']}"
        elif r["source"] not in (SRC_ASL, SRC_ISL):
            why[r["key"]] = f"not a stage-P source ({r['source']})"
    return why


def check_rows(rows: list[dict], tokens: Sequence[str]) -> list[str]:
    tok = set(tokens)
    bad = []
    out = [r["key"] for r in rows if r["token"] not in tok]
    if out:
        bad.append(f"{len(out)} clips with a sign outside the outputs, e.g. {out[:3]}")
    src = sorted({r["source"] for r in rows} - {SRC_ASL, SRC_ISL})
    if src:
        bad.append(f"sources other than gislr / include: {src}")
    for r in rows:
        if r["source"] == SRC_ISL and (FLAG_TEST in r["flags"]) == (FLAG_TRAIN in r["flags"]):
            bad.append(f"INCLUDE clip {r['key']} is not exactly one of official_train / official_test")
            break
    return bad


def load_training_clips(paths: Sequence[str | Path], rows: list[dict], why: dict[str, str],
                        log_every: int = 10000) -> tuple[dict[str, list], dict]:
    """Every clip NOT in `why`, read through a guarded pack (raises ForbiddenClipError for a held-out key) and
    prepared (pack.prepare: missing rule, picture units, shoulder frame, 25 a second). -> (token -> clips, counts)."""
    by_tok: dict[str, list] = {}
    n = {SRC_ASL: 0, SRC_ISL: 0}
    for i, p in enumerate(paths):
        pk = PointsPack(p, guard=BGuard(set(why), why))
        for r in rows:
            if r["pack"] != i or r["key"] in why:
                continue
            c = prepare(pk.raw(r["key"]))
            if c.key in why:
                raise ForbiddenClipError(f"held-out clip {c.key} reached training")
            by_tok.setdefault(r["token"], []).append(c)
            n[r["source"]] += 1
            if log_every and sum(n.values()) % log_every == 0:
                print(f"  prepared {sum(n.values())} training clips", flush=True)
        del pk
    return by_tok, {"training_clips": n, "training_signs": len(by_tok)}


def make_pre_composer(clips_by_token: dict[str, list], tokens: Sequence[str], max_len: int, seed: int,
                      forbidden: Iterable[str]):
    """The example maker of P0_pre: k_data.KComposer (a sign drawn evenly over the signs with training clips,
    then one of its training clips evenly; the WHOLE clip; arm D1's variation of the kind `single`). Raises
    ForbiddenClipError if a held-out clip is among the clips."""
    from .k_data import KComposer
    return KComposer(clips_by_token, tokens, max_len, seed, forbidden_keys=forbidden)


def pre_check_items(paths: Sequence[str | Path], rows: list[dict], why: dict[str, str]) -> list[dict]:
    """The held-out clips (unguarded packs; after training only): [{'key', 'source', 'signer', 'ref', 'clip'}]."""
    items = []
    for i, p in enumerate(paths):
        sel = [r for r in rows if r["pack"] == i and r["key"] in why and r["source"] in (SRC_ASL, SRC_ISL)]
        if not sel:
            continue
        pk = PointsPack(p)
        for r in sel:
            items.append({"key": r["key"], "source": r["source"], "signer": r["signer"], "ref": r["token"],
                          "clip": prepare(pk.raw(r["key"]))})
        del pk
    return items
