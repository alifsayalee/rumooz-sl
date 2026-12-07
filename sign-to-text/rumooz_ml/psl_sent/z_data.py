"""Stage Z (PSL_SENTENCE_PLAN.md, Addendum 63): a starting model trained on ASL Citizen, pure functions.

ASL Citizen (Microsoft Research licence: research use only, no sharing; Ali's OK of 7 Dec 2026): 83,399 videos of
2,731 ASL signs by 52 signers, with official train / validation / test lists that share no signer. Its points
(the team's common extractor, on Kaggle) become one pack in the format of every pack of this model. NOTHING of
ASL Citizen is in git: the split files, the outputs file made from them and the pack live under data/raw/ (git-
ignored) and in private Kaggle storage of the account `alifsayali` only.

Outputs (CTC, index 0 = blank):
  arm a   the 2,731 ASL Citizen signs, 'aslc:<Gloss as in the split files>', sorted
  arm b   arm a's outputs followed by the 512 outputs of stage P (configs/psl_sent/p_outputs.json, its order)
Held out (never trained on; read only after training): ASL Citizen's official TEST list (11 signers); for arm b
also stage P's held-out clips (3 GISLR participants, INCLUDE's test list).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

from .b_data import BGuard, ForbiddenClipError, pack_columns
from .p_data import SRC_ASL, SRC_ISL
from .p_data import held_out as p_held_out
from .pack import PointsPack, prepare

SRC_ASLC = "aslc"
SPLITS = ("train", "val", "test")
FLAG = {s: f"official_{s}" for s in SPLITS}
FLAG_WHOLE = "whole_clip"
N_VIDEOS, N_SIGNS, N_SIGNERS = 83399, 2731, 52
N_SPLIT = {"train": 40154, "val": 10304, "test": 32941}
DATA_DIR = "data/raw/asl_citizen"                    # git-ignored
SPLIT_DIR = f"{DATA_DIR}/splits"
OUTPUTS = f"{DATA_DIR}/z_outputs.json"
PACK_NAME = "psl_sent_z_aslc_v1.npz"
ARMS = ("a", "b")
ASLC_FPS_NOTE = "per clip, from the video (about 30); resampled to 25 by b_packing.resample_raw_25"


def aslc_token(gloss: str) -> str:
    return f"{SRC_ASLC}:{gloss.strip()}"


def aslc_key(participant: str, video: str) -> str:
    return f"{SRC_ASLC}/{participant.strip()}/{Path(video.strip()).stem}"


def read_splits(split_dir: str | Path) -> list[dict]:
    """Every row of train.csv, val.csv, test.csv: {'participant', 'video', 'gloss', 'code', 'split'}."""
    rows = []
    for s in SPLITS:
        with open(Path(split_dir) / f"{s}.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows.append({"participant": r["Participant ID"].strip(), "video": r["Video file"].strip(),
                             "gloss": r["Gloss"].strip(), "code": r.get("ASL-LEX Code", "").strip(), "split": s})
    return rows


def check_splits(rows: list[dict]) -> list[str]:
    bad = []
    vids = [r["video"] for r in rows]
    if len(vids) != N_VIDEOS or len(set(vids)) != len(vids):
        bad.append(f"{len(vids)} rows, {len(set(vids))} different videos; expected {N_VIDEOS} different")
    for s in SPLITS:
        n = sum(r["split"] == s for r in rows)
        if n != N_SPLIT[s]:
            bad.append(f"{s}: {n} rows, expected {N_SPLIT[s]}")
    if len({r["gloss"] for r in rows}) != N_SIGNS:
        bad.append(f"{len({r['gloss'] for r in rows})} glosses, expected {N_SIGNS}")
    who = {s: {r["participant"] for r in rows if r["split"] == s} for s in SPLITS}
    if len(set().union(*who.values())) != N_SIGNERS:
        bad.append(f"{len(set().union(*who.values()))} signers, expected {N_SIGNERS}")
    for a in SPLITS:
        for b in SPLITS:
            if a < b and who[a] & who[b]:
                bad.append(f"signers in both {a} and {b}: {sorted(who[a] & who[b])[:3]}")
    if len({aslc_key(r["participant"], r["video"]) for r in rows}) != len(rows):
        bad.append("two rows give the same clip key")
    return bad


def make_outputs_config(split_dir: str | Path, p_outputs: str | Path) -> dict:
    rows = read_splits(split_dir)
    bad = check_splits(rows)
    if bad:
        raise ValueError("; ".join(bad))
    p = json.loads(Path(p_outputs).read_text(encoding="utf-8"))
    aslc = sorted({aslc_token(r["gloss"]) for r in rows})
    per = {}
    for r in rows:
        per[r["gloss"]] = per.get(r["gloss"], 0) + 1
    return {"stage": "Z", "aslc_tokens": aslc, "n_aslc": len(aslc), "p_tokens": list(p["tokens"]),
            "n_p": len(p["tokens"]), "gislr_held_out_participants": list(p["gislr_held_out_participants"]),
            "signers": {s: sorted({r["participant"] for r in rows if r["split"] == s}) for s in SPLITS},
            "clips": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
            "clips_per_sign": {"min": min(per.values()), "max": max(per.values())},
            "arms": {"a": "aslc_tokens", "b": "aslc_tokens followed by p_tokens"}}


def tokens_of(cfg: dict, arm: str) -> list[str]:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    t = list(cfg["aslc_tokens"]) + (list(cfg["p_tokens"]) if arm == "b" else [])
    if len(set(t)) != len(t):
        raise ValueError("an output occurs twice")
    return t


def pack_rows(paths: Sequence[str | Path]) -> list[dict]:
    """Per-clip rows of the packs (small columns only); a key in two packs raises."""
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


def check_rows(rows: list[dict], tokens: Sequence[str], arm: str) -> list[str]:
    tok = set(tokens)
    bad = []
    allowed = {SRC_ASLC} | ({SRC_ASL, SRC_ISL} if arm == "b" else set())
    src = sorted({r["source"] for r in rows} - allowed)
    if src:
        bad.append(f"sources this arm does not use: {src}")
    out = [r["key"] for r in rows if r["token"] not in tok]
    if out:
        bad.append(f"{len(out)} clips with a sign outside the outputs, e.g. {out[:3]}")
    for r in rows:
        if r["source"] == SRC_ASLC and sum(FLAG[s] in r["flags"] for s in SPLITS) != 1:
            bad.append(f"ASL Citizen clip {r['key']} is not in exactly one official list")
            break
    return bad


def held_out(rows: Iterable[dict], gislr_participants: Iterable[str]) -> dict[str, str]:
    """key -> why, for every clip a stage-Z starting model must not train on."""
    rows = list(rows)
    why = {r["key"]: "ASL Citizen official test list" for r in rows
           if r["source"] == SRC_ASLC and FLAG["test"] in r["flags"]}
    why.update(p_held_out([r for r in rows if r["source"] in (SRC_ASL, SRC_ISL)], gislr_participants))
    for r in rows:
        if r["source"] not in (SRC_ASLC, SRC_ASL, SRC_ISL):
            why[r["key"]] = f"not a stage-Z source ({r['source']})"
    return why


def load_training_clips(paths: Sequence[str | Path], rows: list[dict], why: dict[str, str],
                        log_every: int = 10000) -> tuple[dict[str, list], dict]:
    """Every clip NOT in `why`, read through a guarded pack and prepared. -> (token -> clips, counts)."""
    by_tok: dict[str, list] = {}
    n: dict[str, int] = {}
    for i, p in enumerate(paths):
        pk = PointsPack(p, guard=BGuard(set(why), why))
        for r in rows:
            if r["pack"] != i or r["key"] in why:
                continue
            c = prepare(pk.raw(r["key"]))
            if c.key in why:
                raise ForbiddenClipError(f"held-out clip {c.key} reached training")
            by_tok.setdefault(r["token"], []).append(c)
            n[r["source"]] = n.get(r["source"], 0) + 1
            if log_every and sum(n.values()) % log_every == 0:
                print(f"  prepared {sum(n.values())} training clips", flush=True)
        del pk
    return by_tok, {"training_clips": n, "training_signs": len(by_tok),
                    "training_signers_aslc": len({r["signer"] for r in rows
                                                  if r["source"] == SRC_ASLC and r["key"] not in why})}


def check_items(paths: Sequence[str | Path], rows: list[dict], why: dict[str, str], limit: int = 0):
    """The held-out clips, one at a time (unguarded packs; after training only): yields
    {'key', 'source', 'signer', 'ref', 'clip'}. limit > 0: only the first `limit` of each source (a rehearsal)."""
    for i, p in enumerate(paths):
        sel = [r for r in rows if r["pack"] == i and r["key"] in why and r["source"] in (SRC_ASLC, SRC_ASL, SRC_ISL)]
        if limit:
            keep, seen = [], {}
            for r in sel:
                seen[r["source"]] = seen.get(r["source"], 0) + 1
                if seen[r["source"]] <= limit:
                    keep.append(r)
            sel = keep
        if not sel:
            continue
        pk = PointsPack(p)
        for r in sel:
            yield {"key": r["key"], "source": r["source"], "signer": r["signer"], "ref": r["token"],
                   "clip": prepare(pk.raw(r["key"]))}
        del pk
