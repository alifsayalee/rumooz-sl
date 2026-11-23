r"""Intake checks for ONE HFAD replication archive (docs/ml/hfad_rep_intake_runbook.md; plan docs/ml/HFAD_REP12_PLAN.md
§3, §9). Reads only; writes nothing; no model, no torch.

    role (before the download; from the archive NAME only):
        .venv\Scripts\python -I scripts\analysis\rep12_archive_check.py role --signer person2NN
    archive (after the download, before the conversion):
        .venv\Scripts\python -I scripts\analysis\rep12_archive_check.py archive --zip <archive.zip> --signer person2NN --angle front [--testzip]
    converted set (after scripts\hfad_rep_to_npz.py):
        .venv\Scripts\python -I scripts\analysis\rep12_archive_check.py converted --dir data\landmarks\hfad_rep\person2NN_front

Exit code 0 = every check passed, 1 = a check failed (printed as FAIL / HOLD), 2 = bad input.
The salt and the 0.40 threshold are the plan's §3 rule (committed in eeb6f13); they must not change.

v2 (23 Nov 2026, plan v2 review L / M11): the model string is read from EVERY entry and 788 distinct glosses are
required; the hand check uses the SIGNING hand (the hand whose pose wrist travels more over our 100 words), not the
better-found of the two hands.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ROOT / "configs" / "test_pairs_100.csv"
SALT = "rumooz-hfad-rep12-roles-v1"          # HFAD_REP12_PLAN.md §3 (committed eeb6f13; never changes)
TEST_BELOW = 0.40                            # HFAD_REP12_PLAN.md §3
N_SIGNS = 788                                # the HFAD dictionary (release notes: 788 * 12 * 4)
MODEL = "MediapipeHolisticLandmarker:1.2.3"  # person205's metadata (project log §33)
# = scripts/hfad_rep_to_npz.py NAME (only these entries are converted)
NAME = re.compile(r"^(pk-hfad-1_(.+)_(person\d+)_([a-z-]+))\.landmarks-mediapipe-v1m2p3-holistic\.json$")
HEAD_BYTES = 4096                            # the metadata block opens each JSON (checked on person205)
HEAD_MODEL = re.compile(rb'"model"\s*:\s*"([^"]*)"')
HEAD_DESC = re.compile(rb'"description"\s*:\s*"([^"]*)"')
HOLD = {"pose_rate": 0.90, "signing_hand_rate": 0.25, "wrist_match": 0.90}   # plan §9 item 4 (numbers)
L_WRIST, R_WRIST = 15, 16                    # pose wrists in our (T, 543, 3) layout (pose block first)


def role_u(code: str) -> float:
    return int(hashlib.sha256(f"{SALT}|{code}".encode()).hexdigest()[:13], 16) / 16 ** 13


def our_glosses() -> list[str]:
    with open(PAIRS, newline="", encoding="utf-8") as f:
        return [r["hfad_gloss"] for r in csv.DictReader(f) if r.get("hfad_gloss")]


def cmd_role(a) -> int:
    u = role_u(a.signer)
    print(json.dumps({"signer": a.signer, "u": round(u, 6), "rule_role": "TEST" if u < TEST_BELOW else "TRAIN",
                      "salt": SALT, "threshold": TEST_BELOW,
                      "note": "rule role only: person205's group is always TEST, and identity groups / locked roles "
                              "can change it (plan §3)"}))
    return 0


def entry_meta(zf: zipfile.ZipFile, name: str) -> tuple[str | None, str | None]:
    """(model, description) of one entry: from its first bytes, else (rarely) the whole JSON."""
    with zf.open(name) as f:
        head = f.read(HEAD_BYTES)
    m, d = HEAD_MODEL.search(head), HEAD_DESC.search(head)
    if m and d:
        return m.group(1).decode("utf-8"), d.group(1).decode("utf-8")
    meta = json.loads(zf.read(name)).get("metadata", {})
    return meta.get("model"), meta.get("description")


def sha256_both(path: Path) -> tuple[str, str]:
    """Raw SHA-256 and the freeze convention (CRLF -> LF first, rep_common.text_sha256), streamed."""
    h, hn, carry = hashlib.sha256(), hashlib.sha256(), b""
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            data = carry + block
            carry = b"\r" if data.endswith(b"\r") else b""
            hn.update((data[:-1] if carry else data).replace(b"\r\n", b"\n"))
    hn.update(carry)
    return h.hexdigest(), hn.hexdigest()


def cmd_archive(a) -> int:
    z = Path(a.zip)
    if not z.is_file():
        print(f"no such archive {z}")
        return 2
    raw, conv = sha256_both(z)
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        bad_zip = zf.testzip() if a.testzip else None
        mine, other = [], []
        for n in names:
            m = NAME.match(n.rsplit("/", 1)[-1])
            (mine if m and m.group(3) == a.signer and m.group(4) == a.angle else other).append((n, m))
        models, bad_desc = {}, []
        for n, m in mine:                     # every entry, not one
            model, desc = entry_meta(zf, n)
            models[model] = models.get(model, 0) + 1
            if desc != m.group(1):
                bad_desc.append(n)
    glosses = [m.group(2) for _, m in mine]
    distinct = set(glosses)
    missing = [g for g in our_glosses() if g not in distinct]
    res = {"archive": z.name, "bytes": z.stat().st_size, "sha256_raw": raw, "sha256_freeze_convention": conv,
           "entries": len(names), "entries_this_signer_angle": len(mine), "entries_other": len(other),
           "distinct_glosses": len(distinct), "repeated_glosses": sorted({g for g in glosses if glosses.count(g) > 1})[:10],
           "our_words_missing": missing, "models": models, "description_mismatch": bad_desc[:10],
           "testzip": ("not run" if not a.testzip else (bad_zip or "ok"))}
    print(json.dumps(res, indent=1))
    fails = []
    if len(names) != N_SIGNS or len(mine) != N_SIGNS:
        fails.append(f"FAIL expected exactly {N_SIGNS} entries, all {a.signer}_{a.angle}; got {len(mine)} of {len(names)}")
    if len(distinct) != N_SIGNS:
        fails.append(f"FAIL {len(distinct)} distinct glosses, expected {N_SIGNS}")
    if missing:
        fails.append(f"FAIL {len(missing)} of our 100 words missing: {missing[:10]}")
    if set(models) != {MODEL}:
        fails.append(f"FAIL model strings {models}, expected {MODEL!r} in every entry")
    if bad_desc:
        fails.append(f"FAIL {len(bad_desc)} entries whose metadata description is not their file stem")
    if a.testzip and bad_zip:
        fails.append(f"FAIL zip test: first bad entry {bad_zip}")
    for x in fails:
        print(x)
    return 1 if fails else 0


def wrist_travel(npz: Path) -> tuple[float, float]:
    """Total frame-to-frame travel of the left / right pose wrist on the pixel grid, in shoulder widths."""
    with np.load(npz, allow_pickle=False) as z:
        lm = z["lm"].astype(np.float64)
        meta = json.loads(str(z["meta"]))
    p = lm[:, :, :2] * np.array([meta["width"], meta["height"]], dtype=np.float64)
    sw = np.nanmedian(np.linalg.norm(p[:, 11] - p[:, 12], axis=1))
    out = []
    for w in (L_WRIST, R_WRIST):
        step = np.linalg.norm(np.diff(p[:, w] / sw, axis=0), axis=1)
        out.append(float(np.nansum(step)))
    return out[0], out[1]


def signing_hand(d: Path, rows: list[dict]) -> tuple[str, float]:
    """'right' or 'left' (more pose-wrist travel summed over the given clips) and the left share of the travel."""
    lt = rt = 0.0
    for r in rows:
        a, b = wrist_travel(d / r["file"])
        lt, rt = lt + a, rt + b
    share = lt / (lt + rt) if lt + rt > 0 else float("nan")
    return ("left" if share > 0.5 else "right"), share


def cmd_converted(a) -> int:
    d = Path(a.dir)
    man = d / "manifest.csv"
    if not man.is_file():
        print(f"no manifest.csv in {d}")
        return 2
    with open(man, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ours = set(our_glosses())
    on100 = [r for r in rows if r["gloss"] in ours]

    def med(rs, k):
        return round(statistics.median(float(r[k]) for r in rs), 3) if rs else None

    hand, left_share = signing_hand(d, on100) if on100 else ("", float("nan"))
    res = {"dir": str(d), "clips": len(rows), "validate_ok": sum(r["validate"] == "ok" for r in rows),
           "our_words_converted": len(on100), "fps": sorted({r["fps"] for r in rows})[:5],
           "frame_size": sorted({f"{r['width']}x{r['height']}" for r in rows}),
           "median_all": {k: med(rows, k) for k in ("pose_rate", "left_hand_rate", "right_hand_rate", "face_rate",
                                                    "lhand_wrist_match", "rhand_wrist_match", "duration_s")},
           "median_our_100": {k: med(on100, k) for k in ("pose_rate", "left_hand_rate", "right_hand_rate",
                                                         "lhand_wrist_match", "rhand_wrist_match")},
           "signing_hand": hand, "left_share_of_wrist_travel_our_100": round(left_share, 4)}
    m = res["median_our_100"]
    if on100:
        res["signing_hand_rate_our_100"] = m[f"{hand}_hand_rate"]
    print(json.dumps(res, indent=1))
    fails = []
    if res["clips"] != N_SIGNS or res["validate_ok"] != N_SIGNS:
        fails.append(f"FAIL {res['validate_ok']} of {res['clips']} clips valid (expected {N_SIGNS} of {N_SIGNS})")
    if len(on100) != 100:
        fails.append(f"FAIL {len(on100)} of our 100 words converted")
    if on100:
        if m["pose_rate"] < HOLD["pose_rate"]:
            fails.append(f"FAIL median pose found {m['pose_rate']} < {HOLD['pose_rate']}")
        if res["signing_hand_rate_our_100"] < HOLD["signing_hand_rate"]:
            fails.append(f"FAIL signing ({hand}) hand found in a median of {res['signing_hand_rate_our_100']} of "
                         f"frames < {HOLD['signing_hand_rate']}")
        if min(m["lhand_wrist_match"], m["rhand_wrist_match"]) < HOLD["wrist_match"]:
            fails.append(f"FAIL left / right wrist match {m['lhand_wrist_match']} / {m['rhand_wrist_match']} "
                         f"< {HOLD['wrist_match']} (hands swapped?)")
    for x in fails:
        print(x)
    return 1 if fails else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("role", help="u and the rule's TEST / TRAIN from the person code alone")
    r.add_argument("--signer", required=True, help="person code exactly as in the archive name, e.g. person205")
    z = sub.add_parser("archive", help="checks on the downloaded zip (no conversion)")
    z.add_argument("--zip", required=True)
    z.add_argument("--signer", required=True)
    z.add_argument("--angle", required=True)
    z.add_argument("--testzip", action="store_true", help="also CRC-check every entry (decompresses about 2 GB)")
    c = sub.add_parser("converted", help="summary of the converted folder (manifest.csv + pose wrists of our 100 words)")
    c.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    return {"role": cmd_role, "archive": cmd_archive, "converted": cmd_converted}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
