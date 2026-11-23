r"""Intake checks for ONE HFAD replication archive (docs/ml/hfad_rep_intake_runbook.md; plan docs/ml/HFAD_REP12_PLAN.md
§3, §9). Reads only; writes nothing; no model. numpy is not needed.

    role (before the download; from the archive NAME only):
        .venv\Scripts\python -I scripts\analysis\rep12_archive_check.py role --signer person2NN
    archive (after the download, before the conversion):
        .venv\Scripts\python -I scripts\analysis\rep12_archive_check.py archive --zip <archive.zip> --signer person2NN --angle front [--testzip]
    converted set (after scripts\hfad_rep_to_npz.py):
        .venv\Scripts\python -I scripts\analysis\rep12_archive_check.py converted --dir data\landmarks\hfad_rep\person2NN_front

Exit code 0 = every check passed, 1 = a check failed (printed as FAIL / HOLD), 2 = bad input.
The salt and the 0.40 threshold are the DRAFT plan's (§3); they must not change once committed.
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

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ROOT / "configs" / "test_pairs_100.csv"
SALT = "rumooz-hfad-rep12-roles-v1"          # HFAD_REP12_PLAN.md §3 (DRAFT; fixed once committed)
TEST_BELOW = 0.40                            # HFAD_REP12_PLAN.md §3, D2
N_SIGNS = 788                                # the HFAD dictionary (release notes: 788 * 12 * 4)
MODEL = "MediapipeHolisticLandmarker:1.2.3"  # person205's metadata (project log §33)
# = scripts/hfad_rep_to_npz.py NAME (only these entries are converted)
NAME = re.compile(r"^(pk-hfad-1_(.+)_(person\d+)_([a-z-]+))\.landmarks-mediapipe-v1m2p3-holistic\.json$")
HOLD = {"pose_rate": 0.90, "right_or_left_hand_rate": 0.25, "wrist_match": 0.90}   # plan §9 item 4


def role_u(code: str) -> float:
    return int(hashlib.sha256(f"{SALT}|{code}".encode()).hexdigest()[:13], 16) / 16 ** 13


def our_glosses() -> list[str]:
    with open(PAIRS, newline="", encoding="utf-8") as f:
        return [r["hfad_gloss"] for r in csv.DictReader(f) if r.get("hfad_gloss")]


def cmd_role(a) -> int:
    u = role_u(a.signer)
    print(json.dumps({"signer": a.signer, "u": round(u, 6), "role": "TEST" if u < TEST_BELOW else "TRAIN",
                      "salt": SALT, "threshold": TEST_BELOW}))
    return 0


def cmd_archive(a) -> int:
    z = Path(a.zip)
    if not z.is_file():
        print(f"no such archive {z}")
        return 2
    h, hn, carry = hashlib.sha256(), hashlib.sha256(), b""
    with open(z, "rb") as f:   # raw SHA-256, and the freeze convention (CRLF -> LF, rep_common.text_sha256), streamed
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            data = carry + block
            carry = b"\r" if data.endswith(b"\r") else b""
            hn.update((data[:-1] if carry else data).replace(b"\r\n", b"\n"))
    hn.update(carry)
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        bad_zip = zf.testzip() if a.testzip else None
        ok = [m for m in (NAME.match(n.rsplit("/", 1)[-1]) for n in names) if m]
        mine = [m for m in ok if m.group(3) == a.signer and m.group(4) == a.angle]
        glosses = {m.group(2) for m in mine}
        meta = {}
        if mine:   # one entry's metadata (the model string), read in full: one JSON of a few MB
            first = next(n for n in names if n.rsplit("/", 1)[-1] == mine[0].group(0))
            meta = json.loads(zf.read(first)).get("metadata", {})
    missing = [g for g in our_glosses() if g not in glosses]
    res = {"archive": z.name, "bytes": z.stat().st_size, "sha256_raw": h.hexdigest(),
           "sha256_freeze_convention": hn.hexdigest(), "entries": len(names),
           "entries_this_signer_angle": len(mine), "entries_other": len(names) - len(mine),
           "distinct_glosses": len(glosses), "our_words_missing": missing, "model": meta.get("model"),
           "frame_size": meta.get("size"), "testzip": ("not run" if not a.testzip else (bad_zip or "ok"))}
    print(json.dumps(res, indent=1))
    fails = []
    if len(mine) != N_SIGNS or len(names) != N_SIGNS:
        fails.append(f"FAIL expected exactly {N_SIGNS} entries for {a.signer}_{a.angle}, got {len(mine)} of {len(names)}")
    if missing:
        fails.append(f"HOLD {len(missing)} of our 100 words missing: {missing[:10]}")
    if res["model"] != MODEL:
        fails.append(f"HOLD model {res['model']!r}, person205 had {MODEL!r}")
    if a.testzip and bad_zip:
        fails.append(f"FAIL zip test: first bad entry {bad_zip}")
    for x in fails:
        print(x)
    return 1 if fails else 0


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

    res = {"dir": str(d), "clips": len(rows), "validate_ok": sum(r["validate"] == "ok" for r in rows),
           "our_words_converted": len(on100), "fps": sorted({r["fps"] for r in rows})[:5],
           "frame_size": sorted({f"{r['width']}x{r['height']}" for r in rows}),
           "median_all": {k: med(rows, k) for k in ("pose_rate", "left_hand_rate", "right_hand_rate", "face_rate",
                                                    "lhand_wrist_match", "rhand_wrist_match", "duration_s")},
           "median_our_100": {k: med(on100, k) for k in ("pose_rate", "left_hand_rate", "right_hand_rate",
                                                         "lhand_wrist_match", "rhand_wrist_match")}}
    print(json.dumps(res, indent=1))
    m = res["median_our_100"]
    fails = []
    if res["clips"] != N_SIGNS or res["validate_ok"] != N_SIGNS:
        fails.append(f"FAIL {res['validate_ok']} of {res['clips']} clips valid (expected {N_SIGNS} of {N_SIGNS})")
    if len(on100) != 100:
        fails.append(f"HOLD {len(on100)} of our 100 words converted")
    if on100:
        if m["pose_rate"] < HOLD["pose_rate"]:
            fails.append(f"HOLD median pose found {m['pose_rate']} < {HOLD['pose_rate']}")
        if max(m["left_hand_rate"], m["right_hand_rate"]) < HOLD["right_or_left_hand_rate"]:
            fails.append(f"HOLD signing hand found in a median of only {max(m['left_hand_rate'], m['right_hand_rate'])}")
        if min(m["lhand_wrist_match"], m["rhand_wrist_match"]) < HOLD["wrist_match"]:
            fails.append(f"HOLD left / right wrist match {m['lhand_wrist_match']} / {m['rhand_wrist_match']} "
                         f"< {HOLD['wrist_match']} (hands swapped?)")
    for x in fails:
        print(x)
    return 1 if fails else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("role", help="u and TEST / TRAIN from the person code alone")
    r.add_argument("--signer", required=True, help="person code exactly as in the archive name, e.g. person205")
    z = sub.add_parser("archive", help="checks on the downloaded zip (no conversion)")
    z.add_argument("--zip", required=True)
    z.add_argument("--signer", required=True)
    z.add_argument("--angle", required=True)
    z.add_argument("--testzip", action="store_true", help="also CRC-check every entry (decompresses about 2 GB)")
    c = sub.add_parser("converted", help="summary of the converted folder's manifest.csv")
    c.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    return {"role": cmd_role, "archive": cmd_archive, "converted": cmd_converted}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
