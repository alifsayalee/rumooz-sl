r"""Shared paths and small helpers for the per-signer intake of the HFAD replication signers (plan
docs/ml/HFAD_REP12_PLAN.md, runbook docs/ml/hfad_rep_intake_runbook.md steps 7-9). No model, no torch.

One signer = one person code and one camera angle, for example person255 / front. Every intake script takes
`--signer` and `--angle` and writes ONLY to:
  results/analysis_hfad_rep12/<person>_<angle>/   small text / CSV / JSON results
  data/qc/hfad_rep12/<person>_<angle>/            pictures (PNG files there are git-ignored: never commit them)
and, for the TRAIN cut (runbook step 9), configs/rep12_select_<person>_<angle>.csv.
None of these paths is one that the person205 scripts wrote.

This file holds only what the intake needs. The arms, test sets and decision constants of the plan belong to the
later builder (runbook table "What must be generalised") and are NOT here.
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANDMARKS = ROOT / "data" / "landmarks"
REP_ROOT = LANDMARKS / "hfad_rep"                     # converted replication signers: hfad_rep/<person>_<angle>/
TASKS = LANDMARKS / "tasks"                           # our videos re-extracted with the Tasks model
RESULTS = ROOT / "results" / "analysis_hfad_rep12"
QC = ROOT / "data" / "qc" / "hfad_rep12"
ROLES_CSV = ROOT / "configs" / "rep12_roles.csv"
PAIRS_CSV = ROOT / "configs" / "test_pairs_100.csv"
TAKES_CSV = ROOT / "configs" / "st_dup_takes.csv"     # dictionary take 1 frame ranges (legacy points)

# plan §3: the role rule (salt and threshold written in the plan before any new archive was seen)
ROLE_SALT = "rumooz-hfad-rep12-roles-v1|"
TEST_SHARE = 0.40
EXPECTED_CLIPS = 788                                   # plan §9 item 1
SAME_SIGN_VALUES = ("same", "variant", "different")    # plan §9 item 7
FLAG_FIELDS = ["word_id", "english_label", "auto_distance", "auto_rank", "flag", "reviewed_by_eye", "note"]

# person205's frozen outputs, used READ-ONLY by the self-tests
P205_TASKS_VERDICTS = ROOT / "results" / "analysis_hfad_rep" / "identity" / "tasks_identity_verdicts.csv"
P205_REVIEW_DISTANCES = ROOT / "results" / "analysis_hfad_rep" / "identity" / "review_distances.csv"
P205_SELECT = ROOT / "configs" / "rep_select.csv"

# paths written by the frozen person205 scripts: the intake scripts refuse to write under them
FROZEN_PREFIXES = (ROOT / "results" / "analysis_hfad_rep", ROOT / "data" / "qc" / "hfad_rep")
FROZEN_FILES = (ROOT / "configs" / "rep_select.csv",)

_CODE = re.compile(r"^person\d+$")
_ANGLE = re.compile(r"^[a-z]+$")


def check_signer(person: str, angle: str) -> None:
    """Refuse a person code that is not 'person' + digits, or an angle that is not plain lower-case letters."""
    if not _CODE.match(person or ""):
        raise SystemExit(f"bad person code {person!r}: must be 'person' followed by digits (runbook step 1)")
    if not _ANGLE.match(angle or ""):
        raise SystemExit(f"bad angle {angle!r}: lower-case letters only, for example 'front'")


def tag(person: str, angle: str) -> str:
    check_signer(person, angle)
    return f"{person}_{angle}"


def signer_dir(person: str, angle: str, root: Path = REP_ROOT) -> Path:
    """Folder of the converted npz files of one signer."""
    return root / tag(person, angle)


def out_dir(person: str, angle: str, make: bool = True) -> Path:
    p = RESULTS / tag(person, angle)
    if make:
        p.mkdir(parents=True, exist_ok=True)
    return p


def qc_dir(person: str, angle: str, sub: str = "", make: bool = True) -> Path:
    p = QC / tag(person, angle)
    if sub:
        p = p / sub
    if make:
        p.mkdir(parents=True, exist_ok=True)
    return p


def select_csv(person: str, angle: str) -> Path:
    """Runbook step 9: the cut of a TRAIN signer."""
    return ROOT / "configs" / f"rep12_select_{tag(person, angle)}.csv"


def assert_writable(path: Path) -> Path:
    """Refuse a path that one of the frozen person205 scripts wrote (or any path under their folders)."""
    p = Path(path).resolve()
    for f in FROZEN_FILES:
        if p == f.resolve():
            raise SystemExit(f"refusing to write {p}: a frozen person205 file")
    for pre in FROZEN_PREFIXES:
        pre = pre.resolve()
        if p == pre or pre in p.parents:
            raise SystemExit(f"refusing to write {p}: under the frozen person205 folder {pre}")
    return path


# ------------------------------------------------------------------------------------------------ roles (plan §3)

def role_u(code: str) -> float:
    """u(c) of plan §3 (a number in [0, 1) that depends only on the code)."""
    return int(hashlib.sha256(f"{ROLE_SALT}{code}".encode()).hexdigest()[:13], 16) / 16 ** 13


def rule_role(code: str) -> str:
    return "TEST" if role_u(code) < TEST_SHARE else "TRAIN"


def read_roles(path: Path = ROLES_CSV) -> dict[str, dict]:
    """person code -> its row of configs/rep12_roles.csv (columns person_code, u, role, rule_role, ...)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("person_code") or "").strip()]
    return {r["person_code"].strip(): r for r in rows}


def role_of(person: str, path: Path = ROLES_CSV) -> str:
    """The role WRITTEN DOWN for this person (TEST / TRAIN). Refuses a person with no row: the role must be written
    before the archive is opened (runbook step 1)."""
    roles = read_roles(path)
    if person not in roles:
        raise SystemExit(f"{person} has no row in {path.name}: write the role first (runbook step 1)")
    role = roles[person]["role"].strip().upper()
    if role not in ("TEST", "TRAIN"):
        raise SystemExit(f"{person}: unknown role {role!r} in {path.name}")
    return role


# ------------------------------------------------------------------------------------------------ data

def read_rows(path: str | Path) -> list[dict]:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pairs() -> list[dict]:
    """Our 100 words (configs/test_pairs_100.csv order)."""
    rows = [r for r in read_rows(PAIRS_CSV) if (r.get("word_id") or "").strip()]
    assert len(rows) == 100, len(rows)
    return rows


def clip_path(person: str, angle: str, gloss: str, root: Path = REP_ROOT) -> Path:
    """npz of one gloss of one signer (the converter's naming: pk-hfad-1_<gloss>.npz)."""
    return signer_dir(person, angle, root) / f"pk-hfad-1_{gloss}.npz"


def manifest_rows(person: str, angle: str, root: Path = REP_ROOT) -> list[dict]:
    m = signer_dir(person, angle, root) / "manifest.csv"
    return read_rows(m) if m.is_file() else []


def is_converted(person: str, angle: str, root: Path = REP_ROOT) -> bool:
    """True when the converter has finished: manifest.csv exists with exactly 788 rows."""
    return len(manifest_rows(person, angle, root)) == EXPECTED_CLIPS


def converted_signers(root: Path = REP_ROOT) -> list[tuple[str, str]]:
    """Every (person, angle) under hfad_rep/ whose conversion is finished (manifest with 788 rows), sorted."""
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir() or "_" not in d.name:
            continue
        person, angle = d.name.split("_", 1)
        if _CODE.match(person) and _ANGLE.match(angle) and is_converted(person, angle, root):
            out.append((person, angle))
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> Path:
    assert_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path
