r"""Shared paths and small helpers for the per-signer intake of the HFAD replication signers (plan
docs/ml/HFAD_REP12_PLAN.md, runbook docs/ml/hfad_rep_intake_runbook.md steps 7-9). No model, no torch.

One signer = one person code and one camera angle, for example person255 / front. Every intake script takes
`--signer` and `--angle` and writes ONLY to:
  results/analysis_hfad_rep12/<person>_<angle>/   small text / CSV / JSON results
  data/qc/hfad_rep12/<person>_<angle>/            pictures (PNG files there are git-ignored: never commit them)
and, for the TRAIN cut (runbook step 9), configs/rep12_select_<person>_<angle>.csv.
None of these paths is one that the person205 scripts wrote.

The first part holds what the intake needs. The second part ("the experiment", below write_csv) holds the arms, test
sets, decision constants and the role / K / rotation logic of plan §3, §5, §6, §8, §11, driven only by
configs/rep12_roles.csv and configs/rep12_intake.csv, so it works for any number of TRAIN and TEST signers. Every
rep12_* experiment script (make_sets, stats, kaggle_kernels, kaggle_run) and tests/test_rep12.py import it.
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


# ================================================================================================ the experiment
# Plan §5, §6, §8, §11. numpy / stdlib (+ yaml where a grid is read) only: no torch.

PLAN = ROOT / "docs" / "ml" / "HFAD_REP12_PLAN.md"
PLAN_REL = "docs/ml/HFAD_REP12_PLAN.md"
PAK_PLAN = ROOT / "docs" / "ml" / "PAKSIGN_TEST_PLAN.md"
PAK_PLAN_REL = "docs/ml/PAKSIGN_TEST_PLAN.md"
PAK_ADDENDUM = "## Addendum 9"    # plan §8: the next free PakSign addendum on 24 Nov; the look's Addendum names the
                                  # number free on its day: CHANGE THIS before the freeze if another use comes first
INTAKE_CSV = ROOT / "configs" / "rep12_intake.csv"
INTAKE_FIELDS = ["person_code", "angle", "intake", "same_as", "scored_in_kernel", "note"]
INTAKE_VALUES = ("READY", "EXCLUDED", "PENDING")
SAME_AS_VALUES = ("", "hassan", "dictionary", "hfad")   # plan §3 identity outcomes that change how a signer is used
RECORD = {"look": ROOT / "configs" / "rep12_sets.json", "stage1": ROOT / "configs" / "rep12_stage1_sets.json"}
GRID_YAML = {"look": ROOT / "configs" / "experiments" / "rep12" / "rep12_grid.yaml",
             "stage1": ROOT / "configs" / "experiments" / "rep12" / "rep12_stage1.yaml"}
REP_GRID_YAML = ROOT / "configs" / "experiments" / "rep" / "rep_grid.yaml"   # the person205 grid (template)
REF_GRID = ROOT / "results" / "kaggle_alifsayali_rumooz-rep-ft" / "results" / "rep_grid"  # person205 grid, run 2
KAGGLE_LM_MANIFEST = ROOT / "kaggle_upload" / "rumooz-psl-landmarks" / "parts_manifest.json"
ANALYSIS = {"look": RESULTS / "look", "stage1": RESULTS / "stage1"}
FIXED_DIR = "hfad_rep_fixed"                          # §9a: every replication clip is read from the repaired copies
FIXED_ROOT = LANDMARKS / FIXED_DIR
P205 = "person205"
P205_DIR = "hfad_rep/person205_front"                 # his frozen files (0 glitch frames: identical to the repair)
P205_TEST_CSV = "configs/rep_test_p205.csv"           # his frozen whole-clip test list (person205 plan)
CKPT = "joint_stgcn/joint_stgcn.ckpt"                 # checkpoint J
LIST_FIELDS = ["word_id", "english_label", "npz_path", "start_frame", "end_frame", "signer"]

# ------------------------------------------------------------------------------------------- rules (plan §5, §6)
Z = 1.645                      # one-sided 5%, one scored look
N_BOOT = 10000
BOOT_SEED = 0
POWER_K = 2.49                 # 80% power = 2.49 SE
FLOOR_R2 = 0.000420            # R2 summary (Hassan + PakSign), the person205 plan's floor
FLOOR_REP = 0.000265           # R3 / R4 summary (replication family)
K_CAP = 6                      # K = min(TRAIN signers through intake, 6), smallest u
MIN_TRAIN = 2                  # the look needs K >= 2
MIN_HELDOUT = 3                # R3 / R4 verdicts need >= 3 held-out replication people (person205 counts as one)
SEEDS = (0, 1, 2, 3, 4, 5)
R2_SETS = ("hassan", "paksign")
# fixed test sets: name -> (pairs CSV, subsets JSON or None, Example.source, signer_id, description, clips)
FIXED_TESTS = {
    "hfad":    ("configs/test_pairs_100.csv", "configs/test_subsets.json", "hfad", "hfad_m1",
                "HFAD-old, whole (legacy points; never counts)", 100),
    "hassan":  ("configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json", "hassan", "hassan",
                "Hassan, cut to the sign (legacy points)", 41),
    "paksign": ("configs/paksign_test.csv", None, "paksign", "paksign", "PakSign (its authors' Holistic)", 273),
    "p205":    (P205_TEST_CSV, None, "hfad_rep", P205, "person205, whole (Tasks, maintainer)", 100),
}


def rel_npz(p: str) -> str:
    """'data/landmarks/x/y.npz' / 'landmarks/x/y.npz' / 'x/y.npz' -> 'x/y.npz' (relative to the landmarks root)."""
    return re.sub(r"^(data/)?landmarks/", "", str(p).replace("\\", "/"))


def raw_to_rel(p: str) -> str:
    """'data/raw/hfad/x.mp4' -> 'hfad/x.npz' (as rumooz_ml.dataset.raw_to_npz)."""
    p = re.sub(r"^(data/)?raw/", "", str(p).replace("\\", "/"))
    return p.rsplit(".", 1)[0] + ".npz"


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def list_rows(path: str | Path) -> list[dict]:
    """Rows of a pairs-CSV list (rows without a word id dropped, as rumooz_ml.extra_tests.read_test_pairs)."""
    return [r for r in read_rows(resolve(path)) if (r.get("word_id") or "").strip()]


def person_of(rel: str) -> tuple[str, str] | None:
    """'hfad_rep_fixed/person255_front/x.npz' or 'hfad_rep/person205_front/x.npz' -> ('person255', 'front'); any
    other path -> None. Used by the person-level leak guard (file names alone prove nothing: every replication
    signer and HFAD-old share them)."""
    m = re.match(rf"^(?:hfad_rep|{FIXED_DIR})/(person\d+)_([a-z]+)/", rel_npz(rel))
    return (m.group(1), m.group(2)) if m else None


def test_set_name(person: str) -> str:
    """The test-set name of a held-out signer (plan §4): p205 for person205 (his frozen list), else rep12_<code>."""
    return "p205" if person == P205 else f"rep12_{person}"


def test_csv(person: str, angle: str) -> str:
    return P205_TEST_CSV if person == P205 else f"configs/rep12_test_{tag(person, angle)}.csv"


# ------------------------------------------------------------------------------------------- roles (plan §3)

def read_intake(path: Path = INTAKE_CSV) -> dict[str, dict]:
    """person code -> its row of configs/rep12_intake.csv (columns INTAKE_FIELDS). Refuses unknown values."""
    if not Path(path).is_file():
        raise SystemExit(f"{path} not found: write one row per signer ({','.join(INTAKE_FIELDS)}); intake READY / "
                         f"EXCLUDED / PENDING (runbook step 10)")
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("person_code") or "").strip()]
    out = {}
    for r in rows:
        code = r["person_code"].strip()
        if code in out:
            raise SystemExit(f"{Path(path).name}: {code} has two rows")
        r = {k: (r.get(k) or "").strip() for k in INTAKE_FIELDS}
        r["intake"] = r["intake"].upper()
        r["same_as"] = r["same_as"].lower()
        r["scored_in_kernel"] = r["scored_in_kernel"].lower() or "no"
        if (r["intake"] not in INTAKE_VALUES or r["same_as"] not in SAME_AS_VALUES
                or r["scored_in_kernel"] not in ("yes", "no")):
            raise SystemExit(f"{Path(path).name}: bad row for {code}: intake {r['intake']!r} (one of {INTAKE_VALUES}), "
                             f"same_as {r['same_as']!r} (one of {SAME_AS_VALUES}), scored_in_kernel "
                             f"{r['scored_in_kernel']!r} (yes / no)")
        check_signer(code, r["angle"])
        out[code] = r
    return out


def signer_table(roles_path: Path = ROLES_CSV, intake_path: Path = INTAKE_CSV) -> list[dict]:
    """One dict per signer of the roles file: code, angle, u (recomputed from the code), written role, rule role,
    identity group, intake status, same_as, locked; in order of u. Refuses an intake row with no roles row (the role
    is written before the archive is opened), a u or rule_role that does not match the code, a non-front angle
    (plan §12: front angle only)."""
    roles = read_roles(roles_path)
    intake = read_intake(intake_path)
    stray = sorted(set(intake) - set(roles))
    if stray:
        raise SystemExit(f"{stray} have an intake row but no row in {Path(roles_path).name}: refusing (plan §3: the "
                         f"role is written before the archive is opened)")
    out = []
    for code, r in roles.items():
        angle = (r.get("angle") or "").strip()
        check_signer(code, angle)
        if angle != "front":
            raise SystemExit(f"{code}: angle {angle!r}; this plan uses the front angle only (§12)")
        u = role_u(code)
        if abs(round(u, 4) - float(r["u"])) > 1e-9 or rule_role(code) != r["rule_role"].strip().upper():
            raise SystemExit(f"{code}: u {r['u']} / rule_role {r['rule_role']} in the roles file, the code gives "
                             f"{round(u, 4)} / {rule_role(code)}")
        role = r["role"].strip().upper()
        if role not in ("TEST", "TRAIN"):
            raise SystemExit(f"{code}: unknown role {role!r}")
        i = intake.get(code, {})
        if i and i["angle"] != angle:
            raise SystemExit(f"{code}: angle {i['angle']!r} in the intake file, {angle!r} in the roles file")
        out.append({"code": code, "angle": angle, "u": u, "role": role, "rule_role": r["rule_role"].strip().upper(),
                    "group": (r.get("identity_group") or "").strip() or code,
                    "intake": i.get("intake", "PENDING"), "same_as": i.get("same_as", ""),
                    "locked": i.get("scored_in_kernel", "no") == "yes"})
    return sorted(out, key=lambda s: s["u"])


def group_roles(table: list[dict]) -> dict[str, str]:
    """Plan §3: person205's group is TEST; otherwise a locked member's role; otherwise the role of the member with the
    smallest u (its rule role). Refuses two locked members with different roles. -> {group: role}."""
    groups: dict[str, list[dict]] = {}
    for s in table:
        groups.setdefault(s["group"], []).append(s)
    out = {}
    for g, ms in groups.items():
        if any(m["code"] == P205 for m in ms):
            out[g] = "TEST"
            continue
        locked = {m["role"] for m in ms if m["locked"]}
        if len(locked) > 1:
            raise SystemExit(f"identity group {g}: members locked to different roles {sorted(locked)} (plan §3)")
        out[g] = locked.pop() if locked else min(ms, key=lambda m: m["u"])["rule_role"]
    return out


def check_written_roles(table: list[dict]) -> None:
    """The role written in the roles file must be the identity-group rule's role (runbook steps 1 and 7)."""
    want = group_roles(table)
    bad = [f"{s['code']} written {s['role']}, group {s['group']} rule {want[s['group']]}" for s in table
           if s["role"] != want[s["group"]]]
    if bad:
        raise SystemExit("the roles file disagrees with the identity-group rule of plan §3: " + "; ".join(bad))


def _groups(table: list[dict]) -> list[dict]:
    """Identity groups of the READY signers: {group, members (codes, u order), u (smallest member u), role, locked,
    has_p205, same_as}, in order of u."""
    by: dict[str, list[dict]] = {}
    for s in table:
        if s["intake"] == "READY":
            by.setdefault(s["group"], []).append(s)
    out = []
    for g, ms in by.items():
        ms = sorted(ms, key=lambda m: m["u"])
        out.append({"group": g, "members": [m["code"] for m in ms], "angles": {m["code"]: m["angle"] for m in ms},
                    "u": ms[0]["u"], "role": ms[0]["role"], "locked": any(m["locked"] for m in ms),
                    "has_p205": any(m["code"] == P205 for m in ms),
                    "same_as": sorted({m["same_as"] for m in ms if m["same_as"]})})
    return sorted(out, key=lambda g: g["u"])


def _new_test(g: dict) -> bool:
    return g["role"] == "TEST" and not g["has_p205"] and "hassan" not in g["same_as"]


def _train_ok(g: dict) -> bool:
    return g["role"] == "TRAIN" and "hassan" not in g["same_as"]      # same as Hassan: never in training


def minimum_split(groups: list[dict]) -> list[dict]:
    """Plan §3, final look only: while there are fewer than MIN_TRAIN TRAIN people or no new TEST person, the
    never-scored group whose u is nearest 0.40, taken from the side that has to give one up, switches role, one at a
    time (TEST -> TRAIN when TRAIN is short; TRAIN -> TEST when there is no new TEST person). person205's group,
    locked groups and (for TEST -> TRAIN) a group same as Hassan never switch; a switch that would break the other
    minimum is not made. Changes `groups` in place; -> the switches made (depends on u only)."""
    switches = []
    for _ in range(len(groups) + 1):
        n_train = sum(_train_ok(g) for g in groups)
        n_new = sum(_new_test(g) for g in groups)
        if n_train >= MIN_TRAIN and n_new >= 1:
            break
        if n_train < MIN_TRAIN:
            cand = [g for g in groups if g["role"] == "TEST" and not g["has_p205"] and not g["locked"]
                    and "hassan" not in g["same_as"]] if n_new > 1 else []
            to = "TRAIN"
        else:
            cand = [g for g in groups if g["role"] == "TRAIN" and not g["locked"]] if n_train > MIN_TRAIN else []
            to = "TEST"
        if not cand:
            break
        g = min(cand, key=lambda x: (abs(x["u"] - TEST_SHARE), x["u"]))
        switches.append({"group": g["group"], "u": round(g["u"], 6), "from": g["role"], "to": to})
        g["role"] = to
    return switches


def rank_of_seed(seed: int, K: int) -> int:
    """Plan §5: seed s uses the TRAIN signer of rank (s mod K) + 1 by u (rank 1 = smallest u)."""
    return (int(seed) % int(K)) + 1


def arm_names(K: int) -> dict[str, str]:
    return {"ctrl": "ctrl", "dup": f"dup_{K}", "rep": f"rep_{K}", "one": f"one_{K}"}


def _arm(kind: str, K: int | None = None, rank: int | None = None) -> dict:
    """One condition of the grid (kind ctrl / dup / rep / one)."""
    if kind == "ctrl":
        return {"kind": "ctrl", "shots": 2, "rank": None, "list": None, "extra_name": None, "source": None,
                "signer_id": None}
    st = f"{kind}_{K}" + (f"_r{rank}" if rank else "")
    return {"kind": kind, "shots": 2, "rank": rank, "list": f"configs/rep12_train_{st}.csv",
            "extra_name": f"rep12_{st}", "source": "psl_dictionary" if kind == "dup" else "hfad_rep",
            "signer_id": "dictionary" if kind == "dup" else "replication"}


def design(mode: str = "look", roles_path: Path = ROLES_CSV, intake_path: Path = INTAKE_CSV) -> dict:
    """Everything the lists, the grid, the Kaggle run and the scorer need, computed from the roles and intake files
    only (never from data or scores). mode "look" (the final look: ctrl, dup_K, rep_K, one_K) or "stage1" (ctrl
    only, scored on the TEST signers; plan §8). Refuses (SystemExit) when the mode cannot run: the look needs
    K >= 2 and a new TEST person, the Stage 1 kernel at least one new TEST signer."""
    if mode not in ("look", "stage1"):
        raise SystemExit(f"mode {mode!r}: look or stage1")
    table = signer_table(roles_path, intake_path)
    check_written_roles(table)
    groups = _groups(table)
    switches = minimum_split(groups) if mode == "look" else []
    train = [g for g in groups if _train_ok(g)]
    notes = [f"{s['code']}: intake {s['intake']}, not used" for s in table if s["intake"] != "READY"]
    for g in groups:
        if g["role"] == "TRAIN" and "hassan" in g["same_as"]:
            notes.append(f"group {g['group']}: same as Hassan, never trained on and not a test person")
        if g["role"] == "TRAIN" and len(g["members"]) > 1:
            notes.append(f"group {g['group']}: one person, several recordings; only {g['members'][0]} (smallest u) "
                         f"is trained on")
    people = []
    for g in groups:
        if g["role"] != "TEST":
            continue
        kind = ("not_counted" if "hassan" in g["same_as"] else "descriptive" if "dictionary" in g["same_as"]
                else "counted")
        people.append({"person": g["group"], "members": g["members"], "kind": kind, "seen_before": g["has_p205"],
                       "same_as": g["same_as"], "test_sets": [test_set_name(c) for c in g["members"]]})
    new_test = [p for p in people if not p["seen_before"] and p["kind"] != "not_counted"]
    out = {"mode": mode, "signers": [{**s, "u": round(s["u"], 6)} for s in table], "switches": switches,
           "notes": notes, "people": people, "m": sum(p["kind"] == "counted" for p in people)}
    if mode == "stage1":
        if not new_test:
            raise SystemExit("Stage 1 kernel: no NEW TEST signer has passed intake (plan §8: not run with person205 "
                             "alone)")
        out.update(K=0, train=[], rotation={}, arms={"ctrl": _arm("ctrl")}, runs={"ctrl": list(SEEDS)})
    else:
        if len(train) < MIN_TRAIN or not new_test:
            raise SystemExit(f"no look: {len(train)} TRAIN people and {len(new_test)} new TEST people through intake "
                             f"after the minimum-split rule (plan §3, §8: the look needs K >= {MIN_TRAIN} and a new "
                             f"TEST person); only R1 can be reported")
        K = min(len(train), K_CAP)
        tr = [{"rank": i + 1, "person": g["group"], "code": g["members"][0], "angle": g["angles"][g["members"][0]],
               "u": round(g["u"], 6)} for i, g in enumerate(train[:K])]
        if len(train) > K:
            notes.append(f"{len(train) - K} TRAIN people above the cap of {K_CAP} not used: "
                         f"{[g['group'] for g in train[K:]]}")
        names = arm_names(K)
        arms = {"ctrl": _arm("ctrl"), names["dup"]: _arm("dup", K), names["rep"]: _arm("rep", K)}
        runs = {"ctrl": list(SEEDS), names["dup"]: list(SEEDS), names["rep"]: list(SEEDS)}
        for r in range(1, K + 1):
            arms[f"{names['one']}_r{r}"] = _arm("one", K, r)
            runs[f"{names['one']}_r{r}"] = [s for s in SEEDS if rank_of_seed(s, K) == r]
        out.update(K=K, train=tr, rotation={str(s): tr[rank_of_seed(s, K) - 1]["code"] for s in SEEDS},
                   arms=arms, runs=runs)
    out["test_sets"] = test_sets_of(out)
    return out


def test_sets_of(d: dict) -> dict[str, dict]:
    """The test sets of a design, in grid order: hfad (test_on) first, then (look only) paksign and hassan, then one
    per held-out signer (p205 for person205)."""
    out = {}
    for n in ["hfad"] + (["paksign", "hassan"] if d["mode"] == "look" else []):
        c, sub, src, sid, desc, k = FIXED_TESTS[n]
        out[n] = {"csv": c, "subsets": sub, "source": src, "signer_id": sid, "desc": desc, "n": k, "person": None}
    ang = {s["code"]: s["angle"] for s in d["signers"]}
    for p in d["people"]:
        for code in p["members"]:
            n = test_set_name(code)
            if n == "p205":
                c, sub, src, sid, desc, k = FIXED_TESTS["p205"]
            else:
                c, sub, src, sid, desc, k = (test_csv(code, ang[code]), None, "hfad_rep", code,
                                             f"{code}, whole (Tasks, maintainer; repaired copies)", 100)
            out[n] = {"csv": c, "subsets": sub, "source": src, "signer_id": sid, "desc": desc, "n": k,
                      "person": p["person"]}
    return out


def stem(arm: str, seed: int, shots: int = 2) -> str:
    return f"{arm}__shots-{shots}__seed-{seed}"


def suffix(t: str) -> str:
    """Grid file suffix of a test set (train_grid: hfad is the main set, no suffix)."""
    return "" if t == "hfad" else f"__{t}"


def run_stems(d: dict) -> list[tuple[str, int]]:
    return [(a, s) for a, seeds in d["runs"].items() for s in seeds]


# ------------------------------------------------------------------------------------------- lists (plan §5)

def dictionary_takes() -> list[dict]:
    """The grid's 2-shot dictionary draw: the distinct rows of configs/st_pair.csv (as rep_stats.dictionary_takes)."""
    seen, out = set(), []
    for r in list_rows("configs/st_pair.csv"):
        k = (r["npz_path"], r["start_frame"], r["end_frame"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _row(r: dict, npz: str, signer: str, whole: bool = False) -> dict:
    return {"word_id": r["word_id"], "english_label": r["english_label"], "npz_path": rel_npz(npz),
            "start_frame": "" if whole else str(r["start_frame"]), "end_frame": "" if whole else str(r["end_frame"]),
            "signer": signer}


def select_rows(code: str, angle: str, configs_dir: Path | None = None) -> list[dict]:
    """The cut of a TRAIN signer (configs/rep12_select_<code>_<angle>.csv), checked: our 100 words once each, every
    clip a repaired copy of THIS signer, 0 <= start <= end < n_frames."""
    p = (Path(configs_dir) if configs_dir else ROOT / "configs") / f"rep12_select_{tag(code, angle)}.csv"
    if not p.is_file():
        raise SystemExit(f"{p} not found: cut {code} first (scripts/rep12_trim.py --root data/landmarks/{FIXED_DIR})")
    rows = read_rows(p)
    if len(rows) != 100 or {r["word_id"] for r in rows} != {r["word_id"] for r in pairs()}:
        raise SystemExit(f"{p.name}: {len(rows)} rows, not our 100 words once each")
    for r in rows:
        if person_of(r["npz_path"]) != (code, angle) or not rel_npz(r["npz_path"]).startswith(FIXED_DIR + "/"):
            raise SystemExit(f"{p.name}: {r['npz_path']} is not a repaired copy of {tag(code, angle)} (plan §9a)")
        if not 0 <= int(r["start_frame"]) <= int(r["end_frame"]) < int(r["n_frames"]):
            raise SystemExit(f"{p.name}: bad frame range {r['start_frame']}-{r['end_frame']} for word {r['word_id']}")
    return rows


def arm_rows(d: dict, arm: str, configs_dir: Path | None = None) -> list[dict]:
    """The rows of an arm's extra list (plan §5), repeated rows written out directly (the loader keeps them):
    dup_K    K blocks of 100 dictionary rows: take 1, take 2, take 1, ... (configs/st_pair.csv's two takes per word)
    rep_K    one block of 100 cut clips per TRAIN signer, rank 1..K
    one_K_r  K copies of the 100 cut clips of the TRAIN signer of rank r
    Inside a block: words in increasing word id."""
    a, K = d["arms"][arm], d["K"]
    if a["kind"] == "ctrl":
        return []
    if a["kind"] == "dup":
        by: dict[str, list[dict]] = {}
        for r in list_rows("configs/st_pair.csv"):
            by.setdefault(r["word_id"], []).append(r)
        if len(by) != 100 or any(len(v) != 2 for v in by.values()):
            raise SystemExit("configs/st_pair.csv: expected two takes for each of 100 words")
        out = []
        for j in range(1, K + 1):
            take = 0 if j % 2 == 1 else 1
            out += [_row(by[w][take], by[w][take]["npz_path"], "dictionary") for w in sorted(by, key=int)]
        return out
    sel = {t["rank"]: sorted(select_rows(t["code"], t["angle"], configs_dir), key=lambda r: int(r["word_id"]))
           for t in d["train"]}
    code = {t["rank"]: t["code"] for t in d["train"]}
    if a["kind"] == "rep":
        return [_row(r, r["npz_path"], code[k]) for k in sorted(sel) for r in sel[k]]
    return [_row(r, r["npz_path"], code[a["rank"]]) for _ in range(K) for r in sel[a["rank"]]]


def new_test_rows(code: str, angle: str) -> list[dict]:
    """What configs/rep12_test_<code>_<angle>.csv must hold: our 100 words in test_pairs_100 order, WHOLE clips of
    the repaired copies (TEST clips stay whole, plan §5)."""
    return [{"word_id": r["word_id"], "english_label": r["english_label"],
             "npz_path": f"{FIXED_DIR}/{tag(code, angle)}/pk-hfad-1_{r['hfad_gloss']}.npz", "start_frame": "",
             "end_frame": "", "signer": code} for r in pairs()]


def test_rows_of(d: dict, t: str) -> list[dict]:
    """The clips of one test set as listed (npz_path relative to the landmarks root). hfad comes from
    configs/test_pairs_100.csv (the grid's eval.test_on)."""
    ts = d["test_sets"][t]
    if t == "hfad":
        return [{"word_id": r["word_id"], "english_label": r["english_label"], "npz_path": raw_to_rel(r["hfad_path"]),
                 "start_frame": "", "end_frame": "", "signer": "hfad_m1"} for r in list_rows(ts["csv"])
                if r.get("hfad_path")]
    return [dict(r, npz_path=rel_npz(r["npz_path"])) for r in list_rows(ts["csv"])]


def expected_train(d: dict, arm: str) -> list[str]:
    """Relative paths a run of `arm` trains on: the 2-shot dictionary takes, then its extra list as written."""
    a = d["arms"][arm]
    main = [rel_npz(r["npz_path"]) for r in dictionary_takes()] if a["shots"] == 2 else []
    return main + ([rel_npz(r["npz_path"]) for r in list_rows(a["list"])] if a["list"] else [])


def leak_problems(d: dict, train_lists: dict[str, list[dict]], test_lists: dict[str, list[dict]]) -> list[str]:
    """Plan §11: no clip of a TEST person (any angle, any member of the group) in any training list; no TRAIN signer in
    a test list; checked by (test set, full relative path) AND by person against the design (roles file, groups);
    training clips only from the dictionary and the repaired copies of the K chosen TRAIN signers; each test set has
    exactly its clip count, no repeats; each new test set holds only its own signer's 100 whole repaired clips.
    -> problems (empty = fine)."""
    probs = []
    group = {s["code"]: s["group"] for s in d["signers"]}
    test_people = {p["person"] for p in d["people"]}
    trained = {(t["code"], t["angle"]) for t in d["train"]}
    test_paths = {rel_npz(r["npz_path"]) for rows in test_lists.values() for r in rows}
    for t, rows in test_lists.items():
        ps = [rel_npz(r["npz_path"]) for r in rows]
        n = d["test_sets"][t]["n"]
        if len(ps) != n or len(set(ps)) != len(ps):
            probs.append(f"test set {t}: {len(ps)} clips ({len(set(ps))} distinct), the plan says {n}")
        for p in ps:
            who = person_of(p)
            if who and (group.get(who[0]) not in test_people or who in trained):
                probs.append(f"test set {t}: {p} is a clip of {who[0]}, not a TEST person")
        if t.startswith("rep12_"):
            code = t[len("rep12_"):]
            ang = next((s["angle"] for s in d["signers"] if s["code"] == code), "front")
            if ps != [r["npz_path"] for r in new_test_rows(code, ang)] or any(
                    str(r.get("start_frame") or "").strip() or str(r.get("end_frame") or "").strip() for r in rows):
                probs.append(f"test set {t}: not {code}'s 100 whole repaired clips in test_pairs_100 order")
    for arm, rows in train_lists.items():
        for r in rows:
            p = rel_npz(r["npz_path"])
            who = person_of(p)
            if p in test_paths:
                probs.append(f"{arm} trains on a test clip: {p}")
            if who is None:
                if not p.startswith("psl_dictionary/"):
                    probs.append(f"{arm} trains on a clip outside the dictionary and the TRAIN signers: {p}")
                continue
            if group.get(who[0]) in test_people or who[0] not in group:
                probs.append(f"{arm} trains on {p}: {who[0]} is a TEST person or has no row in the roles file")
            if who not in trained:
                probs.append(f"{arm} trains on {p}: {who[0]}_{who[1]} is not one of the K TRAIN signers")
            if not p.startswith(FIXED_DIR + "/"):
                probs.append(f"{arm} trains on {p}: not a repaired copy (plan §9a)")
    return probs


# ------------------------------------------------------------------------------------------- hashes (plan §11)
BINARY_SUFFIXES = (".npz", ".npy", ".zip", ".pt", ".pth", ".ckpt", ".task", ".png", ".mp4")


def text_sha256(path: Path) -> str:
    """SHA-256 with CRLF -> LF (every earlier freeze, rep_common.text_sha256)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_hash(path: Path) -> str:
    """Freeze hash: binary files by their raw bytes, text files after CRLF -> LF (as arm_common.file_hash)."""
    return file_sha256(path) if str(path).lower().endswith(BINARY_SUFFIXES) else text_sha256(path)
