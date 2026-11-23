r"""Arm-position augmentation experiment (the plan docs/ml/ARM_AUG_PLAN.md): the ONE place that names the arms, the
lists, the test sets, the elbow offsets, the decision constants and the freeze. Every arm_* script and tests/test_arm.py
import it, so a change to the plan is a change here (and Addendum 1's hashes then say so).

numpy / stdlib only at import (no torch). Reuses, read-only: scripts/rep_common.py (test lists, text_sha256, path
helpers), scripts/gap_transforms.py (the diagnostic's elbow step and trim rule R1), scripts/gap_common.py (the
diagnostic's clip loader, PakSign rest references and calibration file). Edits none of them.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gap_transforms as gt  # noqa: E402
import rep_common as rc  # noqa: E402

PLAN = ROOT / "docs" / "ml" / "ARM_AUG_PLAN.md"
PLAN_REL = "docs/ml/ARM_AUG_PLAN.md"
PAK_PLAN = ROOT / "docs" / "ml" / "PAKSIGN_TEST_PLAN.md"
PAK_PLAN_REL = "docs/ml/PAKSIGN_TEST_PLAN.md"
PAK_ADDENDUM = "## Addendum 8"            # the PakSign plan's dated addendum pointing here (seventh scored use)
LANDMARKS = ROOT / "data" / "landmarks"
GRID_YAML = ROOT / "configs" / "experiments" / "arm" / "arm_grid.yaml"
REP_GRID_YAML = rc.GRID_YAML              # the person205 grid: everything but the allowed keys must equal it
KAGGLE_LM_MANIFEST = rc.KAGGLE_LM_MANIFEST
OUT = ROOT / "results" / "analysis_arm_aug"
PARAMS = ROOT / "results" / "analysis_phone_gap" / "calibration" / "params.json"   # frozen by PHONE_GAP_PLAN Add. 1
PARAMS_REL = "results/analysis_phone_gap/calibration/params.json"

AUG_DIR = "aug_arm"                       # every new landmark file lives under <landmarks root>/aug_arm/
OFFSETS_CSV = "configs/arm_offsets.csv"   # one row per new file: source, frames, side, offsets, applied deltas
FIELDS = ["word_id", "english_label", "npz_path", "start_frame", "end_frame", "signer"]

# ------------------------------------------------------------------------------------------- arms (plan §5)
# arm -> (shots, extra list name or None, extra list path or None). ctrl and dup are the person205 grid's conditions
# unchanged (same list AND extra_train name st_dup: the list hash includes the name), so they reproduce its runs.
ARMS = {
    "ctrl":     (2, None, None),
    "dup":      (2, "st_dup", "configs/st_dup_takes.csv"),
    "arm_sym":  (2, "arm_sym", "configs/arm_train_sym.csv"),
    "arm_pak":  (2, "arm_pak", "configs/arm_train_pak.csv"),
    "dup3":     (2, "arm_dup3", "configs/arm_train_dup3.csv"),
    "arm_sym3": (2, "arm_sym3", "configs/arm_train_sym3.csv"),
}
# arm -> its added blocks, in list order: (aug_arm sub-folder or None = the unchanged dictionary clip, draw family,
# copy index). Every block is st_dup_takes.csv's 100 clips (take 1, same frames). arm_sym3's first copy IS arm_sym's
# copy (nested doses); copies 2 and 3 have their own draws and files.
COPIES = {
    "dup":      [(None, None, 1)],
    "arm_sym":  [("sym", "arm_sym", 1)],
    "arm_pak":  [("pak", "arm_pak", 1)],
    "dup3":     [(None, None, 1), (None, None, 2), (None, None, 3)],
    "arm_sym3": [("sym", "arm_sym", 1), ("sym2", "arm_sym", 2), ("sym3", "arm_sym", 3)],
}
SHIFT_KINDS = {"sym": ("arm_sym", 1), "sym2": ("arm_sym", 2), "sym3": ("arm_sym", 3), "pak": ("arm_pak", 1)}
SHIFTED = {"arm_sym": "sym", "arm_pak": "pak"}           # low-dose arms -> their one copy folder (kept for callers)
REPRO_ARMS = ("ctrl", "dup")
SEEDS = (0, 1, 2, 3, 4, 5)
REF_GRID = ROOT / "results" / "kaggle_alifsayali_rumooz-rep-ft" / "results" / "rep_grid"   # person205 grid, run 2
REF_TESTS = ("hfad", "hassan", "paksign", "p205")       # the test sets both grids score identically

# ------------------------------------------------------------------------------------------- elbow offsets (§5)
SYM_RANGE = 0.30          # arm_sym: (outward, down) each ~ U(-0.30, +0.30) shoulder widths, one draw per clip
PAK_MAX = 1.5             # arm_pak: strength s ~ U(0, 1.5) per clip times PakSign's vector (per role)
ARM_SEED = 20261123
ARM_CODE = {"arm_sym": 11, "arm_pak": 12}
ROLES = ("dom", "non")


def load_params(path: Path = PARAMS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rest_elbow(P: dict, who: str) -> dict:
    """{role: (outward, down)} median rest elbow position relative to its own shoulder, shoulder widths, pixel grid
    (gap_calibrate.raw_stats -> params.json set_medians)."""
    m = P["set_medians"][who]
    return {r: (float(m[f"elbow_{r}_rest_out"]), float(m[f"elbow_{r}_rest_down"])) for r in ROLES}


def pak_vector(P: dict | None = None) -> dict:
    """arm_pak's direction: PakSign's median rest elbow position minus the dictionary's, per role (dom / non)."""
    P = P or load_params()
    pk, dc = rest_elbow(P, "paksign"), rest_elbow(P, "dictionary")
    return {r: (pk[r][0] - dc[r][0], pk[r][1] - dc[r][1]) for r in ROLES}


def clip_rng(arm: str, word_id: str, copy: int = 1) -> np.random.Generator:
    """The same draw for a (word, copy index) whatever order the copies are written in. Copy 1 keeps the seed it had
    in v1 ([ARM_SEED, code, word]); copies 2 and 3 add the copy index."""
    return np.random.default_rng([ARM_SEED, ARM_CODE[arm], int(word_id)] + ([int(copy)] if int(copy) > 1 else []))


def draw_offset(arm: str, word_id: str, vec: dict | None = None, copy: int = 1) -> tuple[dict, dict]:
    """-> ({role: (outward, down)} in shoulder widths, {"a": draw 1, "b": draw 2 or nan}). One draw per clip copy;
    the same draw moves both elbows (posture: both arms change together). `arm` is the draw family (arm_sym /
    arm_pak); arm_sym3's copies are arm_sym draws with copy index 1, 2, 3."""
    rng = clip_rng(arm, word_id, copy)
    if arm == "arm_sym":
        u = rng.uniform(-SYM_RANGE, SYM_RANGE, size=2)
        return {r: (float(u[0]), float(u[1])) for r in ROLES}, {"a": float(u[0]), "b": float(u[1])}
    if arm == "arm_pak":
        vec = vec or pak_vector()
        s = float(rng.uniform(0.0, PAK_MAX))
        return {r: (s * vec[r][0], s * vec[r][1]) for r in ROLES}, {"a": s, "b": float("nan")}
    raise ValueError(arm)


# ------------------------------------------------------------------------------------------- test sets (plan §3)
# name -> (pairs CSV, subsets JSON or None, Example.source, signer_id, description, clips). `hfad` is the grid's main
# test set (eval.test_on; files <stem>__pred.csv); the others are eval.extra_test_sets (<stem>__<name>__pred.csv).
TEST_SETS = {
    "hfad":        ("configs/test_pairs_100.csv", "configs/test_subsets.json", "hfad", "hfad_m1", "HFAD-old, whole", 100),
    "hassan":      ("configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json", "hassan", "hassan",
                    "Hassan, cut to the sign", 41),
    "paksign":     ("configs/paksign_test.csv", None, "paksign", "paksign", "PakSign, unchanged", 273),
    "p205":        ("configs/rep_test_p205.csv", None, "hfad_rep", "person205", "person205, whole", 100),
    "paksign_cut": ("configs/arm_test_paksign_cut.csv", None, "paksign", "paksign", "PakSign cut with rule R1", 273),
    "hfad_elb":    ("configs/arm_test_hfad_elb.csv", "configs/test_subsets.json", "hfad", "hfad_m1",
                    "HFAD-old, elbow step", 100),
    "hassan_elb":  ("configs/arm_test_hassan_elb.csv", "configs/hassan_test_subsets.json", "hassan", "hassan",
                    "Hassan, elbow step", 41),
    "p205_elb":    ("configs/arm_test_p205_elb.csv", None, "hfad_rep", "person205", "person205, elbow step", 100),
}
TESTS = tuple(TEST_SETS)
EXPECTED_N = {t: v[5] for t, v in TEST_SETS.items()}      # plan §7: no silently smaller test set
SUFFIX = {t: ("" if t == "hfad" else f"__{t}") for t in TESTS}
ELB = {"hfad_elb": "hfad", "hassan_elb": "hassan", "p205_elb": "p205"}   # mechanism set -> its clean twin
CLEAN = ("hfad", "hassan", "p205")
PAK_SETS = ("paksign", "paksign_cut")      # aggregated over PakSign's 5 people (plan §4)
TWINS = {**ELB, "paksign_cut": "paksign"}  # same clips: never averaged as separate people

# ------------------------------------------------------------------------------------------- rules (plan §6)
Z = 1.645
N_BOOT = 10000
BOOT_SEED = 0
POWER_K = 2.49
Q0_SETS = CLEAN                            # mechanism: all three clean sets, each weighing the same
Q0_FLOOR = 0.000088                        # 2 x 0.000044: single-seed variance of the elbow drop (GAP.md, all words)
Q1_SET = "paksign"
Q1_FLOOR = 0.00077                         # 6-seed variance of dup - ctrl on PakSign, person205 grid (review M2;
                                           # results/analysis_arm_aug/review/power_from_rep.json: 0.000767)
HARM_SETS = ("hassan", "p205")             # Q1 / Q2 "no harm" summary; HFAD reported, never counted
HIGH = ("arm_sym3", "dup3")               # the HIGH dose decides Q0 and Q1 (architect, v1.1)
LOW = ("arm_sym", "dup")                   # the low dose: a second dose point, secondary, never a verdict on its own
CONTRASTS = {"q1": HIGH, "q1_low": LOW, "q2": ("arm_pak", "dup")}
Q3_ARMS = ("ctrl", "arm_sym3")             # paksign_cut - paksign under these (supporting); the other arms shown too
PRODUCT_ARM = "arm_sym3"                   # the role rule: joins the recipe only if Q1 (high dose) = HELPED


def shots(arm: str) -> int:
    return ARMS[arm][0]


def stem(arm: str, seed: int) -> str:
    return f"{arm}__shots-{shots(arm)}__seed-{seed}"


# ------------------------------------------------------------------------------------------- lists

def read_rows(path: str | Path) -> list[dict]:
    return rc.read_rows(path)


def test_rows(t: str) -> list[dict]:
    """The clips of one test set as pairs_csv rows (npz_path relative to the landmarks root)."""
    if t == "hfad":
        return rc.test_rows("hfad")
    return [dict(r, npz_path=rc.rel_npz(r["npz_path"])) for r in rc.read_rows(TEST_SETS[t][0])]


def test_paths() -> dict[str, list[str]]:
    return {t: [r["npz_path"] for r in test_rows(t)] for t in TESTS}


def list_paths(arm: str) -> list[str]:
    return [rc.rel_npz(r["npz_path"]) for r in rc.read_rows(ARMS[arm][2])] if ARMS[arm][2] else []


def dictionary_takes() -> list[dict]:
    """The grid's 2-shot dictionary draw (the same for every seed): the distinct rows of configs/st_pair.csv (as
    rep_stats.dictionary_takes)."""
    seen, out = set(), []
    for r in rc.read_rows("configs/st_pair.csv"):
        k = (r["npz_path"], r["start_frame"], r["end_frame"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def expected_train(arm: str) -> list[str]:
    main = dictionary_takes() if shots(arm) == 2 else []
    return [rc.rel_npz(r["npz_path"]) for r in main] + list_paths(arm)


def block_rows(arm: str) -> list[dict]:
    """The rows an arm's extra list must hold: for each block of COPIES[arm], st_dup_takes.csv row by row with the
    path of that block (the dictionary file itself, or its aug_arm copy)."""
    dup = rc.read_rows("configs/st_dup_takes.csv")
    out = []
    for kind, _, _ in COPIES[arm]:
        for r in dup:
            src = rc.rel_npz(r["npz_path"])
            out.append({**{k: r[k] for k in FIELDS}, "npz_path": src if kind is None else shifted_path(kind, src)})
    return out


def shifted_path(kind: str, src_rel: str) -> str:
    """aug_arm/<kind>/<source relative path>: kind sym / sym2 / sym3 / pak (training copies) or elb (test copies)."""
    src_rel = rc.rel_npz(src_rel)
    assert not src_rel.startswith(AUG_DIR + "/"), src_rel
    return f"{AUG_DIR}/{kind}/{src_rel}"


def source_of(rel: str) -> str:
    """aug_arm/<kind>/<x> -> x."""
    parts = rc.rel_npz(rel).split("/", 2)
    assert parts[0] == AUG_DIR and len(parts) == 3, rel
    return parts[2]


def data_files_used() -> list[str]:
    """Every aug_arm file the lists and test sets use (relative to the landmarks root), sorted."""
    used = set()
    for a in ARMS:
        used |= {p for p in list_paths(a) if p.startswith(AUG_DIR + "/")}
    for t in TESTS:
        used |= {p for p in test_paths()[t] if p.startswith(AUG_DIR + "/")}
    return sorted(used)


def source_files_used() -> list[str]:
    """The original files every aug_arm file was made from (relative), sorted."""
    return sorted({source_of(p) for p in data_files_used()})


# ------------------------------------------------------------------------------------------- the elbow step

def geometry(meta: dict, source: str) -> tuple[int, int, float]:
    from rumooz_ml import dataset as ds

    return ds.geometry(meta, source)


def shift_arrays(src: Path, start, end, source: str, off: dict) -> tuple[dict, dict]:
    """The arrays of a shifted copy of `src` (nothing written) and its info (see shift_file). -> (arrays, info)."""
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    lm = arrays["lm"]
    meta = json.loads(str(arrays["meta"])) if "meta" in arrays else {}
    w, h, fps = geometry(meta, source)
    T = len(lm)
    s = 0 if start in (None, "") else int(start)
    e = T - 1 if end in (None, "") else int(end)
    c = {"xy": lm[s:e + 1, :75, :2].astype(np.float64), "t": np.arange(e - s + 1) / float(fps), "width": int(w),
         "height": int(h), "fps": float(fps)}
    shifted = gt.shift_elbows(c, tuple(off["dom"]), tuple(off["non"]))
    delta = shifted["xy"][:, [gt.L_EL, gt.R_EL]] - c["xy"][:, [gt.L_EL, gt.R_EL]]   # (n, 2, 2), constant over frames
    d = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            col = delta[:, i, j][np.isfinite(delta[:, i, j])]
            if len(col):                                   # an elbow never found in these frames: nothing to move
                d[i, j] = float(np.median(col))
                if float(np.max(np.abs(col - d[i, j]))) > 1e-9:
                    raise ValueError(f"{src}: the elbow delta is not constant over frames")
    out = lm.copy()
    out[:, [gt.L_EL, gt.R_EL], :2] = (lm[:, [gt.L_EL, gt.R_EL], :2].astype(np.float64) + d[None]).astype(lm.dtype)
    out[:, 75:, :] = np.nan
    arrays["lm"] = out
    return arrays, {"dominant": gt.dominant(c), "sw_px": gt.shoulder_width_px(c), "width": int(w), "height": int(h),
                    "dx_left": float(d[0, 0]), "dy_left": float(d[0, 1]), "dx_right": float(d[1, 0]),
                    "dy_right": float(d[1, 1])}


def shift_file(src: Path, dst: Path, start, end, source: str, off: dict) -> dict:
    """Write `dst` = `src` with ONLY the two pose elbows moved (pose points 13 / 14, x and y; z, every other point,
    t_ms, vis, meta unchanged) and the face rows (75..542) set to NaN as scripts/package_for_kaggle.strip_face_npz
    does (training reads only the first 75 points). The offset off = {"dom": (outward, down), "non": (...)} is in
    shoulder widths on the pixel grid and is computed exactly as gap_transforms.shift_elbows on the clip's frames
    start..end (the frames the loader reads; whole file if empty): shoulder width, dominant side and outward sign come
    from those frames. The resulting constant normalised delta is added to every frame of the file (missing elbows
    stay missing). Same dtype (float16) and keys; np.savez_compressed. -> info for the offsets CSV."""
    arrays, info = shift_arrays(src, start, end, source, off)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **arrays)
    return info


def write_csv(path: str | Path, rows: list[dict], fields: list[str] | None = None) -> None:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or FIELDS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------- freeze (plan §7)
SCRIPTS = ["scripts/arm_common.py", "scripts/arm_make_sets.py", "scripts/arm_stats.py", "scripts/arm_kaggle_kernels.py",
           "scripts/arm_kaggle_run.py"]
CODE_DEPS = ["scripts/rep_common.py", "scripts/rep_stats.py", "scripts/gap_transforms.py", "scripts/gap_common.py",
             "scripts/train_grid.py", "scripts/kaggle_preflight.py", "scripts/paksign_kaggle_run.py",
             "scripts/st_kaggle_run.py", "scripts/m6_kaggle_kernels.py", "scripts/package_for_kaggle.py"]
INPUTS = ["configs/st_dup_takes.csv", "configs/st_pair.csv", "configs/test_pairs_100.csv",
          "configs/hassan_test_pairs.csv", "configs/paksign_test.csv", "configs/paksign_words.csv",
          "configs/rep_test_p205.csv", "configs/test_subsets.json", "configs/hassan_test_subsets.json",
          "configs/split_overrides.csv", "configs/extra_variants.csv", OFFSETS_CSV, PARAMS_REL,
          KAGGLE_LM_MANIFEST.relative_to(ROOT).as_posix()]
FROZEN_CODE_PREFIXES = ("scripts/", "configs/", "tests/", "rumooz_ml/")
BINARY_SUFFIXES = (".npz", ".npy", ".zip", ".pt", ".pth", ".ckpt", ".task", ".png", ".mp4")
DATA_MANIFEST = ROOT / "kaggle_upload" / "arm" / "rumooz-arm-data" / "arm_data_manifest.csv"   # staged (review M4)


def is_binary(path: str | Path) -> bool:
    return str(path).lower().endswith(BINARY_SUFFIXES)


def file_hash(path: Path) -> str:
    """Freeze hash (review M4): binary files (npz, npy, zip, model files, ...) by their RAW bytes = their real SHA-256;
    text files with CRLF -> LF first (rep_common.text_sha256, as every earlier freeze)."""
    return rc.file_sha256(path) if is_binary(path) else rc.text_sha256(path)


def bytes_hash(rel: str, b: bytes) -> str:
    import hashlib

    return hashlib.sha256(b if is_binary(rel) else lf(b)).hexdigest()


def rumooz_ml_files() -> list[str]:
    """Every Python file of the trainer package (the run's code; review: the commit check covers rumooz_ml/ too)."""
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "rumooz_ml").glob("*.py"))


def ref_files() -> list[str]:
    """The person205 grid's ctrl / dup runs the gates compare with (seeds 0-5): JSON + logits / predictions."""
    d = REF_GRID.relative_to(ROOT).as_posix()
    return [f"{d}/{a}__shots-2__seed-{s}{x}" for a in REPRO_ARMS for s in SEEDS
            for x in (".json", *[f"{SUFFIX[t]}__{k}" for t in REF_TESTS for k in ("pred.csv", "logits.npy")])]


def core_files() -> list[str]:
    """Every file Addendum 1 must freeze: lists, test lists, offsets, grids, the experiment's scripts and the code they
    run (rumooz_ml/*.py included), the tests, the scorer's inputs, every aug_arm file and every source / test file,
    and the reference runs."""
    lists = sorted({a[2] for a in ARMS.values() if a[2]} | {v[0] for v in TEST_SETS.values()})
    data = sorted(set(data_files_used()) | set(source_files_used()) | {p for ps in test_paths().values() for p in ps}
                  | {rc.rel_npz(r["npz_path"]) for r in dictionary_takes()})
    return list(dict.fromkeys(
        [*lists, GRID_YAML.relative_to(ROOT).as_posix(), REP_GRID_YAML.relative_to(ROOT).as_posix(), *SCRIPTS,
         *CODE_DEPS, *rumooz_ml_files(), "tests/test_arm.py", *INPUTS, DATA_MANIFEST.relative_to(ROOT).as_posix(),
         *[f"data/landmarks/{p}" for p in data],
         *ref_files()]))


def section(text: str, heading: str) -> str | None:
    """The text of the section whose heading LINE starts with `heading` (up to the next "## " line), or None.
    Line-start only (gap_common.section): a mention inside a sentence or a quoted block does not count."""
    t = text.replace("\r\n", "\n")
    m = re.search(rf"^{re.escape(heading)}\b.*$", t, re.M)
    if not m:
        return None
    return t[m.end():].split("\n## ", 1)[0]


def addendum(text: str) -> dict:
    out = {"files": {}, "ckpts": {}, "commit": None}
    sec = section(text, "## Addendum 1")
    if sec is None:
        return out
    out["files"] = dict(re.findall(r"^- `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    out["ckpts"] = dict(re.findall(r"^- ckpt `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    m = re.search(r"^- plan text frozen at commit `([0-9a-f]{7,40})`", sec, re.M)
    out["commit"] = m.group(1) if m else None
    return out


def paksign_addendum_ok(text: str) -> bool:
    sec = section(text, PAK_ADDENDUM)
    return sec is not None and "ARM_AUG_PLAN" in sec


def _git(args: list[str]) -> tuple[int, bytes]:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return r.returncode, r.stdout


def _body(t: str) -> str:
    """The plan text above its Addendum 1 heading line (line-start only)."""
    t = t.replace("\r\n", "\n")
    m = re.search(r"^## Addendum 1\b", t, re.M)
    return t[:m.start()] if m else t


def check_frozen(plan: Path | None = None, pak_plan: Path | None = None, root: Path = ROOT, git=_git,
                 core=core_files, console: Path | None = None) -> dict:
    """Refuse (SystemExit) unless the plan has an Addendum 1 heading line listing every core file with a matching hash,
    a plan-commit line whose text above Addendum 1 equals the current text, the checkpoint line(s) match the console
    log, and the PakSign plan has an Addendum 8 heading line whose section points here."""
    plan = Path(plan or PLAN)
    text = plan.read_text(encoding="utf-8") if plan.is_file() else ""
    if section(text, "## Addendum 1") is None:
        raise SystemExit("refusing to score: the plan has no Addendum 1 (freeze) yet")
    a = addendum(text)
    unlisted = [p for p in core() if p not in a["files"]]
    if unlisted:
        raise SystemExit(f"refusing to score: Addendum 1 does not freeze {len(unlisted)} core files: {unlisted[:5]}")
    bad = [p for p, h in a["files"].items() if not (root / p).is_file() or file_hash(root / p) != h]
    if bad:
        raise SystemExit(f"refusing to score: frozen files changed or missing: {bad[:10]}")
    if a["commit"] is None:
        raise SystemExit("refusing to score: Addendum 1 names no frozen plan commit")
    rc_, old = git(["show", f"{a['commit']}:{PLAN_REL}"])
    if rc_ or _body(old.decode("utf-8")) != _body(text):
        raise SystemExit(f"refusing to score: the plan text above Addendum 1 differs from commit {a['commit']}")
    pp = Path(pak_plan or PAK_PLAN)
    if not paksign_addendum_ok(pp.read_text(encoding="utf-8") if pp.is_file() else ""):
        raise SystemExit("refusing to score: the PakSign plan has no Addendum 8 pointing to ARM_AUG_PLAN.md")
    if a["ckpts"]:
        if console is None or not Path(console).is_file():
            raise SystemExit("refusing to score: Addendum 1 freezes a checkpoint; pass the fine-tuning --console log")
        log = Path(console).read_text(encoding="utf-8", errors="replace")
        for name, h in a["ckpts"].items():
            seen = re.findall(rf"checkpoint {re.escape(name)}: .*?\(sha256 ([0-9a-f]{{16}})\.\.\.\)", log)
            if not seen or any(x != h[:16] for x in seen):
                raise SystemExit(f"refusing to score: checkpoint {name} loaded with sha256 {seen}, frozen {h[:16]}")
    return a


def lf(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


def commit_problems(commit: str, files: dict[str, str], git=_git) -> list[str]:
    """A run's code commit is acceptable only if it is a clean, known commit at which every frozen file under
    scripts/, configs/, tests/ and rumooz_ml/ has its frozen hash (line endings normalised). -> problems."""
    if not commit or str(commit).endswith("-dirty") or commit in ("?", "unknown"):
        return [f"code commit {commit!r} is not a clean commit"]
    import hashlib

    rc_, _ = git(["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"])
    if rc_:
        return [f"code commit {commit!r} is not a commit of this repository"]
    bad = []
    for p, h in files.items():
        if not p.startswith(FROZEN_CODE_PREFIXES):
            continue
        r, out = git(["show", f"{commit}:{p}"])
        if r or bytes_hash(p, out) != h:
            bad.append(p)
    return [f"at code commit {commit}, {len(bad)} frozen code files differ or are absent: {bad[:5]}"] if bad else []


def local_guards(out: Path, frozen: dict, git=_git) -> list[str]:
    """Refusals before a real score (plan §7): a clean working tree (tracked files), both plans committed at HEAD as
    they are on disk, HEAD itself as frozen, and no earlier report in `out` (a grid is scored once)."""
    probs = []
    if git(["diff", "--quiet", "HEAD"])[0] != 0:
        probs.append("the working tree has changes to tracked files (commit or discard them first)")
    for p, rel in ((PLAN, PLAN_REL), (PAK_PLAN, PAK_PLAN_REL)):
        r, head = git(["show", f"HEAD:{rel}"])
        if r or lf(head) != lf(p.read_bytes() if p.is_file() else b""):
            probs.append(f"{rel} is not committed at HEAD as it is on disk (its addendum must be committed first)")
    if (Path(out) / "ARM.md").exists():
        probs.append(f"{Path(out) / 'ARM.md'} exists: this grid was already scored (a grid is scored once)")
    r, head = git(["rev-parse", "--short", "HEAD"])
    probs += commit_problems(head.decode().strip() if not r else "unknown", frozen.get("files", {}), git)
    return probs


def freeze_lines() -> list[str]:
    """The hash lines and the plan-commit line of Addendum 1 (the plan text must be committed as it is first)."""
    files = core_files()
    missing = [p for p in files if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit(f"cannot freeze: {len(missing)} files missing: {missing[:5]}")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", PLAN_REL], cwd=ROOT, capture_output=True).returncode == 0
    if not tracked or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", PLAN_REL], cwd=ROOT).returncode:
        raise SystemExit(f"cannot freeze: {PLAN_REL} is not committed as it is (commit the plan text first)")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    return [f"- `{p}` sha256 `{file_hash(ROOT / p)}`" for p in files] + [f"- plan text frozen at commit `{commit}`"]


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze-lines"]:
        print("\n".join(freeze_lines()))
    else:
        raise SystemExit("usage: python -I scripts/arm_common.py freeze-lines")
