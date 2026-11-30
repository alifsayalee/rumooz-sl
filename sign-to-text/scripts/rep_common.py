r"""HFAD replication signer person205 (the plan docs/ml/HFAD_REP_PLAN.md): the ONE place that names the arms, the
lists, the test sets, the counted sets, the decision constants and the freeze. Every rep_* script and
tests/test_rep.py import it, so a change to the plan is a change here (and Addendum 1's hashes then say so).

numpy / stdlib only (no torch): imported by the list makers, the scorer, the Kaggle builders and the tests.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "ml" / "HFAD_REP_PLAN.md"
PLAN_REL = "docs/ml/HFAD_REP_PLAN.md"         # its path in git (PLAN may be redirected by the tests)
PAK_PLAN = ROOT / "docs" / "ml" / "PAKSIGN_TEST_PLAN.md"
PAK_ADDENDUM = "## Addendum 6"           # the PakSign plan's dated addendum pointing here (plan §3)
LANDMARKS = ROOT / "data" / "landmarks"
GRID_YAML = ROOT / "configs" / "experiments" / "rep" / "rep_grid.yaml"
ST_GRID_YAML = ROOT / "configs" / "experiments" / "st" / "st_grid.yaml"
KAGGLE_LM_MANIFEST = ROOT / "kaggle_upload" / "rumooz-psl-landmarks" / "parts_manifest.json"
OUT = ROOT / "results" / "analysis_hfad_rep"
QC_TRIM = ROOT / "data" / "qc" / "hfad_rep" / "trim"

# ------------------------------------------------------------------------------------------- data (plan §1, §5)
P205_DIR = "hfad_rep/person205_front"      # under the landmarks root
TASKS_DIR = "tasks"                        # Tasks re-extraction of OUR videos: tasks/<legacy relative path>
SELECT = ROOT / "configs" / "rep_select.csv"
SAME_SIGN_CSV = ROOT / "results" / "analysis_hfad_rep" / "identity" / "p205_same_sign.csv"   # Stage 0 flags
SAME_SIGN_COL = "flag_vs_dictionary"       # -> rep_select.csv `same_sign` (same / variant / different)
SAME_SIGN_VALUES = ("same", "variant", "different")
SAME_SIGN_DEFAULT = "unreviewed"           # only if a word had no flag (rep_trim.py refuses that)
MIN_KEEP = 0.4                             # plan §5: a cut keeping under 40% of the clip -> whole clip (= st_trim)
TWO_HANDED_RATIO = 0.5                     # plan §6: two-handed if the less-moving wrist travels >= half as far

# ------------------------------------------------------------------------------------------- arms (plan §5)
# arm -> (shots, extra list name or None, extra list path or None). dup / pair reuse the Spreadthesign lists AND their
# extra_train names (st_dup / st_pair: the list hash includes the name), so they are the Spreadthesign runs.
ARMS = {
    "ctrl":   (2, None, None),
    "dup":    (2, "st_dup", "configs/st_dup_takes.csv"),
    "rep":    (2, "rep_train", "configs/rep_train.csv"),
    "pair":   (0, "st_pair", "configs/st_pair.csv"),
    "pair_t": (0, "rep_pair_t", "configs/rep_pair_t.csv"),
    "dup_t":  (0, "rep_dup_t", "configs/rep_dup_t.csv"),
    "rep_t":  (0, "rep_rep_t", "configs/rep_rep_t.csv"),
}
ARM_SOURCE = {"dup": ("psl_dictionary", "dictionary"), "rep": ("hfad_rep", "person205"),
              "pair": ("psl_dictionary", "dictionary"), "pair_t": ("psl_dictionary", "dictionary"),
              "dup_t": ("psl_dictionary", "dictionary"), "rep_t": ("hfad_rep", "person205")}
CLIPS_PER_WORD = {"rep": 1, "dup": 1, "pair": 2, "pair_t": 2, "dup_t": 3, "rep_t": 3}   # in the extra list
TRAINS_ON_P205 = ("rep", "rep_t")          # never scored on p205 / p205_cut (plan §3, §7)
REPRO_ARMS = ("ctrl", "dup", "pair")       # = the Spreadthesign run's arms of the same name (plan §7)
STAGE1_ARM = "ctrl"                        # plan §4: Stage 1 is read from the grid's own ctrl runs
SEEDS = (0, 1, 2, 3, 4, 5)
ST_REF_GRID = ROOT / "results" / "kaggle_alifsayali_rumooz-st-ft" / "results" / "st_grid"
ST_SHOTS = {"ctrl": 2, "dup": 2, "pair": 0}


def shots(arm: str) -> int:
    return ARMS[arm][0]


def stem(arm: str, seed: int) -> str:
    return f"{arm}__shots-{shots(arm)}__seed-{seed}"


# ------------------------------------------------------------------------------------------- test sets (plan §3)
# name -> (pairs CSV, subsets JSON or None, Example.source, signer_id, extractor, clips). `hfad` is the grid's main
# test set (eval.test_on: hfad, built from configs/test_pairs_100.csv; files <stem>__pred.csv); the others are
# eval.extra_test_sets (<stem>__<name>__pred.csv). The Tasks twins use source hfad / hassan (loader geometry).
TEST_SETS = {
    "hfad":     ("configs/test_pairs_100.csv", "configs/test_subsets.json", "hfad", "hfad_m1", "legacy", 100),
    "hassan":   ("configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json", "hassan", "hassan", "legacy", 41),
    "paksign":  ("configs/paksign_test.csv", None, "paksign", "paksign", "PakSign authors' Holistic", 273),
    "hfad_t":   ("configs/rep_test_hfad_t.csv", "configs/test_subsets.json", "hfad", "hfad_m1", "Tasks (ours)", 100),
    "hassan_t": ("configs/rep_test_hassan_t.csv", "configs/hassan_test_subsets.json", "hassan", "hassan",
                 "Tasks (ours)", 41),
    "p205":     ("configs/rep_test_p205.csv", None, "hfad_rep", "person205", "Tasks (maintainer)", 100),
    "p205_cut": ("configs/rep_test_p205_cut.csv", None, "hfad_rep", "person205", "Tasks (maintainer), cut", 100),
}
TESTS = tuple(TEST_SETS)
EXPECTED_N = {t: v[5] for t, v in TEST_SETS.items()}       # plan §7: no silently smaller test set
LEGACY_TESTS = ("hfad", "hassan", "paksign")
SUFFIX = {t: ("" if t == "hfad" else f"__{t}") for t in TESTS}          # grid files (as train_grid writes them)
TWINS = {"hfad_t": "hfad", "hassan_t": "hassan", "p205_cut": "p205"}   # same clips: never averaged as separate people
P205_TESTS = ("p205", "p205_cut")
# person205's clean subset (coordinator, after Stage 0): exactly the words flagged `same` against the dictionary in
# rep_select.csv's same_sign column (46 words); p205 / p205_cut top-1 is reported on all 100 words and on these.
P205_CLEAN_FLAG = "same"

# ------------------------------------------------------------------------------------------- rules (plan §4, §6)
Z = 1.645
N_BOOT = 10000
BOOT_SEED = 0
POWER_K = 2.49                             # plan §4: smallest reliably detected effect = 2.49 SE (80% power)
COUNTED = {"q3": ("hassan", "paksign"), "q5": ("hassan_t", "paksign")}  # plan §6: HFAD never counts
SEPARATE = {"q3": "hfad", "q5": "hfad_t"}  # reported separately: "same dictionary as the added signer"
CONTRASTS = {"q3": ("rep", "dup"), "q5": ("rep_t", "dup_t")}
FLOOR = {"q3": 0.000420, "q5": 0.000522}  # plan §6: seed-noise floors on the two-set summary (none per test set)
Q1_PAIRS = (("hfad_t", "hfad"), ("hassan_t", "hassan"))    # (Tasks set, legacy set), paired by clip; no floor
Q4_TASKS_GROUP = ("hfad_t", "hassan_t", "p205")
Q4_OLD_GROUP = ("hfad", "hassan", "paksign")


# ------------------------------------------------------------------------------------------- small helpers

def text_sha256(path: Path) -> str:
    """SHA-256 with CRLF -> LF, as st_stats.text_sha256 / paksign_eval.text_sha256 (every earlier freeze)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel_npz(p: str) -> str:
    """'data/landmarks/hassan/x.npz' / 'landmarks/hassan/x.npz' / 'hassan/x.npz' -> 'hassan/x.npz'
    (as rumooz_ml.extra_tests.resolve_npz, relative to the landmarks root)."""
    return re.sub(r"^(data/)?landmarks/", "", str(p).replace("\\", "/"))


def raw_to_rel(p: str) -> str:
    """'data/raw/hfad/x.mp4' -> 'hfad/x.npz' (as rumooz_ml.dataset.raw_to_npz)."""
    p = re.sub(r"^(data/)?raw/", "", str(p).replace("\\", "/"))
    return p.rsplit(".", 1)[0] + ".npz"


def to_tasks(rel: str) -> str:
    """Legacy relative path -> its Tasks re-extraction (same file name, same frames): 'hfad/x.npz' -> 'tasks/hfad/x.npz'."""
    rel = rel_npz(rel)
    assert not rel.startswith(TASKS_DIR + "/"), rel
    return f"{TASKS_DIR}/{rel}"


def read_rows(path: str | Path) -> list[dict]:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    with open(p, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]


def test_rows(t: str) -> list[dict]:
    """The clips of one test set as pairs_csv rows (word_id, english_label, npz_path relative to the landmarks root,
    start_frame, end_frame). hfad comes from configs/test_pairs_100.csv (the grid's eval.test_on)."""
    if t == "hfad":
        return [{"word_id": r["word_id"], "english_label": r["english_label"], "npz_path": raw_to_rel(r["hfad_path"]),
                 "start_frame": "", "end_frame": ""} for r in read_rows(TEST_SETS[t][0]) if r.get("hfad_path")]
    return [dict(r, npz_path=rel_npz(r["npz_path"])) for r in read_rows(TEST_SETS[t][0])]


def test_paths() -> dict[str, list[str]]:
    """Full relative path (under the landmarks root) of every clip of the seven test sets, in CSV order."""
    return {t: [r["npz_path"] for r in test_rows(t)] for t in TESTS}


def list_paths(arm: str) -> list[str]:
    return [rel_npz(r["npz_path"]) for r in read_rows(ARMS[arm][2])] if ARMS[arm][2] else []


def scored_tests(arm: str) -> tuple[str, ...]:
    return tuple(t for t in TESTS if not (t in P205_TESTS and arm in TRAINS_ON_P205))


def data_files_used() -> list[str]:
    """Every person205 and Tasks file the lists and test sets use (relative to the landmarks root), sorted."""
    used = set()
    for arm in ARMS:
        used |= {p for p in list_paths(arm) if p.startswith((P205_DIR + "/", TASKS_DIR + "/"))}
    for t in TESTS:
        used |= {p for p in test_paths()[t] if p.startswith((P205_DIR + "/", TASKS_DIR + "/"))}
    return sorted(used)


def npz_frames(path: Path) -> tuple[int, dict, object]:
    """(frames, meta, t_ms or None) of an npz without loading torch."""
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        n = int(z["lm"].shape[0])
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        t = z["t_ms"].astype(np.float64) if "t_ms" in z.files else None
    return n, meta, t


def twin_problems(paths: list[str], lm_root: Path = LANDMARKS) -> list[str]:
    """Problems of Tasks files against their legacy twins (empty = fine), plan §5: the same number of frames, width,
    height and fps, and the same time base: t_ms absent in both files, or the identical array in both (the loader uses
    t_ms when present and frame / fps otherwise, so anything else would resample the twins differently)."""
    import numpy as np

    bad = []
    for p in sorted(set(paths)):
        if not p.startswith(TASKS_DIR + "/"):
            continue
        tp, lp = lm_root / p, lm_root / p[len(TASKS_DIR) + 1:]
        if not tp.is_file():
            bad.append(f"missing {p}")
            continue
        (nt, mt, tt), (nl, ml, tl) = npz_frames(tp), npz_frames(lp)
        if nt != nl:
            bad.append(f"{p}: {nt} frames, legacy {nl}")
            continue
        geo = [k for k in ("width", "height") if not mt.get(k) or int(mt.get(k)) != int(ml.get(k) or 0)]
        if not mt.get("fps") or abs(float(mt["fps"]) - float(ml.get("fps") or 0)) > 1e-6:
            geo.append("fps")
        if geo:
            bad.append(f"{p}: {geo} missing or not the legacy file's ({[mt.get(k) for k in geo]} vs "
                       f"{[ml.get(k) for k in geo]})")
        if (tt is None) != (tl is None):
            bad.append(f"{p}: t_ms {'absent' if tt is None else 'present'} but {'absent' if tl is None else 'present'} "
                       f"in the legacy file")
        elif tt is not None and not np.array_equal(tt, tl):
            bad.append(f"{p}: t_ms differs from the legacy file's (max |diff| "
                       f"{float(np.max(np.abs(tt - tl))) if len(tt) == len(tl) else float('nan'):.3g} ms)")
    return bad


# ------------------------------------------------------------------------------------------- freeze (plan §7)

def grid_checkpoint() -> str:
    import yaml

    g = yaml.safe_load(GRID_YAML.read_text(encoding="utf-8"))
    ck = {c["ckpt"] for c in g["conditions"].values()}
    if ck != {"joint_stgcn/joint_stgcn.ckpt"}:
        raise SystemExit(f"refusing: the grid's conditions use checkpoints {sorted(ck)}, the plan says J")
    return next(iter(ck))


def st_reference_files() -> list[str]:
    """The Spreadthesign run's saved outputs the gates compare with: ctrl / dup / pair, seeds 0-5, the run JSON and
    logits / predictions on hfad, hassan and paksign."""
    d = ST_REF_GRID.relative_to(ROOT).as_posix()
    return [f"{d}/{a}__shots-{ST_SHOTS[a]}__seed-{s}{x}" for a in REPRO_ARMS for s in SEEDS
            for x in (".json", *[f"{SUFFIX[t]}__{k}" for t in LEGACY_TESTS for k in ("pred.csv", "logits.npy")])]


def _glob(rel: str, pat: str) -> list[str]:
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / rel).glob(pat) if p.is_file())


SCRIPTS = ["scripts/rep_common.py", "scripts/rep_trim.py", "scripts/rep_make_sets.py", "scripts/rep_stage1.py",
           "scripts/rep_stats.py", "scripts/rep_kaggle_kernels.py", "scripts/rep_kaggle_run.py",
           "scripts/hfad_rep_to_npz.py"]


def tasks_scripts() -> list[str]:
    """Every script under scripts/ with "tasks" in its name (the Tasks extraction and its time-base step)."""
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").rglob("*tasks*.py"))


def freeze_files() -> list[str]:
    """Every file Addendum 1 records (repo-relative, forward slashes), plan §7: the lists and test lists, the select
    CSV, the new scripts (with hfad_rep_to_npz.py and the Tasks extraction script), the grid, the tests, the 100
    person205 files and their manifest, every Tasks file used, the MediaPipe .task model, the downloaded release
    archive, the Stage 0 outputs (if present), the trim plots and the Spreadthesign reference files; plus the other
    inputs the scorer reads (test-set CSVs and subsets, split overrides, extra variants, the Kaggle landmark manifest)."""
    lists = sorted({a[2] for a in ARMS.values() if a[2]} | {v[0] for v in TEST_SETS.values()})
    fixed = ["configs/rep_select.csv", *lists, *SCRIPTS, *tasks_scripts(), GRID_YAML.relative_to(ROOT).as_posix(), "tests/test_rep.py"]
    inputs = ["configs/test_subsets.json", "configs/hassan_test_subsets.json", "configs/split_overrides.csv",
              "configs/extra_variants.csv", KAGGLE_LM_MANIFEST.relative_to(ROOT).as_posix(),
              f"data/landmarks/{P205_DIR}/manifest.csv"]
    data = [f"data/landmarks/{p}" for p in data_files_used()]
    other = (_glob("models/mediapipe", "*.task") + _glob("data/external/hfad_replications/person205_front_raw", "*")
             + [SAME_SIGN_CSV.relative_to(ROOT).as_posix(),
                "results/analysis_hfad_rep/identity/tasks_identity_verdicts.csv"]
             + _glob("results/analysis_hfad_rep/identity", "*") + _glob("data/qc/hfad_rep/trim", "*.png"))
    return list(dict.fromkeys(fixed + inputs + data + other + st_reference_files()))


def core_files() -> list[str]:
    """The files Addendum 1 must list whatever else it lists (fixed names, never a glob, so a file added later to a
    globbed folder cannot make the scorer refuse): the lists and test lists, the select CSV, the grid, the experiment's
    scripts (scorer, common, list makers, trim, Kaggle scripts, dry check, converter), the tests, the scorer's other
    inputs, and the data files and Spreadthesign reference files those frozen lists name."""
    lists = sorted({a[2] for a in ARMS.values() if a[2]} | {v[0] for v in TEST_SETS.values()})
    inputs = ["configs/test_subsets.json", "configs/hassan_test_subsets.json", "configs/split_overrides.csv",
              "configs/extra_variants.csv", KAGGLE_LM_MANIFEST.relative_to(ROOT).as_posix()]
    return list(dict.fromkeys(["configs/rep_select.csv", *lists, GRID_YAML.relative_to(ROOT).as_posix(), *SCRIPTS,
                               "tests/test_rep.py", *inputs, *[f"data/landmarks/{p}" for p in data_files_used()],
                               *st_reference_files()]))


def addendum(text: str) -> dict:
    """Addendum 1 -> {"files": {path: sha256}, "ckpts": {name: sha256}, "commit": str|None}."""
    out = {"files": {}, "ckpts": {}, "commit": None}
    if "## Addendum 1" not in text:
        return out
    sec = text.split("## Addendum 1", 1)[1].split("\n## ", 1)[0]
    out["files"] = dict(re.findall(r"^- `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    out["ckpts"] = dict(re.findall(r"^- ckpt `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    m = re.search(r"^- plan text frozen at commit `([0-9a-f]{7,40})`", sec, re.M)
    out["commit"] = m.group(1) if m else None
    return out


def paksign_addendum_ok(text: str) -> bool:
    """The PakSign plan's Addendum 6 section (up to the next "## " heading) points to this plan."""
    if PAK_ADDENDUM not in text:
        return False
    return "HFAD_REP_PLAN" in text.split(PAK_ADDENDUM, 1)[1].split("\n## ", 1)[0]


def freeze_lines() -> list[str]:
    """The hash lines and the plan-commit line of Addendum 1 (the plan text must be committed as it is)."""
    files = freeze_files()
    missing = [p for p in files if not (ROOT / p).is_file()]
    for what, pat in (("models/mediapipe/*.task", "models/mediapipe"),
                      ("the release archive", "data/external/hfad_replications/person205_front_raw"),
                      ("the trim plots", "data/qc/hfad_rep/trim")):
        if not any(p.startswith(pat + "/") for p in files):
            missing.append(what)
    if missing:
        raise SystemExit(f"cannot freeze: {len(missing)} files missing: {missing[:5]}")
    rel = PLAN.relative_to(ROOT).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    if not tracked or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
        raise SystemExit(f"cannot freeze: {rel} is not committed as it is (commit the plan text first)")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    return [f"- `{p}` sha256 `{text_sha256(ROOT / p)}`" for p in files] + [f"- plan text frozen at commit `{commit}`"]


def check_frozen(plan: Path | None = None, console: Path | None = None) -> dict:
    """Refuse (SystemExit) unless Addendum 1 exists, lists every core file (core_files: fixed names; the globbed
    extras of freeze_files are checked when listed, but a file added to a globbed folder later does not matter), every
    file it lists exists and matches its hash, the plan text above Addendum 1 equals the frozen commit's, and the PakSign plan has its Addendum 6."""
    plan = Path(plan or PLAN)
    text = plan.read_text(encoding="utf-8") if plan.is_file() else ""
    if "## Addendum 1" not in text:
        raise SystemExit("refusing to score: the plan has no Addendum 1 (freeze) yet")
    a = addendum(text)
    unlisted = [p for p in core_files() if p not in a["files"]]
    if unlisted:
        raise SystemExit(f"refusing to score: Addendum 1 does not freeze {len(unlisted)} core files: {unlisted[:5]}")
    bad = [p for p, h in a["files"].items() if not (ROOT / p).is_file() or text_sha256(ROOT / p) != h]
    if bad:
        raise SystemExit(f"refusing to score: frozen files changed or missing: {bad[:10]}")
    if a["commit"] is None:
        raise SystemExit("refusing to score: Addendum 1 names no frozen plan commit")
    old = subprocess.run(["git", "show", f"{a['commit']}:{PLAN_REL}"], cwd=ROOT,
                         capture_output=True)
    body = lambda t: t.replace("\r\n", "\n").split("\n## Addendum 1", 1)[0]  # noqa: E731
    if old.returncode or body(old.stdout.decode("utf-8")) != body(text):
        raise SystemExit(f"refusing to score: the plan text above Addendum 1 differs from commit {a['commit']}")
    if not paksign_addendum_ok(PAK_PLAN.read_text(encoding="utf-8")):
        raise SystemExit(f"refusing to score: the PakSign plan has no {PAK_ADDENDUM[3:]} pointing to HFAD_REP_PLAN.md")
    if a["ckpts"]:
        if console is None or not Path(console).exists():
            raise SystemExit("refusing to score: Addendum 1 freezes a checkpoint; pass the fine-tuning --console log")
        log = Path(console).read_text(encoding="utf-8", errors="replace")
        for name, h in a["ckpts"].items():
            seen = re.findall(rf"checkpoint {re.escape(name)}: .*?\(sha256 ([0-9a-f]{{16}})\.\.\.\)", log)
            if not seen or any(s != h[:16] for s in seen):
                raise SystemExit(f"refusing to score: checkpoint {name} loaded with sha256 {seen}, frozen {h[:16]}")
    print(f"freeze check ok ({len(a['files'])} files, {len(a['ckpts'])} checkpoints, plan commit {a['commit']})")
    return a


def code_commit_problems(commit: str, files: dict[str, str]) -> list[str]:
    """plan §7 fallback: the runs' code commit is 'as frozen' if it is a clean commit (no '-dirty') at which every
    frozen file under scripts/, configs/ and tests/ has its frozen hash. -> problems (empty = fine)."""
    if not commit or commit.endswith("-dirty") or commit in ("?", "unknown"):
        return [f"code commit {commit!r} is not a clean commit"]
    bad = []
    for p, h in files.items():
        if not p.startswith(("scripts/", "configs/", "tests/")):
            continue
        r = subprocess.run(["git", "show", f"{commit}:{p}"], cwd=ROOT, capture_output=True)
        if r.returncode or hashlib.sha256(r.stdout.replace(b"\r\n", b"\n")).hexdigest() != h:
            bad.append(p)
    return [f"at code commit {commit}, {len(bad)} frozen files differ or are absent: {bad[:5]}"] if bad else []


def hand_presence(t: str, lm_root: Path = LANDMARKS) -> dict:
    """plan §4: share of frames with the left / right hand found, overall, at rest (both pose wrists below their
    elbows, as st_trim.rest_share; frames without pose count as rest) and while raised, pooled over the frames of the
    test set's clips (their start / end range, else the whole clip), from the frozen test files. No model."""
    import numpy as np

    n = {"all": 0, "rest": 0, "raised": 0}
    lh = {"all": 0, "rest": 0, "raised": 0}
    rh = {"all": 0, "rest": 0, "raised": 0}
    for r in test_rows(t):
        with np.load(lm_root / r["npz_path"], allow_pickle=False) as z:
            lm = z["lm"][:, :75, :2].astype(np.float32)
        s = int(r["start_frame"]) if str(r.get("start_frame", "")).strip() else 0
        e = int(r["end_frame"]) if str(r.get("end_frame", "")).strip() else len(lm) - 1
        lm = lm[s:e + 1]
        with np.errstate(invalid="ignore"):
            up = np.nan_to_num(((lm[:, 15, 1] < lm[:, 13, 1]) | (lm[:, 16, 1] < lm[:, 14, 1])).astype(float)) > 0
        fl = ~np.isnan(lm[:, 33:54, 0]).all(1)
        fr = ~np.isnan(lm[:, 54:75, 0]).all(1)
        for k, m in (("all", np.ones(len(lm), bool)), ("rest", ~up), ("raised", up)):
            n[k] += int(m.sum())
            lh[k] += int((fl & m).sum())
            rh[k] += int((fr & m).sum())
    return {"clips": len(test_rows(t)), "frames": n,
            **{f"{side}_{k}": (h[k] / n[k] if n[k] else float("nan")) for side, h in (("left", lh), ("right", rh))
               for k in n}}
