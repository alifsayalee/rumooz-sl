r"""Frozen scorer of the plan docs/ml/HFAD_REP12_PLAN.md (the final look, or the Stage 1 kernel), from the Kaggle grid's
own runs. Design (signers, roles, K, rotation, arms, test sets): scripts/rep12_common.design; lists:
scripts/rep12_make_sets.py. Per-clip metrics and the run / hash helpers are scripts/rep_stats.py's (imported,
read-only).

    .venv\Scripts\python -I scripts\rep12_stats.py --grid <kernel output>\results\rep12_grid --addendum "## Addendum 1" --console <log>
    .venv\Scripts\python -I scripts\rep12_stats.py --mode stage1 --grid <...>\results\rep12_stage1 --addendum "## Addendum 1" --console <log>
    .venv\Scripts\python -I scripts\rep12_stats.py --freeze-lines [--mode stage1]      # the hash lines of the Addendum

GATES (in this order; a gate that stops prints and writes NO metric of the grid):
 1. freeze: the named Addendum heading LINE exists, lists every core file with a matching hash (binary raw, text
    CRLF -> LF), names the plan commit whose text above the first Addendum equals today's text (the frozen-text gate
    of arm_common.check_frozen), the checkpoint in the console log is the frozen one; look only: the PakSign plan
    has its Addendum (rep12_common.PAK_ADDENDUM) pointing here; the working tree is clean, both plans are committed
    as on disk, HEAD is a clean commit with every frozen code file as frozen, no earlier report in the output folder.
 2. design: configs/rep12_sets.json (stage1: rep12_stage1_sets.json) equals the design recomputed from the roles and
    intake files; every list, test list and the grid YAML equal their recomputation (rep12_make_sets.check).
 3. leak guard (plan §11): by (test set, full relative path) and by person against the roles file and groups.
 4. runs: every expected file present; every run trained on exactly its frozen list (clip-name multiset, counts
    n_train = 191 + 100K for dup_K / rep_K / one_K, extra_train_hash), scored exactly the frozen clips of every test
    set (count, words, frames, test-set hash, data hash), recorded top-1 / top-5 consistent with its logits (the
    message never shows a value); copied runs (byte-identical logits) and non-finite logits refused; one set of
    settings; every run's code commit clean and as frozen.
 5. reproduction: ctrl seeds 0-5 against the person205 grid's ctrl (hfad, hassan, paksign, p205; stage1: hfad, p205).
    exact, or "approximate" (logits differ, everything else as frozen), else stop.
THEN (plan §6): R1 levels of ctrl per held-out person and the family mean (headline WITHOUT person205, and with him),
crossed (words x people) interval; R2 = rep_K - dup_K on Hassan + PakSign (floor 0.000420, both sets); R3 = rep_K -
one_K and R4 = rep_K - dup_K on the held-out replication people (floor 0.000265; a verdict only with >= 3 counted
people, else descriptive); the role rule; rep_K - ctrl; per set / per person tables; splits by same-sign flag and by
one- / two-handed word; hand presence; HFAD levels ("same dictionary as the added signers").
SE = sqrt(SE_boot^2 + max(seed variance, floor) / 6); crossed bootstrap, 10,000 replicates, seed 0: the 100 word ids
drawn once per replicate and applied to every test set; PakSign's 5 people and the counted held-out replication people
drawn with replacement. Writes results/analysis_hfad_rep12/<mode>/REP12.md, rep12_results.json, rep12_levels.csv
(aggregates only: no per-clip PakSign number is written anywhere).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rep12_common as rc  # noqa: E402
import rep12_make_sets as ms  # noqa: E402
import rep_stats as rs  # noqa: E402  (clip_metrics, stack, pairs_csv_hash, data_hash_candidates, ...; read-only)

PAK, PAK_SIGNERS = rs.PAK, rs.PAK_SIGNERS
RUN_FILE = re.compile(r"__shots-\d+__seed-\d+")
REPORT = "REP12.md"
REF_TESTS = {"look": ("hfad", "hassan", "paksign", "p205"), "stage1": ("hfad", "p205")}
SAME_DICT = "same dictionary as the added signers"
SCRIPTS = ["scripts/rep12_common.py", "scripts/rep12_make_sets.py", "scripts/rep12_stats.py",
           "scripts/rep12_kaggle_kernels.py", "scripts/rep12_kaggle_run.py", "scripts/rep12_fix_glitches.py",
           "scripts/rep12_trim.py"]
CODE_DEPS = ["scripts/rep_common.py", "scripts/rep_stats.py", "scripts/rep_trim.py", "scripts/train_grid.py",
             "scripts/kaggle_preflight.py", "scripts/paksign_kaggle_run.py", "scripts/st_kaggle_run.py",
             "scripts/m6_kaggle_kernels.py"]
TESTS_FILES = ["tests/test_rep12.py", "tests/test_rep12_fix.py"]
INPUTS = ["configs/st_pair.csv", "configs/test_pairs_100.csv", "configs/test_subsets.json",
          "configs/hassan_test_pairs.csv", "configs/hassan_test_subsets.json", "configs/paksign_test.csv",
          "configs/rep_test_p205.csv", "configs/rep_select.csv", "configs/split_overrides.csv",
          "configs/extra_variants.csv", "configs/rep12_roles.csv", "configs/rep12_intake.csv"]
FROZEN_CODE_PREFIXES = ("scripts/", "configs/", "tests/", "rumooz_ml/")


class Gate(SystemExit):
    """A gate stopped the scorer. Its message never holds a metric of the grid."""


# ---------------------------------------------------------------------------------------------- freeze (plan §11)

def _git(args: list[str]) -> tuple[int, bytes]:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return r.returncode, r.stdout


def section(text: str, heading: str) -> str | None:
    """Text of the section whose heading LINE starts with `heading` (up to the next "## " line), or None."""
    t = text.replace("\r\n", "\n")
    m = re.search(rf"^{re.escape(heading)}\b.*$", t, re.M)
    return None if not m else t[m.end():].split("\n## ", 1)[0]


def body(text: str) -> str:
    """The plan text above its FIRST Addendum heading line (the frozen text)."""
    t = text.replace("\r\n", "\n")
    m = re.search(r"^## Addendum \d+\b", t, re.M)
    return t[:m.start()] if m else t


def addendum(text: str, heading: str) -> dict:
    out = {"files": {}, "ckpts": {}, "commit": None}
    sec = section(text, heading)
    if sec is None:
        return out
    out["files"] = dict(re.findall(r"^- `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    out["ckpts"] = dict(re.findall(r"^- ckpt `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    m = re.search(r"^- plan text frozen at commit `([0-9a-f]{7,40})`", sec, re.M)
    out["commit"] = m.group(1) if m else None
    return out


def rel(p: Path) -> str:
    p = Path(p)
    return p.relative_to(rc.ROOT).as_posix() if p.is_relative_to(rc.ROOT) else p.as_posix()


def data_files(d: dict) -> list[str]:
    """Every npz the lists and test sets use (relative to the landmarks root), with the 2-shot dictionary takes."""
    used = {rc.rel_npz(r["npz_path"]) for r in rc.dictionary_takes()}
    for a in d["arms"].values():
        if a["list"]:
            used |= {rc.rel_npz(r["npz_path"]) for r in rc.list_rows(a["list"])}
    for t in d["test_sets"]:
        used |= {r["npz_path"] for r in rc.test_rows_of(d, t)}
    return sorted(used)


def ref_files(d: dict) -> list[str]:
    g = rel(rc.REF_GRID)
    return [f"{g}/{rc.stem('ctrl', s)}{x}" for s in rc.SEEDS
            for x in (".json", *[f"{rc.suffix(t)}__{k}" for t in REF_TESTS[d["mode"]] for k in ("pred.csv", "logits.npy")])]


def replication_signers(d: dict) -> list[tuple[str, str]]:
    """(code, angle) of every replication signer whose repaired copies the lists or tests use."""
    out = {(t["code"], t["angle"]) for t in d["train"]}
    ang = {s["code"]: s["angle"] for s in d["signers"]}
    out |= {(c, ang[c]) for p in d["people"] for c in p["members"] if c != rc.P205}
    return sorted(out)


def core_files(d: dict) -> list[str]:
    """Every file the look's (or Stage 1's) Addendum must freeze for the scorer to run."""
    lists = [a["list"] for a in d["arms"].values() if a["list"]]
    tests = sorted({ts["csv"] for ts in d["test_sets"].values()} | {ts["subsets"] for ts in d["test_sets"].values()
                                                                    if ts["subsets"]})
    sel = [f"configs/rep12_select_{rc.tag(t['code'], t['angle'])}.csv" for t in d["train"]]
    glitch = [f"data/landmarks/{rc.FIXED_DIR}/{rc.tag(c, a)}/glitch_manifest.csv" for c, a in replication_signers(d)]
    flags = [f"results/analysis_hfad_rep12/{rc.tag(c, a)}/same_sign_flags.csv" for c, a in replication_signers(d)
             if c in {m for p in d["people"] for m in p["members"]}]
    rumooz = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "rumooz_ml").glob("*.py"))
    return list(dict.fromkeys(
        [*lists, *tests, rel(rc.RECORD[d["mode"]]), rel(rc.GRID_YAML[d["mode"]]), rel(rc.REP_GRID_YAML), *sel,
         *glitch, *flags, *SCRIPTS, *CODE_DEPS, *rumooz, *TESTS_FILES, *INPUTS, rel(rc.KAGGLE_LM_MANIFEST),
         *[f"data/landmarks/{p}" for p in data_files(d)], *ref_files(d)]))


def check_frozen(d: dict, heading: str, plan: Path | None = None, pak_plan: Path | None = None, root: Path = ROOT,
                 git=_git, core=None, console: Path | None = None) -> dict:
    plan = Path(plan or rc.PLAN)
    text = plan.read_text(encoding="utf-8") if plan.is_file() else ""
    if not heading or section(text, heading) is None:
        raise Gate(f"refusing to score: the plan has no {heading!r} heading line (the freeze of this kernel)")
    a = addendum(text, heading)
    unlisted = [p for p in (core or core_files)(d) if p not in a["files"]]
    if unlisted:
        raise Gate(f"refusing to score: {heading} does not freeze {len(unlisted)} core files: {unlisted[:5]}")
    bad = [p for p, h in a["files"].items() if not (root / p).is_file() or rc.file_hash(root / p) != h]
    if bad:
        raise Gate(f"refusing to score: frozen files changed or missing: {bad[:10]}")
    if a["commit"] is None:
        raise Gate(f"refusing to score: {heading} names no frozen plan commit")
    code, old = git(["show", f"{a['commit']}:{rc.PLAN_REL}"])
    if code or body(old.decode("utf-8")) != body(text):
        raise Gate(f"refusing to score: the plan text above its first Addendum differs from commit {a['commit']}")
    if d["mode"] == "look":
        pp = Path(pak_plan or rc.PAK_PLAN)
        sec = section(pp.read_text(encoding="utf-8") if pp.is_file() else "", rc.PAK_ADDENDUM)
        if sec is None or "HFAD_REP12_PLAN" not in sec:
            raise Gate(f"refusing to score: the PakSign plan has no {rc.PAK_ADDENDUM[3:]} pointing to HFAD_REP12_PLAN.md")
    if a["ckpts"]:
        if console is None or not Path(console).is_file():
            raise Gate("refusing to score: the Addendum freezes a checkpoint; pass the --console log")
        log = Path(console).read_text(encoding="utf-8", errors="replace")
        for name, h in a["ckpts"].items():
            seen = re.findall(rf"checkpoint {re.escape(name)}: .*?\(sha256 ([0-9a-f]{{16}})\.\.\.\)", log)
            if not seen or any(x != h[:16] for x in seen):
                raise Gate(f"refusing to score: checkpoint {name} loaded with sha256 {seen}, frozen {h[:16]}")
    return a


def bytes_hash(path: str, b: bytes) -> str:
    return hashlib.sha256(b if path.lower().endswith(rc.BINARY_SUFFIXES) else b.replace(b"\r\n", b"\n")).hexdigest()


def commit_problems(commit: str, files: dict[str, str], git=_git) -> list[str]:
    """A run's code commit is acceptable only if it is a clean, known commit at which every frozen file under
    scripts/, configs/, tests/ and rumooz_ml/ has its frozen hash. -> problems."""
    if not commit or str(commit).endswith("-dirty") or commit in ("?", "unknown"):
        return [f"code commit {commit!r} is not a clean commit"]
    if git(["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"])[0]:
        return [f"code commit {commit!r} is not a commit of this repository"]
    bad = []
    for p, h in files.items():
        if p.startswith(FROZEN_CODE_PREFIXES):
            code, out = git(["show", f"{commit}:{p}"])
            if code or bytes_hash(p, out) != h:
                bad.append(p)
    return [f"at code commit {commit}, {len(bad)} frozen code files differ or are absent: {bad[:5]}"] if bad else []


def local_guards(out: Path, frozen: dict, git=_git) -> list[str]:
    """A clean working tree, both plans committed at HEAD as on disk, HEAD as frozen, no earlier report in `out`."""
    probs = []
    if git(["diff", "--quiet", "HEAD"])[0] != 0:
        probs.append("the working tree has changes to tracked files (commit or discard them first)")
    for p, r in ((rc.PLAN, rc.PLAN_REL), (rc.PAK_PLAN, rc.PAK_PLAN_REL)):
        code, head = git(["show", f"HEAD:{r}"])
        disk = p.read_bytes() if p.is_file() else b""
        if code or head.replace(b"\r\n", b"\n") != disk.replace(b"\r\n", b"\n"):
            probs.append(f"{r} is not committed at HEAD as it is on disk (its addendum must be committed first)")
    if (Path(out) / REPORT).exists():
        probs.append(f"{Path(out) / REPORT} exists: this grid was already scored (a grid is scored once)")
    code, head = git(["rev-parse", "--short", "HEAD"])
    probs += commit_problems(head.decode().strip() if not code else "unknown", frozen, git)
    return probs


def freeze_lines(d: dict) -> list[str]:
    files = core_files(d)
    missing = [p for p in files if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit(f"cannot freeze: {len(missing)} files missing: {missing[:5]}")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rc.PLAN_REL], cwd=ROOT, capture_output=True)
    if tracked.returncode or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rc.PLAN_REL], cwd=ROOT).returncode:
        raise SystemExit(f"cannot freeze: {rc.PLAN_REL} is not committed as it is (commit the plan text first)")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    return [f"- `{p}` sha256 `{rc.file_hash(ROOT / p)}`" for p in files] + [f"- plan text frozen at commit `{commit}`"]


# ---------------------------------------------------------------------------------------------- design and lists

def design_problems(d: dict, record: Path) -> list[str]:
    """The frozen design record equals the design recomputed from the roles and intake files."""
    if not Path(record).is_file():
        return [f"{record} not found (run scripts/rep12_make_sets.py)"]
    old = json.loads(Path(record).read_text(encoding="utf-8"))
    return [] if old == json.loads(json.dumps(d)) else [f"{Path(record).name} differs from the design recomputed "
                                                        f"from the roles and intake files"]


def lists_on_disk(d: dict) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    train = {a: rc.list_rows(s["list"]) for a, s in d["arms"].items() if s["list"]}
    tests = {t: rc.test_rows_of(d, t) for t in d["test_sets"]}
    return train, tests


def grid_problems(d: dict) -> list[str]:
    """The grid YAML on disk equals the one rep12_make_sets.py builds (the person205 grid with only name, out_dir,
    conditions and extra test sets changed; ctrl unchanged; every condition on checkpoint J)."""
    import yaml

    p = rc.GRID_YAML[d["mode"]]
    if not p.is_file():
        return [f"{p} not found"]
    g = yaml.safe_load(p.read_text(encoding="utf-8"))
    want = ms.grid_dict(d)
    probs = [] if g == want else [f"{p.name} differs from its recomputation"]
    r = yaml.safe_load(rc.REP_GRID_YAML.read_text(encoding="utf-8"))
    if json.loads(json.dumps(g.get("conditions", {}).get("ctrl"))) != json.loads(json.dumps(r["conditions"]["ctrl"])):
        probs.append("ctrl differs from the person205 grid's ctrl")
    if {c.get("ckpt") for c in g.get("conditions", {}).values()} != {rc.CKPT}:
        probs.append("a condition is not on checkpoint J")
    return probs


# ---------------------------------------------------------------------------------------------- hashes

def _sizes(lm_root: Path, kaggle_manifest: Path):
    return rs._size_fns(lm_root, kaggle_manifest)


def list_hashes(d: dict, arm: str, lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> set:
    """The extra_train_hash values the frozen list of `arm` can give (rep_stats.list_hashes): CSV LF or CRLF; npz
    sizes local or, for the dictionary files, the Kaggle (face-stripped) copy's. Replication files reach Kaggle
    unchanged."""
    a = d["arms"][arm]
    raw = rc.resolve(a["list"]).read_bytes().replace(b"\r\n", b"\n")
    paths = [rc.rel_npz(r["npz_path"]) for r in rc.list_rows(a["list"])]
    out = set()
    for size in _sizes(lm_root, kaggle_manifest):
        names = [(Path(p).name, size(p)) for p in paths]
        for b in (raw, raw.replace(b"\n", b"\r\n")):
            out.add(rs.pairs_csv_hash(a["extra_name"], b, names))
    return out


def test_hash_candidates(d: dict, lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST) -> dict:
    """{extra test set: the hashes rumooz_ml.extra_tests.load_test_set gives its frozen list} (rep_stats rule)."""
    out = {}
    for t in d["test_sets"]:
        if t == "hfad":
            continue
        raw = rc.resolve(d["test_sets"][t]["csv"]).read_bytes().replace(b"\r\n", b"\n")
        paths = [r["npz_path"] for r in rc.test_rows_of(d, t)]
        cands = set()
        for size in _sizes(lm_root, kaggle_manifest):
            for b in (raw, raw.replace(b"\n", b"\r\n")):
                h = hashlib.sha1(b)
                for q in paths:
                    h.update(f"{Path(q).name}:{size(q)};".encode())
                cands.add(h.hexdigest()[:12])
        out[t] = cands
    return out


# ---------------------------------------------------------------------------------------------- runs

def expected_files(d: dict) -> list[str]:
    return [f"{rc.stem(a, s)}{x}" for a, s in rc.run_stems(d)
            for x in (".json", *[f"{rc.suffix(t)}__{k}" for t in d["test_sets"] for k in ("pred.csv", "logits.npy")])]


def unexpected_files(d: dict, grid: Path) -> list[str]:
    want = set(expected_files(d))
    return sorted(p.name for p in Path(grid).iterdir() if p.is_file() and RUN_FILE.search(p.name)
                  and p.name not in want and not p.name.endswith("__model.pt"))


def metric_consistency(rec: dict, t: str, m: dict) -> bool:
    """True if the run's recorded top-1 / top-5 / clip count for test set t fit its logits file (rep_stats rule).
    The values themselves are never shown (a gate prints no metric)."""
    return not rs.json_metric_problems(rec, t, m)


def check_run(d: dict, rec: dict, arm: str, seed: int, hashes: dict, ts_hashes: dict, dh: set) -> None:
    st = rc.stem(arm, seed)
    if (rec.get("condition"), str(rec.get("shots")), rec.get("seed")) != (arm, "2", seed):
        raise Gate(f"refusing to score: {st}.json is another run")
    if (rec.get("spec") or {}).get("ckpt") != rc.CKPT:
        raise Gate(f"refusing to score: {st} used another checkpoint than J")
    exp = rc.expected_train(d, arm)
    names, want = Counter(c.split("#")[0] for c in rec.get("train_clips", [])), Counter(Path(p).name for p in exp)
    if names != want:
        raise Gate(f"refusing to score: {st} trained on clips other than its frozen lists (extra: "
                   f"{sorted(names - want)[:3]}, missing: {sorted(want - names)[:3]})")
    if rec.get("n_train") != len(exp):
        raise Gate(f"refusing to score: {st} n_train {rec.get('n_train')}, expected {len(exp)}")
    a = d["arms"][arm]
    if a["list"]:
        got = (rec.get("extra_train_name"), rec.get("n_train_main"), rec.get("n_extra_train"))
        want_c = (a["extra_name"], len(rc.dictionary_takes()), 100 * d["K"])
        if got != want_c:
            raise Gate(f"refusing to score: {st} extra list / counts {got}, expected {want_c}")
        if rec.get("extra_train_hash") not in hashes[arm]:
            raise Gate(f"refusing to score: {st} extra_train_hash {rec.get('extra_train_hash')} is not the frozen "
                       f"{a['list']}'s")
    elif "extra_train_name" in rec:
        raise Gate(f"refusing to score: {st} has an extra list {rec['extra_train_name']}")
    xt = rec.get("extra_test_sets") or {}
    if set(xt) != set(d["test_sets"]) - {"hfad"}:
        raise Gate(f"refusing to score: {st} loaded test sets {sorted(xt)}, the design {sorted(d['test_sets'])[1:]}")
    for t in xt:
        if (xt[t] or {}).get("n_clips") != d["test_sets"][t]["n"]:
            raise Gate(f"refusing to score: {st} loaded {(xt[t] or {}).get('n_clips')} {t} clips, the plan says "
                       f"{d['test_sets'][t]['n']}")
        if (xt[t] or {}).get("hash") not in ts_hashes[t]:
            raise Gate(f"refusing to score: {st} recorded a {t} test-set hash that is not the frozen list's")
    if rec.get("data_hash") not in dh:
        raise Gate(f"refusing to score: {st} data_hash {rec.get('data_hash')} is not the frozen data's")


def load_grid(d: dict, grid: Path, hashes: dict, ts_hashes: dict, dh: set) -> tuple[dict, list[str], list[str]]:
    """-> ({logical arm: {test: stacked metrics}}, class order, code commits). Logical arms: ctrl, dup_K, rep_K and
    one_K (seed s read from the run of rank (s mod K) + 1). Checks every run and file; raises Gate."""
    missing = [f for f in expected_files(d) if not (grid / f).is_file()]
    if missing:
        raise Gate(f"refusing to score: {len(missing)} expected files missing in {grid}: {missing[:5]}")
    frozen = {t: {Path(r["npz_path"]).name: r for r in rc.test_rows_of(d, t)} for t in d["test_sets"]}
    per, classes, first, seen, commits = {}, None, None, {}, set()
    for arm, s in rc.run_stems(d):
        st = rc.stem(arm, s)
        rec = json.loads((grid / f"{st}.json").read_text(encoding="utf-8"))
        check_run(d, rec, arm, s, hashes, ts_hashes, dh)
        commits.add(str(rec.get("git_commit")))
        first = first or (st, rs.settings(rec))
        if rs.settings(rec) != first[1]:
            raise Gate(f"refusing to score: {st} differs from {first[0]} in "
                       f"{[k for k, v in rs.settings(rec).items() if v != first[1][k]]}")
        classes = classes or rec["class_order"]
        if rec["class_order"] != classes or len(classes) != 100:
            raise Gate(f"refusing to score: {st} has another class order")
        logical = "one" if d["arms"][arm]["kind"] == "one" else arm
        for t in d["test_sets"]:
            lf = grid / f"{st}{rc.suffix(t)}__logits.npy"
            try:
                m = rs.clip_metrics(grid / f"{st}{rc.suffix(t)}__pred.csv", lf, classes)
            except SystemExit as e:                       # rs messages hold counts only
                raise Gate(str(e)) from None
            if set(m) != set(frozen[t]) or len(m) != d["test_sets"][t]["n"]:
                raise Gate(f"refusing to score: {st} scored {len(m)} {t} clips, not the frozen {d['test_sets'][t]['n']}")
            for n, x in m.items():
                fr = frozen[t][n]
                if x["word"] != fr["word_id"]:
                    raise Gate(f"refusing to score: {st} {t} clip {n} has another word than the frozen list")
                if x["start"] is not None and (str(x["start"]).strip(), str(x["end"]).strip()) != \
                        (str(fr.get("start_frame") or "").strip(), str(fr.get("end_frame") or "").strip()):
                    raise Gate(f"refusing to score: {st} {t} clip {n} has other frames than the frozen list")
            if not metric_consistency(rec, t, m):
                raise Gate(f"refusing to score: {st} {t}: the top-1 / top-5 / clip count the run recorded do not fit "
                           f"its logits file (files of another test set or run?)")
            h = hashlib.sha256(lf.read_bytes()).hexdigest()
            if (t, h) in seen:
                raise Gate(f"refusing to score: {st} and {seen[(t, h)]} have byte-identical {t} logits (a copied run)")
            seen[(t, h)] = st
            per.setdefault(logical, {}).setdefault(t, {})[s] = m
    R = {}
    for arm, by_t in per.items():
        R[arm] = {}
        for t, by_s in by_t.items():
            if sorted(by_s) != list(rc.SEEDS):
                raise Gate(f"refusing to score: {arm} {t} has seeds {sorted(by_s)}")
            try:
                R[arm][t] = rs.stack([by_s[s] for s in rc.SEEDS])
            except SystemExit as e:
                raise Gate(str(e)) from None
    return R, classes, sorted(commits)


def reproduction(d: dict, grid: Path, ref_grid: Path, frozen: dict | None, git=_git) -> tuple[str, list[str], dict]:
    """Plan §11: ctrl seeds 0-5 against the person205 grid's ctrl (rep_stats / arm_stats rule).
    -> ("exact" | "approximate" | "fail", lines (no metric), stats)."""
    L, eq_all, hard, dh_diff, max_diff, top5_same, top5_n, commits = [], True, [], [], 0.0, 0, 0, set()
    for s in rc.SEEDS:
        st = rc.stem("ctrl", s)
        a, b = Path(grid) / st, Path(ref_grid) / st
        need = [Path(f"{b}{x}") for x in (".json", *[f"{rc.suffix(t)}__{k}" for t in REF_TESTS[d["mode"]]
                                                     for k in ("pred.csv", "logits.npy")])]
        if any(not p.is_file() for p in need):
            hard.append(f"{st}: reference file {next(p for p in need if not p.is_file())} not found")
            continue
        ja, jb = (json.loads(Path(f"{x}.json").read_text(encoding="utf-8")) for x in (a, b))
        commits.add(ja.get("git_commit"))
        same = {"train clips": ja["train_clips"] == jb["train_clips"], "class order": ja["class_order"] == jb["class_order"],
                **{k: ja.get(k) == jb.get(k) for k in ("train_cfg", "loader_cfg", "select_kw")}}
        bad = [k for k, v in same.items() if not v]
        if bad:
            hard.append(f"{st}: {bad} differ from the reference run")
        if ja.get("data_hash") != jb.get("data_hash"):
            dh_diff.append(f"{st}: data hash {ja.get('data_hash')} vs the reference's {jb.get('data_hash')}")
        diffs, eq = [], True
        for t in REF_TESTS[d["mode"]]:
            la = np.load(f"{a}{rc.suffix(t)}__logits.npy", allow_pickle=False)
            lb = np.load(f"{b}{rc.suffix(t)}__logits.npy", allow_pickle=False)
            na, nb = ([r["npz"] for r in csv.DictReader(open(f"{x}{rc.suffix(t)}__pred.csv", encoding="utf-8"))]
                      for x in (a, b))
            if la.shape != lb.shape or na != nb:
                hard.append(f"{st}: {t} clips differ from the reference run")
                eq = False
                continue
            dd = float(np.abs(la.astype(np.float64) - lb.astype(np.float64)).max()) if la.size else 0.0
            max_diff = max(max_diff, dd)
            top5_same += int((rs._top5(la) == rs._top5(lb)).all(1).sum())
            top5_n += len(la)
            eq &= bool(np.array_equal(la, lb))
            diffs.append(f"{t} largest logit difference {dd:.3g}")
        eq_all &= eq
        L.append(f"- {st}: " + ("identical" if eq and not bad else "logits differ" if not bad else
                                "DIFFERENT: " + ", ".join(bad)) + f" ({'; '.join(diffs)})")
    stats = {"max_abs_logit_diff": max_diff, "top5_identical_share": top5_same / top5_n if top5_n else float("nan")}
    if hard:
        return "fail", L + [f"- STOP: {h}" for h in hard], stats
    if eq_all:
        return "exact", L + [f"- note: {x}" for x in dh_diff], stats
    if dh_diff:
        return "fail", L + [f"- STOP (logits differ and): {x}" for x in dh_diff], stats
    if frozen is not None:
        probs = [p for c in sorted(commits) for p in commit_problems(c, frozen, git)]
        if probs:
            return "fail", L + [f"- STOP: {p}" for p in probs], stats
    return "approximate", L, stats


# ---------------------------------------------------------------------------------------------- statistics

class Index:
    """Word index of every clip, PakSign person index, held-out people; the crossed bootstrap draws (N_BOOT
    replicates, seed 0; each: the 100 word ids with replacement, PakSign's 5 people, the m counted held-out
    replication people), the same draws for every test set, person and contrast."""

    def __init__(self, R: dict, classes: list[str], d: dict):
        self.wid = {w: i for i, w in enumerate(classes)}
        self.nw, self.np = len(classes), len(PAK_SIGNERS)
        self.words, self.names, self.w, self.p = {}, {}, {}, {}
        for arm in R.values():
            for t, x in arm.items():
                if t in self.words:
                    if x["names"] != self.names[t]:
                        raise Gate(f"refusing to score: arms scored different {t} clips")
                    continue
                self.words[t], self.names[t] = x["words"], x["names"]
                self.w[t] = np.array([self.wid[w] for w in x["words"]])
                self.p[t] = np.array([PAK_SIGNERS.index(PAK[n]["signer"]) if t == "paksign" else 0 for n in x["names"]])
        self.people = {p["person"]: p for p in d["people"]}
        self.fam = [p["person"] for p in d["people"] if p["kind"] == "counted"]
        m = len(self.fam)
        rng = np.random.default_rng(rc.BOOT_SEED)
        self.cw, self.cp = np.empty((rc.N_BOOT, self.nw)), np.empty((rc.N_BOOT, self.np))
        self.cq = np.ones((rc.N_BOOT, max(m, 1)))
        for b in range(rc.N_BOOT):
            self.cw[b] = np.bincount(rng.integers(0, self.nw, self.nw), minlength=self.nw)
            self.cp[b] = np.bincount(rng.integers(0, self.np, self.np), minlength=self.np)
            if m:
                self.cq[b] = np.bincount(rng.integers(0, m, m), minlength=m)

    def agg_set(self, t: str, v: np.ndarray, keep: np.ndarray | None = None, boot: bool = False) -> np.ndarray:
        """Test-set value (plan §4): mean over clips (word-weighted); PakSign: mean over its 5 people of their means
        over words of the cell means (= rep_stats.Index.agg)."""
        w, p = self.w[t], self.p[t]
        if keep is not None:
            v, w, p = v[keep], w[keep], p[keep]
        cw = self.cw if boot else np.ones((1, self.nw))
        cp = self.cp if boot else np.ones((1, self.np))
        with np.errstate(invalid="ignore", divide="ignore"):
            if t != "paksign":
                return (cw @ np.bincount(w, weights=v, minlength=self.nw)) / (cw @ np.bincount(w, minlength=self.nw))
            s, n = np.zeros((self.np, self.nw)), np.zeros((self.np, self.nw))
            np.add.at(s, (p, w), v)
            np.add.at(n, (p, w), 1)
            mm = ((s / np.maximum(n, 1)) @ cw.T) / ((n > 0).astype(float) @ cw.T)
            ok = np.isfinite(mm)
            return (cp.T * np.where(ok, mm, 0)).sum(0) / (cp.T * ok).sum(0)

    def person_vec(self, person: str, values: dict[str, np.ndarray]) -> np.ndarray:
        """(100,) per-word value of a held-out person: the mean, per word, over the test sets of the group's members
        (a group counts as one person; plan §3). values: {test set: per-clip values}."""
        sets = self.people[person]["test_sets"]
        out = np.zeros(self.nw)
        cnt = np.zeros(self.nw)
        for t in sets:
            if len(set(self.w[t].tolist())) != len(self.w[t]):
                raise Gate(f"refusing to score: test set {t} repeats a word")
            out[self.w[t]] += values[t]
            cnt[self.w[t]] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, out / np.maximum(cnt, 1), np.nan)

    def agg_people(self, vecs: dict[str, np.ndarray], people: list[str], keep: dict | None = None,
                   boot: bool = False) -> np.ndarray:
        """Mean over people (each weighs the same) of their means over words. With boot: word counts of each
        replicate and, if there is more than one person, the replicate's person counts (counted people only)."""
        cw = self.cw if boot else np.ones((1, self.nw))
        num = np.zeros(len(cw))
        den = np.zeros(len(cw))
        for g in people:
            v = vecs[g]
            k = np.isfinite(v) & (keep[g] if keep and g in keep else True)
            with np.errstate(invalid="ignore", divide="ignore"):
                mg = (cw @ np.where(k, v, 0.0)) / (cw @ k.astype(float))
            wq = self.cq[:, self.fam.index(g)] if (boot and len(people) > 1) else np.ones(len(cw))
            ok = np.isfinite(mg)
            num += np.where(ok, wq * np.where(ok, mg, 0.0), 0.0)
            den += np.where(ok, wq, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den


def person_arrays(I: Index, R: dict, arm: str, metric: str, people: list[str]) -> dict[str, np.ndarray]:
    """{person: (seeds x 100) per-word values} of an arm."""
    S = len(rc.SEEDS)
    return {g: np.stack([I.person_vec(g, {t: R[arm][t][metric][s] for t in I.people[g]["test_sets"]})
                         for s in range(S)]) for g in people}


def _val(I: Index, item: dict, side: str, s: int | None, boot: bool) -> np.ndarray:
    X = item[side]
    if item["kind"] == "set":
        v = X.mean(0) if s is None else X[s]
        return I.agg_set(item["t"], v, item.get("keep"), boot)
    vecs = {g: (X[g].mean(0) if s is None else X[g][s]) for g in item["people"]}
    return I.agg_people(vecs, item["people"], item.get("keep"), boot)


def difference(I: Index, items: list[dict], floor: float | None) -> dict:
    """Paired difference over items (each a test set or a group of held-out people): d = value(A) - value(B), seeds
    averaged per clip; summary = mean of the items. SE = sqrt(SE_boot^2 + seed term); seed term: summary
    max(var, floor) / S (floor None: var / S), items var / S (no floor). Output as rep_stats.difference."""
    out = {"t": {}}
    boots, seed_d = [], []
    S = len(rc.SEEDS)
    for it in items:
        d = float(_val(I, it, "A", None, False)[0] - _val(I, it, "B", None, False)[0])
        bt = _val(I, it, "A", None, True) - _val(I, it, "B", None, True)
        ds = np.array([float(_val(I, it, "A", s, False)[0] - _val(I, it, "B", s, False)[0]) for s in range(S)])
        sv = float(np.var(ds, ddof=1))
        se_b = float(np.nanstd(bt))
        out["t"][it["label"]] = {"d": d, "se_boot": se_b, "seed_var": sv, "d_s": ds.tolist(),
                                 "se": float(np.sqrt(se_b ** 2 + sv / S)), "n_undefined": int(np.isnan(bt).sum())}
        boots.append(bt)
        seed_d.append(ds)
    bs, dsum = np.mean(boots, axis=0), np.mean(seed_d, axis=0)
    var = float(np.var(dsum, ddof=1))
    se_b = float(np.nanstd(bs))
    out.update(d=float(np.mean([x["d"] for x in out["t"].values()])), se_boot=se_b, seed_var=var, d_s=dsum.tolist(),
               se=float(np.sqrt(se_b ** 2 + (var if floor is None else max(var, floor)) / S)), floor=floor,
               n_undefined=int(np.isnan(bs).sum()), tests=list(out["t"]))
    return out


def set_item(R: dict, a: str, b: str, t: str, metric: str = "rr", keep=None) -> dict:
    return {"label": t, "kind": "set", "t": t, "A": R[a][t][metric], "B": R[b][t][metric], "keep": keep}


def people_item(I: Index, R: dict, a: str, b: str, people: list[str], label: str, metric: str = "rr",
                keep=None) -> dict:
    return {"label": label, "kind": "people", "people": people, "A": person_arrays(I, R, a, metric, people),
            "B": person_arrays(I, R, b, metric, people), "keep": keep}


def decide_r2(c: dict) -> str:
    """Plan §6, R2: HELPED if d > 1.645 SE, d_t > 0 in both sets and neither has d_t < -1.645 SE_t; HURT mirrored."""
    d, se, t = c["d"], c["se"], list(c["t"].values())
    if d > rc.Z * se and all(x["d"] > 0 for x in t) and not any(x["d"] < -rc.Z * x["se"] for x in t):
        return "HELPED"
    if d < -rc.Z * se and all(x["d"] < 0 for x in t) and not any(x["d"] > rc.Z * x["se"] for x in t):
        return "HURT"
    return "UNCLEAR"


def decide_people(c: dict, per: dict[str, dict], m: int) -> str | None:
    """Plan §6, R3 / R4: None (no verdict) below MIN_HELDOUT counted people. HELPED if d > 1.645 SE, d_p > 0 for
    more than half of the people and no person has d_p < -1.645 SE_p; HURT mirrored; otherwise UNCLEAR."""
    if m < rc.MIN_HELDOUT:
        return None
    d, se, ps = c["d"], c["se"], list(per.values())
    if d > rc.Z * se and sum(x["d"] > 0 for x in ps) > len(ps) / 2 and not any(x["d"] < -rc.Z * x["se"] for x in ps):
        return "HELPED"
    if d < -rc.Z * se and sum(x["d"] < 0 for x in ps) > len(ps) / 2 and not any(x["d"] > rc.Z * x["se"] for x in ps):
        return "HURT"
    return "UNCLEAR"


fmt = rs.fmt
lines = rs.lines


# ---------------------------------------------------------------------------------------------- flags, hands

def word_flags(d: dict, person: str) -> dict[str, str]:
    """word_id -> same-sign flag of a held-out person (its first member): person205 from configs/rep_select.csv
    (`same_sign`), others from results/analysis_hfad_rep12/<code>_<angle>/same_sign_flags.csv (flag if looked at
    by eye, else "unreviewed")."""
    code = next(p for p in d["people"] if p["person"] == person)["members"][0]
    if code == rc.P205:
        return {r["word_id"]: (r.get("same_sign") or "unreviewed") for r in rc.list_rows("configs/rep_select.csv")}
    ang = next(s["angle"] for s in d["signers"] if s["code"] == code)
    p = rc.RESULTS / rc.tag(code, ang) / "same_sign_flags.csv"
    if not p.is_file():
        return {}
    return {r["word_id"]: ((r.get("flag") or "").strip().lower() if (r.get("reviewed_by_eye") or "").strip().lower()
                           == "yes" else "unreviewed") for r in rc.read_rows(p)}


def word_hands() -> dict[str, str]:
    return {r["word_id"]: r.get("hands", "") for r in rc.list_rows("configs/rep_select.csv")}


def hand_presence(d: dict, t: str, lm_root: Path = rc.LANDMARKS) -> dict:
    """Plan §6 (person205 plan §4): share of frames with the left / right hand found, overall, at rest (both pose
    wrists below their elbows; frames without pose count as rest) and raised, pooled over the frames of the test
    set's clips (their start / end range, else the whole clip), from the frozen test files. Aggregates only."""
    n = {"all": 0, "rest": 0, "raised": 0}
    lh, rh = dict(n), dict(n)
    rows = rc.test_rows_of(d, t)
    for r in rows:
        with np.load(Path(lm_root) / r["npz_path"], allow_pickle=False) as z:
            lm = z["lm"][:, :75, :2].astype(np.float32)
        s = int(r["start_frame"]) if str(r.get("start_frame", "")).strip() else 0
        e = int(r["end_frame"]) if str(r.get("end_frame", "")).strip() else len(lm) - 1
        lm = lm[s:e + 1]
        with np.errstate(invalid="ignore"):
            up = np.nan_to_num(((lm[:, 15, 1] < lm[:, 13, 1]) | (lm[:, 16, 1] < lm[:, 14, 1])).astype(float)) > 0
        fl, fr = ~np.isnan(lm[:, 33:54, 0]).all(1), ~np.isnan(lm[:, 54:75, 0]).all(1)
        for k, m in (("all", np.ones(len(lm), bool)), ("rest", ~up), ("raised", up)):
            n[k] += int(m.sum())
            lh[k] += int((fl & m).sum())
            rh[k] += int((fr & m).sum())
    return {"clips": len(rows), "frames": n, **{f"{side}_{k}": (h[k] / n[k] if n[k] else float("nan"))
                                              for side, h in (("left", lh), ("right", rh)) for k in n}}


# ---------------------------------------------------------------------------------------------- analysis

def run(grid: Path, out: Path, mode: str = "look", heading: str | None = None, ref_grid: Path = rc.REF_GRID,
        console: Path | None = None, check_freeze: bool = True, roles: Path = rc.ROLES_CSV,
        intake: Path = rc.INTAKE_CSV, lm_root: Path = rc.LANDMARKS, kaggle_manifest: Path = rc.KAGGLE_LM_MANIFEST,
        presence: dict | None = None, git=_git) -> dict:
    """check_freeze=False is for the tests on SYNTHETIC grids only (no Addendum, no local or commit guards)."""
    grid, out = Path(grid), Path(out)
    d = rc.design(mode, roles, intake)
    frozen = None
    if check_freeze:
        frozen = check_frozen(d, heading or "", console=console, git=git)["files"]
        probs = local_guards(out, frozen, git)
        if probs:
            raise Gate("refusing to score: " + "; ".join(probs))
    print(f"gate 1 (freeze): {'ok' if check_freeze else 'SKIPPED (synthetic test)'}", flush=True)
    probs = design_problems(d, rc.RECORD[mode]) + grid_problems(d) + ms.check(d)
    if probs:
        raise Gate("refusing to score: " + "; ".join(probs[:10]))
    print(f"gate 2 (design, lists, grid as recomputed): ok; K = {d['K']}, held-out people {len(d['people'])} "
          f"(counted {d['m']})", flush=True)
    train, tests = lists_on_disk(d)
    leaks = rc.leak_problems(d, train, tests)
    if leaks:
        raise Gate("refusing to score: " + "; ".join(leaks[:10]))
    print("gate 3 (leak guard by path and by person): ok", flush=True)
    hashes = {a: list_hashes(d, a, lm_root, kaggle_manifest) for a in d["arms"] if d["arms"][a]["list"]}
    R, classes, commits = load_grid(d, grid, hashes, test_hash_candidates(d, lm_root, kaggle_manifest),
                                    rs.data_hash_candidates(lm_root, kaggle_manifest))
    if frozen is not None:
        bad = [p for c in commits for p in commit_problems(c, frozen, git)]
        if bad:
            raise Gate("refusing to score: " + "; ".join(bad))
    print(f"gate 4 (runs): ok; {len(rc.run_stems(d))} runs, {len(d['test_sets'])} test sets each", flush=True)
    status, rl, rstat = reproduction(d, grid, ref_grid, frozen, git)
    out.mkdir(parents=True, exist_ok=True)
    head = [f"# HFAD replication signers 2-12: {'final look' if mode == 'look' else 'Stage 1 kernel'} "
            f"(docs/ml/HFAD_REP12_PLAN.md)", "",
            f"Grid: `{grid}`; checkpoint J. Code commit(s) of the runs: {commits}. Values are RR (0-1) or shares; seeds "
            f"0-5 averaged per clip; PakSign: mean over its 5 people of their cell-weighted means; replication "
            f"family: mean over held-out people of their per-person means.", "",
            f"## Reproduction gate (ctrl seeds 0-5 vs `{ref_grid}`): **reproduction {status}**", ""] + rl
    if status == "fail":
        (out / REPORT).write_text("\n".join(head + ["", "**STOPPED at the reproduction gate (plan §11). No metric of "
                                                        "this grid was computed.**"]) + "\n", encoding="utf-8")
        raise Gate(f"refusing to score: the reproduction gate failed: see {out / REPORT} (no metric in it)")
    print(f"gate 5 (reproduction): {status}", flush=True)
    return analyse(d, R, classes, out, head, status, rstat, commits, grid, presence, lm_root)


def analyse(d: dict, R: dict, classes: list[str], out: Path, L: list[str], status: str, rstat: dict,
            commits: list[str], grid: Path, presence: dict | None, lm_root: Path) -> dict:
    mode = d["mode"]
    I = Index(R, classes, d)
    names = rc.arm_names(d["K"]) if mode == "look" else {"ctrl": "ctrl"}
    ctrl = "ctrl"
    res = {"mode": mode, "reproduction": status, "reproduction_stats": rstat, "code_commits": commits,
           "ties": rs.ties(R), "unexpected_files": unexpected_files(d, grid), "K": d["K"], "m": d["m"],
           "train": d["train"], "rotation": d["rotation"], "switches": d["switches"],
           "people": [{k: p[k] for k in ("person", "members", "kind", "seen_before")} for p in d["people"]]}
    if status == "approximate":
        L += ["", f"Logits are not bit-identical; training clips, settings, data hash and code commit are as frozen, so "
                  f"the analysis goes on with this grid's own contrasts. Largest logit difference "
                  f"{rstat['max_abs_logit_diff']:.3g}; clips with an identical top-5: {rstat['top5_identical_share']:.1%}."]
    L += ["", "## Design", "", f"- K = {d['K']}; TRAIN signers (rank by u): "
          + (", ".join(f"{t['rank']}: {t['code']} (u {t['u']:.4f})" for t in d["train"]) or "none"),
          f"- one_K rotation: {d['rotation'] or '-'}; minimum-split switches: {d['switches'] or 'none'}",
          "- held-out people: " + "; ".join(f"{p['person']} ({p['kind']}{', seen before' if p['seen_before'] else ''}; "
                                            f"{', '.join(p['test_sets'])})" for p in d["people"]),
          f"- counted held-out people m = {d['m']} (R3 / R4 verdicts need {rc.MIN_HELDOUT})",
          f"- unexpected run files in the grid folder (not read): {res['unexpected_files'] or 'none'}"]
    L += [f"- note: {n}" for n in d["notes"]]

    counted = [p["person"] for p in d["people"] if p["kind"] == "counted"]
    new_counted = [g for g in counted if not I.people[g]["seen_before"]]

    # ------------------------------------------------------------------ R1: levels of ctrl on held-out people
    def person_level(g, metric, sub=None):
        v = person_arrays(I, R, ctrl, metric, [g])[g].mean(0)
        keep = {g: np.array([w in sub for w in classes])} if sub is not None else None
        return float(I.agg_people({g: v}, [g], keep)[0]), I.agg_people({g: v}, [g], keep, boot=True)

    def family_level(people, metric):
        if not people:
            return float("nan"), np.array([np.nan])
        A = person_arrays(I, R, ctrl, metric, people)
        vecs = {g: A[g].mean(0) for g in people}
        return float(I.agg_people(vecs, people)[0]), I.agg_people(vecs, people, boot=True)

    r1 = {"people": {}, "families": {}}
    L += ["", "# R1 (descriptive): the current model (ctrl) on held-out replication people", "",
          "Tasks points (about 0.015 RR below legacy on the same videos, REP.md Q1); not adjusted, only labelled.", "",
          "| person | kind | RR | 95% interval (words) | top-1 | top-5 | clean top-1 (words flagged same) |",
          "|---|---|---|---|---|---|---|"]
    for p in d["people"]:
        g = p["person"]
        flags = word_flags(d, g)
        clean = {w for w, f in flags.items() if f == "same"}
        rr, b = person_level(g, "rr")
        t1, _ = person_level(g, "top1")
        t5, _ = person_level(g, "top5")
        tc = person_level(g, "top1", clean)[0] if clean else float("nan")
        lo, hi = float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))
        kind = p["kind"] + (", seen before (REP.md Q2)" if p["seen_before"] else "")
        r1["people"][g] = {"kind": kind, "rr": rr, "lo": lo, "hi": hi, "top1": t1, "top5": t5, "top1_clean": tc,
                           "clean_words": len(clean)}
        L.append(f"| {g} | {kind} | {rr:.4f} | [{lo:.4f}, {hi:.4f}] | {t1:.4f} | {t5:.4f} | {fmt(tc)} ({len(clean)}) |")
    L += ["", "| family (counted people; crossed words x people interval) | people | RR | 95% interval | top-1 | top-5 |",
          "|---|---|---|---|---|---|"]
    for lab, ppl in (("**headline: without person205**", new_counted), ("with person205 (his level seen before)", counted)):
        rr, b = family_level(ppl, "rr")
        t1, _ = family_level(ppl, "top1")
        t5, _ = family_level(ppl, "top5")
        lo, hi = (float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))) if ppl else (np.nan, np.nan)
        r1["families"][lab.strip("*")] = {"people": ppl, "rr": rr, "lo": lo, "hi": hi, "top1": t1, "top5": t5}
        L.append(f"| {lab} | {len(ppl)} | {fmt(rr)} | [{fmt(lo)}, {fmt(hi)}] | {fmt(t1)} | {fmt(t5)} |")
    res["r1"] = r1

    # ------------------------------------------------------------------ levels of every arm per test set
    arms = [ctrl] + ([names["dup"], names["rep"], "one"] if mode == "look" else [])
    cols = [(t, m) for t in d["test_sets"] for m in ("rr", "top1", "top5")] + \
           ([("paksign", "t11")] if "paksign" in d["test_sets"] else [])
    lv = {a: {c: float(I.agg_set(c[0], R[a][c[0]][c[1]].mean(0))[0]) for c in cols} for a in arms}
    L += ["", f"## Levels per test set (hfad: {SAME_DICT}, never counted; HFAD / Hassan reused about 27 times, "
              f"PakSign 7: optimistic)", "", "| arm | " + " | ".join(f"{t} {m}" for t, m in cols) + " |",
          "|---|" + "---|" * len(cols)]
    L += [f"| {a if a != 'one' else 'one_' + str(d['K']) + ' (rotating)'} | " + " | ".join(fmt(lv[a][c]) for c in cols)
          + " |" for a in arms]
    with open(out / "rep12_levels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", *[f"{t}_{m}" for t, m in cols]])
        for a in arms:
            w.writerow([a, *["" if lv[a][c] != lv[a][c] else round(lv[a][c], 6) for c in cols]])
    res["levels"] = {a: {f"{t} {m}": v for (t, m), v in lv[a].items()} for a in arms}
    L += ["", f"Rows where another word has exactly the true word's logit (a tie counts for the model): "
              f"{res['ties']['ties']} of {res['ties']['rows']}"]

    presence = presence if presence is not None else {t: hand_presence(d, t, lm_root) for t in d["test_sets"]}
    if presence:
        L += ["", "## Hand presence per test set (share of frames with the hand found; frozen test files, no model)", "",
              "| test set | clips | frames | left: all / rest / raised | right: all / rest / raised |",
              "|---|---|---|---|---|"]
        for t, h in presence.items():
            L.append(f"| {t} | {h['clips']} | {h['frames']['all']} | " + " / ".join(fmt(h[f'left_{k}'], 2) for k in
                     ("all", "rest", "raised")) + " | " + " / ".join(fmt(h[f'right_{k}'], 2)
                                                                     for k in ("all", "rest", "raised")) + " |")
    res["hand_presence"] = presence

    if mode == "stage1":
        res["note"] = "Stage 1 kernel: R1 only (plan §8); no PakSign, no training contrast."
        return finish(out, L, res)

    dupK, repK = names["dup"], names["rep"]
    # ------------------------------------------------------------------ R2
    r2 = difference(I, [set_item(R, repK, dupK, t) for t in rc.R2_SETS], rc.FLOOR_R2)
    v2 = decide_r2(r2)
    hf = difference(I, [set_item(R, repK, dupK, "hfad")], None)["t"]["hfad"]
    L += ["", f"# R2 (primary, the product gate): d = {repK} - {dupK} on Hassan and PakSign (RR)", ""] + lines(r2)
    L += ["", f"- hfad ({SAME_DICT}; no part in any rule): d_t {hf['d']:+.4f}, SE_t {hf['se']:.4f}",
          "", f"**R2: {v2}**" + (" (UNCLEAR is not \"no effect\"; plan §7 states it as the most likely verdict)"
                                 if v2 == "UNCLEAR" else "")]
    res.update(r2=v2, r2_contrast=r2, r2_hfad=hf)

    # ------------------------------------------------------------------ R3 / R4
    m = len(counted)
    for key, b, title in (("r3", "one", f"{repK} - one_{d['K']} (K people vs one person repeated K times; primary)"),
                          ("r4", dupK, f"{repK} - {dupK} (same lab, same dictionary; secondary, no part in the "
                                       f"role rule)")):
        if not counted:
            res[key] = None
            L += ["", f"# {key.upper()}: no counted held-out person"]
            continue
        c = difference(I, [people_item(I, R, repK, b, counted, "replication family")], rc.FLOOR_REP)
        per = {g: difference(I, [people_item(I, R, repK, b, [g], g)], None) for g in counted}
        per = {g: {"d": x["d"], "se": x["se"], "se_boot": x["se_boot"], "seed_var": x["seed_var"], "d_s": x["d_s"]}
               for g, x in per.items()}
        v = decide_people(c, per, m)
        L += ["", f"# {key.upper()}: d = {title}, on the held-out replication people (RR)", ""] + lines(c)
        L += ["", "| held-out person | d_p | SE_p (words + seeds) | 1.645 SE_p | per seed |", "|---|---|---|---|---|"]
        L += [f"| {g}{' (seen before)' if I.people[g]['seen_before'] else ''} | {x['d']:+.4f} | {x['se']:.4f} | "
              f"{rc.Z * x['se']:.4f} | " + ", ".join(f"{y:+.3f}" for y in x["d_s"]) + " |" for g, x in per.items()]
        if v is None:
            L += ["", f"**{key.upper()}: no verdict** (descriptive only: {m} counted held-out people, the plan needs "
                      f"at least {rc.MIN_HELDOUT})"]
        else:
            L += ["", f"**{key.upper()}: {v}**" + (" (same lab, same dictionary: not a generalisation result)"
                                                   if key == "r4" else "")]
        desc = [p["person"] for p in d["people"] if p["kind"] != "counted"]
        for g in desc:
            x = difference(I, [people_item(I, R, repK, b, [g], g)], None)
            L.append(f"- {g} ({I.people[g]['kind']}, not in the family): d {x['d']:+.4f} (SE {x['se']:.4f})")
        res[key], res[f"{key}_contrast"], res[f"{key}_per_person"] = v, c, per

    # ------------------------------------------------------------------ role rule
    tot = difference(I, [set_item(R, repK, ctrl, t) for t in rc.R2_SETS], rc.FLOOR_R2)
    harm = {}
    for t in rc.R2_SETS:
        x = difference(I, [set_item(R, repK, ctrl, t, "top1")], None)["t"][t]
        harm[t] = {"d": x["d"], "se": x["se"], "harm": x["d"] < -rc.Z * x["se"]}
    beats = {t: tot["t"][t]["d"] > 0 for t in rc.R2_SETS}
    joins = v2 == "HELPED" and all(beats.values()) and not any(h["harm"] for h in harm.values())
    L += ["", "# Role rule (plan §6): do the TRAIN signers join the product training?", "",
          f"- R2 = {v2}"] + [f"- {t}: {repK} - ctrl RR {tot['t'][t]['d']:+.4f} -> " + ("above 0" if beats[t] else
                                                                                   "NOT above 0") for t in rc.R2_SETS]
    L += [f"- {t} all-words top-1, {repK} - ctrl: {h['d']:+.4f} (harm below {-rc.Z * h['se']:+.4f})"
          + (" **HARM**" if h["harm"] else "") for t, h in harm.items()]
    L += [f"- **{'the TRAIN signers join the product training' if joins else 'the product recipe stays as it is (dictionary only)'}**"
          + ("" if joins else "; R3 / R4 are recorded as leads"),
          "- TEST signers never join training under this plan, whatever the result."]
    res.update(role="joins" if joins else "stays", rep_minus_ctrl=tot, harm_top1=harm, rep_beats_ctrl=beats)

    # ------------------------------------------------------------------ also reported
    L += ["", "# Also reported (descriptive, not decisive)", "", f"## {repK} - ctrl on Hassan and PakSign (RR)", ""]
    L += lines(tot)
    pairs_ = [(repK, dupK), (repK, "one"), (repK, ctrl)]
    L += ["", "## Per person: Hassan, each PakSign person (aggregate over that person's clips) and each held-out "
              "replication person (RR)", "", "| person | " + " | ".join(f"{a} - {b}" for a, b in pairs_) + " |",
          "|---|" + "---|" * len(pairs_)]
    per_person = {}
    for lab, t, pk in [("Hassan", "hassan", None)] + [(p, "paksign", p) for p in PAK_SIGNERS]:
        k = None if pk is None else np.array([PAK[n]["signer"] == pk for n in I.names[t]])
        per_person[lab] = {f"{a} - {b}": float(I.agg_set(t, R[a][t]["rr"].mean(0) - R[b][t]["rr"].mean(0), k)[0])
                           for a, b in pairs_}
    for p in d["people"]:
        g = p["person"]
        per_person[g] = {}
        for a, b in pairs_:
            A, B = person_arrays(I, R, a, "rr", [g])[g], person_arrays(I, R, b, "rr", [g])[g]
            per_person[g][f"{a} - {b}"] = float(I.agg_people({g: A.mean(0) - B.mean(0)}, [g])[0])
    L += [f"| {g} | " + " | ".join(f"{v:+.4f}" for v in x.values()) + " |" for g, x in per_person.items()]
    res["per_person"] = per_person

    hands = word_hands()
    splits = {}
    L += ["", "## d by the true word's one- / two-handedness (configs/rep_select.csv `hands`; point estimates)", "",
          "| hands | words | R2 hassan | R2 paksign | R2 mean | R3 family | R4 family |", "|---|---|---|---|---|---|---|"]
    for hv in sorted(set(hands.values())):
        ok = {w for w, x in hands.items() if x == hv}
        row = {}
        for t in rc.R2_SETS:
            k = np.array([w in ok for w in I.words[t]])
            row[t] = float(I.agg_set(t, R[repK][t]["rr"].mean(0) - R[dupK][t]["rr"].mean(0), k)[0]) if k.any() else np.nan
        row["r2_mean"] = float(np.nanmean([row[t] for t in rc.R2_SETS]))
        keep = {g: np.array([w in ok for w in classes]) for g in counted}
        for key, b in (("r3", "one"), ("r4", dupK)):
            if counted:
                A, B = person_arrays(I, R, repK, "rr", counted), person_arrays(I, R, b, "rr", counted)
                row[key] = float(I.agg_people({g: A[g].mean(0) - B[g].mean(0) for g in counted}, counted, keep)[0])
            else:
                row[key] = float("nan")
        splits[f"hands={hv}"] = row
        L.append(f"| {hv} | {len(ok)} | {fmt(row['hassan'])} | {fmt(row['paksign'])} | {fmt(row['r2_mean'])} | "
                 f"{fmt(row['r3'])} | {fmt(row['r4'])} |")
    L += ["", "## d by each held-out person's same-sign flag (words flagged against dictionary take 1; point "
              "estimates)", "", "| person | flag | words | R3 d_p | R4 d_p |", "|---|---|---|---|---|"]
    for p in d["people"]:
        g = p["person"]
        flags = word_flags(d, g)
        for fv in sorted(set(flags.values())):
            ok = np.array([flags.get(w) == fv for w in classes])
            row = {}
            for key, b in (("r3", "one"), ("r4", dupK)):
                A, B = person_arrays(I, R, repK, "rr", [g])[g], person_arrays(I, R, b, "rr", [g])[g]
                row[key] = float(I.agg_people({g: A.mean(0) - B.mean(0)}, [g], {g: ok})[0])
            splits[f"{g} same_sign={fv}"] = row
            L.append(f"| {g} | {fv} | {int(ok.sum())} | {fmt(row['r3'])} | {fmt(row['r4'])} |")
    res["splits"] = splits
    return finish(out, L, res)


def finish(out: Path, L: list[str], res: dict) -> dict:
    (out / "rep12_results.json").write_text(json.dumps(res, indent=1, default=lambda o: None), encoding="utf-8")
    (out / REPORT).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("look", "stage1"), default="look")
    ap.add_argument("--grid", help="the kernel output's results/rep12_grid (or rep12_stage1) folder")
    ap.add_argument("--addendum", help='the heading of this kernel\'s freeze in the plan, e.g. "## Addendum 1"')
    ap.add_argument("--ref-grid", default=str(rc.REF_GRID), help="the person205 grid's rep_grid folder")
    ap.add_argument("--console", help="fine-tuning console log (checkpoint line)")
    ap.add_argument("--out", help="default results/analysis_hfad_rep12/<mode>")
    ap.add_argument("--freeze-lines", action="store_true", help="print the Addendum hash lines and exit")
    a = ap.parse_args(argv)
    if a.freeze_lines:
        print("\n".join(freeze_lines(rc.design(a.mode))))
        return
    if not a.grid or not a.addendum:
        ap.error("--grid and --addendum are required")
    try:
        run(Path(a.grid), Path(a.out) if a.out else rc.ANALYSIS[a.mode], a.mode, a.addendum, Path(a.ref_grid),
            Path(a.console) if a.console else None)
    except Gate as e:
        print(f"STOPPED AT A GATE (no metric computed or shown): {e}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
