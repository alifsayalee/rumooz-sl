r"""Phone-gap diagnostic (docs/ml/PHONE_GAP_PLAN.md): the ONE place that names the sets, the models, the variants of
both arms, the decision constants, the calibration file and the freeze. gap_calibrate.py, gap_score.py, gap_stats.py
and tests/test_gap.py import it. No torch at import time.

Reuses, read-only: scripts/rep_common.py (test lists, text_sha256), rumooz_ml.dataset (loader), rumooz_ml.hassan
(trim rule), rumooz_ml.train (saved-model loader). Edits none of them.
"""
from __future__ import annotations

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

PLAN = ROOT / "docs" / "ml" / "PHONE_GAP_PLAN.md"
PLAN_REL = "docs/ml/PHONE_GAP_PLAN.md"
PAK_PLAN = ROOT / "docs" / "ml" / "PAKSIGN_TEST_PLAN.md"
PAK_ADDENDUM = "## Addendum 7"
LANDMARKS = ROOT / "data" / "landmarks"
OUT = ROOT / "results" / "analysis_phone_gap"
CALIB = OUT / "calibration"
PARAMS = CALIB / "params.json"            # aggregate numbers only (frozen); per-clip PakSign numbers stay local
SCORES = OUT / "scores"
MODELS_ROOT = ROOT / "models" / "openhands"

# ------------------------------------------------------------------------------------------- models (plan §3)
MODEL_DIR = ROOT / "results" / "kaggle_alifsayali_rumooz-rep-ft" / "results" / "rep_grid"
SEEDS = (0, 1, 2, 3, 4, 5)


def model_path(seed: int) -> Path:
    return MODEL_DIR / f"ctrl__shots-2__seed-{seed}__model.pt"


# ------------------------------------------------------------------------------------------- sets (plan §3)
CLEAN = ("hfad", "hassan", "p205")        # rep_common test sets, whole as frozen there (hassan cut to the sign)
PAKSIGN = "paksign"
PLUMB = "dict3"                           # plumbing check only: 3 dictionary TRAINING videos, never a test clip
SETS = (*CLEAN, PAKSIGN)
SET_CODE = {"hfad": 1, "hassan": 2, "p205": 3, "paksign": 4, "dict3": 9}
EXPECTED_N = {"hfad": 100, "hassan": 41, "p205": 100, "paksign": 273, "dict3": 3}


def _pak_words() -> list[str]:
    import csv

    with open(ROOT / "configs" / "paksign_words.csv", newline="", encoding="utf-8") as f:
        return [r["our_word_id"] for r in csv.DictReader(f) if r.get("decision") == "use"]


PAK_WORDS = tuple(_pak_words())           # the 11 words (PakSign plan Addendum 1)


def set_rows(name: str) -> list[dict]:
    """Rows {word_id, english_label, npz_path (relative to the landmarks root), start_frame, end_frame, signer}."""
    if name == PLUMB:
        rows = rc.read_rows("configs/test_pairs_100.csv")[:3]
        return [{"word_id": r["word_id"], "english_label": r["english_label"], "npz_path": rc.raw_to_rel(r["psl_path"]),
                 "start_frame": "", "end_frame": "", "signer": "dictionary"} for r in rows]
    rows = rc.test_rows(name)
    for r in rows:
        r.setdefault("signer", rc.TEST_SETS[name][3])
    return rows


def source(name: str) -> str:
    return "psl_dictionary" if name == PLUMB else rc.TEST_SETS[name][2]


def load_raw(row: dict, name: str, lm_root: Path = LANDMARKS, whole: bool = False) -> dict:
    """One clip as a gap_transforms clip (raw level, cut to start / end unless whole)."""
    from rumooz_ml import dataset as ds

    d = ds.load_npz(lm_root / row["npz_path"])
    w, h, fps = ds.geometry(d["meta"], source(name))
    xy = d["lm"][:, :75, :2].astype(np.float64)
    T = len(xy)
    t = d["t_ms"] / 1000.0 if d["t_ms"] is not None and len(d["t_ms"]) == T else np.arange(T) / float(fps)
    s = 0 if whole or not str(row.get("start_frame", "")).strip() else int(row["start_frame"])
    e = T - 1 if whole or not str(row.get("end_frame", "")).strip() else int(row["end_frame"])
    return {"xy": xy[s:e + 1], "t": np.asarray(t, np.float64)[s:e + 1], "width": int(w), "height": int(h),
            "fps": float(fps)}


def loader_cfg(blob_cfg: dict):
    from rumooz_ml import dataset as ds

    cfg = ds.LoaderConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in (blob_cfg or {}).items()})
    if cfg.vis_threshold is not None:
        raise SystemExit("refusing: the models' loader uses pose visibility; transformed clips carry none")
    if cfg.max_gap_s:
        raise SystemExit("refusing: the models' loader fills hand gaps; the plan assumes it does not")
    return cfg


def prepare(c: dict, cfg):
    """gap clip -> model input (2, T, 27) through the unchanged loader (prepare_clip, whole clip)."""
    from rumooz_ml import dataset as ds

    x, _ = ds.prepare_clip(c["xy"].astype(np.float32), c["fps"], c["width"], c["height"], None, None,
                           c["t"] * 1000.0, None, cfg)
    return x


def model_frame(x) -> np.ndarray:
    """(2, T, 27) -> (T, 27, 2), missing points NaN (they sit at the loader's missing_xy spot)."""
    a = np.asarray(x, dtype=np.float64).transpose(1, 2, 0).copy()
    miss = (np.abs(a[..., 0] - MISS_XY[0]) < 1e-3) & (np.abs(a[..., 1] - MISS_XY[1]) < 1e-3)
    a[miss] = np.nan
    return a


MISS_XY = (-3.78, -2.94)                  # rep_grid.yaml loader.missing_xy (checked against each model's loader_cfg)

# ------------------------------------------------------------------------------------------- variants (plan §5, §6)
# forward arm (clean sets): name -> ordered steps. Step order inside "all": rest, frame, capture rate, hands, elbows,
# jitter (as a phone would record: framing first, then what the camera and the extractor do to each frame).
FORWARD = {
    "base": (),
    "hands": ("a",),
    "jitter": ("b",),
    "fps": ("c",),
    "rest": ("d",),
    "frame": ("e",),
    "elbow": ("f",),
    "all": ("d", "e", "c", "a", "b"),          # primary: the five recording / extraction factors
    "all_f": ("d", "e", "c", "a", "f", "b"),   # secondary: plus elbow placement (set-up only if it is an extractor bias)
}
REVERSE = {
    "raw": (),
    "trim": ("R1",),
    "fill": ("R2",),
    "smooth": ("R3",),
    # smooth, then cut (the cut sees the smoothed clip). NO gap filling in "all" (review M4): rumooz_ml/dataset.py
    # records that a 0.3 s fill cut INCLUDE ST-GCN accuracy from 91% to 73%, and these models were trained without it.
    "all": ("R3", "R1"),
}
STOCHASTIC = {"a", "b"}
K_DRAWS = 5                                    # draws per clip for a variant with a random step; metrics averaged
GAP_SEED = 20261123


def n_draws(steps: tuple) -> int:
    return K_DRAWS if set(steps) & STOCHASTIC else 1


def variants(name: str) -> dict:
    return REVERSE if name == PAKSIGN else FORWARD


def clip_rng(name: str, variant: str, draw: int, i: int) -> np.random.Generator:
    """The same transformed clip for every model (paired), independent of the model and of the order of scoring."""
    vi = list(variants(name)).index(variant)
    return np.random.default_rng([GAP_SEED, SET_CODE[name], vi, draw, i])


def load_params(path: Path = PARAMS) -> dict:
    if not Path(path).is_file():
        raise SystemExit(f"no calibration file {path}: run scripts/gap_calibrate.py first")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def forward_params(P: dict, name: str) -> dict:
    """The forward parameters for clean set `name` (the plumbing set borrows HFAD's)."""
    f = P["forward"]
    key = "hfad" if name == PLUMB else name
    return {"hands": f["hands"], "capture_fps": f["capture_fps"], "rest": f["rest"], "frame": f["frame"],
            "jitter": f["jitter"][key], "jitter_all": f.get("jitter_all", {}).get(key), "elbow": f["elbow"][key], "rest_template": np.array(f["rest_template"][key])}


def apply_forward(c: dict, steps: tuple, fp: dict, rng: np.random.Generator) -> dict:
    out = gt.copy_clip(c)
    for s in steps:
        if s == "a":
            out = gt.drop_hands(out, fp["hands"]["targets"], {k: np.array(v) for k, v in fp["hands"]["run_s"].items()},
                                rng)
        elif s == "b":
            # alone: calibrated on the clean set; after other steps: calibrated on the clip those steps make (plan §4)
            j = fp["jitter"] if len(steps) == 1 else fp["jitter_all"]
            out = gt.jitter(out, j["sig_common"], j["sig_point"], j["sig_pose"], rng=rng)
        elif s == "c":
            out = gt.capture_rate(out, fp["capture_fps"])
        elif s == "d":
            r = fp["rest"]
            out = gt.add_rest(out, r["lead_in_s"], r["lead_out_s"], fp["rest_template"], r["trans_s"])
        elif s == "e":
            f = fp["frame"]
            out = gt.reframe(out, f["sw_frac"], tuple(f["centre"]), tuple(f["size"]))
        elif s == "f":
            e = fp["elbow"]
            out = gt.shift_elbows(out, tuple(e["dom"]), tuple(e["non"]))
        else:
            raise ValueError(s)
    return out


def apply_reverse(c: dict, steps: tuple, rp: dict, rest_ref, info: dict | None = None) -> dict:
    """info (optional): gets "trim" = the range R1 actually cut, in the frames of the clip R1 received (the earlier
    steps never change the number of frames)."""
    out = gt.copy_clip(c)
    for s in steps:
        if s == "R1":
            out, tr = gt.trim_to_sign(out, rest_ref, rp["min_keep"])
            if info is not None:
                info["trim"] = tr
        elif s == "R2":
            out = gt.fill_gaps(out, rp["fill_max_gap_s"])
        elif s == "R3":
            out = gt.smooth(out, rp["smooth_sigma_s"])
        else:
            raise ValueError(s)
    return out


def pak_rest_refs(rows: list[dict], lm_root: Path = LANDMARKS) -> dict:
    """PakSign person -> rest pose for the trim rule, pooled over that person's test clips (points only; as
    rep_trim.py pools person205's rest pose over his clips)."""
    from rumooz_ml.hassan import rest_reference, wrist_rel

    by: dict[str, list] = {}
    for r in rows:
        c = load_raw(r, PAKSIGN, lm_root)
        p = np.concatenate([gt.to_px(c), np.zeros(c["xy"].shape[:2] + (1,))], -1)
        by.setdefault(r["signer"], []).append(wrist_rel(p, c["fps"]))
    return {k: rest_reference(v) for k, v in by.items()}


def transformed_clips(name: str, P: dict, lm_root: Path = LANDMARKS, only: list[str] | None = None):
    """Yield (variant, draw, clip index, row, gap clip, info) for every variant of the set's arm; info holds the
    trim range R1 used (reverse arm) or nothing."""
    rows = set_rows(name)
    V = variants(name)
    if name == PAKSIGN:
        refs = pak_rest_refs(rows, lm_root)
    else:
        fp = forward_params(P, name)
    for i, r in enumerate(rows):
        c = load_raw(r, name, lm_root)
        for v, steps in V.items():
            if only and v not in only:
                continue
            for k in range(n_draws(steps)):
                info: dict = {}
                if name == PAKSIGN:
                    yield v, k, i, r, apply_reverse(c, steps, P["reverse"], refs[r["signer"]], info), info
                else:
                    yield v, k, i, r, apply_forward(c, steps, fp, clip_rng(name, v, k, i)), info


# ------------------------------------------------------------------------------------------- rules (plan §7)
Z = 1.645                  # one-sided 5%
Z_SETUP = 1.96             # the first verdict may come from either arm: 2.5% per arm
SHARE = 0.5                # "most" = more than half of the matched-word gap
N_BOOT = 10000
BOOT_SEED = 0
V_SETUP = "MODELLED SET-UP EXPLAINS MOST OF THE GAP"
V_NOT = "MODELLED SET-UP DOES NOT EXPLAIN THE GAP"
V_NOT_SUFFIX = "(people, sign form, or set-up we did not model)"
V_CANNOT = "CANNOT TELL"
VERDICTS = (V_SETUP, V_NOT, V_CANNOT)
MAX_NAN_SHARE = 0.05       # review L: refuse if more than 5% of the bootstrap replicates of a rule quantity are NaN


def label(v: str) -> str:
    """The verdict as printed: the second one always carries its suffix (review H1)."""
    return f"{v} {V_NOT_SUFFIX}" if v == V_NOT else v

# ------------------------------------------------------------------------------------------- freeze (plan §8)
SCRIPTS = ["scripts/gap_common.py", "scripts/gap_transforms.py", "scripts/gap_calibrate.py", "scripts/gap_score.py",
           "scripts/gap_stats.py", "tests/test_gap.py"]
CODE_DEPS = ["scripts/rep_common.py", "scripts/st_trim.py", "rumooz_ml/dataset.py", "rumooz_ml/hassan.py",
             "rumooz_ml/train.py", "rumooz_ml/openhands_compat.py"]
LISTS = ["configs/test_pairs_100.csv", "configs/hassan_test_pairs.csv", "configs/rep_test_p205.csv",
         "configs/paksign_test.csv", "configs/paksign_words.csv"]


def core_files() -> list[str]:
    data = sorted({f"data/landmarks/{r['npz_path']}" for s in SETS for r in set_rows(s)})
    models = [model_path(s).relative_to(ROOT).as_posix() for s in SEEDS]
    return list(dict.fromkeys(SCRIPTS + CODE_DEPS + LISTS + [PARAMS.relative_to(ROOT).as_posix()] + models + data))


def section(text: str, heading: str) -> str | None:
    """The text of the section whose heading LINE starts with `heading` (up to the next "## " line), or None.
    Line-start only: a mention of the heading inside a sentence or a quote does not count (v2 fix)."""
    t = text.replace("\r\n", "\n")
    m = re.search(rf"^{re.escape(heading)}\b.*$", t, re.M)
    if not m:
        return None
    return t[m.end():].split("\n## ", 1)[0]


def addendum(text: str) -> dict:
    out = {"files": {}, "commit": None}
    sec = section(text, "## Addendum 1")
    if sec is None:
        return out
    out["files"] = dict(re.findall(r"^- `([^`]+)` sha256 `([0-9a-f]{64})`", sec, re.M))
    m = re.search(r"^- plan text frozen at commit `([0-9a-f]{7,40})`", sec, re.M)
    out["commit"] = m.group(1) if m else None
    return out


def paksign_addendum_ok(text: str) -> bool:
    sec = section(text, PAK_ADDENDUM)
    return sec is not None and "PHONE_GAP_PLAN" in sec


def _git_body(commit: str) -> str | None:
    r = subprocess.run(["git", "show", f"{commit}:{PLAN_REL}"], cwd=ROOT, capture_output=True)
    return None if r.returncode else r.stdout.decode("utf-8")


def check_frozen(plan: Path | None = None, pak_plan: Path | None = None, root: Path = ROOT, git_body=_git_body,
                 core=core_files) -> dict:
    """Refuse (SystemExit) unless the plan has Addendum 1 listing every core file with a matching hash, a plan-commit
    line whose text above Addendum 1 equals the current text, and the PakSign plan has Addendum 7 pointing here."""
    plan = Path(plan or PLAN)
    text = plan.read_text(encoding="utf-8") if plan.is_file() else ""
    if section(text, "## Addendum 1") is None:
        raise SystemExit("refusing: the phone-gap plan has no Addendum 1 (freeze) yet")
    a = addendum(text)
    unlisted = [p for p in core() if p not in a["files"]]
    if unlisted:
        raise SystemExit(f"refusing: Addendum 1 does not freeze {len(unlisted)} core files: {unlisted[:5]}")
    bad = [p for p, h in a["files"].items() if not (root / p).is_file() or rc.text_sha256(root / p) != h]
    if bad:
        raise SystemExit(f"refusing: frozen files changed or missing: {bad[:10]}")
    if a["commit"] is None:
        raise SystemExit("refusing: Addendum 1 names no frozen plan commit")
    old = git_body(a["commit"])
    body = lambda t: t.replace("\r\n", "\n").split("\n## Addendum 1", 1)[0]  # noqa: E731
    if old is None or body(old) != body(text):
        raise SystemExit(f"refusing: the plan text above Addendum 1 differs from commit {a['commit']}")
    pp = Path(pak_plan or PAK_PLAN)
    if not paksign_addendum_ok(pp.read_text(encoding="utf-8") if pp.is_file() else ""):
        raise SystemExit("refusing: the PakSign plan has no Addendum 7 pointing to PHONE_GAP_PLAN.md")
    return a


def _git(args: list[str]) -> tuple[int, bytes]:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return r.returncode, r.stdout


def lf(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


FROZEN_CODE_PREFIXES = ("scripts/", "configs/", "tests/", "rumooz_ml/", "docs/")


def commit_problems(commit: str, files: dict[str, str], git=_git) -> list[str]:
    """Every frozen file under scripts/, configs/, tests/, rumooz_ml/, docs/ must have its frozen hash (line endings
    normalised) at `commit` (review M3; own check, rep_common untouched). -> problems (empty = fine)."""
    if not commit or str(commit).endswith("-dirty") or commit in ("?", "unknown"):
        return [f"code commit {commit!r} is not a clean commit"]
    import hashlib

    bad = []
    for p, h in files.items():
        if not p.startswith(FROZEN_CODE_PREFIXES):
            continue
        rc_, out = git(["show", f"{commit}:{p}"])
        if rc_ or hashlib.sha256(lf(out)).hexdigest() != h:
            bad.append(p)
    return [f"at commit {commit}, {len(bad)} frozen code files differ or are absent: {bad[:5]}"] if bad else []


def scoring_guards(name: str, out: Path, params_path: Path, frozen: dict, git=_git,
                   plan: Path | None = None, pak_plan: Path | None = None) -> list[str]:
    """Refusals for scoring a TEST set (review M3), after check_frozen: only the frozen params.json; a clean tree; both
    plan files committed at HEAD exactly as they are on disk; no earlier output of this set in `out` (scored once);
    every frozen code file at its frozen hash in HEAD. -> problems (empty = fine)."""
    probs = []
    if Path(params_path).resolve() != PARAMS.resolve():
        probs.append(f"--params {params_path}: a test set is scored only with the frozen {PARAMS.relative_to(ROOT)}")
    if git(["diff", "--quiet", "HEAD"])[0] != 0:
        probs.append("the working tree has changes to tracked files (commit or discard them first)")
    for p, rel in ((Path(plan or PLAN), PLAN_REL), (Path(pak_plan or PAK_PLAN), "docs/ml/PAKSIGN_TEST_PLAN.md")):
        rc_, head = git(["show", f"HEAD:{rel}"])
        disk = p.read_bytes() if p.is_file() else b""
        if rc_ or lf(head) != lf(disk):
            probs.append(f"{rel} is not committed at HEAD as it is on disk (its addendum must be committed first)")
    done = sorted(q.name for q in Path(out).glob(f"{name}__seed-*")) if Path(out).is_dir() else []
    if done:
        probs.append(f"{name} was already scored into {out} ({done[:3]}...): a test set is scored once, never again")
    rc_, head = git(["rev-parse", "--short", "HEAD"])
    probs += commit_problems(head.decode().strip() if not rc_ else "unknown", frozen.get("files", {}), git)
    return probs


def git_commit() -> str:
    try:
        c = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
        return c + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def freeze_lines() -> list[str]:
    """The hash lines and the plan-commit line for the plan's Addendum 1 (plan §8). The plan text must be committed
    as it is first."""
    files = core_files()
    missing = [p for p in files if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit(f"cannot freeze: {len(missing)} files missing: {missing[:5]}")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", PLAN_REL], cwd=ROOT, capture_output=True).returncode == 0
    if not tracked or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", PLAN_REL], cwd=ROOT).returncode:
        raise SystemExit(f"cannot freeze: {PLAN_REL} is not committed as it is (commit the plan text first)")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    return [f"- `{p}` sha256 `{rc.text_sha256(ROOT / p)}`" for p in files] + [f"- plan text frozen at commit `{commit}`"]


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze-lines"]:
        print("\n".join(freeze_lines()))
    else:
        raise SystemExit("usage: python -I scripts/gap_common.py freeze-lines")
