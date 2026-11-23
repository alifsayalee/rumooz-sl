r"""Write the kernel folder, the data-dataset staging folder and (optionally) the code bundle of the arm-position
experiment under kaggle_upload/arm/ (git-ignored). Plan: docs/ml/ARM_AUG_PLAN.md §5, §7. Wrapper =
scripts/m6_kaggle_kernels.py's (live console log, heartbeat, progress file, fail fast without GPU / internet, hard stop,
resume). Builds folders only: NOTHING is uploaded, created or pushed.

    .venv\Scripts\python -I scripts\arm_kaggle_kernels.py [--user alifsayali] [--code]
    (after the freeze, by hand, from inside each folder: a relative -p once failed, project log §34c)
    kaggle datasets create -p .        (in kaggle_upload\arm\rumooz-arm-data; private by default)
    kaggle datasets create -p .        (in kaggle_upload\arm\code_<user>: rumooz-code-arm, from the freeze commit)
    kaggle kernels push -p D:\rumooz\kaggle_upload\arm\<user>\rumooz-arm-ft --accelerator NvidiaTeslaT4

Kernel rumooz-arm-ft (T4, private, 4 runs side by side, hard stop 7 h): scripts/arm_kaggle_run.py on
configs/experiments/arm/arm_grid.yaml (6 arms x seeds 0-5 = 36 runs); the console shows no
metric (arm_kaggle_run.console_ok) and the wrapper prints no summary file. Datasets, as scripts/rep_kaggle_kernels.py:
<user>/rumooz-code-arm (code), <user>/rumooz-psl-landmarks (dictionary + HFAD, face-stripped), <user>/rumooz-paksign-data
(PakSign + Hassan test clips), <user>/rumooz-rep-data (person205's 100 test files, unchanged), <user>/rumooz-fdmse-ckpts
(J), plus the new <user>/rumooz-arm-data.

rumooz-arm-data is FLAT: every aug_arm file (training copies of arm_sym / arm_pak and the elbow test copies; points
only, face rows NaN) under a flat name ('/' -> '__'), plus arm_data_manifest.csv: one row per file the run needs, with
its relative path under the landmarks root, size and SHA-256. Role "data" = in this dataset; role "verify" = from the
other datasets (dictionary takes and HFAD-old from rumooz-psl-landmarks with the SHA-256 of its parts manifest;
PakSign and Hassan from rumooz-paksign-data; person205 from rumooz-rep-data; unchanged files). The run places every file
by its relative path and refuses to start unless every row's file is there with that SHA-256 and every test set has
exactly its stated number of clips.

--code builds rumooz-code-arm.zip (rumooz_ml/, scripts/, configs/, requirements, OpenHands) and then runs
scripts/kaggle_preflight.py on it against the person205 grid's ctrl run (data hash 8f9ea3ffc3cc) and the bundle's
GIT_COMMIT; it refuses to finish unless the pre-flight passes (--allow-dirty: testing only, reports and goes on).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import arm_common as ac  # noqa: E402
import rep_common as rc  # noqa: E402

OUT = ROOT / "kaggle_upload" / "arm"
GRID = ac.GRID_YAML.relative_to(ROOT).as_posix()
MANIFEST = "arm_data_manifest.csv"        # = scripts/arm_kaggle_run.py's MANIFEST
NPZ_KEYS = {"lm", "meta", "vis", "t_ms", "luma"}
SLUG = "rumooz-arm-ft"
DEFAULT_CKPT = "dataset:{user}/rumooz-fdmse-ckpts"
PREFLIGHT_REF = ac.REF_GRID / "ctrl__shots-2__seed-0.json"     # its data_hash is the reference 8f9ea3ffc3cc

_spec = importlib.util.spec_from_file_location("m6_kaggle_kernels", ROOT / "scripts" / "m6_kaggle_kernels.py")
m6k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m6k)


def flat_name(rel: str) -> str:
    return rel.replace("/", "__")


def verify_rows(lm_root: Path = ac.LANDMARKS, kaggle_manifest: Path = ac.KAGGLE_LM_MANIFEST) -> list[dict]:
    """Files the run gets from the other datasets, with the SHA-256 they have there."""
    kag = {f["path"]: f for f in json.loads(Path(kaggle_manifest).read_text(encoding="utf-8"))["files"]}
    tp = ac.test_paths()
    need = set(tp["hfad"]) | set(ac.list_paths("dup")) | {rc.rel_npz(r["npz_path"]) for r in ac.dictionary_takes()}
    rows = []
    for p in sorted(need):
        if p not in kag:
            raise SystemExit(f"{p} is not in {kaggle_manifest}")
        rows.append({"flat": "", "rel_path": p, "size": kag[p]["size"], "sha256": kag[p]["sha256"], "role": "verify",
                     "source": "rumooz-psl-landmarks"})
    for t, src in (("hassan", "rumooz-paksign-data"), ("paksign", "rumooz-paksign-data"), ("p205", "rumooz-rep-data")):
        for p in tp[t]:
            rows.append({"flat": "", "rel_path": p, "size": (lm_root / p).stat().st_size,
                         "sha256": rc.file_sha256(lm_root / p), "role": "verify", "source": src})
    return rows


def build_arm_data(user: str, dest: Path, lm_root: Path = ac.LANDMARKS,
                   kaggle_manifest: Path = ac.KAGGLE_LM_MANIFEST) -> Path:
    """Staging folder of the private rumooz-arm-data dataset: the aug_arm npz (flat names), the manifest, metadata."""
    used = ac.data_files_used()
    missing = [p for p in used if not (lm_root / p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} aug_arm files missing (first {missing[0]}): run scripts/arm_make_sets.py")
    old_manifest = (dest / MANIFEST).read_bytes() if (dest / MANIFEST).is_file() else None
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    rows = []
    for p in used:
        src = lm_root / p
        with np.load(src, allow_pickle=False) as z:   # points only: refuse anything but the landmark file's arrays
            extra = set(z.files) - NPZ_KEYS
            if extra or "lm" not in z.files:
                raise SystemExit(f"{src}: unexpected arrays {sorted(extra)} (points only)")
        shutil.copy2(src, dest / flat_name(p))
        rows.append({"flat": flat_name(p), "rel_path": p, "size": src.stat().st_size,
                     "sha256": rc.file_sha256(dest / flat_name(p)), "role": "data", "source": "rumooz-arm-data"})
    assert len({r["flat"] for r in rows}) == len(rows)
    rows += verify_rows(lm_root, kaggle_manifest)
    with open(dest / MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if old_manifest is not None and old_manifest != (dest / MANIFEST).read_bytes():
        raise SystemExit(f"the rebuilt {MANIFEST} differs from the one that was there (a data file changed?): after "
                         f"the freeze lines the data staging must not change; restore the frozen files")
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": "rumooz-arm-data", "id": f"{user}/rumooz-arm-data", "licenses": [{"name": "other"}]}, indent=1),
        encoding="utf-8")
    n = sum(r["role"] == "data" for r in rows)
    size = sum(int(r["size"]) for r in rows if r["role"] == "data")
    print(f"wrote {dest} ({n} npz, {size / 1e6:.1f} MB, + {MANIFEST} with {len(rows) - n} verify rows)")
    return dest


def frozen_names() -> set[str]:
    return set(ac.SCRIPTS) | {GRID, "tests/test_arm.py"} | {a[2] for a in ac.ARMS.values() if a[2]} | \
        {v[0] for v in ac.TEST_SETS.values()} | {ac.OFFSETS_CSV}


def build_code(user: str, dest: Path, allow_dirty: bool = False, preflight: bool = True) -> Path:
    """kaggle_upload/arm/code_<user>/: rumooz-code-arm.zip (as rep_kaggle_kernels.build_code) + dataset-metadata.json,
    then the pre-flight. Refuses a dirty tree unless allow_dirty (the real upload must come from the freeze commit)."""
    every = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    frozen = frozen_names()
    loose = [ln for ln in every.splitlines() if ln[3:].strip().replace("\\", "/") in frozen
             or ln[3:].strip().replace("\\", "/").startswith(("configs/arm_", "configs/experiments/arm", "scripts/arm_"))]
    if (loose or tracked.strip()) and not allow_dirty:
        raise SystemExit(f"refusing to package code from a dirty tree ({len(loose)} experiment files not committed, "
                         f"{len(tracked.splitlines())} tracked files changed)")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    commit += "-dirty" if (tracked.strip() or loose) else ""
    if dest.exists():
        shutil.rmtree(dest)
    stage = dest / "rumooz-code-arm"
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".ipynb_checkpoints")
    for d in ("rumooz_ml", "scripts", "configs"):
        shutil.copytree(ROOT / d, stage / d, ignore=ign)
    for f in ("requirements-core.txt", "requirements-train.txt", "README.md", "CLAUDE.md"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, stage / f)
    oh, oh_dst = ROOT / "third_party" / "OpenHands", stage / "third_party" / "OpenHands"
    shutil.copytree(oh / "openhands", oh_dst / "openhands", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "assets"))
    for sub in ("examples/ssl", "examples/configs/include"):
        shutil.copytree(oh / sub, oh_dst / sub, ignore=ign)
    if (oh / "LICENSE").exists():
        shutil.copy2(oh / "LICENSE", oh_dst / "LICENSE")
    (stage / "GIT_COMMIT").write_text(commit + "\n", encoding="utf-8")
    zp = dest / "rumooz-code-arm.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage).as_posix())
    shutil.rmtree(stage)
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": "rumooz-code-arm", "id": f"{user}/rumooz-code-arm", "licenses": [{"name": "other"}]}, indent=1),
        encoding="utf-8")
    print(f"wrote {dest} (commit {commit})")
    if preflight:
        pf = importlib.util.spec_from_file_location("kaggle_preflight", ROOT / "scripts" / "kaggle_preflight.py")
        kp = importlib.util.module_from_spec(pf)
        pf.loader.exec_module(kp)
        code = kp.run(zp, GRID, PREFLIGHT_REF, None, kp.DEFAULT_MANIFEST, kp.DEFAULT_LANDMARKS, ROOT)
        if code != 0 and not allow_dirty:
            raise SystemExit(f"the pre-flight failed on {zp}: do not upload this bundle")
    return dest


def ft_steps(workers: int) -> list[dict]:
    return [{"name": "grid_arm", "script": "scripts/arm_kaggle_run.py", "min_h": 0.5,
             "args": ["--config", GRID, "--workers", str(workers), "--hard-stop-h", "{HS}"]}]


def kernel_meta(user: str, code_dataset: str, arm_dataset: str, ckpt_sources: list[str],
                resume_kernel: str | None = None) -> dict:
    ck_data = [s.split(":", 1)[1] for s in ckpt_sources if s.startswith("dataset:")]
    ck_kern = [s for s in ckpt_sources if not s.startswith("dataset:")]
    return {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": f"{SLUG.replace('-', '_')}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{code_dataset}", f"{user}/rumooz-psl-landmarks", f"{user}/rumooz-paksign-data",
                                f"{user}/rumooz-rep-data", f"{user}/{arm_dataset}", *ck_data],
            "competition_sources": [], "kernel_sources": ck_kern + ([resume_kernel] if resume_kernel else [])}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", default="alifsayali", help="account that owns / runs the kernel and its datasets")
    ap.add_argument("--code-dataset", default="rumooz-code-arm")
    ap.add_argument("--arm-dataset", default="rumooz-arm-data")
    ap.add_argument("--ckpt-source", action="append", default=[],
                    help="the J checkpoint: dataset:OWNER/SLUG or a kernel output OWNER/SLUG "
                         "(default dataset:<user>/rumooz-fdmse-ckpts, as the person205 kernel)")
    ap.add_argument("--resume-kernel", help="OWNER/SLUG of an earlier rumooz-arm-ft output to continue from")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hard-stop-h", type=float, default=7.0, help="wall-time hard stop (plan §5: 7 h)")
    ap.add_argument("--code", action="store_true", help="also build the code dataset zip and run the pre-flight")
    ap.add_argument("--allow-dirty", action="store_true", help="(testing only) package a dirty tree")
    ap.add_argument("--no-data", action="store_true",
                    help="skip the data staging folder (use it after the freeze: the staged data are frozen)")
    ap.add_argument("--out", help="folder for the kernel and staging folders (default kaggle_upload/arm)")
    a = ap.parse_args(argv)
    u = a.user
    out = Path(a.out) if a.out else OUT
    if not a.no_data:
        build_arm_data(u, out / a.arm_dataset)
    if a.code:
        build_code(u, out / f"code_{u}", a.allow_dirty)
    meta = kernel_meta(u, a.code_dataset, a.arm_dataset, a.ckpt_source or [DEFAULT_CKPT.format(user=u)], a.resume_kernel)
    m6k.write_kernel(out / u / SLUG, meta, ft_steps(a.workers), [],   # no summary: aggregate.md stays sealed (§7)
                     a.code_dataset, gpu=True, hard_stop_h=a.hard_stop_h)


if __name__ == "__main__":
    main()
