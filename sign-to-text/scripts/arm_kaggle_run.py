"""Arm-position experiment on Kaggle (docs/ml/ARM_AUG_PLAN.md §5, §7): set up landmarks and checkpoint J as
scripts/rep_kaggle_run.py does, add the PakSign and Hassan test clips, person205's 100 test files (from rumooz-rep-data)
and the aug_arm files (rumooz-arm-data), refuse to start unless every file the run needs is there with its frozen
SHA-256 and every test set has exactly its clips, then run configs/experiments/arm/arm_grid.yaml (36 runs, resumable).

    python -u scripts/arm_kaggle_run.py [--config configs/experiments/arm/arm_grid.yaml] [--workers 4]

Inputs (attached to the kernel, found under /kaggle/input at any depth):
  rumooz-psl-landmarks   dictionary + HFAD landmarks (face-stripped; merged and checked against its parts manifest)
  rumooz-paksign-data    flat: the 273 PakSign test clips, Hassan's 41 clip npz and paksign_manifest_used.csv
  rumooz-rep-data        flat: person205 + Tasks npz + rep_data_manifest.csv (only the 100 person205 test files are used)
  rumooz-arm-data        flat: aug_arm npz under flat names ('/' -> '__') + arm_data_manifest.csv
  checkpoint             joint_stgcn.ckpt (J)
Output: /kaggle/working/results/arm_grid/ and results/SEALED_train_grid_console.log. The Kaggle console shows only
progress, counts, hashes and losses (console_ok): every per-test-set metric line and the aggregate table go to the
sealed log only. Nobody opens a run JSON, aggregate.md / aggregate.csv / results.csv, train_grid.log or the sealed log
before scripts/arm_stats.py has passed its gates (plan §7).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import arm_common as ac  # noqa: E402
from rumooz_ml import kaggle_setup as ks  # noqa: E402
from scripts.paksign_kaggle_run import MARKER, copy_listed  # noqa: E402
from scripts.st_kaggle_run import grid_checkpoint  # noqa: E402

MANIFEST = "arm_data_manifest.csv"
REP_MANIFEST = "rep_data_manifest.csv"
SEALED_LOG = "SEALED_train_grid_console.log"   # the trainer's full output; opened only after the scorer's gates pass

# Console hygiene (plan §7): the Kaggle console shows progress, counts, hashes and losses only. A trainer line reaches
# the console only if it starts with one of these and carries no metric word; everything else (the [result] /
# [result-extra] lines, the aggregate table, anything unknown) goes to the sealed log only.
SHOW = ("[data]", "[extra-test]", "[extra-train]", "[grid]", "[run]", "[progress]", "[workers]", "===", "stage 1:",
        "stage 2:", "epoch ", "WARNING", "Traceback", "File \"", "checkpoint ")
HIDE_WORDS = re.compile(r"top-?\d|acc|\brr\b|\bmrr\b|recall|correct|result|\|")
ERROR_LINE = re.compile(r"^\w*(Error|Exception)\b")


def console_ok(line: str) -> bool:
    """True if a trainer output line may be shown on the Kaggle console."""
    s = line.strip()
    if not s:
        return False
    if HIDE_WORDS.search(s.lower()):
        return False
    return s.startswith(SHOW) or bool(ERROR_LINE.match(s))


RUN_JSON = re.compile(r"__shots-\d+__seed-\d+\.json$")


def finished_runs(grid_dir: Path | None) -> int:
    """Number of finished runs = run JSON files in the grid folder (counted by name only; never opened)."""
    if grid_dir is None or not Path(grid_dir).is_dir():
        return 0
    return sum(1 for q in Path(grid_dir).iterdir() if RUN_JSON.search(q.name))


def run_filtered(cmd: list[str], sealed: Path, out=print, grid_dir: Path | None = None, total: int = 0,
                 every_s: float = 120.0) -> int:
    """Run the trainer; every line goes to the sealed log, only console_ok lines to the console; hidden lines are
    counted. With 4 workers the trainer's own run / epoch / progress lines come from the workers and are not on this
    pipe, so a thread prints "[runs] k of N finished" every `every_s` seconds from the count of run JSON files (no
    metric, files never opened). -> exit code."""
    import threading

    sealed.parent.mkdir(parents=True, exist_ok=True)
    hidden = 0
    stop = threading.Event()

    def counter():
        while not stop.wait(every_s):
            out(f"[runs] {finished_runs(grid_dir)} of {total} finished", flush=True)

    th = threading.Thread(target=counter, daemon=True)
    th.start()
    with open(sealed, "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
        for line in p.stdout:
            log.write(line)
            log.flush()
            if console_ok(line):
                out(line.rstrip("\n"), flush=True)
            else:
                hidden += 1
        code = p.wait()
    stop.set()
    out(f"[runs] {finished_runs(grid_dir)} of {total} finished", flush=True)
    out(f"[console] {hidden} trainer lines hidden from the console (metrics, tables, other); all of them are in "
        f"{sealed.name}, sealed until the scorer's gates pass", flush=True)
    return code


def read_manifest(input_root: Path, name: str) -> tuple[Path, list[dict]]:
    hits = ks.find_files(input_root, name)
    if len(hits) != 1:
        raise ks.SetupError(f"{len(hits)} {name} under {input_root}: attach exactly one dataset that holds it")
    with open(hits[0], newline="", encoding="utf-8") as f:
        return hits[0].parent, list(csv.DictReader(f))


def place(src: Path, rows: list[dict], lm_root: Path, only: set[str] | None = None) -> int:
    """Copy every role-'data' file (or only those whose rel_path is in `only`) from a flat dataset to
    <lm_root>/<rel_path> (never by bare name, never over an existing file)."""
    n = 0
    for r in rows:
        if r["role"] != "data" or (only is not None and r["rel_path"] not in only):
            continue
        if not (src / r["flat"]).is_file():
            raise ks.SetupError(f"{r['flat']} (for {r['rel_path']}) missing in {src}")
        dst = lm_root / r["rel_path"]
        if dst.exists():
            raise ks.SetupError(f"{r['rel_path']} already exists under {lm_root}: refusing to overwrite")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / r["flat"], dst)
        n += 1
    if only is not None and n != len(only):
        raise ks.SetupError(f"{len(only) - n} of the {len(only)} wanted files are not in the manifest at {src}")
    return n


def verify_all(rows: list[dict], lm_root: Path) -> dict[str, int]:
    """Every manifest row's file is at <lm_root>/<rel_path> with its SHA-256; the manifest covers every list and test
    file and the 2-shot dictionary takes; every test set has exactly arm_common.EXPECTED_N clips present (a smaller
    test set is refused). -> clips per test set."""
    bad = [r["rel_path"] for r in rows if not (lm_root / r["rel_path"]).is_file()
           or ks.sha256_file(lm_root / r["rel_path"]) != r["sha256"]]
    if bad:
        raise ks.SetupError(f"{len(bad)} files missing or not as frozen (SHA-256): {bad[:5]}")
    listed = {r["rel_path"] for r in rows}
    need = {p for ps in ac.test_paths().values() for p in ps} | set(ac.data_files_used())
    need |= {ac.rc.rel_npz(r["npz_path"]) for r in ac.dictionary_takes()}
    for arm in ac.ARMS:
        need |= set(ac.list_paths(arm))
    if need - listed:
        raise ks.SetupError(f"{len(need - listed)} list / test files are not in {MANIFEST}: {sorted(need - listed)[:5]}")
    counts = {}
    for t, ps in ac.test_paths().items():
        counts[t] = sum((lm_root / p).is_file() for p in ps)
        if counts[t] != ac.EXPECTED_N[t] or len(ps) != ac.EXPECTED_N[t]:
            raise ks.SetupError(f"test set {t}: {counts[t]} of {len(ps)} clips present, the plan says {ac.EXPECTED_N[t]}")
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/arm/arm_grid.yaml", help="relative to the code root")
    ap.add_argument("--workers", default="4")
    ap.add_argument("--input-root")
    ap.add_argument("--scratch")
    ap.add_argument("--out", help="results folder (default /kaggle/working/results)")
    ap.add_argument("--hard-stop-h", type=float, help="(informational) time the wrapper gives this step")
    ap.add_argument("--setup-only", action="store_true", help="prepare and verify the data, do not train")
    a, rest = ap.parse_known_args(argv)
    t0 = time.time()
    input_root = ks.kaggle_input_root(a.input_root)
    scratch = ks.scratch_root(a.scratch)
    out = Path(a.out) if a.out else ks.kaggle_working_root(None) / "results"
    code_src = HERE.parent
    print(f"input {input_root} | scratch {scratch} | out {out} | code {code_src} | step budget {a.hard_stop_h} h",
          flush=True)
    try:
        ckpt = grid_checkpoint(code_src / a.config)
        lm_root = ks.prepare_landmarks(input_root, scratch / "landmarks")
        ck_root = ks.prepare_checkpoints(scratch / "models" / "openhands", names=["include_stgcn"],
                                         attached_roots=ks.find_attached_checkpoints(input_root))
        if ks.install_own_checkpoint(input_root, ck_root, ckpt) is None:
            raise ks.SetupError(f"checkpoint {ckpt}.ckpt not found under {input_root}")
        hits = ks.find_files(input_root, MARKER)
        if len(hits) != 1:
            raise ks.SetupError(f"{len(hits)} {MARKER} under {input_root}: attach exactly one rumooz-paksign-data dataset")
        data = hits[0].parent
        tp = ac.test_paths()
        copy_listed(data, lm_root / "paksign", [Path(p).name for p in tp["paksign"]], "PakSign")
        copy_listed(data, lm_root / "hassan", [Path(p).name for p in tp["hassan"]], "Hassan")
        rsrc, rrows = read_manifest(input_root, REP_MANIFEST)
        n_p205 = place(rsrc, rrows, lm_root, only=set(tp["p205"]))
        src, rows = read_manifest(input_root, MANIFEST)
        n = place(src, rows, lm_root)
        counts = verify_all(rows, lm_root)
    except ks.SetupError as e:
        sys.exit(f"ERROR: {e}")
    print(f"checkpoint {ckpt}; {n_p205} person205 files and {n} aug_arm files placed; {len(rows)} files verified by "
          f"SHA-256; test clips {counts}", flush=True)
    if a.setup_only:
        return
    code = scratch / "rumooz_code" / "rumooz"
    shutil.copytree(code_src, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    cmd = [sys.executable, "-u", str(code / "scripts" / "train_grid.py"), str(code / a.config), "--root", str(code),
           "--set", f"paths.landmarks_root={lm_root}", "--set", f"paths.models_root={ck_root}",
           "--set", f"paths.out_dir={out / Path(a.config).stem}", "--workers", str(a.workers), *rest]
    print(f"setup {time.time() - t0:.0f} s\n" + " ".join(cmd), flush=True)
    total = len(ac.ARMS) * len(ac.SEEDS)
    sys.exit(run_filtered(cmd, out / SEALED_LOG, grid_dir=out / Path(a.config).stem, total=total))


if __name__ == "__main__":
    main()
