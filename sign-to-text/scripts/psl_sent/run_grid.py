r"""Stage A / A2 grid (PSL_SENTENCE_PLAN.md v2 section 3, Addendum 4): 13 or 7 runs, one train_run.py process per GPU, queued.

    python -I scripts/psl_sent/run_grid.py --steps N --batch 32 --max-len 600 \
        --points /kaggle/input/<data>/psl_sent_points_v1.npz --sentences /kaggle/input/<data>/psl_sentences_hfad_v0.jsonl \
        --folds-dir <code>/configs/psl_sent/folds --out /kaggle/working/psl_sent_runs

Runs: arms W, R, S, SM x folds 1, 2, 3 with seed 0, plus arm S on fold 1 with seed 1. Longest first (SM).
With --stage A2 (Addendum 4): S2M, S2 x folds 1, 2, 3 with seed 0, plus S2 on fold 1 with seed 1 (7 runs).
Resumable: a run whose folder has done.json is skipped (copy an earlier output folder into --out first).
A technical failure (train_run exit code 3) is repeated with the same settings, at most --retries times.
A leak-guard stop (exit code 4) is never repeated. Each run's console goes to <out>/logs/<run>.log and the
state of the grid to <out>/grid_status.json. No scores are computed here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

ARMS_ORDER = ("SM", "W", "R", "S")


def grid_runs(stage: str = "A") -> list[tuple[str, int, int]]:
    """Stage A: 13 runs (W, R, S, SM x 3 folds, seed 0; S fold 1 seed 1).
    Stage A2 (Addendum 4): 7 runs (S2M, S2 x 3 folds, seed 0; S2 fold 1 seed 1). Longest first."""
    if stage == "A2":
        runs = [(arm, fold, 0) for arm in ("S2M", "S2") for fold in (1, 2, 3)]
        runs.append(("S2", 1, 1))
        return runs
    if stage != "A":
        raise ValueError(stage)
    runs = [(arm, fold, 0) for arm in ARMS_ORDER for fold in (1, 2, 3)]
    runs.append(("S", 1, 1))
    return runs


def run_name(arm: str, fold: int, seed: int) -> str:
    return f"{arm}_fold{fold}_seed{seed}"


def n_gpus(spec: str) -> int:
    if spec != "auto":
        return int(spec)
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
        return sum(1 for line in out.splitlines() if line.startswith("GPU "))
    except Exception:  # noqa: BLE001
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--points", required=True)
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--folds-dir", default=str(ROOT / "configs" / "psl_sent" / "folds"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto", help="number of GPUs to use, or 'auto'; 0 = one CPU process")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated run names (default: all runs of the stage)")
    ap.add_argument("--stage", choices=["A", "A2"], default="A",
                    help="A = the 13 stage-A runs (default); A2 = the 7 runs of Addendum 4 (S2, S2M)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    runs = grid_runs(a.stage)
    if a.only:
        keep = {k.strip() for k in a.only.split(",") if k.strip()}
        unknown = keep - {run_name(*r) for r in runs}
        if unknown:
            print(f"ERROR: --only names no run of the grid: {sorted(unknown)}", flush=True)
            return 2
        runs = [r for r in runs if run_name(*r) in keep]
    g = n_gpus(a.gpus)
    if a.gpus == "auto" and g == 0:
        print("REFUSED: --gpus auto found no GPU", flush=True)
        return 2
    slots = list(range(g)) if g > 0 else [None]
    print(f"{len(runs)} runs on {len(slots)} slot(s) {slots}; N = {a.steps}, batch {a.batch}, max length {a.max_len}",
          flush=True)
    queue = deque(runs)
    lock = threading.Lock()
    status: dict[str, dict] = {}
    status_path = out / "grid_status.json"
    if status_path.exists():
        status.update(json.loads(status_path.read_text(encoding="utf-8")))

    def save():
        status_path.write_text(json.dumps(status, indent=1), encoding="utf-8")

    def worker(slot):
        while True:
            with lock:
                if not queue:
                    return
                arm, fold, seed = queue.popleft()
            name = run_name(arm, fold, seed)
            rdir = out / name
            if (rdir / "done.json").exists():
                with lock:
                    status.setdefault(name, {})["state"] = "done (skipped, found done.json)"
                    save()
                print(f"[skip] {name}: already done", flush=True)
                continue
            env = dict(os.environ)
            device = "cpu"
            if slot is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(slot)
                device = "cuda"
            cmd = [a.python, "-I", "-u", str(HERE / "train_run.py"), "--arm", arm, "--fold", str(fold),
                   "--seed", str(seed), "--steps", str(a.steps), "--batch", str(a.batch), "--max-len",
                   str(a.max_len), "--device", device, "--workers", str(a.workers_per_run), "--points", a.points,
                   "--sentences", a.sentences, "--folds-dir", a.folds_dir, "--out", str(rdir)]
            if a.amp:
                cmd.append("--amp")
            attempts = []
            for k in range(1 + a.retries):
                t0 = time.time()
                print(f"[start] {name} on slot {slot} attempt {k + 1}", flush=True)
                with open(out / "logs" / f"{name}.log", "a", encoding="utf-8") as log:
                    log.write(f"\n==== attempt {k + 1} {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
                    log.flush()
                    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                attempts.append({"rc": rc, "seconds": round(time.time() - t0, 1), "slot": slot})
                print(f"[end] {name} attempt {k + 1}: exit code {rc} after {time.time() - t0:.0f} s", flush=True)
                with lock:
                    status[name] = {"state": "running", "attempts": attempts}
                    save()
                if rc in (0, 2, 4):           # 2 = refused (missing test list), 4 = leak guard: never repeated
                    break
            with lock:
                last = attempts[-1]["rc"]
                state = "done" if (rdir / "done.json").exists() else {4: "leak guard stop", 2: "REFUSED"}.get(last, "FAILED")
                status[name] = {"state": state, "attempts": attempts}
                save()

    threads = [threading.Thread(target=worker, args=(s,), daemon=False) for s in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    names = {run_name(*r) for r in runs}            # stale entries of an old grid_status.json are ignored
    bad = {k: status.get(k, {}).get("state", "not run") for k in sorted(names)
           if not str(status.get(k, {}).get("state", "")).startswith("done")}
    print("grid finished;", "all runs done" if not bad else f"NOT done: {bad}", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
