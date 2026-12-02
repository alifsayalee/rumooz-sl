r"""Stage B grid (PSL_SENTENCE_PLAN.md, Addendum 7 v2, B.4): the 6 runs, one b_train_run.py process per GPU, queued.

    python -I scripts/psl_sent/b_run_grid.py --steps N --points <psl_sent_b_points_v1.npz> --out /kaggle/working/psl_sent_b_runs

Runs: B0 seeds 0 and 1; B1 on R1 seeds 0 and 1; B1 on R2 seed 0; B1 on R3 seed 0. Resumable (a folder with
done.json is skipped). Exit code 3 (technical failure) is repeated at most --retries times with the same
settings; 2 (refused) and 4 (guard) are never repeated. --gpus auto refuses when it finds no GPU. Logs in
<out>/logs/, state in <out>/grid_status.json. No scores here.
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

RUNS = [("B1", "R1", 0), ("B1", "R1", 1), ("B1", "R2", 0), ("B1", "R3", 0), ("B0", None, 0), ("B0", None, 1)]


def run_name(arm, rset, seed) -> str:
    return f"{arm}_{rset}_seed{seed}" if rset else f"{arm}_seed{seed}"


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
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--folds-dir", default=str(ROOT / "configs/psl_sent/b_folds"))
    ap.add_argument("--n-sentences", type=int, default=100_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="refused unless --force-amp (the plan runs in float32)")
    ap.add_argument("--force-amp", action="store_true")
    ap.add_argument("--pool-dir", default=str(ROOT / "configs/psl_sent/b_pools"))
    ap.add_argument("--only", default="", help="comma-separated run names (default: all 6)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    if a.amp and not a.force_amp:
        print("REFUSED: --amp (the plan runs in float32; add --force-amp to override)", flush=True)
        return 2
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    runs = list(RUNS)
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
    print(f"{len(runs)} runs on {len(slots)} slot(s); N = {a.steps}", flush=True)
    queue, lock, status = deque(runs), threading.Lock(), {}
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
                arm, rset, seed = queue.popleft()
            name = run_name(arm, rset, seed)
            rdir = out / name
            if (rdir / "done.json").exists():
                with lock:
                    status[name] = {"state": "done (skipped, found done.json)"}
                    save()
                continue
            env = dict(os.environ)
            device = "cpu"
            if slot is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(slot)
                device = "cuda"
            cmd = [a.python, "-I", "-u", str(HERE / "b_train_run.py"), "--arm", arm, "--seed", str(seed),
                   "--steps", str(a.steps), "--batch", str(a.batch), "--max-len", str(a.max_len), "--device", device,
                   "--workers", str(a.workers_per_run), "--points", a.points, "--vocab", a.vocab,
                   "--folds-dir", a.folds_dir, "--pool-dir", a.pool_dir, "--n-sentences", str(a.n_sentences),
                   "--out", str(rdir)]
            if rset:
                cmd += ["--set", rset]
            if a.amp:
                cmd += ["--amp", "--force-amp"]
            attempts = []
            for k in range(1 + a.retries):
                t0 = time.time()
                with open(out / "logs" / f"{name}.log", "a", encoding="utf-8") as log:
                    log.write(f"\n==== attempt {k + 1} {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
                    log.flush()
                    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                attempts.append({"rc": rc, "seconds": round(time.time() - t0, 1), "slot": slot})
                print(f"[end] {name} attempt {k + 1}: exit code {rc}", flush=True)
                with lock:
                    status[name] = {"state": "running", "attempts": attempts}
                    save()
                if rc in (0, 2, 4):
                    break
            with lock:
                last = attempts[-1]["rc"]
                status[name] = {"state": "done" if (rdir / "done.json").exists() else
                                {4: "guard stop", 2: "REFUSED"}.get(last, "FAILED"), "attempts": attempts}
                save()

    threads = [threading.Thread(target=worker, args=(s,)) for s in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    names = {run_name(*r) for r in runs}
    bad = {k: status.get(k, {}).get("state", "not run") for k in sorted(names)
           if not str(status.get(k, {}).get("state", "")).startswith("done")}
    print("grid finished;", "all runs done" if not bad else f"NOT done: {bad}", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
