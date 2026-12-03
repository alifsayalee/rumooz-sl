r"""Stage C grid (PSL_SENTENCE_PLAN.md, Addendum 12, C.3): the runs named on the command line, one c_train_run.py
process per GPU, queued in the given order.

    python -I scripts/psl_sent/c_run_grid.py C1:ALL:0:27658 C1:R1:0:13829 C1:R1:1:13829 C1:R2:0:13829 \
        C1:R3:0:13829 --points <psl_sent_b_points_v1.npz> --pool-dir configs/psl_sent/c_pools \
        --n-sentences 500000 --out /kaggle/working/psl_sent_c_runs

A run is ARM:SET:SEED:STEPS (ARM B0, B1 or C1; SET R1, R2, R3 or ALL, '-' for B0). Run folder <ARM>_<SET>_seed<SEED>
(B0: B0_seed<SEED>). As b_run_grid.py: resumable (a folder with done.json is skipped), exit code 3 (technical
failure) repeated at most --retries times, 2 (refused) and 4 (guard) never; --gpus auto refuses when it finds no
GPU, --gpus 0 runs one at a time on the CPU. Logs in <out>/logs/, state in <out>/grid_status.json. No scores here.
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
sys.path.insert(0, str(HERE))

from b_run_grid import n_gpus, run_name  # noqa: E402,F401  (same folder; same naming as stage B)

ARMS, SETS = ("B0", "B1", "C1"), ("R1", "R2", "R3", "ALL")


def parse_item(s: str) -> tuple:
    """'C1:R1:0:13829' -> ('C1', 'R1', 0, 13829); 'B0:-:1:13829' -> ('B0', None, 1, 13829)."""
    parts = s.split(":")
    if len(parts) != 4:
        raise ValueError(f"run {s!r}: expected ARM:SET:SEED:STEPS")
    arm, rset, seed, steps = parts
    rset = None if rset in ("", "-") else rset
    if arm not in ARMS or (rset is not None and rset not in SETS) or (arm == "B0") != (rset is None):
        raise ValueError(f"run {s!r}: arm {ARMS}, set {SETS} ('-' for B0, which takes no set)")
    if int(seed) < 0 or int(steps) <= 0:
        raise ValueError(f"run {s!r}: seed >= 0 and steps > 0")
    return arm, rset, int(seed), int(steps)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="ARM:SET:SEED:STEPS, queued in this order")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--points", required=True)
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--folds-dir", default=str(ROOT / "configs/psl_sent/b_folds"))
    ap.add_argument("--pool-dir", default=str(ROOT / "configs/psl_sent/c_pools"))
    ap.add_argument("--n-sentences", type=int, default=500_000)
    ap.add_argument("--pieces", default=str(ROOT / "data/manifests/psl_c_pieces.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="refused unless --force-amp (the plan runs in float32)")
    ap.add_argument("--force-amp", action="store_true")
    ap.add_argument("--smoke-model", action="store_true", help="REHEARSAL / TESTS ONLY: the 2-layer test model")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    if a.amp and not a.force_amp:
        print("REFUSED: --amp (the plan runs in float32; add --force-amp to override)", flush=True)
        return 2
    try:
        runs = [parse_item(s) for s in a.runs]
    except ValueError as e:
        print(f"ERROR: {e}", flush=True)
        return 2
    names = [run_name(arm, rset, seed) for arm, rset, seed, _ in runs]
    if len(set(names)) != len(names):
        print(f"ERROR: a run is named twice: {names}", flush=True)
        return 2
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    g = n_gpus(a.gpus)
    if a.gpus == "auto" and g == 0:
        print("REFUSED: --gpus auto found no GPU", flush=True)
        return 2
    slots = list(range(g)) if g > 0 else [None]
    print(f"{len(runs)} runs on {len(slots)} slot(s): {', '.join(f'{n} ({r[3]} steps)' for n, r in zip(names, runs))}",
          flush=True)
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
                arm, rset, seed, steps = queue.popleft()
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
            cmd = [a.python, "-I", "-u", str(HERE / "c_train_run.py"), "--arm", arm, "--seed", str(seed),
                   "--steps", str(steps), "--batch", str(a.batch), "--max-len", str(a.max_len), "--device", device,
                   "--workers", str(a.workers_per_run), "--points", a.points, "--vocab", a.vocab,
                   "--folds-dir", a.folds_dir, "--pool-dir", a.pool_dir, "--n-sentences", str(a.n_sentences),
                   "--pieces", a.pieces, "--out", str(rdir)]
            if rset:
                cmd += ["--set", rset]
            if a.amp:
                cmd += ["--amp", "--force-amp"]
            if a.smoke_model:
                cmd += ["--smoke-model"]
            attempts = []
            for k in range(1 + a.retries):
                t0 = time.time()
                with open(out / "logs" / f"{name}.log", "a", encoding="utf-8") as log:
                    log.write(f"\n==== attempt {k + 1} {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
                    log.flush()
                    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                attempts.append({"rc": rc, "seconds": round(time.time() - t0, 1), "slot": slot, "steps": steps})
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
    bad = {k: status.get(k, {}).get("state", "not run") for k in names
           if not str(status.get(k, {}).get("state", "")).startswith("done")}
    print("grid finished;", "all runs done" if not bad else f"NOT done: {bad}", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
