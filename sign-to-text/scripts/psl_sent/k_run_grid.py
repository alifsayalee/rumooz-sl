r"""Stage K grid (PSL_SENTENCE_PLAN.md, Addendum 20.2): the runs named on the command line, one k_train_run.py process
per GPU.

    python -I scripts/psl_sent/k_run_grid.py K0:V:0:6000 K1:V:0:6000 K0:V:0:3000 ... K1:S:P5:3000 \
        --points <psl_sent_k_points_v1.npz> --splits configs/psl_sent/k_splits.json --init-model <D model.pt> \
        --out /kaggle/working/psl_sent_k_runs

A run is ARM:PROTOCOL:FOLD:STEPS (ARM K0 / K1; PROTOCOL R with FOLD 0..4, S with FOLD P1..P5, V with FOLD 0); its
folder and name are k_train_run.run_name (K1_R_seed3_3000, K0_S_P2_3000, K1_V_1500). Slots: one per GPU, all slots
take the next run of ONE shared queue in the given order (so give the longest first); with --gpus 0 (CPU) one slot.
As d_run_grid.py: resumable (a folder with done.json is skipped), exit code 3 repeated at most --retries times, 2
(refused) and 4 (guard) never, and no retry once model.pt exists (the trained model is kept); `[end] <run> attempt
k: exit code` lines; logs in <out>/logs/, state in <out>/grid_status.json; --gpus auto refuses when it finds no GPU.
No scores here (k_score_runs.py).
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

from b_run_grid import n_gpus  # noqa: E402

ARMS = ("K0", "K1")
FOLDS = {"R": ("0", "1", "2", "3", "4"), "S": ("P1", "P2", "P3", "P4", "P5"), "V": ("0",)}


def parse_item(s: str) -> tuple:
    """'K1:R:3:3000' -> ('K1', 'R', '3', 3000)."""
    parts = s.split(":")
    if len(parts) != 4:
        raise ValueError(f"run {s!r}: expected ARM:PROTOCOL:FOLD:STEPS")
    arm, proto, fold, steps = parts
    if arm not in ARMS or proto not in FOLDS or fold not in FOLDS[proto]:
        raise ValueError(f"run {s!r}: arm {ARMS}, protocol and fold {FOLDS}")
    if int(steps) <= 0:
        raise ValueError(f"run {s!r}: steps > 0")
    return arm, proto, fold, int(steps)


def run_name(arm: str, proto: str, fold: str, steps: int) -> str:
    """As k_train_run.run_name (no torch import here)."""
    if proto == "R":
        return f"{arm}_R_seed{fold}_{steps}"
    if proto == "S":
        return f"{arm}_S_{fold}_{steps}"
    return f"{arm}_V_{steps}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="ARM:PROTOCOL:FOLD:STEPS, in this order")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--points", required=True)
    ap.add_argument("--splits", default=str(ROOT / "configs/psl_sent/k_splits.json"))
    ap.add_argument("--init-model", required=True, help="the stage-D model.pt of D1_ALL_seed0_8N (arm K1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0 = torch's default)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    try:
        runs = [parse_item(s) for s in a.runs]
    except ValueError as e:
        print(f"ERROR: {e}", flush=True)
        return 2
    names = [run_name(*r) for r in runs]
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
    queue = deque(runs)
    print(f"{len(runs)} runs on {len(slots)} slot(s) ({'GPU ' + ', '.join(map(str, slots)) if g else 'CPU'}), "
          f"one shared queue: {', '.join(names)}", flush=True)
    lock, status = threading.Lock(), {}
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
                arm, proto, fold, steps = queue.popleft()
            name = run_name(arm, proto, fold, steps)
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
            cmd = [a.python, "-I", "-u", str(HERE / "k_train_run.py"), "--arm", arm, "--protocol", proto, "--fold", fold,
                   "--steps", str(steps), "--name", name, "--batch", str(a.batch), "--max-len", str(a.max_len),
                   "--device", device, "--workers", str(a.workers_per_run), "--points", a.points, "--splits", a.splits,
                   "--init-model", a.init_model, "--log-every", str(a.log_every), "--out", str(rdir)]
            if a.threads:
                cmd += ["--threads", str(a.threads)]
            attempts = []
            for k in range(1 + a.retries):
                t0 = time.time()
                with open(out / "logs" / f"{name}.log", "a", encoding="utf-8") as log:
                    log.write(f"\n==== attempt {k + 1} {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
                    log.flush()
                    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL).returncode
                attempts.append({"rc": rc, "seconds": round(time.time() - t0, 1), "slot": slot, "steps": steps})
                print(f"[end] {name} attempt {k + 1}: exit code {rc} ({attempts[-1]['seconds']:.0f} s, slot {slot})",
                      flush=True)
                with lock:
                    status[name] = {"state": "running", "attempts": attempts}
                    save()
                if rc in (0, 2, 4):
                    break
                if (rdir / "model.pt").exists():      # keep the trained model; decode it later on the laptop
                    print(f"[keep] {name}: failed after training, model.pt kept, no retry", flush=True)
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
