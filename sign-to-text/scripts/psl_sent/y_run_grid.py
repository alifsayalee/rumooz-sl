r"""Stage Y grid (PSL_SENTENCE_PLAN.md, Addendum 41): the runs named on the command line (or --all = the 48 runs of
y_data.all_runs), one y_train_run.py process per GPU.

    python -I scripts/psl_sent/y_run_grid.py --all --extra <psl_sent_d_extra_v1.npz> --c1-model <C1_ALL_seed0 model> \
        --out /kaggle/working/psl_sent_y_runs
    python -I scripts/psl_sent/y_run_grid.py base:A:0:3000 path:B:2:3000 ... --extra ... --c1-model ... --out <dir>

A run is ARM:CUT:SEED:STEPS (checked by y_data.check_spec): arm base | offset | shift | path | warp | all | noise |
real2, cut A | B, seed 0 | 1 | 2; its folder and name are y_data.run_name (Y1_path_cB_s2_3000). --all gives the grid
order (seed by seed, cut A then B, the 8 arms). As x_run_grid.py: slots = one per GPU taking the next run of ONE shared
queue; with --gpus 0 one CPU slot; a folder with done.json is skipped; exit code 3 is retried at most --retries times, 2
(refused) and 4 (guard) never; no retry once done.json exists; `[end] <run> attempt k: exit code` lines; logs in
<out>/logs/, state in <out>/grid_status.json; --gpus auto refuses when it finds no GPU. --max-test-clips is for the CPU
REHEARSAL only (the GPU driver never passes it). No scores here.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from b_run_grid import n_gpus  # noqa: E402
from rumooz_ml.psl_sent.y_data import C1_MODEL, STEPS, Y_CUT, all_runs, check_spec, run_name  # noqa: E402


def parse_item(s: str) -> tuple:
    """'path:B:2:3000' -> ('path', 'B', 2, 3000)."""
    parts = s.split(":")
    if len(parts) != 4:
        raise ValueError(f"run {s!r}: expected ARM:CUT:SEED:STEPS")
    arm, cut, seed, steps = parts
    try:
        check_spec(arm, cut, seed)
        n_steps = int(steps)
    except (ValueError, TypeError) as e:
        raise ValueError(f"run {s!r}: {e}") from e
    if n_steps <= 0:
        raise ValueError(f"run {s!r}: steps > 0")
    return arm, cut, int(seed), n_steps


def run_cmd(a, arm, cut, seed, steps, name, rdir, device) -> list[str]:
    cmd = [a.python, "-I", "-u", str(HERE / "y_train_run.py"), "--arm", arm, "--cut", cut, "--seed-k", str(seed),
           "--steps", str(steps), "--name", name, "--batch", str(a.batch), "--max-len", str(a.max_len),
           "--device", device, "--workers", str(a.workers_per_run), "--extra", a.extra, "--signers", a.signers,
           "--words", a.words, "--cut-config", a.cut_config, "--c1-model", a.c1_model,
           "--log-every", str(a.log_every), "--out", str(rdir)]
    if a.max_test_clips:
        cmd += ["--max-test-clips", str(a.max_test_clips)]
    if a.threads:
        cmd += ["--threads", str(a.threads)]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="ARM:CUT:SEED:STEPS, in this order")
    ap.add_argument("--all", action="store_true", help="the 48 stage-Y runs (y_data.all_runs)")
    ap.add_argument("--steps", type=int, default=STEPS, help="with --all")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--extra", required=True, help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--cut-config", default=str(ROOT / Y_CUT))
    ap.add_argument("--c1-model", default=str(ROOT / C1_MODEL), help="C1_ALL_seed0's model.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0 = torch's default)")
    ap.add_argument("--max-test-clips", type=int, default=0, help="CPU REHEARSAL ONLY: first N test clips per kind")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    try:
        runs = ([tuple(r) for r in all_runs(a.steps)] if a.all else []) + [parse_item(s) for s in a.runs]
    except ValueError as e:
        print(f"ERROR: {e}", flush=True)
        return 2
    if not runs:
        print("ERROR: no run given (name runs or --all)", flush=True)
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
                arm, cut, seed, steps = queue.popleft()
            name = run_name(arm, cut, seed, steps)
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
            cmd = run_cmd(a, arm, cut, seed, steps, name, rdir, device)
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
                if (rdir / "done.json").exists():
                    print(f"[keep] {name}: exit code {rc} with done.json present, no retry", flush=True)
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
