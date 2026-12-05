r"""Stage X grid (PSL_SENTENCE_PLAN.md, Addendum 37): the runs named on the command line (or --all = the 18 runs of
x_data.all_runs), one x_train_run.py process per GPU.

    python -I scripts/psl_sent/x_run_grid.py --all --points <psl_sent_b_points_v1.npz> --extra <psl_sent_d_extra_v1.npz> \
        --k-points <psl_sent_k_points_v1.npz> --p0-model <P0_pre model> --d-model <D1_ALL_seed0_8N model> \
        --out /kaggle/working/psl_sent_x_runs
    python -I scripts/psl_sent/x_run_grid.py x2:P1:A:3000 x1:p0:ALL:27658 x1:scratch:person205:27658 ... --out <dir>

A run is PART:A:B:STEPS (checked by x_data.check_spec): x1:<arm p0|scratch>:<hfad_m1|person205|person255|ALL>:STEPS
or x2:<fold P1..P5>:<half A|B>:STEPS; its folder and name are x_data.run_name (X1_p0_person255_27658,
X2_D1_P3_A_3000). --all gives the grid order: the 10 X.2 runs first (short), then X.1 with ALL first. A subset is run by
naming its runs (in the order given). As v_run_grid.py: slots = one per GPU taking the next run of ONE shared queue;
with --gpus 0 one CPU slot; a folder with done.json is skipped; exit code 3 is retried at most --retries times, 2
(refused) and 4 (guard) never; no retry once done.json or model.pt exists; `[end] <run> attempt k: exit code` lines;
logs in <out>/logs/, state in <out>/grid_status.json; --gpus auto refuses when it finds no GPU. Only X.1's ALL run gets
--save-model (x_data.saves_model). --max-test-clips is for the CPU REHEARSAL only (the GPU driver never passes it).
No scores here.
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
from rumooz_ml.psl_sent.x_data import P0_MODEL, X_HALVES, all_runs, check_spec, run_name, saves_model  # noqa: E402


def parse_item(s: str) -> tuple:
    """'x1:p0:person255:27658' -> ('x1', 'p0', 'person255', 27658); 'x2:P3:A:3000'."""
    parts = s.split(":")
    if len(parts) != 4:
        raise ValueError(f"run {s!r}: expected PART:A:B:STEPS")
    part, x, y, steps = parts
    try:
        check_spec(part, x, y)
        n_steps = int(steps)
    except (ValueError, TypeError) as e:
        raise ValueError(f"run {s!r}: {e}") from e
    if n_steps <= 0:
        raise ValueError(f"run {s!r}: steps > 0")
    return part, x, y, n_steps


def run_cmd(a, part, x, y, steps, name, rdir, device) -> list[str]:
    cmd = [a.python, "-I", "-u", str(HERE / "x_train_run.py"), "--part", part, "--steps", str(steps), "--name", name,
           "--batch", str(a.batch), "--max-len", str(a.max_len), "--device", device, "--workers", str(a.workers_per_run),
           "--points", a.points, "--extra", a.extra, "--k-points", a.k_points, "--k-splits", a.k_splits,
           "--vocab", a.vocab, "--d-vocab", a.d_vocab, "--words", a.words, "--signers", a.signers,
           "--folds-dir", a.folds_dir, "--halves-config", a.halves_config, "--p0-model", a.p0_model,
           "--d-model", a.d_model, "--log-every", str(a.log_every), "--out", str(rdir)]
    cmd += ["--arm", x, "--held-out", y] if part == "x1" else ["--fold", x, "--half", y]
    if saves_model(part, x, y):
        cmd += ["--save-model"]
    if a.max_test_clips:
        cmd += ["--max-test-clips", str(a.max_test_clips)]
    if a.threads:
        cmd += ["--threads", str(a.threads)]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="PART:A:B:STEPS, in this order")
    ap.add_argument("--all", action="store_true", help="the 18 stage-X runs (x_data.all_runs)")
    ap.add_argument("--x1-steps", type=int, default=27658, help="with --all")
    ap.add_argument("--x2-steps", type=int, default=3000, help="with --all")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--points", required=True, help="the stage-B pack")
    ap.add_argument("--extra", required=True, help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--k-points", required=True, help="the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / "configs/psl_sent/k_splits.json"))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--d-vocab", default=str(ROOT / "configs/psl_sent/d_vocab.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--folds-dir", default=str(ROOT / "configs/psl_sent/b_folds"))
    ap.add_argument("--halves-config", default=str(ROOT / X_HALVES))
    ap.add_argument("--p0-model", default=str(ROOT / P0_MODEL), help="P0_pre's model (x1 arm p0)")
    ap.add_argument("--d-model", required=True, help="D1_ALL_seed0_8N's model.pt (x2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0 = torch's default)")
    ap.add_argument("--max-test-clips", type=int, default=0, help="CPU REHEARSAL ONLY: first N clips per test set")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    try:
        runs = ([tuple(r) for r in all_runs(a.x1_steps, a.x2_steps)] if a.all else []) + [parse_item(s) for s in a.runs]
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
                part, x, y, steps = queue.popleft()
            name = run_name(part, x, y, steps)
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
            cmd = run_cmd(a, part, x, y, steps, name, rdir, device)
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
                if (rdir / "done.json").exists() or (rdir / "model.pt").exists():
                    print(f"[keep] {name}: exit code {rc} with done.json / model.pt present, no retry", flush=True)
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
