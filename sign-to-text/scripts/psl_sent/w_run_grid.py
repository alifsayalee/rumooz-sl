r"""Stage W grid (PSL_SENTENCE_PLAN.md, Addendum 31): the runs named on the command line (or --all = the 33 runs of
w_data.all_runs at --steps), one w_train_run.py process per GPU.

    python -I scripts/psl_sent/w_run_grid.py --all --steps 3000 --points <psl_sent_b_points_v1.npz> \
        --extra <psl_sent_d_extra_v1.npz> --k-points <psl_sent_k_points_v1.npz> --c1-model <C1 model> \
        --d-model <D1_ALL_seed0_8N model.pt> --out /kaggle/working/psl_sent_w_runs
    python -I scripts/psl_sent/w_run_grid.py curve:scratch:1:0:10 paksign_plus:K1:S:P1:10 ... --gpus 0 --batch 4 --out <dir>

A run is EXP:ARM:A:B:STEPS (checked by w_data.check_spec): curve:<scratch|c1>:<n>:<order seed>:STEPS or
paksign_plus:K1:S:<P1..P5>:STEPS; its folder and name are w_data.run_name (W1_c1_n04_o1_3000, W2_K1plus_S_P3_3000).
As l_run_grid.py: slots = one per GPU taking the next run of ONE shared queue in the given order; with --gpus 0 one CPU
slot; a folder with done.json is skipped; exit code 3 is retried at most --retries times, 2 (refused) and 4 (guard)
never; no retry once done.json or model.pt exists; `[end] <run> attempt k: exit code` lines; logs in <out>/logs/, state
in <out>/grid_status.json; --gpus auto refuses when it finds no GPU. Stage-W runs do not save model.pt. No scores here.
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
from rumooz_ml.psl_sent.w_data import W_CURVE, W_PLUS, all_runs, check_spec, run_name  # noqa: E402


def parse_item(s: str) -> tuple:
    """'curve:c1:4:1:3000' -> ('curve', 'c1', '4', '1', 3000); 'paksign_plus:K1:S:P3:3000'."""
    parts = s.split(":")
    if len(parts) != 5:
        raise ValueError(f"run {s!r}: expected EXP:ARM:A:B:STEPS")
    exp, arm, x, y, steps = parts
    try:
        check_spec(exp, arm, x, y)
    except (ValueError, TypeError) as e:
        raise ValueError(f"run {s!r}: {e}") from e
    if int(steps) <= 0:
        raise ValueError(f"run {s!r}: steps > 0")
    return exp, arm, x, y, int(steps)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="EXP:ARM:A:B:STEPS, in this order")
    ap.add_argument("--all", action="store_true", help="the 33 stage-W runs (w_data.all_runs) at --steps")
    ap.add_argument("--steps", type=int, default=3000, help="with --all")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--points", required=True, help="the stage-B pack (W.2 dict / hfad clips)")
    ap.add_argument("--extra", required=True, help="the stage-D extra pack (W34)")
    ap.add_argument("--k-points", required=True, help="the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / "configs/psl_sent/k_splits.json"))
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--curve-config", default=str(ROOT / W_CURVE))
    ap.add_argument("--plus-config", default=str(ROOT / W_PLUS))
    ap.add_argument("--c1-model", required=True, help="C1_ALL_seed0's model (arm c1)")
    ap.add_argument("--d-model", required=True, help="D1_ALL_seed0_8N's model.pt (W.2, arm K1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0 = torch's default)")
    ap.add_argument("--smoke-model-scratch", action="store_true", help="REHEARSAL ONLY: scratch runs use the 2-layer test model")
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
                exp, arm, x, y, steps = queue.popleft()
            name = run_name(exp, arm, x, y, steps)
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
            cmd = [a.python, "-I", "-u", str(HERE / "w_train_run.py"), "--exp", exp, "--arm", arm,
                   "--steps", str(steps), "--name", name, "--batch", str(a.batch), "--max-len", str(a.max_len),
                   "--device", device, "--workers", str(a.workers_per_run), "--extra", a.extra, "--points", a.points,
                   "--k-points", a.k_points, "--k-splits", a.k_splits, "--signers", a.signers, "--words", a.words,
                   "--curve-config", a.curve_config, "--plus-config", a.plus_config, "--c1-model", a.c1_model,
                   "--d-model", a.d_model, "--log-every", str(a.log_every), "--out", str(rdir)]
            cmd += ["--n", x, "--order-seed", y] if exp == "curve" else ["--fold", y]
            if a.threads:
                cmd += ["--threads", str(a.threads)]
            if a.smoke_model_scratch and arm == "scratch":
                cmd += ["--smoke-model"]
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
