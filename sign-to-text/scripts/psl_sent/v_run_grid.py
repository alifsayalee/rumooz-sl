r"""Stage V grid (PSL_SENTENCE_PLAN.md, Addendum 35): the runs named on the command line (or --all = the 77 runs of
v_data.all_runs at --steps), one v_train_run.py process per GPU.

    python -I scripts/psl_sent/v_run_grid.py --all --steps 3000 --extra <psl_sent_d_extra_v1.npz> \
        --k-points <psl_sent_k_points_v1.npz> --c1-model <C1 model> --d-model <D1_ALL_seed0_8N model.pt> \
        --out /kaggle/working/psl_sent_v_runs
    python -I scripts/psl_sent/v_run_grid.py w34:B:26:0:20 paksign:FG1:S:P1:20 ... --gpus 0 --batch 8 --out <dir>

A run is SETTING:VARIANT:A:B:STEPS (checked by v_data.check_spec): w34:<variant>:<n>:<order seed>:STEPS or
paksign:<variant>:S:<P1..P5>:STEPS; its folder and name are v_data.run_name (V1_FG1_n26_o0_3000, V2_G2_K1_S_P3_3000).
As w_run_grid.py: slots = one per GPU taking the next run of ONE shared queue in the given order; with --gpus 0 one CPU
slot; a folder with done.json is skipped; exit code 3 is retried at most --retries times, 2 (refused) and 4 (guard)
never; no retry once done.json or model.pt exists; `[end] <run> attempt k: exit code` lines; logs in <out>/logs/, state
in <out>/grid_status.json; --gpus auto refuses when it finds no GPU. The w34 runs with n = 26 get --save-model
(v_data.saves_model); no other run saves a model. No scores here.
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
from rumooz_ml.psl_sent.v_data import all_runs, check_spec, run_name, saves_model  # noqa: E402
from rumooz_ml.psl_sent.w_data import W_CURVE  # noqa: E402


def parse_item(s: str) -> tuple:
    """'w34:FG1:26:0:3000' -> ('w34', 'FG1', '26', '0', 3000); 'paksign:G2:S:P3:3000'."""
    parts = s.split(":")
    if len(parts) != 5:
        raise ValueError(f"run {s!r}: expected SETTING:VARIANT:A:B:STEPS")
    setting, variant, x, y, steps = parts
    try:
        check_spec(setting, variant, x, y)
        n_steps = int(steps)
    except (ValueError, TypeError) as e:
        raise ValueError(f"run {s!r}: {e}") from e
    if n_steps <= 0:
        raise ValueError(f"run {s!r}: steps > 0")
    return setting, variant, x, y, n_steps


def run_cmd(a, setting, variant, x, y, steps, name, rdir, device) -> list[str]:
    cmd = [a.python, "-I", "-u", str(HERE / "v_train_run.py"), "--setting", setting, "--variant", variant,
           "--steps", str(steps), "--name", name, "--batch", str(a.batch), "--max-len", str(a.max_len),
           "--device", device, "--workers", str(a.workers_per_run), "--extra", a.extra, "--signers", a.signers,
           "--words", a.words, "--curve-config", a.curve_config, "--c1-model", a.c1_model, "--k-points", a.k_points,
           "--k-splits", a.k_splits, "--d-model", a.d_model, "--log-every", str(a.log_every), "--out", str(rdir)]
    cmd += ["--n", x, "--order-seed", y] if setting == "w34" else ["--fold", y]
    if saves_model(setting, x):
        cmd += ["--save-model"]
    if a.threads:
        cmd += ["--threads", str(a.threads)]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="SETTING:VARIANT:A:B:STEPS, in this order")
    ap.add_argument("--all", action="store_true", help="the 77 stage-V runs (v_data.all_runs) at --steps")
    ap.add_argument("--steps", type=int, default=3000, help="with --all")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--extra", required=True, help="the stage-D extra pack (W34)")
    ap.add_argument("--k-points", required=True, help="the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / "configs/psl_sent/k_splits.json"))
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--curve-config", default=str(ROOT / W_CURVE))
    ap.add_argument("--c1-model", required=True, help="C1_ALL_seed0's model (w34)")
    ap.add_argument("--d-model", required=True, help="D1_ALL_seed0_8N's model.pt (paksign, arm K1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0 = torch's default)")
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
                setting, variant, x, y, steps = queue.popleft()
            name = run_name(setting, variant, x, y, steps)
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
            cmd = run_cmd(a, setting, variant, x, y, steps, name, rdir, device)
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
