r"""Stage Y2 grid (PSL_SENTENCE_PLAN.md, Addendum 49): the runs named on the command line (or --all / --part), one
y2_train_run.py process per GPU.

    python -I scripts/psl_sent/y2_run_grid.py --part y21 --extra <extra pack> --c1-model <C1_ALL_seed0 model> --out <dir>
    python -I scripts/psl_sent/y2_run_grid.py --part y22 --points <stage-B pack> --extra <extra pack> \
        --k-points <PakSign pack> --p0-model <P0_pre model> --out <dir>
    python -I scripts/psl_sent/y2_run_grid.py y21:mix:A:0:3000 y22:noise:27658 ... --extra ... --out <dir>

A run is y21:ARM:CUT:SEED:STEPS (arm path_s05 | path_s20 | path_q25 | path_q75 | mix | path_noise, cut A | B, seed 0 | 1 |
2) or y22:ARM:STEPS (arm path | noise), checked by y2_data.check_spec; its folder and name are y2_data.run_name
(Y2_mix_cA_s0_3000, Y2_big_noise_HFAD3_27658). --all = all 38 runs, --part y21 / y22 = that part's runs, in the order of
y2_data.all_runs (Y2.1 seed by seed, cut A then B, the 6 arms). As y_run_grid.py / x_run_grid.py: slots = one per GPU
taking the next run of ONE shared queue; with --gpus 0 one CPU slot; a folder with done.json is skipped; exit code 3 is
retried at most --retries times, 2 (refused) and 4 (guard) never; no retry once done.json exists; `[end] <run> attempt
k: exit code` lines; logs in <out>/logs/, state in <out>/grid_status.json; --gpus auto refuses when it finds no GPU.
--max-test-clips is for the CPU REHEARSAL only (the GPU driver never passes it). No scores here.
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
from rumooz_ml.psl_sent.x_data import P0_MODEL  # noqa: E402
from rumooz_ml.psl_sent.y_data import C1_MODEL, Y_CUT  # noqa: E402
from rumooz_ml.psl_sent.y2_data import PARTS, Y21_STEPS, Y22_STEPS, all_runs, check_spec, run_name  # noqa: E402


def parse_item(s: str) -> tuple:
    """'y21:mix:B:2:3000' -> ('y21', 'mix', 'B', 2, 3000); 'y22:noise:27658' -> ('y22', 'noise', None, None, 27658)."""
    parts = s.split(":")
    if not parts or parts[0] not in PARTS:
        raise ValueError(f"run {s!r}: expected y21:ARM:CUT:SEED:STEPS or y22:ARM:STEPS")
    try:
        if parts[0] == "y21":
            if len(parts) != 5:
                raise ValueError("expected y21:ARM:CUT:SEED:STEPS")
            _, arm, cut, seed, steps = parts
            check_spec("y21", arm, cut, seed)
            item = ("y21", arm, cut, int(seed), int(steps))
        else:
            if len(parts) != 3:
                raise ValueError("expected y22:ARM:STEPS")
            _, arm, steps = parts
            check_spec("y22", arm)
            item = ("y22", arm, None, None, int(steps))
    except (ValueError, TypeError) as e:
        raise ValueError(f"run {s!r}: {e}") from e
    if item[4] <= 0:
        raise ValueError(f"run {s!r}: steps > 0")
    return item


def run_cmd(a, item: tuple, name: str, rdir: Path, device: str) -> list[str]:
    part, arm, cut, seed, steps = item
    cmd = [a.python, "-I", "-u", str(HERE / "y2_train_run.py"), "--part", part, "--arm", arm, "--steps", str(steps),
           "--name", name, "--batch", str(a.batch), "--max-len", str(a.max_len), "--device", device,
           "--workers", str(a.workers_per_run), "--extra", a.extra, "--signers", a.signers, "--words", a.words,
           "--log-every", str(a.log_every), "--out", str(rdir)]
    if part == "y21":
        cmd += ["--cut", cut, "--seed-k", str(seed), "--cut-config", a.cut_config, "--c1-model", a.c1_model]
    else:
        for opt, val in (("--points", a.points), ("--k-points", a.k_points), ("--p0-model", a.p0_model)):
            if not val:
                raise ValueError(f"{name}: {opt} is needed for part y22")
        cmd += ["--points", a.points, "--k-points", a.k_points, "--k-splits", a.k_splits, "--vocab", a.vocab,
                "--d-vocab", a.d_vocab, "--folds-dir", a.folds_dir, "--p0-model", a.p0_model]
    if a.max_test_clips:
        cmd += ["--max-test-clips", str(a.max_test_clips)]
    if a.threads:
        cmd += ["--threads", str(a.threads)]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="y21:ARM:CUT:SEED:STEPS or y22:ARM:STEPS, in this order")
    ap.add_argument("--all", action="store_true", help="all 38 stage-Y2 runs (y2_data.all_runs)")
    ap.add_argument("--part", choices=list(PARTS), default=None, help="that part's runs (y2_data.all_runs)")
    ap.add_argument("--y21-steps", type=int, default=Y21_STEPS, help="with --all / --part")
    ap.add_argument("--y22-steps", type=int, default=Y22_STEPS, help="with --all / --part")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--extra", required=True, help="the stage-D extra pack (W34 + WLPSL)")
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--cut-config", default=str(ROOT / Y_CUT))
    ap.add_argument("--c1-model", default=str(ROOT / C1_MODEL), help="y21: C1_ALL_seed0's model.pt")
    ap.add_argument("--points", default=None, help="y22: the stage-B pack")
    ap.add_argument("--k-points", default=None, help="y22: the PakSign pack")
    ap.add_argument("--k-splits", default=str(ROOT / "configs/psl_sent/k_splits.json"))
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--d-vocab", default=str(ROOT / "configs/psl_sent/d_vocab.json"))
    ap.add_argument("--folds-dir", default=str(ROOT / "configs/psl_sent/b_folds"))
    ap.add_argument("--p0-model", default=str(ROOT / P0_MODEL), help="y22: P0_pre's model.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-run", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0 = torch's default)")
    ap.add_argument("--max-test-clips", type=int, default=0, help="CPU REHEARSAL ONLY")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    try:
        runs = []
        if a.all or a.part:
            runs += [tuple(r) for r in all_runs(a.y21_steps, a.y22_steps, None if a.all else a.part)]
        runs += [parse_item(s) for s in a.runs]
    except ValueError as e:
        print(f"ERROR: {e}", flush=True)
        return 2
    if not runs:
        print("ERROR: no run given (name runs, --all or --part)", flush=True)
        return 2
    names = [run_name(r[0], r[1], r[2], r[3], r[4]) for r in runs]
    if len(set(names)) != len(names):
        print(f"ERROR: a run is named twice: {names}", flush=True)
        return 2
    out = Path(a.out)
    try:
        for r, n in zip(runs, names):
            run_cmd(a, r, n, out / n, "cpu")                      # refuses a y22 run without its inputs, before any run
    except ValueError as e:
        print(f"ERROR: {e}", flush=True)
        return 2
    (out / "logs").mkdir(parents=True, exist_ok=True)
    g = n_gpus(a.gpus)
    if a.gpus == "auto" and g == 0:
        print("REFUSED: --gpus auto found no GPU", flush=True)
        return 2
    slots = list(range(g)) if g > 0 else [None]
    queue = deque(zip(runs, names))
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
                item, name = queue.popleft()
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
            cmd = run_cmd(a, item, name, rdir, device)
            attempts = []
            for k in range(1 + a.retries):
                t0 = time.time()
                with open(out / "logs" / f"{name}.log", "a", encoding="utf-8") as log:
                    log.write(f"\n==== attempt {k + 1} {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
                    log.flush()
                    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL).returncode
                attempts.append({"rc": rc, "seconds": round(time.time() - t0, 1), "slot": slot, "steps": item[4]})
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
