r"""Stage D grid (PSL_SENTENCE_PLAN.md, Addenda 15 and 16): the runs named on the command line, one d_train_run.py
process per GPU.

    python -I scripts/psl_sent/d_run_grid.py D1:ALL:0:110632:8N D0:ALL:0:27658:2N D1:ALL:0:27658:2N \
        D2:ALL:0:27658:2N D0:ALL:0:55316:4N --points <psl_sent_b_points_v1.npz> --extra <psl_sent_d_extra_v1.npz> \
        --pool-dir configs/psl_sent/c_pools --d-pool-dir configs/psl_sent/d_pools --out /kaggle/working/psl_sent_d_runs

A run is ARM:SET:SEED:STEPS:TAG (ARM D0, D1 or D2; SET ALL); its folder and name are <ARM>_<SET>_seed<SEED>_<TAG>.
Slots: with two or more GPUs the FIRST run has GPU 0 to itself and the other runs are queued, in the given order,
on the other GPU(s) (plan D.5: the long run alone, the others one after another); with one GPU or --gpus 0 (CPU)
every run is queued on the one slot. As c_run_grid.py: resumable (a folder with done.json is skipped), exit code 3
repeated at most --retries times, 2 (refused) and 4 (guard) never; --gpus auto refuses when it finds no GPU. Logs in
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
sys.path.insert(0, str(HERE))

from b_run_grid import n_gpus  # noqa: E402

ARMS, SETS = ("D0", "D1", "D2"), ("ALL",)


def parse_item(s: str) -> tuple:
    """'D1:ALL:0:110632:8N' -> ('D1', 'ALL', 0, 110632, '8N')."""
    parts = s.split(":")
    if len(parts) != 5:
        raise ValueError(f"run {s!r}: expected ARM:SET:SEED:STEPS:TAG")
    arm, rset, seed, steps, tag = parts
    if arm not in ARMS or rset not in SETS or not tag or not tag.replace("_", "").isalnum():
        raise ValueError(f"run {s!r}: arm {ARMS}, set {SETS}, a tag of letters / digits")
    if int(seed) < 0 or int(steps) <= 0:
        raise ValueError(f"run {s!r}: seed >= 0 and steps > 0")
    return arm, rset, int(seed), int(steps), tag


def run_name(arm, rset, seed, tag) -> str:
    return f"{arm}_{rset}_seed{seed}_{tag}"


def slot_queues(runs: list, slots: list) -> dict:
    """slot -> deque of runs. Two or more slots: the first run alone on the first slot, the rest shared by the
    other slots in order. One slot: every run in order."""
    if len(slots) >= 2:
        shared = deque(runs[1:])
        return {slots[0]: deque(runs[:1]), **{s: shared for s in slots[1:]}}
    return {slots[0]: deque(runs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="ARM:SET:SEED:STEPS:TAG, in this order")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--points", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--d-vocab", default=str(ROOT / "configs/psl_sent/d_vocab.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--folds-dir", default=str(ROOT / "configs/psl_sent/b_folds"))
    ap.add_argument("--pool-dir", default=str(ROOT / "configs/psl_sent/c_pools"))
    ap.add_argument("--d-pool-dir", default=str(ROOT / "configs/psl_sent/d_pools"))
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
    names = [run_name(*r[:3], r[4]) for r in runs]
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
    queues = slot_queues(runs, slots)
    print(f"{len(runs)} runs on {len(slots)} slot(s): " + "; ".join(
        f"slot {s}: {', '.join(run_name(*r[:3], r[4]) for r in q)}" for s, q in queues.items()
        if s == slots[0] or s == slots[min(1, len(slots) - 1)]), flush=True)
    lock, status = threading.Lock(), {}
    status_path = out / "grid_status.json"
    if status_path.exists():
        status.update(json.loads(status_path.read_text(encoding="utf-8")))

    def save():
        status_path.write_text(json.dumps(status, indent=1), encoding="utf-8")

    def worker(slot):
        q = queues[slot]
        while True:
            with lock:
                if not q:
                    return
                arm, rset, seed, steps, tag = q.popleft()
            name = run_name(arm, rset, seed, tag)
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
            cmd = [a.python, "-I", "-u", str(HERE / "d_train_run.py"), "--arm", arm, "--set", rset, "--seed", str(seed),
                   "--steps", str(steps), "--name", name, "--batch", str(a.batch), "--max-len", str(a.max_len),
                   "--device", device, "--workers", str(a.workers_per_run), "--points", a.points, "--extra", a.extra,
                   "--vocab", a.vocab, "--d-vocab", a.d_vocab, "--words", a.words, "--signers", a.signers,
                   "--folds-dir", a.folds_dir, "--pool-dir", a.pool_dir, "--d-pool-dir", a.d_pool_dir,
                   "--n-sentences", str(a.n_sentences), "--pieces", a.pieces, "--out", str(rdir)]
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
                if (rdir / "model.pt").exists():      # Addendum 17: keep the trained model, decode it on the laptop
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
