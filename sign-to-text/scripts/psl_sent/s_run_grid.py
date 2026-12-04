r"""Stage S grid (PSL_SENTENCE_PLAN.md, Addendum 21, S.2): the runs named on the command line, one s_train_run.py
process per GPU. A thin copy of d_run_grid.py (imported for its helpers; that file is not changed).

    python -I scripts/psl_sent/s_run_grid.py S0:ALL:0:27658:2N S1:ALL:0:27658:2N --init <D1_ALL_seed0_8N model> \
        --points <psl_sent_b_points_v1.npz> --extra <psl_sent_d_extra_v1.npz> --pool-dir configs/psl_sent/c_pools \
        --d-pool-dir configs/psl_sent/d_pools --out /kaggle/working/psl_sent_s_runs

A run is ARM:SET:SEED:STEPS:TAG (ARM S0 or S1; SET ALL); its folder and name are <ARM>_<SET>_seed<SEED>_<TAG>.
Slots as d_run_grid.py: with two or more GPUs the FIRST run has GPU 0 and the others are queued on the other
GPU(s) (two runs: one per GPU); with one GPU or --gpus 0 (CPU) every run is queued on the one slot. Resumable (a
folder with done.json is skipped), exit code 3 repeated at most --retries times (not when model.pt was written),
2 (refused) and 4 (guard) never; --gpus auto refuses when it finds no GPU. Logs in <out>/logs/, state in
<out>/grid_status.json. No scores here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from b_run_grid import n_gpus  # noqa: E402
from d_run_grid import run_name, slot_queues  # noqa: E402

ARMS, SETS = ("S0", "S1"), ("ALL",)


def parse_item(s: str) -> tuple:
    """'S1:ALL:0:27658:2N' -> ('S1', 'ALL', 0, 27658, '2N')."""
    parts = s.split(":")
    if len(parts) != 5:
        raise ValueError(f"run {s!r}: expected ARM:SET:SEED:STEPS:TAG")
    arm, rset, seed, steps, tag = parts
    if arm not in ARMS or rset not in SETS or not tag or not tag.replace("_", "").isalnum():
        raise ValueError(f"run {s!r}: arm {ARMS}, set {SETS}, a tag of letters / digits")
    if int(seed) < 0 or int(steps) <= 0:
        raise ValueError(f"run {s!r}: seed >= 0 and steps > 0")
    return arm, rset, int(seed), int(steps), tag


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="ARM:SET:SEED:STEPS:TAG, in this order")
    ap.add_argument("--init", required=True, help="the model to start from (D1_ALL_seed0_8N)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--points", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--vocab", default=str(ROOT / "configs/psl_sent/b_vocab.json"))
    ap.add_argument("--d-vocab", default=str(ROOT / "configs/psl_sent/d_vocab.json"))
    ap.add_argument("--words", default=str(ROOT / "configs/psl_sent/d_words.csv"))
    ap.add_argument("--signers", default=str(ROOT / "configs/psl_sent/d_signers.json"))
    ap.add_argument("--split", default=str(ROOT / "configs/psl_sent/s_split.json"))
    ap.add_argument("--gloss", default=str(ROOT / "data/manifests/fesf_sentence_gloss_draft_v1.tsv"))
    ap.add_argument("--twins", default=str(ROOT / "configs/psl_sent/fesf_cslr_twins.csv"))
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
            cmd = [a.python, "-I", "-u", str(HERE / "s_train_run.py"), "--arm", arm, "--set", rset, "--seed", str(seed),
                   "--steps", str(steps), "--name", name, "--init", a.init, "--batch", str(a.batch),
                   "--max-len", str(a.max_len), "--device", device, "--workers", str(a.workers_per_run),
                   "--points", a.points, "--extra", a.extra, "--vocab", a.vocab, "--d-vocab", a.d_vocab,
                   "--words", a.words, "--signers", a.signers, "--split", a.split, "--gloss", a.gloss,
                   "--twins", a.twins, "--folds-dir", a.folds_dir, "--pool-dir", a.pool_dir,
                   "--d-pool-dir", a.d_pool_dir, "--n-sentences", str(a.n_sentences), "--pieces", a.pieces,
                   "--out", str(rdir)]
            if a.amp:
                cmd += ["--amp", "--force-amp"]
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
                if (rdir / "model.pt").exists():      # as stage D: keep the trained model, decode it on the laptop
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
