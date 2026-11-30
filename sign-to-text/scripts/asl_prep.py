"""GISLR (asl-signs) parquets -> prepared ST-GCN input, in resumable chunks, on CPU (no GPU quota). Also a speed probe.

    # speed probe (CPU kernel rumooz-m4-asl-probe): read-path benchmark, ~1% of the files, 2 CPU epochs, projections
    python scripts/asl_prep.py --probe 950 --out /kaggle/working/asl_probe
    # full preparation (CPU kernel rumooz-m4-asl-prep), chunks of 10k sequences, resumable
    python scripts/asl_prep.py --out /kaggle/working/asl_prep
    # local
    .venv\\Scripts\\python scripts\\asl_prep.py --data-root data/external/asl_signs/sample/asl-signs \\
        --train-csv data/external/asl_signs/mirror_meta/asl-signs/train.csv --allow-missing --out results/asl_prep_local

Per sequence (same pipeline as before, rumooz_ml.asl_data + dataset.prepare_clip with the M3 loader settings):
parquet -> (T, 543, 3) -> canvas (480x640 portrait -> 16:9) -> 25 fps -> OpenHands 27 points, normalised,
missing_xy; stored BOTH as recorded and mirrored (asl_data.mirror_lm), plus the frame counts with each hand,
so the per-signer handedness decision is made at training time (scripts/asl_pretrain.py --mirror).

Output in --out:
  asl_prep_chunk_NNN.npz   one per --chunk-size sequences of train.csv (in train.csv order): row index, y, pid,
                           lens, X0 / X1 (float16, concatenated over time: (sum T, 2, 27)), hand frame counts
  asl_prep_manifest.json   classes, chunk list, counts, missing files, errors, timings, complete: true/false
  status.json              live progress (files done, rate, ETA), rewritten every --status-every files
  summary.md, asl_prep.log
Safeguards: all output is flushed as it happens; after --check-after files (default 2000) the projected total is
compared with --budget-h and the run stops (keeping finished chunks, reason in summary.md) if it would not fit;
the same check after every chunk. Chunks already present in --out or attached under the input root (an earlier
session's output) are reused, so a stopped run continues where it left off.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rumooz_ml import asl_data as asl  # noqa: E402
from rumooz_ml import dataset as ds  # noqa: E402

LOADER = dict(target_fps=25.0, max_gap_s=0.0, canvas_aspect=16 / 9, missing_xy=(-3.78, -2.94))  # = m3/m4 loader
MANIFEST = "asl_prep_manifest.json"
CHUNK_FMT = "asl_prep_chunk_{:03d}.npz"


def find_gislr_root(input_root: Path, max_depth: int = 5) -> Path:
    """Folder holding train.csv AND train_landmark_files/ under the input root (breadth-first; never descends
    into train_landmark_files)."""
    frontier = [Path(input_root)]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / "train.csv").is_file() and (d / "train_landmark_files").is_dir():
                return d
            nxt += sorted(c for c in d.iterdir() if c.is_dir() and not c.name.startswith(".")
                          and c.name != "train_landmark_files")
        frontier = nxt
    raise SystemExit(f"no GISLR data (train.csv + train_landmark_files/) under {input_root}")


def read_lm(path: str, read_path: str = "filter"):
    """'filter': pyarrow with a type != face predicate; 'columns': pyarrow, needed columns only, face rows dropped
    in numpy (same result)."""
    if read_path == "filter":
        return asl.read_parquet(path)
    import pyarrow.parquet as pq

    cols = ["frame", "type", "landmark_index", "x", "y", "z"]
    t = pq.read_table(path, columns=cols)
    c = {k: t.column(k).to_numpy(zero_copy_only=False) for k in cols}
    keep = c["type"] != "face"
    return asl.gislr_to_lm(*(c[k][keep] for k in cols))


def prep_one(args):
    """Worker: (row index, path, max_frames, read_path) -> dict with X0 / X1 (2, T, 27) float16, hand counts, or error."""
    i, path, max_frames, read_path = args
    try:
        cfg = ds.LoaderConfig(**LOADER)
        lm, frames = read_lm(path, read_path)
        nl = int((~np.isnan(lm[:, 33:54, 0]).all(1)).sum())
        nr = int((~np.isnan(lm[:, 54:75, 0]).all(1)).sum())
        w, h = asl.GISLR_FRAME
        t_ms = asl.frames_to_ms(frames)
        x0, _ = ds.prepare_clip(lm, asl.GISLR_FPS, w, h, t_ms=t_ms, cfg=cfg)
        x1, _ = ds.prepare_clip(asl.mirror_lm(lm), asl.GISLR_FPS, w, h, t_ms=t_ms, cfg=cfg)
        x0, x1 = x0.numpy(), x1.numpy()
        if max_frames and x0.shape[1] > max_frames:
            idx = np.round(np.linspace(0, x0.shape[1] - 1, max_frames)).astype(int)
            x0, x1 = x0[:, idx], x1[:, idx]
        return {"i": i, "x0": x0.astype(np.float16), "x1": x1.astype(np.float16), "nl": nl, "nr": nr,
                "nraw": len(lm), "err": None}
    except Exception as e:  # reported, never silently dropped
        return {"i": i, "err": f"{type(e).__name__}: {e}"}


def _pool_init():
    import torch

    torch.set_num_threads(1)


def save_chunk(path: Path, results: list[dict], rows: list[dict], cid: dict) -> list[dict]:
    ok = [r for r in results if r["err"] is None]
    errors = [{"path": rows[r["i"]]["path"], "error": r["err"]} for r in results if r["err"] is not None]
    idx = np.array([r["i"] for r in ok], dtype=np.int64)
    X0 = np.concatenate([r["x0"].transpose(1, 0, 2) for r in ok]) if ok else np.zeros((0, 2, 27), np.float16)
    X1 = np.concatenate([r["x1"].transpose(1, 0, 2) for r in ok]) if ok else np.zeros((0, 2, 27), np.float16)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, idx=idx, y=np.array([cid[rows[i]["sign"]] for i in idx], dtype=np.int16),
             pid=np.array([rows[i]["participant_id"] for i in idx]),
             lens=np.array([r["x0"].shape[1] for r in ok], dtype=np.int32),
             nl=np.array([r["nl"] for r in ok], dtype=np.int32), nr=np.array([r["nr"] for r in ok], dtype=np.int32),
             nraw=np.array([r["nraw"] for r in ok], dtype=np.int32), X0=X0, X1=X1, errors=json.dumps(errors))
    os.replace(tmp, path)
    return errors


def bench_read_paths(paths: list[str], log) -> dict:
    """ms per file for: raw bytes, pyarrow + type filter, pyarrow needed columns + numpy filter, pandas."""
    import pyarrow.parquet as pq

    res = {}
    for name, fn in [("raw_bytes", lambda p: open(p, "rb").read()),
                     ("pyarrow_filter", lambda p: read_lm(p, "filter")),
                     ("pyarrow_columns", lambda p: read_lm(p, "columns")),
                     ("pyarrow_full_table", lambda p: pq.read_table(p))]:
        t0 = time.time()
        for p in paths:
            fn(p)
        res[name] = round(1000 * (time.time() - t0) / max(1, len(paths)), 2)
        log(f"[probe] read path {name}: {res[name]} ms/file over {len(paths)} files (single process)")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="folder with train.csv + train_landmark_files/ (default: searched)")
    ap.add_argument("--train-csv", help="default <data-root>/train.csv")
    ap.add_argument("--input-root", help="Kaggle input root (default $RUMOOZ_KAGGLE_INPUT, else /kaggle/input)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--read-path", choices=["filter", "columns", "auto"], default="auto",
                    help="auto = benchmark both on the first files and use the faster")
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--max-missing", type=int, default=500)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--limit", type=int, help="only N sequences (random, seeded)")
    ap.add_argument("--probe", type=int, metavar="N", help="speed probe on N random sequences + 2 CPU epochs")
    ap.add_argument("--budget-h", type=float, default=11.0, help="stop if the projected total exceeds this")
    ap.add_argument("--check-after", type=int, default=2000)
    ap.add_argument("--status-every", type=int, default=1000)
    a = ap.parse_args(argv)

    from rumooz_ml import kaggle_setup as ks

    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "asl_prep.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    def status(**kw) -> None:
        (out / "status.json").write_text(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"),
                                                     "elapsed_s": round(time.time() - t_start), **kw}, indent=1))

    def stop(reason: str, **kw) -> int:
        log(f"STOP: {reason}")
        status(state="stopped", reason=reason, **kw)
        (out / "summary.md").write_text(f"# GISLR preparation STOPPED\n\n{reason}\n", encoding="utf-8")
        return 0

    log(f"=== asl_prep args={vars(a)} cpus={os.cpu_count()}")
    input_root = ks.kaggle_input_root(a.input_root)
    data_root = Path(a.data_root) if a.data_root else find_gislr_root(input_root)
    train_csv = Path(a.train_csv) if a.train_csv else data_root / "train.csv"
    rows_all = asl.read_train_csv(train_csv)
    classes = asl.sign_classes(rows_all)
    cid = {c: i for i, c in enumerate(classes)}
    t0 = time.time()
    listed: dict[str, set] = {}
    for d in sorted({str(Path(r["path"]).parent) for r in rows_all}):
        try:
            listed[d] = {e.name for e in os.scandir(data_root / d) if e.is_file()}
        except FileNotFoundError:
            listed[d] = set()
    exists = [Path(r["path"]).name in listed[str(Path(r["path"]).parent)] for r in rows_all]
    missing = [r["path"] for r, e in zip(rows_all, exists) if not e]
    log(f"[data] {train_csv}: {len(rows_all)} rows, {len(classes)} signs, "
        f"{len({r['participant_id'] for r in rows_all})} participants; {len(missing)} parquet files missing "
        f"(listing took {time.time() - t0:.1f} s)")
    if len(missing) > a.max_missing and not a.allow_missing:
        return stop(f"{len(missing)} of {len(rows_all)} parquet files are missing (e.g. {missing[:3]})")
    rows = [r for r, e in zip(rows_all, exists) if e]
    n_target = a.probe or a.limit
    if n_target:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), size=min(n_target, len(rows)), replace=False))]
    paths = [str(data_root / r["path"]) for r in rows]

    probe: dict = {}
    read_path = a.read_path
    if read_path == "auto" or a.probe:
        bench = bench_read_paths(paths[:min(100, len(paths))], log)
        probe["read_ms_per_file_single_process"] = bench
        if read_path == "auto":
            read_path = "columns" if bench["pyarrow_columns"] < bench["pyarrow_filter"] else "filter"
        log(f"[probe] using read path '{read_path}'")

    # ---- chunks: reuse finished ones (here or attached from an earlier session) ----
    n_chunks = (len(rows) + a.chunk_size - 1) // a.chunk_size
    done = set()
    for k in range(n_chunks):
        f = out / CHUNK_FMT.format(k)
        if not f.exists() and not (a.probe or a.limit):
            prev = ks.find_files(input_root, CHUNK_FMT.format(k))
            if prev:
                shutil.copy2(prev[0], f)
                log(f"[resume] chunk {k} copied from {prev[0]}")
        if f.exists():
            done.add(k)
    if done:
        log(f"[resume] {len(done)} of {n_chunks} chunks already done: {sorted(done)}")

    import multiprocessing as mp

    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    all_errors, n_done_session, t_prep = [], 0, time.time()
    todo_files = sum(min(a.chunk_size, len(rows) - k * a.chunk_size) for k in range(n_chunks) if k not in done)
    checked = False
    for k in range(n_chunks):
        if k in done:
            continue
        lo, hi = k * a.chunk_size, min(len(rows), (k + 1) * a.chunk_size)
        jobs = [(i, paths[i], a.max_frames, read_path) for i in range(lo, hi)]
        results = []
        if a.workers > 0:
            pool = ctx.Pool(a.workers, initializer=_pool_init)
            it = pool.imap_unordered(prep_one, jobs, chunksize=8)
        else:
            pool, it = None, map(prep_one, jobs)
        try:
            for res in it:
                results.append(res)
                n_done_session += 1
                el = time.time() - t_prep
                rate = n_done_session / max(el, 1e-6)
                eta = (todo_files - n_done_session) / max(rate, 1e-9)
                if n_done_session % a.status_every == 0 or n_done_session == todo_files:
                    log(f"[prep] {n_done_session}/{todo_files} files this session ({rate:.1f} files/s, "
                        f"chunk {k + 1}/{n_chunks}), ETA {eta / 60:.1f} min")
                    status(state="preparing", files_done=n_done_session, files_todo=todo_files, files_per_s=round(rate, 2),
                           eta_min=round(eta / 60, 1), chunks_done=sorted(done), chunk=k)
                if not checked and n_done_session >= min(a.check_after, todo_files):
                    checked = True
                    total_h = (time.time() - t_start + eta) / 3600
                    log(f"[check] after {n_done_session} files: {rate:.1f} files/s -> projected total {total_h:.2f} h "
                        f"(budget {a.budget_h} h)")
                    probe["files_per_s"] = round(rate, 2)
                    probe["projected_total_h_all_94477"] = round(asl.NUM_SEQUENCES / rate / 3600, 2)
                    if total_h > a.budget_h and not a.probe:
                        if pool:
                            pool.terminate()
                        return stop(f"projected preparation time {total_h:.2f} h > budget {a.budget_h} h "
                                    f"({rate:.1f} files/s with {a.workers} workers, read path {read_path})",
                                    files_per_s=round(rate, 2))
        finally:
            if pool:
                pool.close()
                pool.join()
        all_errors += save_chunk(out / CHUNK_FMT.format(k), results, rows, cid)
        done.add(k)
        el = time.time() - t_prep
        rate = n_done_session / max(el, 1e-6)
        eta = (todo_files - n_done_session) / max(rate, 1e-9)
        log(f"[chunk] {k} saved ({hi - lo} sequences, {sum(r['err'] is not None for r in results)} errors); "
            f"{len(done)}/{n_chunks} chunks; ETA {eta / 60:.1f} min")
        if (time.time() - t_start + eta) / 3600 > a.budget_h and len(done) < n_chunks:
            return stop(f"after chunk {k}: projected total {(time.time() - t_start + eta) / 3600:.2f} h > budget "
                        f"{a.budget_h} h; {len(done)} chunks kept, rerun with this output attached to continue")

    prep_s = time.time() - t_prep
    manifest = {"complete": len(done) == n_chunks, "chunks": [CHUNK_FMT.format(k) for k in range(n_chunks)],
                "chunk_size": a.chunk_size, "classes": classes, "train_csv": str(train_csv),
                "n_rows_csv": len(rows_all), "n_missing_files": len(missing), "missing_examples": missing[:20],
                "n_sequences": len(rows), "n_errors_this_session": len(all_errors), "errors": all_errors[:50],
                "read_path": read_path, "workers": a.workers, "loader": LOADER, "gislr_frame": list(asl.GISLR_FRAME),
                "gislr_fps": asl.GISLR_FPS, "max_frames": a.max_frames, "prep_seconds_this_session": round(prep_s, 1),
                "limit": a.limit, "probe": a.probe}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    rate = n_done_session / max(prep_s, 1e-6)
    log(f"[prep] done: {len(rows)} sequences, {len(all_errors)} errors this session, {prep_s / 60:.1f} min "
        f"({rate:.1f} files/s)")
    status(state="done", files_done=n_done_session, files_per_s=round(rate, 2), chunks_done=sorted(done))

    if a.probe:
        probe.update({"n_files": len(rows), "workers": a.workers, "files_per_s": round(rate, 2),
                      "projected_prep_h_all_94477": round(asl.NUM_SEQUENCES / max(rate, 1e-9) / 3600, 2)})
        # 2 CPU epochs on the probe sequences
        import asl_pretrain as apt

        t_tr = time.time()
        apt.main(["--prepared", str(out), "--epochs", "2", "--workers", "0", "--val-signers", "3",
                  "--out", str(out / "train_probe"), "--no-final-check"])
        hist = json.loads((out / "train_probe" / "history.json").read_text())
        n_train = json.loads((out / "train_probe" / "status.json").read_text()).get("n_train", 0)
        sec_ep = float(np.mean([h["seconds"] for h in hist]))
        full_train = 0.86 * asl.NUM_SEQUENCES
        probe.update({"cpu_epoch_s": round(sec_ep, 1), "cpu_train_sequences": n_train,
                      "cpu_s_per_1k_sequences": round(1000 * sec_ep / max(n_train, 1), 1),
                      "projected_cpu_epoch_full_h": round(sec_ep * full_train / max(n_train, 1) / 3600, 2),
                      "train_probe_wall_s": round(time.time() - t_tr, 1)})
        (out / "probe.json").write_text(json.dumps(probe, indent=1), encoding="utf-8")
        lines = ["# GISLR speed probe", "", f"- files: {len(rows)}, workers {a.workers}, read path {read_path}",
                 f"- read ms/file (single process): {probe['read_ms_per_file_single_process']}",
                 f"- preparation: **{rate:.1f} files/s** -> all 94,477 in **{probe['projected_prep_h_all_94477']} h**",
                 f"- CPU training: {sec_ep:.1f} s/epoch for {n_train} sequences = {probe['cpu_s_per_1k_sequences']} s "
                 f"per 1k -> a full epoch (~81k) on this CPU: {probe['projected_cpu_epoch_full_h']} h (GPU: much less)", ""]
        (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        log("\n" + "\n".join(lines))
    else:
        (out / "summary.md").write_text(
            f"# GISLR preparation\n\n- {len(rows)} sequences in {n_chunks} chunks, complete: {manifest['complete']}\n"
            f"- {len(missing)} files missing, {len(all_errors)} unreadable (this session)\n"
            f"- {prep_s / 60:.1f} min this session, {rate:.1f} files/s, {a.workers} workers, read path {read_path}\n",
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
