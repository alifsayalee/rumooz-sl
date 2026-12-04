r"""Stage P (PSL_SENTENCE_PLAN.md, Addendum 23): GISLR (Kaggle `asl-signs`, CC BY 4.0) -> stage-P pack, in resumable
chunks, on CPU. Made for a Kaggle script kernel without internet (numpy, pyarrow; no torch), started by
p_kaggle_prep_driver.py; runs on the laptop on the local sample as well.

    python -I scripts/psl_sent/p_pack_gislr.py --data-root /kaggle/input/merged-islr-data --out /kaggle/working/psl_sent_p_gislr
    python -I scripts/psl_sent/p_pack_gislr.py --data-root ... --out ... --probe-every 100     # about 1 %
    .venv\Scripts\python -I scripts\psl_sent\p_pack_gislr.py --train-csv data/external/asl_signs/mirror_meta/asl-signs/train.csv \
        --files-root data/external/asl_signs/sample/asl-signs --only-existing --workers 2 --out <dir>

Per clip (p_data.gislr_points_from_bytes, then b_packing.resample_raw_25, exactly as the INCLUDE and PakSign
packs): the parquet's non-face rows -> 75 points (pose 33 | left hand 21 | right hand 21, by type +
landmark_index), x and y as stored (image-normalised; NaN = missing), frame numbers -> time stamps at 30 a second
(gaps stay gaps) -> the missing rule, 25 a second, the 49 points, float16. fps 25, width 480, height 640 (the
October frame), no visibility (GISLR has none), whole clip, NOT mirrored.
Columns: key gislr/<participant>/<sequence>, signer = participant id, gloss = lemma = asl:<sign>, source 'gislr',
group gislr:<sign>, flags 'whole_clip', src_path = train.csv's path, src_sha256 of the parquet.

Rows: train.csv in its own order (with --probe-every k: every k-th row). Chunk c = rows [c * size, (c + 1) * size):
chunks/psl_sent_p_gislr_chunk_NNN.npz (a complete pack) + .json (its rows, hand counts, errors, seconds). A chunk
whose .json says complete for the same rows and the same train.csv is skipped (resumable); --reuse DIR copies such
chunks from an earlier session's output. When every chunk is there: the chunks are merged into ONE pack
psl_sent_p_gislr_v1.npz (+ _manifest.json, .sha256), every clip is read back through the model's own steps
(pack.prepare -> features.to_features), and the chunk files are deleted unless --keep-chunks.
Errors and missing files are listed, never silently dropped; the merge goes ahead with the clips that converted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25  # noqa: E402
from rumooz_ml.psl_sent.p_data import (FLAG_WHOLE, GISLR_FPS, GISLR_FRAME, GISLR_PACK_NAME, SRC_ASL,  # noqa: E402
                                       asl_token, gislr_key, gislr_points_from_bytes, hand_frames,
                                       read_gislr_train_csv, sha256_bytes)

CHUNK_FMT = "psl_sent_p_gislr_chunk_{:03d}"
PACK_COLS = ("key", "signer", "gloss", "src_path", "source", "label", "lemma", "group", "flags", "src_sha256", "fps",
             "width", "height", "sign_start", "sign_end", "segment_ok", "repetition", "file_start", "file_end")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_gislr_root(input_root: Path, max_depth: int = 6) -> Path:
    """Folder holding train.csv AND train_landmark_files/ (breadth-first; never descends into train_landmark_files)."""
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


# ------------------------------------------------------------------ one clip (worker)
def convert(job):
    i, path = job
    t0 = time.perf_counter()
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return {"i": i, "err": "missing file"}
    try:
        xy, t_ms = gislr_points_from_bytes(data)
        if len(xy) == 0:
            raise ValueError("no frame")
        xy25, _, t25, _ = resample_raw_25(xy, None, t_ms, GISLR_FPS)
        lf, rf = hand_frames(xy25)
        lfs, rfs = hand_frames(xy)
        return {"i": i, "err": None, "xy": xy25.astype(np.float16), "t": t25, "n_src": int(len(xy)),
                "sha": sha256_bytes(data), "lf": lf, "rf": rf, "lf_src": lfs, "rf_src": rfs,
                "sec": time.perf_counter() - t0}
    except Exception as e:  # noqa: BLE001  (reported, never dropped silently)
        return {"i": i, "err": f"{type(e).__name__}: {e}"}


def _pool_init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")


# ------------------------------------------------------------------ chunks
def chunk_spec(rows, c, size, csv_sha, probe_every):
    part = rows[c * size:(c + 1) * size]
    return {"chunk": c, "first_row": c * size, "n_rows": len(part), "train_csv_sha256": csv_sha,
            "probe_every": probe_every, "first_key": part[0]["key"] if part else None,
            "last_key": part[-1]["key"] if part else None}


def chunk_ok(d: Path, c: int, spec: dict) -> bool:
    j, z = d / (CHUNK_FMT.format(c) + ".json"), d / (CHUNK_FMT.format(c) + ".npz")
    if not (j.exists() and z.exists()):
        return False
    try:
        m = json.loads(j.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return bool(m.get("complete")) and m.get("spec") == spec and m.get("npz_sha256") == sha256_file(z)


def do_chunk(rows, c, spec, size, files_root: Path, cdir: Path, workers: int, log) -> dict:
    part = rows[c * size:(c + 1) * size]
    name = CHUNK_FMT.format(c)
    w = StreamingPackWriter(cdir / f"{name}.npz", cdir / f"{name}_work")
    jobs = [(k, str(files_root / r["path"])) for k, r in enumerate(part)]
    t0 = time.time()
    clips, errors, secs = [], [], []
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn" if os.name == "nt" else "fork").Pool(workers, initializer=_pool_init)
        it = pool.imap(convert, jobs, chunksize=8)
    else:
        pool, it = None, map(convert, jobs)
    try:
        for n, res in enumerate(it):
            r = part[res["i"]]
            if res["err"]:
                errors.append({"key": r["key"], "path": r["path"], "error": res["err"]})
                continue
            n25 = len(res["xy"])
            w.add(res["xy"], None, res["t"], key=r["key"], signer=r["participant_id"], gloss=r["token"],
                  src_path=r["path"], fps=25.0, width=GISLR_FRAME[0], height=GISLR_FRAME[1], sign_start=0,
                  sign_end=max(0, n25 - 1), segment_ok=False, source=SRC_ASL, label="", lemma=r["token"],
                  group=f"{SRC_ASL}:{r['sign']}", repetition=0, flags=FLAG_WHOLE, file_start=0,
                  file_end=res["n_src"] - 1, src_sha256=res["sha"])
            clips.append({"key": r["key"], "participant": r["participant_id"], "sign": r["sign"],
                          "frames_file": res["n_src"], "frames_25fps": n25, "left_hand_frames": res["lf"],
                          "right_hand_frames": res["rf"], "left_hand_frames_file": res["lf_src"],
                          "right_hand_frames_file": res["rf_src"]})
            secs.append(res["sec"])
            if (n + 1) % 1000 == 0:
                el = time.time() - t0
                log(f"  chunk {c}: {n + 1} / {len(part)} clips ({(n + 1) / el:.1f} clips/s)")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    w.close({"stage": "P", "kind": "GISLR chunk", "chunk": c})
    wall = time.time() - t0
    m = {"complete": True, "spec": spec, "npz_sha256": sha256_file(cdir / f"{name}.npz"), "n_clips": len(clips),
         "errors": errors, "wall_seconds": round(wall, 2), "workers": workers,
         "clips_per_second_wall": round(len(part) / max(wall, 1e-9), 2),
         "seconds_per_clip_in_one_process": round(float(np.mean(secs)), 5) if secs else None, "clips": clips}
    tmp = cdir / f"{name}.json.tmp"
    tmp.write_text(json.dumps(m), encoding="utf-8")
    os.replace(tmp, cdir / f"{name}.json")
    return m


def merge(chunk_files: list[Path], out: Path, info: dict) -> dict:
    w = StreamingPackWriter(out, out.with_name(out.stem + "_work"))
    for cf in chunk_files:
        with np.load(cf, allow_pickle=False) as z:
            xy, tm, off = z["xy"], z["t_ms"], z["offsets"]
            cols = {k: z[k] for k in PACK_COLS}
        for j in range(len(off) - 1):
            a, b = int(off[j]), int(off[j + 1])
            w.add(xy[a:b], None, tm[a:b], **{k: (cols[k][j].item() if hasattr(cols[k][j], "item") else cols[k][j])
                                             for k in PACK_COLS})
        del xy, tm, off, cols
    return w.close(info)


def readback(out: Path) -> list[str]:
    from rumooz_ml.psl_sent.features import to_features
    from rumooz_ml.psl_sent.pack import PointsPack, prepare
    pack = PointsPack(out)
    bad = []
    for i, k in enumerate(pack.keys):
        n = int(pack.offsets[i + 1] - pack.offsets[i])
        f = to_features(prepare(pack.raw(k)).seq)
        if len(f) != n or f.shape[1:] != (191,) or not np.isfinite(f).all():
            bad.append(k)
    return bad


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None, help="a folder at or above train.csv + train_landmark_files/")
    ap.add_argument("--train-csv", default=None, help="instead of --data-root (with --files-root)")
    ap.add_argument("--files-root", default=None, help="the folder train.csv's paths are relative to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--probe-every", type=int, default=0, help="probe: only every k-th row of train.csv (100 = 1 %%)")
    ap.add_argument("--only-existing", action="store_true", help="LOCAL SAMPLE: only rows whose parquet exists")
    ap.add_argument("--reuse", nargs="*", default=[], help="folders with chunks of an earlier session")
    ap.add_argument("--outputs", default=None, help="p_outputs.json (the 250 asl: outputs are checked against it)")
    ap.add_argument("--keep-chunks", action="store_true")
    ap.add_argument("--budget-h", type=float, default=8.5, help="stop (keeping finished chunks) when the projected "
                    "total passes this")
    a = ap.parse_args(argv)
    t_start = time.time()
    out = Path(a.out)
    cdir = out / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    logf = open(out / "p_pack_gislr.log", "a", encoding="utf-8")

    def log(msg):
        line = time.strftime("[%H:%M:%S] ") + msg
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if a.train_csv:
        train_csv = Path(a.train_csv)
        files_root = Path(a.files_root) if a.files_root else train_csv.parent
    else:
        root = find_gislr_root(Path(a.data_root or "."))
        train_csv, files_root = root / "train.csv", root
    rows = read_gislr_train_csv(train_csv)
    csv_sha = sha256_file(train_csv)
    signs = sorted({r["sign"] for r in rows})
    tokens = [asl_token(s) for s in signs]
    if a.outputs and Path(a.outputs).exists():
        want = [t for t in json.loads(Path(a.outputs).read_text(encoding="utf-8"))["tokens"] if t.startswith("asl:")]
        if want != tokens:
            log(f"REFUSED: train.csv's {len(tokens)} signs are not the asl: outputs of {a.outputs}")
            return 2
    for r in rows:
        r["key"] = gislr_key(r["participant_id"], r["sequence_id"])
        r["token"] = asl_token(r["sign"])
    if len({r["key"] for r in rows}) != len(rows):
        log("REFUSED: two train.csv rows give the same key")
        return 2
    n_all = len(rows)
    if a.probe_every:
        rows = rows[::a.probe_every]
    if a.only_existing:
        rows = [r for r in rows if (files_root / r["path"]).exists()]
    n_chunks = (len(rows) + a.chunk_size - 1) // a.chunk_size
    log(f"GISLR {train_csv} ({n_all} rows, {len(signs)} signs, sha256 {csv_sha[:12]}); files under {files_root}; "
        f"{len(rows)} rows selected (probe every {a.probe_every or 1}), {n_chunks} chunks of {a.chunk_size}, "
        f"{a.workers} processes; out {out}")
    done_rows, t_conv, chunk_stats = 0, 0.0, []
    for c in range(n_chunks):
        spec = chunk_spec(rows, c, a.chunk_size, csv_sha, a.probe_every)
        if not chunk_ok(cdir, c, spec):
            for rd in a.reuse:
                src = Path(rd)
                if chunk_ok(src, c, spec):
                    for ext in (".npz", ".json"):
                        shutil.copy2(src / (CHUNK_FMT.format(c) + ext), cdir / (CHUNK_FMT.format(c) + ext))
                    log(f"chunk {c}: reused from {src}")
                    break
        if chunk_ok(cdir, c, spec):
            m = json.loads((cdir / (CHUNK_FMT.format(c) + ".json")).read_text(encoding="utf-8"))
            log(f"chunk {c}: found complete ({m['n_clips']} clips)")
            chunk_stats.append(m)
            continue
        t0 = time.time()
        m = do_chunk(rows, c, spec, a.chunk_size, files_root, cdir, a.workers, log)
        chunk_stats.append(m)
        done_rows += spec["n_rows"]
        t_conv += time.time() - t0
        rate = done_rows / max(t_conv, 1e-9)
        left = sum(chunk_spec(rows, k, a.chunk_size, csv_sha, a.probe_every)["n_rows"] for k in range(c + 1, n_chunks))
        proj_h = (time.time() - t_start + left / max(rate, 1e-9)) / 3600
        log(f"chunk {c + 1}/{n_chunks} done: {m['n_clips']} clips, {len(m['errors'])} errors, "
            f"{m['clips_per_second_wall']} clips/s with {a.workers} processes "
            f"({1 / m['seconds_per_clip_in_one_process'] if m['seconds_per_clip_in_one_process'] else 0:.1f} clips/s "
            f"in one process); {left} rows left, projected session {proj_h:.2f} h")
        (out / "status.json").write_text(json.dumps({"chunks_done": c + 1, "n_chunks": n_chunks, "rate": rate,
                                                     "projected_h": proj_h}), encoding="utf-8")
        if proj_h > a.budget_h and c + 1 < n_chunks:
            log(f"STOP: projected {proj_h:.2f} h > budget {a.budget_h} h; finished chunks are kept (resume with --reuse)")
            return 5
    # ---- merge
    chunk_files = [cdir / (CHUNK_FMT.format(c) + ".npz") for c in range(n_chunks)]
    final = out / GISLR_PACK_NAME
    t0 = time.time()
    present = sorted({cl["sign"] for m in chunk_stats for cl in m["clips"]})
    info = merge(chunk_files, final, {"stage": "P", "kind": "GISLR (ASL) points, Kaggle asl-signs (Addendum 23)",
                                      "train_csv_sha256": csv_sha, "tokens": [asl_token(s) for s in present],
                                      "coordinates": "parquet x, y as stored (image-normalised), NaN = missing; "
                                                     f"frame {GISLR_FRAME[0]} x {GISLR_FRAME[1]}; frames at {GISLR_FPS}/s",
                                      "steps": "b_packing.resample_raw_25 (missing rule, 25 fps, 49 points, x and y), "
                                               "whole clip, not mirrored", "probe_every": a.probe_every,
                                      "only_existing": a.only_existing})
    t_merge = time.time() - t0
    bad = readback(final)
    if bad:
        log(f"TECHNICAL FAILURE: {len(bad)} clips do not read back as written: {bad[:5]}")
        return 3
    digest = sha256_file(final)
    final.with_name(final.name + ".sha256").write_text(f"{digest}  {final.name}\n", encoding="utf-8")
    clips = [cl for m in chunk_stats for cl in m["clips"]]
    errors = [e for m in chunk_stats for e in m["errors"]]
    n25 = np.array([cl["frames_25fps"] for cl in clips]) if clips else np.zeros(1)
    per_sign, per_part = {}, {}
    for cl in clips:
        per_sign[cl["sign"]] = per_sign.get(cl["sign"], 0) + 1
        p = per_part.setdefault(cl["participant"], {"clips": 0, "left_hand_frames_file": 0, "right_hand_frames_file": 0})
        p["clips"] += 1
        p["left_hand_frames_file"] += cl["left_hand_frames_file"]
        p["right_hand_frames_file"] += cl["right_hand_frames_file"]
    for p in per_part.values():
        p["more_frames_with"] = "left" if p["left_hand_frames_file"] > p["right_hand_frames_file"] else "right"
    tot = int(n25.sum())
    sec1 = [m["seconds_per_clip_in_one_process"] for m in chunk_stats if m.get("seconds_per_clip_in_one_process")]
    wall = [m["clips_per_second_wall"] for m in chunk_stats if m.get("clips_per_second_wall")]
    ps = np.array(list(per_sign.values())) if per_sign else np.zeros(1)
    held = None
    if a.outputs and Path(a.outputs).exists():
        held = json.loads(Path(a.outputs).read_text(encoding="utf-8")).get("gislr_held_out_participants")
    man = {"pack": final.name, "pack_sha256": digest, "pack_bytes": final.stat().st_size, "n_clips": info["n_clips"],
           "n_frames_25fps": info["n_frames"], "n_signs": len(per_sign), "train_csv_rows": n_all,
           "rows_selected": len(rows), "probe_every": a.probe_every, "only_existing": a.only_existing,
           "n_errors": len(errors), "errors": errors[:200],
           "n_missing_files": sum(e["error"] == "missing file" for e in errors),
           "clips_per_sign": {"min": int(ps.min()), "median": float(np.median(ps)), "max": int(ps.max())},
           "frames_25fps": {"min": int(n25.min()), "median": float(np.median(n25)), "max": int(n25.max()),
                            "mean": round(float(n25.mean()), 2)},
           "share_frames_left_hand_found": round(sum(c["left_hand_frames"] for c in clips) / max(tot, 1), 4),
           "share_frames_right_hand_found": round(sum(c["right_hand_frames"] for c in clips) / max(tot, 1), 4),
           "held_out_participants": held,
           "held_out_clips": sum(v["clips"] for k, v in per_part.items() if held and k in held),
           "per_participant": dict(sorted(per_part.items())), "per_sign": dict(sorted(per_sign.items())),
           "speed": {"workers": a.workers, "clips_per_second_one_process": round(1 / float(np.mean(sec1)), 2) if sec1 else None,
                     "clips_per_second_wall_median_chunk": float(np.median(wall)) if wall else None,
                     "merge_seconds": round(t_merge, 1), "total_seconds": round(time.time() - t_start, 1)},
           "bytes_per_frame_in_pack": round(final.stat().st_size / max(info["n_frames"], 1), 2),
           "clips": [{k: cl[k] for k in ("key", "participant", "sign", "frames_file", "frames_25fps",
                                         "left_hand_frames", "right_hand_frames")} for cl in clips]}
    mpath = final.with_name(final.stem + "_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(man, indent=1) + "\n")
    if not a.keep_chunks:
        shutil.rmtree(cdir, ignore_errors=True)
    sp = man["speed"]
    log(f"packed {man['n_clips']} clips of {man['n_signs']} signs, {man['n_frames_25fps']} frames at 25 fps, "
        f"{final.stat().st_size / 1e6:.2f} MB ({man['bytes_per_frame_in_pack']} bytes a frame); sha256 {digest}")
    log(f"  errors {man['n_errors']} (missing files {man['n_missing_files']}); clips per sign {man['clips_per_sign']}; "
        f"frames {man['frames_25fps']}; left hand {man['share_frames_left_hand_found']:.3f}, right hand "
        f"{man['share_frames_right_hand_found']:.3f} of frames")
    log(f"  speed: {sp['clips_per_second_one_process']} clips/s in one process, {sp['clips_per_second_wall_median_chunk']} "
        f"clips/s with {a.workers} processes; merge {sp['merge_seconds']} s; total {sp['total_seconds']} s")
    if a.probe_every or a.only_existing:
        rate = sp["clips_per_second_wall_median_chunk"] or 0
        full_frames = info["n_frames"] / max(man["n_clips"], 1) * n_all
        log(f"  PROJECTION for all {n_all} rows: conversion {n_all / max(rate, 1e-9) / 3600:.2f} h at {rate} clips/s "
            f"(+ merge and read-back), pack about {full_frames * man['bytes_per_frame_in_pack'] / 1e9:.2f} GB "
            f"({full_frames / 1e6:.2f} M frames)")
    log(f"  manifest {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
