r"""Stage K (PSL_SENTENCE_PLAN.md, Addendum 20.2): the fixed splits file, the PakSign point pack for Kaggle and the
code archive. Nothing of stages A to D is touched.

    .venv\Scripts\python -I scripts\psl_sent\k_pack.py                 splits (if missing) + pack
    .venv\Scripts\python -I scripts\psl_sent\k_pack.py --code-archive  also kaggle_upload\psl_sent_k\psl_sent_k_code.bin

1. Splits: k_data.make_splits on data/landmarks/paksign/manifest.csv -> configs/psl_sent/k_splits.json. If the file
   exists it is NOT rewritten: it is made again in memory and must be identical byte for byte (else exit 2).
2. Pack: every point file data/landmarks/paksign/<sample>.npz (exactly the 1,279 samples of the manifest; read with
   np.load(allow_pickle=False) by b_io.SourceReader) -> the stage-B pack format through the same steps as every
   clip of this model (b_packing.resample_raw_25: the missing rule on the source frames, 25 frames a second by the
   time stamps, the 49 points, x and y, float16; StreamingPackWriter). WHOLE clip, no cutting: sign_start 0,
   sign_end last frame, segment_ok 0 (pack.prepare then keeps the clip whole). fps / width / height from the file's
   meta (30 / 480 / 480, checked against the manifest's signer, sign, repetition, english_label and n_frames).
   Columns: key = sample (e.g. P1_S10_V1), signer P1..P5, gloss = lemma = the sign's token (english_label), source
   'paksign', group 'paksign:<sign>', repetition, flags 'whole_clip', src_path relative to the repository.
   Written: kaggle_upload/psl_sent_k/psl_sent_k_points_v1.npz, <name>_manifest.json (counts, frames, every clip with
   its source SHA-256, the pack's SHA-256 and size, the splits file's SHA-256) and <name>.npz.sha256.
   After writing, every clip is read back with pack.PointsPack -> pack.prepare -> features.to_features (the model's
   input) and its frame count compared.
3. --code-archive: a zip (named .bin, Kaggle unpacks .zip files) of the code a stage-K session needs.
PRIVATE DATA: the pack stays local or goes to a PRIVATE Kaggle dataset only.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_data import sha256_file  # noqa: E402
from rumooz_ml.psl_sent.b_io import SourceReader  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.k_data import (N_CLIPS, PACK, PAKSIGN_DIR, SOURCE, SPLITS, check_splits,  # noqa: E402
                                       make_splits, read_manifest)
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

SHORT = 6                     # report clips with fewer frames than this after the 25 fps step
CODE_ARCHIVE = "kaggle_upload/psl_sent_k/psl_sent_k_code.bin"
CODE_FILES = ["rumooz_ml/__init__.py", "rumooz_ml/metrics.py", "scripts/psl_sent/b_train_run.py",
              "scripts/psl_sent/b_run_grid.py", "scripts/psl_sent/k_train_run.py", "scripts/psl_sent/k_run_grid.py",
              "scripts/psl_sent/k_score_runs.py", "scripts/psl_sent/k_kaggle_driver.py", SPLITS]
# the rumooz_ml/psl_sent modules a stage-K run imports (an explicit list: other stages' new files stay out)
PSL_MODULES = ("__init__", "b_compose", "b_data", "b_labels", "c_compose", "compose", "ctc", "d_compose", "d_data",
               "features", "folds", "k_data", "model", "pack", "schema", "tight")
SIGN_RANGES = ((1, 13), (14, 26), (27, 39), (40, 52))


def splits_text(sp: dict) -> str:
    return json.dumps(sp, indent=1, ensure_ascii=False) + "\n"


def do_splits(manifest: Path, out: Path) -> int:
    clips, tokens = read_manifest(manifest)
    sp = make_splits(clips, tokens, {"manifest": "data/landmarks/paksign/manifest.csv",
                                     "manifest_sha256": sha256_file(manifest)})
    bad = check_splits(sp)
    if bad:
        print("REFUSED: the splits break the rules: " + "; ".join(bad[:5]))
        return 2
    text = splits_text(sp)
    if out.exists():
        if out.read_text(encoding="utf-8") != text:
            print(f"REFUSED: {out} exists and differs from the splits made again now; it is frozen, not rewritten")
            return 2
        print(f"splits: {out} exists and is identical to the splits made again now")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"splits written: {out}")
    r0 = sp["R"]["0"]
    print(f"  R: {len(r0['train'])} training / {len(r0['test'])} test per seed; V: {len(sp['V']['train'])} / "
          f"{len(sp['V']['test'])}; S: " + ", ".join(f"{p} {len(v['test'])}" for p, v in sp["S"].items()))
    print(f"  sha256 {sha256_file(out)}")
    return 0


def do_pack(src: Path, manifest: Path, out: Path, splits: Path, limit: int) -> int:
    clips, tokens = read_manifest(manifest)
    files = {p.stem: p for p in src.glob("*.npz")}
    names = {c["id"] for c in clips}
    if (len(clips) != N_CLIPS or set(files) != names) and not limit:
        print(f"REFUSED: {len(files)} point files, {len(clips)} manifest rows (expected {N_CLIPS}, the same samples); "
              f"files without a row {sorted(set(files) - names)[:5]}, rows without a file {sorted(names - set(files))[:5]}")
        return 2
    if limit:
        clips = clips[:limit]
    w = StreamingPackWriter(out, out.with_name(out.stem + "_work"))
    rows = []
    with SourceReader(None) as reader:
        for i, c in enumerate(clips):
            f = files[c["id"]]
            with np.load(f, allow_pickle=False) as z:        # the file itself, as the brief asks (no pickles)
                lm_shape = z["lm"].shape
            pts = reader.load(str(f.resolve()))
            m = pts.meta
            fps = float(m.get("fps") or 0.0)
            wd, ht = int(m.get("width") or 0), int(m.get("height") or 0)
            want = {"signer": c["signer"], "sign": c["sign"], "repetition": c["repetition"],
                    "english_label": c["token"]}
            got = {k: m.get(k) for k in want}
            if got != want or fps <= 0 or wd <= 0 or ht <= 0 or lm_shape[1:] != (543, 3) \
                    or pts.n_frames != c["n_frames"]:
                w.close({"stage": "K", "aborted": True})
                out.unlink(missing_ok=True)
                print(f"REFUSED: {f.name}: meta {got} fps {fps} {wd}x{ht} lm {lm_shape} frames {pts.n_frames} "
                      f"disagree with the manifest {want} / {c['n_frames']} frames")
                return 2
            xy, vis, t25, src_t = resample_raw_25(pts.xy75, pts.vis, pts.t_ms, fps)
            n25 = len(xy)
            w.add(xy, vis, t25, key=c["id"], signer=c["signer"], gloss=c["token"],
                  src_path=f"{PAKSIGN_DIR}/{f.name}", fps=25.0, width=wd, height=ht, sign_start=0,
                  sign_end=max(0, n25 - 1), segment_ok=False, source=SOURCE, label="", lemma=c["token"],
                  group=f"{SOURCE}:{c['sign']}", repetition=c["repetition"], flags="whole_clip", file_start=0,
                  file_end=pts.n_frames - 1, src_sha256=pts.sha256)
            rows.append({"key": c["id"], "signer": c["signer"], "sign": c["sign"], "token": c["token"],
                         "repetition": c["repetition"], "fps_file": fps, "frames_file": pts.n_frames,
                         "frames_25fps": n25, "src_sha256": pts.sha256})
            if (i + 1) % 250 == 0:
                print(f"  {i + 1} files", flush=True)
    info = w.close({"stage": "K", "kind": "PakSign points (Addendum 20.2), private", "source_dir": PAKSIGN_DIR,
                    "manifest_sha256": sha256_file(manifest), "n_signs": len(tokens), "tokens": tokens,
                    "steps": "b_packing.resample_raw_25 (missing rule, 25 fps, 49 points, x and y), whole clip",
                    "limit": limit})
    # read back: every clip through the model's own steps
    pack = PointsPack(out)
    mism = []
    for r in rows:
        feats = to_features(prepare(pack.raw(r["key"])).seq)
        r["frames_model_input"] = int(len(feats))
        if len(feats) != r["frames_25fps"] or feats.shape[1:] != (191,) or not np.isfinite(feats).all():
            mism.append(r["key"])
    del pack
    if mism:
        print(f"TECHNICAL FAILURE: {len(mism)} clips do not read back as written: {mism[:5]}")
        return 3
    digest = sha256_file(out)
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    n25 = np.array([r["frames_25fps"] for r in rows])
    per_signer = {p: sum(1 for r in rows if r["signer"] == p) for p in sorted({r["signer"] for r in rows})}
    per_sign = {str(s): sum(1 for r in rows if r["sign"] == s) for s in sorted({r["sign"] for r in rows})}
    per_range = {f"signs {a}-{b}": sum(1 for r in rows if a <= r["sign"] <= b) for a, b in SIGN_RANGES}
    short = [r["key"] for r in rows if r["frames_25fps"] < SHORT]
    man = {"pack": out.name, "pack_sha256": digest, "pack_bytes": out.stat().st_size, "n_clips": info["n_clips"],
           "n_frames_25fps": info["n_frames"], "tokens": tokens,
           "splits": {"file": SPLITS, "sha256": sha256_file(splits) if splits.exists() else None},
           "per_signer": per_signer, "per_sign_range": per_range, "per_sign": per_sign,
           "per_sign_min_max": [min(per_sign.values()), max(per_sign.values())],
           "frames_25fps": {"min": int(n25.min()), "median": float(np.median(n25)), "max": int(n25.max()),
                            "mean": round(float(n25.mean()), 2)},
           f"clips_under_{SHORT}_frames_25fps": short, "clips": rows}
    mpath = out.with_name(out.stem + "_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(man, indent=1) + "\n")
    print(f"packed {info['n_clips']} clips, {info['n_frames']} frames at 25 fps, {out.stat().st_size / 1e6:.2f} MB; "
          f"sha256 {digest}")
    print(f"  per signer {per_signer}; {per_range}; per sign {man['per_sign_min_max'][0]} to "
          f"{man['per_sign_min_max'][1]}; frames at 25 fps {man['frames_25fps']}; under {SHORT} frames: {len(short)}")
    print(f"  manifest {mpath}")
    return 0


def do_code(out: Path) -> int:
    files = [ROOT / "rumooz_ml" / "psl_sent" / f"{m}.py" for m in PSL_MODULES] + [ROOT / p for p in CODE_FILES]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        print(f"REFUSED: code files missing: {missing}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            zi = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, p.read_bytes())
    tmp.replace(out)
    print(f"code archive {out}: {len(files)} files, {out.stat().st_size / 1e3:.0f} kB, sha256 {sha256_file(out)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / PAKSIGN_DIR))
    ap.add_argument("--splits", default=str(ROOT / SPLITS))
    ap.add_argument("--out", default=str(ROOT / PACK))
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (a check; never for the real pack)")
    ap.add_argument("--no-pack", action="store_true", help="splits (and --code-archive) only")
    ap.add_argument("--code-archive", action="store_true")
    a = ap.parse_args(argv)
    src = Path(a.src)
    manifest = src / "manifest.csv"
    rc = do_splits(manifest, Path(a.splits))
    if rc:
        return rc
    if not a.no_pack:
        rc = do_pack(src, manifest, Path(a.out), Path(a.splits), a.limit)
        if rc:
            return rc
    if a.code_archive:
        rc = do_code(ROOT / CODE_ARCHIVE)
    return rc


if __name__ == "__main__":
    sys.exit(main())
