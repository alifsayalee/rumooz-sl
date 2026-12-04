r"""Stage P (PSL_SENTENCE_PLAN.md, Addendum 23): the frozen outputs file, the INCLUDE pack and the stage-P code
archive. Runs on the laptop. Nothing of stages A to K or S is touched.

    .venv\Scripts\python -I scripts\psl_sent\p_pack_include.py                  outputs file (if missing) + pack
    .venv\Scripts\python -I scripts\psl_sent\p_pack_include.py --code-archive   also kaggle_upload\psl_sent_p\psl_sent_p_code.bin

1. Outputs: p_data.make_outputs_config (GISLR train.csv of the local mirror metadata + the INCLUDE split files) ->
   configs/psl_sent/p_outputs.json: the 512 outputs in their fixed order, the GISLR clips per participant and the
   3 held-out participants. If the file exists it is NOT rewritten: it is made again in memory and must be
   identical (else exit 2).
2. Pack: every row of train_include.csv and test_include.csv except the 8 'Second (Number)' rows (no pose file),
   read with p_data.include_points (dataset.load_openhands_pickle, the safe loader; x / 1080, y / 1920, 0 = missing)
   and brought to the pack format through the same steps as every clip of this model (b_packing.resample_raw_25:
   the missing rule, 25 a second (a no-op at INCLUDE's 25), the 49 points, x and y, float16; StreamingPackWriter).
   WHOLE clip (sign_start 0, sign_end last frame, segment_ok 0), fps 25, width 1920, height 1080, no visibility.
   Columns: key include/<category folder>/<sign folder>/<video>, signer 'include' (INCLUDE has no signer ids),
   gloss = lemma = the output token isl:<name>, source 'include', group include:<name>, flags
   'whole_clip;official_train' or 'whole_clip;official_test', src_path relative to the repository, src_sha256 of
   the pickle. Written: kaggle_upload/psl_sent_p/psl_sent_p_include_v1.npz, <name>_manifest.json and
   <name>.npz.sha256. Every clip is read back through pack.PointsPack -> pack.prepare -> features.to_features.
3. --code-archive: a zip named .bin (Kaggle unpacks .zip files) with the stage-P files and the few modules the
   GISLR preparation kernel needs (the GPU driver takes everything else from the stage-B/D code archive).
CC BY 4.0 data; kept local / private anyway.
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
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.p_data import (FLAG_TEST, FLAG_TRAIN, FLAG_WHOLE, GISLR_TRAIN_CSV_LOCAL, INCLUDE_DIR,  # noqa: E402
                                       INCLUDE_FPS, INCLUDE_FRAME, INCLUDE_PACK, OUTPUTS, SRC_ISL, check_outputs,
                                       hand_frames, include_key, include_points, isl_token, make_outputs_config,
                                       outputs_text, read_include_split, sha256_bytes)
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402

CODE_ARCHIVE = "kaggle_upload/psl_sent_p/psl_sent_p_code.bin"
P_FILES = ["rumooz_ml/psl_sent/p_data.py", "scripts/psl_sent/p_pack_include.py", "scripts/psl_sent/p_pack_gislr.py",
           "scripts/psl_sent/p_kaggle_prep_driver.py", "scripts/psl_sent/p_train_run.py",
           "scripts/psl_sent/p_kaggle_driver.py", "scripts/psl_sent/p_score_runs.py", OUTPUTS]
# what the GISLR preparation kernel imports besides the p_ files (the GPU session takes them from the B/D archive)
PREP_SUPPORT = ["rumooz_ml/__init__.py", "rumooz_ml/asl_data.py", "rumooz_ml/landmarks.py", "rumooz_ml/dataset.py",
                "rumooz_ml/psl_sent/__init__.py", "rumooz_ml/psl_sent/schema.py", "rumooz_ml/psl_sent/b_labels.py",
                "rumooz_ml/psl_sent/b_data.py", "rumooz_ml/psl_sent/features.py", "rumooz_ml/psl_sent/pack.py",
                "rumooz_ml/psl_sent/b_packing.py"]
SHORT = 6


def do_outputs(train_csv: Path, include_dir: Path, out: Path) -> int:
    d = make_outputs_config(train_csv, include_dir)
    bad = check_outputs(d["tokens"])
    if bad:
        print("REFUSED: the outputs break the rules: " + "; ".join(bad))
        return 2
    text = outputs_text(d)
    if out.exists():
        if out.read_text(encoding="utf-8") != text:
            print(f"REFUSED: {out} exists and differs from the outputs made again now; it is frozen, not rewritten")
            return 2
        print(f"outputs: {out} exists and is identical to the outputs made again now")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"outputs written: {out}")
    print(f"  {d['n_outputs']} outputs ({d['n_asl']} asl, {d['n_isl']} isl); GISLR held out: "
          f"{d['gislr_held_out_participants']} ({d['gislr_held_out_clips']} clips); INCLUDE test list "
          f"{d['include_test_clips']} of {d['include_clips']} clips; sha256 {sha256_file(out)}")
    return 0


def do_pack(include_dir: Path, out: Path, outputs: Path, limit: int) -> int:
    rows, skipped = read_include_split(include_dir)
    tokens = json.loads(outputs.read_text(encoding="utf-8"))["tokens"]
    tok = set(tokens)
    missing = [r["file_path"] for r in rows if not r["pkl"].exists()]
    if missing and not limit:
        print(f"REFUSED: {len(missing)} pose files missing, e.g. {missing[:3]}")
        return 2
    names = {}
    for r in rows:                                    # one name per folder and one folder per name
        if names.setdefault(r["name"], r["folder"]) != r["folder"]:
            print(f"REFUSED: two folders give the name {r['name']!r}: {names[r['name']]!r}, {r['folder']!r}")
            return 2
    outside = sorted({isl_token(r["name"]) for r in rows} - tok)
    if outside:
        print(f"REFUSED: signs outside {outputs.name}: {outside[:5]}")
        return 2
    if limit:
        rows = rows[:limit // 2] + [r for r in rows if r["split"] == 1][:limit - limit // 2]
    keys = [include_key(r["file_path"]) for r in rows]
    if len(set(keys)) != len(keys):
        print("REFUSED: two rows give the same clip key")
        return 2
    w = StreamingPackWriter(out, out.with_name(out.stem + "_work"))
    man_rows = []
    for i, (r, key) in enumerate(zip(rows, keys)):
        raw = r["pkl"].read_bytes()
        xy = include_points(r["pkl"])
        xy25, _, t25, _ = resample_raw_25(xy, None, None, INCLUDE_FPS)
        n25 = len(xy25)
        token = isl_token(r["name"])
        flag = FLAG_TEST if r["split"] == 1 else FLAG_TRAIN
        w.add(xy25, None, t25, key=key, signer=SRC_ISL, gloss=token,
              src_path=f"{INCLUDE_DIR}/Pose_Signs/{Path(r['file_path']).with_suffix('.pkl').as_posix()}",
              fps=25.0, width=INCLUDE_FRAME[0], height=INCLUDE_FRAME[1], sign_start=0, sign_end=max(0, n25 - 1),
              segment_ok=False, source=SRC_ISL, label="", lemma=token, group=f"{SRC_ISL}:{r['name']}", repetition=0,
              flags=f"{FLAG_WHOLE};{flag}", file_start=0, file_end=len(xy) - 1, src_sha256=sha256_bytes(raw))
        lf, rf = hand_frames(xy25)
        man_rows.append({"key": key, "token": token, "word": r["word"], "split": flag, "frames_file": int(len(xy)),
                         "frames_25fps": int(n25), "left_hand_frames": lf, "right_hand_frames": rf,
                         "src_sha256": sha256_bytes(raw)})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1} / {len(rows)} clips", flush=True)
    info = w.close({"stage": "P", "kind": "INCLUDE (ISL) points, OpenHands pose pickles (Addendum 23)",
                    "source_dir": INCLUDE_DIR, "outputs_sha256": sha256_file(outputs),
                    "tokens": sorted({m["token"] for m in man_rows}),
                    "coordinates": "pickle x / 1080, y / 1920 (image-normalised), 0 = missing; frame 1920 x 1080",
                    "steps": "b_packing.resample_raw_25 (missing rule, 25 fps, 49 points, x and y), whole clip",
                    "limit": limit})
    pack = PointsPack(out)
    mism = []
    for m in man_rows:
        feats = to_features(prepare(pack.raw(m["key"])).seq)
        if len(feats) != m["frames_25fps"] or feats.shape[1:] != (191,) or not np.isfinite(feats).all():
            mism.append(m["key"])
    del pack
    if mism:
        print(f"TECHNICAL FAILURE: {len(mism)} clips do not read back as written: {mism[:5]}")
        return 3
    digest = sha256_file(out)
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    n25 = np.array([m["frames_25fps"] for m in man_rows])
    per_sign = {}
    for m in man_rows:
        per_sign[m["token"]] = per_sign.get(m["token"], 0) + 1
    ps = np.array(list(per_sign.values()))
    tot = int(n25.sum())
    lf = sum(m["left_hand_frames"] for m in man_rows)
    rf = sum(m["right_hand_frames"] for m in man_rows)
    man = {"pack": out.name, "pack_sha256": digest, "pack_bytes": out.stat().st_size, "n_clips": info["n_clips"],
           "n_signs": len(per_sign), "n_frames_25fps": info["n_frames"],
           "official_split": {"train": sum(m["split"] == FLAG_TRAIN for m in man_rows),
                              "test": sum(m["split"] == FLAG_TEST for m in man_rows)},
           "skipped_rows": skipped, "outputs": {"file": OUTPUTS, "sha256": sha256_file(outputs)},
           "clips_per_sign": {"min": int(ps.min()), "median": float(np.median(ps)), "max": int(ps.max())},
           "frames_25fps": {"min": int(n25.min()), "median": float(np.median(n25)), "max": int(n25.max()),
                            "mean": round(float(n25.mean()), 2)},
           "share_frames_left_hand_found": round(lf / tot, 4), "share_frames_right_hand_found": round(rf / tot, 4),
           f"clips_under_{SHORT}_frames_25fps": [m["key"] for m in man_rows if m["frames_25fps"] < SHORT],
           "per_sign": dict(sorted(per_sign.items())), "clips": man_rows}
    mpath = out.with_name(out.stem + "_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    print(f"packed {man['n_clips']} clips of {man['n_signs']} signs, {man['n_frames_25fps']} frames at 25 fps, "
          f"{out.stat().st_size / 1e6:.2f} MB; sha256 {digest}")
    print(f"  official split {man['official_split']}; clips per sign {man['clips_per_sign']}; frames "
          f"{man['frames_25fps']}; frames with the left hand {man['share_frames_left_hand_found']:.3f}, right hand "
          f"{man['share_frames_right_hand_found']:.3f}; under {SHORT} frames: "
          f"{len(man[f'clips_under_{SHORT}_frames_25fps'])}")
    print(f"  manifest {mpath}")
    return 0


def do_code(out: Path) -> int:
    files = [ROOT / p for p in P_FILES + PREP_SUPPORT]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        print(f"REFUSED: code files missing: {missing}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zi = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, p.read_bytes())
    tmp.replace(out)
    print(f"code archive {out}: {len(files)} files, {out.stat().st_size / 1e3:.0f} kB, sha256 {sha256_file(out)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-dir", default=str(ROOT / INCLUDE_DIR))
    ap.add_argument("--gislr-train-csv", default=str(ROOT / GISLR_TRAIN_CSV_LOCAL))
    ap.add_argument("--outputs", default=str(ROOT / OUTPUTS))
    ap.add_argument("--out", default=str(ROOT / INCLUDE_PACK))
    ap.add_argument("--limit", type=int, default=0, help="only N clips (half train, half test; a check, never the pack)")
    ap.add_argument("--no-pack", action="store_true")
    ap.add_argument("--code-archive", action="store_true")
    a = ap.parse_args(argv)
    rc = do_outputs(Path(a.gislr_train_csv), Path(a.include_dir), Path(a.outputs))
    if rc:
        return rc
    if not a.no_pack:
        rc = do_pack(Path(a.include_dir), Path(a.out), Path(a.outputs), a.limit)
        if rc:
            return rc
    if a.code_archive:
        rc = do_code(ROOT / CODE_ARCHIVE)
    return rc


if __name__ == "__main__":
    sys.exit(main())
