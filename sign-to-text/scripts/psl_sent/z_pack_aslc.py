r"""Stage Z (PSL_SENTENCE_PLAN.md, Addendum 63): the outputs file and the ASL Citizen pack.

    python -I scripts/psl_sent/z_pack_aslc.py --batches <dir> [<dir> ...] --splits <dir with train/val/test.csv> \
        --out <dir>/psl_sent_z_aslc_v1.npz --outputs <dir>/z_outputs.json

1. Outputs: z_data.make_outputs_config (the three split files + configs/psl_sent/p_outputs.json) -> --outputs. If
   the file exists it is NOT rewritten: it is made again in memory and must be identical (else exit 2).
2. Pack: every clip of the batch files written by scripts/psl_sent/aslc_extract_driver.py (aslc_s<k>of<n>_b<j>.npz:
   75 body and hand points, x and y, float16, NaN = missing; pose visibility; time stamps), brought to the pack
   format through the same steps as every clip of this model (b_packing.resample_raw_25: the missing rule, 25 a
   second, the 49 points; StreamingPackWriter). WHOLE clip (sign_start 0, sign_end last frame, segment_ok 0).
   Columns: key aslc/<participant>/<video name>, signer = participant, gloss = lemma = aslc:<Gloss>, source
   'aslc', group aslc:<Gloss>, flags 'whole_clip;official_train|val|test'.
   A video of the split files without points (extraction failed) is listed in the manifest and left out; a video
   in two batch files, or one that is in no split file, stops the run (exit 2).
3. Every clip is read back through pack.PointsPack -> pack.prepare -> features.to_features (--verify N: only
   every N-th clip).
ASL Citizen: Microsoft Research licence, research use only, no sharing. Nothing written here goes into git.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_data import sha256_file  # noqa: E402
from rumooz_ml.psl_sent.b_packing import StreamingPackWriter, resample_raw_25  # noqa: E402
from rumooz_ml.psl_sent.features import to_features  # noqa: E402
from rumooz_ml.psl_sent.p_data import hand_frames  # noqa: E402
from rumooz_ml.psl_sent.pack import PointsPack, prepare  # noqa: E402
from rumooz_ml.psl_sent.z_data import (FLAG, FLAG_WHOLE, N_VIDEOS, SPLITS, SRC_ASLC, aslc_key, aslc_token,  # noqa: E402
                                       check_splits, make_outputs_config, read_splits)

SHORT = 6


def outputs_text(d: dict) -> str:
    return json.dumps(d, indent=1, ensure_ascii=False) + "\n"


def do_outputs(split_dir: Path, p_outputs: Path, out: Path) -> dict | None:
    d = make_outputs_config(split_dir, p_outputs)
    text = outputs_text(d)
    if out.exists():
        if out.read_text(encoding="utf-8") != text:
            print(f"REFUSED: {out} exists and differs from the outputs made again now; it is not rewritten")
            return None
        print(f"outputs: {out} exists and is identical to the outputs made again now")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"outputs written: {out}")
    print(f"  {d['n_aslc']} ASL Citizen signs + {d['n_p']} stage-P outputs; clips {d['clips']}; signers "
          f"{ {s: len(v) for s, v in d['signers'].items()} }; clips per sign {d['clips_per_sign']}; "
          f"sha256 {sha256_file(out)}")
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", required=True, help="folders searched for aslc_s*of*_b*.npz")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--p-outputs", default=str(ROOT / "configs/psl_sent/p_outputs.json"))
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-partial", action="store_true",
                    help="REHEARSAL ONLY: accept that most videos have no points yet")
    ap.add_argument("--verify", type=int, default=1, help="read back every N-th clip (1 = all)")
    a = ap.parse_args(argv)
    t0 = time.time()
    rows = read_splits(a.splits)
    bad = check_splits(rows)
    if bad:
        print("REFUSED: the split files: " + "; ".join(bad))
        return 2
    if do_outputs(Path(a.splits), Path(a.p_outputs), Path(a.outputs)) is None:
        return 2
    by_video = {r["video"]: r for r in rows}
    files = sorted({p for d in a.batches for p in Path(d).rglob("aslc_s*of*_b*.npz")}, key=lambda p: p.name)
    if not files:
        print("REFUSED: no batch files found")
        return 2
    out = Path(a.out)
    w = StreamingPackWriter(out, out.with_name(out.stem + "_work"))
    man_rows, seen, short = [], set(), []
    for fi, fp in enumerate(files):
        with np.load(fp, allow_pickle=False) as z:
            names = [str(x) for x in z["name"]]
            off = z["offsets"]
            xy_all = np.asarray(z["xy"], dtype=np.float32)
            vis_all = np.asarray(z["vis"], dtype=np.float32)
            t_all = np.asarray(z["t_ms"], dtype=np.float64)
            fps, wd, ht = z["fps"], z["width"], z["height"]
        for i, name in enumerate(names):
            r = by_video.get(name)
            if r is None:
                print(f"REFUSED: {name} ({fp.name}) is in no split file")
                return 2
            if name in seen:
                print(f"REFUSED: {name} is in two batch files (second: {fp.name})")
                return 2
            seen.add(name)
            s, e = int(off[i]), int(off[i + 1])
            if e - s < 2:
                short.append(name)
                continue
            xy25, vis25, t25, _ = resample_raw_25(xy_all[s:e], vis_all[s:e], t_all[s:e], float(fps[i]))
            n25 = len(xy25)
            key = aslc_key(r["participant"], name)
            token = aslc_token(r["gloss"])
            w.add(xy25, vis25, t25, key=key, signer=r["participant"], gloss=token,
                  src_path=f"ASL_Citizen/videos/{name}", fps=25.0, width=int(wd[i]), height=int(ht[i]), sign_start=0,
                  sign_end=max(0, n25 - 1), segment_ok=False, source=SRC_ASLC, label=r["gloss"], lemma=token,
                  group=f"{SRC_ASLC}:{r['gloss']}", repetition=0, flags=f"{FLAG_WHOLE};{FLAG[r['split']]}",
                  file_start=0, file_end=e - s - 1, src_sha256="")
            lf, rf = hand_frames(xy25)
            man_rows.append({"key": key, "token": token, "split": r["split"], "signer": r["participant"],
                             "frames_file": e - s, "frames_25fps": int(n25), "left_hand_frames": lf,
                             "right_hand_frames": rf, "batch": fp.name})
        if (fi + 1) % 20 == 0:
            print(f"  {fi + 1} / {len(files)} batch files, {len(man_rows)} clips, {time.time() - t0:.0f} s", flush=True)
    missing = sorted(set(by_video) - seen)
    if missing and not a.allow_partial and len(missing) > 0.02 * N_VIDEOS:
        print(f"REFUSED: {len(missing)} of {N_VIDEOS} videos have no points (more than 2 %); e.g. {missing[:3]}")
        return 2
    info = w.close({"stage": "Z", "kind": "ASL Citizen points, the team's common extractor (Addenda 62, 63)",
                    "licence": "Microsoft Research licence terms: research use only, no sharing",
                    "outputs_sha256": sha256_file(Path(a.outputs)), "batch_files": len(files),
                    "steps": "b_packing.resample_raw_25 (missing rule, 25 fps, 49 points, x and y), whole clip",
                    "videos_without_points": len(missing), "clips_under_2_frames": len(short)})
    pack = PointsPack(out)
    mism = []
    for m in man_rows[::max(1, a.verify)]:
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
    tot = int(n25.sum())
    per_sign: dict[str, int] = {}
    for m in man_rows:
        if m["split"] != "test":
            per_sign[m["token"]] = per_sign.get(m["token"], 0) + 1
    ps = np.array(list(per_sign.values()))
    man = {"pack": out.name, "pack_sha256": digest, "pack_bytes": out.stat().st_size, "n_clips": info["n_clips"],
           "n_frames_25fps": info["n_frames"], "n_signs": len({m["token"] for m in man_rows}),
           "clips": {s: sum(m["split"] == s for m in man_rows) for s in SPLITS},
           "signers": {s: len({m["signer"] for m in man_rows if m["split"] == s}) for s in SPLITS},
           "videos_without_points": missing, "clips_under_2_frames": short,
           "training_clips_per_sign": {"signs": int(len(ps)), "min": int(ps.min()), "median": float(np.median(ps)),
                                       "max": int(ps.max())},
           "frames_25fps": {"min": int(n25.min()), "median": float(np.median(n25)), "max": int(n25.max()),
                            "mean": round(float(n25.mean()), 2)},
           "share_frames_left_hand_found": round(sum(m["left_hand_frames"] for m in man_rows) / tot, 4),
           "share_frames_right_hand_found": round(sum(m["right_hand_frames"] for m in man_rows) / tot, 4),
           f"clips_under_{SHORT}_frames_25fps": [m["key"] for m in man_rows if m["frames_25fps"] < SHORT],
           "clips_without_any_hand_frame": sum(m["left_hand_frames"] + m["right_hand_frames"] == 0 for m in man_rows),
           "verified_every": a.verify, "rows": man_rows}
    mpath = out.with_name(out.stem + "_manifest.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(man, ensure_ascii=False) + "\n")
    print(f"packed {man['n_clips']} clips of {man['n_signs']} signs, {man['n_frames_25fps']} frames at 25 fps, "
          f"{out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s; sha256 {digest}")
    print(f"  clips {man['clips']}; signers {man['signers']}; without points {len(missing)}; training clips per sign "
          f"{man['training_clips_per_sign']}; frames {man['frames_25fps']}; left hand {man['share_frames_left_hand_found']:.3f}"
          f", right hand {man['share_frames_right_hand_found']:.3f}; no hand at all: {man['clips_without_any_hand_frame']} "
          f"clips; under {SHORT} frames: {len(man[f'clips_under_{SHORT}_frames_25fps'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
