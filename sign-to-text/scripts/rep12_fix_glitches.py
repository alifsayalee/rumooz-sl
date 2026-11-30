r"""Pose-glitch repair of one HFAD replication signer (plan docs/ml/HFAD_REP12_PLAN.md v3.1 §9a, decision D13; N9 of
§9). Points only: no model, no score.

    .venv\Scripts\python -I scripts\rep12_fix_glitches.py --signer person255 --angle front [--force]
    .venv\Scripts\python -I scripts\rep12_fix_glitches.py --signer person205 --angle front [--force]

The rule (§9a v3.1, word for word in code):
- Glitch frame: a frame that has a pose (both shoulders found) and whose shoulder width (pose points 11 and 12 in
  pixels: x * width, y * height) is under 0.5 of the median shoulder width over the frames of that file that have a
  pose. Frames with no pose are never glitch frames.
- Swapped frame: a frame that has a pose whose side, the sign of (x of pose 11) - (x of pose 12) in pixels, is not the
  file's usual side (the side most pose frames of the file have; a tie counts as +1, "left shoulder on the picture's
  right"). Same definition as scripts/analysis/rep12_swap_check.masks.
- Bad frame: a glitch frame or a swapped frame. Run: consecutive bad frames. The frame just before a run and the frame
  just after it are its neighbours (never bad: a pose frame there has the usual side and a normal width; it can also be
  a frame with no pose).
- A run of at most 15 frames is repaired: each of the 75 body and hand points (pose 33, left hand 21, right hand 21;
  every stored channel x, y, z) of each frame of the run is replaced. Where the value exists in both neighbours: the
  straight line in time (by frame number) between them. Where it is missing in one or both: the value of the nearer
  neighbour, which may be "missing" (a tie takes the later neighbour). This is rumooz_ml.dataset.resample_time's rule.
- A run that touches the first or the last frame of the file has one neighbour: all 75 points are copied from it.
- A run longer than 15 frames is not repaired: it stays as downloaded and is counted (N9).
- After the repair, bad frames are counted again in the repaired copy (same definitions) and any left are listed by
  file. N9 counts bad frames before the repair.
- Not changed: the face points (75..542), t_ms, vis, meta, and every frame that is not in a repaired run.

Output (copies, never the originals):
  data/landmarks/hfad_rep_fixed/<person>_<angle>/   same file names. A file with no repaired run is copied byte for
      byte; a file with a repaired run is rewritten (same keys in the same order, same dtypes, np.savez_compressed).
      manifest.csv is copied byte for byte (so rep12_common.is_converted works with root=...hfad_rep_fixed).
      glitch_manifest.csv: per file frames, usual side, glitch / swapped / bad frames, bad runs, repaired runs and
      frames, long runs and their frames, longest run, glitch / swapped / bad frames left after the repair, SHA-256
      before and after.
  results/analysis_hfad_rep12/<person>_<angle>/glitch_fix_summary.json: totals, the files with bad frames left, and
      the N9 numbers on our 100 words (configs/test_pairs_100.csv, hfad_gloss): clips that keep a bad run too long to
      repair, share of bad frames, and pass / fail against the N9 limits (more than 5 such clips, or more than 5% bad
      frames, = FAIL).
data/landmarks/hfad_rep/ is never written (the script refuses an output folder there).
For person205 the plan says every file must come out byte-identical (0 bad frames): the script stops if not.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rep12_common as rc  # noqa: E402

FIXED_ROOT = rc.LANDMARKS / "hfad_rep_fixed"
L_SH, R_SH = 11, 12            # pose shoulders
N_BODY = 75                     # pose 33 + left hand 21 + right hand 21 (the face starts at 75)
GLITCH_RATIO = 0.5
MAX_RUN = 15                    # §9a: 0.5 s at 30 fps
N9_MAX_LONG_CLIPS = 5           # N9: more than 5 clips with a long run fails
N9_MAX_SHARE = 0.05             # N9: more than 5% bad frames fails
MANIFEST_FIELDS = ["file", "frames", "frames_with_pose", "median_shoulder_width_px", "usual_side", "glitch_frames",
                   "swapped_frames", "bad_frames", "bad_runs", "repaired_runs", "repaired_frames", "long_runs",
                   "long_run_frames", "longest_run", "glitch_frames_after", "swapped_frames_after", "bad_frames_after",
                   "action", "sha256_before", "sha256_after"]


# ------------------------------------------------------------------------------------------------ the rule

def glitch_mask(lm: np.ndarray, width: float, height: float) -> tuple[np.ndarray, float]:
    """-> (bool mask of glitch frames, median shoulder width in pixels). Same definition and arithmetic as
    scripts/analysis/rep12_glitch_sets.glitch_mask (float64). Frames with no pose are not glitches."""
    lm = np.asarray(lm, dtype=np.float64)
    sh = lm[:, [L_SH, R_SH], :2] * np.array([float(width), float(height)])
    sw = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1)
    if not np.isfinite(sw).any():
        return np.zeros(len(lm), bool), float("nan")
    med = float(np.nanmedian(sw))
    with np.errstate(invalid="ignore"):
        return np.isfinite(sw) & (sw < GLITCH_RATIO * med), med


def swap_mask(lm: np.ndarray, width: float) -> tuple[np.ndarray, float]:
    """-> (bool mask of swapped frames, usual side +1 / -1). Same definition and arithmetic as
    scripts/analysis/rep12_swap_check.masks: side = sign(x11 - x12) in pixels; usual = the side of most pose frames
    (a tie counts as +1); swapped = a pose frame with the other side."""
    lm = np.asarray(lm, dtype=np.float64)
    x11, x12 = lm[:, L_SH, 0] * float(width), lm[:, R_SH, 0] * float(width)
    has = np.isfinite(x11) & np.isfinite(x12)
    with np.errstate(invalid="ignore"):
        side = np.sign(x11 - x12)
    usual = 1.0 if (side[has] > 0).sum() >= (side[has] < 0).sum() else -1.0
    return has & (side == -usual), usual


def bad_masks(lm: np.ndarray, width: float, height: float) -> dict:
    """{"glitch", "swapped", "bad"} masks, "median" shoulder width (px) and "usual" side of one file."""
    g, med = glitch_mask(lm, width, height)
    s, usual = swap_mask(lm, width)
    return {"glitch": g, "swapped": s, "bad": g | s, "median": med, "usual": usual}


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True as (first, last) frame index."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    parts = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [(int(p[0]), int(p[-1])) for p in parts]


def repair(lm: np.ndarray, mask: np.ndarray, max_run: int = MAX_RUN) -> tuple[np.ndarray, dict]:
    """Repair the runs of `mask` (bad frames) in a copy of lm (T, 543, C) by the §9a rule. Only points 0..74 of frames
    inside a repaired run change. The arithmetic is float64; the result has lm's dtype. -> (new lm, counts)."""
    T = len(lm)
    out = np.array(lm, copy=True)
    src = np.asarray(lm, dtype=np.float64)
    info = {"runs": 0, "repaired_runs": 0, "repaired_frames": 0, "long_runs": 0, "long_run_frames": 0,
            "longest_run": 0, "repaired": []}
    for a, b in runs(mask):
        n = b - a + 1
        info["runs"] += 1
        info["longest_run"] = max(info["longest_run"], n)
        if n > max_run:
            info["long_runs"] += 1
            info["long_run_frames"] += n
            continue
        if a == 0 and b == T - 1:
            raise ValueError("a bad run covers the whole file: no neighbour to repair from")
        if a == 0:                                     # touches the first frame: copy the frame after
            out[a:b + 1, :N_BODY] = src[b + 1, :N_BODY].astype(out.dtype)
        elif b == T - 1:                               # touches the last frame: copy the frame before
            out[a:b + 1, :N_BODY] = src[a - 1, :N_BODY].astype(out.dtype)
        else:
            A, B = src[a - 1, :N_BODY], src[b + 1, :N_BODY]
            for t in range(a, b + 1):
                w = (t - (a - 1)) / ((b + 1) - (a - 1))
                lin = A * (1 - w) + B * w
                near = A if w < 0.5 else B             # a tie (w = 0.5) takes the later neighbour
                out[t, :N_BODY] = np.where(np.isnan(lin), near, lin).astype(out.dtype)
        info["repaired_runs"] += 1
        info["repaired_frames"] += n
        info["repaired"].append((a, b))
    return out, info


# ------------------------------------------------------------------------------------------------ files

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_arrays(path: Path) -> dict:
    """Every array of the npz, in the file's own key order, as stored (no dtype change)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def geometry(arrays: dict, path: Path) -> tuple[float, float]:
    meta = json.loads(str(arrays["meta"])) if "meta" in arrays else {}
    w, h = meta.get("width"), meta.get("height")
    if not w or not h:
        raise SystemExit(f"{path.name}: meta has no width / height (the rule works in pixels)")
    return float(w), float(h)


def write_npz(path: Path, arrays: dict) -> None:
    """np.savez_compressed to <path>.tmp, then replace (as rumooz_ml.landmarks_io.atomic_savez)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal shape, dtype and bytes (NaN == NaN)."""
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def fix_file(src: Path, dst: Path, max_run: int = MAX_RUN) -> dict:
    """Repair one file into dst; check what must not change. -> one glitch_manifest row."""
    arrays = read_arrays(src)
    lm = arrays["lm"]
    w, h = geometry(arrays, src)
    m = bad_masks(lm, w, h)
    new, info = repair(lm, m["bad"], max_run)
    before = sha256(src)
    if info["repaired_runs"] == 0:
        shutil.copyfile(src, dst)
        action = "copied"
        after = sha256(dst)
        if after != before:
            raise SystemExit(f"{dst}: the byte copy differs from the original")
        new = lm
    else:
        out = dict(arrays)
        out["lm"] = new
        write_npz(dst, out)
        action = "rewritten"
        back = read_arrays(dst)
        if list(back) != list(arrays):
            raise SystemExit(f"{dst}: keys {list(back)} != {list(arrays)}")
        for k in arrays:
            if k != "lm" and not same_bits(back[k], arrays[k]):
                raise SystemExit(f"{dst}: array {k} changed")
        if not same_bits(back["lm"], new):
            raise SystemExit(f"{dst}: lm read back differs from what was written")
        keep = np.ones(len(lm), bool)
        for a, b in info["repaired"]:
            keep[a:b + 1] = False
        if not same_bits(back["lm"][:, N_BODY:], lm[:, N_BODY:]) or not same_bits(back["lm"][keep], lm[keep]):
            raise SystemExit(f"{dst}: the face, or a frame outside a repaired run, changed")
        after = sha256(dst)
    m2 = bad_masks(new, w, h)                          # the re-count on the repaired copy
    return {"file": src.name, "frames": int(len(lm)), "frames_with_pose": int(np.isfinite(
                np.asarray(lm[:, [L_SH, R_SH], :2], np.float64)).all(axis=(1, 2)).sum()),
            "median_shoulder_width_px": round(m["median"], 3) if np.isfinite(m["median"]) else "",
            "usual_side": int(m["usual"]), "glitch_frames": int(m["glitch"].sum()),
            "swapped_frames": int(m["swapped"].sum()), "bad_frames": int(m["bad"].sum()), "bad_runs": info["runs"],
            "repaired_runs": info["repaired_runs"], "repaired_frames": info["repaired_frames"],
            "long_runs": info["long_runs"], "long_run_frames": info["long_run_frames"],
            "longest_run": info["longest_run"], "glitch_frames_after": int(m2["glitch"].sum()),
            "swapped_frames_after": int(m2["swapped"].sum()), "bad_frames_after": int(m2["bad"].sum()),
            "action": action, "sha256_before": before, "sha256_after": after}


def check_out_root(out_root: Path, src_root: Path) -> None:
    """Refuse to write into (or under) the converted originals, or into a frozen person205 folder."""
    o, s = Path(out_root).resolve(), Path(src_root).resolve()
    for base in {s, rc.REP_ROOT.resolve()}:
        if o == base or base in o.parents:
            raise SystemExit(f"refusing to write under {base}: the originals are never written (§9a)")
    rc.assert_writable(o)


def n9(rows: list[dict], our_files: set[str]) -> dict:
    """N9 on our 100 words: clips that keep a bad run too long to repair, and the share of bad frames (glitch or
    swapped), counted before the repair."""
    ours = [r for r in rows if r["file"] in our_files]
    frames = sum(r["frames"] for r in ours)
    bad = sum(r["bad_frames"] for r in ours)
    long_clips = [r["file"] for r in ours if r["long_runs"] > 0]
    share = bad / frames if frames else float("nan")
    ok = len(long_clips) <= N9_MAX_LONG_CLIPS and share <= N9_MAX_SHARE
    return {"clips": len(ours), "frames": frames, "glitch_frames": sum(r["glitch_frames"] for r in ours),
            "swapped_frames": sum(r["swapped_frames"] for r in ours), "bad_frames": bad,
            "bad_frame_share": round(share, 6), "clips_with_a_bad_frame": sum(r["bad_frames"] > 0 for r in ours),
            "clips_with_a_long_unrepaired_run": len(long_clips), "long_run_clips": long_clips,
            "bad_frames_left_after_repair": sum(r["bad_frames_after"] for r in ours),
            "limits": {"max_clips_with_a_long_run": N9_MAX_LONG_CLIPS, "max_bad_frame_share": N9_MAX_SHARE},
            "verdict": "PASS" if ok else "FAIL"}


def totals(rows: list[dict]) -> dict:
    frames = sum(r["frames"] for r in rows)
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    return {"files": len(rows), "frames": frames, "glitch_frames": s("glitch_frames"),
            "swapped_frames": s("swapped_frames"),
            "swapped_not_glitch_frames": s("bad_frames") - s("glitch_frames"), "bad_frames": s("bad_frames"),
            "bad_frame_share": round(s("bad_frames") / frames, 6) if frames else None,
            "files_with_a_bad_frame": sum(r["bad_frames"] > 0 for r in rows),
            "files_with_usual_side_minus": sum(r["usual_side"] < 0 for r in rows),
            "bad_runs": s("bad_runs"), "repaired_runs": s("repaired_runs"), "repaired_frames": s("repaired_frames"),
            "long_runs": s("long_runs"), "long_run_frames": s("long_run_frames"),
            "longest_run": max([r["longest_run"] for r in rows] or [0]),
            "files_rewritten": sum(r["action"] == "rewritten" for r in rows),
            "files_copied_byte_identical": sum(r["action"] == "copied" for r in rows),
            "glitch_frames_left_after_repair": s("glitch_frames_after"),
            "swapped_frames_left_after_repair": s("swapped_frames_after"),
            "bad_frames_left_after_repair": s("bad_frames_after"),
            "files_with_bad_frames_left": {r["file"]: {"glitch": r["glitch_frames_after"],
                                                       "swapped": r["swapped_frames_after"],
                                                       "in_long_runs": r["long_run_frames"]}
                                           for r in rows if r["bad_frames_after"]}}


def fix_signer(person: str, angle: str, src_root: Path = rc.REP_ROOT, out_root: Path = FIXED_ROOT,
               force: bool = False, max_run: int = MAX_RUN, log_every: int = 100) -> tuple[list[dict], dict]:
    src = rc.signer_dir(person, angle, src_root)
    dst = rc.signer_dir(person, angle, out_root)
    check_out_root(out_root, src_root)
    if not (src / "manifest.csv").is_file():
        raise SystemExit(f"{src}: no manifest.csv (not converted)")
    if (dst / "glitch_manifest.csv").exists() and not force:
        raise SystemExit(f"{dst} already holds a repair; pass --force to write it again")
    files = sorted(src.glob("*.npz"))
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, p in enumerate(files):
        rows.append(fix_file(p, dst / p.name, max_run))
        if log_every and (k + 1) % log_every == 0:
            print(f"{k + 1} / {len(files)} files", flush=True)
    shutil.copyfile(src / "manifest.csv", dst / "manifest.csv")
    with open(dst / "glitch_manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    return rows, totals(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True)
    ap.add_argument("--angle", default="front")
    ap.add_argument("--src-root", default=str(rc.REP_ROOT))
    ap.add_argument("--out-root", default=str(FIXED_ROOT))
    ap.add_argument("--force", action="store_true", help="write again over an earlier repair of this signer")
    a = ap.parse_args(argv)
    label = rc.tag(a.signer, a.angle)
    src_root, out_root = Path(a.src_root), Path(a.out_root)
    if not rc.is_converted(a.signer, a.angle, src_root):
        raise SystemExit(f"{label}: not converted (manifest.csv with {rc.EXPECTED_CLIPS} rows) under {src_root}")
    rows, tot = fix_signer(a.signer, a.angle, src_root, out_root, a.force)
    our = {f"pk-hfad-1_{r['hfad_gloss']}.npz" for r in rc.pairs()}
    missing = sorted(our - {r["file"] for r in rows})
    if missing:
        raise SystemExit(f"{len(missing)} of our 100 words have no file: {missing[:5]}")
    summ = {"signer": label, "plan": "HFAD_REP12_PLAN.md v3.1 §9a",
            "rule": {"glitch": f"shoulder width (pose 11, 12, pixels) under {GLITCH_RATIO} of the file's median over "
                               f"frames with a pose",
                     "swapped": "pose frame whose sign of x(pose 11) - x(pose 12) (pixels) is not the file's usual one",
                     "bad": "glitch or swapped", "max_run_repaired": MAX_RUN,
                     "points_rebuilt": "0..74 (pose, left hand, right hand), every channel"},
            "source": rc.signer_dir(a.signer, a.angle, src_root).relative_to(ROOT).as_posix(),
            "output": rc.signer_dir(a.signer, a.angle, out_root).relative_to(ROOT).as_posix(),
            "glitch_manifest_sha256": sha256(rc.signer_dir(a.signer, a.angle, out_root) / "glitch_manifest.csv"),
            "all_files": tot, "n9_our_100_words": n9(rows, our)}
    if a.signer == "person205" and tot["files_rewritten"]:
        raise SystemExit(f"person205: {tot['files_rewritten']} files were rewritten; §9a says 0 bad frames, so every "
                         "file must be byte-identical. Stop and find out why.")
    if a.signer == "person205":
        summ["person205_all_byte_identical"] = tot["files_copied_byte_identical"] == len(rows)
    p = rc.out_dir(a.signer, a.angle) / "glitch_fix_summary.json"
    rc.assert_writable(p)
    p.write_text(json.dumps(summ, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print("wrote", p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
