"""M7 experiment 2 ("borrow shared signs"): INCLUDE (ISL) clips of the 45 pre-registered shared words -> extra
fine-tuning examples labelled as the PSL word.

    .venv\\Scripts\\python scripts\\m7_include_prep.py --write-word-list     # ONCE, before any M7 run (pre-registration)
    .venv\\Scripts\\python scripts\\m7_include_prep.py --out data/m7         # -> data/m7/m7_include45.npz (+ manifest)

Word list (frozen in configs/experiments/m7_include_words.csv, never changed after results): a PSL word (English
label of configs/test_pairs_100.csv) is borrowed when its label equals an INCLUDE sign folder name
(data/external/openhands_poses/INCLUDE/Pose_Signs/<category>/<N. Word>, minus the leading "N. " prefix), compared
case-insensitively with "?" stripped. Exact match only: no synonyms ("plane" is NOT added for Airplane), no loose
matches. 45 words.

Conversion = exactly the M6 C-ISL pipeline (scripts/include_prep.py): pickle -> 0 = missing, x / 1080, y / 1920
(image-normalised; include_prep.pickle_to_lm), then dataset.prepare_clip with include_prep.LOADER (16:9 canvas =
no-op for 1920 x 1080, 25 fps = INCLUDE's rate, no gap filling, OpenHands PoseSelect(27) + CenterAndScaleNormalize
on the shoulders, missing points at (-3.78, -2.94)), clips longer than 256 frames subsampled as include_prep. Only
the "as recorded" version (X0) is kept: handedness is NOT changed (C-ISL: INCLUDE is not mirrored; the PSL
dictionary / HFAD / Hassan clips are not mirrored either). Difference to the M6 chunk: stored as float32, not
float16, because the M5 augmentations find missing points by their exact value (-3.78, -2.94) in float32 (a float16
copy would no longer match, and augmentation would move "missing" points as if they were real).

Clips: every clip of the 45 words in train_include.csv AND test_include.csv (INCLUDE is never test data for us).

Signer proxy (arm 2c): INCLUDE has no signer ids. Within a word, the clips come in runs of consecutive camera file
numbers (MVI_2978, 2979, 2980 | MVI_3002, 3003, 3004 | ...): one signer recording 3-4 repetitions in a row. `run_id`
numbers these runs per word (a new run whenever the file number jumps by more than 1). Arm 2c keeps the FIRST clip of
every run (at most one clip per run, i.e. per signer session, per word).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import include_prep as ip  # noqa: E402  (M6 C-ISL conversion: pickle_to_lm, LOADER, INCLUDE_FPS, read_split)
from rumooz_ml import dataset as ds  # noqa: E402

WORDS_CSV = ROOT / "configs" / "experiments" / "m7_include_words.csv"
PAIRS_CSV = ROOT / "configs" / "test_pairs_100.csv"
OUT_NAME = "m7_include45.npz"
N_WORDS = 45


def norm_label(s: str) -> str:
    return s.replace("?", "").strip().lower()


def folder_word(folder_name: str) -> str:
    """'54. Black' -> 'Black' (the folder name minus its leading 'N. ' prefix)."""
    return re.sub(r"^\d+\.\s*", "", folder_name)


def compute_word_list(include_root: Path, pairs_csv: Path) -> list[dict]:
    """The pre-registered rule: exact case-insensitive English-label match, '?' stripped."""
    folders = defaultdict(list)
    for d in sorted((include_root / "Pose_Signs").glob("*/*")):
        if d.is_dir():
            folders[norm_label(folder_word(d.name))].append(d)
    rows = []
    with open(pairs_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hits = folders.get(norm_label(r["english_label"]), [])
            if len(hits) > 1:
                raise SystemExit(f"{r['english_label']}: {len(hits)} INCLUDE folders {hits}")
            if hits:
                d = hits[0]
                rows.append({"word_id": r["word_id"], "psl_label": r["english_label"],
                             "include_folder": f"{d.parent.name}/{d.name}", "include_word": folder_word(d.name)})
    return rows


def read_word_list(path: Path = WORDS_CSV) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("word_id") or "").strip()]
    if len(rows) != N_WORDS or len({r["word_id"] for r in rows}) != N_WORDS:
        raise SystemExit(f"{path}: expected {N_WORDS} distinct words, found {len(rows)}")
    return rows


def video_number(file_path: str) -> int:
    m = re.search(r"(\d+)", Path(file_path).stem)
    if not m:
        raise ValueError(f"no file number in {file_path}")
    return int(m.group(1))


def run_ids(numbers: list[int]) -> list[int]:
    """Runs of consecutive file numbers (signer-session proxy): [2978, 2979, 2980, 3002, 3003] -> [0, 0, 0, 1, 1].
    Input order does not matter; ids follow ascending file number."""
    order = sorted(set(numbers))
    rid, out, prev = -1, {}, None
    for n in order:
        if prev is None or n - prev > 1:
            rid += 1
        out[n] = rid
        prev = n
    return [out[n] for n in numbers]


def prep_clip_f32(path: Path, max_frames: int = 256) -> dict:
    """include_prep.prep_one, X0 only, kept in float32."""
    cfg = ds.LoaderConfig(**ip.LOADER)
    lm, w, h = ip.pickle_to_lm(path)
    nl = int((~np.isnan(lm[:, 33:54, 0]).all(1)).sum())
    nr = int((~np.isnan(lm[:, 54:75, 0]).all(1)).sum())
    tl, trv = ip.wrist_travel(lm, 33), ip.wrist_travel(lm, 54)
    x0, st = ds.prepare_clip(lm, ip.INCLUDE_FPS, w, h, cfg=cfg)
    x0 = x0.numpy().astype(np.float32)
    if max_frames and x0.shape[1] > max_frames:
        idx = np.round(np.linspace(0, x0.shape[1] - 1, max_frames)).astype(int)
        x0 = x0[:, idx]
    return {"x": x0, "nl": nl, "nr": nr, "tl": tl, "tr": trv, "nraw": len(lm), "lh": st["lh"], "rh": st["rh"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-root", default=str(ip.INCLUDE_ROOT))
    ap.add_argument("--out", default=str(ROOT / "data" / "m7"))
    ap.add_argument("--max-frames", type=int, default=256)
    ap.add_argument("--write-word-list", action="store_true", help="compute + write the frozen word list, then stop")
    a = ap.parse_args(argv)
    root = Path(a.include_root)

    if a.write_word_list:
        if WORDS_CSV.exists():
            raise SystemExit(f"{WORDS_CSV} exists: the list is frozen (pre-registered); not overwriting")
        rows = compute_word_list(root, PAIRS_CSV)
        if len(rows) != N_WORDS:
            raise SystemExit(f"rule gives {len(rows)} words, pre-registration says {N_WORDS}")
        with open(WORDS_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {WORDS_CSV}: {len(rows)} words")
        return 0

    t0 = time.time()
    words = read_word_list()
    again = compute_word_list(root, PAIRS_CSV)
    if [(r["word_id"], r["include_folder"]) for r in again] != [(r["word_id"], r["include_folder"]) for r in words]:
        raise SystemExit("the frozen word list no longer matches the rule on this INCLUDE copy: stop")
    by_folder = {r["include_folder"]: r for r in words}
    split_dir, pose_dir = root / "Train_Test_Split", root / "Pose_Signs"
    items, listed = [], set()
    for flag, name in ((0, "train_include.csv"), (1, "test_include.csv")):
        rows, _ = ip.read_split(split_dir / name, pose_dir)
        for p, w, fp in rows:
            folder = "/".join(Path(fp.replace("\\", "/")).parts[:2])
            if folder in by_folder:
                items.append((p, fp, flag, by_folder[folder]))
                listed.add(p.resolve())
    # pickles in a borrowed word's folder that neither CSV lists (reported; not used, as C-ISL)
    unlisted = [str(p) for r in words for p in sorted((pose_dir / r["include_folder"]).glob("*.pkl"))
                if p.resolve() not in listed]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for p, fp, flag, wr in items:
        r = prep_clip_f32(p, a.max_frames)
        r.update(file=fp, split=flag, word_id=wr["word_id"], psl_label=wr["psl_label"],
                 include_word=wr["include_word"], vnum=video_number(fp))
        recs.append(r)
    # signer-session proxy per word
    by_word = defaultdict(list)
    for i, r in enumerate(recs):
        by_word[r["word_id"]].append(i)
    for wid, idx in by_word.items():
        for i, rid in zip(idx, run_ids([recs[i]["vnum"] for i in idx])):
            recs[i]["run_id"] = rid
    order = sorted(range(len(recs)), key=lambda i: (recs[i]["word_id"], recs[i]["vnum"]))
    recs = [recs[i] for i in order]
    first_of_run, seen = [], set()
    for r in recs:
        key = (r["word_id"], r["run_id"])
        first_of_run.append(key not in seen)
        seen.add(key)
    lens = np.array([r["x"].shape[1] for r in recs], dtype=np.int32)
    X = np.concatenate([r["x"].transpose(1, 0, 2) for r in recs]).astype(np.float32)  # (sum T, 2, 27)
    np.savez(out / OUT_NAME, X=X, lens=lens, offsets=np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64),
             word_id=np.array([r["word_id"] for r in recs]), label=np.array([r["psl_label"] for r in recs]),
             include_word=np.array([r["include_word"] for r in recs]), files=np.array([r["file"] for r in recs]),
             split=np.array([r["split"] for r in recs], dtype=np.int8),
             run_id=np.array([r["run_id"] for r in recs], dtype=np.int16),
             first_of_run=np.array(first_of_run, dtype=bool),
             nl=np.array([r["nl"] for r in recs], dtype=np.int32), nr=np.array([r["nr"] for r in recs], dtype=np.int32),
             travel_l=np.array([r["tl"] for r in recs], dtype=np.float32),
             travel_r=np.array([r["tr"] for r in recs], dtype=np.float32),
             missing_xy=np.array(ip.LOADER["missing_xy"], dtype=np.float32))
    per_word = []
    for wr in words:
        rs = [r for r in recs if r["word_id"] == wr["word_id"]]
        per_word.append({"word_id": wr["word_id"], "psl_label": wr["psl_label"], "include_folder": wr["include_folder"],
                         "n_clips": len(rs), "n_train_split": sum(r["split"] == 0 for r in rs),
                         "n_test_split": sum(r["split"] == 1 for r in rs),
                         "n_runs": len({r["run_id"] for r in rs}),
                         "runs": " ".join(str(c) for _, c in sorted(Counter(r["run_id"] for r in rs).items())),
                         "frames_median": float(np.median([r["x"].shape[1] for r in rs])),
                         "right_travel_share": round(float(np.mean([r["tr"] > r["tl"] for r in rs])), 3)})
    with open(out / "m7_include45_words.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_word[0]))
        w.writeheader()
        w.writerows(per_word)
    man = {"date": dt.datetime.now().isoformat(timespec="seconds"), "n_words": len(words), "n_clips": len(recs),
           "n_first_of_run": int(sum(first_of_run)), "n_train_split": int(sum(r["split"] == 0 for r in recs)),
           "n_test_split": int(sum(r["split"] == 1 for r in recs)), "unlisted_pickles": unlisted,
           "loader": ip.LOADER, "include_fps": ip.INCLUDE_FPS, "max_frames": a.max_frames, "dtype": "float32",
           "mirror": "none (as C-ISL)", "frames": {"median": float(np.median(lens)), "max": int(lens.max())},
           "travel_rule_right_dominant_share": round(float(np.mean([r["tr"] > r["tl"] for r in recs])), 4),
           "frame_rule_left_dominant_share": round(float(np.mean([r["nl"] > r["nr"] for r in recs])), 4),
           "seconds": round(time.time() - t0, 1)}
    (out / "m7_include45_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "unlisted_pickles"}, indent=1))
    print(f"unlisted pickles (not used): {len(unlisted)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
