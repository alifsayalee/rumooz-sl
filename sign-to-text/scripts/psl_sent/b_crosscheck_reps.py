r"""Cross-check of the dictionary repetition split against a teammate's independent split (pslv4 landmarks).

    .venv\Scripts\python -I scripts\psl_sent\b_crosscheck_reps.py

Reads data/manifests/psl_b_clip_index.csv (dict rows) and data/raw/waleed_pslv4/pslv4_landmarks_part1of2.zip
(manifest.csv; per repetition file `source_range_s` = seconds of the source video it was cut from, with 0.4 s
lead-in / lead-out, and `active` = first / last signing frame inside that file at its own `fps`). Only small
keys of his files are read; nothing is unpacked to disk. If the zip does not open (still downloading), it says
so and stops.

Compared per video that both of us split into two repetitions: OUR signing part of repetition k (sign_start ..
sign_end, in seconds of the source video from its time stamps, else frame / fps) against HIS signing part
(source_range_s[0] + active / fps). Agreement = the overlap covers more than half of BOTH intervals
(b_reps.overlap_share > 0.5) for both repetitions. Also reported: the same for the clip extents, and how often
his split exists where ours was 'reps_unclear'. Writes data/manifests/psl_b_reps_crosscheck.json.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rumooz_ml.psl_sent.b_io import SourceReader  # noqa: E402
from rumooz_ml.psl_sent.b_reps import overlap_share  # noqa: E402

ZIP = "data/raw/waleed_pslv4/pslv4_landmarks_part1of2.zip"


def his_ranges(z: zipfile.ZipFile, prefix: str, files: list[str]):
    out = []
    for f in files:
        with np.load(io.BytesIO(z.read(prefix + f)), allow_pickle=False) as d:
            r0, r1 = (float(x) for x in d["source_range_s"])
            a0, a1 = (int(x) for x in d["active"])
            fps = float(d["fps"])
        out.append({"extent": (r0, r1), "sign": (r0 + a0 / fps, r0 + a1 / fps)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "data/manifests/psl_b_clip_index.csv"))
    ap.add_argument("--zip", default=str(ROOT / ZIP))
    ap.add_argument("--out", default=str(ROOT / "data/manifests/psl_b_reps_crosscheck.json"))
    a = ap.parse_args(argv)
    try:
        z = zipfile.ZipFile(a.zip)
    except Exception as e:  # noqa: BLE001
        print(f"CROSS-CHECK SKIPPED: {a.zip} does not open ({e!r}); probably still downloading")
        return 2
    names = z.namelist()
    man_name = next((n for n in names if n.endswith("manifest.csv")), None)
    if man_name is None:
        print("CROSS-CHECK SKIPPED: no manifest.csv in the zip")
        return 2
    prefix = man_name[: -len("manifest.csv")]
    his = defaultdict(list)
    for r in csv.DictReader(io.StringIO(z.read(man_name).decode("utf-8-sig"))):
        his[(r["category"], r["video"])].append(r)
    have = set(names)
    with open(a.index, encoding="utf-8", newline="") as f:
        ours = defaultdict(list)
        for r in csv.DictReader(f):
            if r["source"] == "dict":
                cat, stem = r["group"].split("/")[1:3]
                ours[(cat, stem)].append(r)
    res = {"videos_ours": len(ours), "in_his_manifest": 0, "his_files_in_this_zip": 0, "both_two_reps": 0,
           "agree_sign_both_reps": 0, "agree_extent_both_reps": 0, "ours_unclear_his_two": 0,
           "ours_two_his_not_two": 0, "disagreements": []}
    with SourceReader(ROOT) as reader:
        for key, rows in sorted(ours.items()):
            hr = his.get(key)
            if not hr:
                continue
            res["in_his_manifest"] += 1
            files = [r["file"] for r in sorted(hr, key=lambda r: int(r["rep"]))]
            if not all(prefix + f in have for f in files):
                continue                                   # his file is in the other part of his upload
            res["his_files_in_this_zip"] += 1
            ours_two = len(rows) == 2
            his_two = len(files) == 2
            if not ours_two and his_two:
                res["ours_unclear_his_two"] += 1
            if ours_two and not his_two:
                res["ours_two_his_not_two"] += 1
            if not (ours_two and his_two):
                continue
            res["both_two_reps"] += 1
            pts = reader.load(rows[0]["npz"])
            t = (pts.t_ms - pts.t_ms[0]) / 1000.0 if pts.t_ms is not None else np.arange(pts.n_frames) / float(rows[0]["fps"])
            hs = his_ranges(z, prefix, files)
            sh_sign, sh_ext = [], []
            for r, h in zip(sorted(rows, key=lambda r: int(r["repetition"])), hs):
                mine_sign = (t[int(r["sign_start"])], t[int(r["sign_end"])])
                mine_ext = (t[int(r["start"])], t[int(r["end"])])
                sh_sign.append(overlap_share(mine_sign, h["sign"]))
                sh_ext.append(overlap_share(mine_ext, h["extent"]))
            ok_sign = all(s > 0.5 for s in sh_sign)
            res["agree_sign_both_reps"] += ok_sign
            res["agree_extent_both_reps"] += all(s > 0.5 for s in sh_ext)
            if not ok_sign:
                res["disagreements"].append({"video": "/".join(key), "overlap_sign": [round(s, 2) for s in sh_sign]})
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))
    print("first disagreements:", res["disagreements"][:10])
    return 0


if __name__ == "__main__":
    sys.exit(main())
