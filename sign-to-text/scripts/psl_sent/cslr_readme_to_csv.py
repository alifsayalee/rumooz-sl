r"""Read the CSLRPSL2024 read-me spreadsheet (no extra library: an .xlsx is a zip of XML files) and write its
sentence table to data/manifests/cslrpsl2024_sentences_raw.csv, plus a list of every clip with its folder,
sentence number and sample number (data/manifests/cslrpsl2024_clips.csv).

    .venv\Scripts\python -I scripts\psl_sent\cslr_readme_to_csv.py
"""
from __future__ import annotations

import csv
import html
import json
import re
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
XLSX = ROOT / "data/raw/cslrpsl2024/CSLRPSL2024-Dataset_Read_Me.xlsx"
POINTS = ROOT / "data/landmarks/tasks_full/cslrpsl2024"
OUT = ROOT / "data/manifests"


def cells():
    z = zipfile.ZipFile(XLSX)
    ss = z.read("xl/sharedStrings.xml").decode("utf-8")
    strs = [html.unescape(re.sub(r"<[^>]+>", "", m)) for m in re.findall(r"<si>(.*?)</si>", ss, flags=re.S)]
    sh = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
    grid = {}
    for row in re.findall(r"<row[^>]*>(.*?)</row>", sh, flags=re.S):
        for ref, attrs, inner in re.findall(r'<c r="([A-Z]+)(?:\d+)"([^>]*)>(.*?)</c>', row, flags=re.S):
            pass
    for m in re.finditer(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', sh, flags=re.S):
        col, r, attrs, inner = m.group(1), int(m.group(2)), m.group(3), m.group(4) or ""
        v = re.search(r"<v>(.*?)</v>", inner, flags=re.S)
        if v is None:
            t = re.search(r"<t[^>]*>(.*?)</t>", inner, flags=re.S)
            val = html.unescape(t.group(1)) if t else ""
        elif 't="s"' in attrs:
            val = strs[int(v.group(1))]
        else:
            val = v.group(1)
        grid[(r, col)] = val.strip()
    return grid


def main() -> None:
    g = cells()
    rows = sorted({r for r, _ in g})
    cols = sorted({c for _, c in g}, key=lambda c: (len(c), c))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cslrpsl2024_sentences_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([g.get((r, c), "") for c in cols])
    print("sheet rows", len(rows), "columns", cols)

    clips = []
    for p in sorted(POINTS.rglob("*.npz")):
        m = re.fullmatch(r"S(\d+)", p.stem)
        num = m.group(1) if m else ""
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        lm = z["lm"]
        lh = float(np.isfinite(lm[:, 33, 0]).mean())
        rh = float(np.isfinite(lm[:, 54, 0]).mean())
        clips.append({"npz_path": p.relative_to(ROOT).as_posix(), "group": p.parts[-4] if len(p.parts) >= 4 else "",
                      "folder": p.parent.name, "file": p.stem, "number": num,
                      "sentence_no": num[:-2] if len(num) > 2 else "", "sample_no": num[-2:] if len(num) > 2 else "",
                      "width": meta["width"], "height": meta["height"], "fps": meta["fps"], "n_frames": len(lm),
                      "left_hand_rate": round(lh, 3), "right_hand_rate": round(rh, 3)})
    with open(OUT / "cslrpsl2024_clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clips[0].keys()))
        w.writeheader()
        w.writerows(clips)
    print("clips", len(clips))


if __name__ == "__main__":
    main()
